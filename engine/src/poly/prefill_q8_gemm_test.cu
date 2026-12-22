// src/poly/prefill_q8_gemm_test.cu - Comprehensive GPU unit, parity, edge-case & microbench suite for W1-C:
//   (a) W8A8 Q8_0 INT8 Tensor Core GEMM (128x128 & 64x64, raw Q8_0 direct & q8_planes, 1..3 fused segments,
//       non-multiple M/N/K edge shapes, FP32/FP16/BF16 quantizers, Store/Add/StoreBF16, out_scale, DenseTc)
//   (b) Zero-extra-VRAM in-place q8_planes repack roundtrip & bitwise parity (#2015)
//   (c) 64x64 Thin Prefill Kernel (BF16/FP16, 1..3 segments, beta=0/1, scale, edge shapes, DenseTc) (81c623d4)
//   (d) QSA Prompt Block-Union Attention (ULIMIT=2048) vs per-query warp TC across FP16/Q8_0/NVFP4,
//       including fused gate + Q8_1, empty queries, and overflow > ULIMIT fallback (#1964)
//   (e) INT8 KV Finite-Scale Guard (#1999): extreme outlier (1e8, +-inf, NaN) write clamp + corrupted inf/NaN
//       stored scale read guard across dequant, attend, prompt warp, prompt union, verify_attn & attn_chunk_v2.
#include "dense_tc.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace strata::poly;
namespace q8 = strata::poly::prefill_q8;

namespace {

struct alignas(2) BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block size");

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

template <typename T>
T* d_alloc(size_t count) {
    T* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(1, count) * sizeof(T)), "cudaMalloc");
    return p;
}

template <typename T>
T* d_upload(const std::vector<T>& h) {
    T* p = d_alloc<T>(h.size());
    if (!h.empty()) ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    return p;
}

template <typename T>
std::vector<T> d_download(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n) ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    return h;
}

double u01(std::mt19937& rng) { return (rng() + 0.5) / 4294967296.0; }
float randn(std::mt19937& rng, float sd = 1.0f) {
    const double u = u01(rng), v = u01(rng);
    return static_cast<float>(sd * std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
}

std::vector<float> make_randn(size_t n, std::mt19937& rng, float sd = 0.7f) {
    std::vector<float> out(n);
    for (float& x : out) x = randn(rng, sd);
    return out;
}

void make_q8_0(const std::vector<float>& wf, int64_t rows, int64_t cols, std::vector<BlockQ8_0>& out) {
    const int64_t nb = cols / 32;
    out.resize(static_cast<size_t>(rows * nb));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            const float* p = &wf[static_cast<size_t>(r * cols + b * 32)];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
            const float d = amax / 127.0f;
            const __half dh = __float2half(d);
            const float d_eff = __half2float(dh);
            const float id = d_eff > 0.0f ? (1.0f / d_eff) : 0.0f;
            BlockQ8_0 blk{};
            std::memcpy(&blk.d, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::lrintf(p[i] * id));
                q = std::max(-127, std::min(127, q));
                blk.qs[i] = static_cast<int8_t>(q);
            }
            out[static_cast<size_t>(r * nb + b)] = blk;
        }
    }
}

void ref_w8a8_double(const std::vector<float>& x, int64_t ntok, int64_t cols,
                     const std::vector<BlockQ8_0>& w, int64_t rows,
                     std::vector<float>& out, bool add, float out_scale = 1.0f) {
    const int64_t nb = cols / 32;
    std::vector<int8_t> aq(static_cast<size_t>(ntok * cols));
    std::vector<float> ad(static_cast<size_t>(ntok * nb));
    for (int64_t t = 0; t < ntok; ++t) {
        for (int64_t b = 0; b < nb; ++b) {
            const float* p = &x[static_cast<size_t>(t * cols + b * 32)];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
            const float d = amax * (1.0f / 127.0f);
            const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
            ad[static_cast<size_t>(t * nb + b)] = d;
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::lrintf(p[i] * id));
                aq[static_cast<size_t>(t * cols + b * 32 + i)] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
            }
        }
    }
    if (!add) out.assign(static_cast<size_t>(ntok * rows), 0.0f);
    for (int64_t t = 0; t < ntok; ++t) {
        for (int64_t r = 0; r < rows; ++r) {
            double s = 0.0;
            for (int64_t b = 0; b < nb; ++b) {
                const BlockQ8_0& blk = w[static_cast<size_t>(r * nb + b)];
                const __half dh = __ushort_as_half(blk.d);
                int idot = 0;
                for (int i = 0; i < 32; ++i)
                    idot += static_cast<int>(aq[static_cast<size_t>(t * cols + b * 32 + i)]) *
                            static_cast<int>(blk.qs[i]);
                s += static_cast<double>(idot) *
                     (static_cast<double>(ad[static_cast<size_t>(t * nb + b)]) * static_cast<double>(__half2float(dh)));
            }
            const float v = static_cast<float>(s * static_cast<double>(out_scale));
            if (add) out[static_cast<size_t>(t * rows + r)] += v;
            else out[static_cast<size_t>(t * rows + r)] = v;
        }
    }
}

struct DiffStats {
    double max_abs = 0.0;
    double max_ref = 0.0;
    double cosine = 1.0;
    int nans = 0;
};

DiffStats compare_vec(const std::vector<float>& got, const std::vector<float>& ref) {
    DiffStats s{};
    if (got.size() != ref.size()) fail("compare_vec size mismatch");
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++s.nans;
            continue;
        }
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        if (d > s.max_abs) s.max_abs = d;
        const double ar = std::fabs(static_cast<double>(ref[i]));
        if (ar > s.max_ref) s.max_ref = ar;
        dot += static_cast<double>(got[i]) * ref[i];
        ng += static_cast<double>(got[i]) * got[i];
        nr += static_cast<double>(ref[i]) * ref[i];
    }
    if (ng > 0.0 && nr > 0.0) s.cosine = dot / std::sqrt(ng * nr);
    return s;
}

std::vector<float> dequant_q8_1_bytes(const std::vector<uint8_t>& buf, size_t n_floats) {
    std::vector<float> out(n_floats);
    const size_t n_blk = n_floats / 32;
    for (size_t b = 0; b < n_blk; ++b) {
        const uint8_t* p = buf.data() + b * 36;
        uint16_t d_bits;
        std::memcpy(&d_bits, p, 2);
        const float d = __half2float(__ushort_as_half(d_bits));
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 4);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * static_cast<float>(qs[j]);
    }
    return out;
}

// ============================================================================
// Test (a): W8A8 Q8_0 GEMM (128x128 & 64x64, single & 3-output fused, edge shapes)
// ============================================================================
void test_w8a8_q8_gemm(std::mt19937& rng, cudaStream_t st) {
    struct Case {
        int64_t m, n, k, ld_pad;
        bool add;
        float out_scale;
        q8::TileHint hint;
    };
    const Case cases[] = {
        {17, 64, 64, 0, false, 1.0f, q8::TileHint::Tile64},
        {17, 65, 96, 3, false, 1.0f, q8::TileHint::Tile64},       // odd N, K%64!=0, odd pad
        {63, 127, 160, 5, true, 0.75f, q8::TileHint::Tile64},     // non-mult M/N/K + Add + scale
        {65, 260, 192, 0, false, 1.0f, q8::TileHint::Tile64},     // Qwen4 hc_down N=260, K%128=64
        {129, 260, 320, 4, false, 1.0f, q8::TileHint::Tile128},   // 128x128 non-mult M/N/K
        {257, 514, 256, 2, true, 1.25f, q8::TileHint::Tile128},   // 128x128 Add + scale
        {512, 512, 512, 0, false, 1.0f, q8::TileHint::Tile128},
        {512, 512, 512, 0, false, 1.0f, q8::TileHint::Tile64},
    };

    for (const auto& tc : cases) {
        const auto hx = make_randn(static_cast<size_t>(tc.m * tc.k), rng, 0.8f);
        const auto hwf = make_randn(static_cast<size_t>(tc.n * tc.k), rng, 0.5f);
        std::vector<BlockQ8_0> hwb;
        make_q8_0(hwf, tc.n, tc.k, hwb);

        const int64_t ld = tc.n + tc.ld_pad;
        std::vector<float> base(static_cast<size_t>(tc.m * tc.n), 0.0f);
        if (tc.add) base = make_randn(static_cast<size_t>(tc.m * tc.n), rng, 2.0f);
        std::vector<float> ref = base;
        ref_w8a8_double(hx, tc.m, tc.k, hwb, tc.n, ref, tc.add, tc.out_scale);

        float* d_x = d_upload(hx);
        void* d_act = d_alloc<uint8_t>(q8::act_bytes(tc.m, tc.k));
        BlockQ8_0* d_wb = d_upload(hwb);
        int8_t* d_wc = d_alloc<int8_t>(static_cast<size_t>(tc.n * tc.k));
        uint16_t* d_ws = d_alloc<uint16_t>(q8::scale_plane_bytes(tc.n, tc.k) / 2);

        std::vector<float> y_init(static_cast<size_t>(tc.m * ld), 123.45f);
        if (tc.add) {
            for (int64_t t = 0; t < tc.m; ++t)
                for (int64_t r = 0; r < tc.n; ++r)
                    y_init[static_cast<size_t>(t * ld + r)] = base[static_cast<size_t>(t * tc.n + r)];
        }
        float* d_y_raw = d_upload(y_init);
        float* d_y_pln = d_upload(y_init);

        q8::set_tile_hint(tc.hint);
        q8::quantize_f32(d_x, tc.m, tc.k, tc.k, d_act, st);
        q8::from_q8_0(d_wb, 0, tc.n, tc.k, d_wc, d_ws, st);

        const q8::Epilogue epi = tc.add ? q8::Epilogue::Add : q8::Epilogue::Store;
        if (!q8::gemm_q8_0(d_wb, tc.n, tc.k, d_act, tc.m, d_y_raw, ld, epi, st, tc.out_scale))
            fail("gemm_q8_0 returned false");
        if (!q8::gemm(d_wc, d_ws, tc.n, tc.k, d_act, tc.m, d_y_pln, ld, epi, st, tc.out_scale))
            fail("gemm (planes) returned false");
        ck(cudaStreamSynchronize(st), "sync w8a8 case");

        const auto got_raw = d_download(d_y_raw, static_cast<size_t>(tc.m * ld));
        const auto got_pln = d_download(d_y_pln, static_cast<size_t>(tc.m * ld));

        double max_abs = 0.0, max_ref = 0.0;
        size_t bit_diff = 0;
        for (int64_t t = 0; t < tc.m; ++t) {
            for (int64_t r = 0; r < tc.n; ++r) {
                const float gr = got_raw[static_cast<size_t>(t * ld + r)];
                const float gp = got_pln[static_cast<size_t>(t * ld + r)];
                const float e = ref[static_cast<size_t>(t * tc.n + r)];
                if (!std::isfinite(gr) || !std::isfinite(gp)) fail("NaN/inf in W8A8 GEMM output");
                if (gr != gp) ++bit_diff;
                max_abs = std::max(max_abs, static_cast<double>(std::fabs(gr - e)));
                max_ref = std::max(max_ref, static_cast<double>(std::fabs(e)));
            }
            for (int64_t r = tc.n; r < ld; ++r) {
                if (got_raw[static_cast<size_t>(t * ld + r)] != 123.45f ||
                    got_pln[static_cast<size_t>(t * ld + r)] != 123.45f)
                    fail("OOB write past N in W8A8 GEMM");
            }
        }
        const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
        if (bit_diff != 0 || rel > 3e-5) {
            std::fprintf(stderr, "FAIL W8A8 [%lldx%lldx%lld hint=%d]: bit_diff=%zu rel=%.3e\n",
                         (long long) tc.m, (long long) tc.n, (long long) tc.k, (int) tc.hint, bit_diff, rel);
            std::exit(1);
        }

        cudaFree(d_x);
        cudaFree(d_act);
        cudaFree(d_wb);
        cudaFree(d_wc);
        cudaFree(d_ws);
        cudaFree(d_y_raw);
        cudaFree(d_y_pln);
    }

    // 3-output fused segmented test + token-count invariance + quantize_h16 + StoreBF16.
    {
        const int64_t k = 256;
        const int64_t n0 = 260, n1 = 127, n2 = 65;
        const int64_t m_s = 19, m_b = 257;
        const auto hx = make_randn(static_cast<size_t>(m_b * k), rng, 0.8f);
        std::vector<BlockQ8_0> wb0, wb1, wb2;
        make_q8_0(make_randn(static_cast<size_t>(n0 * k), rng, 0.5f), n0, k, wb0);
        make_q8_0(make_randn(static_cast<size_t>(n1 * k), rng, 0.5f), n1, k, wb1);
        make_q8_0(make_randn(static_cast<size_t>(n2 * k), rng, 0.5f), n2, k, wb2);

        float* d_x = d_upload(hx);
        void* d_act_s = d_alloc<uint8_t>(q8::act_bytes(m_s, k));
        void* d_act_b = d_alloc<uint8_t>(q8::act_bytes(m_b, k));
        q8::quantize_f32(d_x, m_s, k, k, d_act_s, st);
        q8::quantize_f32(d_x, m_b, k, k, d_act_b, st);

        BlockQ8_0 *dw0 = d_upload(wb0), *dw1 = d_upload(wb1), *dw2 = d_upload(wb2);
        float *y0s = d_alloc<float>(static_cast<size_t>(m_s * n0));
        float *y0b = d_alloc<float>(static_cast<size_t>(m_b * n0));
        float *y1b = d_alloc<float>(static_cast<size_t>(m_b * n1));
        float *y2b = d_alloc<float>(static_cast<size_t>(m_b * n2));
        float *y0f = d_alloc<float>(static_cast<size_t>(m_b * n0));
        float *y1f = d_alloc<float>(static_cast<size_t>(m_b * n1));
        float *y2f = d_alloc<float>(static_cast<size_t>(m_b * n2));

        for (q8::TileHint hint : {q8::TileHint::Tile64, q8::TileHint::Tile128}) {
            q8::set_tile_hint(hint);
            q8::gemm_q8_0(dw0, n0, k, d_act_s, m_s, y0s, n0, q8::Epilogue::Store, st);
            q8::gemm_q8_0(dw0, n0, k, d_act_b, m_b, y0b, n0, q8::Epilogue::Store, st);
            q8::gemm_q8_0(dw1, n1, k, d_act_b, m_b, y1b, n1, q8::Epilogue::Store, st);
            q8::gemm_q8_0(dw2, n2, k, d_act_b, m_b, y2b, n2, q8::Epilogue::Store, st);
            const q8::Q80Segment segs[3] = {
                {dw0, n0, y0f, n0, 1.0f},
                {dw1, n1, y1f, n1, 1.0f},
                {dw2, n2, y2f, n2, 1.0f},
            };
            if (!q8::gemm_q8_0_segmented(segs, 3, k, d_act_b, m_b, q8::Epilogue::Store, st))
                fail("gemm_q8_0_segmented(3) failed");
            ck(cudaStreamSynchronize(st), "sync seg3");

            auto eq = [](const float* a, const float* b, size_t cnt, const char* tag) {
                const auto ha = d_download(a, cnt), hb = d_download(b, cnt);
                if (std::memcmp(ha.data(), hb.data(), cnt * sizeof(float)) != 0) fail(tag);
            };
            eq(y0s, y0b, static_cast<size_t>(m_s * n0), "token-count invariance mismatch");
            eq(y0b, y0f, static_cast<size_t>(m_b * n0), "seg3[0] mismatch");
            eq(y1b, y1f, static_cast<size_t>(m_b * n1), "seg3[1] mismatch");
            eq(y2b, y2f, static_cast<size_t>(m_b * n2), "seg3[2] mismatch");
        }

        // Test quantize_h16 (BF16 & FP16) + StoreBF16 epilogue.
        std::vector<uint16_t> hx_bf(static_cast<size_t>(m_s * k));
        std::vector<float> hx_bf_w(static_cast<size_t>(m_s * k));
        for (size_t i = 0; i < hx_bf.size(); ++i) {
            const __nv_bfloat16 b = __float2bfloat16_rn(hx[i]);
            std::memcpy(&hx_bf[i], &b, 2);
            hx_bf_w[i] = __bfloat162float(b);
        }
        uint16_t* d_xbf = d_upload(hx_bf);
        float* d_xbf_w = d_upload(hx_bf_w);
        void* d_act_h = d_alloc<uint8_t>(q8::act_bytes(m_s, k));
        void* d_act_w = d_alloc<uint8_t>(q8::act_bytes(m_s, k));
        q8::quantize_h16(d_xbf, true, m_s, k, k, d_act_h, st);
        q8::quantize_f32(d_xbf_w, m_s, k, k, d_act_w, st);
        uint16_t* d_ybf = d_alloc<uint16_t>(static_cast<size_t>(m_s * n0));
        q8::set_tile_hint(q8::TileHint::Auto);
        if (!q8::gemm_q8_0(dw0, n0, k, d_act_h, m_s, reinterpret_cast<float*>(d_ybf), n0, q8::Epilogue::StoreBF16, st))
            fail("StoreBF16 failed");
        if (!q8::gemm_q8_0(dw0, n0, k, d_act_w, m_s, y0s, n0, q8::Epilogue::Store, st))
            fail("quantize_h16 ref failed");
        ck(cudaStreamSynchronize(st), "sync h16");
        const auto h_ybf = d_download(d_ybf, static_cast<size_t>(m_s * n0));
        const auto h_yref = d_download(y0s, static_cast<size_t>(m_s * n0));
        for (size_t i = 0; i < h_ybf.size(); ++i) {
            uint16_t exp_b;
            const __nv_bfloat16 eb = __float2bfloat16_rn(h_yref[i]);
            std::memcpy(&exp_b, &eb, 2);
            if (h_ybf[i] != exp_b) fail("StoreBF16 / quantize_h16 bitwise mismatch");
        }

        cudaFree(d_x);
        cudaFree(d_act_s);
        cudaFree(d_act_b);
        cudaFree(dw0);
        cudaFree(dw1);
        cudaFree(dw2);
        cudaFree(y0s);
        cudaFree(y0b);
        cudaFree(y1b);
        cudaFree(y2b);
        cudaFree(y0f);
        cudaFree(y1f);
        cudaFree(y2f);
        cudaFree(d_xbf);
        cudaFree(d_xbf_w);
        cudaFree(d_act_h);
        cudaFree(d_act_w);
        cudaFree(d_ybf);
    }

    // DenseTc Q8_0 integration (mul + mul_pair, STRATA_POLY_Q8_TC=1 vs =0 rollback).
    {
        cublasHandle_t blas = nullptr;
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) fail("cublasCreate");
        cublasSetStream(blas, st);

        const int m = 160, k = 256, n1 = 128, n2 = 260;
        const auto hx = make_randn(static_cast<size_t>(m * k), rng, 0.7f);
        std::vector<BlockQ8_0> wb1, wb2;
        make_q8_0(make_randn(static_cast<size_t>(n1 * k), rng, 0.5f), n1, k, wb1);
        make_q8_0(make_randn(static_cast<size_t>(n2 * k), rng, 0.5f), n2, k, wb2);

        std::vector<float> ref1, ref2;
        ref_w8a8_double(hx, m, k, wb1, n1, ref1, false, 1.0f);
        ref_w8a8_double(hx, m, k, wb2, n2, ref2, false, 0.5f);

        float* d_x = d_upload(hx);
        BlockQ8_0 *d_w1 = d_upload(wb1), *d_w2 = d_upload(wb2);
        float *d_y1 = d_alloc<float>(static_cast<size_t>(m * n1));
        float *d_y2 = d_alloc<float>(static_cast<size_t>(m * n2));

        DenseTc dtc;
        q8::q8_tc_override(0);
        if (dtc.supported(8, k, n1, m)) fail("DenseTc should decline Q8_0 when STRATA_POLY_Q8_TC=0");
        q8::q8_tc_override(1);
        if (!dtc.supported(8, k, n1, m)) fail("DenseTc should accept Q8_0 when STRATA_POLY_Q8_TC=1");
        if (!dtc.mul_pair(blas, 8, d_w1, 1.0f, n1, 8, d_w2, 0.5f, n2, k, d_x, d_y1, d_y2, m, st))
            fail("DenseTc::mul_pair Q8_0 failed");
        ck(cudaStreamSynchronize(st), "sync dtc q8");
        const auto st1 = compare_vec(d_download(d_y1, static_cast<size_t>(m * n1)), ref1);
        const auto st2 = compare_vec(d_download(d_y2, static_cast<size_t>(m * n2)), ref2);
        if (st1.nans || st2.nans || st1.cosine < 0.999999 || st2.cosine < 0.999999)
            fail("DenseTc Q8_0 mul_pair parity failed");
        if (!dtc.has_scratch()) fail("DenseTc::has_scratch should be true after Q8_0 mul");
        dtc.release();
        if (dtc.has_scratch()) fail("DenseTc::has_scratch should be false after release");
        q8::q8_tc_override(-1);

        cudaFree(d_x);
        cudaFree(d_w1);
        cudaFree(d_w2);
        cudaFree(d_y1);
        cudaFree(d_y2);
        cublasDestroy(blas);
    }

    q8::set_tile_hint(q8::TileHint::Auto);
    std::printf("[PASS] (a) W8A8 Q8_0 GEMM (128x128 & 64x64, single & 3-seg, edge shapes, DenseTc)\n");
}

// ============================================================================
// Test (b): Zero-extra-VRAM in-place q8_planes repack roundtrip & parity (#2015)
// ============================================================================
void test_inplace_q8_planes_repack(std::mt19937& rng, cudaStream_t st) {
    const int64_t rows = 260, cols = 512, ntok = 131;
    const size_t bytes = q8::q8_planes_bytes(rows, cols);
    if (bytes != static_cast<size_t>(rows * (cols / 32) * 34)) fail("q8_planes_bytes mismatch");

    std::vector<BlockQ8_0> hwb;
    make_q8_0(make_randn(static_cast<size_t>(rows * cols), rng, 0.6f), rows, cols, hwb);
    const auto hx = make_randn(static_cast<size_t>(ntok * cols), rng, 0.7f);

    uint8_t* d_buf = d_alloc<uint8_t>(bytes);
    uint8_t* d_raw_orig = d_alloc<uint8_t>(bytes);
    uint8_t* d_tmp = d_alloc<uint8_t>(bytes);
    uint8_t* d_roundtrip = d_alloc<uint8_t>(bytes);
    ck(cudaMemcpy(d_buf, hwb.data(), bytes, cudaMemcpyHostToDevice), "upload buf");
    ck(cudaMemcpy(d_raw_orig, hwb.data(), bytes, cudaMemcpyHostToDevice), "upload raw");

    // Too-small temp must cleanly return false without corrupting d_buf.
    if (q8::repack_q8_0_to_planes_inplace(d_buf, rows, cols, d_tmp, bytes - 1, st))
        fail("inplace repack should reject undersized temp_buf");

    // In-place repack Q8_0 -> q8_planes using reusable temp buffer.
    if (!q8::repack_q8_0_to_planes_inplace(d_buf, rows, cols, d_tmp, bytes, st))
        fail("inplace repack failed");

    // Roundtrip q8_planes -> Q8_0 must match original bytes 100% identically.
    q8::unpack_planes_to_q8_0(d_buf, rows, cols, d_roundtrip, st);
    ck(cudaStreamSynchronize(st), "sync repack");
    const auto h_rt = d_download(d_roundtrip, bytes);
    if (std::memcmp(h_rt.data(), hwb.data(), bytes) != 0) fail("in-place q8_planes roundtrip byte mismatch");

    // GEMM parity: in-place q8_planes + transpose_scales vs direct raw Q8_0 must be bitwise identical.
    uint16_t* d_scales_t = d_alloc<uint16_t>(q8::scale_plane_bytes(rows, cols) / 2);
    const uint16_t* row_scales = reinterpret_cast<const uint16_t*>(d_buf + rows * cols);
    q8::transpose_scales(row_scales, rows, cols, d_scales_t, st);

    float* d_x = d_upload(hx);
    void* d_act = d_alloc<uint8_t>(q8::act_bytes(ntok, cols));
    q8::quantize_f32(d_x, ntok, cols, cols, d_act, st);
    float* d_y_pln = d_alloc<float>(static_cast<size_t>(ntok * rows));
    float* d_y_raw = d_alloc<float>(static_cast<size_t>(ntok * rows));

    if (!q8::gemm(reinterpret_cast<const int8_t*>(d_buf), d_scales_t, rows, cols, d_act, ntok, d_y_pln, rows,
                  q8::Epilogue::Store, st))
        fail("gemm on in-place q8_planes failed");
    if (!q8::gemm_q8_0(d_raw_orig, rows, cols, d_act, ntok, d_y_raw, rows, q8::Epilogue::Store, st))
        fail("gemm_q8_0 failed");
    ck(cudaStreamSynchronize(st), "sync repack gemm");

    const auto h_pln = d_download(d_y_pln, static_cast<size_t>(ntok * rows));
    const auto h_raw = d_download(d_y_raw, static_cast<size_t>(ntok * rows));
    if (std::memcmp(h_pln.data(), h_raw.data(), h_pln.size() * sizeof(float)) != 0)
        fail("in-place q8_planes GEMM not bitwise equal to direct Q8_0 GEMM");

    cudaFree(d_buf);
    cudaFree(d_raw_orig);
    cudaFree(d_tmp);
    cudaFree(d_roundtrip);
    cudaFree(d_scales_t);
    cudaFree(d_x);
    cudaFree(d_act);
    cudaFree(d_y_pln);
    cudaFree(d_y_raw);
    std::printf("[PASS] (b) In-place q8_planes repack roundtrip & bitwise parity (#2015)\n");
}

// ============================================================================
// Test (b2): q8_planes Decode MMVQ (single & fused 1..3 matrices, ncols=1..20)
// ============================================================================
void test_q8_planes_mmvq_decode(std::mt19937& rng, cudaStream_t st) {
    q8::warm_mmvq();
    const int ncols_list[] = {1, 2, 3, 4, 7, 8, 9, 15, 16, 20};
    const int k = 2048;
    const int n0 = 1024, n1 = 512, n2 = 256;
    const float s0 = 1.0f, s1 = 0.75f, s2 = 1.25f;

    std::vector<BlockQ8_0> wb0, wb1, wb2;
    make_q8_0(make_randn(static_cast<size_t>(n0) * k, rng, 0.5f), n0, k, wb0);
    make_q8_0(make_randn(static_cast<size_t>(n1) * k, rng, 0.5f), n1, k, wb1);
    make_q8_0(make_randn(static_cast<size_t>(n2) * k, rng, 0.5f), n2, k, wb2);

    const size_t b0 = q8::q8_planes_bytes(n0, k);
    const size_t b1 = q8::q8_planes_bytes(n1, k);
    const size_t b2 = q8::q8_planes_bytes(n2, k);
    uint8_t *d_raw0 = d_alloc<uint8_t>(b0), *d_raw1 = d_alloc<uint8_t>(b1), *d_raw2 = d_alloc<uint8_t>(b2);
    uint8_t *d_pln0 = d_alloc<uint8_t>(b0), *d_pln1 = d_alloc<uint8_t>(b1), *d_pln2 = d_alloc<uint8_t>(b2);
    uint8_t* d_tmp = d_alloc<uint8_t>(std::max({b0, b1, b2}));
    ck(cudaMemcpy(d_raw0, wb0.data(), b0, cudaMemcpyHostToDevice), "mmvq raw0");
    ck(cudaMemcpy(d_raw1, wb1.data(), b1, cudaMemcpyHostToDevice), "mmvq raw1");
    ck(cudaMemcpy(d_raw2, wb2.data(), b2, cudaMemcpyHostToDevice), "mmvq raw2");
    ck(cudaMemcpy(d_pln0, wb0.data(), b0, cudaMemcpyHostToDevice), "mmvq pln0");
    ck(cudaMemcpy(d_pln1, wb1.data(), b1, cudaMemcpyHostToDevice), "mmvq pln1");
    ck(cudaMemcpy(d_pln2, wb2.data(), b2, cudaMemcpyHostToDevice), "mmvq pln2");

    if (!q8::repack_q8_0_to_planes_inplace(d_pln0, n0, k, d_tmp, std::max({b0, b1, b2}), st) ||
        !q8::repack_q8_0_to_planes_inplace(d_pln1, n1, k, d_tmp, std::max({b0, b1, b2}), st) ||
        !q8::repack_q8_0_to_planes_inplace(d_pln2, n2, k, d_tmp, std::max({b0, b1, b2}), st)) {
        fail("mmvq decode test: inplace repack failed");
    }

    const int max_c = 20;
    const auto hx = make_randn(static_cast<size_t>(max_c) * k, rng, 0.7f);
    float* d_x = d_upload(hx);
    void* d_xq = d_alloc<uint8_t>(strata::kernels::native_q8_1_bytes(k, 1) * (size_t) max_c + 4096);
    float *d_ref0 = d_alloc<float>(static_cast<size_t>(max_c) * n0);
    float *d_ref1 = d_alloc<float>(static_cast<size_t>(max_c) * n1);
    float *d_ref2 = d_alloc<float>(static_cast<size_t>(max_c) * n2);
    float *d_got0 = d_alloc<float>(static_cast<size_t>(max_c) * n0);
    float *d_got1 = d_alloc<float>(static_cast<size_t>(max_c) * n1);
    float *d_got2 = d_alloc<float>(static_cast<size_t>(max_c) * n2);

    for (int nc : ncols_list) {
        strata::kernels::native_quantize_q8_1(d_x, d_xq, k * nc, 1, st);
        const size_t q8_col_bytes = strata::kernels::native_q8_1_bytes(k, 1);
        for (int off = 0; off < nc; off += 8) {
            const int chunk = std::min(8, nc - off);
            const uint8_t* xq_off = reinterpret_cast<const uint8_t*>(d_xq) + (size_t) off * q8_col_bytes;
            strata::kernels::native_mmvq(8, d_raw0, xq_off, d_ref0 + (size_t) off * n0, k, n0, chunk, st);
            strata::kernels::native_mmvq(8, d_raw1, xq_off, d_ref1 + (size_t) off * n1, k, n1, chunk, st);
            strata::kernels::native_mmvq(8, d_raw2, xq_off, d_ref2 + (size_t) off * n2, k, n2, chunk, st);
        }

        // Single-matrix mmvq (s0 == 1.0f)
        q8::mmvq(d_pln0, d_xq, d_got0, k, n0, nc, st, s0);
        ck(cudaStreamSynchronize(st), "sync mmvq single");
        const auto st_single = compare_vec(d_download(d_got0, static_cast<size_t>(nc) * n0),
                                           d_download(d_ref0, static_cast<size_t>(nc) * n0));
        const double rel_s = st_single.max_abs / std::max(st_single.max_ref, 1e-6);
        if (st_single.nans || st_single.cosine < 0.999999 || rel_s > 1e-4) {
            std::fprintf(stderr, "FAIL q8::mmvq single nc=%d: cos=%.8f rel=%.3e max=%.3e\n",
                         nc, st_single.cosine, rel_s, st_single.max_abs);
            std::exit(1);
        }

        // Fused 3-matrix mmvq_multi with non-unit scales
        const q8::DecodeMat mats[3] = {
            {d_pln0, d_got0, n0, s0},
            {d_pln1, d_got1, n1, s1},
            {d_pln2, d_got2, n2, s2},
        };
        q8::mmvq_multi(mats, 3, d_xq, k, nc, st);
        ck(cudaStreamSynchronize(st), "sync mmvq multi");

        auto check_scaled = [&](const float* d_g, const float* d_r, int n_out, float sc, int idx) {
            const auto hg = d_download(d_g, static_cast<size_t>(nc) * n_out);
            auto hr = d_download(d_r, static_cast<size_t>(nc) * n_out);
            if (sc != 1.0f) for (float& v : hr) v *= sc;
            const auto st_m = compare_vec(hg, hr);
            const double rel_m = st_m.max_abs / std::max(st_m.max_ref, 1e-6);
            if (st_m.nans || st_m.cosine < 0.999999 || rel_m > 1e-4) {
                std::fprintf(stderr, "FAIL q8::mmvq_multi[%d] nc=%d: cos=%.8f rel=%.3e max=%.3e\n",
                             idx, nc, st_m.cosine, rel_m, st_m.max_abs);
                std::exit(1);
            }
        };
        check_scaled(d_got0, d_ref0, n0, s0, 0);
        check_scaled(d_got1, d_ref1, n1, s1, 1);
        check_scaled(d_got2, d_ref2, n2, s2, 2);
    }

    // Verify 4-chain bitwise parity across DP4A (ncols=1,4) and TC (ncols=5,8,16) paths AND K=512 (sh_down shape).
    {
        strata::kernels::native_quantize_q8_1(d_x, d_xq, k * 16, 1, st);
        q8::mmvq(d_pln0, d_xq, d_got0, k, n0, 1, st, 1.0f);
        ck(cudaStreamSynchronize(st), "sync mmvq bit1");
        const auto h1 = d_download(d_got0, static_cast<size_t>(n0));
        for (int nc : {4, 5, 8, 16}) {
            q8::mmvq(d_pln0, d_xq, d_got0, k, n0, nc, st, 1.0f);
            ck(cudaStreamSynchronize(st), "sync mmvq bitN");
            const auto hn = d_download(d_got0, static_cast<size_t>(n0));  // col 0
            if (std::memcmp(h1.data(), hn.data(), h1.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL q8::mmvq bitwise 4-chain parity: nc=1 != nc=%d col0\n", nc);
                std::exit(1);
            }
        }
        // K=512, N=2048 (Qwen4 shared expert down projection shape)
        const int ks = 512, ns = 2048;
        std::vector<BlockQ8_0> wbs;
        make_q8_0(make_randn(static_cast<size_t>(ns) * ks, rng, 0.5f), ns, ks, wbs);
        const size_t bs = q8::q8_planes_bytes(ns, ks);
        uint8_t* d_rs = d_alloc<uint8_t>(bs);
        uint8_t* d_ps = d_alloc<uint8_t>(bs);
        uint8_t* d_ts = d_alloc<uint8_t>(bs);
        ck(cudaMemcpy(d_rs, wbs.data(), bs, cudaMemcpyHostToDevice), "mmvq sh_down raw");
        ck(cudaMemcpy(d_ps, wbs.data(), bs, cudaMemcpyHostToDevice), "mmvq sh_down pln");
        if (!q8::repack_q8_0_to_planes_inplace(d_ps, ns, ks, d_ts, bs, st)) fail("sh_down inplace repack failed");
        float* d_yref = d_alloc<float>(static_cast<size_t>(ns) * 8);
        float* d_ygot = d_alloc<float>(static_cast<size_t>(ns) * 8);
        for (int nc : {1, 4, 8}) {
            strata::kernels::native_quantize_q8_1(d_x, d_xq, ks * nc, 1, st);
            strata::kernels::native_mmvq(8, d_rs, d_xq, d_yref, ks, ns, nc, st);
            q8::mmvq(d_ps, d_xq, d_ygot, ks, ns, nc, st, 1.0f);
            ck(cudaStreamSynchronize(st), "sync sh_down");
            const auto st_s = compare_vec(d_download(d_ygot, static_cast<size_t>(ns) * nc),
                                          d_download(d_yref, static_cast<size_t>(ns) * nc));
            const double rel_sh = st_s.max_abs / std::max(st_s.max_ref, 1e-6);
            if (st_s.nans || st_s.cosine < 0.999999 || rel_sh > 1e-4) {
                std::fprintf(stderr, "FAIL q8::mmvq K=512 N=2048 nc=%d: cos=%.8f rel=%.3e\n", nc, st_s.cosine, rel_sh);
                std::exit(1);
            }
        }
        cudaFree(d_rs); cudaFree(d_ps); cudaFree(d_ts); cudaFree(d_yref); cudaFree(d_ygot);
    }

    cudaFree(d_raw0); cudaFree(d_raw1); cudaFree(d_raw2);
    cudaFree(d_pln0); cudaFree(d_pln1); cudaFree(d_pln2);
    cudaFree(d_tmp); cudaFree(d_x); cudaFree(d_xq);
    cudaFree(d_ref0); cudaFree(d_ref1); cudaFree(d_ref2);
    cudaFree(d_got0); cudaFree(d_got1); cudaFree(d_got2);
    std::printf("[PASS] (b2) q8_planes decode MMVQ (single & 3-mat fused, ncols=1..20, 4-chain bitwise & K=512)\n");
}

// ============================================================================
// Test (c): 64x64 Thin Prefill Kernel (81c623d4) vs FP32 reference
// ============================================================================
void test_thin_prefill(std::mt19937& rng, cudaStream_t st) {
    auto run_mode = [&](bool f16) {
        const int t = 131, k = 256;
        const int ns[3] = {128, 65, 33};
        const int64_t lds[3] = {132, 68, 36};
        const float scales[3] = {1.0f, 0.5f, 1.25f};
        const auto hxf = make_randn(static_cast<size_t>(t * k), rng, 0.7f);
        std::vector<uint16_t> hx16(hxf.size());
        std::vector<float> hx_q(hxf.size());
        for (size_t i = 0; i < hxf.size(); ++i) {
            if (f16) {
                const __half h = __float2half_rn(hxf[i]);
                std::memcpy(&hx16[i], &h, 2);
                hx_q[i] = __half2float(h);
            } else {
                const __nv_bfloat16 b = __float2bfloat16_rn(hxf[i]);
                std::memcpy(&hx16[i], &b, 2);
                hx_q[i] = __bfloat162float(b);
            }
        }
        uint16_t* d_x = d_upload(hx16);

        uint16_t* d_w[3] = {};
        float* d_y[3] = {};
        std::vector<std::vector<float>> ref(3);
        for (int s = 0; s < 3; ++s) {
            const auto hwf = make_randn(static_cast<size_t>(ns[s] * k), rng, 0.6f);
            std::vector<uint16_t> hw16(hwf.size());
            std::vector<float> hw_q(hwf.size());
            for (size_t i = 0; i < hwf.size(); ++i) {
                if (f16) {
                    const __half h = __float2half_rn(hwf[i]);
                    std::memcpy(&hw16[i], &h, 2);
                    hw_q[i] = __half2float(h);
                } else {
                    const __nv_bfloat16 b = __float2bfloat16_rn(hwf[i]);
                    std::memcpy(&hw16[i], &b, 2);
                    hw_q[i] = __bfloat162float(b);
                }
            }
            d_w[s] = d_upload(hw16);
            ref[s].assign(static_cast<size_t>(t * ns[s]), 0.0f);
            for (int r = 0; r < t; ++r) {
                for (int c = 0; c < ns[s]; ++c) {
                    double acc = 0.0;
                    for (int j = 0; j < k; ++j)
                        acc += static_cast<double>(hx_q[static_cast<size_t>(r * k + j)]) *
                               static_cast<double>(hw_q[static_cast<size_t>(c * k + j)]);
                    ref[s][static_cast<size_t>(r * ns[s] + c)] = static_cast<float>(acc * scales[s]);
                }
            }
            std::vector<float> y_init(static_cast<size_t>(t * lds[s]), 123.45f);
            d_y[s] = d_upload(y_init);
        }

        // beta = 0.0f (3-matrix single launch), then beta = 1.0f (doubles result).
        const ThinSeg segs[3] = {
            {d_w[0], d_y[0], ns[0], lds[0], scales[0]},
            {d_w[1], d_y[1], ns[1], lds[1], scales[1]},
            {d_w[2], d_y[2], ns[2], lds[2], scales[2]},
        };
        if (!DenseTc::thin_gemm(f16, d_x, segs, 3, t, k, 0.0f, st)) fail("thin_gemm beta=0 failed");
        if (!DenseTc::thin_gemm(f16, d_x, segs, 3, t, k, 1.0f, st)) fail("thin_gemm beta=1 failed");
        ck(cudaStreamSynchronize(st), "sync thin");

        for (int s = 0; s < 3; ++s) {
            const auto got = d_download(d_y[s], static_cast<size_t>(t * lds[s]));
            double max_abs = 0.0, max_ref = 0.0;
            for (int r = 0; r < t; ++r) {
                for (int c = 0; c < ns[s]; ++c) {
                    const float g = got[static_cast<size_t>(r * lds[s] + c)];
                    const float e = 2.0f * ref[s][static_cast<size_t>(r * ns[s] + c)];
                    if (!std::isfinite(g)) fail("NaN in thin_gemm");
                    max_abs = std::max(max_abs, static_cast<double>(std::fabs(g - e)));
                    max_ref = std::max(max_ref, static_cast<double>(std::fabs(e)));
                }
                for (int c = ns[s]; c < lds[s]; ++c) {
                    if (got[static_cast<size_t>(r * lds[s] + c)] != 123.45f) fail("OOB write in thin_gemm");
                }
            }
            const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
            if (rel > 5e-5) {
                std::fprintf(stderr, "FAIL thin_gemm (f16=%d seg=%d): rel=%.3e\n", (int) f16, s, rel);
                std::exit(1);
            }
            cudaFree(d_w[s]);
            cudaFree(d_y[s]);
        }
        cudaFree(d_x);
    };

    run_mode(false);  // BF16
    run_mode(true);   // FP16

    // DenseTc BF16 thin_prefill=1 vs =0 (cuBLAS) parity.
    {
        cublasHandle_t blas = nullptr;
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) fail("cublasCreate");
        cublasSetStream(blas, st);

        const int m = 160, k = 2048, n = 128;
        const auto hx = make_randn(static_cast<size_t>(m * k), rng, 0.5f);
        const auto hwf = make_randn(static_cast<size_t>(n * k), rng, 0.5f);
        std::vector<uint16_t> hwbf(hwf.size());
        for (size_t i = 0; i < hwf.size(); ++i) {
            const __nv_bfloat16 b = __float2bfloat16_rn(hwf[i]);
            std::memcpy(&hwbf[i], &b, 2);
        }
        float* d_x = d_upload(hx);
        uint16_t* d_w = d_upload(hwbf);
        float* d_y0 = d_alloc<float>(static_cast<size_t>(m * n));
        float* d_y1 = d_alloc<float>(static_cast<size_t>(m * n));

        DenseTc dtc;
        DenseTc::thin_override(0);
        if (!dtc.mul(blas, 30, d_w, k, n, d_x, d_y0, m, st)) fail("DenseTc BF16 cuBLAS failed");
        DenseTc::thin_override(1);
        if (!dtc.mul(blas, 30, d_w, k, n, d_x, d_y1, m, st)) fail("DenseTc BF16 thin failed");
        DenseTc::thin_override(-1);
        ck(cudaStreamSynchronize(st), "sync dtc thin");

        const auto st_cmp = compare_vec(d_download(d_y1, static_cast<size_t>(m * n)),
                                        d_download(d_y0, static_cast<size_t>(m * n)));
        if (st_cmp.nans || st_cmp.cosine < 0.999999 || st_cmp.max_abs > 5e-3) {
            std::fprintf(stderr, "FAIL DenseTc thin vs cuBLAS: cos=%.8f max_abs=%.3e\n",
                         st_cmp.cosine, st_cmp.max_abs);
            std::exit(1);
        }
        dtc.release();
        cudaFree(d_x);
        cudaFree(d_w);
        cudaFree(d_y0);
        cudaFree(d_y1);
        cublasDestroy(blas);
    }

    std::printf("[PASS] (c) 64x64 Thin Prefill Kernel (BF16/FP16, 3-seg, beta=0/1, DenseTc)\n");
}

// ============================================================================
// Test (d): QSA Prompt Block-Union (ULIMIT=2048) vs per-query warp TC across
//           FP16, Q8_0, NVFP4, including overflow > ULIMIT fallback (#1964)
// ============================================================================
void test_qsa_prompt_union(std::mt19937& rng, cudaStream_t st) {
    constexpr int dim = 256;
    constexpr int n_head = 16;
    constexpr int n_kv = 2;
    constexpr int width = n_kv * dim;
    constexpr int kv_rows = 4096;
    constexpr int rows = 35;  // non-multiple of 8 -> 5 tiles
    constexpr int sel_cap = 2051;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));

    const auto h_kf = make_randn(static_cast<size_t>(kv_rows * width), rng, 0.7f);
    const auto h_vf = make_randn(static_cast<size_t>(kv_rows * width), rng, 0.7f);
    float* d_kf = d_upload(h_kf);
    float* d_vf = d_upload(h_vf);

    // FP16 KV
    uint16_t* d_k16 = d_alloc<uint16_t>(static_cast<size_t>(kv_rows * width));
    uint16_t* d_v16 = d_alloc<uint16_t>(static_cast<size_t>(kv_rows * width));
    store_f16(d_kf, d_k16, width, 0, kv_rows, st);
    store_f16(d_vf, d_v16, width, 0, kv_rows, st);

    // Q8_0 KV (strided rs = 2 * width to exercise Kvq8::rs)
    const size_t rs_q8 = static_cast<size_t>(2 * width);
    int8_t* d_kq8_c = d_alloc<int8_t>(static_cast<size_t>(kv_rows * rs_q8));
    uint16_t* d_kq8_s = d_alloc<uint16_t>(static_cast<size_t>(kv_rows * (rs_q8 / 32)));
    int8_t* d_vq8_c = d_alloc<int8_t>(static_cast<size_t>(kv_rows * rs_q8));
    uint16_t* d_vq8_s = d_alloc<uint16_t>(static_cast<size_t>(kv_rows * (rs_q8 / 32)));
    store_q8(d_kf, d_kq8_c, d_kq8_s, width, 0, kv_rows, st, rs_q8);
    store_q8(d_vf, d_vq8_c, d_vq8_s, width, 0, kv_rows, st, rs_q8);
    const Kvq8 kq8{d_kq8_c, d_kq8_s, rs_q8, 0};
    const Kvq8 vq8{d_vq8_c, d_vq8_s, rs_q8, 0};

    // Unrotated NVFP4-G16 KV
    const size_t nv4_row_b = kv_nvfp4_bytes_per_row(n_kv, dim);
    uint8_t* d_k4 = d_alloc<uint8_t>(static_cast<size_t>(kv_rows * nv4_row_b));
    uint8_t* d_v4 = d_alloc<uint8_t>(static_cast<size_t>(kv_rows * nv4_row_b));
    q4_kv_store_nvfp4(d_kf, d_vf, d_k4, d_v4, n_kv, dim, 0, kv_rows, st, 0);

    // Build realistic overlapping 4-cell block selections for rows:
    //  - Tile 0 (q 0..7): shared ~256 blocks (union ~320 blocks <= cap)
    //  - Tile 1 (q 8..15): disjoint blocks per query (~100 unique blocks/q -> union ~800 blocks -> overflows cap=200!)
    //  - Tile 2 (q 16..23): empty queries mixed with partial-block tails (tests sel_count==0 + incomplete 4-cell tail)
    //  - Tile 3..4 (q 24..34): dense 512 blocks + tail (2051 cells, realistic Qwen4 top_k=2048!)
    std::vector<int32_t> h_ids(static_cast<size_t>(rows * sel_cap), 0);
    std::vector<int32_t> h_cnt(rows, 0);
    for (int q = 0; q < rows; ++q) {
        std::vector<int32_t> cells;
        if (q < 8) {
            for (int b = 0; b < 60; ++b)
                for (int j = 0; j < 4; ++j) cells.push_back((b * 3 + (q & 3)) * 4 + j);
            cells.push_back(4000 + (q % 3));
        } else if (q < 16) {
            const int base_b = (q - 8) * 40;
            for (int b = 0; b < 40; ++b)
                for (int j = 0; j < 4; ++j) cells.push_back((base_b + b) * 4 + j);
        } else if (q < 24) {
            if (q == 16 || q == 20) {
                // empty query (sel_count == 0)
            } else {
                for (int b = 0; b < 12; ++b)
                    for (int j = 0; j < 4; ++j) cells.push_back((b * 2) * 4 + j);
                cells.push_back(2001);
            }
        } else {
            for (int b = 0; b < 512; ++b)
                for (int j = 0; j < 4; ++j) cells.push_back((b + (q - 24)) * 4 + j);
            for (int j = 0; j < 3; ++j) cells.push_back(4090 + j);
        }
        std::sort(cells.begin(), cells.end());
        cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
        if (static_cast<int>(cells.size()) > sel_cap) cells.resize(sel_cap);
        h_cnt[q] = static_cast<int32_t>(cells.size());
        std::memcpy(h_ids.data() + static_cast<size_t>(q) * sel_cap, cells.data(), cells.size() * sizeof(int32_t));
    }

    const auto h_q = make_randn(static_cast<size_t>(rows * n_head * dim), rng, 0.8f);
    const auto h_qg = make_randn(static_cast<size_t>(rows * n_head * 2 * dim), rng, 0.7f);
    float* d_q = d_upload(h_q);
    float* d_qg = d_upload(h_qg);
    int32_t* d_ids = d_upload(h_ids);
    int32_t* d_cnt = d_upload(h_cnt);

    const size_t part_floats = 8ull << 20;  // 32 MiB scratch
    float* d_part = d_alloc<float>(part_floats);
    const size_t out_n = static_cast<size_t>(rows * n_head * dim);
    const size_t q8_b = static_cast<size_t>(rows) * strata::kernels::native_q8_1_bytes(n_head * dim);
    float* d_out_ref = d_alloc<float>(out_n);
    float* d_out_u = d_alloc<float>(out_n);
    uint8_t* d_q8_ref = d_alloc<uint8_t>(q8_b);
    uint8_t* d_q8_u = d_alloc<uint8_t>(q8_b);

    q4_qsa_v3_override(1);
    const char* names[3] = {"FP16", "Q8_0", "NVFP4"};
    const int caps[2] = {2048, 200};  // 2048 = normal union; 200 = forces Tile 1 & 3..4 overflow fallback!

    for (int kv = 0; kv < 3; ++kv) {
        for (int cap_lim : caps) {
            for (int ep = 0; ep < 3; ++ep) {
                // ep=0: unfused out; ep=1: fused gate out; ep=2: fused gate + Q8_1 (out=nullptr)
                const float* qg_ptr = (ep > 0) ? d_qg : nullptr;
                void* q8_ref_ptr = (ep == 2) ? d_q8_ref : nullptr;
                void* q8_u_ptr = (ep == 2) ? d_q8_u : nullptr;
                float* out_ref_ptr = (ep == 2) ? nullptr : d_out_ref;
                float* out_u_ptr = (ep == 2) ? nullptr : d_out_u;

                ck(cudaMemsetAsync(d_out_ref, 0x5a, out_n * sizeof(float), st), "memset ref");
                ck(cudaMemsetAsync(d_out_u, 0x5a, out_n * sizeof(float), st), "memset u");
                ck(cudaMemsetAsync(d_q8_ref, 0x5a, q8_b, st), "memset q8 ref");
                ck(cudaMemsetAsync(d_q8_u, 0x5a, q8_b, st), "memset q8 u");

                auto run_v3 = [&](float* out_p, void* q8_p) {
                    const bool ok = (kv == 0)
                        ? q4_qsa_attend_v3(d_q, d_k16, d_v16, Kvq8{}, Kvq8{}, nullptr, nullptr, d_ids, sel_cap, d_cnt,
                                           out_p, d_part, part_floats, dim, n_head, n_kv, rows, scale, 0, st, qg_ptr, q8_p)
                        : (kv == 1)
                        ? q4_qsa_attend_v3(d_q, nullptr, nullptr, kq8, vq8, nullptr, nullptr, d_ids, sel_cap, d_cnt,
                                           out_p, d_part, part_floats, dim, n_head, n_kv, rows, scale, 0, st, qg_ptr, q8_p)
                        : q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, d_k4, d_v4, d_ids, sel_cap, d_cnt,
                                           out_p, d_part, part_floats, dim, n_head, n_kv, rows, scale, 0, st, qg_ptr, q8_p);
                    if (!ok) fail("q4_qsa_attend_v3 returned false");
                };

                q4_qsa_union_override(0);
                run_v3(out_ref_ptr, q8_ref_ptr);

                q4_qsa_union_override(1);
                q4_qsa_union_set_cap(cap_lim);
                run_v3(out_u_ptr, q8_u_ptr);
                ck(cudaStreamSynchronize(st), "sync qsa union");

                std::vector<float> got, ref;
                if (ep < 2) {
                    got = d_download(d_out_u, out_n);
                    ref = d_download(d_out_ref, out_n);
                } else {
                    got = dequant_q8_1_bytes(d_download(d_q8_u, q8_b), out_n);
                    ref = dequant_q8_1_bytes(d_download(d_q8_ref, q8_b), out_n);
                }
                const auto s = compare_vec(got, ref);
                const double tol = (ep == 2) ? 2.5e-2 : 3e-3;
                if (s.nans > 0 || s.cosine < 0.9999 || s.max_abs > tol) {
                    std::fprintf(stderr, "FAIL QSA Union (%s cap=%d ep=%d): nans=%d cos=%.7f max_abs=%.4e\n",
                                 names[kv], cap_lim, ep, s.nans, s.cosine, s.max_abs);
                    std::exit(1);
                }
            }
        }
    }

    q4_qsa_union_set_cap(0);
    q4_qsa_union_override(-1);
    q4_qsa_v3_override(-1);

    cudaFree(d_kf);
    cudaFree(d_vf);
    cudaFree(d_k16);
    cudaFree(d_v16);
    cudaFree(d_kq8_c);
    cudaFree(d_kq8_s);
    cudaFree(d_vq8_c);
    cudaFree(d_vq8_s);
    cudaFree(d_k4);
    cudaFree(d_v4);
    cudaFree(d_q);
    cudaFree(d_qg);
    cudaFree(d_ids);
    cudaFree(d_cnt);
    cudaFree(d_part);
    cudaFree(d_out_ref);
    cudaFree(d_out_u);
    cudaFree(d_q8_ref);
    cudaFree(d_q8_u);
    std::printf("[PASS] (d) QSA Prompt Block-Union (FP16/Q8_0/NVFP4, fused gate+Q8_1, overflow fallback)\n");
}

// ============================================================================
// Test (e): INT8 KV Finite-Scale Guard (#1999) — write clamp & read 0-NaN guard
// ============================================================================
void test_kv_q8_finite_scale_guard(std::mt19937& rng, cudaStream_t st) {
    constexpr int n_head = 16, n_kv = 2, dim = 256, width = n_kv * dim;
    constexpr int kv_rows = 32;

    // Part 1: Extreme outliers (1e8, -1e8, +inf, -inf, NaN) mixed with zeros and normal values.
    std::vector<float> hx(static_cast<size_t>(kv_rows * width), 0.0f);
    for (int r = 0; r < kv_rows; ++r) {
        for (int c = 0; c < width; ++c) hx[static_cast<size_t>(r * width + c)] = randn(rng, 0.5f);
    }
    // Row 0 block 0: 1e8 outlier + zeros
    for (int j = 0; j < 32; ++j) hx[j] = 0.0f;
    hx[0] = 1.0e8f;
    hx[1] = -1.0e8f;
    // Row 1 block 0: +inf / -inf + zeros
    for (int j = 0; j < 32; ++j) hx[width + j] = 0.0f;
    hx[width + 0] = std::numeric_limits<float>::infinity();
    hx[width + 5] = -std::numeric_limits<float>::infinity();
    // Row 2 block 0: NaN + finite
    hx[2 * width + 0] = std::numeric_limits<float>::quiet_NaN();
    hx[2 * width + 1] = 2.5f;
    // Row 3 block 0: exact FP16-max boundary (65504.0f)
    for (int j = 0; j < 32; ++j) hx[3 * width + j] = 0.0f;
    hx[3 * width + 0] = 65504.0f;
    hx[3 * width + 1] = -65504.0f;

    float* d_x = d_upload(hx);
    int8_t* d_c = d_alloc<int8_t>(static_cast<size_t>(kv_rows * width));
    uint16_t* d_s = d_alloc<uint16_t>(static_cast<size_t>(kv_rows * (width / 32)));
    int8_t* d_c_i8 = d_alloc<int8_t>(static_cast<size_t>(kv_rows * width));
    uint16_t* d_s_i8 = d_alloc<uint16_t>(static_cast<size_t>(kv_rows * (width / 32)));
    uint16_t* d_f16 = d_alloc<uint16_t>(static_cast<size_t>(kv_rows * width));

    store_q8(d_x, d_c, d_s, width, 0, kv_rows, st);
    store_int8(d_x, d_c_i8, d_s_i8, n_kv, dim, 0, kv_rows, st);
    dequant_int8_to_f16(d_c_i8, d_s_i8, d_f16, static_cast<int64_t>(kv_rows) * (width / 32), st);
    ck(cudaStreamSynchronize(st), "sync #1999 write");

    auto check_finite_scales = [](const std::vector<uint16_t>& sc, const char* tag) {
        for (size_t i = 0; i < sc.size(); ++i) {
            if ((sc[i] & 0x7c00u) == 0x7c00u) {
                std::fprintf(stderr, "FAIL #1999 (%s): non-finite scale 0x%04x at %zu\n", tag, sc[i], i);
                std::exit(1);
            }
            const float f = __half2float(__ushort_as_half(sc[i]));
            if (!std::isfinite(f) || f > 515.5f) {
                std::fprintf(stderr, "FAIL #1999 (%s): scale %.3f exceeds 515.5 at %zu\n", tag, f, i);
                std::exit(1);
            }
        }
    };
    check_finite_scales(d_download(d_s, static_cast<size_t>(kv_rows * (width / 32))), "store_q8");
    check_finite_scales(d_download(d_s_i8, static_cast<size_t>(kv_rows * (width / 32))), "store_int8");

    const auto h_f16 = d_download(d_f16, static_cast<size_t>(kv_rows * width));
    for (size_t i = 0; i < h_f16.size(); ++i) {
        if ((h_f16[i] & 0x7c00u) == 0x7c00u) {
            std::fprintf(stderr, "FAIL #1999 dequant_int8_to_f16: non-finite half 0x%04x at %zu\n", h_f16[i], i);
            std::exit(1);
        }
    }

    // Part 2: Inject corrupted non-finite scales (+inf = 0x7c00, -inf = 0xfc00, NaN = 0x7e00) with code=0
    // and verify ALL Q8 KV read paths (dequant_int8_to_f16, attend, QSA prompt warp, QSA prompt union,
    // verify_attn, attn_chunk_v2) produce 0 NaN and 0 inf!
    std::vector<uint16_t> h_corrupt_s = d_download(d_s, static_cast<size_t>(kv_rows * (width / 32)));
    std::vector<int8_t> h_corrupt_c = d_download(d_c, static_cast<size_t>(kv_rows * width));
    for (int j = 0; j < 32; ++j) h_corrupt_c[j] = 0;
    h_corrupt_s[0] = 0x7c00u;  // +inf scale with 0 codes -> 0 * inf = NaN if unguarded!
    h_corrupt_s[1] = 0xfc00u;  // -inf scale
    h_corrupt_s[2] = 0x7e00u;  // NaN scale
    ck(cudaMemcpy(d_c, h_corrupt_c.data(), h_corrupt_c.size(), cudaMemcpyHostToDevice), "upload corrupt c");
    ck(cudaMemcpy(d_s, h_corrupt_s.data(), h_corrupt_s.size() * 2, cudaMemcpyHostToDevice), "upload corrupt s");

    dequant_int8_to_f16(d_c, d_s, d_f16, static_cast<int64_t>(kv_rows) * (width / 32), st);
    ck(cudaStreamSynchronize(st), "sync corrupt dequant");
    for (uint16_t b : d_download(d_f16, static_cast<size_t>(kv_rows * width))) {
        if ((b & 0x7c00u) == 0x7c00u) fail("#1999 corrupt-scale dequant_int8_to_f16 produced NaN/inf");
    }

    const int nq = 24;
    const auto h_q = make_randn(static_cast<size_t>(nq * n_head * dim), rng, 0.5f);
    float* d_q = d_upload(h_q);
    float* d_out = d_alloc<float>(static_cast<size_t>(nq * n_head * dim));
    float* d_part = d_alloc<float>(4ull << 20);
    std::vector<int32_t> h_ids(static_cast<size_t>(nq * kv_rows));
    std::vector<int32_t> h_cnt(nq, kv_rows);
    for (int r = 0; r < nq; ++r)
        for (int c = 0; c < kv_rows; ++c) h_ids[static_cast<size_t>(r * kv_rows + c)] = c;
    int32_t* d_ids = d_upload(h_ids);
    int32_t* d_cnt = d_upload(h_cnt);
    const Kvq8 kq{d_c, d_s, static_cast<size_t>(width), 0};
    const float sc = 1.0f / std::sqrt(static_cast<float>(dim));

    auto check_out_finite = [&](int rows_chk, const char* tag) {
        ck(cudaStreamSynchronize(st), tag);
        const auto ho = d_download(d_out, static_cast<size_t>(rows_chk * n_head * dim));
        for (float v : ho) {
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "FAIL #1999 corrupt-scale %s produced non-finite output\n", tag);
                std::exit(1);
            }
        }
    };

    q4_qsa_v3_override(1);
    // 1) verify_attn (rows=4 <= 16)
    if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, kq, kq, nullptr, nullptr, d_ids, kv_rows, d_cnt, d_out, d_part,
                          4ull << 20, dim, n_head, n_kv, 4, sc, 0, st))
        fail("#1999 verify_attn launch");
    check_out_finite(4, "verify_attn");

    // 2) attn_chunk_v2 (mode=2, rows=4 <= 16)
    q4_qsa_v3_override(2);
    if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, kq, kq, nullptr, nullptr, d_ids, kv_rows, d_cnt, d_out, d_part,
                          4ull << 20, dim, n_head, n_kv, 4, sc, 0, st))
        fail("#1999 attn_chunk_v2 launch");
    check_out_finite(4, "attn_chunk_v2");

    // 3) prompt_attn_warp_kernel (rows=24 > 16, union=0)
    q4_qsa_v3_override(1);
    q4_qsa_union_override(0);
    if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, kq, kq, nullptr, nullptr, d_ids, kv_rows, d_cnt, d_out, d_part,
                          4ull << 20, dim, n_head, n_kv, nq, sc, 0, st))
        fail("#1999 prompt_warp launch");
    check_out_finite(nq, "prompt_warp");

    // 4) q4_qsa_prompt_union_kernel (rows=24 > 16, union=1)
    q4_qsa_union_override(1);
    if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, kq, kq, nullptr, nullptr, d_ids, kv_rows, d_cnt, d_out, d_part,
                          4ull << 20, dim, n_head, n_kv, nq, sc, 0, st))
        fail("#1999 prompt_union launch");
    check_out_finite(nq, "prompt_union");

    // 5) kernels.cu attend() over Kvq8
    attend(d_q, nullptr, nullptr, kv_rows - 1, 1, d_part, 1, d_out, dim, n_head, n_kv, sc, st,
           0, 0, false, nullptr, 0, 0, kq, kq, nullptr, 4ull << 20);
    check_out_finite(1, "kernels::attend Kvq8");

    q4_qsa_union_override(-1);
    q4_qsa_v3_override(-1);

    cudaFree(d_x);
    cudaFree(d_c);
    cudaFree(d_s);
    cudaFree(d_c_i8);
    cudaFree(d_s_i8);
    cudaFree(d_f16);
    cudaFree(d_q);
    cudaFree(d_out);
    cudaFree(d_part);
    cudaFree(d_ids);
    cudaFree(d_cnt);
    std::printf("[PASS] (e) INT8 KV Finite-Scale Guard (#1999: outlier clamp + corrupt inf/NaN read 0-NaN)\n");
}

// Optional microbenchmark mode (--bench) for tuning 128x128 vs 64x64 vs i8m_kernel on RTX 4090 D.
void run_microbench(std::mt19937& rng, cudaStream_t st) {
    struct Shape {
        const char* name;
        int m, n, k;
    };
    const Shape shapes[] = {
        {"attn_qkv_gate [1024x12288x2048]", 1024, 12288, 2048},
        {"attn_q        [1024x 8192x2048]", 1024, 8192, 2048},
        {"ssm_out       [1024x 2048x4096]", 1024, 2048, 4096},
        {"hc_down_inj   [1024x  260x8192]", 1024, 260, 8192},
        {"hc_up         [1024x 8192x 256]", 1024, 8192, 256},
        {"wk/wv/shexp   [1024x  512x2048]", 1024, 512, 2048},
        {"beta_alpha    [1024x   64x2048]", 1024, 64, 2048},
    };
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");
    constexpr int WARM = 10, ITERS = 50;

    std::printf("\n--- W8A8 Q8_0 Microbench (us/call, includes quantize) ---\n");
    for (const auto& s : shapes) {
        std::vector<BlockQ8_0> wb;
        make_q8_0(make_randn(static_cast<size_t>(s.n) * s.k, rng, 0.5f), s.n, s.k, wb);
        float* d_x = d_upload(make_randn(static_cast<size_t>(s.m) * s.k, rng, 0.7f));
        BlockQ8_0* d_w = d_upload(wb);
        float* d_y = d_alloc<float>(static_cast<size_t>(s.m) * s.n);
        void* d_act = d_alloc<uint8_t>(q8::act_bytes(s.m, s.k));
        void* d_i8x = d_alloc<uint8_t>(static_cast<size_t>(s.m) * s.k + static_cast<size_t>(s.m) * (s.k / 32) * 8);
        int32_t h_b[2] = {0, s.m};
        int32_t* d_b = d_alloc<int32_t>(2);
        ck(cudaMemcpy(d_b, h_b, sizeof(h_b), cudaMemcpyHostToDevice), "b");

        auto bench_fn = [&](auto fn) {
            for (int i = 0; i < WARM; ++i) fn();
            ck(cudaEventRecord(e0, st), "rec0");
            for (int i = 0; i < ITERS; ++i) fn();
            ck(cudaEventRecord(e1, st), "rec1");
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            return (ms * 1000.0f) / ITERS;
        };

        const float us_i8m = bench_fn([&]() {
            strata::kernels::gemm_iq_i8_quantize(d_x, nullptr, s.k, s.m, s.k, d_i8x, st);
            strata::kernels::gemm_iq_i8_grouped(8, d_w, wb.size() * 34, s.n, s.k, d_i8x, s.m, d_b, 1, s.m,
                                                nullptr, d_y, s.n, st, nullptr, nullptr);
        });
        q8::set_tile_hint(q8::TileHint::Tile64);
        const float us_64 = bench_fn([&]() {
            q8::quantize_f32(d_x, s.m, s.k, s.k, d_act, st);
            q8::gemm_q8_0(d_w, s.n, s.k, d_act, s.m, d_y, s.n, q8::Epilogue::Store, st);
        });
        q8::set_tile_hint(q8::TileHint::Tile128);
        const float us_128 = bench_fn([&]() {
            q8::quantize_f32(d_x, s.m, s.k, s.k, d_act, st);
            q8::gemm_q8_0(d_w, s.n, s.k, d_act, s.m, d_y, s.n, q8::Epilogue::Store, st);
        });
        q8::set_tile_hint(q8::TileHint::Auto);
        int8_t* d_wc = d_alloc<int8_t>(static_cast<size_t>(s.n) * s.k);
        uint16_t* d_ws = d_alloc<uint16_t>(q8::scale_plane_bytes(s.n, s.k) / sizeof(uint16_t));
        q8::from_q8_0(d_w, 0, s.n, s.k, d_wc, d_ws, st);
        ck(cudaStreamSynchronize(st), "from_q8_0 bench");
        const float us_pln = bench_fn([&]() {
            q8::quantize_f32(d_x, s.m, s.k, s.k, d_act, st);
            q8::gemm(d_wc, d_ws, s.n, s.k, d_act, s.m, d_y, s.n, q8::Epilogue::Store, st);
        });
        cudaFree(d_wc);
        cudaFree(d_ws);

        std::printf("  %s: i8m=%6.1f us | q8_64=%6.1f (%.2fx) | q8_128=%6.1f (%.2fx) | planes=%6.1f (%.2fx)\n",
                    s.name, us_i8m, us_64, us_i8m / us_64, us_128, us_i8m / us_128, us_pln, us_i8m / us_pln);
        cudaFree(d_x);
        cudaFree(d_w);
        cudaFree(d_y);
        cudaFree(d_act);
        cudaFree(d_i8x);
        cudaFree(d_b);
    }

    // Fused 2-segment lin_pair microbench (wk+wv & wqkv+wz) vs 2x i8m calls (how engine.cpp lin_pair runs baseline).
    struct PairShape {
        const char* name;
        int m, n1, n2, k;
    };
    const PairShape pairs[] = {
        {"pair wk+wv   [1024x(512+512)x2048] ", 1024, 512, 512, 2048},
        {"pair wqkv+wz [1024x(8192+4096)x2048]", 1024, 8192, 4096, 2048},
    };
    for (const auto& ps : pairs) {
        std::vector<BlockQ8_0> wb1, wb2;
        make_q8_0(make_randn(static_cast<size_t>(ps.n1) * ps.k, rng, 0.5f), ps.n1, ps.k, wb1);
        make_q8_0(make_randn(static_cast<size_t>(ps.n2) * ps.k, rng, 0.5f), ps.n2, ps.k, wb2);
        float* d_x = d_upload(make_randn(static_cast<size_t>(ps.m) * ps.k, rng, 0.7f));
        BlockQ8_0* d_w1 = d_upload(wb1);
        BlockQ8_0* d_w2 = d_upload(wb2);
        float* d_y1 = d_alloc<float>(static_cast<size_t>(ps.m) * ps.n1);
        float* d_y2 = d_alloc<float>(static_cast<size_t>(ps.m) * ps.n2);
        void* d_act = d_alloc<uint8_t>(q8::act_bytes(ps.m, ps.k));
        void* d_i8x = d_alloc<uint8_t>(static_cast<size_t>(ps.m) * ps.k + static_cast<size_t>(ps.m) * (ps.k / 32) * 8);
        int32_t h_b[2] = {0, ps.m};
        int32_t* d_b = d_alloc<int32_t>(2);
        ck(cudaMemcpy(d_b, h_b, sizeof(h_b), cudaMemcpyHostToDevice), "pb");
        auto bench_fn = [&](auto fn) {
            for (int i = 0; i < WARM; ++i) fn();
            ck(cudaEventRecord(e0, st), "rec0");
            for (int i = 0; i < ITERS; ++i) fn();
            ck(cudaEventRecord(e1, st), "rec1");
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            return (ms * 1000.0f) / ITERS;
        };
        const float us_i8m2 = bench_fn([&]() {
            strata::kernels::gemm_iq_i8_quantize(d_x, nullptr, ps.k, ps.m, ps.k, d_i8x, st);
            strata::kernels::gemm_iq_i8_grouped(8, d_w1, wb1.size() * 34, ps.n1, ps.k, d_i8x, ps.m, d_b, 1, ps.m,
                                                nullptr, d_y1, ps.n1, st, nullptr, nullptr);
            strata::kernels::gemm_iq_i8_quantize(d_x, nullptr, ps.k, ps.m, ps.k, d_i8x, st);
            strata::kernels::gemm_iq_i8_grouped(8, d_w2, wb2.size() * 34, ps.n2, ps.k, d_i8x, ps.m, d_b, 1, ps.m,
                                                nullptr, d_y2, ps.n2, st, nullptr, nullptr);
        });
        const q8::Q80Segment segs[2] = {{d_w1, ps.n1, d_y1, ps.n1, 1.0f}, {d_w2, ps.n2, d_y2, ps.n2, 1.0f}};
        const float us_pair = bench_fn([&]() {
            q8::quantize_f32(d_x, ps.m, ps.k, ps.k, d_act, st);
            q8::gemm_q8_0_segmented(segs, 2, ps.k, d_act, ps.m, q8::Epilogue::Store, st);
        });
        std::printf("  %s: 2x_i8m=%6.1f us | fused_q8=%6.1f (%.2fx)\n",
                    ps.name, us_i8m2, us_pair, us_i8m2 / us_pair);
        cudaFree(d_x);
        cudaFree(d_w1);
        cudaFree(d_w2);
        cudaFree(d_y1);
        cudaFree(d_y2);
        cudaFree(d_act);
        cudaFree(d_i8x);
        cudaFree(d_b);
    }

    // Decode MMVQ microbench: q8_planes mmvq / mmvq_multi vs native_mmvq across ncols = 1, 4, 8, 16
    std::printf("\n--- Decode MMVQ Microbench (q8_planes vs raw Q8_0 native_mmvq) ---\n");
    {
        const int k = 2048;
        const int n_big = 8192, n_small = 2048;
        std::vector<BlockQ8_0> wb_a, wb_b;
        make_q8_0(make_randn(static_cast<size_t>(n_big) * k, rng, 0.5f), n_big, k, wb_a);
        make_q8_0(make_randn(static_cast<size_t>(n_small) * k, rng, 0.5f), n_small, k, wb_b);
        const size_t ba = q8::q8_planes_bytes(n_big, k);
        const size_t bb = q8::q8_planes_bytes(n_small, k);
        uint8_t *d_ra = d_alloc<uint8_t>(ba), *d_pa = d_alloc<uint8_t>(ba);
        uint8_t *d_rb = d_alloc<uint8_t>(bb), *d_pb = d_alloc<uint8_t>(bb);
        uint8_t* d_tmp = d_alloc<uint8_t>(ba);
        ck(cudaMemcpy(d_ra, wb_a.data(), ba, cudaMemcpyHostToDevice), "db ra");
        ck(cudaMemcpy(d_pa, wb_a.data(), ba, cudaMemcpyHostToDevice), "db pa");
        ck(cudaMemcpy(d_rb, wb_b.data(), bb, cudaMemcpyHostToDevice), "db rb");
        ck(cudaMemcpy(d_pb, wb_b.data(), bb, cudaMemcpyHostToDevice), "db pb");
        q8::repack_q8_0_to_planes_inplace(d_pa, n_big, k, d_tmp, ba, st);
        q8::repack_q8_0_to_planes_inplace(d_pb, n_small, k, d_tmp, ba, st);
        float* d_x = d_upload(make_randn(16u * k, rng, 0.7f));
        void* d_xq = d_alloc<uint8_t>(strata::kernels::native_q8_1_bytes(k, 1) * 16u + 4096);
        float *d_ya = d_alloc<float>(16u * n_big), *d_yb = d_alloc<float>(16u * n_small);
        q8::warm_mmvq();
        const size_t q8_col_b = strata::kernels::native_q8_1_bytes(k, 1);
        for (int nc : {1, 4, 8, 16}) {
            strata::kernels::native_quantize_q8_1(d_x, d_xq, k * nc, 1, st);
            auto bench_fn = [&](auto fn) {
                for (int i = 0; i < WARM; ++i) fn();
                ck(cudaEventRecord(e0, st), "rec0");
                for (int i = 0; i < ITERS; ++i) fn();
                ck(cudaEventRecord(e1, st), "rec1");
                ck(cudaEventSynchronize(e1), "sync");
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                return (ms * 1000.0f) / ITERS;
            };
            const float us_raw = bench_fn([&]() {
                for (int off = 0; off < nc; off += 8) {
                    const int ch = std::min(8, nc - off);
                    strata::kernels::native_mmvq(8, d_ra, reinterpret_cast<const uint8_t*>(d_xq) + (size_t) off * q8_col_b,
                                                 d_ya + (size_t) off * n_big, k, n_big, ch, st);
                }
            });
            const float us_pln = bench_fn([&]() {
                q8::mmvq(d_pa, d_xq, d_ya, k, n_big, nc, st, 1.0f);
            });
            const q8::DecodeMat pair[2] = {{d_pa, d_ya, n_big, 1.0f}, {d_pb, d_yb, n_small, 1.0f}};
            const float us_raw2 = bench_fn([&]() {
                for (int off = 0; off < nc; off += 8) {
                    const int ch = std::min(8, nc - off);
                    const uint8_t* xqo = reinterpret_cast<const uint8_t*>(d_xq) + (size_t) off * q8_col_b;
                    strata::kernels::native_mmvq(8, d_ra, xqo, d_ya + (size_t) off * n_big, k, n_big, ch, st);
                    strata::kernels::native_mmvq(8, d_rb, xqo, d_yb + (size_t) off * n_small, k, n_small, ch, st);
                }
            });
            const float us_pln2 = bench_fn([&]() {
                q8::mmvq_multi(pair, 2, d_xq, k, nc, st);
            });
            std::printf("  decode nc=%2d [8192x2048]: raw=%5.1f us | q8p=%5.1f us (%.2fx) | pair[+2048]: raw=%5.1f us | q8p=%5.1f us (%.2fx)\n",
                        nc, us_raw, us_pln, us_raw / us_pln, us_raw2, us_pln2, us_raw2 / us_pln2);
        }
        cudaFree(d_ra); cudaFree(d_pa); cudaFree(d_rb); cudaFree(d_pb);
        cudaFree(d_tmp); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_ya); cudaFree(d_yb);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

}  // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("prefill_q8_gemm_test: no CUDA GPU (SKIP)\n");
        return 77;
    }
    if (!q8::q8_tc_device_supported()) {
        std::printf("prefill_q8_gemm_test: GPU < SM80 (SKIP)\n");
        return 77;
    }
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(20261209u);

    test_w8a8_q8_gemm(rng, st);
    test_inplace_q8_planes_repack(rng, st);
    test_q8_planes_mmvq_decode(rng, st);
    test_thin_prefill(rng, st);
    test_qsa_prompt_union(rng, st);
    test_kv_q8_finite_scale_guard(rng, st);
    if (do_bench) run_microbench(rng, st);

    ck(cudaStreamDestroy(st), "destroy stream");
    std::printf("prefill_q8_gemm_test: ALL PASS\n");
    return 0;
}
