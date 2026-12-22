// src/poly/qsa_gdn_opt_test.cu - Standalone GPU parity test suite for Track P2-C opt-in kernels:
//   1. STRATA_QSA_V3: QSA v3 warp TC prompt attention + TC verify_attn / attn_chunk_v2 (FP16/Q8_0/NVFP4) + fused gate/Q8_1
//   2. STRATA_POLY_FDEC_XOR: XOR-swizzled HD=256 NTL=1/2 dense GQA decode (FP16/Q8_0/NVFP4) + ml_out merge
//   3. STRATA_POLY_GDN_PROMPT: NInfer-style fused chunk-16 GDN prompt recurrence (HV=32/48, sigmoid/SiLU, strided inputs)
//   4. STRATA_QSA_SELECT_V2: Register/BF16/3xTF32 QSA scoring + partitioned prompt top-k + cluster/reg/wide decode top-k
#include "fattn.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace strata::poly;

namespace {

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

// Deterministic cross-platform RNG (Box-Muller from raw mt19937 output).
double u01(std::mt19937& rng) { return (rng() + 0.5) / 4294967296.0; }
float randn(std::mt19937& rng, float sd = 1.0f) {
    const double u = u01(rng), v = u01(rng);
    return (float) (sd * std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
}

std::vector<float> make_randn(size_t n, std::mt19937& rng, float sd = 1.0f) {
    std::vector<float> out(n);
    for (float& x : out) x = randn(rng, sd);
    return out;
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

struct DiffStats {
    float max_abs = 0.0f;
    float max_ref = 0.0f;
    double cosine = 1.0;
    int nans = 0;
};

DiffStats compare_vec(const std::vector<float>& got, const std::vector<float>& ref) {
    DiffStats s{};
    if (got.size() != ref.size()) fail("size mismatch in compare_vec");
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++s.nans;
            continue;
        }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > s.max_abs) s.max_abs = d;
        const float ar = std::fabs(ref[i]);
        if (ar > s.max_ref) s.max_ref = ar;
        dot += (double) got[i] * ref[i];
        ng += (double) got[i] * got[i];
        nr += (double) ref[i] * ref[i];
    }
    if (ng > 0.0 && nr > 0.0) s.cosine = dot / std::sqrt(ng * nr);
    return s;
}

// Reconstruct Q8_1 blocks (block_q8_1: half2 ds + int8_t qs[32], 36 bytes per 32 floats) to float for parity check.
std::vector<float> dequant_q8_1_bytes(const std::vector<uint8_t>& buf, size_t n_floats) {
    std::vector<float> out(n_floats);
    const size_t n_blk = n_floats / 32;
    for (size_t b = 0; b < n_blk; ++b) {
        const uint8_t* p = buf.data() + b * 36;
        uint16_t d_bits;
        std::memcpy(&d_bits, p, 2);
        const float d = __half2float(__ushort_as_half(d_bits));
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 4);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float) qs[j];
    }
    return out;
}

float fp64_sparse_attn_one(const std::vector<float>& q, const std::vector<float>& k_deq,
                           const std::vector<float>& v_deq, const std::vector<int32_t>& sel, int sel_n,
                           int row, int head, int dim, int n_head, int n_kv, float scale, int ring, int out_d) {
    const int g = n_head / n_kv;
    const int kvh = head / g;
    const float* qp = q.data() + ((size_t) row * n_head + head) * dim;
    if (sel_n <= 0) return 0.0f;
    std::vector<double> sc(sel_n);
    double mx = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < sel_n; ++i) {
        int id = sel[i];
        if (ring > 0) id %= ring;
        const float* kp = k_deq.data() + ((size_t) id * n_kv + kvh) * dim;
        double dot = 0.0;
        for (int d = 0; d < dim; ++d) dot += (double) qp[d] * kp[d];
        sc[i] = dot * scale;
        if (sc[i] > mx) mx = sc[i];
    }
    double sum = 0.0, acc = 0.0;
    for (int i = 0; i < sel_n; ++i) {
        const double w = std::exp(sc[i] - mx);
        sum += w;
        int id = sel[i];
        if (ring > 0) id %= ring;
        const float* vp = v_deq.data() + ((size_t) id * n_kv + kvh) * dim;
        acc += w * vp[out_d];
    }
    return sum > 0.0 ? (float) (acc / sum) : 0.0f;
}

// ============================================================================
// Test 0: Default-ON + rollback override contract
// ============================================================================
void test_default_on_and_override() {
    auto unset = [](const char* k) {
        const char* v = std::getenv(k);
        return !v || !v[0];
    };
    if (unset("STRATA_QSA_V3") && !q4_qsa_v3_enabled()) fail("STRATA_QSA_V3 disabled by default");
    if (unset("STRATA_POLY_FDEC_XOR") && !fdec_xor_enabled()) fail("STRATA_POLY_FDEC_XOR disabled by default");
    if (unset("STRATA_POLY_GDN_PROMPT") && !q4_gdn_prompt_enabled()) fail("STRATA_POLY_GDN_PROMPT disabled by default");
    if (unset("STRATA_QSA_SELECT_V2") && !q4_qsa_select_v2_enabled()) fail("STRATA_QSA_SELECT_V2 disabled by default");
    q4_qsa_v3_override(0);
    fdec_xor_override(0);
    q4_gdn_prompt_override(0);
    q4_qsa_select_v2_override(0);
    if (q4_qsa_v3_enabled() || fdec_xor_enabled() || q4_gdn_prompt_enabled() || q4_qsa_select_v2_enabled())
        fail("override(0) failed to disable QSA/GDN/FDEC flags");
    q4_qsa_v3_override(-1);
    fdec_xor_override(-1);
    q4_gdn_prompt_override(-1);
    q4_qsa_select_v2_override(-1);
    std::printf("[PASS] test_default_on_and_override\n");
}

// ============================================================================
// Test 1: QSA v3 Warp TC Attention + TC verify_attn + attn_chunk_v2 + fattn_nvfp4_v3
// ============================================================================
void test_qsa_v3(std::mt19937& rng, cudaStream_t st) {
    constexpr int dim = 256;
    constexpr int n_head = 16;
    constexpr int n_kv = 2;
    constexpr int width = n_kv * dim;
    constexpr int kv_rows = 2200;
    const float scale = 1.0f / std::sqrt((float) dim);

    // Build synthetic K/V and populate FP16, interleaved Q8_0 (rs = 2 * width), and unrotated NVFP4-G16 caches.
    const auto h_kf = make_randn((size_t) kv_rows * width, rng, 0.7f);
    const auto h_vf = make_randn((size_t) kv_rows * width, rng, 0.7f);
    float* d_kf = d_upload(h_kf);
    float* d_vf = d_upload(h_vf);

    uint16_t* d_k16 = d_alloc<uint16_t>((size_t) kv_rows * width);
    uint16_t* d_v16 = d_alloc<uint16_t>((size_t) kv_rows * width);
    store_f16(d_kf, d_k16, width, 0, kv_rows, st);
    store_f16(d_vf, d_v16, width, 0, kv_rows, st);

    // Interleaved Q8_0 stride rs = 2 * width (tests non-default Kvq8::rs handling!).
    const size_t rs_q8 = (size_t) 2 * width;
    int8_t* d_kq8_c = d_alloc<int8_t>((size_t) kv_rows * rs_q8);
    uint16_t* d_kq8_s = d_alloc<uint16_t>((size_t) kv_rows * (rs_q8 / 32));
    int8_t* d_vq8_c = d_alloc<int8_t>((size_t) kv_rows * rs_q8);
    uint16_t* d_vq8_s = d_alloc<uint16_t>((size_t) kv_rows * (rs_q8 / 32));
    ck(cudaMemset(d_kq8_c, 0x55, (size_t) kv_rows * rs_q8), "memset kq8");
    ck(cudaMemset(d_vq8_c, 0x55, (size_t) kv_rows * rs_q8), "memset vq8");
    store_q8(d_kf, d_kq8_c, d_kq8_s, width, 0, kv_rows, st, rs_q8);
    store_q8(d_vf, d_vq8_c, d_vq8_s, width, 0, kv_rows, st, rs_q8);
    const Kvq8 kq8{d_kq8_c, d_kq8_s, rs_q8, 0};
    const Kvq8 vq8{d_vq8_c, d_vq8_s, rs_q8, 0};

    const size_t nvfp4_row_b = kv_nvfp4_bytes_per_row(n_kv, dim);
    uint8_t* d_k4 = d_alloc<uint8_t>((size_t) kv_rows * nvfp4_row_b);
    uint8_t* d_v4 = d_alloc<uint8_t>((size_t) kv_rows * nvfp4_row_b);
    q4_kv_store_nvfp4(d_kf, d_vf, d_k4, d_v4, n_kv, dim, 0, kv_rows, st, 0);
    ck(cudaStreamSynchronize(st), "sync caches");

    // Host FP16 dequantized K/V for exact FP64 reference spot checks.
    const auto h_k16_raw = d_download(d_k16, (size_t) kv_rows * width);
    const auto h_v16_raw = d_download(d_v16, (size_t) kv_rows * width);
    std::vector<float> h_k16_deq(h_k16_raw.size()), h_v16_deq(h_v16_raw.size());
    for (size_t i = 0; i < h_k16_raw.size(); ++i) {
        h_k16_deq[i] = __half2float(__ushort_as_half(h_k16_raw[i]));
        h_v16_deq[i] = __half2float(__ushort_as_half(h_v16_raw[i]));
    }

    constexpr int max_rows = 129;
    constexpr int sel_cap = 2051;
    const size_t part_floats = 16ull << 20;
    float* d_part = d_alloc<float>(part_floats);
    float* d_out_ref = d_alloc<float>((size_t) max_rows * n_head * dim);
    float* d_out_v3 = d_alloc<float>((size_t) max_rows * n_head * dim);
    const size_t q8_bytes = (size_t) max_rows * strata::kernels::native_q8_1_bytes(n_head * dim);
    uint8_t* d_q8_ref = d_alloc<uint8_t>(q8_bytes);
    uint8_t* d_q8_v3 = d_alloc<uint8_t>(q8_bytes);

    struct SparseCase {
        int rows;
        int sel_n;
        int ring;
        int mode;   // 1 = verify_attn/prompt_warp, 2 = attn_chunk_v2/prompt_warp
    };
    const SparseCase cases[] = {
        {1, 1, 0, 1},       {1, 7, 0, 1},      {1, 31, 0, 1},      {1, 32, 0, 1},
        {1, 33, 0, 1},      {1, 2051, 0, 1},   {1, 2051, 2048, 1}, {2, 127, 0, 1},
        {7, 513, 0, 1},     {8, 2051, 0, 1},   {16, 2051, 0, 1},   {1, 2051, 0, 2},
        {4, 513, 0, 2},     {8, 2051, 0, 2},   {16, 2051, 0, 2},   {17, 32, 0, 1},
        {33, 127, 0, 1},    {64, 513, 0, 1},   {129, 2051, 0, 1},  {1, 0, 0, 1},
        {8, 0, 0, 2},       {32, 0, 0, 1},
    };

    for (const auto& tc : cases) {
        const auto h_q = make_randn((size_t) tc.rows * n_head * dim, rng, 0.8f);
        // QG interleaved [rows, n_head, 2 * dim] (first dim=q, second dim=gate)
        const auto h_qg = make_randn((size_t) tc.rows * n_head * 2 * dim, rng, 1.0f);
        std::vector<int32_t> h_sel((size_t) tc.rows * sel_cap, 0);
        std::vector<int32_t> h_cnt(tc.rows, 0);
        for (int r = 0; r < tc.rows; ++r) {
            const int cnt = (tc.sel_n == 0) ? 0 : std::max(1, tc.sel_n - (r % 5));
            h_cnt[r] = cnt;
            const int pool_lim = tc.ring > 0 ? (tc.ring + 100) : kv_rows;
            std::vector<int32_t> pool(pool_lim);
            std::iota(pool.begin(), pool.end(), 0);
            // Pick `cnt` sorted distinct positions deterministically.
            const int step = std::max(1, pool_lim / std::max(1, cnt));
            for (int i = 0; i < cnt; ++i) {
                const int id = std::min(pool_lim - 1, (i * step + (r * 7) % step) % pool_lim);
                h_sel[(size_t) r * sel_cap + i] = id;
            }
            std::sort(h_sel.begin() + (size_t) r * sel_cap, h_sel.begin() + (size_t) r * sel_cap + cnt);
        }

        float* d_q = d_upload(h_q);
        float* d_qg = d_upload(h_qg);
        int32_t* d_sel = d_upload(h_sel);
        int32_t* d_cnt = d_upload(h_cnt);
        const size_t n_out = (size_t) tc.rows * n_head * dim;
        const size_t q8_b_here = (size_t) tc.rows * strata::kernels::native_q8_1_bytes(n_head * dim);

        for (int kv_mode = 0; kv_mode < 3; ++kv_mode) {
            // 1) Stock reference (STRATA_QSA_V3=0)
            q4_qsa_v3_override(0);
            ck(cudaMemsetAsync(d_out_ref, 0, n_out * 4, st), "zero ref");
            if (kv_mode == 0) {
                q4_qsa_attend(d_q, d_k16, d_v16, Kvq8{}, Kvq8{}, d_sel, sel_cap, d_cnt, d_out_ref, d_part, part_floats,
                              dim, n_head, n_kv, tc.rows, scale, tc.ring, st);
            } else if (kv_mode == 1) {
                q4_qsa_attend(d_q, nullptr, nullptr, kq8, vq8, d_sel, sel_cap, d_cnt, d_out_ref, d_part, part_floats,
                              dim, n_head, n_kv, tc.rows, scale, tc.ring, st);
            } else {
                q4_qsa_attend_nvfp4(d_q, d_k4, d_v4, d_sel, sel_cap, d_cnt, d_out_ref, d_part, part_floats,
                                    dim, n_head, n_kv, tc.rows, scale, tc.ring, st);
            }

            // 2) QSA v3 ungated
            q4_qsa_v3_override(tc.mode);
            ck(cudaMemsetAsync(d_out_v3, 0, n_out * 4, st), "zero v3");
            const bool ok_ung = q4_qsa_attend_v3(
                d_q, kv_mode == 0 ? d_k16 : nullptr, kv_mode == 0 ? d_v16 : nullptr,
                kv_mode == 1 ? kq8 : Kvq8{}, kv_mode == 1 ? vq8 : Kvq8{},
                kv_mode == 2 ? d_k4 : nullptr, kv_mode == 2 ? d_v4 : nullptr,
                d_sel, sel_cap, d_cnt, d_out_v3, d_part, part_floats,
                dim, n_head, n_kv, tc.rows, scale, tc.ring, st, nullptr, nullptr);
            if (!ok_ung) fail("q4_qsa_attend_v3 returned false on supported shape");
            ck(cudaStreamSynchronize(st), "sync v3 ung");

            const auto h_ref = d_download(d_out_ref, n_out);
            const auto h_v3 = d_download(d_out_v3, n_out);
            const auto st_ung = compare_vec(h_v3, h_ref);
            // FP16 TC MMA vs FP32 SIMT has ~2e-3 tolerance; empty sel_count==0 must be exact 0.0f with 0 NaNs.
            const float tol = (tc.sel_n == 0) ? 0.0f : (kv_mode == 0 ? 5e-3f : 8e-3f);
            if (st_ung.nans > 0 || st_ung.max_abs > tol) {
                std::fprintf(stderr,
                             "FAIL QSA_V3 ungated kv=%d mode=%d rows=%d sel=%d ring=%d: max_abs=%.6g nans=%d cos=%.6f\n",
                             kv_mode, tc.mode, tc.rows, tc.sel_n, tc.ring, st_ung.max_abs, st_ung.nans, st_ung.cosine);
                std::exit(1);
            }
            // Spot-check FP16 against FP64 host reference on first row.
            if (kv_mode == 0 && tc.sel_n > 0) {
                std::vector<int32_t> sel0(h_sel.begin(), h_sel.begin() + h_cnt[0]);
                for (int h = 0; h < n_head; h += 5) {
                    const float ref64 = fp64_sparse_attn_one(h_q, h_k16_deq, h_v16_deq, sel0, h_cnt[0],
                                                             0, h, dim, n_head, n_kv, scale, tc.ring, (h * 13) % dim);
                    const float got = h_v3[(size_t) h * dim + (h * 13) % dim];
                    if (std::fabs(got - ref64) > 5e-3f) {
                        std::fprintf(stderr, "FAIL QSA_V3 FP64 spot check: got=%.6g ref64=%.6g\n", got, ref64);
                        std::exit(1);
                    }
                }
            }

            // 3) Fused sigmoid gate + Q8_1 quantization vs stock (q4_mul_sigmoid_q8_1 + mul_sigmoid)
            if (tc.sel_n > 0) {
                ck(cudaMemsetAsync(d_out_v3, 0, n_out * 4, st), "zero v3g");
                ck(cudaMemsetAsync(d_q8_v3, 0, q8_b_here, st), "zero q8v3");
                ck(cudaMemsetAsync(d_q8_ref, 0, q8_b_here, st), "zero q8ref");
                q4_mul_sigmoid_q8_1(d_out_ref, d_qg, d_q8_ref, dim, n_head, tc.rows, st);
                mul_sigmoid(d_out_ref, d_qg + dim, dim, tc.rows * n_head, 2 * dim, false, st);

                const bool ok_g = q4_qsa_attend_v3(
                    d_q, kv_mode == 0 ? d_k16 : nullptr, kv_mode == 0 ? d_v16 : nullptr,
                    kv_mode == 1 ? kq8 : Kvq8{}, kv_mode == 1 ? vq8 : Kvq8{},
                    kv_mode == 2 ? d_k4 : nullptr, kv_mode == 2 ? d_v4 : nullptr,
                    d_sel, sel_cap, d_cnt, d_out_v3, d_part, part_floats,
                    dim, n_head, n_kv, tc.rows, scale, tc.ring, st, d_qg, d_q8_v3);
                if (!ok_g) fail("q4_qsa_attend_v3 fused gate+Q8_1 returned false");
                ck(cudaStreamSynchronize(st), "sync v3 gate");

                const auto st_g = compare_vec(d_download(d_out_v3, n_out), d_download(d_out_ref, n_out));
                const auto q8_r = dequant_q8_1_bytes(d_download(d_q8_ref, q8_b_here), n_out);
                const auto q8_v = dequant_q8_1_bytes(d_download(d_q8_v3, q8_b_here), n_out);
                const auto st_q8 = compare_vec(q8_v, q8_r);
                if (st_g.nans > 0 || st_g.max_abs > tol || st_q8.nans > 0 || st_q8.max_abs > 0.03f) {
                    std::fprintf(stderr,
                                 "FAIL QSA_V3 gated+Q8_1 kv=%d mode=%d rows=%d sel=%d: g_diff=%.6g q8_diff=%.6g\n",
                                 kv_mode, tc.mode, tc.rows, tc.sel_n, st_g.max_abs, st_q8.max_abs);
                    std::exit(1);
                }
            }
        }
        cudaFree(d_q);
        cudaFree(d_qg);
        cudaFree(d_sel);
        cudaFree(d_cnt);
    }

    // 4) Dense causal NVFP4 prompt: q4_fattn_nvfp4_v3 vs stock q4_attend_nvfp4 (+ fused gate + Q8_1).
    for (auto [pos, n] : std::vector<std::pair<int64_t, int>>{{0, 17}, {63, 64}, {512, 129}}) {
        const auto h_q = make_randn((size_t) n * n_head * dim, rng, 0.8f);
        const auto h_qg = make_randn((size_t) n * n_head * 2 * dim, rng, 1.0f);
        float* d_q = d_upload(h_q);
        float* d_qg = d_upload(h_qg);
        const size_t n_out = (size_t) n * n_head * dim;
        const size_t q8_b_here = (size_t) n * strata::kernels::native_q8_1_bytes(n_head * dim);

        q4_qsa_v3_override(0);
        ck(cudaMemsetAsync(d_out_ref, 0, n_out * 4, st), "zero dense ref");
        q4_attend_nvfp4(d_q, d_k4, d_v4, pos, n, d_out_ref, d_part, part_floats, dim, n_head, n_kv, scale, st);

        q4_qsa_v3_override(1);
        ck(cudaMemsetAsync(d_out_v3, 0, n_out * 4, st), "zero dense v3");
        if (!q4_fattn_nvfp4_v3(d_q, d_k4, d_v4, pos, n, d_out_v3, dim, n_head, n_kv, scale, st))
            fail("q4_fattn_nvfp4_v3 returned false");
        ck(cudaStreamSynchronize(st), "sync dense nvfp4 v3");
        const auto st_d = compare_vec(d_download(d_out_v3, n_out), d_download(d_out_ref, n_out));
        if (st_d.nans > 0 || st_d.max_abs > 8e-3f) {
            std::fprintf(stderr, "FAIL fattn_nvfp4_v3 pos=%lld n=%d: max_abs=%.6g nans=%d\n",
                         (long long) pos, n, st_d.max_abs, st_d.nans);
            std::exit(1);
        }

        // Gated + Q8_1
        q4_mul_sigmoid_q8_1(d_out_ref, d_qg, d_q8_ref, dim, n_head, n, st);
        mul_sigmoid(d_out_ref, d_qg + dim, dim, n * n_head, 2 * dim, false, st);
        if (!q4_fattn_nvfp4_v3(d_q, d_k4, d_v4, pos, n, d_out_v3, dim, n_head, n_kv, scale, st, d_qg, d_q8_v3))
            fail("q4_fattn_nvfp4_v3 gated returned false");
        ck(cudaStreamSynchronize(st), "sync dense nvfp4 v3 gate");
        const auto st_dg = compare_vec(d_download(d_out_v3, n_out), d_download(d_out_ref, n_out));
        const auto st_dq = compare_vec(dequant_q8_1_bytes(d_download(d_q8_v3, q8_b_here), n_out),
                                       dequant_q8_1_bytes(d_download(d_q8_ref, q8_b_here), n_out));
        if (st_dg.nans > 0 || st_dg.max_abs > 8e-3f || st_dq.max_abs > 0.03f) {
            std::fprintf(stderr, "FAIL fattn_nvfp4_v3 gated pos=%lld n=%d: g=%.6g q8=%.6g\n",
                         (long long) pos, n, st_dg.max_abs, st_dq.max_abs);
            std::exit(1);
        }
        cudaFree(d_q);
        cudaFree(d_qg);
    }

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
    cudaFree(d_part);
    cudaFree(d_out_ref);
    cudaFree(d_out_v3);
    cudaFree(d_q8_ref);
    cudaFree(d_q8_v3);
    std::printf("[PASS] test_qsa_v3 (FP16/Q8_0+rs/NVFP4, verify_attn + attn_chunk_v2 + prompt_warp + fattn_nvfp4_v3 + gate/Q8_1 + sel=0)\n");
}

// ============================================================================
// Test 2: XOR-Swizzled HD=256 NTL=1/2 Dense GQA Decode (STRATA_POLY_FDEC_XOR)
// ============================================================================
void test_fdec_xor(std::mt19937& rng, cudaStream_t st) {
    constexpr int dim = 256;
    constexpr int n_kv = 2;
    constexpr int width = n_kv * dim;
    constexpr int kv_rows = 4200;
    const float scale = 1.0f / std::sqrt((float) dim);

    const auto h_kf = make_randn((size_t) kv_rows * width, rng, 0.7f);
    const auto h_vf = make_randn((size_t) kv_rows * width, rng, 0.7f);
    float* d_kf = d_upload(h_kf);
    float* d_vf = d_upload(h_vf);

    uint16_t* d_k16 = d_alloc<uint16_t>((size_t) kv_rows * width);
    uint16_t* d_v16 = d_alloc<uint16_t>((size_t) kv_rows * width);
    store_f16(d_kf, d_k16, width, 0, kv_rows, st);
    store_f16(d_vf, d_v16, width, 0, kv_rows, st);

    // Interleaved Q8_0 (rs = 2 * width)
    const size_t rs_q8 = (size_t) 2 * width;
    int8_t* d_kq8_c = d_alloc<int8_t>((size_t) kv_rows * rs_q8);
    uint16_t* d_kq8_s = d_alloc<uint16_t>((size_t) kv_rows * (rs_q8 / 32));
    int8_t* d_vq8_c = d_alloc<int8_t>((size_t) kv_rows * rs_q8);
    uint16_t* d_vq8_s = d_alloc<uint16_t>((size_t) kv_rows * (rs_q8 / 32));
    store_q8(d_kf, d_kq8_c, d_kq8_s, width, 0, kv_rows, st, rs_q8);
    store_q8(d_vf, d_vq8_c, d_vq8_s, width, 0, kv_rows, st, rs_q8);
    const Kvq8 kq8{d_kq8_c, d_kq8_s, rs_q8, 0};
    const Kvq8 vq8{d_vq8_c, d_vq8_s, rs_q8, 0};

    const size_t nvfp4_row_b = kv_nvfp4_bytes_per_row(n_kv, dim);
    uint8_t* d_k4 = d_alloc<uint8_t>((size_t) kv_rows * nvfp4_row_b);
    uint8_t* d_v4 = d_alloc<uint8_t>((size_t) kv_rows * nvfp4_row_b);
    q4_kv_store_nvfp4(d_kf, d_vf, d_k4, d_v4, n_kv, dim, 0, kv_rows, st, 0);
    ck(cudaStreamSynchronize(st), "sync fdec caches");

    const size_t work_floats = 16ull << 20;
    float* d_work = d_alloc<float>(work_floats);
    long long* d_at = d_alloc<long long>(2);

    for (int n_head : {16, 32}) {   // Group = 8 and Group = 16
        float* d_out_ref = d_alloc<float>((size_t) 4 * n_head * dim);
        float* d_out_xor = d_alloc<float>((size_t) 4 * n_head * dim);
        float* d_out_p1 = d_alloc<float>((size_t) 4 * n_head * dim);
        float* d_ml0 = d_alloc<float>((size_t) 4 * n_head * 2);
        float* d_ml1 = d_alloc<float>((size_t) 4 * n_head * 2);

        struct DecCase {
            int64_t pos;
            int n;
            bool whole;
            bool use_at;
        };
        const DecCase cases[] = {
            {0, 1, false, false},    {15, 2, false, false},   {63, 3, true, false},
            {2047, 1, false, true},  {2047, 4, false, false}, {4096, 2, false, true},
            {4096, 4, true, false},
        };

        for (const auto& tc : cases) {
            const auto h_q = make_randn((size_t) tc.n * n_head * dim, rng, 0.8f);
            float* d_q = d_upload(h_q);
            const long long at_val[2] = {(long long) tc.pos, 0};
            ck(cudaMemcpyAsync(d_at, at_val, sizeof(at_val), cudaMemcpyHostToDevice, st), "at");
            const long long* at_ptr = tc.use_at ? d_at : nullptr;
            const int room = tc.use_at ? (int) (tc.pos + tc.n + 64) : 0;
            const size_t n_out = (size_t) tc.n * n_head * dim;

            for (int kv_mode = 0; kv_mode < 3; ++kv_mode) {
                fdec_xor_override(0);
                ck(cudaMemsetAsync(d_out_ref, 0, n_out * 4, st), "zero ref");
                if (kv_mode == 0) {
                    attend(d_q, d_k16, d_v16, tc.pos, tc.n, d_work, tc.n, d_out_ref, dim, n_head, n_kv, scale, st,
                           0, 0, tc.whole, at_ptr, room, work_floats);
                } else if (kv_mode == 1) {
                    attend(d_q, nullptr, nullptr, tc.pos, tc.n, d_work, tc.n, d_out_ref, dim, n_head, n_kv, scale, st,
                           0, 0, tc.whole, at_ptr, room, work_floats, kq8, vq8);
                } else {
                    q4_attend_nvfp4(d_q, d_k4, d_v4, tc.pos, tc.n, d_out_ref, d_work, work_floats, dim, n_head, n_kv,
                                    scale, st, tc.whole, at_ptr, room, 0, nullptr);
                }

                fdec_xor_override(1);
                ck(cudaMemsetAsync(d_out_xor, 0, n_out * 4, st), "zero xor");
                bool ok = false;
                if (kv_mode == 0) {
                    ok = fdec_f16(d_q, d_k16, d_v16, tc.pos, tc.n, at_ptr, room, d_out_xor, dim, n_head, n_kv, scale,
                                  d_work, work_floats, st, tc.whole);
                } else if (kv_mode == 1) {
                    ok = fdec_q8(d_q, kq8, vq8, tc.pos, tc.n, at_ptr, room, d_out_xor, dim, n_head, n_kv, scale,
                                 d_work, work_floats, st, tc.whole);
                } else {
                    ok = fdec_nvfp4(d_q, d_k4, d_v4, tc.pos, tc.n, at_ptr, room, d_out_xor, dim, n_head, n_kv, scale,
                                    d_work, work_floats, st, tc.whole);
                }
                if (!ok) fail("fdec_xor returned false on supported HD=256 decode shape");
                ck(cudaStreamSynchronize(st), "sync fdec");

                const auto ds = compare_vec(d_download(d_out_xor, n_out), d_download(d_out_ref, n_out));
                if (ds.nans > 0 || ds.max_abs > 5e-3f) {
                    std::fprintf(stderr,
                                 "FAIL fdec_xor G=%d kv=%d pos=%lld n=%d whole=%d at=%d: max_abs=%.6g nans=%d\n",
                                 n_head / n_kv, kv_mode, (long long) tc.pos, tc.n, (int) tc.whole, (int) tc.use_at,
                                 ds.max_abs, ds.nans);
                    std::exit(1);
                }
            }
            cudaFree(d_q);
        }

        // Piece-merge ml_out parity: split 3000-row KV cache into [0..1500) + [1500..3000), merge with merge_attn_piece.
        {
            const int n = 2;
            const int half_rows = 1500;
            const auto h_q = make_randn((size_t) n * n_head * dim, rng, 0.8f);
            float* d_q = d_upload(h_q);
            const size_t n_out = (size_t) n * n_head * dim;
            for (int kv_mode = 0; kv_mode < 3; ++kv_mode) {
                // Full 3000-row reference (whole=true, pos=2999-n+1 so len = 3000)
                fdec_xor_override(1);
                if (kv_mode == 0) {
                    fdec_f16(d_q, d_k16, d_v16, 2 * half_rows - n, n, nullptr, 0, d_out_ref, dim, n_head, n_kv, scale,
                             d_work, work_floats, st, true);
                    fdec_f16(d_q, d_k16, d_v16, half_rows - n, n, nullptr, 0, d_out_xor, dim, n_head, n_kv, scale,
                             d_work, work_floats, st, true, d_ml0);
                    fdec_f16(d_q, d_k16 + (size_t) half_rows * width, d_v16 + (size_t) half_rows * width,
                             half_rows - n, n, nullptr, 0, d_out_p1, dim, n_head, n_kv, scale, d_work, work_floats,
                             st, true, d_ml1);
                } else if (kv_mode == 1) {
                    const Kvq8 kq_hi{d_kq8_c + (size_t) half_rows * rs_q8, d_kq8_s + (size_t) half_rows * (rs_q8 / 32), rs_q8, 0};
                    const Kvq8 vq_hi{d_vq8_c + (size_t) half_rows * rs_q8, d_vq8_s + (size_t) half_rows * (rs_q8 / 32), rs_q8, 0};
                    fdec_q8(d_q, kq8, vq8, 2 * half_rows - n, n, nullptr, 0, d_out_ref, dim, n_head, n_kv, scale,
                            d_work, work_floats, st, true);
                    fdec_q8(d_q, kq8, vq8, half_rows - n, n, nullptr, 0, d_out_xor, dim, n_head, n_kv, scale,
                            d_work, work_floats, st, true, d_ml0);
                    fdec_q8(d_q, kq_hi, vq_hi, half_rows - n, n, nullptr, 0, d_out_p1, dim, n_head, n_kv, scale,
                            d_work, work_floats, st, true, d_ml1);
                } else {
                    fdec_nvfp4(d_q, d_k4, d_v4, 2 * half_rows - n, n, nullptr, 0, d_out_ref, dim, n_head, n_kv, scale,
                               d_work, work_floats, st, true);
                    fdec_nvfp4(d_q, d_k4, d_v4, half_rows - n, n, nullptr, 0, d_out_xor, dim, n_head, n_kv, scale,
                               d_work, work_floats, st, true, d_ml0);
                    fdec_nvfp4(d_q, d_k4 + (size_t) half_rows * nvfp4_row_b, d_v4 + (size_t) half_rows * nvfp4_row_b,
                               half_rows - n, n, nullptr, 0, d_out_p1, dim, n_head, n_kv, scale, d_work, work_floats,
                               st, true, d_ml1);
                }
                merge_attn_piece(d_out_xor, d_ml0, d_out_p1, d_ml1, n, n_head, dim, st);
                ck(cudaStreamSynchronize(st), "sync ml merge");
                const auto ds = compare_vec(d_download(d_out_xor, n_out), d_download(d_out_ref, n_out));
                if (ds.nans > 0 || ds.max_abs > 1e-4f) {
                    std::fprintf(stderr, "FAIL fdec_xor ml_out merge G=%d kv=%d: max_abs=%.6g nans=%d\n",
                                 n_head / n_kv, kv_mode, ds.max_abs, ds.nans);
                    std::exit(1);
                }
            }
            cudaFree(d_q);
        }

        cudaFree(d_out_ref);
        cudaFree(d_out_xor);
        cudaFree(d_out_p1);
        cudaFree(d_ml0);
        cudaFree(d_ml1);
    }

    fdec_xor_override(-1);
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
    cudaFree(d_work);
    cudaFree(d_at);
    std::printf("[PASS] test_fdec_xor (G=8/16, FP16/Q8_0+rs/NVFP4, NTL=1/2, whole/at, ml_out merge)\n");
}

// ============================================================================
// Test 3: NInfer-Style Fused Chunk-16 GDN Prompt Recurrence (STRATA_POLY_GDN_PROMPT)
// ============================================================================
void test_gdn_prompt(std::mt19937& rng, cudaStream_t st) {
    constexpr int s_dim = 128;
    constexpr int k_heads = 16;
    const float eps = 1e-6f;

    for (int v_heads : {32, 48}) {
        const int kd = k_heads * s_dim;
        const int d_inner = v_heads * s_dim;
        const int conv_dim = 2 * kd + d_inner;

        // Shared layer weights
        const auto h_cw = make_randn((size_t) 4 * conv_dim, rng, 0.5f);
        const auto h_dt = make_randn(v_heads, rng, 0.5f);
        std::vector<float> h_a(v_heads);
        for (int h = 0; h < v_heads; ++h) h_a[h] = -0.1f - 0.4f * (float) u01(rng);   // negative decay rate
        const auto h_on = make_randn(s_dim, rng, 1.0f);

        float* d_cw = d_upload(h_cw);
        float* d_dt = d_upload(h_dt);
        float* d_a = d_upload(h_a);
        float* d_on = d_upload(h_on);

        for (bool sigmoid_gate : {true, false}) {
            for (int rows : {16, 17, 31, 32, 33, 64, 129}) {
                // Non-zero initial conv hist [conv_dim, 3] and GDN state [v_heads, s_dim, s_dim].
                const auto h_hist0 = make_randn((size_t) conv_dim * 3, rng, 0.5f);
                const auto h_state0 = make_randn((size_t) v_heads * s_dim * s_dim, rng, 0.25f);

                // Build merged strided buffers matching Qwen4::gdn layout:
                //   qkv_gate [rows, conv_dim + d_inner]
                //   beta_alpha [rows, 2 * v_heads] (beta FIRST, alpha SECOND!)
                const auto h_qkv_gate = make_randn((size_t) rows * (conv_dim + d_inner), rng, 0.5f);
                const auto h_beta_alpha = make_randn((size_t) rows * 2 * v_heads, rng, 0.8f);

                // Extract contiguous copies for stock reference path.
                std::vector<float> h_proj((size_t) rows * conv_dim);
                std::vector<float> h_z((size_t) rows * d_inner);
                std::vector<float> h_beta((size_t) rows * v_heads);
                std::vector<float> h_alpha((size_t) rows * v_heads);
                for (int r = 0; r < rows; ++r) {
                    std::memcpy(h_proj.data() + (size_t) r * conv_dim,
                                h_qkv_gate.data() + (size_t) r * (conv_dim + d_inner), conv_dim * 4);
                    std::memcpy(h_z.data() + (size_t) r * d_inner,
                                h_qkv_gate.data() + (size_t) r * (conv_dim + d_inner) + conv_dim, d_inner * 4);
                    std::memcpy(h_beta.data() + (size_t) r * v_heads,
                                h_beta_alpha.data() + (size_t) r * 2 * v_heads, v_heads * 4);
                    std::memcpy(h_alpha.data() + (size_t) r * v_heads,
                                h_beta_alpha.data() + (size_t) r * 2 * v_heads + v_heads, v_heads * 4);
                }

                // Stock reference: conv4_silu + gdn_step_sigmoid / gdn_step
                float* d_proj = d_upload(h_proj);
                float* d_z = d_upload(h_z);
                float* d_alpha = d_upload(h_alpha);
                float* d_beta = d_upload(h_beta);
                float* d_hist_ref = d_upload(h_hist0);
                float* d_state_ref = d_upload(h_state0);
                float* d_qkv_tmp = d_alloc<float>((size_t) rows * conv_dim);
                float* d_out_ref = d_alloc<float>((size_t) rows * d_inner);

                conv4_silu(d_proj, d_hist_ref, d_cw, d_qkv_tmp, conv_dim, rows, st);
                if (sigmoid_gate) {
                    gdn_step_sigmoid(d_qkv_tmp, d_alpha, d_beta, d_dt, d_a, d_state_ref, d_z, d_on, d_out_ref,
                                     s_dim, v_heads, k_heads, rows, eps, st);
                } else {
                    gdn_step(d_qkv_tmp, d_alpha, d_beta, d_dt, d_a, d_state_ref, d_z, d_on, d_out_ref,
                             s_dim, v_heads, k_heads, rows, eps, st);
                }

                // Fused chunk-16 path reading strided qkv_gate + beta_alpha directly!
                float* d_qg = d_upload(h_qkv_gate);
                float* d_ba = d_upload(h_beta_alpha);
                float* d_hist_new = d_upload(h_hist0);
                float* d_state_new = d_upload(h_state0);
                float* d_gate_tmp = d_alloc<float>((size_t) rows * v_heads);
                float* d_beta_tmp = d_alloc<float>((size_t) rows * v_heads);
                float* d_out_new = d_alloc<float>((size_t) rows * d_inner);
                const size_t wbytes = q4_gdn_prompt_work_bytes(rows, v_heads);
                void* d_work = d_alloc<uint8_t>(wbytes);

                q4_gdn_prompt_override(1);
                const bool ok = q4_gdn_prompt_fused(
                    d_qg, conv_dim + d_inner, d_qg + conv_dim, conv_dim + d_inner,
                    d_ba + v_heads, d_ba, 2 * v_heads, d_cw, d_hist_new, d_dt, d_a,
                    d_state_new, d_on, d_out_new, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                    s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, st);
                if (!ok) fail("q4_gdn_prompt_fused returned false on supported shape");
                ck(cudaStreamSynchronize(st), "sync gdn");

                const auto st_out = compare_vec(d_download(d_out_new, (size_t) rows * d_inner),
                                                d_download(d_out_ref, (size_t) rows * d_inner));
                const auto st_hist = compare_vec(d_download(d_hist_new, h_hist0.size()),
                                                 d_download(d_hist_ref, h_hist0.size()));
                const auto st_state = compare_vec(d_download(d_state_new, h_state0.size()),
                                                  d_download(d_state_ref, h_state0.size()));

                const float out_tol = std::max(5e-2f, 1.5e-2f * st_out.max_ref);
                if (st_out.nans > 0 || st_hist.nans > 0 || st_state.nans > 0 ||
                    st_hist.max_abs > 1e-6f || st_out.cosine < 0.9999 || st_state.cosine < 0.9999 ||
                    st_out.max_abs > out_tol || st_state.max_abs > 3e-2f) {
                    std::fprintf(stderr,
                                 "FAIL GDN_PROMPT hv=%d sig=%d rows=%d: out(max=%.5g ref=%.5g cos=%.6f) hist(max=%.5g) state(max=%.5g cos=%.6f)\n",
                                 v_heads, (int) sigmoid_gate, rows, st_out.max_abs, st_out.max_ref, st_out.cosine,
                                 st_hist.max_abs, st_state.max_abs, st_state.cosine);
                    std::exit(1);
                }

                cudaFree(d_proj);
                cudaFree(d_z);
                cudaFree(d_alpha);
                cudaFree(d_beta);
                cudaFree(d_hist_ref);
                cudaFree(d_state_ref);
                cudaFree(d_qkv_tmp);
                cudaFree(d_out_ref);
                cudaFree(d_qg);
                cudaFree(d_ba);
                cudaFree(d_hist_new);
                cudaFree(d_state_new);
                cudaFree(d_gate_tmp);
                cudaFree(d_beta_tmp);
                cudaFree(d_out_new);
                cudaFree(d_work);
            }
        }
        cudaFree(d_cw);
        cudaFree(d_dt);
        cudaFree(d_a);
        cudaFree(d_on);
    }
    q4_gdn_prompt_override(-1);
    std::printf("[PASS] test_gdn_prompt (HV=32/48, sigmoid+SiLU, strided qkv_gate/beta_alpha, partial chunks, state+hist parity)\n");
}

// ============================================================================
// Test 4: QSA Select V2 (Scorers + Partitioned Prompt Top-K + Cluster/Reg/Wide Decode Top-K)
// ============================================================================
void test_qsa_select_v2(std::mt19937& rng, cudaStream_t st) {
    constexpr int idx_heads = 4;
    constexpr int idx_dim = 128;
    constexpr int idx_block = 4;
    constexpr int top_blocks = 512;
    constexpr int sel_cap = top_blocks * idx_block + idx_block;

    // ---- 4A. Scorers: register decode (rows<=8), BF16 TC (mode=1), 3xTF32 TC (mode=2) ----
    {
        const int max_blocks = 600;
        const int score_stride = 640;   // intentionally > max_blocks
        const auto h_pool = make_randn((size_t) max_blocks * idx_dim, rng, 0.7f);
        float* d_pool = d_upload(h_pool);
        long long* d_at = d_alloc<long long>(2);

        for (int rows : {1, 2, 4, 7, 8, 16, 33, 64, 129}) {
            const int64_t pos = 1800;   // nv ~ 450..482 < max_blocks=600 -> tests valid AND -INF masked tail!
            const auto h_iq = make_randn((size_t) rows * idx_heads * idx_dim, rng, 0.7f);
            float* d_iq = d_upload(h_iq);
            float* d_sc_ref = d_alloc<float>((size_t) rows * score_stride);
            float* d_sc_v2 = d_alloc<float>((size_t) rows * score_stride);
            const long long at_v[2] = {(long long) pos, 0};
            ck(cudaMemcpyAsync(d_at, at_v, sizeof(at_v), cudaMemcpyHostToDevice, st), "at sc");

            for (bool use_at : {false, true}) {
                if (use_at && rows > 8) continue;
                const long long* at_p = use_at ? d_at : nullptr;

                // Stock score
                q4_qsa_select_v2_override(0);
                q4_qsa_score_tiled(false);
                ck(cudaMemsetAsync(d_sc_ref, 0, (size_t) rows * score_stride * 4, st), "z ref");
                q4_qsa_score(d_iq, d_pool, d_sc_ref, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                             pos, rows, st, at_p);
                ck(cudaStreamSynchronize(st), "sync sc ref");
                const auto h_ref = d_download(d_sc_ref, (size_t) rows * score_stride);

                for (int mode : {1, 2}) {
                    if (rows <= 8 && mode == 2) continue;
                    q4_qsa_select_v2_override(mode);
                    ck(cudaMemsetAsync(d_sc_v2, 0, (size_t) rows * score_stride * 4, st), "z v2");
                    q4_qsa_score(d_iq, d_pool, d_sc_v2, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                                 pos, rows, st, at_p);
                    ck(cudaStreamSynchronize(st), "sync sc v2");
                    const auto h_v2 = d_download(d_sc_v2, (size_t) rows * score_stride);

                    float max_err = 0.0f;
                    for (int r = 0; r < rows; ++r) {
                        const int nv = (int) ((pos + r + 1) / idx_block);
                        for (int b = 0; b < max_blocks; ++b) {
                            const float a = h_v2[(size_t) r * score_stride + b];
                            const float e = h_ref[(size_t) r * score_stride + b];
                            if (b >= nv) {
                                if (!(std::isinf(a) && a < 0.0f)) {
                                    std::fprintf(stderr, "FAIL score_v2 mask rows=%d mode=%d r=%d b=%d: got=%g\n",
                                                 rows, mode, r, b, a);
                                    std::exit(1);
                                }
                            } else {
                                if (rows <= 8) {
                                    // Register decode scorer uses FP32 butterfly sum (within 1-2 ULPs of stock
                                    // runtime rsqrtf(idx_dim)).
                                    if (std::fabs(a - e) > 1e-5f) {
                                        std::fprintf(stderr,
                                                     "FAIL score_v2 rg rows=%d at=%d r=%d b=%d: got=%.8g ref=%.8g\n",
                                                     rows, (int) use_at, r, b, a, e);
                                        std::exit(1);
                                    }
                                } else {
                                    max_err = std::max(max_err, std::fabs(a - e));
                                }
                            }
                        }
                    }
                    const float tol = (mode == 2) ? 2e-4f : 5e-2f;   // 3xTF32 ~1e-5, BF16 ~2e-2
                    if (rows > 8 && max_err > tol) {
                        std::fprintf(stderr, "FAIL score_v2 TC rows=%d mode=%d: max_err=%.6g (tol=%.6g)\n",
                                     rows, mode, max_err, tol);
                        std::exit(1);
                    }
                }
            }
            cudaFree(d_iq);
            cudaFree(d_sc_ref);
            cudaFree(d_sc_v2);
        }
        q4_qsa_score_tiled(true);
        cudaFree(d_pool);
        cudaFree(d_at);
    }

    // ---- 4B. Top-K: exact bitwise equality of (sel_count, sel_ids) across ALL regimes ----
    {
        struct TopKCase {
            const char* name;
            int64_t pos;
            int rows;
            int score_stride;
            int pattern;   // 0=random, 1=heavy ties (5 levels), 2=NaNs & -INF mixed
            bool use_at;
        };
        const TopKCase cases[] = {
            {"identity_dec", 500, 1, 600, 0, false},
            {"identity_prompt", 500, 32, 600, 0, false},
            {"single_part_dec", 2403, 1, 700, 0, false},
            {"single_part_dec_at", 2403, 4, 700, 0, true},
            {"single_part_prompt", 2403, 32, 700, 0, false},
            {"ties_dec_8", 4003, 8, 1200, 1, false},
            {"ties_prompt_32", 4003, 32, 1200, 1, false},
            {"nan_inf_dec", 3203, 2, 1000, 2, false},
            {"nan_inf_prompt", 3203, 32, 1000, 2, false},
            {"boundary_4096_prompt", 16380, 32, 4200, 0, false},   // crosses nv=4096 inside one batch!
            {"multi_part2_prompt", 20000, 32, 5100, 0, false},     // parts=2 merge
            {"multi_part2_ties", 20000, 32, 5100, 1, false},       // parts=2 heavy ties!
            {"multi_part3_prompt", 40000, 65, 10100, 0, false},    // parts=3 merge, non-pow2 rows
            {"multi_part3_dec", 40000, 16, 10100, 1, false},       // 16-row cluster / reg decode
            {"wide_35k_dec", 140000, 2, 35100, 0, false},          // nv=35000 > 33,792 -> wide path!
            {"wide_35k_ties", 140000, 1, 35100, 1, true},          // wide path + ties + device `at`!
        };

        long long* d_at = d_alloc<long long>(2);
        for (const auto& tc : cases) {
            std::vector<float> h_sc((size_t) tc.rows * tc.score_stride, -std::numeric_limits<float>::infinity());
            for (int r = 0; r < tc.rows; ++r) {
                const int nv = (int) ((tc.pos + r + 1) / idx_block);
                for (int b = 0; b < nv; ++b) {
                    float v = 0.0f;
                    if (tc.pattern == 0) {
                        v = randn(rng, 2.0f);
                    } else if (tc.pattern == 1) {
                        // Heavy ties: only 5 distinct scores -> stresses lowest-block-index tie-breaking!
                        v = (float) ((int) (rng() % 5) - 2) * 0.5f;
                    } else {
                        const unsigned m = rng() % 10;
                        if (m == 0) v = std::numeric_limits<float>::quiet_NaN();
                        else if (m == 1) v = -std::numeric_limits<float>::infinity();
                        else if (m == 2) v = -0.0f;
                        else v = randn(rng, 2.0f);
                    }
                    h_sc[(size_t) r * tc.score_stride + b] = v;
                }
            }

            float* d_sc = d_upload(h_sc);
            int32_t* d_ids_ref = d_alloc<int32_t>((size_t) tc.rows * sel_cap);
            int32_t* d_cnt_ref = d_alloc<int32_t>(tc.rows);
            int32_t* d_ids_v2 = d_alloc<int32_t>((size_t) tc.rows * sel_cap);
            int32_t* d_cnt_v2 = d_alloc<int32_t>(tc.rows);
            const long long at_v[2] = {(long long) tc.pos, 0};
            ck(cudaMemcpyAsync(d_at, at_v, sizeof(at_v), cudaMemcpyHostToDevice, st), "at tk");
            const long long* at_p = tc.use_at ? d_at : nullptr;

            // Stock top-k
            q4_qsa_select_v2_override(0);
            ck(cudaMemsetAsync(d_ids_ref, 0xff, (size_t) tc.rows * sel_cap * 4, st), "z id ref");
            ck(cudaMemsetAsync(d_cnt_ref, 0, (size_t) tc.rows * 4, st), "z cnt ref");
            q4_qsa_topk(d_sc, tc.score_stride, d_ids_ref, sel_cap, d_cnt_ref, top_blocks, idx_block, tc.pos,
                        tc.rows, st, at_p);
            ck(cudaStreamSynchronize(st), "sync tk ref");
            const auto h_ids_ref = d_download(d_ids_ref, (size_t) tc.rows * sel_cap);
            const auto h_cnt_ref = d_download(d_cnt_ref, tc.rows);

            // Test BOTH mode=1 (cluster on sm_90+ / reg on sm_89 / partitioned prompt) AND mode=3 (force reg/wide)
            for (int mode : {1, 3}) {
                if (tc.rows > 16 && mode == 3) continue;
                q4_qsa_select_v2_override(mode);
                ck(cudaMemsetAsync(d_ids_v2, 0xff, (size_t) tc.rows * sel_cap * 4, st), "z id v2");
                ck(cudaMemsetAsync(d_cnt_v2, 0, (size_t) tc.rows * 4, st), "z cnt v2");
                q4_qsa_topk(d_sc, tc.score_stride, d_ids_v2, sel_cap, d_cnt_v2, top_blocks, idx_block, tc.pos,
                            tc.rows, st, at_p);
                ck(cudaStreamSynchronize(st), "sync tk v2");
                const auto h_ids_v2 = d_download(d_ids_v2, (size_t) tc.rows * sel_cap);
                const auto h_cnt_v2 = d_download(d_cnt_v2, tc.rows);

                for (int r = 0; r < tc.rows; ++r) {
                    if (h_cnt_v2[r] != h_cnt_ref[r]) {
                        std::fprintf(stderr, "FAIL topk_v2 %s mode=%d r=%d: cnt got=%d ref=%d\n",
                                     tc.name, mode, r, h_cnt_v2[r], h_cnt_ref[r]);
                        std::exit(1);
                    }
                    const int c = h_cnt_ref[r];
                    for (int i = 0; i < c; ++i) {
                        const int32_t g = h_ids_v2[(size_t) r * sel_cap + i];
                        const int32_t e = h_ids_ref[(size_t) r * sel_cap + i];
                        if (g != e) {
                            std::fprintf(stderr, "FAIL topk_v2 %s mode=%d r=%d idx=%d/%d: got=%d ref=%d\n",
                                         tc.name, mode, r, i, c, g, e);
                            std::exit(1);
                        }
                    }
                }
            }
            cudaFree(d_sc);
            cudaFree(d_ids_ref);
            cudaFree(d_cnt_ref);
            cudaFree(d_ids_v2);
            cudaFree(d_cnt_v2);
        }
        cudaFree(d_at);
    }

    q4_qsa_select_v2_override(-1);
    std::printf("[PASS] test_qsa_select_v2 (rg bitwise + BF16/3xTF32 TC scores + partitioned/cluster/reg/wide top-k bitwise + ties + NaN)\n");
}

// ============================================================================
// Test 5: Batched RO GDN + PLE Verify & Partial Commit + Batch DF2 Tap Gather
// ============================================================================
void test_batch_ro_gdn_ple_taps(std::mt19937& rng, cudaStream_t st) {
    constexpr int s_dim = 128;
    constexpr int k_heads = 4;
    constexpr int v_heads = 8;
    constexpr int conv_dim = (2 * k_heads + v_heads) * s_dim;
    constexpr int d_inner = v_heads * s_dim;
    constexpr int n_segs = 4;
    constexpr int m_per = 4;
    constexpr int total_rows = n_segs * m_per;
    const int kept_arr[n_segs] = {0, 1, 2, 4};

    // --- 5a. GDN RO verify + partial commit vs in-place ground truth ---
    {
        auto h_qkv_gate = make_randn((size_t) total_rows * (conv_dim + d_inner), rng, 0.35f);
        auto h_beta_alpha = make_randn((size_t) total_rows * (2 * v_heads), rng, 0.5f);
        auto h_conv_w = make_randn((size_t) conv_dim * 4, rng, 0.25f);
        auto h_dt = make_randn(v_heads, rng, 0.3f);
        auto h_a = make_randn(v_heads, rng, 0.2f);
        for (float& x : h_a) x = -std::fabs(x) - 0.1f;
        auto h_onorm = make_randn(s_dim, rng, 0.2f);
        for (float& x : h_onorm) x += 1.0f;

        const size_t past_f = (size_t) 3 * conv_dim;
        const size_t st_f = (size_t) v_heads * s_dim * s_dim;
        const size_t seq_f = past_f + st_f;

        std::vector<std::vector<float>> init_past(n_segs), init_state(n_segs);
        for (int s = 0; s < n_segs; ++s) {
            init_past[(size_t) s] = make_randn(past_f, rng, 0.3f);
            init_state[(size_t) s] = make_randn(st_f, rng, 0.2f);
        }

        float* d_qg = d_upload(h_qkv_gate);
        float* d_ba = d_upload(h_beta_alpha);
        float* d_cw = d_upload(h_conv_w);
        float* d_dt = d_upload(h_dt);
        float* d_a = d_upload(h_a);
        float* d_on = d_upload(h_onorm);

        float* d_ro_raw = d_alloc<float>((size_t) total_rows * conv_dim);
        float* d_ro_qkv = d_alloc<float>((size_t) total_rows * conv_dim);
        float* d_ro_alpha = d_alloc<float>((size_t) total_rows * v_heads);
        float* d_ro_beta = d_alloc<float>((size_t) total_rows * v_heads);
        float* d_ro_out = d_alloc<float>((size_t) total_rows * d_inner);

        float* d_ref_qkv = d_alloc<float>((size_t) total_rows * conv_dim);
        float* d_ref_alpha = d_alloc<float>((size_t) total_rows * v_heads);
        float* d_ref_beta = d_alloc<float>((size_t) total_rows * v_heads);
        float* d_ref_out = d_alloc<float>((size_t) total_rows * d_inner);

        float* d_seq_mem = d_alloc<float>((size_t) n_segs * seq_f);
        std::vector<float*> ref_past(n_segs), ref_state(n_segs);
        std::vector<float*> ref_keep_past(n_segs), ref_keep_state(n_segs);
        Q4GdnSegs ro_segs{}, ref_segs{};
        ro_segs.n_segs = ref_segs.n_segs = n_segs;
        for (int s = 0; s < n_segs; ++s) {
            float* sbase = d_seq_mem + (size_t) s * seq_f;
            ck(cudaMemcpyAsync(sbase, init_past[(size_t) s].data(), past_f * sizeof(float), cudaMemcpyHostToDevice, st),
               "cp ro past");
            ck(cudaMemcpyAsync(sbase + past_f, init_state[(size_t) s].data(), st_f * sizeof(float),
                               cudaMemcpyHostToDevice, st),
               "cp ro state");
            ref_past[(size_t) s] = d_upload(init_past[(size_t) s]);
            ref_state[(size_t) s] = d_upload(init_state[(size_t) s]);
            ref_keep_past[(size_t) s] = d_upload(init_past[(size_t) s]);
            ref_keep_state[(size_t) s] = d_upload(init_state[(size_t) s]);
            ro_segs.first[s] = ref_segs.first[s] = s * m_per;
            ro_segs.rows[s] = ref_segs.rows[s] = m_per;
            ro_segs.past[s] = sbase;
            ro_segs.state[s] = sbase + past_f;
            ref_segs.past[s] = ref_past[(size_t) s];
            ref_segs.state[s] = ref_state[(size_t) s];
        }

        // 1. RO verify must match full in-place decode outputs AND leave d_seq_mem UNMODIFIED!
        q4_gdn_decode_fused_seqs_ro(d_qg, d_ba, d_cw, ro_segs, d_ro_raw, d_ro_qkv, d_ro_alpha, d_ro_beta,
                                    d_dt, d_a, d_on, d_ro_out, nullptr, s_dim, v_heads, k_heads, total_rows, 1e-6f, st);
        q4_gdn_decode_fused_seqs(d_qg, d_ba, d_cw, ref_segs, d_ref_qkv, d_ref_alpha, d_ref_beta,
                                 d_dt, d_a, d_on, d_ref_out, nullptr, s_dim, v_heads, k_heads, total_rows, 1e-6f, st);
        ck(cudaStreamSynchronize(st), "sync gdn ro vs ref");

        const auto h_ro_out = d_download(d_ro_out, (size_t) total_rows * d_inner);
        const auto h_ref_out = d_download(d_ref_out, (size_t) total_rows * d_inner);
        for (size_t i = 0; i < h_ro_out.size(); ++i) {
            if (std::fabs(h_ro_out[i] - h_ref_out[i]) > 1e-5f) {
                std::fprintf(stderr, "FAIL gdn_ro output mismatch at %zu: ro=%g ref=%g\n", i, h_ro_out[i], h_ref_out[i]);
                std::exit(1);
            }
        }
        for (int s = 0; s < n_segs; ++s) {
            const auto hp = d_download(d_seq_mem + (size_t) s * seq_f, past_f);
            const auto hs = d_download(d_seq_mem + (size_t) s * seq_f + past_f, st_f);
            if (hp != init_past[(size_t) s] || hs != init_state[(size_t) s]) {
                std::fprintf(stderr, "FAIL gdn_ro mutated state on seg %d before commit!\n", s);
                std::exit(1);
            }
        }

        // 2. Partial commit kept={0, 1, 2, 4} via q4_gdn_commit_segs_all_layers must match in-place kept[s] rows!
        Q4BatchGdnRoLayer layer{};
        layer.past_off = 0;
        layer.state_off = past_f;
        layer.raw_qkv = d_ro_raw;
        layer.qkv = d_ro_qkv;
        layer.alpha = d_ro_alpha;
        layer.beta = d_ro_beta;
        Q4BatchGdnRoLayer* d_layers = d_alloc<Q4BatchGdnRoLayer>(1);
        ck(cudaMemcpyAsync(d_layers, &layer, sizeof(layer), cudaMemcpyHostToDevice, st), "cp gdn ro layer");

        Q4BatchCommitSegs csegs{};
        csegs.n_segs = n_segs;
        for (int s = 0; s < n_segs; ++s) {
            csegs.first[s] = s * m_per;
            csegs.keep[s] = kept_arr[s];
            csegs.state_base[s] = d_seq_mem + (size_t) s * seq_f;
        }
        q4_gdn_commit_segs_all_layers(d_layers, 1, csegs, s_dim, v_heads, k_heads, st);

        // Reference: run in-place on exactly kept[s] rows for s with kept[s] > 0
        Q4GdnSegs ksegs{};
        for (int s = 0; s < n_segs; ++s) {
            if (kept_arr[s] <= 0) continue;
            const int k = ksegs.n_segs++;
            ksegs.first[k] = s * m_per;
            ksegs.rows[k] = kept_arr[s];
            ksegs.past[k] = ref_keep_past[(size_t) s];
            ksegs.state[k] = ref_keep_state[(size_t) s];
        }
        q4_gdn_decode_fused_seqs(d_qg, d_ba, d_cw, ksegs, d_ref_qkv, d_ref_alpha, d_ref_beta,
                                 d_dt, d_a, d_on, d_ref_out, nullptr, s_dim, v_heads, k_heads, total_rows, 1e-6f, st);
        ck(cudaStreamSynchronize(st), "sync gdn commit");

        for (int s = 0; s < n_segs; ++s) {
            const auto got_p = d_download(d_seq_mem + (size_t) s * seq_f, past_f);
            const auto got_s = d_download(d_seq_mem + (size_t) s * seq_f + past_f, st_f);
            const auto exp_p = d_download(ref_keep_past[(size_t) s], past_f);
            const auto exp_s = d_download(ref_keep_state[(size_t) s], st_f);
            for (size_t i = 0; i < past_f; ++i) {
                if (std::fabs(got_p[i] - exp_p[i]) > 1e-6f) {
                    std::fprintf(stderr, "FAIL gdn_commit past seg=%d kept=%d i=%zu: got=%g exp=%g\n",
                                 s, kept_arr[s], i, got_p[i], exp_p[i]);
                    std::exit(1);
                }
            }
            for (size_t i = 0; i < st_f; ++i) {
                if (std::fabs(got_s[i] - exp_s[i]) > 1e-5f) {
                    std::fprintf(stderr, "FAIL gdn_commit state seg=%d kept=%d i=%zu: got=%g exp=%g\n",
                                 s, kept_arr[s], i, got_s[i], exp_s[i]);
                    std::exit(1);
                }
            }
        }
        cudaFree(d_seq_mem);
        cudaFree(d_layers);
        for (int s = 0; s < n_segs; ++s) {
            cudaFree(ref_past[(size_t) s]);
            cudaFree(ref_state[(size_t) s]);
            cudaFree(ref_keep_past[(size_t) s]);
            cudaFree(ref_keep_state[(size_t) s]);
        }
        cudaFree(d_qg); cudaFree(d_ba); cudaFree(d_cw); cudaFree(d_dt); cudaFree(d_a); cudaFree(d_on);
        cudaFree(d_ro_raw); cudaFree(d_ro_qkv); cudaFree(d_ro_alpha); cudaFree(d_ro_beta); cudaFree(d_ro_out);
        cudaFree(d_ref_qkv); cudaFree(d_ref_alpha); cudaFree(d_ref_beta); cudaFree(d_ref_out);
    }

    // --- 5b. PLE RO verify + partial commit vs in-place ground truth ---
    {
        constexpr int hc_dim = 512;
        constexpr int ple_k = 3;
        constexpr int ple_dil = 2;
        constexpr int hlen = (ple_k - 1) * ple_dil;
        auto h_ple_in = make_randn((size_t) total_rows * hc_dim, rng, 0.4f);
        auto h_ple_gate = make_randn((size_t) total_rows * hc_dim, rng, 0.4f);
        auto h_r_init = make_randn((size_t) total_rows * hc_dim, rng, 0.4f);
        auto h_w = make_randn((size_t) ple_k * hc_dim, rng, 0.3f);
        auto h_hist_init = make_randn((size_t) n_segs * hlen * hc_dim, rng, 0.3f);

        float* d_in = d_upload(h_ple_in);
        float* d_gate = d_upload(h_ple_gate);
        float* d_ro_in = d_alloc<float>((size_t) total_rows * hc_dim);
        float* d_r_ro = d_upload(h_r_init);
        float* d_r_ref = d_upload(h_r_init);
        float* d_w = d_upload(h_w);
        float* d_hist_ro = d_upload(h_hist_init);
        float* d_hist_ref = d_upload(h_hist_init);
        float* d_hist_keep = d_upload(h_hist_init);

        SeqStates ro_s{}, ref_s{}, keep_s{};
        ro_s.n = ref_s.n = n_segs;
        Q4BatchCommitSegs csegs{};
        csegs.n_segs = n_segs;
        for (int s = 0; s < n_segs; ++s) {
            ro_s.first[s] = ref_s.first[s] = s * m_per;
            ro_s.rows[s] = ref_s.rows[s] = m_per;
            ro_s.state[s] = d_hist_ro + (size_t) s * hlen * hc_dim;
            ref_s.state[s] = d_hist_ref + (size_t) s * hlen * hc_dim;
            csegs.first[s] = s * m_per;
            csegs.keep[s] = kept_arr[s];
            csegs.state_base[s] = d_hist_ro + (size_t) s * hlen * hc_dim;
            if (kept_arr[s] > 0) {
                const int k = keep_s.n++;
                keep_s.first[k] = s * m_per;
                keep_s.rows[k] = kept_arr[s];
                keep_s.state[k] = d_hist_keep + (size_t) s * hlen * hc_dim;
            }
        }
        q4_ple_conv_res_segs_ro(d_in, d_gate, d_w, ro_s, d_ro_in, d_r_ro, hc_dim, ple_k, ple_dil, st);
        q4_ple_conv_res_seqs(d_in, d_gate, d_w, ref_s, d_r_ref, hc_dim, ple_k, ple_dil, st);
        ck(cudaStreamSynchronize(st), "sync ple ro");

        const auto h_r_ro_out = d_download(d_r_ro, h_r_init.size());
        const auto h_r_ref_out = d_download(d_r_ref, h_r_init.size());
        for (size_t i = 0; i < h_r_ro_out.size(); ++i) {
            if (std::fabs(h_r_ro_out[i] - h_r_ref_out[i]) > 1e-6f) {
                std::fprintf(stderr, "FAIL ple_ro output mismatch at %zu: ro=%g ref=%g\n",
                             i, h_r_ro_out[i], h_r_ref_out[i]);
                std::exit(1);
            }
        }
        if (d_download(d_hist_ro, h_hist_init.size()) != h_hist_init) {
            std::fprintf(stderr, "FAIL ple_ro mutated hist before commit!\n");
            std::exit(1);
        }
        q4_ple_hist_commit_segs(d_ro_in, 0, csegs, hc_dim, ple_k, ple_dil, st);
        q4_ple_conv_res_seqs(d_in, d_gate, d_w, keep_s, d_r_ref, hc_dim, ple_k, ple_dil, st);
        ck(cudaStreamSynchronize(st), "sync ple commit");
        const auto got_h = d_download(d_hist_ro, h_hist_init.size());
        const auto exp_h = d_download(d_hist_keep, h_hist_init.size());
        if (got_h != exp_h) {
            std::fprintf(stderr, "FAIL ple_commit hist mismatch!\n");
            std::exit(1);
        }
        cudaFree(d_in); cudaFree(d_gate); cudaFree(d_ro_in); cudaFree(d_r_ro); cudaFree(d_r_ref); cudaFree(d_w);
        cudaFree(d_hist_ro); cudaFree(d_hist_ref); cudaFree(d_hist_keep);
    }

    // --- 5c. q4_gather_batch_df2_taps ---
    {
        constexpr int tap_floats = 5 * 128;
        auto h_src = make_randn((size_t) total_rows * tap_floats, rng, 1.0f);
        float* d_src = d_upload(h_src);
        Q4TapGatherMap gmap{};
        const int picks[] = {0, 4, 5, 8, 9, 10, 12};
        gmap.n_rows = 7;
        for (int i = 0; i < gmap.n_rows; ++i) gmap.src_row[i] = picks[i];
        float* d_dst = d_alloc<float>((size_t) gmap.n_rows * tap_floats);
        q4_gather_batch_df2_taps(d_src, d_dst, gmap, tap_floats, st);
        ck(cudaStreamSynchronize(st), "sync tap gather");
        const auto h_dst = d_download(d_dst, (size_t) gmap.n_rows * tap_floats);
        for (int r = 0; r < gmap.n_rows; ++r) {
            for (int c = 0; c < tap_floats; ++c) {
                const float g = h_dst[(size_t) r * tap_floats + c];
                const float e = h_src[(size_t) picks[r] * tap_floats + c];
                if (g != e) {
                    std::fprintf(stderr, "FAIL tap_gather r=%d c=%d: got=%g exp=%g\n", r, c, g, e);
                    std::exit(1);
                }
            }
        }
        cudaFree(d_src);
        cudaFree(d_dst);
    }

    std::printf("[PASS] test_batch_ro_gdn_ple_taps (GDN RO+partial commit kept={0,1,2,4}, PLE RO+commit, DF2 tap gather)\n");
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("SKIP: no CUDA GPU available\n");
        return 77;
    }
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("poly_qsa_gdn_opt_test on %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount);
    if (prop.major < 8) {
        std::printf("SKIP: requires SM80+ (found sm_%d%d)\n", prop.major, prop.minor);
        return 77;
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    std::mt19937 rng(20261207u);

    test_default_on_and_override();
    test_qsa_v3(rng, st);
    test_fdec_xor(rng, st);
    test_gdn_prompt(rng, st);
    test_qsa_select_v2(rng, st);
    test_batch_ro_gdn_ple_taps(rng, st);

    ck(cudaStreamDestroy(st), "cudaStreamDestroy");
    std::printf("ALL PASSED\n");
    return 0;
}
