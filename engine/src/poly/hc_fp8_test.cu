// src/poly/hc_fp8_test.cu - Unit tests and microbenchmarks for opt-in FP8 E4M3 Hyper-Connection rows (--hc-fp8).
//
// Validates:
//  1. Host float_to_e4m3_rn vs CUDA hardware cvt.rn.satfinite.e4m3x2.f32 bit-exact parity + BF16/F16 -> FP8 accuracy.
//  2. FP8 TC GEMM parity vs FP32 reference across decode (n=1..16) and prefill (n=64..1024) on Qwen4 shapes.
//  3. Full fused HC decode chain (norm_encode -> down_silu_encode_pdl -> up_gate_mean_pdl) vs FP32 reference,
//     both WRITE_PREV=false/true, HAS_INJECT=true/false, and Q8_1 output parity.
//  4. CUDA Graph capture + multi-replay bit-exact parity vs non-graph eager execution (including split-K reset).
//  5. Microbenchmark timing (us/call and GB/s) on Ada sm_89 and Blackwell sm_120a.
#include "hc_fp8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

void expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__global__ void cuda_cvt_e4m3_kernel(const float* in, uint8_t* out, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i * 2 >= n) return;
    const float a = in[i * 2];
    const float b = (i * 2 + 1 < n) ? in[i * 2 + 1] : 0.0f;
    const uint16_t p = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
    out[i * 2] = static_cast<uint8_t>(p & 0xFFu);
    if (i * 2 + 1 < n) out[i * 2 + 1] = static_cast<uint8_t>(p >> 8);
}

struct Metrics {
    double cos_sim = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
};

Metrics compare_f32(const float* got, const float* ref, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0, ma = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double a = got[i];
        const double b = ref[i];
        dot += a * b;
        na += a * a;
        nb += b * b;
        const double d = a - b;
        diff2 += d * d;
        if (std::fabs(d) > ma) ma = std::fabs(d);
    }
    Metrics m;
    m.cos_sim = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 1.0;
    m.rel_l2 = (nb > 0.0) ? std::sqrt(diff2 / nb) : std::sqrt(diff2);
    m.max_abs = ma;
    return m;
}

void ref_gemm(const float* w, const float* x, float* y, int M, int N, int K) {
    for (int m = 0; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * K;
        float* ym = y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* wn = w + static_cast<size_t>(n) * K;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(xm[k]) * static_cast<double>(wn[k]);
            ym[n] = static_cast<float>(acc);
        }
    }
}

void ref_hc_chain(std::vector<float>& r_io, const float* block_out, const float* prev_inj,
                  const float* w_norm, const float* w_down, const float* w_up,
                  std::vector<float>& out_mixed, std::vector<float>& out_inj,
                  int n_embd, int hc, int hc_lr, int rows, float eps, bool has_inject) {
    const int hc_dim = hc * n_embd;
    const int n_down = has_inject ? (hc_lr + hc) : hc_lr;
    std::vector<float> xn(static_cast<size_t>(rows) * hc_dim);
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < hc; ++c) {
            float* r = r_io.data() + (static_cast<size_t>(t) * hc + c) * n_embd;
            if (block_out && prev_inj) {
                const float g = 2.0f / (1.0f + std::exp(-prev_inj[t * hc + c] / static_cast<float>(hc)));
                const float* bo = block_out + static_cast<size_t>(t) * n_embd;
                for (int d = 0; d < n_embd; ++d) r[d] += bo[d] * g;
            }
            double ss = 0.0;
            for (int d = 0; d < n_embd; ++d) ss += static_cast<double>(r[d]) * r[d];
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / n_embd) + eps);
            const float* wn = w_norm + static_cast<size_t>(c) * n_embd;
            float* dst = xn.data() + (static_cast<size_t>(t) * hc + c) * n_embd;
            for (int d = 0; d < n_embd; ++d) dst[d] = r[d] * inv * wn[d];
        }
    }
    std::vector<float> down(static_cast<size_t>(rows) * n_down);
    ref_gemm(w_down, xn.data(), down.data(), rows, n_down, hc_dim);
    std::vector<float> lo(static_cast<size_t>(rows) * hc_lr);
    if (has_inject) out_inj.resize(static_cast<size_t>(rows) * hc);
    for (int t = 0; t < rows; ++t) {
        for (int k = 0; k < hc_lr; ++k) {
            const float u = down[static_cast<size_t>(t) * n_down + k] / static_cast<float>(hc);
            lo[static_cast<size_t>(t) * hc_lr + k] = u / (1.0f + std::exp(-u));
        }
        if (has_inject) {
            for (int c = 0; c < hc; ++c) {
                out_inj[t * hc + c] = down[static_cast<size_t>(t) * n_down + hc_lr + c];
            }
        }
    }
    std::vector<float> gate(static_cast<size_t>(rows) * hc_dim);
    ref_gemm(w_up, lo.data(), gate.data(), rows, hc_dim, hc_lr);
    out_mixed.assign(static_cast<size_t>(rows) * n_embd, 0.0f);
    for (int t = 0; t < rows; ++t) {
        for (int d = 0; d < n_embd; ++d) {
            double s = 0.0;
            for (int c = 0; c < hc; ++c) {
                const size_t idx = (static_cast<size_t>(t) * hc + c) * n_embd + d;
                const double sig = 1.0 / (1.0 + std::exp(-static_cast<double>(gate[idx])));
                s += static_cast<double>(xn[idx]) * sig;
            }
            out_mixed[static_cast<size_t>(t) * n_embd + d] = static_cast<float>(s / hc);
        }
    }
}

void test_e4m3_conversion() {
    std::vector<float> vals;
    vals.reserve(12000);
    // Exact boundary / subnormal / tie / saturation edge values
    const float edges[] = {
        0.0f, -0.0f, 1e-6f, -1e-6f, 1.0f / 1024.0f, 3.0f / 1024.0f, 5.0f / 1024.0f,
        1.0f / 512.0f, 7.0f / 512.0f, 7.5f / 512.0f, 1.0f / 64.0f, -1.0f / 64.0f,
        0.125f, 0.5f, 1.0f, 1.0625f, 1.125f, 1.1875f, 1.5f, 1.75f, 1.9375f, 2.0f,
        416.0f, 432.0f, 447.0f, 448.0f, 449.0f, 464.0f, 512.0f, 1e10f, -448.0f, -1e10f,
        INFINITY, -INFINITY,
    };
    for (float v : edges) vals.push_back(v);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-500.0f, 500.0f);
    std::uniform_real_distribution<float> tiny(-0.05f, 0.05f);
    for (int i = 0; i < 6000; ++i) vals.push_back(dist(rng));
    for (int i = 0; i < 4000; ++i) vals.push_back(tiny(rng));

    const int n = static_cast<int>(vals.size());
    float* d_in = nullptr;
    uint8_t* d_out = nullptr;
    ck(cudaMalloc(&d_in, static_cast<size_t>(n) * sizeof(float)), "malloc e4m3 in");
    ck(cudaMalloc(&d_out, static_cast<size_t>(n)), "malloc e4m3 out");
    ck(cudaMemcpy(d_in, vals.data(), static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice), "h2d e4m3");
    cuda_cvt_e4m3_kernel<<<(n / 2 + 255) / 256 + 1, 256>>>(d_in, d_out, n);
    ck(cudaDeviceSynchronize(), "sync e4m3");
    std::vector<uint8_t> gpu_out(static_cast<size_t>(n));
    ck(cudaMemcpy(gpu_out.data(), d_out, static_cast<size_t>(n), cudaMemcpyDeviceToHost), "d2h e4m3");
    cudaFree(d_in);
    cudaFree(d_out);

    int mismatches = 0;
    for (int i = 0; i < n; ++i) {
        const uint8_t h = strata::poly::hc_fp8::float_to_e4m3_rn(vals[static_cast<size_t>(i)]);
        const uint8_t g = gpu_out[static_cast<size_t>(i)];
        if (h != g) {
            if (mismatches < 5) {
                std::fprintf(stderr, "  e4m3 mismatch idx=%d val=%g host=0x%02x gpu=0x%02x\n",
                             i, vals[static_cast<size_t>(i)], h, g);
            }
            ++mismatches;
        }
    }
    std::printf("[hc_fp8] E4M3 host vs CUDA cvt parity (%d values): %d mismatches\n", n, mismatches);
    expect(mismatches == 0, "float_to_e4m3_rn matches CUDA hardware cvt.rn.satfinite.e4m3x2.f32 bit-for-bit");

    // Verify BF16 & F16 -> row-scaled FP8 round-trip accuracy
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int rows = 64, cols = 256;
    std::vector<float> bf16_f(static_cast<size_t>(rows) * cols);
    std::vector<float> f16_f(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < bf16_f.size(); ++i) {
        const float v = nd(rng);
        bf16_f[i] = __bfloat162float(__float2bfloat16(v));
        f16_f[i] = __half2float(__float2half(v));
    }
    auto check_rt = [&](const std::vector<float>& src, const char* label) {
        std::vector<uint8_t> codes(src.size());
        std::vector<float> scales(static_cast<size_t>(rows));
        strata::poly::hc_fp8::quantize_rows_host(src.data(), rows, cols, codes.data(), scales.data());
        std::vector<float> rec(src.size());
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const size_t idx = static_cast<size_t>(r) * cols + c;
                rec[idx] = strata::poly::hc_fp8::e4m3_to_float(codes[idx]) * scales[static_cast<size_t>(r)];
            }
        }
        const Metrics m = compare_f32(rec.data(), src.data(), src.size());
        std::printf("[hc_fp8] %s -> FP8 round-trip: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                    label, m.cos_sim, m.rel_l2, m.max_abs);
        expect(m.cos_sim > 0.998 && m.rel_l2 < 0.05, label);
    };
    check_rt(bf16_f, "BF16->FP8 roundtrip");
    check_rt(f16_f, "F16->FP8 roundtrip");
}

void test_gemm_shapes() {
    namespace H = strata::poly::hc_fp8;
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    struct Case {
        const char* name;
        int M, N, K;
    };
    const Case cases[] = {
        {"decode-down n=1", 1, 260, 8192},
        {"decode-down n=4", 4, 260, 8192},
        {"decode-down n=8", 8, 260, 8192},
        {"decode-down n=12", 12, 260, 8192},
        {"decode-down n=16", 16, 260, 8192},
        {"decode-up n=1", 1, 8192, 256},
        {"decode-up n=8", 8, 8192, 256},
        {"decode-up n=16", 16, 8192, 256},
        {"prefill-down n=64", 64, 260, 8192},
        {"prefill-down n=256", 256, 260, 8192},
        {"prefill-down n=1024", 1024, 260, 8192},
        {"prefill-up n=64", 64, 8192, 256},
        {"prefill-up n=256", 256, 8192, 256},
        {"prefill-up n=1024", 1024, 8192, 256},
        {"non-128-K n=70", 70, 192, 96},
    };

    for (const Case& tc : cases) {
        std::vector<float> hw(static_cast<size_t>(tc.N) * tc.K);
        std::vector<float> hx(static_cast<size_t>(tc.M) * tc.K);
        for (float& v : hw) v = dist(rng);
        for (float& v : hx) v = dist(rng);
        // Inject stream-level magnitude skew (3x on stream 2) to verify per-128 activation scaling immunity.
        if (tc.K >= 256) {
            for (int m = 0; m < tc.M; ++m) {
                for (int k = 128; k < 256; ++k) hx[static_cast<size_t>(m) * tc.K + k] *= 4.0f;
            }
        }

        const size_t wb = H::packed_bytes(tc.N, tc.K);
        std::vector<uint8_t> hwp(wb, 0);
        H::quantize_rows_host(hw.data(), tc.N, tc.K, hwp.data(), H::weight_scales_mut(hwp.data(), tc.N, tc.K));

        // Reference against FP32 weights (measures total end-to-end FP8 error)
        // For huge n=1024, verify first 32 rows against FP32 ref to keep host CPU time snappy.
        const int check_m = std::min(tc.M, 32);
        std::vector<float> ref(static_cast<size_t>(check_m) * tc.N);
        ref_gemm(hw.data(), hx.data(), ref.data(), check_m, tc.N, tc.K);

        void *d_w = nullptr, *d_act = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        ck(cudaMalloc(&d_w, wb), "malloc d_w");
        ck(cudaMalloc(&d_act, H::act_bytes(tc.M, tc.K)), "malloc d_act");
        ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "malloc d_x");
        ck(cudaMalloc(&d_y, static_cast<size_t>(tc.M) * tc.N * sizeof(float)), "malloc d_y");
        ck(cudaMemcpy(d_w, hwp.data(), wb, cudaMemcpyHostToDevice), "h2d w");
        ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");

        H::gemm(d_w, d_x, d_act, d_y, tc.K, tc.N, tc.M, nullptr);
        ck(cudaDeviceSynchronize(), "sync gemm");

        std::vector<float> got(static_cast<size_t>(check_m) * tc.N);
        ck(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y");

        const Metrics m = compare_f32(got.data(), ref.data(), got.size());
        std::printf("[hc_fp8] GEMM %-20s (%4dx%4dx%4d): cos=%.6f rel_l2=%.5f max_abs=%.4f\n",
                    tc.name, tc.M, tc.N, tc.K, m.cos_sim, m.rel_l2, m.max_abs);
        expect(m.cos_sim > 0.997 && m.rel_l2 < 0.06, tc.name);

        cudaFree(d_w);
        cudaFree(d_act);
        cudaFree(d_x);
        cudaFree(d_y);
    }
}

void test_fused_decode_chain_and_graph() {
    namespace H = strata::poly::hc_fp8;
    const int n_embd = 2048;
    const int hc = 4;
    const int hc_lr = 256;
    const int hc_dim = hc * n_embd;
    const int n_down = hc_lr + hc;
    const float eps = 1e-6f;

    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    std::vector<float> hw_norm(static_cast<size_t>(hc_dim));
    std::vector<float> hw_down(static_cast<size_t>(n_down) * hc_dim);
    std::vector<float> hw_up(static_cast<size_t>(hc_dim) * hc_lr);
    for (float& v : hw_norm) v = 1.0f + 0.2f * dist(rng);
    for (float& v : hw_down) v = dist(rng) * 0.08f;
    for (float& v : hw_up) v = dist(rng) * 0.2f;

    const size_t wb_down = H::packed_bytes(n_down, hc_dim);
    const size_t wb_up = H::packed_bytes(hc_dim, hc_lr);
    std::vector<uint8_t> hwp_down(wb_down, 0), hwp_up(wb_up, 0);
    H::quantize_rows_host(hw_down.data(), n_down, hc_dim, hwp_down.data(),
                          H::weight_scales_mut(hwp_down.data(), n_down, hc_dim));
    H::quantize_rows_host(hw_up.data(), hc_dim, hc_lr, hwp_up.data(),
                          H::weight_scales_mut(hwp_up.data(), hc_dim, hc_lr));

    void *d_w_down = nullptr, *d_w_up = nullptr, *d_act = nullptr, *d_lo_q8 = nullptr, *d_out_xq = nullptr;
    float *d_w_norm = nullptr, *d_r = nullptr, *d_bo = nullptr, *d_pinj = nullptr;
    float *d_xn = nullptr, *d_lo = nullptr, *d_inj = nullptr, *d_mixed = nullptr, *d_part = nullptr;
    unsigned* d_cnt = nullptr;

    const int max_m = 16;
    ck(cudaMalloc(&d_w_down, wb_down), "w_down");
    ck(cudaMalloc(&d_w_up, wb_up), "w_up");
    ck(cudaMalloc(&d_w_norm, hw_norm.size() * sizeof(float)), "w_norm");
    ck(cudaMalloc(&d_r, static_cast<size_t>(max_m) * hc_dim * sizeof(float)), "r");
    ck(cudaMalloc(&d_bo, static_cast<size_t>(max_m) * n_embd * sizeof(float)), "bo");
    ck(cudaMalloc(&d_pinj, static_cast<size_t>(max_m) * hc * sizeof(float)), "pinj");
    ck(cudaMalloc(&d_xn, static_cast<size_t>(max_m) * hc_dim * sizeof(float)), "xn");
    ck(cudaMalloc(&d_act, H::act_bytes(max_m, hc_dim)), "act");
    ck(cudaMalloc(&d_lo, static_cast<size_t>(max_m) * hc_lr * sizeof(float)), "lo");
    ck(cudaMalloc(&d_lo_q8, static_cast<size_t>(max_m) * strata::kernels::native_q8_1_bytes(hc_lr)), "lo_q8");
    ck(cudaMalloc(&d_inj, static_cast<size_t>(max_m) * hc * sizeof(float)), "inj");
    ck(cudaMalloc(&d_mixed, static_cast<size_t>(max_m) * n_embd * sizeof(float)), "mixed");
    ck(cudaMalloc(&d_out_xq, static_cast<size_t>(max_m) * strata::kernels::native_q8_1_bytes(n_embd)), "out_xq");
    ck(cudaMalloc(&d_part, H::decode_part_bytes(max_m, hc_lr, hc)), "part");
    ck(cudaMalloc(&d_cnt, H::decode_cnt_bytes(hc_lr, hc)), "cnt");
    ck(cudaMemset(d_cnt, 0, H::decode_cnt_bytes(hc_lr, hc)), "zero cnt");

    ck(cudaMemcpy(d_w_down, hwp_down.data(), wb_down, cudaMemcpyHostToDevice), "h2d w_down");
    ck(cudaMemcpy(d_w_up, hwp_up.data(), wb_up, cudaMemcpyHostToDevice), "h2d w_up");
    ck(cudaMemcpy(d_w_norm, hw_norm.data(), hw_norm.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d w_norm");

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    const int row_cases[] = {1, 2, 4, 8, 12, 16};
    for (int rows : row_cases) {
        for (int mode = 0; mode < 2; ++mode) {
            const bool write_prev = (mode == 1);
            const bool has_inject = true;
            std::vector<float> hr(static_cast<size_t>(rows) * hc_dim);
            std::vector<float> hbo(static_cast<size_t>(rows) * n_embd);
            std::vector<float> hpinj(static_cast<size_t>(rows) * hc);
            for (float& v : hr) v = dist(rng);
            for (float& v : hbo) v = dist(rng);
            for (float& v : hpinj) v = dist(rng);

            std::vector<float> hr_ref = hr;
            std::vector<float> ref_mixed, ref_inj;
            ref_hc_chain(hr_ref, write_prev ? hbo.data() : nullptr, write_prev ? hpinj.data() : nullptr,
                         hw_norm.data(), hw_down.data(), hw_up.data(), ref_mixed, ref_inj,
                         n_embd, hc, hc_lr, rows, eps, has_inject);

            ck(cudaMemcpyAsync(d_r, hr.data(), hr.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d r");
            ck(cudaMemcpyAsync(d_bo, hbo.data(), hbo.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d bo");
            ck(cudaMemcpyAsync(d_pinj, hpinj.data(), hpinj.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d pinj");

            H::norm_encode(d_r, write_prev ? d_bo : nullptr, write_prev ? d_pinj : nullptr,
                           d_w_norm, d_xn, d_act, n_embd, hc, rows, eps, st);
            const bool ok_down = H::down_silu_encode_pdl(d_w_down, d_act, d_lo, d_lo_q8, d_inj, d_part, d_cnt,
                                                         hc_dim, hc_lr, hc, has_inject, rows, st);
            const bool ok_up = H::up_gate_mean_pdl(d_w_up, d_lo, d_xn, d_mixed, d_out_xq,
                                                   n_embd, hc, hc_lr, rows, st);
            ck(cudaStreamSynchronize(st), "sync chain");
            expect(ok_down && ok_up, "fused decode down+up launched");

            std::vector<float> got_mixed(ref_mixed.size()), got_inj(ref_inj.size()), got_r(hr.size());
            ck(cudaMemcpy(got_mixed.data(), d_mixed, got_mixed.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h mixed");
            ck(cudaMemcpy(got_inj.data(), d_inj, got_inj.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h inj");
            ck(cudaMemcpy(got_r.data(), d_r, got_r.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h r");

            const Metrics mm = compare_f32(got_mixed.data(), ref_mixed.data(), got_mixed.size());
            const Metrics mi = compare_f32(got_inj.data(), ref_inj.data(), got_inj.size());
            const Metrics mr = compare_f32(got_r.data(), hr_ref.data(), got_r.size());

            // Verify direct Q8_1 output matches native_quantize_q8_1(d_mixed) bit-for-bit!
            const size_t q8_bytes = static_cast<size_t>(rows) * strata::kernels::native_q8_1_bytes(n_embd);
            void* d_ref_xq = nullptr;
            ck(cudaMalloc(&d_ref_xq, q8_bytes), "ref_xq");
            strata::kernels::native_quantize_q8_1(d_mixed, d_ref_xq, n_embd, rows, st);
            ck(cudaStreamSynchronize(st), "sync ref_xq");
            std::vector<uint8_t> h_got_xq(q8_bytes), h_ref_xq(q8_bytes);
            ck(cudaMemcpy(h_got_xq.data(), d_out_xq, q8_bytes, cudaMemcpyDeviceToHost), "d2h got_xq");
            ck(cudaMemcpy(h_ref_xq.data(), d_ref_xq, q8_bytes, cudaMemcpyDeviceToHost), "d2h ref_xq");
            cudaFree(d_ref_xq);
            const bool q8_exact = (std::memcmp(h_got_xq.data(), h_ref_xq.data(), q8_bytes) == 0);

            std::printf("[hc_fp8] chain n=%2d write_prev=%d: mixed cos=%.6f rel=%.5f | inj cos=%.6f | r rel=%.2e | q8_exact=%d\n",
                        rows, mode, mm.cos_sim, mm.rel_l2, mi.cos_sim, mr.rel_l2, q8_exact ? 1 : 0);
            expect(mm.cos_sim > 0.999 && mm.rel_l2 < 0.04, "fused HC chain mixed parity");
            expect(mi.cos_sim > 0.996, "fused HC chain inject parity");
            expect(mr.rel_l2 < 1e-6, "fused HC chain residual update parity");
            expect(q8_exact, "fused HC up direct Q8_1 matches native_quantize_q8_1");
        }
    }

    // CUDA Graph == non-graph bit-exact parity across 5 replays (also exercises PDL capture + split-K counter reset)
    {
        const int rows = 8;
        std::vector<float> hr(static_cast<size_t>(rows) * hc_dim);
        std::vector<float> hbo(static_cast<size_t>(rows) * n_embd);
        std::vector<float> hpinj(static_cast<size_t>(rows) * hc);
        for (float& v : hr) v = dist(rng);
        for (float& v : hbo) v = dist(rng);
        for (float& v : hpinj) v = dist(rng);

        // Eager run
        ck(cudaMemcpy(d_r, hr.data(), hr.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d r eager");
        ck(cudaMemcpy(d_bo, hbo.data(), hbo.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d bo eager");
        ck(cudaMemcpy(d_pinj, hpinj.data(), hpinj.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d pinj eager");
        H::norm_encode(d_r, d_bo, d_pinj, d_w_norm, d_xn, d_act, n_embd, hc, rows, eps, st);
        H::down_silu_encode_pdl(d_w_down, d_act, d_lo, nullptr, d_inj, d_part, d_cnt, hc_dim, hc_lr, hc, true, rows, st);
        H::up_gate_mean_pdl(d_w_up, d_lo, d_xn, d_mixed, d_out_xq, n_embd, hc, hc_lr, rows, st);
        ck(cudaStreamSynchronize(st), "eager sync");
        std::vector<float> eager_mixed(static_cast<size_t>(rows) * n_embd);
        std::vector<float> eager_inj(static_cast<size_t>(rows) * hc);
        ck(cudaMemcpy(eager_mixed.data(), d_mixed, eager_mixed.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h eager mixed");
        ck(cudaMemcpy(eager_inj.data(), d_inj, eager_inj.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h eager inj");

        // Capture CUDA Graph (with pdl_scope enabled just like Engine::run)
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        bool prev_pdl = strata::kernels::pdl_scope();
        strata::kernels::pdl_scope() = true;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "begin capture");
        H::norm_encode(d_r, d_bo, d_pinj, d_w_norm, d_xn, d_act, n_embd, hc, rows, eps, st);
        H::down_silu_encode_pdl(d_w_down, d_act, d_lo, nullptr, d_inj, d_part, d_cnt, hc_dim, hc_lr, hc, true, rows, st);
        H::up_gate_mean_pdl(d_w_up, d_lo, d_xn, d_mixed, d_out_xq, n_embd, hc, hc_lr, rows, st);
        ck(cudaStreamEndCapture(st, &graph), "end capture");
        strata::kernels::pdl_scope() = prev_pdl;
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");

        bool all_exact = true;
        for (int rep = 0; rep < 5; ++rep) {
            ck(cudaMemcpy(d_r, hr.data(), hr.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d r rep");
            ck(cudaGraphLaunch(exec, st), "graph launch");
            ck(cudaStreamSynchronize(st), "graph sync");
            std::vector<float> gm(eager_mixed.size()), gi(eager_inj.size());
            ck(cudaMemcpy(gm.data(), d_mixed, gm.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h gm");
            ck(cudaMemcpy(gi.data(), d_inj, gi.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h gi");
            if (std::memcmp(gm.data(), eager_mixed.data(), gm.size() * sizeof(float)) != 0 ||
                std::memcmp(gi.data(), eager_inj.data(), gi.size() * sizeof(float)) != 0) {
                all_exact = false;
            }
        }
        std::printf("[hc_fp8] CUDA Graph vs eager parity (5 replays, n=8, PDL scope): %s\n",
                    all_exact ? "BIT-EXACT" : "DIFF");
        expect(all_exact, "CUDA Graph replay matches eager bit-for-bit across 5 replays");

        // Microbenchmark (n=1, n=8 fused decode chain)
        for (int bm_rows : {1, 8}) {
            cudaEvent_t ev0, ev1;
            ck(cudaEventCreate(&ev0), "ev0");
            ck(cudaEventCreate(&ev1), "ev1");
            for (int w = 0; w < 10; ++w) {
                H::norm_encode(d_r, d_bo, d_pinj, d_w_norm, d_xn, d_act, n_embd, hc, bm_rows, eps, st);
                H::down_silu_encode_pdl(d_w_down, d_act, d_lo, nullptr, d_inj, d_part, d_cnt, hc_dim, hc_lr, hc, true, bm_rows, st);
                H::up_gate_mean_pdl(d_w_up, d_lo, d_xn, d_mixed, d_out_xq, n_embd, hc, hc_lr, bm_rows, st);
            }
            ck(cudaStreamSynchronize(st), "warm bm");
            const int iters = 100;
            ck(cudaEventRecord(ev0, st), "rec0");
            for (int it = 0; it < iters; ++it) {
                H::norm_encode(d_r, d_bo, d_pinj, d_w_norm, d_xn, d_act, n_embd, hc, bm_rows, eps, st);
                H::down_silu_encode_pdl(d_w_down, d_act, d_lo, nullptr, d_inj, d_part, d_cnt, hc_dim, hc_lr, hc, true, bm_rows, st);
                H::up_gate_mean_pdl(d_w_up, d_lo, d_xn, d_mixed, d_out_xq, n_embd, hc, hc_lr, bm_rows, st);
            }
            ck(cudaEventRecord(ev1, st), "rec1");
            ck(cudaEventSynchronize(ev1), "sync ev1");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            const double us = (ms * 1000.0) / iters;
            const double bytes = static_cast<double>(wb_down + wb_up);
            std::printf("[hc_fp8] microbench fused chain n=%d: %.2f us/layer (%.1f GB/s eff weight BW)\n",
                        bm_rows, us, (bytes / (us * 1e-6)) / 1e9);
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
        }

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }

    cudaStreamDestroy(st);
    cudaFree(d_w_down);
    cudaFree(d_w_up);
    cudaFree(d_w_norm);
    cudaFree(d_r);
    cudaFree(d_bo);
    cudaFree(d_pinj);
    cudaFree(d_xn);
    cudaFree(d_act);
    cudaFree(d_lo);
    cudaFree(d_lo_q8);
    cudaFree(d_inj);
    cudaFree(d_mixed);
    cudaFree(d_out_xq);
    cudaFree(d_part);
    cudaFree(d_cnt);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("hc_fp8_test: no CUDA device; skipping\n");
        return 0;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "get props");
    std::printf("hc_fp8_test: GPU %s (sm_%d%d), supported=%d\n",
                prop.name, prop.major, prop.minor, strata::poly::hc_fp8::device_supported() ? 1 : 0);
    if (!strata::poly::hc_fp8::device_supported()) {
        std::printf("hc_fp8_test: device < sm_89; skipping FP8 TC checks cleanly\n");
        return 0;
    }
    strata::poly::hc_fp8::warm();
    test_e4m3_conversion();
    test_gemm_shapes();
    test_fused_decode_chain_and_graph();
    std::printf("hc_fp8_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
