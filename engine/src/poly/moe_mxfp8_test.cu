// src/poly/moe_mxfp8_test.cu - Hardware verification and microbench suite for Blackwell sm_120a MXFP8 routed experts.
//
// Validates:
//  (a) Q8_0 -> MXFP8 host & GPU conversion accuracy and bit-exact host==GPU parity.
//  (b) Blackwell sm_120a mxf8f6f4 TC prefill (m=32..1024) & decode (m=1..16) numerical parity vs FP32 reference,
//      including fused SwiGLU, down projection, multi-expert deduplication, and CUDA Graph capture/replay.
//  (c) Microbench speedup vs Q8_0 Mmq (prefill) and Q8_0 native_mmvq_ids (decode) on real Blackwell sm_120a.
//  (d) On < sm_120 (e.g. Ada sm_89 4090 D), verifies host converter + cleanly reports skip/unsupported with exit 0.
#include "moe_mxfp8.hpp"

#include "hc_fp8.hpp"
#include "mmq.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/act.hpp"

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

struct Metrics {
    double cos_sim = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
};

Metrics compare_f32(const float* got, const float* ref, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0, d2 = 0.0, ma = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double a = got[i];
        const double b = ref[i];
        dot += a * b;
        na += a * a;
        nb += b * b;
        const double d = a - b;
        d2 += d * d;
        if (std::fabs(d) > ma) ma = std::fabs(d);
    }
    Metrics m;
    m.cos_sim = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 1.0;
    m.rel_l2 = (nb > 0.0) ? std::sqrt(d2 / nb) : std::sqrt(d2);
    m.max_abs = ma;
    return m;
}

float ue8m0_to_f32(uint8_t s) {
    if (s == 0u) return std::ldexp(1.0f, -127);
    if (s == 0xFFu) return 0.0f;
    return std::ldexp(1.0f, static_cast<int>(s) - 127);
}

void dequant_mxfp8_host(const uint8_t* src, float* dst, int64_t n_rows, int64_t n_cols) {
    const int64_t ng = n_rows * (n_cols / 128);
    for (int64_t g = 0; g < ng; ++g) {
        const uint8_t* blk = src + g * 132;
        for (int sub = 0; sub < 4; ++sub) {
            const float sc = ue8m0_to_f32(blk[sub]);
            for (int i = 0; i < 32; ++i) {
                dst[g * 128 + sub * 32 + i] = strata::poly::hc_fp8::e4m3_to_float(blk[4 + sub * 32 + i]) * sc;
            }
        }
    }
}

void test_q8_to_mxfp8_conversion(bool run_gpu) {
    namespace M = strata::poly::moe_mxfp8;
    const int rows = 128, cols = 512;
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.3f);

    std::vector<float> src_f(static_cast<size_t>(rows) * cols);
    for (float& v : src_f) v = dist(rng);

    const size_t q8_bytes = strata::quant::row_bytes(8, cols) * static_cast<size_t>(rows);
    std::vector<uint8_t> h_q8(q8_bytes);
    for (int r = 0; r < rows; ++r) {
        strata::quant::quantize_q8_0_ref(src_f.data() + static_cast<size_t>(r) * cols,
                                         h_q8.data() + static_cast<size_t>(r) * strata::quant::row_bytes(8, cols),
                                         cols);
    }

    const size_t mx_bytes = M::matrix_bytes(rows, cols);
    std::vector<uint8_t> h_mx(mx_bytes, 0);
    M::convert_q8_0_host(h_q8.data(), h_mx.data(), rows, cols);

    std::vector<float> rec(src_f.size());
    dequant_mxfp8_host(h_mx.data(), rec.data(), rows, cols);
    const Metrics m = compare_f32(rec.data(), src_f.data(), src_f.size());
    std::printf("[moe_mxfp8] Q8_0 -> MXFP8 host accuracy (%dx%d, %.1f KiB vs %.1f KiB Q8_0): cos=%.6f rel_l2=%.5f\n",
                rows, cols, mx_bytes / 1024.0, q8_bytes / 1024.0, m.cos_sim, m.rel_l2);
    expect(mx_bytes < q8_bytes, "MXFP8 is strictly smaller than Q8_0");
    expect(m.cos_sim > 0.996 && m.rel_l2 < 0.08, "Q8_0 -> MXFP8 host conversion accuracy");

    if (run_gpu) {
        void *d_q8 = nullptr, *d_mx = nullptr;
        ck(cudaMalloc(&d_q8, q8_bytes), "d_q8");
        ck(cudaMalloc(&d_mx, mx_bytes), "d_mx");
        ck(cudaMemcpy(d_q8, h_q8.data(), q8_bytes, cudaMemcpyHostToDevice), "h2d q8");
        M::convert_q8_0_gpu(d_q8, d_mx, rows, cols, nullptr);
        ck(cudaDeviceSynchronize(), "sync cvt");
        std::vector<uint8_t> g_mx(mx_bytes, 0);
        ck(cudaMemcpy(g_mx.data(), d_mx, mx_bytes, cudaMemcpyDeviceToHost), "d2h mx");
        cudaFree(d_q8);
        cudaFree(d_mx);
        const bool exact = (std::memcmp(h_mx.data(), g_mx.data(), mx_bytes) == 0);
        std::printf("[moe_mxfp8] Q8_0 -> MXFP8 host == GPU parity: %s\n", exact ? "BIT-EXACT" : "DIFF");
        expect(exact, "convert_q8_0_host matches convert_q8_0_gpu bit-for-bit");
    }
}

void test_sm120a_prefill_and_decode() {
    namespace M = strata::poly::moe_mxfp8;
    const int n_embd = 2048;
    const int n_ff = 512;
    const int n_exp = 8;
    const int n_used = 4;

    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 0.2f);

    // Build 8 Q8_0 experts and convert to MXFP8 slots (each slot: gate | up | down + tail pad)
    const size_t q8_gu_b = strata::quant::row_bytes(8, n_embd) * static_cast<size_t>(n_ff);
    const size_t q8_d_b = strata::quant::row_bytes(8, n_ff) * static_cast<size_t>(n_embd);
    const size_t q8_slot = ((2 * q8_gu_b + q8_d_b + 64u) + 15u) & ~size_t(15);

    const size_t mx_gu_b = M::matrix_bytes(n_ff, n_embd);
    const size_t mx_d_b = M::matrix_bytes(n_embd, n_ff);
    const size_t mx_slot = ((2 * mx_gu_b + mx_d_b + M::kTailPad) + 15u) & ~size_t(15);

    std::vector<std::vector<float>> f_gate(n_exp), f_up(n_exp), f_down(n_exp);
    std::vector<uint8_t> h_q8_all(static_cast<size_t>(n_exp) * q8_slot, 0);
    std::vector<uint8_t> h_mx_all(static_cast<size_t>(n_exp) * mx_slot, 0);

    for (int e = 0; e < n_exp; ++e) {
        f_gate[e].resize(static_cast<size_t>(n_ff) * n_embd);
        f_up[e].resize(static_cast<size_t>(n_ff) * n_embd);
        f_down[e].resize(static_cast<size_t>(n_embd) * n_ff);
        for (float& v : f_gate[e]) v = dist(rng);
        for (float& v : f_up[e]) v = dist(rng);
        for (float& v : f_down[e]) v = dist(rng);

        uint8_t* qs = h_q8_all.data() + static_cast<size_t>(e) * q8_slot;
        for (int r = 0; r < n_ff; ++r) {
            strata::quant::quantize_q8_0_ref(f_gate[e].data() + static_cast<size_t>(r) * n_embd,
                                             qs + static_cast<size_t>(r) * strata::quant::row_bytes(8, n_embd), n_embd);
            strata::quant::quantize_q8_0_ref(f_up[e].data() + static_cast<size_t>(r) * n_embd,
                                             qs + q8_gu_b + static_cast<size_t>(r) * strata::quant::row_bytes(8, n_embd),
                                             n_embd);
        }
        for (int r = 0; r < n_embd; ++r) {
            strata::quant::quantize_q8_0_ref(f_down[e].data() + static_cast<size_t>(r) * n_ff,
                                             qs + 2 * q8_gu_b + static_cast<size_t>(r) * strata::quant::row_bytes(8, n_ff),
                                             n_ff);
        }

        uint8_t* ms = h_mx_all.data() + static_cast<size_t>(e) * mx_slot;
        M::convert_q8_0_host(qs, ms, n_ff, n_embd);
        M::convert_q8_0_host(qs + q8_gu_b, ms + mx_gu_b, n_ff, n_embd);
        M::convert_q8_0_host(qs + 2 * q8_gu_b, ms + 2 * mx_gu_b, n_embd, n_ff);
    }

    uint8_t *d_q8_all = nullptr, *d_mx_all = nullptr;
    ck(cudaMalloc(&d_q8_all, h_q8_all.size()), "d_q8_all");
    ck(cudaMalloc(&d_mx_all, h_mx_all.size()), "d_mx_all");
    ck(cudaMemcpy(d_q8_all, h_q8_all.data(), h_q8_all.size(), cudaMemcpyHostToDevice), "h2d q8_all");
    ck(cudaMemcpy(d_mx_all, h_mx_all.data(), h_mx_all.size(), cudaMemcpyHostToDevice), "h2d mx_all");

    std::vector<const void*> h_mx_tab(n_exp), h_q8_tab(n_exp);
    for (int e = 0; e < n_exp; ++e) {
        h_mx_tab[e] = d_mx_all + static_cast<size_t>(e) * mx_slot;
        h_q8_tab[e] = d_q8_all + static_cast<size_t>(e) * q8_slot;
    }
    void **d_mx_tab = nullptr, **d_q8_tab = nullptr;
    ck(cudaMalloc(&d_mx_tab, static_cast<size_t>(n_exp) * sizeof(void*)), "d_mx_tab");
    ck(cudaMalloc(&d_q8_tab, static_cast<size_t>(n_exp) * sizeof(void*)), "d_q8_tab");
    ck(cudaMemcpy(d_mx_tab, h_mx_tab.data(), static_cast<size_t>(n_exp) * sizeof(void*), cudaMemcpyHostToDevice), "h2d mx_tab");
    ck(cudaMemcpy(d_q8_tab, h_q8_tab.data(), static_cast<size_t>(n_exp) * sizeof(void*), cudaMemcpyHostToDevice), "h2d q8_tab");

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    auto ref_expert_row = [&](int e, const float* x, float* h_out, float* y_out) {
        for (int r = 0; r < n_ff; ++r) {
            double g = 0.0, u = 0.0;
            const float* wg = f_gate[e].data() + static_cast<size_t>(r) * n_embd;
            const float* wu = f_up[e].data() + static_cast<size_t>(r) * n_embd;
            for (int k = 0; k < n_embd; ++k) {
                g += static_cast<double>(x[k]) * wg[k];
                u += static_cast<double>(x[k]) * wu[k];
            }
            const double silu = g / (1.0 + std::exp(-g));
            h_out[r] = static_cast<float>(silu * u);
        }
        for (int r = 0; r < n_embd; ++r) {
            double acc = 0.0;
            const float* wd = f_down[e].data() + static_cast<size_t>(r) * n_ff;
            for (int k = 0; k < n_ff; ++k) acc += static_cast<double>(h_out[k]) * wd[k];
            y_out[r] = static_cast<float>(acc);
        }
    };

    // ---- (b1) Decode parity (m = 1, 2, 4, 8, 12, 16) + CUDA Graph parity ----
    {
        const int max_m = 16;
        const int max_rr = max_m * n_used;
        float *d_x = nullptr, *d_h = nullptr, *d_y = nullptr;
        void *d_xa = nullptr, *d_ha = nullptr;
        int32_t* d_ids = nullptr;
        ck(cudaMalloc(&d_x, static_cast<size_t>(max_m) * n_embd * sizeof(float)), "dec d_x");
        ck(cudaMalloc(&d_xa, M::act_bytes(max_m, n_embd)), "dec d_xa");
        ck(cudaMalloc(&d_h, static_cast<size_t>(max_rr) * n_ff * sizeof(float)), "dec d_h");
        ck(cudaMalloc(&d_ha, M::act_bytes(max_rr, n_ff)), "dec d_ha");
        ck(cudaMalloc(&d_y, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "dec d_y");
        ck(cudaMalloc(&d_ids, static_cast<size_t>(max_rr) * sizeof(int32_t)), "dec d_ids");

        for (int m : {1, 2, 4, 8, 12, 16}) {
            const int rr = m * n_used;
            std::vector<float> hx(static_cast<size_t>(m) * n_embd);
            for (float& v : hx) v = dist(rng);
            std::vector<int32_t> h_ids(static_cast<size_t>(rr));
            for (int t = 0; t < m; ++t) {
                for (int k = 0; k < n_used; ++k) {
                    h_ids[static_cast<size_t>(t) * n_used + k] = (t + k) % n_exp;
                }
            }

            ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d dec x");
            ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d dec ids");

            M::quantize_act_f32(d_x, m, n_embd, n_embd, d_xa, st);
            M::DecodeArgs gu{};
            gu.table = d_mx_tab;
            gu.ids = d_ids;
            gu.w_off = 0;
            gu.up_off = mx_gu_b;
            gu.act = d_xa;
            gu.act_rows = m;
            gu.dst = d_h;
            gu.ld_dst = n_ff;
            gu.n_tok = m;
            gu.n_used = n_used;
            gu.w_rows = n_ff;
            gu.w_cols = n_embd;
            gu.per_tok_act = true;
            gu.swiglu = true;
            expect(M::run_decode(gu, st), "run_decode gate+up");

            M::quantize_act_f32(d_h, rr, n_ff, n_ff, d_ha, st);
            M::DecodeArgs dn{};
            dn.table = d_mx_tab;
            dn.ids = d_ids;
            dn.w_off = 2 * mx_gu_b;
            dn.act = d_ha;
            dn.act_rows = rr;
            dn.dst = d_y;
            dn.ld_dst = n_embd;
            dn.n_tok = m;
            dn.n_used = n_used;
            dn.w_rows = n_embd;
            dn.w_cols = n_ff;
            dn.per_tok_act = false;
            dn.swiglu = false;
            expect(M::run_decode(dn, st), "run_decode down");
            ck(cudaStreamSynchronize(st), "sync dec");

            std::vector<float> got_h(static_cast<size_t>(rr) * n_ff), got_y(static_cast<size_t>(rr) * n_embd);
            ck(cudaMemcpy(got_h.data(), d_h, got_h.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dec h");
            ck(cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dec y");

            std::vector<float> ref_h(got_h.size()), ref_y(got_y.size());
            for (int p = 0; p < rr; ++p) {
                ref_expert_row(h_ids[static_cast<size_t>(p)],
                               hx.data() + static_cast<size_t>(p / n_used) * n_embd,
                               ref_h.data() + static_cast<size_t>(p) * n_ff,
                               ref_y.data() + static_cast<size_t>(p) * n_embd);
            }
            const Metrics mh = compare_f32(got_h.data(), ref_h.data(), got_h.size());
            const Metrics my = compare_f32(got_y.data(), ref_y.data(), got_y.size());
            std::printf("[moe_mxfp8] decode m=%2d (rr=%2d): swiglu cos=%.6f rel=%.5f | down cos=%.6f rel=%.5f\n",
                        m, rr, mh.cos_sim, mh.rel_l2, my.cos_sim, my.rel_l2);
            expect(mh.cos_sim > 0.992 && my.cos_sim > 0.990, "sm_120a decode mxf8f6f4 parity vs FP32");

            if (m == 8) {
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ex = nullptr;
                ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "dec graph begin");
                M::quantize_act_f32(d_x, m, n_embd, n_embd, d_xa, st);
                M::run_decode(gu, st);
                M::quantize_act_f32(d_h, rr, n_ff, n_ff, d_ha, st);
                M::run_decode(dn, st);
                ck(cudaStreamEndCapture(st, &gr), "dec graph end");
                ck(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0), "dec graph inst");
                ck(cudaMemsetAsync(d_y, 0, got_y.size() * sizeof(float), st), "zero y");
                ck(cudaGraphLaunch(ex, st), "dec graph launch");
                ck(cudaStreamSynchronize(st), "dec graph sync");
                std::vector<float> gy(got_y.size());
                ck(cudaMemcpy(gy.data(), d_y, gy.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h gy");
                const bool exact = (std::memcmp(gy.data(), got_y.data(), gy.size() * sizeof(float)) == 0);
                std::printf("[moe_mxfp8] decode m=8 CUDA Graph parity: %s\n", exact ? "BIT-EXACT" : "DIFF");
                expect(exact, "sm_120a decode CUDA Graph matches eager bit-for-bit");
                cudaGraphExecDestroy(ex);
                cudaGraphDestroy(gr);
            }
        }

        // Decode microbench: MXFP8 decode tile vs Q8_0 native_mmvq_ids (m = 1, 4, 8, 16)
        void *d_xq = nullptr, *d_hq = nullptr;
        float* d_g2 = nullptr;
        ck(cudaMalloc(&d_xq, static_cast<size_t>(max_m) * strata::kernels::native_q8_1_bytes(n_embd)), "bm xq");
        ck(cudaMalloc(&d_hq, static_cast<size_t>(max_rr) * strata::kernels::native_q8_1_bytes(n_ff)), "bm hq");
        ck(cudaMalloc(&d_g2, static_cast<size_t>(max_rr) * 2 * n_ff * sizeof(float)), "bm g2");
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "e0");
        ck(cudaEventCreate(&e1), "e1");
        for (int m : {1, 4, 8, 16}) {
            const int rr = m * n_used;
            std::vector<int32_t> h_ids(static_cast<size_t>(rr));
            for (int t = 0; t < m; ++t)
                for (int k = 0; k < n_used; ++k) h_ids[static_cast<size_t>(t) * n_used + k] = (t + k) % n_exp;
            ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "bm ids");

            auto run_mx = [&]() {
                M::quantize_act_f32(d_x, m, n_embd, n_embd, d_xa, st);
                M::DecodeArgs gu{d_mx_tab, d_ids, 0, mx_gu_b, d_xa, m, d_h, n_ff, m, n_used, n_ff, n_embd, true, true, false, 0.f};
                M::run_decode(gu, st);
                M::quantize_act_f32(d_h, rr, n_ff, n_ff, d_ha, st);
                M::DecodeArgs dn{d_mx_tab, d_ids, 2 * mx_gu_b, 0, d_ha, rr, d_y, n_embd, m, n_used, n_embd, n_ff, false, false, false, 0.f};
                M::run_decode(dn, st);
            };
            auto run_q8 = [&]() {
                strata::kernels::native_quantize_q8_1(d_x, d_xq, n_embd, m, st);
                strata::kernels::MmvqIds gu{d_q8_tab, d_ids, 0, d_xq, strata::kernels::native_q8_1_bytes(n_embd), n_used,
                                            d_g2, static_cast<size_t>(2 * n_ff), true, nullptr, false};
                strata::kernels::native_mmvq_ids(8, gu, rr, n_embd, 2 * n_ff, st);
                for (int r0 = 0; r0 < rr; r0 += 32) {
                    const int chunk = std::min(32, rr - r0);
                    strata::kernels::native_quantize_q8_1(
                        d_h + static_cast<size_t>(r0) * n_ff,
                        static_cast<uint8_t*>(d_hq) + static_cast<size_t>(r0) * strata::kernels::native_q8_1_bytes(n_ff),
                        n_ff, chunk, st);
                }
                strata::kernels::MmvqIds dn{d_q8_tab, d_ids, 2 * q8_gu_b, d_hq, strata::kernels::native_q8_1_bytes(n_ff), 1,
                                            d_y, static_cast<size_t>(n_embd), true, nullptr, false};
                strata::kernels::native_mmvq_ids(8, dn, rr, n_ff, n_embd, st);
            };
            auto bench = [&](auto&& fn) {
                for (int i = 0; i < 10; ++i) fn();
                ck(cudaStreamSynchronize(st), "bm warm");
                const int iters = 100;
                ck(cudaEventRecord(e0, st), "e0");
                for (int i = 0; i < iters; ++i) fn();
                ck(cudaEventRecord(e1, st), "e1");
                ck(cudaEventSynchronize(e1), "sync");
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                return (ms * 1000.0) / iters;
            };
            const double q8_us = bench(run_q8);
            const double mx_us = bench(run_mx);
            std::printf("[moe_mxfp8] BENCH decode m=%2d (rr=%2d): Q8_0_MMVQ=%.2f us  MXFP8_TC=%.2f us  speedup=%.2fx\n",
                        m, rr, q8_us, mx_us, q8_us / mx_us);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(d_xq);
        cudaFree(d_hq);
        cudaFree(d_g2);
        cudaFree(d_x);
        cudaFree(d_xa);
        cudaFree(d_h);
        cudaFree(d_ha);
        cudaFree(d_y);
        cudaFree(d_ids);
    }

    // ---- (b2) Prefill parity (m = 32, 64, 128, 256, 512, 1024) + microbench vs Q8_0 Mmq ----
    {
        strata::poly::Mmq mmq;
        const int max_m = 1024;
        const int max_rr = max_m * n_used;
        float *d_x = nullptr, *d_h = nullptr, *d_y = nullptr, *d_g2 = nullptr;
        void *d_xa = nullptr, *d_ha = nullptr, *d_mqx = nullptr, *d_mqh = nullptr;
        int32_t *d_bounds = nullptr, *d_blk_off = nullptr, *d_src_tok = nullptr, *d_iota = nullptr;

        ck(cudaMalloc(&d_x, static_cast<size_t>(max_m) * n_embd * sizeof(float)), "pf d_x");
        ck(cudaMalloc(&d_xa, M::act_bytes(max_m, n_embd)), "pf d_xa");
        ck(cudaMalloc(&d_h, static_cast<size_t>(max_rr) * n_ff * sizeof(float)), "pf d_h");
        ck(cudaMalloc(&d_ha, M::act_bytes(max_rr, n_ff)), "pf d_ha");
        ck(cudaMalloc(&d_y, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "pf d_y");
        ck(cudaMalloc(&d_g2, static_cast<size_t>(max_rr) * 2 * n_ff * sizeof(float)), "pf d_g2");
        ck(cudaMalloc(&d_mqx, strata::poly::Mmq::q8_bytes(max_rr, n_embd)), "pf d_mqx");
        ck(cudaMalloc(&d_mqh, strata::poly::Mmq::q8_bytes(max_rr, n_ff)), "pf d_mqh");
        ck(cudaMalloc(&d_bounds, static_cast<size_t>(n_exp + 1) * sizeof(int32_t)), "pf bounds");
        ck(cudaMalloc(&d_blk_off, static_cast<size_t>(n_exp + 1) * sizeof(int32_t)), "pf blk_off");
        const size_t ids_pad = static_cast<size_t>(max_rr + strata::poly::Mmq::kIdsTail);
        ck(cudaMalloc(&d_src_tok, ids_pad * sizeof(int32_t)), "pf src_tok");
        ck(cudaMalloc(&d_iota, ids_pad * sizeof(int32_t)), "pf iota");
        ck(cudaMemset(d_src_tok, 0, ids_pad * sizeof(int32_t)), "pf zero src_tok");

        std::vector<int32_t> h_iota(ids_pad, 0);
        for (int i = 0; i < max_rr; ++i) h_iota[static_cast<size_t>(i)] = i;
        ck(cudaMemcpy(d_iota, h_iota.data(), h_iota.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d iota");

        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "pf e0");
        ck(cudaEventCreate(&e1), "pf e1");

        for (int m : {32, 64, 128, 256, 512, 1024}) {
            const int rr = m * n_used;
            std::vector<float> hx(static_cast<size_t>(m) * n_embd);
            for (float& v : hx) v = dist(rng);

            // Balanced routing across the 8 experts: each expert gets rr / n_exp rows
            std::vector<int32_t> h_bounds(static_cast<size_t>(n_exp + 1), 0);
            std::vector<int32_t> h_src_tok(static_cast<size_t>(rr));
            const int per_e = rr / n_exp;
            for (int e = 0; e < n_exp; ++e) {
                h_bounds[static_cast<size_t>(e + 1)] = (e + 1) * per_e;
                for (int r = 0; r < per_e; ++r) {
                    h_src_tok[static_cast<size_t>(e * per_e + r)] = (e * 13 + r) % m;
                }
            }

            ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d pf x");
            ck(cudaMemcpy(d_bounds, h_bounds.data(), h_bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d bounds");
            ck(cudaMemcpy(d_src_tok, h_src_tok.data(), h_src_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d src_tok");

            const int64_t blocks = M::max_prefill_blocks(rr, n_exp);
            auto run_mx_pf = [&]() {
                M::plan_blocks(d_bounds, n_exp, d_blk_off, st);
                M::quantize_act_f32(d_x, m, n_embd, n_embd, d_xa, st);
                M::PrefillArgs gu{};
                gu.base = d_mx_all;
                gu.stride = mx_slot;
                gu.w_off = 0;
                gu.w_rows = 2 * n_ff;
                gu.w_cols = n_embd;
                gu.n = n_exp;
                gu.act = d_xa;
                gu.act_rows = m;
                gu.bounds = d_bounds;
                gu.blk_off = d_blk_off;
                gu.blocks = blocks;
                gu.ids = d_src_tok;
                gu.dst = d_h;
                gu.ld_dst = n_ff;
                gu.swiglu = true;
                expect(M::run_prefill(gu, st), "run_prefill gate+up");

                M::quantize_act_f32(d_h, rr, n_ff, n_ff, d_ha, st);
                M::PrefillArgs dn{};
                dn.base = d_mx_all;
                dn.stride = mx_slot;
                dn.w_off = 2 * mx_gu_b;
                dn.w_rows = n_embd;
                dn.w_cols = n_ff;
                dn.n = n_exp;
                dn.act = d_ha;
                dn.act_rows = rr;
                dn.bounds = d_bounds;
                dn.blk_off = d_blk_off;
                dn.blocks = blocks;
                dn.dst = d_y;
                dn.ld_dst = n_embd;
                dn.swiglu = false;
                expect(M::run_prefill(dn, st), "run_prefill down");
            };

            run_mx_pf();
            ck(cudaStreamSynchronize(st), "sync pf");

            // Check numerical parity on first 32 rows
            const int chk_r = std::min(rr, 32);
            std::vector<float> got_h(static_cast<size_t>(chk_r) * n_ff), got_y(static_cast<size_t>(chk_r) * n_embd);
            ck(cudaMemcpy(got_h.data(), d_h, got_h.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h pf h");
            ck(cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h pf y");

            std::vector<float> ref_h(got_h.size()), ref_y(got_y.size());
            for (int row = 0; row < chk_r; ++row) {
                const int e = row / per_e;
                ref_expert_row(e, hx.data() + static_cast<size_t>(h_src_tok[static_cast<size_t>(row)]) * n_embd,
                               ref_h.data() + static_cast<size_t>(row) * n_ff,
                               ref_y.data() + static_cast<size_t>(row) * n_embd);
            }
            const Metrics mh = compare_f32(got_h.data(), ref_h.data(), got_h.size());
            const Metrics my = compare_f32(got_y.data(), ref_y.data(), got_y.size());

            // Microbench vs Q8_0 MMQ
            const bool by_tok = strata::poly::Mmq::reads_by_index(8, n_embd);
            auto run_mmq_pf = [&]() {
                strata::poly::Mmq::quantize(d_x, by_tok ? nullptr : d_src_tok, d_mqx, 8, n_embd, n_embd,
                                            by_tok ? m : rr, st);
                mmq.mul(d_q8_all, 8, 2 * n_ff, n_embd, q8_slot, n_exp, d_mqx, d_bounds, d_iota,
                        by_tok ? m : rr, per_e, d_g2, 2 * n_ff, st, by_tok ? d_src_tok : nullptr);
                strata::poly::Mmq::quantize(d_h, nullptr, d_mqh, 8, n_ff, n_ff, rr, st);
                mmq.mul(d_q8_all + 2 * q8_gu_b, 8, n_embd, n_ff, q8_slot, n_exp, d_mqh, d_bounds, d_iota, rr, per_e,
                        d_y, n_embd, st, nullptr);
            };
            auto bench = [&](auto&& fn) {
                for (int i = 0; i < 5; ++i) fn();
                ck(cudaStreamSynchronize(st), "pf warm");
                const int iters = 30;
                ck(cudaEventRecord(e0, st), "pf e0");
                for (int i = 0; i < iters; ++i) fn();
                ck(cudaEventRecord(e1, st), "pf e1");
                ck(cudaEventSynchronize(e1), "pf sync");
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, e0, e1), "pf elapsed");
                return (ms * 1000.0) / iters;
            };
            const double mmq_us = bench(run_mmq_pf);
            const double mx_us = bench(run_mx_pf);
            std::printf("[moe_mxfp8] prefill m=%4d (rr=%4d): swiglu cos=%.6f down cos=%.6f | Q8_MMQ=%.1f us  MXFP8_TC=%.1f us  speedup=%.2fx\n",
                        m, rr, mh.cos_sim, my.cos_sim, mmq_us, mx_us, mmq_us / mx_us);
            expect(mh.cos_sim > 0.992 && my.cos_sim > 0.990, "sm_120a prefill mxf8f6f4 parity vs FP32");
        }

        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(d_x);
        cudaFree(d_xa);
        cudaFree(d_h);
        cudaFree(d_ha);
        cudaFree(d_y);
        cudaFree(d_g2);
        cudaFree(d_mqx);
        cudaFree(d_mqh);
        cudaFree(d_bounds);
        cudaFree(d_blk_off);
        cudaFree(d_src_tok);
        cudaFree(d_iota);
    }

    cudaStreamDestroy(st);
    cudaFree(d_mx_tab);
    cudaFree(d_q8_tab);
    cudaFree(d_mx_all);
    cudaFree(d_q8_all);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    try {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("moe_mxfp8_test: no CUDA device; running host converter check only\n");
        test_q8_to_mxfp8_conversion(false);
        std::printf("moe_mxfp8_test: %d checks, %d failed\n", g_checks, g_failed);
        return g_failed ? 1 : 0;
    }

    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    const bool supported = strata::poly::moe_mxfp8::device_supported();
    std::printf("moe_mxfp8_test: GPU %s (sm_%d%d), sm_120a_mxfp8_supported=%d\n",
                prop.name, prop.major, prop.minor, supported ? 1 : 0);

    // Host converter always runs; GPU converter runs on sm_89+ (uses __nv_cvt_float2_to_fp8x2).
    test_q8_to_mxfp8_conversion(prop.major > 8 || (prop.major == 8 && prop.minor >= 9));

    if (!supported) {
        expect(prop.major < 12, "device_supported() must be true on sm_120+ built with 120a");
        std::printf("moe_mxfp8_test: device is sm_%d%d (< sm_120a); skipping Blackwell mxf8f6f4 TC checks cleanly\n",
                    prop.major, prop.minor);
        std::printf("moe_mxfp8_test: %d checks, %d failed\n", g_checks, g_failed);
        return g_failed ? 1 : 0;
    }

    strata::poly::moe_mxfp8::warm();
    test_sm120a_prefill_and_decode();
    std::printf("moe_mxfp8_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNCAUGHT std::exception: %s\n", e.what());
        return 2;
    } catch (...) {
        std::fprintf(stderr, "UNCAUGHT unknown exception\n");
        return 3;
    }
}
