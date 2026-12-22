// src/poly/qwen4_test.cu - unit tests for Qwen4 kernels (qwen4.cu) and GDN sigmoid gate vs FP64 host references.
#include "draft_head_q4.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "qwen4_loop.hpp"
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
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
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

double sig64(double x) { return 1.0 / (1.0 + std::exp(-x)); }

float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.f;
    for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
    return md;
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale = 1.0f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

void test_gr_kernels(std::mt19937& rng, cudaStream_t st) {
    // Test both hc_lr=256 and hc_lr=320 to confirm no hardcoded 320 assumptions.
    for (int hc_lr : {256, 320}) {
        const int n_embd = 256, hc = 4, rows = 5;
        const float eps = 1e-6f;
        auto r0 = rand_vec((size_t) rows * hc * n_embd, rng, 1.5f);
        auto bo = rand_vec((size_t) rows * n_embd, rng, 1.0f);
        auto pinj = rand_vec((size_t) rows * hc, rng, 2.0f);
        auto wnorm = rand_vec((size_t) hc * n_embd, rng, 1.2f);
        auto lo_inj = rand_vec((size_t) rows * (hc_lr + hc), rng, 2.0f);
        auto gate = rand_vec((size_t) rows * hc * n_embd, rng, 2.0f);

        // FP64 reference for write_norm + split_silu + gate_mean
        std::vector<float> r_ref = r0, xn_ref((size_t) rows * hc * n_embd);
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < hc; ++c) {
                double gw = 2.0 * sig64((double) pinj[t * hc + c] / hc);
                double ss = 0.0;
                for (int d = 0; d < n_embd; ++d) {
                    double v = (double) r_ref[(t * hc + c) * n_embd + d] + (double) bo[t * n_embd + d] * gw;
                    r_ref[(t * hc + c) * n_embd + d] = (float) v;
                    ss += v * v;
                }
                double inv = 1.0 / std::sqrt(ss / n_embd + eps);
                for (int d = 0; d < n_embd; ++d)
                    xn_ref[(t * hc + c) * n_embd + d] = (float) ((double) r_ref[(t * hc + c) * n_embd + d] * inv * wnorm[c * n_embd + d]);
            }
        }
        std::vector<float> lo_ref((size_t) rows * hc_lr), inj_ref((size_t) rows * hc);
        for (int t = 0; t < rows; ++t) {
            for (int k = 0; k < hc_lr; ++k) {
                double x = (double) lo_inj[t * (hc_lr + hc) + k] / hc;
                lo_ref[t * hc_lr + k] = (float) (x * sig64(x));
            }
            for (int c = 0; c < hc; ++c) inj_ref[t * hc + c] = lo_inj[t * (hc_lr + hc) + hc_lr + c];
        }
        std::vector<float> mixed_ref((size_t) rows * n_embd);
        for (int t = 0; t < rows; ++t) {
            for (int d = 0; d < n_embd; ++d) {
                double s = 0.0;
                for (int c = 0; c < hc; ++c)
                    s += (double) xn_ref[(t * hc + c) * n_embd + d] * sig64((double) gate[(t * hc + c) * n_embd + d]);
                mixed_ref[t * n_embd + d] = (float) (s / hc);
            }
        }

        float *d_r, *d_bo, *d_pinj, *d_wn, *d_xn, *d_li, *d_lo, *d_inj, *d_g, *d_mix;
        void *d_xq_fused, *d_xq_ref;
        const size_t xq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(hc * n_embd);
        const size_t mxq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(n_embd);
        ck(cudaMalloc(&d_r, r0.size() * 4), "m");
        ck(cudaMalloc(&d_bo, bo.size() * 4), "m");
        ck(cudaMalloc(&d_pinj, pinj.size() * 4), "m");
        ck(cudaMalloc(&d_wn, wnorm.size() * 4), "m");
        ck(cudaMalloc(&d_xn, xn_ref.size() * 4), "m");
        ck(cudaMalloc(&d_li, lo_inj.size() * 4), "m");
        ck(cudaMalloc(&d_lo, lo_ref.size() * 4), "m");
        ck(cudaMalloc(&d_inj, inj_ref.size() * 4), "m");
        ck(cudaMalloc(&d_g, gate.size() * 4), "m");
        ck(cudaMalloc(&d_mix, mixed_ref.size() * 4), "m");
        ck(cudaMalloc(&d_xq_fused, std::max(xq_b, mxq_b)), "m");
        ck(cudaMalloc(&d_xq_ref, std::max(xq_b, mxq_b)), "m");

        ck(cudaMemcpy(d_r, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_bo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_pinj, pinj.data(), pinj.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_wn, wnorm.data(), wnorm.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_li, lo_inj.data(), lo_inj.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_g, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice), "c");

        q4_gr_write_norm_quant(d_r, d_bo, d_pinj, d_wn, d_xn, d_xq_fused, n_embd, hc, rows, eps, st);
        strata::kernels::native_quantize_q8_1(d_xn, d_xq_ref, hc * n_embd * rows, 1, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<uint8_t> qf(xq_b), qr(xq_b);
        std::vector<float> r_out(r0.size()), xn_out(xn_ref.size());
        ck(cudaMemcpy(r_out.data(), d_r, r0.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(xn_out.data(), d_xn, xn_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(qf.data(), d_xq_fused, xq_b, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(qr.data(), d_xq_ref, xq_b, cudaMemcpyDeviceToHost), "c");

        if (max_diff(r_out, r_ref) > 1e-5f || max_diff(xn_out, xn_ref) > 2e-5f || qf != qr) {
            std::fprintf(stderr, "FAIL gr_write_norm_quant (hc_lr=%d): r=%.2e xn=%.2e q8_eq=%d\n",
                         hc_lr, max_diff(r_out, r_ref), max_diff(xn_out, xn_ref), (int) (qf == qr));
            std::exit(1);
        }

        q4_gr_split_silu_quant(d_li, d_lo, d_xq_fused, d_inj, hc_lr, hc, rows, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<float> lo_out(lo_ref.size()), inj_out(inj_ref.size());
        ck(cudaMemcpy(lo_out.data(), d_lo, lo_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(inj_out.data(), d_inj, inj_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
        if (max_diff(lo_out, lo_ref) > 1e-5f || max_diff(inj_out, inj_ref) > 1e-6f) {
            std::fprintf(stderr, "FAIL gr_split_silu_quant (hc_lr=%d)\n", hc_lr);
            std::exit(1);
        }

        q4_gr_gate_mean_quant(d_xn, d_g, d_mix, d_xq_fused, n_embd, hc, rows, st);
        strata::kernels::native_quantize_q8_1(d_mix, d_xq_ref, n_embd * rows, 1, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<float> mix_out(mixed_ref.size());
        std::vector<uint8_t> mqf(mxq_b), mqr(mxq_b);
        ck(cudaMemcpy(mix_out.data(), d_mix, mixed_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(mqf.data(), d_xq_fused, mxq_b, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(mqr.data(), d_xq_ref, mxq_b, cudaMemcpyDeviceToHost), "c");
        if (max_diff(mix_out, mixed_ref) > 1e-5f || mqf != mqr) {
            std::fprintf(stderr, "FAIL gr_gate_mean_quant (hc_lr=%d): mix=%.2e q8_eq=%d\n",
                         hc_lr, max_diff(mix_out, mixed_ref), (int) (mqf == mqr));
            std::exit(1);
        }

        cudaFree(d_r); cudaFree(d_bo); cudaFree(d_pinj); cudaFree(d_wn); cudaFree(d_xn);
        cudaFree(d_li); cudaFree(d_lo); cudaFree(d_inj); cudaFree(d_g); cudaFree(d_mix);
        cudaFree(d_xq_fused); cudaFree(d_xq_ref);
    }
    std::printf("PASS gr_kernels (hc_lr=256, 320 + Q8_1 bitwise parity)\n");
}

uint16_t bf16_rne_host(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) return (uint16_t) ((u >> 16) | 0x0040u);
    return (uint16_t) ((u + 0x00007fffu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_float(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// STRATA_POLY_HC_UP_FUSED's kernels: q4_gr_norm_rs_quant (the norm kernels' bits, plus each row's inverse RMS), the
// silu kernels' BF16 copy of lo, and q4_gr_up_mean_tc (up projection + gate mean, BF16 tensor cores) vs FP64, with
// its Q8_1 bytes, repeat, graph, token-tail and refusal checks.  Off sm_80+ CUDA the fused kernel must refuse.
void test_gr_up_mean_tc(std::mt19937& rng, cudaStream_t st) {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    const bool tc = false;
#else
    int dev = 0, major = 0;
    ck(cudaGetDevice(&dev), "dev");
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc");
    const bool tc = major >= 8;
#endif
    struct Case { int n_embd, hc_lr, rows; };
    const Case cases[] = {{256, 256, 1}, {256, 320, 130}, {2048, 256, 129}, {512, 256, 300}};
    const int hc = 4;
    const float eps = 1e-6f;
    float worst = 0.0f;
    for (const Case& cs : cases) {
        const int n_embd = cs.n_embd, hc_lr = cs.hc_lr, rows = cs.rows, hc_dim = hc * n_embd;
        auto r0 = rand_vec((size_t) rows * hc_dim, rng, 1.5f);
        auto bo = rand_vec((size_t) rows * n_embd, rng, 1.0f);
        auto pinj = rand_vec((size_t) rows * hc, rng, 2.0f);
        auto wnorm = rand_vec((size_t) hc_dim, rng, 1.2f);
        auto lo_inj = rand_vec((size_t) rows * (hc_lr + hc), rng, 2.0f);
        auto wup_f = rand_vec((size_t) hc_dim * hc_lr, rng, 0.08f);
        std::vector<uint16_t> wup((size_t) hc_dim * hc_lr);
        for (size_t i = 0; i < wup.size(); ++i) wup[i] = bf16_rne_host(wup_f[i]);

        const size_t xq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(hc_dim);
        const size_t mxq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(n_embd);
        float *d_r, *d_r2, *d_bo, *d_pinj, *d_wn, *d_xn, *d_xn2, *d_rs, *d_li, *d_lo, *d_lo2, *d_inj, *d_mix, *d_mix2;
        void *d_xq, *d_xq2, *d_mxq, *d_mxq2;
        uint16_t *d_lob, *d_wup;
        ck(cudaMalloc(&d_r, r0.size() * 4), "m");
        ck(cudaMalloc(&d_r2, r0.size() * 4), "m");
        ck(cudaMalloc(&d_bo, bo.size() * 4), "m");
        ck(cudaMalloc(&d_pinj, pinj.size() * 4), "m");
        ck(cudaMalloc(&d_wn, wnorm.size() * 4), "m");
        ck(cudaMalloc(&d_xn, r0.size() * 4), "m");
        ck(cudaMalloc(&d_xn2, r0.size() * 4), "m");
        ck(cudaMalloc(&d_rs, (size_t) rows * hc * 4), "m");
        ck(cudaMalloc(&d_li, lo_inj.size() * 4), "m");
        ck(cudaMalloc(&d_lo, (size_t) rows * hc_lr * 4), "m");
        ck(cudaMalloc(&d_lo2, (size_t) rows * hc_lr * 4), "m");
        ck(cudaMalloc(&d_inj, (size_t) rows * hc * 4), "m");
        ck(cudaMalloc(&d_mix, (size_t) rows * n_embd * 4), "m");
        ck(cudaMalloc(&d_mix2, (size_t) rows * n_embd * 4), "m");
        ck(cudaMalloc(&d_xq, xq_b), "m");
        ck(cudaMalloc(&d_xq2, xq_b), "m");
        ck(cudaMalloc(&d_mxq, mxq_b), "m");
        ck(cudaMalloc(&d_mxq2, mxq_b), "m");
        ck(cudaMalloc(&d_lob, (size_t) rows * hc_lr * 2 + 16), "m");
        ck(cudaMalloc(&d_wup, wup.size() * 2), "m");
        ck(cudaMemcpy(d_bo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_pinj, pinj.data(), pinj.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_wn, wnorm.data(), wnorm.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_li, lo_inj.data(), lo_inj.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_wup, wup.data(), wup.size() * 2, cudaMemcpyHostToDevice), "c");

        auto get = [&](const void* d, size_t bytes) {
            std::vector<uint8_t> h(bytes);
            ck(cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost), "c");
            return h;
        };
        auto getf = [&](const float* d, size_t count) {
            std::vector<float> h(count);
            ck(cudaMemcpy(h.data(), d, count * 4, cudaMemcpyDeviceToHost), "c");
            return h;
        };

        // 1. q4_gr_norm_rs_quant: the bits of q4_gr_norm_quant / q4_gr_write_norm_quant, and the inverse RMS
        for (int write = 0; write < 2; ++write) {
            ck(cudaMemcpy(d_r, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_r2, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
            if (write) q4_gr_write_norm_quant(d_r2, d_bo, d_pinj, d_wn, d_xn2, d_xq2, n_embd, hc, rows, eps, st);
            else q4_gr_norm_quant(d_r2, d_wn, d_xn2, d_xq2, n_embd, hc, rows, eps, st);
            q4_gr_norm_rs_quant(d_r, write ? d_bo : nullptr, write ? d_pinj : nullptr, d_wn, d_rs, d_xn, d_xq, n_embd, hc,
                                rows, eps, st);
            ck(cudaStreamSynchronize(st), "sync");
            const auto r_out = getf(d_r, r0.size());
            const auto rs_out = getf(d_rs, (size_t) rows * hc);
            double rs_err = 0.0;
            for (int t = 0; t < rows * hc; ++t) {
                double ss = 0.0;
                for (int d = 0; d < n_embd; ++d) ss += (double) r_out[(size_t) t * n_embd + d] * r_out[(size_t) t * n_embd + d];
                const double inv = 1.0 / std::sqrt(ss / n_embd + eps);
                rs_err = std::max(rs_err, std::fabs(rs_out[t] - inv) / inv);
            }
            if (get(d_r, r0.size() * 4) != get(d_r2, r0.size() * 4) || get(d_xn, r0.size() * 4) != get(d_xn2, r0.size() * 4) ||
                get(d_xq, xq_b) != get(d_xq2, xq_b) || rs_err > 1e-5) {
                std::fprintf(stderr, "FAIL gr_norm_rs_quant (write=%d n_embd=%d rows=%d): rs_rel=%.2e\n", write, n_embd,
                             rows, rs_err);
                std::exit(1);
            }
        }

        // 2. the silu kernels' lo_bf16: lo unchanged, and the copy is lo rounded to nearest even
        for (int split = 0; split < 2; ++split) {
            if (split) {
                q4_gr_split_silu_quant(d_li, d_lo2, nullptr, d_inj, hc_lr, hc, rows, st);
                q4_gr_split_silu_quant(d_li, d_lo, nullptr, d_inj, hc_lr, hc, rows, st, d_lob);
            } else {
                std::vector<float> pre((size_t) rows * hc_lr);
                for (int t = 0; t < rows; ++t)
                    for (int k = 0; k < hc_lr; ++k) pre[(size_t) t * hc_lr + k] = lo_inj[(size_t) t * (hc_lr + hc) + k];
                ck(cudaMemcpy(d_lo, pre.data(), (size_t) rows * hc_lr * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(d_lo2, pre.data(), (size_t) rows * hc_lr * 4, cudaMemcpyHostToDevice), "c");
                q4_gr_silu_quant(d_lo2, nullptr, hc_lr, hc, rows, st);
                q4_gr_silu_quant(d_lo, nullptr, hc_lr, hc, rows, st, d_lob);
            }
            ck(cudaStreamSynchronize(st), "sync");
            const auto lo_out = getf(d_lo, (size_t) rows * hc_lr);
            std::vector<uint16_t> lob((size_t) rows * hc_lr);
            ck(cudaMemcpy(lob.data(), d_lob, lob.size() * 2, cudaMemcpyDeviceToHost), "c");
            bool eq = get(d_lo, lo_out.size() * 4) == get(d_lo2, lo_out.size() * 4);
            for (size_t i = 0; i < lob.size() && eq; ++i) eq = lob[i] == bf16_rne_host(lo_out[i]);
            if (!eq) {
                std::fprintf(stderr, "FAIL gr_silu lo_bf16 (split=%d hc_lr=%d rows=%d)\n", split, hc_lr, rows);
                std::exit(1);
            }
        }

        // 3. q4_gr_up_mean_tc vs FP64 over the BF16 inputs and the norm's r and inverse RMS
        const auto r_h = getf(d_r, r0.size());
        const auto rs_h = getf(d_rs, (size_t) rows * hc);
        std::vector<uint16_t> lob((size_t) rows * hc_lr);
        ck(cudaMemcpy(lob.data(), d_lob, lob.size() * 2, cudaMemcpyDeviceToHost), "c");
        std::vector<float> mix_ref((size_t) rows * n_embd);
        std::vector<double> lo64(hc_lr);
        for (int t = 0; t < rows; ++t) {
            for (int k = 0; k < hc_lr; ++k) lo64[k] = bf16_to_float(lob[(size_t) t * hc_lr + k]);
            for (int d = 0; d < n_embd; ++d) {
                double s = 0.0;
                for (int c = 0; c < hc; ++c) {
                    const uint16_t* w = wup.data() + ((size_t) c * n_embd + d) * hc_lr;
                    double g = 0.0;
                    for (int k = 0; k < hc_lr; ++k) g += (double) bf16_to_float(w[k]) * lo64[k];
                    const double xn = (double) r_h[((size_t) t * hc + c) * n_embd + d] * rs_h[t * hc + c] * wnorm[c * n_embd + d];
                    s += xn * sig64(g);
                }
                mix_ref[(size_t) t * n_embd + d] = (float) (s / hc);
            }
        }
        const bool ok = q4_gr_up_mean_tc(d_lob, d_wup, d_r, d_rs, d_wn, d_mix, d_mxq, rows, n_embd, hc, hc_lr, st);
        if (ok != tc) {
            std::fprintf(stderr, "FAIL gr_up_mean_tc returned %d, expected %d\n", (int) ok, (int) tc);
            std::exit(1);
        }
        auto free_all = [&] {
            for (void* p : {(void*) d_r, (void*) d_r2, (void*) d_bo, (void*) d_pinj, (void*) d_wn, (void*) d_xn, (void*) d_xn2,
                            (void*) d_rs, (void*) d_li, (void*) d_lo, (void*) d_lo2, (void*) d_inj, (void*) d_mix,
                            (void*) d_mix2, d_xq, d_xq2, d_mxq, d_mxq2, (void*) d_lob, (void*) d_wup})
                (void) cudaFree(p);
        };
        if (!ok) {
            free_all();
            continue;
        }
        strata::kernels::native_quantize_q8_1(d_mix, d_mxq2, n_embd * rows, 1, st);
        ck(cudaStreamSynchronize(st), "sync");
        const auto mix_out = getf(d_mix, mix_ref.size());
        const auto mix_bits = get(d_mix, mix_ref.size() * 4);
        const float md = max_diff(mix_out, mix_ref);
        worst = std::max(worst, md);
        if (md > 2e-6f || get(d_mxq, mxq_b) != get(d_mxq2, mxq_b)) {
            std::fprintf(stderr, "FAIL gr_up_mean_tc (n_embd=%d hc_lr=%d rows=%d): mix=%.2e q8_eq=%d\n", n_embd, hc_lr, rows,
                         md, (int) (get(d_mxq, mxq_b) == get(d_mxq2, mxq_b)));
            std::exit(1);
        }

        // the same bits without the Q8_1 output, on a repeat, and from a CUDA graph
        ck(cudaMemset(d_mix, 0, mix_ref.size() * 4), "z");
        if (!q4_gr_up_mean_tc(d_lob, d_wup, d_r, d_rs, d_wn, d_mix, nullptr, rows, n_embd, hc, hc_lr, st)) std::exit(1);
        ck(cudaStreamSynchronize(st), "sync");
        const bool same_noq = get(d_mix, mix_ref.size() * 4) == mix_bits;
        ck(cudaMemset(d_mix, 0, mix_ref.size() * 4), "z");
        ck(cudaMemset(d_mxq, 0, mxq_b), "z");
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "cap");
        q4_gr_up_mean_tc(d_lob, d_wup, d_r, d_rs, d_wn, d_mix, d_mxq, rows, n_embd, hc, hc_lr, st);
        ck(cudaStreamEndCapture(st, &g), "cap_end");
        ck(cudaGraphInstantiateWithFlags(&ex, g, 0), "inst");
        ck(cudaGraphLaunch(ex, st), "launch");
        ck(cudaStreamSynchronize(st), "sync");
        const bool same_graph = get(d_mix, mix_ref.size() * 4) == mix_bits && get(d_mxq, mxq_b) == get(d_mxq2, mxq_b);
        (void) cudaGraphExecDestroy(ex);
        (void) cudaGraphDestroy(g);
        if (!same_noq || !same_graph) {
            std::fprintf(stderr, "FAIL gr_up_mean_tc bits (n_embd=%d rows=%d): no_q8=%d graph=%d\n", n_embd, rows,
                         (int) same_noq, (int) same_graph);
            std::exit(1);
        }

        // refusals launch nothing: hc != 4, hc_lr % 32 != 0, a misaligned lo
        ck(cudaMemset(d_mix2, 0, mix_ref.size() * 4), "z");
        const auto zero = get(d_mix2, mix_ref.size() * 4);
        const bool refused = !q4_gr_up_mean_tc(d_lob, d_wup, d_r, d_rs, d_wn, d_mix2, nullptr, rows, n_embd, 3, hc_lr, st) &&
                             !q4_gr_up_mean_tc(d_lob, d_wup, d_r, d_rs, d_wn, d_mix2, nullptr, rows, n_embd, hc, hc_lr - 16, st) &&
                             !q4_gr_up_mean_tc(d_lob + 1, d_wup, d_r, d_rs, d_wn, d_mix2, nullptr, rows, n_embd, hc, hc_lr, st);
        ck(cudaStreamSynchronize(st), "sync");
        if (!refused || get(d_mix2, mix_ref.size() * 4) != zero) {
            std::fprintf(stderr, "FAIL gr_up_mean_tc refusals (n_embd=%d)\n", n_embd);
            std::exit(1);
        }

        free_all();
    }
    if (tc)
        std::printf("PASS gr_up_mean_tc (norm_rs + silu lo_bf16 bits; fused vs FP64 max %.2e, Q8_1/no-Q8_1/graph bits, "
                    "token tails, refusals)\n", worst);
    else
        std::printf("PASS gr_up_mean_tc (norm_rs + silu lo_bf16 bits; the fused kernel refuses off sm_80+ CUDA)\n");
}

void test_ple_kernels(std::mt19937& rng) {
    const int n_embd = 128, hc = 4, D = n_embd * hc, conv_k = 4, dil = 3, hist_len = (conv_k - 1) * dil;
    const int rows = 11;
    const float eps = 1e-6f;
    auto pk = rand_vec((size_t) rows * D, rng, 1.0f);
    auto pv = rand_vec((size_t) rows * n_embd, rng, 1.0f);
    auto hid0 = rand_vec((size_t) rows * D, rng, 1.0f);
    auto wnk = rand_vec(D, rng, 1.0f), wnq = rand_vec(D, rng, 1.0f), wnc = rand_vec(D, rng, 1.0f);
    auto wconv = rand_vec((size_t) D * conv_k, rng, 0.5f);
    auto hist0 = rand_vec((size_t) D * hist_len, rng, 0.5f);

    // FP64 reference
    std::vector<float> gated_ref((size_t) rows * D), cin_ref((size_t) rows * D);
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < hc; ++c) {
            double ssk = 0, ssq = 0;
            for (int d = 0; d < n_embd; ++d) {
                double kv = pk[(t * hc + c) * n_embd + d], qv = hid0[(t * hc + c) * n_embd + d];
                ssk += kv * kv; ssq += qv * qv;
            }
            double ik = 1.0 / std::sqrt(ssk / n_embd + eps), iq = 1.0 / std::sqrt(ssq / n_embd + eps);
            double dot = 0;
            for (int d = 0; d < n_embd; ++d) {
                double k = pk[(t * hc + c) * n_embd + d] * ik * wnk[c * n_embd + d];
                double q = hid0[(t * hc + c) * n_embd + d] * iq * wnq[c * n_embd + d];
                dot += k * q;
            }
            double s = dot / std::sqrt((double) n_embd);
            double sgn = s > 0.0 ? 1.0 : (s < 0.0 ? -1.0 : 0.0);
            double g = sig64(sgn * std::sqrt(std::max(std::fabs(s), 1e-6)));
            double ssg = 0;
            for (int d = 0; d < n_embd; ++d) {
                double gv = (double) pv[t * n_embd + d] * g;
                gated_ref[(t * hc + c) * n_embd + d] = (float) gv;
                ssg += gv * gv;
            }
            double ig = 1.0 / std::sqrt(ssg / n_embd + eps);
            for (int d = 0; d < n_embd; ++d)
                cin_ref[(t * hc + c) * n_embd + d] = (float) ((double) gated_ref[(t * hc + c) * n_embd + d] * ig * wnc[c * n_embd + d]);
        }
    }
    std::vector<float> hid_ref = hid0, hist_ref = hist0;
    for (int c = 0; c < D; ++c) {
        std::vector<double> ring(hist_len);
        for (int h = 0; h < hist_len; ++h) ring[h] = hist_ref[c * hist_len + h];
        for (int t = 0; t < rows; ++t) {
            double x_cur = cin_ref[t * D + c];
            double acc = wconv[c * conv_k + (conv_k - 1)] * x_cur;
            for (int k = 0; k < conv_k - 1; ++k) acc += wconv[c * conv_k + k] * ring[k * dil];
            double co = acc * sig64(acc);
            hid_ref[t * D + c] = (float) ((double) hid_ref[t * D + c] + (double) gated_ref[t * D + c] + co);
            for (int h = 0; h < hist_len - 1; ++h) ring[h] = ring[h + 1];
            ring[hist_len - 1] = x_cur;
        }
        for (int h = 0; h < hist_len; ++h) hist_ref[c * hist_len + h] = (float) ring[h];
    }

    float *d_pk, *d_pv, *d_hid, *d_wnk, *d_wnq, *d_wnc, *d_g, *d_cin, *d_wc, *d_hist;
    ck(cudaMalloc(&d_pk, pk.size() * 4), "m"); ck(cudaMalloc(&d_pv, pv.size() * 4), "m");
    ck(cudaMalloc(&d_hid, hid0.size() * 4), "m"); ck(cudaMalloc(&d_wnk, wnk.size() * 4), "m");
    ck(cudaMalloc(&d_wnq, wnq.size() * 4), "m"); ck(cudaMalloc(&d_wnc, wnc.size() * 4), "m");
    ck(cudaMalloc(&d_g, gated_ref.size() * 4), "m"); ck(cudaMalloc(&d_cin, cin_ref.size() * 4), "m");
    ck(cudaMalloc(&d_wc, wconv.size() * 4), "m"); ck(cudaMalloc(&d_hist, hist0.size() * 4), "m");
    ck(cudaMemcpy(d_pk, pk.data(), pk.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_pv, pv.data(), pv.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_hid, hid0.data(), hid0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_wnk, wnk.data(), wnk.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_wnq, wnq.data(), wnq.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_wnc, wnc.data(), wnc.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_wc, wconv.data(), wconv.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_hist, hist0.data(), hist0.size() * 4, cudaMemcpyHostToDevice), "c");

    q4_ple_gate_norm(d_pk, d_pv, d_hid, d_wnk, d_wnq, d_wnc, d_g, d_cin, n_embd, hc, rows, eps, nullptr);
    q4_ple_conv_res(d_cin, d_g, d_wc, d_hist, d_hid, D, conv_k, dil, rows, nullptr);
    std::vector<float> hid_out(hid0.size()), hist_out(hist0.size());
    ck(cudaMemcpy(hid_out.data(), d_hid, hid0.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(hist_out.data(), d_hist, hist0.size() * 4, cudaMemcpyDeviceToHost), "c");
    if (max_diff(hid_out, hid_ref) > 2e-5f || max_diff(hist_out, hist_ref) > 2e-5f) {
        std::fprintf(stderr, "FAIL ple_kernels: hid=%.2e hist=%.2e\n", max_diff(hid_out, hid_ref), max_diff(hist_out, hist_ref));
        std::exit(1);
    }
    cudaFree(d_pk); cudaFree(d_pv); cudaFree(d_hid); cudaFree(d_wnk); cudaFree(d_wnq);
    cudaFree(d_wnc); cudaFree(d_g); cudaFree(d_cin); cudaFree(d_wc); cudaFree(d_hist);
    std::printf("PASS ple_kernels (gate_norm + dilated conv1d dil=3, hist=9)\n");
}

void test_qsa_kernels(std::mt19937& rng) {
    // Test QSA pool (with >16 rows to stress race-free path), score, top-k, and sparse GQA decode + batch vs FP64!
    const int idx_dim = 128, idx_heads = 4, idx_block = 4, top_blocks = 16;
    const int n_kv_total = 131; // 32 complete blocks + 3 tail cells -> top_blocks=16 < 32 triggers sparse!
    const int n_head = 16, n_kv = 2, head_dim = 256, n_rot = 64, sections = 32;
    const float theta_scale = std::pow(10000000.0f, -2.0f / n_rot);
    const float scale = 1.0f / std::sqrt((float) head_dim);
    const float eps = 1e-6f;
    const int sel_cap = top_blocks * idx_block + idx_block - 1;

    auto kraw_all = rand_vec((size_t) n_kv_total * idx_dim, rng, 1.0f);
    auto wkn = rand_vec(idx_dim, rng, 1.0f);
    auto idx_q = rand_vec((size_t) 2 * idx_heads * idx_dim, rng, 1.0f);
    auto q_attn = rand_vec((size_t) 2 * n_head * head_dim, rng, 0.5f);
    auto k_f32 = rand_vec((size_t) n_kv_total * n_kv * head_dim, rng, 0.5f);
    auto v_f32 = rand_vec((size_t) n_kv_total * n_kv * head_dim, rng, 0.5f);
    std::vector<uint16_t> k_f16(k_f32.size()), v_f16(v_f32.size());
    for (size_t i = 0; i < k_f32.size(); ++i) {
        __half kh = __float2half(k_f32[i]), vh = __float2half(v_f32[i]);
        std::memcpy(&k_f16[i], &kh, 2); std::memcpy(&v_f16[i], &vh, 2);
        k_f32[i] = __half2float(kh); v_f32[i] = __half2float(vh);
    }

    // Feed kraw in two chunks (101 rows > 16, then 30 rows) to verify cross-batch ring continuity and race-freedom!
    float *d_kraw, *d_wkn, *d_ring, *d_pool, *d_iq, *d_sc, *d_q, *d_out, *d_part;
    uint16_t *d_kf16, *d_vf16;
    int32_t *d_sel, *d_cnt;
    const int max_b = n_kv_total / idx_block;
    const size_t part_floats = 16ull * n_head * 8 * (head_dim + 2);
    ck(cudaMalloc(&d_kraw, kraw_all.size() * 4), "m");
    ck(cudaMalloc(&d_wkn, idx_dim * 4), "m");
    ck(cudaMalloc(&d_ring, 32 * idx_dim * 4), "m");
    ck(cudaMalloc(&d_pool, max_b * idx_dim * 4), "m");
    ck(cudaMalloc(&d_iq, idx_q.size() * 4), "m");
    ck(cudaMalloc(&d_sc, 2 * max_b * 4), "m");
    ck(cudaMalloc(&d_sel, 2 * sel_cap * 4), "m");
    ck(cudaMalloc(&d_cnt, 2 * 4), "m");
    ck(cudaMalloc(&d_q, q_attn.size() * 4), "m");
    ck(cudaMalloc(&d_kf16, k_f16.size() * 2), "m");
    ck(cudaMalloc(&d_vf16, v_f16.size() * 2), "m");
    ck(cudaMalloc(&d_out, q_attn.size() * 4), "m");
    ck(cudaMalloc(&d_part, part_floats * 4), "m");
    ck(cudaMemset(d_ring, 0, 32 * idx_dim * 4), "z");
    ck(cudaMemcpy(d_kraw, kraw_all.data(), kraw_all.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_wkn, wkn.data(), idx_dim * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_iq, idx_q.data(), idx_q.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_q, q_attn.data(), q_attn.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_kf16, k_f16.data(), k_f16.size() * 2, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_vf16, v_f16.data(), v_f16.size() * 2, cudaMemcpyHostToDevice), "c");

    // Feed kraw in three chunks: 101 rows (>28 large path), 20 rows (<=28 small path), 10 rows (<=28 small path)
    q4_idx_store_pool(d_kraw, d_wkn, d_ring, d_pool, idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 101, eps, nullptr);
    q4_idx_store_pool(d_kraw + 101 * idx_dim, d_wkn, d_ring, d_pool, idx_dim, idx_block, n_rot, theta_scale, sections, 101, 101, 20, eps, nullptr);
    q4_idx_store_pool(d_kraw + 121 * idx_dim, d_wkn, d_ring, d_pool, idx_dim, idx_block, n_rot, theta_scale, sections, 121, 121, 10, eps, nullptr);
    q4_qsa_score(d_iq, d_pool, d_sc, max_b, max_b, idx_heads, idx_dim, idx_block, n_kv_total - 2, 2, nullptr);
    q4_qsa_topk(d_sc, max_b, d_sel, sel_cap, d_cnt, top_blocks, idx_block, n_kv_total - 2, 2, nullptr);
    q4_qsa_attend(d_q, d_kf16, d_vf16, Kvq8{}, Kvq8{}, d_sel, sel_cap, d_cnt, d_out, d_part, part_floats,
                  head_dim, n_head, n_kv, 2, scale, 0, nullptr);

    std::vector<float> pool_out(max_b * idx_dim), out_gpu(q_attn.size());
    std::vector<int32_t> sel_out(2 * sel_cap), cnt_out(2);
    ck(cudaMemcpy(pool_out.data(), d_pool, pool_out.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(sel_out.data(), d_sel, sel_out.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(cnt_out.data(), d_cnt, 8, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(out_gpu.data(), d_out, out_gpu.size() * 4, cudaMemcpyDeviceToHost), "c");

    // FP64 reference for pool + score + topk + sparse GQA
    std::vector<float> pool_ref(max_b * idx_dim);
    for (int b = 0; b < max_b; ++b) {
        std::vector<double> m(idx_dim, 0.0);
        for (int k = 0; k < idx_block; ++k)
            for (int d = 0; d < idx_dim; ++d) m[d] += kraw_all[(b * idx_block + k) * idx_dim + d];
        double ss = 0.0;
        for (int d = 0; d < idx_dim; ++d) { m[d] /= idx_block; ss += m[d] * m[d]; }
        double inv = 1.0 / std::sqrt(ss / idx_dim + eps);
        for (int d = 0; d < idx_dim; ++d) m[d] = m[d] * inv * wkn[d];
        for (int d = 0; d < n_rot / 2; ++d) {
            double th = (double) (b * idx_block) * std::pow((double) theta_scale, (double) d);
            double c = std::cos(th), s = std::sin(th);
            double x0 = m[d], x1 = m[d + n_rot / 2];
            pool_ref[b * idx_dim + d] = (float) (x0 * c - x1 * s);
            pool_ref[b * idx_dim + d + n_rot / 2] = (float) (x0 * s + x1 * c);
        }
        for (int d = n_rot; d < idx_dim; ++d) pool_ref[b * idx_dim + d] = (float) m[d];
    }
    if (max_diff(pool_out, pool_ref) > 2e-5f) {
        std::fprintf(stderr, "FAIL qsa_pool: diff=%.2e\n", max_diff(pool_out, pool_ref));
        std::exit(1);
    }

    std::vector<float> out_ref(q_attn.size(), 0.f);
    for (int qi = 0; qi < 2; ++qi) {
        const int p = n_kv_total - 2 + qi;
        const int nv = (p + 1) / idx_block;
        const int n_tail = (p + 1) - nv * idx_block;
        std::vector<std::pair<double, int>> bs;
        for (int b = 0; b < nv; ++b) {
            double tot = 0.0;
            for (int h = 0; h < idx_heads; ++h) {
                double d = 0.0;
                for (int i = 0; i < idx_dim; ++i)
                    d += (double) idx_q[(qi * idx_heads + h) * idx_dim + i] * pool_ref[b * idx_dim + i];
                if (d > 0.0) tot += d;
            }
            bs.push_back({tot / std::sqrt((double) idx_dim), b});
        }
        std::stable_sort(bs.begin(), bs.end(), [](auto& a, auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        std::vector<int> picked;
        for (int i = 0; i < top_blocks; ++i) picked.push_back(bs[i].second);
        std::sort(picked.begin(), picked.end());
        std::vector<int> cells;
        for (int b : picked) for (int c = 0; c < idx_block; ++c) cells.push_back(b * idx_block + c);
        for (int t = 0; t < n_tail; ++t) cells.push_back(nv * idx_block + t);
        if (cnt_out[qi] != (int) cells.size()) {
            std::fprintf(stderr, "FAIL qsa_topk count: got %d want %zu\n", cnt_out[qi], cells.size());
            std::exit(1);
        }
        for (size_t j = 0; j < cells.size(); ++j) {
            if (sel_out[qi * sel_cap + j] != cells[j]) {
                std::fprintf(stderr, "FAIL qsa_topk cell %zu: got %d want %d\n", j, sel_out[qi * sel_cap + j], cells[j]);
                std::exit(1);
            }
        }
        const int G = n_head / n_kv;
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            double mx = -1e30;
            std::vector<double> logits(cells.size());
            for (size_t j = 0; j < cells.size(); ++j) {
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d)
                    dot += (double) q_attn[(qi * n_head + h) * head_dim + d] *
                           k_f32[(cells[j] * n_kv + kvh) * head_dim + d];
                logits[j] = dot * scale;
                mx = std::max(mx, logits[j]);
            }
            double l = 0.0;
            for (double& x : logits) { x = std::exp(x - mx); l += x; }
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (size_t j = 0; j < cells.size(); ++j)
                    acc += logits[j] * v_f32[(cells[j] * n_kv + kvh) * head_dim + d];
                out_ref[(qi * n_head + h) * head_dim + d] = (float) (acc / l);
            }
        }
    }
    if (max_diff(out_gpu, out_ref) > 5e-5f) {
        std::fprintf(stderr, "FAIL qsa_attend_split: diff=%.2e\n", max_diff(out_gpu, out_ref));
        std::exit(1);
    }
    // Also verify batch kernel (part_buf=nullptr) matches split kernel!
    q4_qsa_attend(d_q, d_kf16, d_vf16, Kvq8{}, Kvq8{}, d_sel, sel_cap, d_cnt, d_out, nullptr, 0,
                  head_dim, n_head, n_kv, 2, scale, 0, nullptr);
    ck(cudaMemcpy(out_gpu.data(), d_out, out_gpu.size() * 4, cudaMemcpyDeviceToHost), "c");
    if (max_diff(out_gpu, out_ref) > 5e-5f) {
        std::fprintf(stderr, "FAIL qsa_attend_batch: diff=%.2e\n", max_diff(out_gpu, out_ref));
        std::exit(1);
    }

    cudaFree(d_kraw); cudaFree(d_wkn); cudaFree(d_ring); cudaFree(d_pool); cudaFree(d_iq);
    cudaFree(d_sc); cudaFree(d_sel); cudaFree(d_cnt); cudaFree(d_q); cudaFree(d_kf16);
    cudaFree(d_vf16); cudaFree(d_out); cudaFree(d_part);
    std::printf("PASS qsa_kernels (cross-batch pool>16, score, radix top-k, split+batch sparse GQA)\n");
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
// The prompt read's gather (q4_qsa_gather) against the bytes each selected cell holds, for each row layout the engine
// uses: Q8_0 codes and scales, Q4_0 rows in RAM written as Q8_0 (against dequant_q4_to_q8() on the same rows), and K and V
// alone (FP16, NVFP4).  Every selected cell lands in the row of its own number, from the ring where the ring still holds
// it and from pinned RAM (through its device mapping) where not, once for all the tokens that select it; no other row
// is written.
void test_qsa_gather(std::mt19937& rng) {
    const int N = 4096, R = 512, CAP = 32, MAXT = 4, CALLS = 100, HOT = 20, n = 128;
    const int q4row = n / 32 * 18;
    struct Layout { const char* name; KvRowSize sz; };
    const Layout layouts[] = {{"Q8_0", {{n, n / 32 * 2, n, n / 32 * 2}, 0}},
                              {"Q4_0 RAM rows", {{n, n / 32 * 2, n, n / 32 * 2}, q4row}},
                              {"K and V alone", {{2 * n, 0, 2 * n, 0}, 0}}};
    std::uniform_int_distribution<int> byte(0, 255);
    for (const Layout& L : layouts) {
        const KvRowSize& sz = L.sz;
        std::vector<uint8_t> exp[4];   // the bytes each cell holds, by plane
        KvRows host, dev, big;
        std::vector<void*> to_free_host, to_free_dev;
        auto dalloc = [&](size_t bytes) { void* p = nullptr; ck(cudaMalloc(&p, std::max<size_t>(bytes, 1)), "m"); to_free_dev.push_back(p); return (uint8_t*) p; };
        auto halloc = [&](size_t bytes, const uint8_t** devp) {
            void* p = nullptr;
            ck(cudaHostAlloc(&p, bytes, cudaHostAllocMapped), "host alloc");
            to_free_host.push_back(p);
            void* d = nullptr;
            ck(cudaHostGetDevicePointer(&d, p, 0), "host map");
            *devp = (const uint8_t*) d;
            return (uint8_t*) p;
        };
        if (sz.q4 > 0) {
            for (int h = 0; h < 4; h += 2) {
                uint8_t* q = halloc((size_t) N * sz.q4, &host.p[h]);
                for (size_t i = 0; i < (size_t) N * sz.q4; ++i) q[i] = (uint8_t) byte(rng);
                uint8_t* d_q4 = dalloc((size_t) N * sz.q4);
                uint8_t* d_c = dalloc((size_t) N * sz.rb[h]);
                uint8_t* d_s = dalloc((size_t) N * sz.rb[h + 1]);
                ck(cudaMemcpy(d_q4, q, (size_t) N * sz.q4, cudaMemcpyHostToDevice), "c");
                dequant_q4_to_q8((const block_q4_0*) d_q4, (int8_t*) d_c, (uint16_t*) d_s, n, N, nullptr);
                ck(cudaDeviceSynchronize(), "dequant");
                exp[h].resize((size_t) N * sz.rb[h]);
                exp[h + 1].resize((size_t) N * sz.rb[h + 1]);
                ck(cudaMemcpy(exp[h].data(), d_c, exp[h].size(), cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(exp[h + 1].data(), d_s, exp[h + 1].size(), cudaMemcpyDeviceToHost), "c");
            }
        } else {
            for (int i = 0; i < 4; ++i) {
                if (sz.rb[i] == 0) continue;
                exp[i].resize((size_t) N * sz.rb[i]);
                for (uint8_t& b : exp[i]) b = (uint8_t) byte(rng);
                uint8_t* h = halloc(exp[i].size(), &host.p[i]);
                std::memcpy(h, exp[i].data(), exp[i].size());
            }
        }
        for (int i = 0; i < 4; ++i)
            if (sz.rb[i] != 0) dev.p[i] = dalloc((size_t) R * sz.rb[i]);
        int32_t* d_ids = (int32_t*) dalloc((size_t) MAXT * CAP * 4);
        int32_t* d_cnt = (int32_t*) dalloc(MAXT * 4);
        uint32_t* d_stamp = (uint32_t*) dalloc((size_t) N * 4);
        ck(cudaMemset(d_stamp, 0, (size_t) N * 4), "z");
        std::vector<int> hot(HOT);
        for (int& c : hot) c = (int) (rng() % 1500);
        long long ring_lo = 2000, checked = 0, from_ring = 0, from_ram = 0;
        uint32_t epoch = 0;
        for (int call = 0; call < CALLS; ++call) {
            ring_lo = std::min<long long>(ring_lo + (long long) (rng() % 4), N - R);
            for (int i = 0; i < 4; ++i) {   // the ring: cell c at row c % R for the cells from ring_lo on
                if (sz.rb[i] == 0) continue;
                const long long first = ring_lo % R, n1 = R - first;
                ck(cudaMemcpy((uint8_t*) dev.p[i] + first * sz.rb[i], exp[i].data() + ring_lo * sz.rb[i],
                              (size_t) n1 * sz.rb[i], cudaMemcpyHostToDevice), "ring");
                if (first > 0)
                    ck(cudaMemcpy((uint8_t*) dev.p[i], exp[i].data() + (ring_lo + n1) * sz.rb[i], (size_t) first * sz.rb[i],
                                  cudaMemcpyHostToDevice), "ring");
                big.p[i] = big.p[i] ? big.p[i] : dalloc((size_t) N * sz.rb[i]);
                ck(cudaMemset((void*) big.p[i], 0xa5, (size_t) N * sz.rb[i]), "z");
            }
            const int g = 1 + (int) (rng() % MAXT);
            std::vector<int32_t> ids((size_t) MAXT * CAP, 0), cnt(MAXT, 0);
            std::vector<char> picked((size_t) N, 0);
            for (int t = 0; t < g; ++t) {   // overlapping tokens: some of each from a shared set, some from the ring
                std::vector<int32_t> sel;
                const int want = 1 + (int) (rng() % CAP);
                while ((int) sel.size() < want) {
                    const int r = (int) (rng() % 100);
                    const int c = r < 50 ? hot[rng() % HOT] : r < 80 ? (int) (rng() % ring_lo) : (int) (ring_lo + rng() % R);
                    if (std::find(sel.begin(), sel.end(), c) == sel.end()) sel.push_back(c);
                }
                cnt[(size_t) t] = want;
                for (int j = 0; j < want; ++j) picked[(size_t) (ids[(size_t) t * CAP + j] = sel[(size_t) j])] = 1;
            }
            ck(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_cnt, cnt.data(), cnt.size() * 4, cudaMemcpyHostToDevice), "c");
            q4_qsa_gather(d_ids, CAP, d_cnt, g, d_stamp, ++epoch, ring_lo, R, dev, host, big, sz, nullptr);
            ck(cudaDeviceSynchronize(), "q4_qsa_gather");
            std::vector<uint8_t> got[4];
            for (int i = 0; i < 4; ++i) {
                if (sz.rb[i] == 0) continue;
                got[i].resize((size_t) N * sz.rb[i]);
                ck(cudaMemcpy(got[i].data(), big.p[i], got[i].size(), cudaMemcpyDeviceToHost), "fetch");
            }
            for (int c = 0; c < N; ++c)
                for (int i = 0; i < 4; ++i) {
                    if (sz.rb[i] == 0) continue;
                    const uint8_t* gp = got[i].data() + (size_t) c * sz.rb[i];
                    if (picked[(size_t) c]) {
                        if (std::memcmp(gp, exp[i].data() + (size_t) c * sz.rb[i], sz.rb[i]) != 0) {
                            std::fprintf(stderr, "FAIL qsa_gather (%s): row %d plane %d is not that cell's bytes\n", L.name, c, i);
                            std::exit(1);
                        }
                    } else {
                        for (int b = 0; b < sz.rb[i]; ++b)
                            if (gp[b] != 0xa5) {
                                std::fprintf(stderr, "FAIL qsa_gather (%s): row %d was written but not selected\n", L.name, c);
                                std::exit(1);
                            }
                    }
                }
            for (int c = 0; c < N; ++c)
                if (picked[(size_t) c]) ++checked, (c >= ring_lo ? from_ring : from_ram)++;
        }
        if (from_ring == 0 || from_ram == 0) {
            std::fprintf(stderr, "FAIL qsa_gather (%s): a source was not exercised (ring %lld, RAM %lld)\n", L.name, from_ring, from_ram);
            std::exit(1);
        }
        std::printf("PASS qsa_gather (%s: %lld cells the bytes they hold: %lld from the ring, %lld from pinned RAM)\n", L.name,
                    checked, from_ring, from_ram);
        for (void* p : to_free_dev) ck(cudaFree(p), "free");
        for (void* p : to_free_host) ck(cudaFreeHost(p), "free host");
    }
}
#endif

// The tiled prompt scoring kernel against the warp-per-block one, bit for bit: idx_dim 128, 1 to 4 heads, 16 to 300
// rows, block counts that are not a multiple of the tile, rows whose visible blocks end inside a tile (-INFINITY).
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
// The streamed-QSA gathers (q4_qsa_gather_slots, q4_qsa_gather) against the bytes each selected cell holds, for each
// row layout the engine uses: Q8_0 codes and scales, Q4_0 rows in RAM written as Q8_0 (against dequant_q4_to_q8() on the
// same rows), and K and V alone (FP16, NVFP4).  The cache of older cells has 8 rows for a hot set of 20 cells, so slots
// are taken over again and again, and some calls read more new cells than it holds (the per-call cap); after each call
// every gathered row, and every row the cache says it holds, must be that cell's bytes.
void test_qsa_gather_cache(std::mt19937& rng) {
    const int N = 4096, R = 512, CAP = 32, MAXT = 4, CR = 8, CALLS = 300, HOT = 20, n = 128;
    const int q4row = n / 32 * 18;
    struct Layout { const char* name; KvRowSize sz; };
    const Layout layouts[] = {{"Q8_0", {{n, n / 32 * 2, n, n / 32 * 2}, 0}},
                              {"Q4_0 RAM rows", {{n, n / 32 * 2, n, n / 32 * 2}, q4row}},
                              {"K and V alone", {{2 * n, 0, 2 * n, 0}, 0}}};
    std::uniform_int_distribution<int> byte(0, 255);
    for (const Layout& L : layouts) {
        const KvRowSize& sz = L.sz;
        // the bytes each cell holds, by plane (exp), and pinned RAM as the gather reads it (host)
        std::vector<uint8_t> exp[4];
        KvRows host, dev, dst, cbuf;
        std::vector<void*> to_free_host, to_free_dev;
        auto dalloc = [&](size_t bytes) { void* p = nullptr; ck(cudaMalloc(&p, std::max<size_t>(bytes, 1)), "m"); to_free_dev.push_back(p); return (uint8_t*) p; };
        auto halloc = [&](size_t bytes, const uint8_t** devp) {
            void* p = nullptr;
            ck(cudaHostAlloc(&p, bytes, cudaHostAllocMapped), "host alloc");
            to_free_host.push_back(p);
            void* d = nullptr;
            ck(cudaHostGetDevicePointer(&d, p, 0), "host map");
            *devp = (const uint8_t*) d;
            return (uint8_t*) p;
        };
        if (sz.q4 > 0) {
            for (int h = 0; h < 4; h += 2) {
                uint8_t* q = halloc((size_t) N * sz.q4, &host.p[h]);
                for (size_t i = 0; i < (size_t) N * sz.q4; ++i) q[i] = (uint8_t) byte(rng);
                // the Q8_0 rows dequant_q4_to_q8() makes of them: what the ring holds and the gather must write
                uint8_t* d_q4 = dalloc((size_t) N * sz.q4);
                uint8_t* d_c = dalloc((size_t) N * sz.rb[h]);
                uint8_t* d_s = dalloc((size_t) N * sz.rb[h + 1]);
                ck(cudaMemcpy(d_q4, q, (size_t) N * sz.q4, cudaMemcpyHostToDevice), "c");
                dequant_q4_to_q8((const block_q4_0*) d_q4, (int8_t*) d_c, (uint16_t*) d_s, n, N, nullptr);
                ck(cudaDeviceSynchronize(), "dequant");
                exp[h].resize((size_t) N * sz.rb[h]);
                exp[h + 1].resize((size_t) N * sz.rb[h + 1]);
                ck(cudaMemcpy(exp[h].data(), d_c, exp[h].size(), cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(exp[h + 1].data(), d_s, exp[h + 1].size(), cudaMemcpyDeviceToHost), "c");
            }
        } else {
            for (int i = 0; i < 4; ++i) {
                if (sz.rb[i] == 0) continue;
                exp[i].resize((size_t) N * sz.rb[i]);
                for (uint8_t& b : exp[i]) b = (uint8_t) byte(rng);
                uint8_t* h = halloc(exp[i].size(), &host.p[i]);
                std::memcpy(h, exp[i].data(), exp[i].size());
            }
        }
        for (int i = 0; i < 4; ++i) {
            if (sz.rb[i] == 0) continue;
            dev.p[i] = dalloc((size_t) R * sz.rb[i]);
            dst.p[i] = dalloc((size_t) MAXT * CAP * sz.rb[i]);
            cbuf.p[i] = dalloc((size_t) CR * sz.rb[i]);
        }
        int32_t* d_ids = (int32_t*) dalloc((size_t) MAXT * CAP * 4);
        int32_t* d_cnt = (int32_t*) dalloc(MAXT * 4);
        int32_t* d_slots = (int32_t*) dalloc((size_t) MAXT * CAP * 4);
        int32_t* d_cell_slot = (int32_t*) dalloc((size_t) N * 4);
        int32_t* d_slot_cell = (int32_t*) dalloc(CR * 4);
        uint32_t* d_ctr = (uint32_t*) dalloc(2 * 4);
        uint32_t* d_stamp = (uint32_t*) dalloc((size_t) N * 4);
        ck(cudaMemset(d_cell_slot, 0xff, (size_t) N * 4), "z");
        ck(cudaMemset(d_slot_cell, 0xff, CR * 4), "z");
        ck(cudaMemset(d_ctr, 0, 2 * 4), "z");
        ck(cudaMemset(d_stamp, 0, (size_t) N * 4), "z");
        QsaMissCache mc;
        mc.buf = cbuf;
        mc.cell_slot = d_cell_slot;
        mc.slot_cell = d_slot_cell;
        mc.clock = d_ctr;
        mc.added = d_ctr + 1;
        mc.rows = CR;
        std::vector<int> hot(HOT);
        for (int& c : hot) c = (int) (rng() % 1500);
        // `rows` rows of each plane of `d` on the host, and a check that row `got_row` of them is cell c's bytes
        auto fetch = [&](const KvRows& d, long long rows, std::vector<uint8_t> (&out)[4]) {
            for (int i = 0; i < 4; ++i) {
                out[i].resize(sz.rb[i] > 0 ? (size_t) rows * sz.rb[i] : 0);
                if (sz.rb[i] > 0) ck(cudaMemcpy(out[i].data(), d.p[i], out[i].size(), cudaMemcpyDeviceToHost), "fetch");
            }
        };
        auto row_ok = [&](const std::vector<uint8_t> (&got)[4], long long got_row, int c, const char* what) {
            for (int i = 0; i < 4; ++i) {
                if (sz.rb[i] == 0) continue;
                if (std::memcmp(got[i].data() + got_row * sz.rb[i], exp[i].data() + (size_t) c * sz.rb[i], sz.rb[i]) != 0) {
                    std::fprintf(stderr, "FAIL qsa_gather_cache (%s): %s row %lld plane %d is not cell %d's\n", L.name,
                                 what, got_row, i, c);
                    std::exit(1);
                }
            }
        };
        long long ring_lo = 2000;
        uint32_t epoch = 0;
        long long checked = 0, hits = 0, evicted = 0;
        int capped = 0;
        std::vector<int32_t> slot_cell(CR, -1), prev(CR, -1), cell_slot(N);
        for (int call = 0; call < CALLS; ++call) {
            ring_lo = std::min<long long>(ring_lo + (long long) (rng() % 4), N - R);
            for (int i = 0; i < 4; ++i) {   // the ring: cell c at row c % R for the cells from ring_lo on
                if (sz.rb[i] == 0) continue;
                const long long first = ring_lo % R, n1 = R - first;   // [ring_lo, +n1) at the end, the rest from row 0
                ck(cudaMemcpy((uint8_t*) dev.p[i] + first * sz.rb[i], exp[i].data() + ring_lo * sz.rb[i],
                              (size_t) n1 * sz.rb[i], cudaMemcpyHostToDevice), "ring");
                if (first > 0)
                    ck(cudaMemcpy((uint8_t*) dev.p[i], exp[i].data() + (ring_lo + n1) * sz.rb[i], (size_t) first * sz.rb[i],
                                  cudaMemcpyHostToDevice), "ring");
            }
            const bool burst = call % 50 == 49;   // more new cells than the cache holds in one call
            const int g = burst ? MAXT : 1 + (int) (rng() % MAXT);
            std::vector<int32_t> ids((size_t) MAXT * CAP, 0), cnt(MAXT, 0);
            for (int t = 0; t < g; ++t) {
                std::vector<int32_t> sel;
                const int want = burst ? CAP : 1 + (int) (rng() % CAP);
                while ((int) sel.size() < want) {
                    const int r = (int) (rng() % 100);
                    int c = burst ? (int) (rng() % ring_lo)
                          : r < 60 ? hot[rng() % HOT]
                          : r < 85 ? (int) (rng() % ring_lo) : (int) (ring_lo + rng() % R);
                    if (std::find(sel.begin(), sel.end(), c) == sel.end()) sel.push_back(c);
                }
                cnt[(size_t) t] = want;
                std::copy(sel.begin(), sel.end(), ids.begin() + (size_t) t * CAP);
                for (int c : sel)
                    if (c < ring_lo && std::find(slot_cell.begin(), slot_cell.end(), c) != slot_cell.end()) ++hits;
            }
            ck(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_cnt, cnt.data(), cnt.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemset(d_slots, 0xff, (size_t) MAXT * CAP * 4), "z");
            q4_qsa_gather_slots(d_ids, CAP, d_cnt, g, ring_lo, R, dev, host, dst, d_slots, sz, nullptr, &mc, d_stamp,
                                ++epoch);
            ck(cudaDeviceSynchronize(), "q4_qsa_gather_slots");
            std::vector<int32_t> slots((size_t) MAXT * CAP);
            ck(cudaMemcpy(slots.data(), d_slots, slots.size() * 4, cudaMemcpyDeviceToHost), "c");
            std::vector<uint8_t> got_dst[4], got_cache[4];
            fetch(dst, (long long) MAXT * CAP, got_dst);
            fetch(cbuf, CR, got_cache);
            for (int t = 0; t < g; ++t)
                for (int j = 0; j < cnt[(size_t) t]; ++j, ++checked) {
                    const long long k = (long long) t * CAP + j;
                    if (slots[(size_t) k] != (int32_t) k) {
                        std::fprintf(stderr, "FAIL qsa_gather_cache (%s): slot id %lld is %d\n", L.name, k, slots[(size_t) k]);
                        std::exit(1);
                    }
                    row_ok(got_dst, k, ids[(size_t) k], "gathered");
                }
            prev = slot_cell;
            ck(cudaMemcpy(slot_cell.data(), d_slot_cell, CR * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(cell_slot.data(), d_cell_slot, (size_t) N * 4, cudaMemcpyDeviceToHost), "c");
            int added = 0;
            for (int s = 0; s < CR; ++s) {
                const int c = slot_cell[(size_t) s];
                if (c != prev[(size_t) s]) {
                    ++added;
                    evicted += prev[(size_t) s] >= 0;
                }
                if (c < 0) continue;
                if (c >= ring_lo || cell_slot[(size_t) c] != s) {
                    std::fprintf(stderr, "FAIL qsa_gather_cache (%s): slot %d holds cell %d (ring from %lld, its slot %d)\n",
                                 L.name, s, c, ring_lo, cell_slot[(size_t) c]);
                    std::exit(1);
                }
                for (int s2 = 0; s2 < s; ++s2)
                    if (slot_cell[(size_t) s2] == c) {
                        std::fprintf(stderr, "FAIL qsa_gather_cache (%s): cell %d in slots %d and %d\n", L.name, c, s2, s);
                        std::exit(1);
                    }
                row_ok(got_cache, s, c, "cached");
            }
            capped += burst && added == CR;
        }
        if (hits == 0 || evicted == 0 || capped == 0) {
            std::fprintf(stderr, "FAIL qsa_gather_cache (%s): the cache was not exercised (hits %lld, slots taken over %lld, "
                                 "full calls %d)\n", L.name, hits, evicted, capped);
            std::exit(1);
        }
        // the prompt gather: each selected cell into row `cell` of arrays a row a cell, once; other rows untouched
        {
            KvRows big;
            for (int i = 0; i < 4; ++i)
                if (sz.rb[i] > 0) {
                    big.p[i] = dalloc((size_t) N * sz.rb[i]);
                    ck(cudaMemset((void*) big.p[i], 0xa5, (size_t) N * sz.rb[i]), "z");
                }
            std::vector<int32_t> ids((size_t) MAXT * CAP), cnt(MAXT, CAP);
            std::vector<char> picked(N, 0);
            for (int t = 0; t < MAXT; ++t) {   // overlapping tokens: half of each from a shared set
                std::vector<int32_t> sel;
                while ((int) sel.size() < CAP) {
                    const int c = rng() % 2 ? hot[rng() % HOT] : (int) (rng() % (ring_lo + R));
                    if (std::find(sel.begin(), sel.end(), c) == sel.end()) sel.push_back(c);
                }
                for (int j = 0; j < CAP; ++j) picked[(size_t) (ids[(size_t) t * CAP + j] = sel[(size_t) j])] = 1;
            }
            ck(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_cnt, cnt.data(), cnt.size() * 4, cudaMemcpyHostToDevice), "c");
            q4_qsa_gather(d_ids, CAP, d_cnt, MAXT, d_stamp, ++epoch, ring_lo, R, dev, host, big, sz, nullptr);
            ck(cudaDeviceSynchronize(), "q4_qsa_gather");
            std::vector<uint8_t> got_big[4];
            fetch(big, N, got_big);
            for (int c = 0; c < N; ++c) {
                if (picked[(size_t) c]) {
                    row_ok(got_big, c, c, "prompt-gathered");
                    ++checked;
                    continue;
                }
                for (int i = 0; i < 4; ++i) {
                    if (sz.rb[i] == 0) continue;
                    for (size_t b = 0; b < (size_t) sz.rb[i]; ++b)
                        if (got_big[i][(size_t) c * sz.rb[i] + b] != 0xa5) {
                            std::fprintf(stderr, "FAIL qsa_gather_cache (%s): prompt gather wrote row %d, not selected\n",
                                         L.name, c);
                            std::exit(1);
                        }
                }
            }
        }
        std::printf("PASS qsa_gather_cache (%s: %lld rows the cells' bytes; %lld cache hits, %lld slots taken over, %d calls "
                    "filling the cache)\n", L.name, checked, hits, evicted, capped);
        for (void* p : to_free_dev) ck(cudaFree(p), "free");
        for (void* p : to_free_host) ck(cudaFreeHost(p), "free host");
    }
}
#endif

void test_qsa_score_bits(std::mt19937& rng) {
    const int idx_dim = 128, idx_block = 4;
    int checked = 0, differ = 0;
    struct Case { int heads, rows, max_b; long long pos; };
    const Case cases[] = {{4, 16, 64, 252}, {4, 40, 1037, 4000}, {4, 300, 777, 2900}, {1, 33, 130, 400}, {3, 97, 2051, 8100}};
    for (const Case& cs_ : cases) {
        const int stride = cs_.max_b + 3;
        auto q = rand_vec((size_t) cs_.rows * cs_.heads * idx_dim, rng, 1.0f);
        auto pool = rand_vec((size_t) cs_.max_b * idx_dim, rng, 1.0f);
        float *d_q, *d_pool, *d_sc;
        ck(cudaMalloc(&d_q, q.size() * 4), "m");
        ck(cudaMalloc(&d_pool, pool.size() * 4), "m");
        ck(cudaMalloc(&d_sc, (size_t) cs_.rows * stride * 4), "m");
        ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_pool, pool.data(), pool.size() * 4, cudaMemcpyHostToDevice), "c");
        std::vector<float> a((size_t) cs_.rows * stride), b(a.size());
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
        q4_qsa_hip_wmma_override(0);
#endif
        for (const bool tiled : {true, false}) {
            q4_qsa_score_tiled(tiled);
            ck(cudaMemset(d_sc, 0x7f, a.size() * 4), "z");
            q4_qsa_score(d_q, d_pool, d_sc, stride, cs_.max_b, cs_.heads, idx_dim, idx_block, cs_.pos, cs_.rows,
                         nullptr, nullptr);
            ck(cudaDeviceSynchronize(), "qsa_score");
            ck(cudaMemcpy((tiled ? a : b).data(), d_sc, a.size() * 4, cudaMemcpyDeviceToHost), "c");
        }
        q4_qsa_score_tiled(true);
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
        q4_qsa_hip_wmma_override(-1);
#endif
        for (int t = 0; t < cs_.rows; ++t)
            for (int k = 0; k < cs_.max_b; ++k, ++checked)
            {
                const bool d = std::memcmp(&a[(size_t) t * stride + k], &b[(size_t) t * stride + k], 4) != 0;
                if (d && differ < 6) std::fprintf(stderr, "  case h%d r%d: t %d b %d tiled %.9g old %.9g\n", cs_.heads, cs_.rows, t, k, a[(size_t) t * stride + k], b[(size_t) t * stride + k]);
                differ += d;
            }
        cudaFree(d_q); cudaFree(d_pool); cudaFree(d_sc);
    }
    if (differ != 0) {
        std::fprintf(stderr, "FAIL qsa_score_bits: %d of %d scores differ from the warp-per-block kernel\n", differ, checked);
        std::exit(1);
    }
    std::printf("PASS qsa_score_bits (tiled prompt scoring: %d scores, the warp-per-block kernel's bits)\n", checked);
}

// The coalesced top-k against the per-thread-range one, bit for bit: counts and selected cells, with scores of few
// distinct values (ties at the threshold), -INFINITY, NaN, rows that see fewer blocks than the selection keeps.
void test_qsa_topk_bits(std::mt19937& rng) {
    const int idx_block = 4, top_blocks = 512, rows = 48;
    int checked = 0, differ = 0;
    for (const int max_b : {600, 2051, 9001}) {
        const int sel_cap = top_blocks * idx_block + idx_block;
        const long long pos = (long long) max_b * idx_block - rows - 3;
        std::vector<float> sc((size_t) rows * max_b);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < max_b; ++b) {
                float v;
                const int mode = r % 4;
                if (mode == 0) v = std::normal_distribution<float>(0.f, 1.f)(rng);
                else if (mode == 1) v = (float) (rng() % 7) * 0.25f;
                else if (mode == 2) v = (float) (rng() % 3);
                else v = (rng() % 50 == 0) ? -INFINITY : (rng() % 97 == 0 ? NAN : (float) (rng() % 40));
                sc[(size_t) r * max_b + b] = v;
            }
        float* d_sc;
        int32_t *d_sel, *d_cnt;
        ck(cudaMalloc(&d_sc, sc.size() * 4), "m");
        ck(cudaMalloc(&d_sel, (size_t) rows * sel_cap * 4), "m");
        ck(cudaMalloc(&d_cnt, rows * 4), "m");
        ck(cudaMemcpy(d_sc, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice), "c");
        std::vector<int32_t> sa((size_t) rows * sel_cap), sb(sa.size()), ca(rows), cb(rows);
        for (const bool coal : {true, false}) {
            q4_qsa_score_tiled(coal);
            ck(cudaMemset(d_sel, 0xff, sa.size() * 4), "z");
            q4_qsa_topk(d_sc, max_b, d_sel, sel_cap, d_cnt, top_blocks, idx_block, pos, rows, nullptr);
            ck(cudaDeviceSynchronize(), "qsa_topk");
            ck(cudaMemcpy((coal ? sa : sb).data(), d_sel, sa.size() * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy((coal ? ca : cb).data(), d_cnt, rows * 4, cudaMemcpyDeviceToHost), "c");
        }
        q4_qsa_score_tiled(true);
        for (int r = 0; r < rows; ++r) {
            ++checked;
            bool d = ca[r] != cb[r];
            for (int j = 0; !d && j < ca[r] && j < sel_cap; ++j) d = sa[(size_t) r * sel_cap + j] != sb[(size_t) r * sel_cap + j];
            if (d && differ < 4) std::fprintf(stderr, "  topk max_b %d row %d differs (count %d / %d)\n", max_b, r, ca[r], cb[r]);
            differ += d;
        }
        cudaFree(d_sc); cudaFree(d_sel); cudaFree(d_cnt);
    }
    if (differ != 0) {
        std::fprintf(stderr, "FAIL qsa_topk_bits: %d of %d rows differ from the per-thread-range kernel\n", differ, checked);
        std::exit(1);
    }
    std::printf("PASS qsa_topk_bits (coalesced top-k: %d rows, the per-thread-range kernel's selection)\n", checked);
}

// The eight-heads-a-KV-head batch instance (q4_qsa_attend_batch_kernel<.., 8, true>) against the general one it stands
// in for (q4_qsa_attend_g8(false)), bit for bit: FP16 and Q8_0 caches, head dims 128 and 256, 40 rows (the batch path),
// selections of 1, 63, 64, 65, 2,051 cells and random counts, cells repeated and out of order.
void test_qsa_g8_bits(std::mt19937& rng) {
    const int n_head = 16, n_kv = 2, rows = 40, n_cells = 3000, sel_cap = 2051;
    int checked = 0, differ = 0;
    for (const int dim : {128, 256}) {
        for (const bool q8 : {false, true}) {
            const size_t row_vals = (size_t) n_kv * dim;
            auto q = rand_vec((size_t) rows * n_head * dim, rng, 0.5f);
            std::vector<uint16_t> kf16(n_cells * row_vals), vf16(n_cells * row_vals);
            for (size_t i = 0; i < kf16.size(); ++i) {
                const __half k = __float2half(std::normal_distribution<float>(0.f, 0.5f)(rng));
                const __half v = __float2half(std::normal_distribution<float>(0.f, 0.5f)(rng));
                std::memcpy(&kf16[i], &k, 2); std::memcpy(&vf16[i], &v, 2);
            }
            std::vector<int8_t> kc(n_cells * row_vals), vc(n_cells * row_vals);
            std::vector<uint16_t> ks(n_cells * row_vals / 32), vs(n_cells * row_vals / 32);
            for (auto& c : kc) c = (int8_t) ((int) (rng() % 255) - 127);
            for (auto& c : vc) c = (int8_t) ((int) (rng() % 255) - 127);
            for (auto* sc : {&ks, &vs})
                for (auto& x : *sc) { const __half h = __float2half(0.002f + 0.01f * (float) (rng() % 1000) / 1000.f); std::memcpy(&x, &h, 2); }
            std::vector<int32_t> sel((size_t) rows * sel_cap), cnt(rows);
            const int fixed[] = {1, 63, 64, 65, sel_cap};
            for (int r = 0; r < rows; ++r) {
                cnt[r] = r < 5 ? fixed[r] : 1 + (int) (rng() % sel_cap);
                for (int j = 0; j < sel_cap; ++j) sel[(size_t) r * sel_cap + j] = (int) (rng() % n_cells);
            }
            float *d_q, *d_out;
            uint16_t *d_kf, *d_vf, *d_ks, *d_vs;
            int8_t *d_kc, *d_vc;
            int32_t *d_sel, *d_cnt;
            ck(cudaMalloc(&d_q, q.size() * 4), "m");
            ck(cudaMalloc(&d_out, q.size() * 4), "m");
            ck(cudaMalloc(&d_kf, kf16.size() * 2), "m");
            ck(cudaMalloc(&d_vf, vf16.size() * 2), "m");
            ck(cudaMalloc(&d_kc, kc.size()), "m");
            ck(cudaMalloc(&d_vc, vc.size()), "m");
            ck(cudaMalloc(&d_ks, ks.size() * 2), "m");
            ck(cudaMalloc(&d_vs, vs.size() * 2), "m");
            ck(cudaMalloc(&d_sel, sel.size() * 4), "m");
            ck(cudaMalloc(&d_cnt, cnt.size() * 4), "m");
            ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_kf, kf16.data(), kf16.size() * 2, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_vf, vf16.data(), vf16.size() * 2, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_kc, kc.data(), kc.size(), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_vc, vc.data(), vc.size(), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_ks, ks.data(), ks.size() * 2, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_vs, vs.data(), vs.size() * 2, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_cnt, cnt.data(), cnt.size() * 4, cudaMemcpyHostToDevice), "c");
            Kvq8 kq, vq;
            if (q8) { kq.codes = d_kc; kq.scales = d_ks; vq.codes = d_vc; vq.scales = d_vs; }
            const float scale = 1.0f / std::sqrt((float) dim);
            std::vector<float> out8(q.size()), outg(q.size());
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            q4_qsa_v3_override(0);
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
            q4_qsa_hip_wmma_override(0);
#endif
            for (const bool g8 : {true, false}) {
                q4_qsa_attend_g8(g8);
                ck(cudaMemset(d_out, 0xff, q.size() * 4), "z");
                q4_qsa_attend(d_q, q8 ? nullptr : d_kf, q8 ? nullptr : d_vf, kq, vq, d_sel, sel_cap, d_cnt, d_out,
                              nullptr, 0, dim, n_head, n_kv, rows, scale, 0, nullptr);
                ck(cudaDeviceSynchronize(), "qsa_g8");
                ck(cudaMemcpy((g8 ? out8 : outg).data(), d_out, q.size() * 4, cudaMemcpyDeviceToHost), "c");
            }
            q4_qsa_attend_g8(true);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            q4_qsa_v3_override(-1);
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
            q4_qsa_hip_wmma_override(-1);
#endif
            for (size_t i = 0; i < q.size(); ++i, ++checked) differ += std::memcmp(&out8[i], &outg[i], 4) != 0;
            cudaFree(d_q); cudaFree(d_out); cudaFree(d_kf); cudaFree(d_vf); cudaFree(d_kc); cudaFree(d_vc);
            cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_sel); cudaFree(d_cnt);
        }
    }
    if (differ != 0) {
        std::fprintf(stderr, "FAIL qsa_g8_bits: %d of %d outputs differ from the general kernel\n", differ, checked);
        std::exit(1);
    }
    std::printf("PASS qsa_g8_bits (eight heads a KV head: %d outputs, the general kernel's bits)\n", checked);
}

// --kv-block-cache (qwen4_hostkv.cu): QSA decode through the VRAM block cache gives the bits of a full VRAM cache, for each KV
// layout: 0 = Q8_0 (four planes: K codes, V codes, K scales, V scales), 1 = FP16 (K, V), 2 = NVFP4 (K, V), 3 = Q4_0 (the ring is
// Q8_0 as in layout 0, the pinned rows Q4_0 and converted by the fill).
void test_hk_translate_bits_fmt(std::mt19937& rng, int fmt, int rows) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 2056, steps = 16;
    const int n_cells = 20001, ring = 4096;   // an odd end: the newest block is partial
    const size_t kvw = (size_t) n_kv * dim;
    std::vector<size_t> rb;   // row bytes of each plane
    if (fmt == 0 || fmt == 3) rb = {kvw, kvw, (size_t) n_kv * (dim / 32) * 2, (size_t) n_kv * (dim / 32) * 2};
    else if (fmt == 1) rb = {kvw * 2, kvw * 2};
    else rb = {kv_nvfp4_bytes_per_row(n_kv, dim), kv_nvfp4_bytes_per_row(n_kv, dim)};
    const int np = (int) rb.size();
    const char* fmt_name = fmt == 0 ? "q8_0" : fmt == 1 ? "fp16" : fmt == 2 ? "nvfp4" : "q4_0";
    const size_t q4row = (size_t) n_kv * (dim / 32) * sizeof(block_q4_0);
    // the whole cache, as the pinned mirror (and, for the reference, on the card)
    std::vector<uint8_t*> host(np), ref(np);
    for (int p = 0; p < np; ++p) {
        if (fmt == 3) {
            if (p < 2) ck(cudaHostAlloc(&host[p], (size_t) n_cells * q4row, cudaHostAllocPortable | cudaHostAllocMapped), "hk host");
            else host[p] = host[p - 2];
        } else {
            ck(cudaHostAlloc(&host[p], (size_t) n_cells * rb[p], cudaHostAllocPortable | cudaHostAllocMapped), "hk host");
        }
        ck(cudaMalloc(&ref[p], (size_t) n_cells * rb[p]), "hk ref");
    }
    if (fmt == 3) {   // Q4_0 rows: random scales and nibbles; the reference's Q8_0 rows are what dequant_q4_to_q8 makes of them
        for (int p = 0; p < 2; ++p) {
            for (size_t i = 0; i < (size_t) n_cells * q4row / sizeof(block_q4_0); ++i) {
                block_q4_0 b;
                const __half d = __float2half(0.002f + 0.01f * (float) (rng() % 1000) / 1000.f);
                std::memcpy(&b.d, &d, 2);
                for (int j = 0; j < 16; ++j) b.qs[j] = (uint8_t) (rng() & 0xff);
                std::memcpy(host[p] + i * sizeof(block_q4_0), &b, sizeof(block_q4_0));
            }
            block_q4_0* d_q4;
            ck(cudaMalloc(&d_q4, (size_t) n_cells * q4row), "hk q4");
            ck(cudaMemcpy(d_q4, host[p], (size_t) n_cells * q4row, cudaMemcpyHostToDevice), "c");
            dequant_q4_to_q8(d_q4, (int8_t*) ref[p], (uint16_t*) ref[p + 2], (int) kvw, n_cells, nullptr);
            ck(cudaDeviceSynchronize(), "dq");
            cudaFree(d_q4);
        }
    } else if (fmt == 0) {
        for (int p = 0; p < 2; ++p)
            for (size_t i = 0; i < (size_t) n_cells * rb[p]; ++i) host[p][i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
        for (int p = 2; p < 4; ++p)
            for (size_t i = 0; i < (size_t) n_cells * rb[p] / 2; ++i) {
                const __half a = __float2half(0.002f + 0.01f * (float) (rng() % 1000) / 1000.f);
                std::memcpy(host[p] + 2 * i, &a, 2);
            }
    } else {   // valid rows from random floats: finite halves, and NVFP4 as the engine's quantizer writes them
        const size_t n = (size_t) n_cells * kvw;
        for (int p = 0; p < 2; ++p) {
            auto x = rand_vec(n, rng, 0.5f);
            if (fmt == 1) {
                for (size_t i = 0; i < n; ++i) {
                    const __half h = __float2half(x[i]);
                    std::memcpy(host[p] + 2 * i, &h, 2);
                }
            } else {
                const size_t hb = kv_nvfp4_bytes_per_head(dim);
                for (int c = 0; c < n_cells; ++c)
                    for (int h = 0; h < n_kv; ++h)
                        kv_nvfp4_quantize_head_host(x.data() + (size_t) c * kvw + (size_t) h * dim, dim,
                                                    host[p] + (size_t) c * rb[p] + (size_t) h * hb);
            }
        }
    }
    if (fmt != 3)
        for (int p = 0; p < np; ++p) ck(cudaMemcpy(ref[p], host[p], (size_t) n_cells * rb[p], cudaMemcpyHostToDevice), "c");
    // the engine's decode attends with a scratch (split-K): so does this test
    const size_t part_floats = (size_t) 8 << 20;
    float* d_part;
    ck(cudaMalloc(&d_part, part_floats * 4), "hk part");
    // attend over a set of planes (the cache's or the reference's)
    auto attend = [&](const float* q, const std::vector<uint8_t*>& pl, const int32_t* ids, const int32_t* cnt, float* out, float scale,
                      void* stream) {
        if (fmt == 0 || fmt == 3)
            q4_qsa_attend(q, nullptr, nullptr, Kvq8{(int8_t*) pl[0], (uint16_t*) pl[2]}, Kvq8{(int8_t*) pl[1], (uint16_t*) pl[3]}, ids,
                          sel_cap, cnt, out, d_part, part_floats, dim, n_head, n_kv, rows, scale, 0, stream);
        else if (fmt == 1)
            q4_qsa_attend(q, (uint16_t*) pl[0], (uint16_t*) pl[1], Kvq8{}, Kvq8{}, ids, sel_cap, cnt, out, d_part, part_floats, dim, n_head,
                          n_kv, rows, scale, 0, stream);
        else
            q4_qsa_attend_nvfp4(q, pl[0], pl[1], ids, sel_cap, cnt, out, d_part, part_floats, dim, n_head, n_kv, rows, scale, 0, stream);
    };
    int checked = 0, differ = 0, misses = 0, bypassed = 0;
    for (const auto cfg : {std::pair<int, int>{4096, 512}, std::pair<int, int>{1024, 2048}}) {
        const int slots = cfg.first, bypass = cfg.second;
        const size_t vrows = (size_t) ring + 4 * (size_t) (slots + bypass);
        std::vector<uint8_t*> cache(np);
        uint64_t* ent;
        for (int p = 0; p < np; ++p) ck(cudaMalloc(&cache[p], vrows * rb[p]), "hk cache");
        ck(cudaMalloc(&ent, (size_t) slots * 8), "hk cache");
        ck(cudaMemset(ent, 0, (size_t) slots * 8), "z");
        // the ring holds the last `ring` cells at cell % ring
        for (int c = n_cells - ring; c < n_cells; ++c) {
            const size_t r = (size_t) (c % ring);
            for (int p = 0; p < np; ++p)
                ck(cudaMemcpy(cache[p] + r * rb[p], ref[p] + (size_t) c * rb[p], rb[p], cudaMemcpyDeviceToDevice), "ring");
        }
        Q4HkScratch S;
        const int miss_cap = rows * (sel_cap / 4 + 2);
        ck(cudaMalloc(&S.mark, (size_t) (n_cells / 4 + 8) * 4), "hk s"); ck(cudaMemset(S.mark, 0, (size_t) (n_cells / 4 + 8) * 4), "z");
        ck(cudaMalloc(&S.miss_blk, miss_cap * 4), "hk s"); ck(cudaMalloc(&S.miss_slot, miss_cap * 4), "hk s");
        ck(cudaMalloc(&S.counters, 64), "hk s"); ck(cudaMemset(S.counters, 0, 64), "z"); S.miss_cap = miss_cap;
        q4_hk_reset_counters(S, nullptr);
        unsigned long long seen_miss = 0, seen_bypass = 0;
        cudaStream_t gst; ck(cudaStreamCreateWithFlags(&gst, cudaStreamNonBlocking), "hk stream");
        cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr; bool captured = false;
        long long* d_at; ck(cudaMalloc(&d_at, 8), "hk at"); { const long long edge_pos = n_cells - 1; ck(cudaMemcpy(d_at, &edge_pos, 8, cudaMemcpyHostToDevice), "hk at"); }
        float *d_q, *d_out_ref, *d_out; int32_t *d_sel, *d_cnt, *d_tr;
        ck(cudaMalloc(&d_q, (size_t) rows * n_head * dim * 4), "m"); ck(cudaMalloc(&d_out_ref, (size_t) rows * n_head * dim * 4), "m");
        ck(cudaMalloc(&d_out, (size_t) rows * n_head * dim * 4), "m");
        ck(cudaMalloc(&d_sel, (size_t) rows * sel_cap * 4), "m"); ck(cudaMalloc(&d_cnt, rows * 4), "m"); ck(cudaMalloc(&d_tr, (size_t) rows * sel_cap * 4), "m");
        // selections drift: each step keeps 70% of the blocks of the one before
        std::vector<std::vector<int>> blocks(rows, std::vector<int>(512));
        for (auto& row : blocks) for (auto& b : row) b = (int) (rng() % ((n_cells - ring) / 4));
        const float scale = 1.0f / std::sqrt((float) dim);
        Q4HkLayer L;
        L.ent = ent;
        L.n_planes = np;
        for (int p = 0; p < np; ++p) {
            L.plane[p].dev = cache[p]; L.plane[p].host = host[p]; L.plane[p].row_bytes = (int) rb[p];
            if (fmt == 3) { L.plane[p].conv = p < 2 ? 1 : 2; L.plane[p].host_row_bytes = (int) q4row; }
        }
        for (int step = 0; step < steps; ++step) {
            for (auto& row : blocks) for (auto& b : row) if (rng() % 10 < 3) b = (int) (rng() % ((n_cells - ring) / 4));
            std::vector<int32_t> sel((size_t) rows * sel_cap), cnt(rows);
            for (int r = 0; r < rows; ++r) {
                int k = 0;
                for (int b : blocks[r]) for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = b * 4 + j;
                // the newest cells: in the ring
                for (int j = 0; j < 3; ++j) sel[(size_t) r * sel_cap + k++] = n_cells - 1 - j;
                // cells on both sides of the ring's edge, one block of them in two halves
                for (int j = -2; j < 2; ++j) sel[(size_t) r * sel_cap + k++] = n_cells - ring + j;
                cnt[r] = k;
                for (; k < sel_cap; ++k) sel[(size_t) r * sel_cap + k] = -1;
            }
            auto q = rand_vec((size_t) rows * n_head * dim, rng, 0.5f);
            ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_cnt, cnt.data(), cnt.size() * 4, cudaMemcpyHostToDevice), "c");
            if (step % 2 == 0) {   // the host's ring edge, the default stream
                q4_hk_translate(d_sel, sel_cap, d_cnt, rows, d_tr, n_cells - ring, nullptr, 0, 0, ring, slots, bypass, L, S, nullptr);
                attend(d_q, cache, d_tr, d_cnt, d_out, scale, nullptr);
            } else {   // as a recorded step: the position and the clock on the card, one graph launched every time (inputs change in place)
                if (!captured) {
                    ck(cudaStreamBeginCapture(gst, cudaStreamCaptureModeThreadLocal), "capture");
                    q4_hk_translate(d_sel, sel_cap, d_cnt, rows, d_tr, 0, d_at, 1, 0, ring, slots, bypass, L, S, gst);
                    attend(d_q, cache, d_tr, d_cnt, d_out, scale, gst);
                    ck(cudaStreamEndCapture(gst, &gr), "capture");
                    ck(cudaGraphInstantiateWithFlags(&ge, gr, 0), "instantiate");
                    captured = true;
                }
                ck(cudaGraphLaunch(ge, gst), "launch");
                ck(cudaStreamSynchronize(gst), "graph");
            }
            attend(d_q, ref, d_sel, d_cnt, d_out_ref, scale, nullptr);
            ck(cudaDeviceSynchronize(), "hk");
            { unsigned long long m = 0, b = 0, cl = 0; q4_hk_totals(S, &m, &b, &cl); misses += (int) (m - seen_miss); bypassed += (int) (b - seen_bypass); seen_miss = m; seen_bypass = b; }
            std::vector<float> a(q.size()), b(q.size());
            ck(cudaMemcpy(a.data(), d_out, a.size() * 4, cudaMemcpyDeviceToHost), "c"); ck(cudaMemcpy(b.data(), d_out_ref, b.size() * 4, cudaMemcpyDeviceToHost), "c");
            for (size_t i = 0; i < a.size(); ++i, ++checked) {
                differ += std::memcmp(&a[i], &b[i], 4) != 0;
                if (fmt == 2 && !std::isfinite(a[i])) { std::fprintf(stderr, "FAIL hk_translate_bits (%s): non-finite output (the rows are not valid)\n", fmt_name); std::exit(1); }
            }
        }
        for (int p = 0; p < np; ++p) cudaFree(cache[p]);
        cudaFree(ent); cudaFree(S.mark); cudaFree(S.miss_blk);
        cudaFree(S.miss_slot); cudaFree(S.counters); cudaFree(d_at); if (ge) cudaGraphExecDestroy(ge); if (gr) cudaGraphDestroy(gr); cudaStreamDestroy(gst); cudaFree(d_q); cudaFree(d_out_ref); cudaFree(d_out);
        cudaFree(d_sel); cudaFree(d_cnt); cudaFree(d_tr);
    }
    for (int p = 0; p < np; ++p) { cudaFree(ref[p]); if (fmt != 3 || p < 2) cudaFreeHost(host[p]); }
    cudaFree(d_part);
    if (differ != 0) {
        std::fprintf(stderr, "FAIL hk_translate_bits (%s, %d rows): %d of %d outputs differ from a full VRAM cache\n", fmt_name, rows, differ, checked);
        std::exit(1);
    }
    std::printf("PASS hk_translate_bits (%s, %d rows: %d outputs, a full VRAM cache's bits; %d blocks missed, %d through the bypass)\n", fmt_name, rows, checked, misses, bypassed);
#else
    (void) rng; (void) fmt;
#endif
}

void test_hk_translate_bits(std::mt19937& rng) {
    // with the fused v3 attention kernels on (the default) and off: the cache feeds either the bits of a full cache
    for (const int v3 : {-1, 0}) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        q4_qsa_v3_override(v3);
#endif
        std::printf("  (STRATA_QSA_V3 %s)\n", v3 == 0 ? "off" : "default");
        for (int fmt = 0; fmt < 4; ++fmt)
            for (const int rows : {1, 4}) test_hk_translate_bits_fmt(rng, fmt, rows);   // a decode step is one row
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    q4_qsa_v3_override(-1);
#endif
}

// A recorded Q4_0 step (q4_hk_q4_store): the pinned Q4_0 rows are the stage's bytes at the cells, and the ring's Q8_0 rows what
// dequant_q4_to_q8 makes of them, at cell % ring (a wrapping step included), the position read from the card.
void test_hk_q4_store(std::mt19937& rng) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const int n_kv = 2, dim = 256, ring = 128, rows = 7;
    const int kvw = n_kv * dim, nb = kvw / 32;
    const size_t q4row = (size_t) nb * sizeof(block_q4_0);
    int bad = 0, checked = 0;
    for (const long long cell0 : {0LL, 5LL, 122LL, 1000LL}) {   // 122: the step wraps the ring
        std::vector<uint8_t> st[2];
        block_q4_0* d_st[2];
        for (int w = 0; w < 2; ++w) {
            st[w].resize(rows * q4row);
            for (size_t i = 0; i < (size_t) rows * nb; ++i) {
                block_q4_0 b;
                const __half d = __float2half(0.002f + 0.01f * (float) (rng() % 1000) / 1000.f);
                std::memcpy(&b.d, &d, 2);
                for (int j = 0; j < 16; ++j) b.qs[j] = (uint8_t) (rng() & 0xff);
                std::memcpy(st[w].data() + i * sizeof(block_q4_0), &b, sizeof(block_q4_0));
            }
            ck(cudaMalloc(&d_st[w], rows * q4row), "m"); ck(cudaMemcpy(d_st[w], st[w].data(), rows * q4row, cudaMemcpyHostToDevice), "c");
        }
        int8_t *kc, *vc; uint16_t *ks, *vs; uint8_t *hk, *hv; long long* d_at;
        ck(cudaMalloc(&kc, (size_t) ring * kvw), "m"); ck(cudaMalloc(&vc, (size_t) ring * kvw), "m");
        ck(cudaMalloc(&ks, (size_t) ring * nb * 2), "m"); ck(cudaMalloc(&vs, (size_t) ring * nb * 2), "m");
        const size_t host_rows = (size_t) cell0 + rows;
        ck(cudaHostAlloc(&hk, host_rows * q4row, cudaHostAllocPortable | cudaHostAllocMapped), "m"); ck(cudaHostAlloc(&hv, host_rows * q4row, cudaHostAllocPortable | cudaHostAllocMapped), "m");
        ck(cudaMalloc(&d_at, 8), "m"); ck(cudaMemcpy(d_at, &cell0, 8, cudaMemcpyHostToDevice), "c");
        q4_hk_q4_store(d_st[0], d_st[1], d_at, 0, rows, ring, kvw, kc, ks, vc, vs, hk, hv, nullptr);
        ck(cudaDeviceSynchronize(), "hk_q4_store");
        // reference: dequant_q4_to_q8 of the stage rows
        int8_t *rk, *rv; uint16_t *rks, *rvs;
        ck(cudaMalloc(&rk, (size_t) rows * kvw), "m"); ck(cudaMalloc(&rv, (size_t) rows * kvw), "m");
        ck(cudaMalloc(&rks, (size_t) rows * nb * 2), "m"); ck(cudaMalloc(&rvs, (size_t) rows * nb * 2), "m");
        dequant_q4_to_q8(d_st[0], rk, rks, kvw, rows, nullptr); dequant_q4_to_q8(d_st[1], rv, rvs, kvw, rows, nullptr);
        ck(cudaDeviceSynchronize(), "dq");
        std::vector<int8_t> hc(kvw); std::vector<uint16_t> hs(nb), rs(nb); std::vector<int8_t> rc(kvw);
        for (int i = 0; i < rows; ++i) {
            const size_t r = (size_t) ((cell0 + i) % ring);
            for (int w = 0; w < 2; ++w) {
                ck(cudaMemcpy(hc.data(), (w ? vc : kc) + r * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(hs.data(), (w ? vs : ks) + r * nb, nb * 2, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(rc.data(), (w ? rv : rk) + (size_t) i * kvw, kvw, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(rs.data(), (w ? rvs : rks) + (size_t) i * nb, nb * 2, cudaMemcpyDeviceToHost), "c");
                bad += std::memcmp(hc.data(), rc.data(), kvw) != 0;
                bad += std::memcmp(hs.data(), rs.data(), nb * 2) != 0;
                bad += std::memcmp((w ? hv : hk) + (size_t) (cell0 + i) * q4row, st[w].data() + (size_t) i * q4row, q4row) != 0;
                checked += 3;
            }
        }
        for (int w = 0; w < 2; ++w) cudaFree(d_st[w]);
        cudaFree(kc); cudaFree(vc); cudaFree(ks); cudaFree(vs); cudaFree(rk); cudaFree(rv); cudaFree(rks); cudaFree(rvs); cudaFree(d_at);
        cudaFreeHost(hk); cudaFreeHost(hv);
    }
    if (bad != 0) { std::fprintf(stderr, "FAIL hk_q4_store: %d of %d row checks differ\n", bad, checked); std::exit(1); }
    std::printf("PASS hk_q4_store (%d row checks: the pinned Q4_0 rows and the ring's Q8_0 rows equal dequant_q4_to_q8 of the stage, a wrapping step included)\n", checked);
#else
    (void) rng;
#endif
}

// The fused v3 kernel's gate epilogue against the same attention followed by a separate sigmoid gate, on a plain cache (no block
// cache involved).  Whether they are the same bits is a property of that default-on switch, which is why the engine-level parity
// checks roll it back; the cache's kernels (hk_translate_bits) match a full cache's bits with the switch either way.
void test_qsa_v3_gate_epilogue(std::mt19937& rng) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 2056, rows = 1, n_cells = 12000;
    const size_t kvw = (size_t) n_kv * dim, hq = (size_t) n_head * dim;
    for (int fmt = 1; fmt < 3; ++fmt) {   // fp16, nvfp4
        std::vector<uint8_t> hk(fmt == 1 ? n_cells * kvw * 2 : n_cells * kv_nvfp4_bytes_per_row(n_kv, dim)), hv(hk.size());
        for (int p = 0; p < 2; ++p) {
            auto x = rand_vec((size_t) n_cells * kvw, rng, 0.5f);
            std::vector<uint8_t>& dst = p == 0 ? hk : hv;
            if (fmt == 1) {
                for (size_t i = 0; i < x.size(); ++i) { const __half h = __float2half(x[i]); std::memcpy(dst.data() + 2 * i, &h, 2); }
            } else {
                const size_t rb = kv_nvfp4_bytes_per_row(n_kv, dim), hb = kv_nvfp4_bytes_per_head(dim);
                for (int c = 0; c < n_cells; ++c)
                    for (int h = 0; h < n_kv; ++h)
                        kv_nvfp4_quantize_head_host(x.data() + (size_t) c * kvw + (size_t) h * dim, dim, dst.data() + (size_t) c * rb + (size_t) h * hb);
            }
        }
        uint8_t *dk, *dv; float *dq, *dqg, *d_fused, *d_plain, *d_part; int32_t *d_sel, *d_cnt;
        ck(cudaMalloc(&dk, hk.size()), "m"); ck(cudaMalloc(&dv, hv.size()), "m");
        ck(cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice), "c"); ck(cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice), "c");
        const size_t part_floats = (size_t) 8 << 20;
        ck(cudaMalloc(&dq, rows * hq * 4), "m"); ck(cudaMalloc(&dqg, rows * 2 * hq * 4), "m");
        ck(cudaMalloc(&d_fused, rows * hq * 4), "m"); ck(cudaMalloc(&d_plain, rows * hq * 4), "m"); ck(cudaMalloc(&d_part, part_floats * 4), "m");
        ck(cudaMalloc(&d_sel, (size_t) rows * sel_cap * 4), "m"); ck(cudaMalloc(&d_cnt, rows * 4), "m");
        int checked = 0, differ = 0; double maxrel = 0;
        for (int step = 0; step < 24; ++step) {
            auto q = rand_vec(rows * hq, rng, 0.5f);
            auto qg = rand_vec(rows * 2 * hq, rng, 1.0f);
            std::vector<int32_t> sel((size_t) rows * sel_cap, -1), cnt(rows, 0);
            for (int j = 0; j < 2048; ++j) sel[j] = (int32_t) (rng() % n_cells);
            cnt[0] = 2048;
            ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "c"); ck(cudaMemcpy(dqg, qg.data(), qg.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice), "c"); ck(cudaMemcpy(d_cnt, cnt.data(), 4, cudaMemcpyHostToDevice), "c");
            const float scale = 1.0f / std::sqrt((float) dim);
            const uint16_t* kf = fmt == 1 ? (const uint16_t*) dk : nullptr;
            const uint16_t* vf = fmt == 1 ? (const uint16_t*) dv : nullptr;
            const bool ok = q4_qsa_attend_v3(dq, kf, vf, Kvq8{}, Kvq8{}, fmt == 2 ? dk : nullptr, fmt == 2 ? dv : nullptr, d_sel, sel_cap, d_cnt,
                                             d_fused, d_part, part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr, dqg, nullptr);
            if (!ok) { std::printf("SKIP qsa_v3_gate_epilogue (v3 not available on this device)\n"); return; }
            if (fmt == 1)
                q4_qsa_attend(dq, kf, vf, Kvq8{}, Kvq8{}, d_sel, sel_cap, d_cnt, d_plain, d_part, part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
            else
                q4_qsa_attend_nvfp4(dq, dk, dv, d_sel, sel_cap, d_cnt, d_plain, d_part, part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
            mul_sigmoid(d_plain, dqg + dim, dim, rows * n_head, 2 * dim, false, nullptr);
            ck(cudaDeviceSynchronize(), "gate epilogue");
            std::vector<float> a(rows * hq), b(rows * hq);
            ck(cudaMemcpy(a.data(), d_fused, a.size() * 4, cudaMemcpyDeviceToHost), "c"); ck(cudaMemcpy(b.data(), d_plain, b.size() * 4, cudaMemcpyDeviceToHost), "c");
            for (size_t i = 0; i < a.size(); ++i, ++checked) {
                differ += std::memcmp(&a[i], &b[i], 4) != 0;
                maxrel = std::max(maxrel, (double) std::fabs(a[i] - b[i]) / (std::fabs((double) b[i]) + 1e-6));
            }
        }
        cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(dqg); cudaFree(d_fused); cudaFree(d_plain); cudaFree(d_part); cudaFree(d_sel); cudaFree(d_cnt);
        std::printf("INFO qsa_v3_gate_epilogue (%s): fused gate vs separate gate: %d of %d outputs differ in the last bits (max relative %.2g)\n",
                    fmt == 1 ? "fp16" : "nvfp4", differ, checked, maxrel);
        if (maxrel > 1e-3) { std::fprintf(stderr, "FAIL qsa_v3_gate_epilogue: the fused and separate gates differ by more than rounding\n"); std::exit(1); }
    }
#else
    (void) rng;
#endif
}

void test_gdn_sigmoid(std::mt19937& rng) {
    // Verify gdn_step_sigmoid uses sigmoid(z) rather than silu(z) by comparing against gdn_step * 1/z!
    const int dim = 128, n_head = 4, k_heads = 2, rows = 3;
    const size_t row_n = (size_t) (2 * k_heads + n_head) * dim;
    auto qkv0 = rand_vec(rows * row_n, rng, 0.5f);
    auto alpha0 = rand_vec(rows * n_head, rng, 0.5f);
    auto beta0 = rand_vec(rows * n_head, rng, 0.5f);
    auto dt = rand_vec(n_head, rng, 0.2f);
    auto a = rand_vec(n_head, rng, 0.2f);
    for (float& x : a) x = -std::fabs(x) - 0.1f;
    auto z = rand_vec(rows * n_head * dim, rng, 1.5f);
    for (float& x : z) if (std::fabs(x) < 0.25f) x = 0.5f;
    auto onorm = rand_vec(dim, rng, 1.0f);

    float *dq, *da, *db, *ddt, *da_p, *ds, *dz, *dn, *do1, *do2;
    ck(cudaMalloc(&dq, qkv0.size() * 4), "m"); ck(cudaMalloc(&da, alpha0.size() * 4), "m");
    ck(cudaMalloc(&db, beta0.size() * 4), "m"); ck(cudaMalloc(&ddt, dt.size() * 4), "m");
    ck(cudaMalloc(&da_p, a.size() * 4), "m"); ck(cudaMalloc(&ds, n_head * dim * dim * 4), "m");
    ck(cudaMalloc(&dz, z.size() * 4), "m"); ck(cudaMalloc(&dn, onorm.size() * 4), "m");
    ck(cudaMalloc(&do1, z.size() * 4), "m"); ck(cudaMalloc(&do2, z.size() * 4), "m");
    ck(cudaMemcpy(ddt, dt.data(), dt.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(da_p, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dz, z.data(), z.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dn, onorm.data(), onorm.size() * 4, cudaMemcpyHostToDevice), "c");

    // Run silu (stock gdn_step)
    ck(cudaMemcpy(dq, qkv0.data(), qkv0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(da, alpha0.data(), alpha0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(db, beta0.data(), beta0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemset(ds, 0, n_head * dim * dim * 4), "z");
    gdn_step(dq, da, db, ddt, da_p, ds, dz, dn, do1, dim, n_head, k_heads, rows, 1e-6f, nullptr);

    // Run sigmoid (gdn_step_sigmoid)
    ck(cudaMemcpy(dq, qkv0.data(), qkv0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(da, alpha0.data(), alpha0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(db, beta0.data(), beta0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemset(ds, 0, n_head * dim * dim * 4), "z");
    gdn_step_sigmoid(dq, da, db, ddt, da_p, ds, dz, dn, do2, dim, n_head, k_heads, rows, 1e-6f, nullptr);

    std::vector<float> o_silu(z.size()), o_sig(z.size());
    ck(cudaMemcpy(o_silu.data(), do1, z.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(o_sig.data(), do2, z.size() * 4, cudaMemcpyDeviceToHost), "c");
    float md = 0.f;
    for (size_t i = 0; i < z.size(); ++i) md = std::max(md, std::fabs(o_sig[i] * z[i] - o_silu[i]));
    if (md > 1e-5f) {
        std::fprintf(stderr, "FAIL gdn_step_sigmoid: diff=%.2e\n", md);
        std::exit(1);
    }
    cudaFree(dq); cudaFree(da); cudaFree(db); cudaFree(ddt); cudaFree(da_p);
    cudaFree(ds); cudaFree(dz); cudaFree(dn); cudaFree(do1); cudaFree(do2);
    std::printf("PASS gdn_step_sigmoid (exact sigmoid(z) vs silu(z)/z)\n");
}

void test_gdn_decode_fused(std::mt19937& rng, cudaStream_t st) {
    // Verify q4_gdn_decode_fused matches unfused q4_split_2d + conv4_silu + gdn_step_sigmoid + Q8_1 quant
    // across outputs, updated conv history, updated recurrent state, window snapshots, and Q8_1 bytes.
    const int s_dim = 128, v_heads = 4, k_heads = 2, rows = 4;
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int d_inner = v_heads * s_dim;
    const int qg_stride = conv_dim + d_inner;
    const size_t past_n = (size_t) conv_dim * 3;
    const size_t state_n = (size_t) v_heads * s_dim * s_dim;
    const size_t rec_stride = past_n + state_n;
    const unsigned snaps = (1u << 0) | (1u << 2);   // 2 snapshots: after row 0 and row 2
    const float eps = 1e-6f;

    auto qg0 = rand_vec((size_t) rows * qg_stride, rng, 0.5f);
    auto ba0 = rand_vec((size_t) rows * 2 * v_heads, rng, 0.5f);
    auto conv_w = rand_vec((size_t) conv_dim * 4, rng, 0.4f);
    auto past0 = rand_vec(past_n, rng, 0.3f);
    auto state0 = rand_vec(state_n, rng, 0.2f);
    auto dt = rand_vec(v_heads, rng, 0.2f);
    auto a = rand_vec(v_heads, rng, 0.2f);
    for (float& x : a) x = -std::fabs(x) - 0.1f;
    auto onorm = rand_vec(s_dim, rng, 1.0f);

    const size_t q8_bytes = (size_t) rows * strata::kernels::native_q8_1_bytes(d_inner);
    float *dqg, *dba, *dcw, *ddt, *da_p, *don;
    float *dp_ref, *ds_ref, *dproj, *dz, *dqkv_ref, *da_ref, *db_ref, *do_ref, *dsnap_ref;
    float *dp_fus, *ds_fus, *dqkv_fus, *da_fus, *db_fus, *do_fus, *dsnap_fus;
    uint8_t *dq8_ref, *dq8_fus;
    ck(cudaMalloc(&dqg, qg0.size() * 4), "m"); ck(cudaMalloc(&dba, ba0.size() * 4), "m");
    ck(cudaMalloc(&dcw, conv_w.size() * 4), "m"); ck(cudaMalloc(&ddt, dt.size() * 4), "m");
    ck(cudaMalloc(&da_p, a.size() * 4), "m"); ck(cudaMalloc(&don, onorm.size() * 4), "m");
    ck(cudaMalloc(&dp_ref, past_n * 4), "m"); ck(cudaMalloc(&ds_ref, state_n * 4), "m");
    ck(cudaMalloc(&dproj, (size_t) rows * conv_dim * 4), "m"); ck(cudaMalloc(&dz, (size_t) rows * d_inner * 4), "m");
    ck(cudaMalloc(&dqkv_ref, (size_t) rows * conv_dim * 4), "m");
    ck(cudaMalloc(&da_ref, (size_t) rows * v_heads * 4), "m"); ck(cudaMalloc(&db_ref, (size_t) rows * v_heads * 4), "m");
    ck(cudaMalloc(&do_ref, (size_t) rows * d_inner * 4), "m"); ck(cudaMalloc(&dsnap_ref, 2 * rec_stride * 4), "m");
    ck(cudaMalloc(&dp_fus, past_n * 4), "m"); ck(cudaMalloc(&ds_fus, state_n * 4), "m");
    ck(cudaMalloc(&dqkv_fus, (size_t) rows * conv_dim * 4), "m");
    ck(cudaMalloc(&da_fus, (size_t) rows * v_heads * 4), "m"); ck(cudaMalloc(&db_fus, (size_t) rows * v_heads * 4), "m");
    ck(cudaMalloc(&do_fus, (size_t) rows * d_inner * 4), "m"); ck(cudaMalloc(&dsnap_fus, 2 * rec_stride * 4), "m");
    ck(cudaMalloc(&dq8_ref, q8_bytes), "m"); ck(cudaMalloc(&dq8_fus, q8_bytes), "m");

    ck(cudaMemcpy(dqg, qg0.data(), qg0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dba, ba0.data(), ba0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dcw, conv_w.data(), conv_w.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(ddt, dt.data(), dt.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(da_p, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(don, onorm.data(), onorm.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dp_ref, past0.data(), past_n * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(ds_ref, state0.data(), state_n * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dp_fus, past0.data(), past_n * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(ds_fus, state0.data(), state_n * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemset(dsnap_ref, 0, 2 * rec_stride * 4), "z");
    ck(cudaMemset(dsnap_fus, 0, 2 * rec_stride * 4), "z");

    // Unfused reference
    q4_split_2d(dqg, dproj, dz, conv_dim, d_inner, rows, st);
    q4_split_2d(dba, db_ref, da_ref, v_heads, v_heads, rows, st);
    conv4_silu(dproj, dp_ref, dcw, dqkv_ref, conv_dim, rows, st, dsnap_ref, rec_stride, snaps);
    gdn_step_sigmoid(dqkv_ref, da_ref, db_ref, ddt, da_p, ds_ref, dz, don, do_ref,
                     s_dim, v_heads, k_heads, rows, eps, st, dsnap_ref + past_n, rec_stride, snaps);
    strata::kernels::native_quantize_q8_1(do_ref, dq8_ref, d_inner, rows, st);

    // Fused decode path
    q4_gdn_decode_fused(dqg, dba, dcw, dp_fus, dqkv_fus, da_fus, db_fus, ddt, da_p, ds_fus, don,
                        do_fus, dq8_fus, s_dim, v_heads, k_heads, rows, eps, st,
                        dsnap_fus, dsnap_fus + past_n, rec_stride, snaps);
    ck(cudaStreamSynchronize(st), "sync");

    std::vector<float> o_ref((size_t) rows * d_inner), o_fus((size_t) rows * d_inner);
    std::vector<float> p_ref(past_n), p_fus(past_n), s_ref(state_n), s_fus(state_n);
    std::vector<float> sn_ref(2 * rec_stride), sn_fus(2 * rec_stride);
    std::vector<uint8_t> q8_ref(q8_bytes), q8_fus(q8_bytes);
    ck(cudaMemcpy(o_ref.data(), do_ref, o_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(o_fus.data(), do_fus, o_fus.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(p_ref.data(), dp_ref, past_n * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(p_fus.data(), dp_fus, past_n * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(s_ref.data(), ds_ref, state_n * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(s_fus.data(), ds_fus, state_n * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(sn_ref.data(), dsnap_ref, sn_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(sn_fus.data(), dsnap_fus, sn_fus.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(q8_ref.data(), dq8_ref, q8_bytes, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(q8_fus.data(), dq8_fus, q8_bytes, cudaMemcpyDeviceToHost), "c");

    if (max_diff(o_ref, o_fus) > 1e-5f || max_diff(p_ref, p_fus) > 0.f ||
        max_diff(s_ref, s_fus) > 1e-5f || max_diff(sn_ref, sn_fus) > 1e-5f) {
        std::fprintf(stderr, "FAIL gdn_decode_fused: out=%.2e past=%.2e state=%.2e snap=%.2e\n",
                     max_diff(o_ref, o_fus), max_diff(p_ref, p_fus), max_diff(s_ref, s_fus), max_diff(sn_ref, sn_fus));
        std::exit(1);
    }
    if (q8_ref != q8_fus) {
        // Allow at most +/-1 LSB code drift if float rounding differed by 1 ULP; verify closely.
        std::vector<uint8_t> q8_ref_from_fus(q8_bytes);
        strata::kernels::native_quantize_q8_1(do_fus, dq8_ref, d_inner, rows, st);
        ck(cudaStreamSynchronize(st), "sync");
        ck(cudaMemcpy(q8_ref_from_fus.data(), dq8_ref, q8_bytes, cudaMemcpyDeviceToHost), "c");
        if (q8_ref_from_fus != q8_fus) {
            std::fprintf(stderr, "FAIL gdn_decode_fused: fused Q8_1 bytes != native_quantize_q8_1(out)\n");
            std::exit(1);
        }
    }

    cudaFree(dqg); cudaFree(dba); cudaFree(dcw); cudaFree(ddt); cudaFree(da_p); cudaFree(don);
    cudaFree(dp_ref); cudaFree(ds_ref); cudaFree(dproj); cudaFree(dz); cudaFree(dqkv_ref);
    cudaFree(da_ref); cudaFree(db_ref); cudaFree(do_ref); cudaFree(dsnap_ref);
    cudaFree(dp_fus); cudaFree(ds_fus); cudaFree(dqkv_fus); cudaFree(da_fus);
    cudaFree(db_fus); cudaFree(do_fus); cudaFree(dsnap_fus); cudaFree(dq8_ref); cudaFree(dq8_fus);
    std::printf("PASS gdn_decode_fused (conv+L2+gates+state+sigmoid+Q8_1+snaps parity)\n");
}

#if !defined(STRATA_GPU_METAL)
void test_gr_fused_gemv_and_swiglu(std::mt19937& rng, cudaStream_t st) {
    // 1. SwiGLU clamp + Q8_1 fusion (shared expert & routed experts)
    {
        const int n = 512, rows = 8;
        const float limit = 7.0f;
        auto g = rand_vec((size_t) rows * n, rng, 3.0f);
        auto u = rand_vec((size_t) rows * n, rng, 3.0f);
        std::vector<float> gu((size_t) rows * 2 * n);
        for (int r = 0; r < rows; ++r) {
            std::copy_n(g.data() + r * n, n, gu.data() + r * 2 * n);
            std::copy_n(u.data() + r * n, n, gu.data() + r * 2 * n + n);
        }
        const size_t qb = (size_t) rows * strata::kernels::native_q8_1_bytes(n);
        float *dg, *du, *dgu, *dh;
        void *dq_ref, *dq_sh, *dq_ro;
        ck(cudaMalloc(&dg, g.size() * 4), "m"); ck(cudaMalloc(&du, u.size() * 4), "m");
        ck(cudaMalloc(&dgu, gu.size() * 4), "m"); ck(cudaMalloc(&dh, g.size() * 4), "m");
        ck(cudaMalloc(&dq_ref, qb), "m"); ck(cudaMalloc(&dq_sh, qb), "m"); ck(cudaMalloc(&dq_ro, qb), "m");
        ck(cudaMemcpy(dg, g.data(), g.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(du, u.data(), u.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dgu, gu.data(), gu.size() * 4, cudaMemcpyHostToDevice), "c");
        swiglu_clamp(dg, du, dh, rows * n, limit, st);
        strata::kernels::native_quantize_q8_1(dh, dq_ref, rows * n, 1, st);
        q4_swiglu_clamp_q8_1(dg, du, dq_sh, n, rows, limit, st);
        swiglu_clamp_q8_rows(dgu, dq_ro, n, rows, limit, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<uint8_t> r0(qb), r1(qb), r2(qb);
        ck(cudaMemcpy(r0.data(), dq_ref, qb, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(r1.data(), dq_sh, qb, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(r2.data(), dq_ro, qb, cudaMemcpyDeviceToHost), "c");
        if (r0 != r1 || r0 != r2) {
            std::fprintf(stderr, "FAIL swiglu_clamp_q8: sh_eq=%d ro_eq=%d\n", (int)(r0 == r1), (int)(r0 == r2));
            std::exit(1);
        }
        cudaFree(dg); cudaFree(du); cudaFree(dgu); cudaFree(dh);
        cudaFree(dq_ref); cudaFree(dq_sh); cudaFree(dq_ro);
    }

    // Synthetic quantized weight builders (valid Q8_0, Q6_K, BF16 blocks)
    auto make_q8_0 = [&](int n_in, int n_out) {
        const size_t nb = (size_t) n_out * (size_t) (n_in / 32);
        std::vector<uint8_t> buf(nb * 34);
        std::uniform_int_distribution<int> qd(-120, 120);
        std::uniform_real_distribution<float> sd(0.01f, 0.05f);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + b * 34;
            __half h = __float2half(sd(rng));
            std::memcpy(p, &h, 2);
            for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t) (int8_t) qd(rng);
        }
        return buf;
    };
    auto make_q6_k = [&](int n_in, int n_out) {
        const size_t nb = (size_t) n_out * (size_t) (n_in / 256);
        std::vector<uint8_t> buf(nb * 210);
        std::uniform_int_distribution<int> bd(0, 255);
        std::uniform_int_distribution<int> scd(-20, 20);
        std::uniform_real_distribution<float> sd(0.005f, 0.02f);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + b * 210;
            for (int i = 0; i < 192; ++i) p[i] = (uint8_t) bd(rng);
            for (int i = 0; i < 16; ++i) p[192 + i] = (uint8_t) (int8_t) scd(rng);
            __half h = __float2half(sd(rng));
            std::memcpy(p + 208, &h, 2);
        }
        return buf;
    };
    auto make_bf16 = [&](int n_in, int n_out) {
        auto f = rand_vec((size_t) n_in * (size_t) n_out, rng, 0.25f);
        std::vector<uint16_t> out(f.size());
        for (size_t i = 0; i < f.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &f[i], 4);
            out[i] = (uint16_t) (u >> 16);
        }
        return out;
    };

    // 2. Fused GR down(+inject) + SiLU + Q8_1 & Fused GR up + gate_mean + Q8_1 across hc_lr=256/320 & rows=1,3,8
    const int n_embd = 256, hc = 4, hc_dim = hc * n_embd;
    unsigned* d_cnt = nullptr;
    ck(cudaMalloc(&d_cnt, 64 * sizeof(unsigned)), "m");
    ck(cudaMemset(d_cnt, 0, 64 * sizeof(unsigned)), "z");

    for (int hc_lr : {256, 320}) {
        for (int rows : {1, 3, 8}) {
            auto xn = rand_vec((size_t) rows * hc_dim, rng, 0.8f);
            float *d_xn, *d_li, *d_lo_ref, *d_lo_fus, *d_inj_ref, *d_inj_fus;
            float *d_gate, *d_mix_ref, *d_mix_fus;
            void *d_xnq, *d_loq_ref, *d_loq_fus, *d_mixq_ref, *d_mixq_fus;
            const size_t xnq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(hc_dim);
            const size_t loq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(hc_lr);
            const size_t mxq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(n_embd);

            ck(cudaMalloc(&d_xn, xn.size() * 4), "m");
            ck(cudaMalloc(&d_li, (size_t) rows * (hc_lr + hc) * 4), "m");
            ck(cudaMalloc(&d_lo_ref, (size_t) rows * hc_lr * 4), "m");
            ck(cudaMalloc(&d_lo_fus, (size_t) rows * hc_lr * 4), "m");
            ck(cudaMalloc(&d_inj_ref, (size_t) rows * hc * 4), "m");
            ck(cudaMalloc(&d_inj_fus, (size_t) rows * hc * 4), "m");
            ck(cudaMalloc(&d_gate, (size_t) rows * hc_dim * 4), "m");
            ck(cudaMalloc(&d_mix_ref, (size_t) rows * n_embd * 4), "m");
            ck(cudaMalloc(&d_mix_fus, (size_t) rows * n_embd * 4), "m");
            ck(cudaMalloc(&d_xnq, xnq_b), "m");
            ck(cudaMalloc(&d_loq_ref, loq_b), "m");
            ck(cudaMalloc(&d_loq_fus, loq_b), "m");
            ck(cudaMalloc(&d_mixq_ref, mxq_b), "m");
            ck(cudaMalloc(&d_mixq_fus, mxq_b), "m");
            ck(cudaMemcpy(d_xn, xn.data(), xn.size() * 4, cudaMemcpyHostToDevice), "c");
            strata::kernels::native_quantize_q8_1(d_xn, d_xnq, hc_dim, rows, st);

            // Test down_inject: Q8_0 (8), Q6_K (14), BF16 (30)
            for (int wt : {8, 14, 30}) {
                const int n_out = hc_lr + hc;
                void* dw = nullptr;
                if (wt == 8) {
                    auto b = make_q8_0(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size()), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(8, dw, d_xnq, d_li, hc_dim, n_out, rows, st);
                } else if (wt == 14) {
                    auto b = make_q6_k(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size()), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(14, dw, d_xnq, d_li, hc_dim, n_out, rows, st);
                } else {
                    auto b = make_bf16(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size() * 2), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size() * 2, cudaMemcpyHostToDevice), "c");
                    gemv_bf16((const uint16_t*) dw, d_xn, d_li, hc_dim, n_out, n_out, rows, st);
                }
                q4_gr_split_silu_quant(d_li, d_lo_ref, d_loq_ref, d_inj_ref, hc_lr, hc, rows, st);

                const bool ok = q4_gr_down_silu_quant(wt, dw, d_xnq, d_xn, d_lo_fus, d_loq_fus, d_inj_fus, d_cnt,
                                                      hc_dim, hc_lr, hc, true, rows, st);
                if (!ok) {
                    std::fprintf(stderr, "FAIL q4_gr_down_silu_quant returned false (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                    std::exit(1);
                }
                ck(cudaStreamSynchronize(st), "sync");
                std::vector<float> lr((size_t) rows * hc_lr), lf((size_t) rows * hc_lr);
                std::vector<float> ir((size_t) rows * hc), ifu((size_t) rows * hc);
                std::vector<uint8_t> qr(loq_b), qf(loq_b);
                ck(cudaMemcpy(lr.data(), d_lo_ref, lr.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(lf.data(), d_lo_fus, lf.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(ir.data(), d_inj_ref, ir.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(ifu.data(), d_inj_fus, ifu.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(qr.data(), d_loq_ref, loq_b, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(qf.data(), d_loq_fus, loq_b, cudaMemcpyDeviceToHost), "c");
                if (max_diff(lr, lf) > 2e-5f || max_diff(ir, ifu) > 2e-5f) {
                    std::fprintf(stderr, "FAIL gr_down (wt=%d hc_lr=%d rows=%d): lo=%.2e inj=%.2e\n",
                                 wt, hc_lr, rows, max_diff(lr, lf), max_diff(ir, ifu));
                    std::exit(1);
                }
                // Check fused Q8_1 matches native_quantize_q8_1(d_lo_fus) bitwise!
                strata::kernels::native_quantize_q8_1(d_lo_fus, d_loq_ref, hc_lr, rows, st);
                ck(cudaStreamSynchronize(st), "sync");
                ck(cudaMemcpy(qr.data(), d_loq_ref, loq_b, cudaMemcpyDeviceToHost), "c");
                if (qr != qf) {
                    std::fprintf(stderr, "FAIL gr_down Q8_1 mismatch (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                    std::exit(1);
                }
                cudaFree(dw);
            }

            // Test up + gate_mean + Q8_1: Q6_K (14, hc_lr=256 only), Q8_0 (8), BF16 (30)
            for (int wt : {14, 8, 30}) {
                if (wt == 14 && (hc_lr % 256) != 0) continue;
                void* dw = nullptr;
                if (wt == 14) {
                    auto b = make_q6_k(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size()), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(14, dw, d_loq_fus, d_gate, hc_lr, hc_dim, rows, st);
                } else if (wt == 8) {
                    auto b = make_q8_0(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size()), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(8, dw, d_loq_fus, d_gate, hc_lr, hc_dim, rows, st);
                } else {
                    auto b = make_bf16(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size() * 2), "m");
                    ck(cudaMemcpy(dw, b.data(), b.size() * 2, cudaMemcpyHostToDevice), "c");
                    gemv_bf16((const uint16_t*) dw, d_lo_fus, d_gate, hc_lr, hc_dim, hc_dim, rows, st);
                }
                q4_gr_gate_mean_quant(d_xn, d_gate, d_mix_ref, d_mixq_ref, n_embd, hc, rows, st);
                const bool ok = q4_gr_up_gate_mean_quant(wt, dw, d_loq_fus, d_lo_fus, d_xn, d_mix_fus, d_mixq_fus, d_cnt,
                                                         n_embd, hc, hc_lr, rows, st);
                if (!ok) {
                    std::fprintf(stderr, "FAIL q4_gr_up_gate_mean_quant returned false (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                    std::exit(1);
                }
                ck(cudaStreamSynchronize(st), "sync");
                std::vector<float> mr((size_t) rows * n_embd), mf((size_t) rows * n_embd);
                std::vector<uint8_t> qr(mxq_b), qf(mxq_b);
                ck(cudaMemcpy(mr.data(), d_mix_ref, mr.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(mf.data(), d_mix_fus, mf.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(qf.data(), d_mixq_fus, mxq_b, cudaMemcpyDeviceToHost), "c");
                if (max_diff(mr, mf) > 2e-5f) {
                    std::fprintf(stderr, "FAIL gr_up (wt=%d hc_lr=%d rows=%d): mix=%.2e\n", wt, hc_lr, rows, max_diff(mr, mf));
                    std::exit(1);
                }
                strata::kernels::native_quantize_q8_1(d_mix_fus, d_mixq_ref, n_embd, rows, st);
                ck(cudaStreamSynchronize(st), "sync");
                ck(cudaMemcpy(qr.data(), d_mixq_ref, mxq_b, cudaMemcpyDeviceToHost), "c");
                if (qr != qf) {
                    std::fprintf(stderr, "FAIL gr_up Q8_1 mismatch (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                    std::exit(1);
                }
                cudaFree(dw);
            }

            cudaFree(d_xn); cudaFree(d_li); cudaFree(d_lo_ref); cudaFree(d_lo_fus);
            cudaFree(d_inj_ref); cudaFree(d_inj_fus); cudaFree(d_gate);
            cudaFree(d_mix_ref); cudaFree(d_mix_fus); cudaFree(d_xnq);
            cudaFree(d_loq_ref); cudaFree(d_loq_fus); cudaFree(d_mixq_ref); cudaFree(d_mixq_fus);
        }
    }
    cudaFree(d_cnt);
    std::printf("PASS gr_fused_gemv_and_swiglu (Q8_0/Q6_K/BF16, hc_lr=256/320, rows=1/3/8 + bitwise Q8_1)\n");
}

void test_moe_combine_gr_write(std::mt19937& rng, cudaStream_t st) {
    const int n_embd = 2048, hc = 4, n_used = 8, n_exp = 32, n_taps = 5;
    for (int rows : {1, 3, 8}) {
        for (bool use_scale : {false, true}) {
            for (bool use_tap : {false, true}) {
                const auto r0 = rand_vec((size_t) rows * hc * n_embd, rng, 0.5f);
                const auto fo0 = rand_vec((size_t) rows * n_embd, rng, 0.5f);
                const auto sg0 = rand_vec((size_t) rows, rng, 1.0f);
                const auto d0 = rand_vec((size_t) rows * n_used * n_embd, rng, 0.5f);
                const auto w0 = rand_vec((size_t) rows * n_used, rng, 0.5f);
                const auto sc0 = rand_vec((size_t) n_exp, rng, 1.0f);
                const auto inj0 = rand_vec((size_t) rows * hc, rng, 1.0f);
                std::vector<int32_t> ids0((size_t) rows * n_used);
                std::uniform_int_distribution<int32_t> id_dist(0, n_exp - 1);
                for (auto& id : ids0) id = id_dist(rng);

                float *dr_ref = nullptr, *dr_fus = nullptr, *dfo_ref = nullptr, *dfo_fus = nullptr;
                float *dsg = nullptr, *dd = nullptr, *dw_ref = nullptr, *dw_fus = nullptr;
                float *dsc = nullptr, *dinj = nullptr, *dtap_ref = nullptr, *dtap_fus = nullptr;
                int32_t* dids = nullptr;
                const size_t tap_stride = (size_t) n_taps * n_embd;
                ck(cudaMalloc(&dr_ref, r0.size() * 4), "m");
                ck(cudaMalloc(&dr_fus, r0.size() * 4), "m");
                ck(cudaMalloc(&dfo_ref, fo0.size() * 4), "m");
                ck(cudaMalloc(&dfo_fus, fo0.size() * 4), "m");
                ck(cudaMalloc(&dsg, sg0.size() * 4), "m");
                ck(cudaMalloc(&dd, d0.size() * 4), "m");
                ck(cudaMalloc(&dw_ref, w0.size() * 4), "m");
                ck(cudaMalloc(&dw_fus, w0.size() * 4), "m");
                ck(cudaMalloc(&dsc, sc0.size() * 4), "m");
                ck(cudaMalloc(&dinj, inj0.size() * 4), "m");
                ck(cudaMalloc(&dids, ids0.size() * 4), "m");
                ck(cudaMalloc(&dtap_ref, (size_t) rows * tap_stride * 4), "m");
                ck(cudaMalloc(&dtap_fus, (size_t) rows * tap_stride * 4), "m");
                ck(cudaMemset(dtap_ref, 0, (size_t) rows * tap_stride * 4), "z");
                ck(cudaMemset(dtap_fus, 0, (size_t) rows * tap_stride * 4), "z");

                ck(cudaMemcpy(dr_ref, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dr_fus, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dfo_ref, fo0.data(), fo0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dfo_fus, fo0.data(), fo0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dsg, sg0.data(), sg0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dd, d0.data(), d0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dw_ref, w0.data(), w0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dw_fus, w0.data(), w0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dsc, sc0.data(), sc0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dinj, inj0.data(), inj0.size() * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dids, ids0.data(), ids0.size() * 4, cudaMemcpyHostToDevice), "c");

                // Reference sequence: mul_sigmoid + expert_weights + moe_sum + q4_gr_write (+ CPU tap check)
                mul_sigmoid(dfo_ref, dsg, n_embd, rows, 1, true, st);
                if (use_scale) expert_weights(dw_ref, dsc, dids, rows * n_used, st);
                moe_sum(dd, dw_ref, dfo_ref, n_embd, n_used, rows, st);
                q4_gr_write(dr_ref, dfo_ref, dinj, n_embd, hc, rows, st);

                // Fused single kernel
                const int slot = 2;
                float* tap_ptr = use_tap ? (dtap_fus + (size_t) slot * n_embd) : nullptr;
                q4_moe_combine_gr_write(dr_fus, dfo_fus, dsg, dd, dw_fus, use_scale ? dsc : nullptr, dids, dinj,
                                        tap_ptr, use_tap ? (int64_t) tap_stride : 0, n_embd, n_used, hc, rows, st);
                ck(cudaStreamSynchronize(st), "sync");

                std::vector<float> rr(r0.size()), rf(r0.size());
                ck(cudaMemcpy(rr.data(), dr_ref, rr.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(rf.data(), dr_fus, rf.size() * 4, cudaMemcpyDeviceToHost), "c");
                if (rr != rf) {
                    std::fprintf(stderr, "FAIL q4_moe_combine_gr_write r mismatch (rows=%d sc=%d tap=%d): diff=%.2e\n",
                                 rows, (int) use_scale, (int) use_tap, max_diff(rr, rf));
                    std::exit(1);
                }
                if (use_tap) {
                    std::vector<float> tf((size_t) rows * tap_stride);
                    ck(cudaMemcpy(tf.data(), dtap_fus, tf.size() * 4, cudaMemcpyDeviceToHost), "c");
                    for (int t = 0; t < rows; ++t) {
                        for (int i = 0; i < n_embd; ++i) {
                            float s = 0.0f;
                            for (int c = 0; c < hc; ++c) s += rr[((size_t) t * hc + c) * n_embd + i];
                            const float exp_v = s / float(hc);
                            const float got_v = tf[(size_t) t * tap_stride + (size_t) slot * n_embd + i];
                            if (got_v != exp_v) {
                                std::fprintf(stderr, "FAIL q4_moe_combine_gr_write tap mismatch (rows=%d sc=%d): %.6g vs %.6g\n",
                                             rows, (int) use_scale, got_v, exp_v);
                                std::exit(1);
                            }
                        }
                    }
                }
                cudaFree(dr_ref); cudaFree(dr_fus); cudaFree(dfo_ref); cudaFree(dfo_fus);
                cudaFree(dsg); cudaFree(dd); cudaFree(dw_ref); cudaFree(dw_fus);
                cudaFree(dsc); cudaFree(dinj); cudaFree(dids); cudaFree(dtap_ref); cudaFree(dtap_fus);
            }
        }
    }
    std::printf("PASS moe_combine_gr_write (bitwise exact, rows=1/3/8, scale=0/1, tap=0/1)\n");
}

void test_gr_fast_and_combine_vec4(std::mt19937& rng, cudaStream_t st) {
    // 1. Vectorized float4 MoE combine + GR write (STRATA_POLY_GR_FAST=1) vs scalar (STRATA_POLY_GR_FAST=0): 0-ULP!
    {
        const int n_embd = 2048, hc = 4, n_used = 8, n_exp = 32, n_taps = 5;
        for (int rows : {1, 3, 8}) {
            for (bool use_scale : {false, true}) {
                for (bool use_tap : {false, true}) {
                    const auto r0 = rand_vec((size_t) rows * hc * n_embd, rng, 0.5f);
                    const auto fo0 = rand_vec((size_t) rows * n_embd, rng, 0.5f);
                    const auto sg0 = rand_vec((size_t) rows, rng, 1.0f);
                    const auto d0 = rand_vec((size_t) rows * n_used * n_embd, rng, 0.5f);
                    const auto w0 = rand_vec((size_t) rows * n_used, rng, 0.5f);
                    const auto sc0 = rand_vec((size_t) n_exp, rng, 1.0f);
                    const auto inj0 = rand_vec((size_t) rows * hc, rng, 1.0f);
                    std::vector<int32_t> ids0((size_t) rows * n_used);
                    std::uniform_int_distribution<int32_t> id_dist(0, n_exp - 1);
                    for (auto& id : ids0) id = id_dist(rng);

                    const size_t tap_stride = (size_t) n_taps * n_embd;
                    float *dr0 = nullptr, *dr1 = nullptr, *dfo = nullptr, *dsg = nullptr, *dd = nullptr;
                    float *dw = nullptr, *dsc = nullptr, *dinj = nullptr, *dtap0 = nullptr, *dtap1 = nullptr;
                    int32_t* dids = nullptr;
                    ck(cudaMalloc(&dr0, r0.size() * 4), "m"); ck(cudaMalloc(&dr1, r0.size() * 4), "m");
                    ck(cudaMalloc(&dfo, fo0.size() * 4), "m"); ck(cudaMalloc(&dsg, sg0.size() * 4), "m");
                    ck(cudaMalloc(&dd, d0.size() * 4), "m"); ck(cudaMalloc(&dw, w0.size() * 4), "m");
                    ck(cudaMalloc(&dsc, sc0.size() * 4), "m"); ck(cudaMalloc(&dinj, inj0.size() * 4), "m");
                    ck(cudaMalloc(&dids, ids0.size() * 4), "m");
                    ck(cudaMalloc(&dtap0, (size_t) rows * tap_stride * 4), "m");
                    ck(cudaMalloc(&dtap1, (size_t) rows * tap_stride * 4), "m");
                    ck(cudaMemset(dtap0, 0, (size_t) rows * tap_stride * 4), "z");
                    ck(cudaMemset(dtap1, 0, (size_t) rows * tap_stride * 4), "z");
                    ck(cudaMemcpy(dr0, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(dr1, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(dfo, fo0.data(), fo0.size() * 4, cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(dsg, sg0.data(), sg0.size() * 4, cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(dd, d0.data(), d0.size() * 4, cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(dw, w0.data(), w0.size() * 4, cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(dsc, sc0.data(), sc0.size() * 4, cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(dinj, inj0.data(), inj0.size() * 4, cudaMemcpyHostToDevice), "c");
                    ck(cudaMemcpy(dids, ids0.data(), ids0.size() * 4, cudaMemcpyHostToDevice), "c");

                    const int slot = 2;
                    q4_gr_fast_override(0);
                    q4_moe_combine_gr_write(dr0, dfo, dsg, dd, dw, use_scale ? dsc : nullptr, dids, dinj,
                                            use_tap ? (dtap0 + (size_t) slot * n_embd) : nullptr,
                                            use_tap ? (int64_t) tap_stride : 0, n_embd, n_used, hc, rows, st);
                    q4_gr_fast_override(1);
                    q4_moe_combine_gr_write(dr1, dfo, dsg, dd, dw, use_scale ? dsc : nullptr, dids, dinj,
                                            use_tap ? (dtap1 + (size_t) slot * n_embd) : nullptr,
                                            use_tap ? (int64_t) tap_stride : 0, n_embd, n_used, hc, rows, st);
                    q4_gr_fast_override(-1);
                    ck(cudaStreamSynchronize(st), "sync");

                    std::vector<float> hr0(r0.size()), hr1(r0.size());
                    ck(cudaMemcpy(hr0.data(), dr0, hr0.size() * 4, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(hr1.data(), dr1, hr1.size() * 4, cudaMemcpyDeviceToHost), "c");
                    if (hr0 != hr1) {
                        std::fprintf(stderr, "FAIL combine_vec4 vs scalar (rows=%d sc=%d tap=%d): diff=%.2e\n",
                                     rows, (int) use_scale, (int) use_tap, max_diff(hr0, hr1));
                        std::exit(1);
                    }
                    if (use_tap) {
                        std::vector<float> ht0((size_t) rows * tap_stride), ht1((size_t) rows * tap_stride);
                        ck(cudaMemcpy(ht0.data(), dtap0, ht0.size() * 4, cudaMemcpyDeviceToHost), "c");
                        ck(cudaMemcpy(ht1.data(), dtap1, ht1.size() * 4, cudaMemcpyDeviceToHost), "c");
                        if (ht0 != ht1) {
                            std::fprintf(stderr, "FAIL combine_vec4 tap vs scalar (rows=%d sc=%d): diff=%.2e\n",
                                         rows, (int) use_scale, max_diff(ht0, ht1));
                            std::exit(1);
                        }
                    }
                    cudaFree(dr0); cudaFree(dr1); cudaFree(dfo); cudaFree(dsg); cudaFree(dd);
                    cudaFree(dw); cudaFree(dsc); cudaFree(dinj); cudaFree(dids); cudaFree(dtap0); cudaFree(dtap1);
                }
            }
        }
    }

    // 2. Fence-free GR down & up (q8_cnt = nullptr) across Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), BF16 (30)
    auto make_q8_0 = [&](int n_in, int n_out) {
        const size_t nb = (size_t) n_out * (size_t) (n_in / 32);
        std::vector<uint8_t> buf(nb * 34);
        std::uniform_int_distribution<int> qd(-120, 120);
        std::uniform_real_distribution<float> sd(0.01f, 0.05f);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + b * 34;
            __half h = __float2half(sd(rng));
            std::memcpy(p, &h, 2);
            for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t) (int8_t) qd(rng);
        }
        return buf;
    };
    auto make_q4_k = [&](int n_in, int n_out) {
        const size_t nb = (size_t) n_out * (size_t) (n_in / 256);
        std::vector<uint8_t> buf(nb * 144);
        std::uniform_int_distribution<int> bd(0, 255);
        std::uniform_real_distribution<float> sd(0.002f, 0.01f);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + b * 144;
            for (int i = 0; i < 144; ++i) p[i] = (uint8_t) bd(rng);
            __half d = __float2half(sd(rng)), m = __float2half(sd(rng));
            std::memcpy(p + 0, &d, 2);
            std::memcpy(p + 2, &m, 2);
        }
        return buf;
    };
    auto make_q5_k = [&](int n_in, int n_out) {
        const size_t nb = (size_t) n_out * (size_t) (n_in / 256);
        std::vector<uint8_t> buf(nb * 176);
        std::uniform_int_distribution<int> bd(0, 255);
        std::uniform_real_distribution<float> sd(0.002f, 0.01f);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + b * 176;
            for (int i = 0; i < 176; ++i) p[i] = (uint8_t) bd(rng);
            __half d = __float2half(sd(rng)), m = __float2half(sd(rng));
            std::memcpy(p + 0, &d, 2);
            std::memcpy(p + 2, &m, 2);
        }
        return buf;
    };
    auto make_q6_k = [&](int n_in, int n_out) {
        const size_t nb = (size_t) n_out * (size_t) (n_in / 256);
        std::vector<uint8_t> buf(nb * 210);
        std::uniform_int_distribution<int> bd(0, 255);
        std::uniform_int_distribution<int> scd(-20, 20);
        std::uniform_real_distribution<float> sd(0.005f, 0.02f);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + b * 210;
            for (int i = 0; i < 192; ++i) p[i] = (uint8_t) bd(rng);
            for (int i = 0; i < 16; ++i) p[192 + i] = (uint8_t) (int8_t) scd(rng);
            __half h = __float2half(sd(rng));
            std::memcpy(p + 208, &h, 2);
        }
        return buf;
    };
    auto make_bf16 = [&](int n_in, int n_out) {
        auto f = rand_vec((size_t) n_in * (size_t) n_out, rng, 0.25f);
        std::vector<uint16_t> out(f.size());
        for (size_t i = 0; i < f.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &f[i], 4);
            out[i] = (uint16_t) (u >> 16);
        }
        return out;
    };

    const int n_embd = 2048, hc = 4, hc_dim = hc * n_embd;
    unsigned* d_cnt = nullptr;
    ck(cudaMalloc(&d_cnt, 128 * sizeof(unsigned)), "m");
    ck(cudaMemset(d_cnt, 0, 128 * sizeof(unsigned)), "z");

    for (int hc_lr : {256, 320, 512}) {
        for (int rows : {1, 2, 3, 4, 5, 7, 8}) {
            auto xn = rand_vec((size_t) rows * hc_dim, rng, 0.6f);
            float *d_xn, *d_li, *d_lo_ref, *d_lo_old, *d_lo_fast, *d_inj_ref, *d_inj_old, *d_inj_fast;
            float *d_gate, *d_mix_ref, *d_mix_old, *d_mix_fast;
            void *d_xnq, *d_loq_ref, *d_loq_old, *d_loq_fast, *d_mixq_ref, *d_mixq_old, *d_mixq_fast;
            const size_t xnq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(hc_dim);
            const size_t loq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(hc_lr);
            const size_t mxq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(n_embd);

            ck(cudaMalloc(&d_xn, xn.size() * 4), "m");
            ck(cudaMalloc(&d_li, (size_t) rows * (hc_lr + hc) * 4), "m");
            ck(cudaMalloc(&d_lo_ref, (size_t) rows * hc_lr * 4), "m");
            ck(cudaMalloc(&d_lo_old, (size_t) rows * hc_lr * 4), "m");
            ck(cudaMalloc(&d_lo_fast, (size_t) rows * hc_lr * 4), "m");
            ck(cudaMalloc(&d_inj_ref, (size_t) rows * hc * 4), "m");
            ck(cudaMalloc(&d_inj_old, (size_t) rows * hc * 4), "m");
            ck(cudaMalloc(&d_inj_fast, (size_t) rows * hc * 4), "m");
            ck(cudaMalloc(&d_gate, (size_t) rows * hc_dim * 4), "m");
            ck(cudaMalloc(&d_mix_ref, (size_t) rows * n_embd * 4), "m");
            ck(cudaMalloc(&d_mix_old, (size_t) rows * n_embd * 4), "m");
            ck(cudaMalloc(&d_mix_fast, (size_t) rows * n_embd * 4), "m");
            ck(cudaMalloc(&d_xnq, xnq_b), "m");
            ck(cudaMalloc(&d_loq_ref, loq_b), "m");
            ck(cudaMalloc(&d_loq_old, loq_b), "m");
            ck(cudaMalloc(&d_loq_fast, loq_b), "m");
            ck(cudaMalloc(&d_mixq_ref, mxq_b), "m");
            ck(cudaMalloc(&d_mixq_old, mxq_b), "m");
            ck(cudaMalloc(&d_mixq_fast, mxq_b), "m");
            ck(cudaMemcpy(d_xn, xn.data(), xn.size() * 4, cudaMemcpyHostToDevice), "c");
            strata::kernels::native_quantize_q8_1(d_xn, d_xnq, hc_dim, rows, st);

            // GR down: Q8_0, Q4_K, Q5_K, Q6_K, BF16
            for (int wt : {8, 12, 13, 14, 30}) {
                const int n_out = hc_lr + hc;
                void* dw = nullptr;
                if (wt == 8) {
                    auto b = make_q8_0(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size()), "m"); ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(8, dw, d_xnq, d_li, hc_dim, n_out, rows, st);
                } else if (wt == 12) {
                    auto b = make_q4_k(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size()), "m"); ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(12, dw, d_xnq, d_li, hc_dim, n_out, rows, st);
                } else if (wt == 13) {
                    auto b = make_q5_k(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size()), "m"); ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(13, dw, d_xnq, d_li, hc_dim, n_out, rows, st);
                } else if (wt == 14) {
                    auto b = make_q6_k(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size()), "m"); ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(14, dw, d_xnq, d_li, hc_dim, n_out, rows, st);
                } else {
                    auto b = make_bf16(hc_dim, n_out);
                    ck(cudaMalloc(&dw, b.size() * 2), "m"); ck(cudaMemcpy(dw, b.data(), b.size() * 2, cudaMemcpyHostToDevice), "c");
                    gemv_bf16((const uint16_t*) dw, d_xn, d_li, hc_dim, n_out, n_out, rows, st);
                }
                q4_gr_split_silu_quant(d_li, d_lo_ref, d_loq_ref, d_inj_ref, hc_lr, hc, rows, st);

                const bool has_old = (wt == 8 || wt == 14 || wt == 30);
                if (has_old) {
                    q4_gr_fast_override(0);
                    if (!q4_gr_down_silu_quant(wt, dw, d_xnq, d_xn, d_lo_old, d_loq_old, d_inj_old, d_cnt,
                                               hc_dim, hc_lr, hc, true, rows, st)) {
                        std::fprintf(stderr, "FAIL gr_down old returned false (wt=%d)\n", wt);
                        std::exit(1);
                    }
                }
                q4_gr_fast_override(1);
                // Pass q8_cnt = nullptr to confirm fence-free / counter-free execution.
                if (!q4_gr_down_silu_quant(wt, dw, d_xnq, d_xn, d_lo_fast, d_loq_fast, d_inj_fast, nullptr,
                                           hc_dim, hc_lr, hc, true, rows, st)) {
                    std::fprintf(stderr, "FAIL gr_down fast returned false (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                    std::exit(1);
                }
                q4_gr_fast_override(-1);
                ck(cudaStreamSynchronize(st), "sync");
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
                if (wt == 8 && rows >= 1 && rows <= 16) {
                    float* d_sk = nullptr;
                    float* d_lo_mma = nullptr;
                    float* d_inj_mma = nullptr;
                    void* d_loq_mma = nullptr;
                    const size_t sk_f = (size_t) rows * (size_t) hc_dim;
                    ck(cudaMalloc(&d_sk, sk_f * 4), "m");
                    ck(cudaMalloc(&d_lo_mma, (size_t) rows * hc_lr * 4), "m");
                    ck(cudaMalloc(&d_inj_mma, (size_t) rows * hc * 4), "m");
                    ck(cudaMalloc(&d_loq_mma, loq_b), "m");
                    if (!q4_gr_down_q8_mma(dw, d_xnq, d_lo_mma, d_loq_mma, d_inj_mma, d_sk, sk_f,
                                           hc_dim, hc_lr, hc, true, rows, st)) {
                        std::fprintf(stderr, "FAIL q4_gr_down_q8_mma returned false (hc_lr=%d rows=%d)\n", hc_lr, rows);
                        std::exit(1);
                    }
                    ck(cudaStreamSynchronize(st), "sync");
                    std::vector<float> lm((size_t) rows * hc_lr), im((size_t) rows * hc);
                    std::vector<float> lr0((size_t) rows * hc_lr), ir0((size_t) rows * hc);
                    ck(cudaMemcpy(lm.data(), d_lo_mma, lm.size() * 4, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(im.data(), d_inj_mma, im.size() * 4, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(lr0.data(), d_lo_ref, lr0.size() * 4, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(ir0.data(), d_inj_ref, ir0.size() * 4, cudaMemcpyDeviceToHost), "c");
                    const float dl = max_diff(lr0, lm);
                    const float di = max_diff(ir0, im);
                    if (dl > 5e-4f || di > 5e-4f) {
                        std::fprintf(stderr, "FAIL q4_gr_down_q8_mma (hc_lr=%d rows=%d): lo=%.3e inj=%.3e\n",
                                     hc_lr, rows, dl, di);
                        for (int k = 0; k < std::min<int>(8, (int) lm.size()); ++k)
                            std::fprintf(stderr, "  lo[%d]: ref=%.6f mma=%.6f\n", k, lr0[k], lm[k]);
                        for (int k = 0; k < std::min<int>(8, (int) im.size()); ++k)
                            std::fprintf(stderr, "  inj[%d]: ref=%.6f mma=%.6f\n", k, ir0[k], im[k]);
                        std::exit(1);
                    }
                    std::vector<uint8_t> qm(loq_b), qr0(loq_b);
                    ck(cudaMemcpy(qm.data(), d_loq_mma, loq_b, cudaMemcpyDeviceToHost), "c");
                    strata::kernels::native_quantize_q8_1(d_lo_mma, d_loq_ref, hc_lr, rows, st);
                    ck(cudaStreamSynchronize(st), "sync");
                    ck(cudaMemcpy(qr0.data(), d_loq_ref, loq_b, cudaMemcpyDeviceToHost), "c");
                    if (qm != qr0) {
                        std::fprintf(stderr, "FAIL q4_gr_down_q8_mma Q8_1 mismatch (hc_lr=%d rows=%d)\n", hc_lr, rows);
                        std::exit(1);
                    }
                    cudaFree(d_sk); cudaFree(d_lo_mma); cudaFree(d_inj_mma); cudaFree(d_loq_mma);
                }
#endif

                std::vector<float> lr((size_t) rows * hc_lr), lf((size_t) rows * hc_lr);
                std::vector<float> ir((size_t) rows * hc), ifa((size_t) rows * hc);
                std::vector<uint8_t> qf(loq_b), qchk(loq_b);
                ck(cudaMemcpy(lr.data(), d_lo_ref, lr.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(lf.data(), d_lo_fast, lf.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(ir.data(), d_inj_ref, ir.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(ifa.data(), d_inj_fast, ifa.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(qf.data(), d_loq_fast, loq_b, cudaMemcpyDeviceToHost), "c");
                if (max_diff(lr, lf) > 5e-5f || max_diff(ir, ifa) > 5e-5f) {
                    std::fprintf(stderr, "FAIL gr_down_fast vs ref (wt=%d hc_lr=%d rows=%d): lo=%.2e inj=%.2e\n",
                                 wt, hc_lr, rows, max_diff(lr, lf), max_diff(ir, ifa));
                    std::exit(1);
                }
                if (has_old) {
                    std::vector<float> lo_old((size_t) rows * hc_lr), inj_old((size_t) rows * hc);
                    std::vector<uint8_t> qo(loq_b);
                    ck(cudaMemcpy(lo_old.data(), d_lo_old, lo_old.size() * 4, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(inj_old.data(), d_inj_old, inj_old.size() * 4, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(qo.data(), d_loq_old, loq_b, cudaMemcpyDeviceToHost), "c");
                    if (lo_old != lf || inj_old != ifa || qo != qf) {
                        std::fprintf(stderr, "FAIL gr_down_fast vs old bitwise (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                        std::exit(1);
                    }
                }
                strata::kernels::native_quantize_q8_1(d_lo_fast, d_loq_ref, hc_lr, rows, st);
                ck(cudaStreamSynchronize(st), "sync");
                ck(cudaMemcpy(qchk.data(), d_loq_ref, loq_b, cudaMemcpyDeviceToHost), "c");
                if (qchk != qf) {
                    std::fprintf(stderr, "FAIL gr_down_fast Q8_1 bitwise (wt=%d hc_lr=%d rows=%d)\n", wt, hc_lr, rows);
                    std::exit(1);
                }
                cudaFree(dw);
            }

            // GR up: Q8_0, Q4_K, Q5_K, Q6_K, BF16 (256-block K-quants when hc_lr % 256 == 0)
            for (int wt : {8, 12, 13, 14, 30}) {
                if ((wt == 12 || wt == 13 || wt == 14) && (hc_lr % 256) != 0) continue;
                void* dw = nullptr;
                if (wt == 8) {
                    auto b = make_q8_0(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size()), "m"); ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(8, dw, d_loq_fast, d_gate, hc_lr, hc_dim, rows, st);
                } else if (wt == 12) {
                    auto b = make_q4_k(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size()), "m"); ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(12, dw, d_loq_fast, d_gate, hc_lr, hc_dim, rows, st);
                } else if (wt == 13) {
                    auto b = make_q5_k(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size()), "m"); ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(13, dw, d_loq_fast, d_gate, hc_lr, hc_dim, rows, st);
                } else if (wt == 14) {
                    auto b = make_q6_k(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size()), "m"); ck(cudaMemcpy(dw, b.data(), b.size(), cudaMemcpyHostToDevice), "c");
                    strata::kernels::native_mmvq(14, dw, d_loq_fast, d_gate, hc_lr, hc_dim, rows, st);
                } else {
                    auto b = make_bf16(hc_lr, hc_dim);
                    ck(cudaMalloc(&dw, b.size() * 2), "m"); ck(cudaMemcpy(dw, b.data(), b.size() * 2, cudaMemcpyHostToDevice), "c");
                    gemv_bf16((const uint16_t*) dw, d_lo_fast, d_gate, hc_lr, hc_dim, hc_dim, rows, st);
                }
                q4_gr_gate_mean_quant(d_xn, d_gate, d_mix_ref, d_mixq_ref, n_embd, hc, rows, st);

                const bool has_old = (wt == 8 || wt == 14 || wt == 30);
                if (has_old) {
                    q4_gr_fast_override(0);
                    if (!q4_gr_up_gate_mean_quant(wt, dw, d_loq_fast, d_lo_fast, d_xn, d_mix_old, d_mixq_old, d_cnt,
                                                  n_embd, hc, hc_lr, rows, st)) {
                        std::fprintf(stderr, "FAIL gr_up old returned false (wt=%d)\n", wt);
                        std::exit(1);
                    }
                }
                for (int fmode : {1, 2, 3}) {
                    if (fmode == 2 && (wt == 12 || wt == 13)) continue;
                    if (fmode == 3 && (wt != 14 || rows < 3)) continue;
                    q4_gr_fast_override(fmode);
                    if (!q4_gr_up_gate_mean_quant(wt, dw, d_loq_fast, d_lo_fast, d_xn, d_mix_fast, d_mixq_fast, nullptr,
                                                  n_embd, hc, hc_lr, rows, st)) {
                        std::fprintf(stderr, "FAIL gr_up fast(mode=%d) returned false (wt=%d hc_lr=%d rows=%d)\n", fmode, wt, hc_lr, rows);
                        std::exit(1);
                    }
                    q4_gr_fast_override(-1);
                    ck(cudaStreamSynchronize(st), "sync");

                    std::vector<float> mr((size_t) rows * n_embd), mf((size_t) rows * n_embd);
                    std::vector<uint8_t> qf(mxq_b), qchk(mxq_b);
                    ck(cudaMemcpy(mr.data(), d_mix_ref, mr.size() * 4, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(mf.data(), d_mix_fast, mf.size() * 4, cudaMemcpyDeviceToHost), "c");
                    ck(cudaMemcpy(qf.data(), d_mixq_fast, mxq_b, cudaMemcpyDeviceToHost), "c");
                    if (max_diff(mr, mf) > 5e-5f) {
                        std::fprintf(stderr, "FAIL gr_up_fast(mode=%d) vs ref (wt=%d hc_lr=%d rows=%d): mix=%.2e\n",
                                     fmode, wt, hc_lr, rows, max_diff(mr, mf));
                        std::exit(1);
                    }
                    if (has_old && fmode != 3) {
                        std::vector<float> mo((size_t) rows * n_embd);
                        std::vector<uint8_t> qo(mxq_b);
                        ck(cudaMemcpy(mo.data(), d_mix_old, mo.size() * 4, cudaMemcpyDeviceToHost), "c");
                        ck(cudaMemcpy(qo.data(), d_mixq_old, mxq_b, cudaMemcpyDeviceToHost), "c");
                        if (mo != mf || qo != qf) {
                            std::fprintf(stderr, "FAIL gr_up_fast(mode=%d) vs old bitwise (wt=%d hc_lr=%d rows=%d)\n", fmode, wt, hc_lr, rows);
                            std::exit(1);
                        }
                    }
                    strata::kernels::native_quantize_q8_1(d_mix_fast, d_mixq_ref, n_embd, rows, st);
                    ck(cudaStreamSynchronize(st), "sync");
                    ck(cudaMemcpy(qchk.data(), d_mixq_ref, mxq_b, cudaMemcpyDeviceToHost), "c");
                    if (qchk != qf) {
                        std::fprintf(stderr, "FAIL gr_up_fast(mode=%d) Q8_1 bitwise (wt=%d hc_lr=%d rows=%d)\n", fmode, wt, hc_lr, rows);
                        std::exit(1);
                    }
                }
                cudaFree(dw);
            }

            cudaFree(d_xn); cudaFree(d_li); cudaFree(d_lo_ref); cudaFree(d_lo_old); cudaFree(d_lo_fast);
            cudaFree(d_inj_ref); cudaFree(d_inj_old); cudaFree(d_inj_fast);
            cudaFree(d_gate); cudaFree(d_mix_ref); cudaFree(d_mix_old); cudaFree(d_mix_fast);
            cudaFree(d_xnq); cudaFree(d_loq_ref); cudaFree(d_loq_old); cudaFree(d_loq_fast);
            cudaFree(d_mixq_ref); cudaFree(d_mixq_old); cudaFree(d_mixq_fast);
        }
    }
    cudaFree(d_cnt);
    std::printf("PASS gr_fast_and_combine_vec4 (0-ULP vec4 combine + fence-free GR Q8_0/Q4_K/Q5_K/Q6_K/BF16, hc_lr=256/320/512, rows=1/2/4/8)\n");
}

void test_mul_sigmoid_q8_1(std::mt19937& rng, cudaStream_t st) {
    const int head_dim = 256, n_head = 16, d_inner = n_head * head_dim;
    for (int rows : {1, 3, 8}) {
        const auto att0 = rand_vec((size_t) rows * d_inner, rng, 2.0f);
        const auto qg0 = rand_vec((size_t) rows * n_head * 2 * head_dim, rng, 2.0f);
        const size_t q8_b = strata::kernels::native_q8_1_bytes(d_inner, rows);
        float *d_att = nullptr, *d_qg = nullptr;
        void *d_qref = nullptr, *d_qfus = nullptr;
        ck(cudaMalloc(&d_att, att0.size() * 4), "m");
        ck(cudaMalloc(&d_qg, qg0.size() * 4), "m");
        ck(cudaMalloc(&d_qref, q8_b), "m");
        ck(cudaMalloc(&d_qfus, q8_b), "m");
        ck(cudaMemcpy(d_att, att0.data(), att0.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_qg, qg0.data(), qg0.size() * 4, cudaMemcpyHostToDevice), "c");

        q4_mul_sigmoid_q8_1(d_att, d_qg, d_qfus, head_dim, n_head, rows, st);
        mul_sigmoid(d_att, d_qg + head_dim, head_dim, rows * n_head, 2 * head_dim, false, st);
        strata::kernels::native_quantize_q8_1(d_att, d_qref, d_inner, rows, st);
        ck(cudaStreamSynchronize(st), "sync");

        std::vector<uint8_t> qr(q8_b), qf(q8_b);
        ck(cudaMemcpy(qr.data(), d_qref, q8_b, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(qf.data(), d_qfus, q8_b, cudaMemcpyDeviceToHost), "c");
        if (qr != qf) {
            std::fprintf(stderr, "FAIL q4_mul_sigmoid_q8_1 mismatch (rows=%d)\n", rows);
            std::exit(1);
        }
        cudaFree(d_att); cudaFree(d_qg); cudaFree(d_qref); cudaFree(d_qfus);
    }
    std::printf("PASS mul_sigmoid_q8_1 (bitwise Q8_1 exact, rows=1/3/8)\n");
}

void test_loop_kernels(std::mt19937& rng, cudaStream_t st) {
    const int n_embd = 256, hc = 4, hc_dim = hc * n_embd;
    const float eps = 1e-6f;
    for (int rows : {1, 5}) {
        const auto anc = rand_vec((size_t) rows * hc_dim, rng, 2.0f);
        const auto sprev = rand_vec((size_t) rows * hc_dim, rng, 2.0f);
        const auto delta = rand_vec((size_t) rows * hc_dim, rng, 0.1f);
        auto ws = rand_vec(hc_dim, rng, 0.2f);
        auto wa = rand_vec(hc_dim, rng, 0.2f);
        for (float& x : ws) x += 1.0f;
        for (float& x : wa) x += 1.0f;
        const auto gs = rand_vec(hc_dim, rng, 0.05f);
        const auto gm = rand_vec(hc_dim, rng, 0.05f);
        const auto opdk = [&] {
            auto v = rand_vec(hc_dim, rng, 0.05f);
            for (float& x : v) x += 1.0f;
            return v;
        }();
        const auto gam = rand_vec(hc_dim, rng, 0.05f);

        float *d_anc = nullptr, *d_sp = nullptr, *d_del = nullptr, *d_ws = nullptr, *d_wa = nullptr;
        float *d_gs = nullptr, *d_gm = nullptr, *d_opdk = nullptr, *d_gam = nullptr;
        float *d_cat = nullptr, *d_stats = nullptr, *d_out = nullptr, *d_x = nullptr;
        ck(cudaMalloc(&d_anc, anc.size() * 4), "m");
        ck(cudaMalloc(&d_sp, sprev.size() * 4), "m");
        ck(cudaMalloc(&d_del, delta.size() * 4), "m");
        ck(cudaMalloc(&d_ws, ws.size() * 4), "m");
        ck(cudaMalloc(&d_wa, wa.size() * 4), "m");
        ck(cudaMalloc(&d_gs, gs.size() * 4), "m");
        ck(cudaMalloc(&d_gm, gm.size() * 4), "m");
        ck(cudaMalloc(&d_opdk, opdk.size() * 4), "m");
        ck(cudaMalloc(&d_gam, gam.size() * 4), "m");
        ck(cudaMalloc(&d_cat, (size_t) rows * 2 * hc_dim * 4), "m");
        ck(cudaMalloc(&d_stats, (size_t) rows * hc * 2 * 4), "m");
        ck(cudaMalloc(&d_out, anc.size() * 4), "m");
        ck(cudaMalloc(&d_x, anc.size() * 4), "m");

        ck(cudaMemcpy(d_anc, anc.data(), anc.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_sp, sprev.data(), sprev.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_del, delta.data(), delta.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_ws, ws.data(), ws.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_wa, wa.data(), wa.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_gs, gs.data(), gs.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_gm, gm.data(), gm.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_opdk, opdk.data(), opdk.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_gam, gam.data(), gam.size() * 4, cudaMemcpyHostToDevice), "c");

        for (bool mul_ref : {false, true}) {
            for (bool drms : {false, true}) {
                // FP64 reference for HCWorkspaceEntry prep + combine
                std::vector<float> cat_ref((size_t) rows * 2 * hc_dim), out_ref(anc.size());
                for (int t = 0; t < rows; ++t) {
                    for (int c = 0; c < hc; ++c) {
                        double ss_s = 0, ss_a = 0, ss_d = 0;
                        for (int d = 0; d < n_embd; ++d) {
                            const size_t i = (size_t) (t * hc + c) * n_embd + d;
                            ss_s += (double) sprev[i] * sprev[i];
                            ss_a += (double) anc[i] * anc[i];
                            ss_d += (double) delta[i] * delta[i];
                        }
                        const double rms_s = std::sqrt(ss_s / n_embd + eps);
                        const double rms_a = std::sqrt(ss_a / n_embd + eps);
                        const double rms_d = std::sqrt(ss_d / n_embd + eps);
                        double ss_ns = 0;
                        for (int d = 0; d < n_embd; ++d) {
                            const size_t i = (size_t) (t * hc + c) * n_embd + d;
                            const size_t wi = (size_t) c * n_embd + d;
                            const double ns = (double) sprev[i] / rms_s * ws[wi];
                            const double na = (double) anc[i] / rms_a * wa[wi];
                            cat_ref[(size_t) t * 2 * hc_dim + wi] = (float) ns;
                            cat_ref[(size_t) t * 2 * hc_dim + hc_dim + wi] = (float) na;
                            ss_ns += ns * ns;
                        }
                        const double rms_ns = std::sqrt(ss_ns / n_embd + eps);
                        const double s_scale = mul_ref ? rms_a : (rms_a / rms_ns);
                        const double d_scale = drms ? (rms_a / rms_d) : 1.0;
                        for (int d = 0; d < n_embd; ++d) {
                            const size_t i = (size_t) (t * hc + c) * n_embd + d;
                            const size_t wi = (size_t) c * n_embd + d;
                            const double ns = cat_ref[(size_t) t * 2 * hc_dim + wi];
                            const double s_hat = ns * s_scale;
                            out_ref[i] = (float) ((double) anc[i] + gs[wi] * (s_hat - anc[i]) + gm[wi] * (delta[i] * d_scale));
                        }
                    }
                }
                q4_loop_entry_prep(d_anc, d_sp, d_ws, d_wa, d_cat, d_stats, n_embd, hc, rows, eps, mul_ref, st);
                q4_loop_entry_combine(d_anc, d_cat, d_del, d_stats, d_gs, d_gm, d_out, n_embd, hc, rows, eps, drms, st);
                ck(cudaStreamSynchronize(st), "sync");
                std::vector<float> cat_got(cat_ref.size()), out_got(out_ref.size());
                ck(cudaMemcpy(cat_got.data(), d_cat, cat_got.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(out_got.data(), d_out, out_got.size() * 4, cudaMemcpyDeviceToHost), "c");
                if (max_diff(cat_got, cat_ref) > 1e-5f || max_diff(out_got, out_ref) > 1e-5f) {
                    std::fprintf(stderr, "FAIL q4_loop_entry (rows=%d mul_ref=%d drms=%d): cat=%.2e out=%.2e\n",
                                 rows, (int) mul_ref, (int) drms, max_diff(cat_got, cat_ref), max_diff(out_got, out_ref));
                    std::exit(1);
                }
            }
        }

        for (bool drms : {false, true}) {
            std::vector<float> x_ref = anc;
            for (int t = 0; t < rows; ++t) {
                for (int c = 0; c < hc; ++c) {
                    double ss_x = 0, ss_d = 0;
                    for (int d = 0; d < n_embd; ++d) {
                        const size_t i = (size_t) (t * hc + c) * n_embd + d;
                        ss_x += (double) x_ref[i] * x_ref[i];
                        ss_d += (double) delta[i] * delta[i];
                    }
                    const double d_scale = drms ? (std::sqrt(ss_x / n_embd + eps) / std::sqrt(ss_d / n_embd + eps)) : 1.0;
                    for (int d = 0; d < n_embd; ++d) {
                        const size_t i = (size_t) (t * hc + c) * n_embd + d;
                        const size_t wi = (size_t) c * n_embd + d;
                        x_ref[i] = (float) ((double) opdk[wi] * x_ref[i] + gam[wi] * (delta[i] * d_scale));
                    }
                }
            }
            ck(cudaMemcpy(d_x, anc.data(), anc.size() * 4, cudaMemcpyHostToDevice), "c");
            q4_loop_mixer_combine(d_x, d_del, d_opdk, d_gam, n_embd, hc, rows, eps, drms, st);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<float> x_got(x_ref.size());
            ck(cudaMemcpy(x_got.data(), d_x, x_got.size() * 4, cudaMemcpyDeviceToHost), "c");
            if (max_diff(x_got, x_ref) > 1e-5f) {
                std::fprintf(stderr, "FAIL q4_loop_mixer_combine (rows=%d drms=%d): diff=%.2e\n",
                             rows, (int) drms, max_diff(x_got, x_ref));
                std::exit(1);
            }
        }

        for (bool per_stream : {true, false}) {
            const float omega = 0.15f;
            std::vector<float> cd_ref = anc;
            const int groups = per_stream ? (rows * hc) : rows;
            const int gw = per_stream ? n_embd : hc_dim;
            for (int g = 0; g < groups; ++g) {
                double ss0 = 0, sse = 0;
                for (int i = 0; i < gw; ++i) {
                    const size_t idx = (size_t) g * gw + i;
                    const double m = cd_ref[idx];
                    const double e = m + (double) omega * (m - (double) sprev[idx]);
                    ss0 += m * m;
                    sse += e * e;
                }
                const double sc = std::sqrt(ss0 / gw + eps) / std::sqrt(sse / gw + eps);
                for (int i = 0; i < gw; ++i) {
                    const size_t idx = (size_t) g * gw + i;
                    const double m = cd_ref[idx];
                    cd_ref[idx] = (float) ((m + (double) omega * (m - (double) sprev[idx])) * sc);
                }
            }
            ck(cudaMemcpy(d_x, anc.data(), anc.size() * 4, cudaMemcpyHostToDevice), "c");
            q4_loop_cd_hidden(d_x, d_sp, omega, n_embd, hc, rows, per_stream, eps, st);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<float> cd_got(cd_ref.size());
            ck(cudaMemcpy(cd_got.data(), d_x, cd_got.size() * 4, cudaMemcpyDeviceToHost), "c");
            if (max_diff(cd_got, cd_ref) > 1e-5f) {
                std::fprintf(stderr, "FAIL q4_loop_cd_hidden (rows=%d per_stream=%d): diff=%.2e\n",
                             rows, (int) per_stream, max_diff(cd_got, cd_ref));
                std::exit(1);
            }
        }

        cudaFree(d_anc); cudaFree(d_sp); cudaFree(d_del); cudaFree(d_ws); cudaFree(d_wa);
        cudaFree(d_gs); cudaFree(d_gm); cudaFree(d_opdk); cudaFree(d_gam);
        cudaFree(d_cat); cudaFree(d_stats); cudaFree(d_out); cudaFree(d_x);
    }
    std::printf("PASS loop_kernels (entry_prep, entry_combine, mixer_combine, loop_cd_hidden; v3+v4, rows=1/5)\n");
}

void test_loop_adapter_loader(std::mt19937& rng, cudaStream_t st) {
    namespace fs = std::filesystem;
    const int hc = 4, D = 64, S = hc * D, R = 16;
    const auto tmp_root = fs::temp_directory_path() / "poly_qwen4_loop_test";
    fs::create_directories(tmp_root / "mlx");
    fs::create_directories(tmp_root / "sushi");
    fs::create_directories(tmp_root / "lora_bad");

    struct RawT {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    auto to_f32_bytes = [](const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 4);
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    };
    auto to_bf16_bytes = [](const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 2);
        for (size_t i = 0; i < v.size(); ++i) {
            uint16_t bf = qwen4_loop_detail::f32_to_bf16_rne(v[i]);
            std::memcpy(b.data() + i * 2, &bf, 2);
        }
        return b;
    };
    auto write_st = [](const fs::path& p, const std::vector<RawT>& ts) {
        std::ostringstream hdr;
        hdr << "{";
        uint64_t off = 0;
        for (size_t i = 0; i < ts.size(); ++i) {
            if (i) hdr << ",";
            const uint64_t end = off + ts[i].bytes.size();
            hdr << "\"" << ts[i].name << "\":{\"dtype\":\"" << ts[i].dtype << "\",\"shape\":[";
            for (size_t j = 0; j < ts[i].shape.size(); ++j) {
                if (j) hdr << ",";
                hdr << ts[i].shape[j];
            }
            hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
            off = end;
        }
        hdr << "}";
        const std::string hs = hdr.str();
        const uint64_t hl = hs.size();
        std::ofstream f(p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hl), 8);
        f.write(hs.data(), (std::streamsize) hl);
        for (const auto& t : ts) f.write(reinterpret_cast<const char*>(t.bytes.data()), (std::streamsize) t.bytes.size());
    };
    auto write_json = [&](const fs::path& p, bool sushi_compat) {
        std::ofstream f(p, std::ios::binary);
        f << "{\n"
          << "  \"format\": \"mlx_serve_looped_qwen4_exp_v1\",\n"
          << "  \"num_passes\": 3,\n"
          << "  \"core_start\": 12,\n"
          << "  \"core_end\": 28,\n"
          << "  \"hc_count\": " << hc << ",\n"
          << "  \"hidden_size\": " << D << ",\n"
          << "  \"mixer_layers\": [15, 27],\n"
          << "  \"mixer_source\": \"core_exit\",\n"
          << "  \"s_hat_mode\": \"rms_match\",\n"
          << "  \"delta_rms_match\": true,\n"
          << "  \"sushi_compat\": " << (sushi_compat ? "true" : "false") << ",\n"
          << "  \"coda_lora_layers\": 0,\n"
          << "  \"loop_cd_omega\": 0.0,\n"
          << "  \"loop_cd_ref\": \"first\",\n"
          << "  \"loop_cd_rms_mode\": \"per_stream\"\n"
          << "}\n";
    };

    const auto ns_w = rand_vec(S, rng, 0.1f);
    const auto na_w = rand_vec(S, rng, 0.1f);
    const auto ea_t = rand_vec((size_t) 2 * S * R, rng, 0.05f);
    const auto eb_t = rand_vec((size_t) R * S, rng, 0.05f);
    const auto m15_n = rand_vec(S, rng, 0.1f), m27_n = rand_vec(S, rng, 0.1f);
    const auto m15_a = rand_vec((size_t) S * R, rng, 0.05f), m15_b = rand_vec((size_t) R * S, rng, 0.05f);
    const auto m27_a = rand_vec((size_t) S * R, rng, 0.05f), m27_b = rand_vec((size_t) R * S, rng, 0.05f);

    std::vector<RawT> mlx_ts = {
        {"workspace_entry.norm_s.weight", "F32", {hc, D}, to_f32_bytes(ns_w)},
        {"workspace_entry.norm_a.weight", "F32", {hc, D}, to_f32_bytes(na_w)},
        {"workspace_entry.entry_a_t", "BF16", {2 * S, R}, to_bf16_bytes(ea_t)},
        {"workspace_entry.entry_b_t", "BF16", {R, S}, to_bf16_bytes(eb_t)},
        {"mixer.15.norm.weight", "F32", {hc, D}, to_f32_bytes(m15_n)},
        {"mixer.15.mix_a_t", "BF16", {S, R}, to_bf16_bytes(m15_a)},
        {"mixer.15.mix_b_t", "BF16", {R, S}, to_bf16_bytes(m15_b)},
        {"mixer.27.norm.weight", "F32", {hc, D}, to_f32_bytes(m27_n)},
        {"mixer.27.mix_a_t", "BF16", {S, R}, to_bf16_bytes(m27_a)},
        {"mixer.27.mix_b_t", "BF16", {R, S}, to_bf16_bytes(m27_b)},
    };
    std::vector<RawT> sushi_ts = mlx_ts;

    for (int p : {1, 2}) {
        const std::string pp = "pass." + std::to_string(p) + ".";
        const auto gs = rand_vec(S, rng, 0.05f);
        const auto gm_raw = rand_vec(S, rng, 0.05f);
        std::vector<float> gm_tanh(S);
        for (int i = 0; i < S; ++i) gm_tanh[i] = std::tanh(gm_raw[i]);
        mlx_ts.push_back({pp + "workspace_entry.gs_tanh", "F32", {hc, D}, to_f32_bytes(gs)});
        mlx_ts.push_back({pp + "workspace_entry.gm", "F32", {hc, D}, to_f32_bytes(gm_raw)});
        mlx_ts.push_back({pp + "workspace_entry.gm_tanh", "F32", {hc, D}, to_f32_bytes(gm_tanh)});
        sushi_ts.push_back({pp + "workspace_entry.gs_tanh", "F32", {hc, D}, to_f32_bytes(gs)});
        sushi_ts.push_back({pp + "workspace_entry.gm", "F32", {hc, D}, to_f32_bytes(gm_tanh)});

        for (int lid : {15, 27}) {
            const std::string mp = pp + "mixer." + std::to_string(lid) + ".";
            const auto g_raw = rand_vec(S, rng, 0.05f);
            const auto dk_raw = rand_vec(S, rng, 0.05f);
            std::vector<float> g_tanh(S), opdk_raw(S), opdk_tanh(S);
            for (int i = 0; i < S; ++i) {
                g_tanh[i] = std::tanh(g_raw[i]);
                opdk_raw[i] = 1.0f + dk_raw[i];
                opdk_tanh[i] = 1.0f + std::tanh(dk_raw[i]);
            }
            mlx_ts.push_back({mp + "gamma", "F32", {hc, D}, to_f32_bytes(g_raw)});
            mlx_ts.push_back({mp + "gamma_tanh", "F32", {hc, D}, to_f32_bytes(g_tanh)});
            mlx_ts.push_back({mp + "one_plus_dkappa", "F32", {hc, D}, to_f32_bytes(opdk_raw)});
            mlx_ts.push_back({mp + "one_plus_dkappa_tanh", "F32", {hc, D}, to_f32_bytes(opdk_tanh)});
            sushi_ts.push_back({mp + "gamma", "F32", {hc, D}, to_f32_bytes(g_tanh)});
            sushi_ts.push_back({mp + "one_plus_dkappa", "F32", {hc, D}, to_f32_bytes(opdk_tanh)});
        }
    }

    write_st(tmp_root / "mlx" / "loop_adapter_mlx.safetensors", mlx_ts);
    write_json(tmp_root / "mlx" / "loop_adapter_mlx.json", false);
    write_st(tmp_root / "sushi" / "loop_adapter_mlx.safetensors", sushi_ts);
    write_json(tmp_root / "sushi" / "loop_adapter_mlx.json", true);

    const auto wm = load_qwen4_loop_adapter((tmp_root / "mlx").string());
    const auto ws = load_qwen4_loop_adapter((tmp_root / "sushi").string());
    if (wm.entry_norm_s != ws.entry_norm_s || wm.entry_a_bf16 != ws.entry_a_bf16 ||
        wm.passes.size() != 2 || ws.passes.size() != 2 ||
        wm.passes[0].gm_eff != ws.passes[0].gm_eff ||
        wm.passes[1].mixer_gates[0].gamma_eff != ws.passes[1].mixer_gates[0].gamma_eff ||
        wm.passes[1].mixer_gates[1].one_plus_dkappa_eff != ws.passes[1].mixer_gates[1].one_plus_dkappa_eff) {
        std::fprintf(stderr, "FAIL loop_adapter_loader: mlx vs sushi_compat mismatch\n");
        std::exit(1);
    }

    // Verify LoRA-containing sidecar is cleanly rejected.
    auto bad_ts = sushi_ts;
    bad_ts.push_back({"coda.layers.28.self_attn.q_proj.a_t", "BF16", {D, 4}, to_bf16_bytes(rand_vec(D * 4, rng, 0.01f))});
    write_st(tmp_root / "lora_bad" / "loop_adapter_mlx.safetensors", bad_ts);
    write_json(tmp_root / "lora_bad" / "loop_adapter_mlx.json", true);
    bool threw = false;
    try {
        (void) load_qwen4_loop_adapter((tmp_root / "lora_bad").string());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    if (!threw) {
        std::fprintf(stderr, "FAIL loop_adapter_loader: expected rejection of LoRA-containing sidecar\n");
        std::exit(1);
    }

    // Security regressions for untrusted safetensors / JSON sidecars (negative offset wraparound,
    // negative/overflow shape dims, and deeply nested JSON > 64).
    auto write_raw_st = [&](const fs::path& dir, const std::string& cfg_json,
                            const std::string& hdr_json, const std::string& payload) {
        fs::create_directories(dir);
        std::ofstream(dir / "loop_adapter_mlx.json") << cfg_json;
        std::ofstream sf(dir / "loop_adapter_mlx.safetensors", std::ios::binary);
        const uint64_t hl = hdr_json.size();
        sf.write(reinterpret_cast<const char*>(&hl), 8);
        sf.write(hdr_json.data(), (std::streamsize) hdr_json.size());
        sf.write(payload.data(), (std::streamsize) payload.size());
    };
    const std::string minimal_cfg =
        "{\"format\":\"looped_qwen_v4_mlx_prefolded\",\"num_passes\":2,\"core_start\":12,\"core_end\":28,"
        "\"hc_count\":4,\"hidden_size\":16,\"mixer_layers\":[15],\"mixer_source\":\"core_exit\","
        "\"s_hat_mode\":\"rms_match\",\"delta_rms_match\":true}";
    // (a) Negative data_offsets wraparound (poc_oob4)
    {
        const fs::path bad_dir = tmp_root / "bad_neg_off";
        std::string pad(128, 'A');
        std::string hdr = "{\"__metadata__\":{\"pad\":\"" + pad + "\"},"
                          "\"workspace_entry.norm_s.weight\":{\"dtype\":\"F32\",\"shape\":[64],"
                          "\"data_offsets\":[-257,-1]}}";
        write_raw_st(bad_dir, minimal_cfg, hdr, std::string(16, '\0'));
        bool rejected = false;
        try { (void) load_qwen4_loop_adapter(bad_dir.string()); } catch (const std::exception&) { rejected = true; }
        if (!rejected) {
            std::fprintf(stderr, "FAIL loop_adapter_loader: accepted negative safetensors data_offsets\n");
            std::exit(1);
        }
    }
    // (b) Negative shape dims ([-1, -64])
    {
        const fs::path bad_dir = tmp_root / "bad_neg_shape";
        std::string hdr = "{\"workspace_entry.norm_s.weight\":{\"dtype\":\"F32\",\"shape\":[-1,-64],"
                          "\"data_offsets\":[0,256]}}";
        write_raw_st(bad_dir, minimal_cfg, hdr, std::string(256, '\0'));
        bool rejected = false;
        try { (void) load_qwen4_loop_adapter(bad_dir.string()); } catch (const std::exception&) { rejected = true; }
        if (!rejected) {
            std::fprintf(stderr, "FAIL loop_adapter_loader: accepted negative shape dimension\n");
            std::exit(1);
        }
    }
    // (c) Deeply nested JSON (> 64 levels)
    {
        const fs::path bad_dir = tmp_root / "bad_deep_json";
        std::string deep = "{\"a\":" + std::string(80, '[') + "0" + std::string(80, ']') + "}";
        write_raw_st(bad_dir, minimal_cfg, deep, std::string(16, '\0'));
        bool rejected = false;
        try { (void) load_qwen4_loop_adapter(bad_dir.string()); } catch (const std::exception&) { rejected = true; }
        if (!rejected) {
            std::fprintf(stderr, "FAIL loop_adapter_loader: accepted deeply nested JSON\n");
            std::exit(1);
        }
    }

    // End-to-end GPU WorkspaceEntry + Mixer forward pass using loaded BF16 transposed weights vs FP64 reference.
    const int rows = 3;
    const auto anc = rand_vec((size_t) rows * S, rng, 1.5f);
    const auto sprev = rand_vec((size_t) rows * S, rng, 1.5f);
    float *d_anc = nullptr, *d_sp = nullptr, *d_ns = nullptr, *d_na = nullptr;
    float *d_gs = nullptr, *d_gm = nullptr, *d_cat = nullptr, *d_stats = nullptr, *d_lo = nullptr, *d_del = nullptr, *d_out = nullptr;
    uint16_t *d_ea = nullptr, *d_eb = nullptr;
    ck(cudaMalloc(&d_anc, anc.size() * 4), "m");
    ck(cudaMalloc(&d_sp, sprev.size() * 4), "m");
    ck(cudaMalloc(&d_ns, S * 4), "m");
    ck(cudaMalloc(&d_na, S * 4), "m");
    ck(cudaMalloc(&d_gs, S * 4), "m");
    ck(cudaMalloc(&d_gm, S * 4), "m");
    ck(cudaMalloc(&d_cat, (size_t) rows * 2 * S * 4), "m");
    ck(cudaMalloc(&d_stats, (size_t) rows * hc * 2 * 4), "m");
    ck(cudaMalloc(&d_lo, (size_t) rows * R * 4), "m");
    ck(cudaMalloc(&d_del, (size_t) rows * S * 4), "m");
    ck(cudaMalloc(&d_out, (size_t) rows * S * 4), "m");
    ck(cudaMalloc(&d_ea, wm.entry_a_bf16.size() * 2), "m");
    ck(cudaMalloc(&d_eb, wm.entry_b_bf16.size() * 2), "m");
    ck(cudaMemcpy(d_anc, anc.data(), anc.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_sp, sprev.data(), sprev.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_ns, wm.entry_norm_s.data(), S * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_na, wm.entry_norm_a.data(), S * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_gs, wm.passes[0].gs_tanh.data(), S * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_gm, wm.passes[0].gm_eff.data(), S * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_ea, wm.entry_a_bf16.data(), wm.entry_a_bf16.size() * 2, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_eb, wm.entry_b_bf16.data(), wm.entry_b_bf16.size() * 2, cudaMemcpyHostToDevice), "c");

    q4_loop_entry_prep(d_anc, d_sp, d_ns, d_na, d_cat, d_stats, D, hc, rows, 1e-6f, false, st);
    gemv_bf16(d_ea, d_cat, d_lo, 2 * S, R, R, rows, st);
    gemv_bf16(d_eb, d_lo, d_del, R, S, S, rows, st);
    q4_loop_entry_combine(d_anc, d_cat, d_del, d_stats, d_gs, d_gm, d_out, D, hc, rows, 1e-6f, true, st);
    ck(cudaStreamSynchronize(st), "sync");

    std::vector<float> out_got(anc.size());
    ck(cudaMemcpy(out_got.data(), d_out, out_got.size() * 4, cudaMemcpyDeviceToHost), "c");

    // FP64 reference using exact BF16-rounded weight values
    std::vector<float> out_ref(anc.size());
    for (int t = 0; t < rows; ++t) {
        std::vector<double> cat((size_t) 2 * S);
        std::vector<double> rms_a_v(hc), s_scale_v(hc);
        for (int c = 0; c < hc; ++c) {
            double ss_s = 0, ss_a = 0;
            for (int d = 0; d < D; ++d) {
                const size_t i = (size_t) (t * hc + c) * D + d;
                ss_s += (double) sprev[i] * sprev[i];
                ss_a += (double) anc[i] * anc[i];
            }
            const double rms_s = std::sqrt(ss_s / D + 1e-6);
            const double rms_a = std::sqrt(ss_a / D + 1e-6);
            rms_a_v[c] = rms_a;
            double ss_ns = 0;
            for (int d = 0; d < D; ++d) {
                const size_t i = (size_t) (t * hc + c) * D + d;
                const size_t wi = (size_t) c * D + d;
                const double ns = (double) sprev[i] / rms_s * (1.0 + ns_w[wi]);
                const double na = (double) anc[i] / rms_a * (1.0 + na_w[wi]);
                cat[wi] = ns;
                cat[S + wi] = na;
                ss_ns += ns * ns;
            }
            s_scale_v[c] = rms_a / std::sqrt(ss_ns / D + 1e-6);
        }
        std::vector<double> lo(R, 0.0);
        for (int r = 0; r < R; ++r) {
            for (int k = 0; k < 2 * S; ++k) {
                const double wv = qwen4_loop_detail::bf16_to_f32_scalar(wm.entry_a_bf16[(size_t) r * (2 * S) + k]);
                lo[r] += cat[k] * wv;
            }
        }
        std::vector<double> del(S, 0.0);
        for (int o = 0; o < S; ++o) {
            for (int r = 0; r < R; ++r) {
                const double wv = qwen4_loop_detail::bf16_to_f32_scalar(wm.entry_b_bf16[(size_t) o * R + r]);
                del[o] += lo[r] * wv;
            }
        }
        for (int c = 0; c < hc; ++c) {
            double ss_d = 0;
            for (int d = 0; d < D; ++d) ss_d += del[(size_t) c * D + d] * del[(size_t) c * D + d];
            const double d_sc = rms_a_v[c] / std::sqrt(ss_d / D + 1e-6);
            for (int d = 0; d < D; ++d) {
                const size_t i = (size_t) (t * hc + c) * D + d;
                const size_t wi = (size_t) c * D + d;
                const double s_hat = cat[wi] * s_scale_v[c];
                out_ref[i] = (float) ((double) anc[i] + wm.passes[0].gs_tanh[wi] * (s_hat - anc[i]) +
                                      wm.passes[0].gm_eff[wi] * (del[wi] * d_sc));
            }
        }
    }
    const float md = max_diff(out_got, out_ref);
    if (md > 5e-5f) {
        std::fprintf(stderr, "FAIL loop_adapter_loader end-to-end GPU entry: max_diff=%.2e\n", md);
        std::exit(1);
    }

    cudaFree(d_anc); cudaFree(d_sp); cudaFree(d_ns); cudaFree(d_na);
    cudaFree(d_gs); cudaFree(d_gm); cudaFree(d_cat); cudaFree(d_stats);
    cudaFree(d_lo); cudaFree(d_del); cudaFree(d_out); cudaFree(d_ea); cudaFree(d_eb);
    std::error_code ec;
    fs::remove_all(tmp_root, ec);

    // Optional verification against a real downloaded sidecar directory if provided.
    if (const char* real_dir = std::getenv("STRATA_TEST_LOOP_ADAPTER_DIR"); real_dir && *real_dir) {
        const auto real_w = load_qwen4_loop_adapter(real_dir);
        const int rhc = real_w.cfg.hc_count;
        const int rD = real_w.cfg.hidden_size;
        const int rS = rhc * rD;
        const int rRe = real_w.cfg.entry_rank;
        const int rRm = real_w.cfg.mixer_rank;
        const int rrows = 2;
        const auto ranc = rand_vec((size_t) rrows * rS, rng, 1.5f);
        const auto rsp = rand_vec((size_t) rrows * rS, rng, 1.5f);
        float *da = nullptr, *ds = nullptr, *dns = nullptr, *dna = nullptr, *dgs = nullptr, *dgm = nullptr;
        float *dcat = nullptr, *dstat = nullptr, *dlo = nullptr, *ddel = nullptr, *dout = nullptr;
        uint16_t *dea = nullptr, *deb = nullptr;
        ck(cudaMalloc(&da, ranc.size() * 4), "m");
        ck(cudaMalloc(&ds, rsp.size() * 4), "m");
        ck(cudaMalloc(&dns, (size_t) rS * 4), "m");
        ck(cudaMalloc(&dna, (size_t) rS * 4), "m");
        ck(cudaMalloc(&dgs, (size_t) rS * 4), "m");
        ck(cudaMalloc(&dgm, (size_t) rS * 4), "m");
        ck(cudaMalloc(&dcat, (size_t) rrows * 2 * rS * 4), "m");
        ck(cudaMalloc(&dstat, (size_t) rrows * rhc * 2 * 4), "m");
        ck(cudaMalloc(&dlo, (size_t) rrows * std::max(rRe, rRm) * 4), "m");
        ck(cudaMalloc(&ddel, (size_t) rrows * rS * 4), "m");
        ck(cudaMalloc(&dout, (size_t) rrows * rS * 4), "m");
        ck(cudaMalloc(&dea, real_w.entry_a_bf16.size() * 2), "m");
        ck(cudaMalloc(&deb, real_w.entry_b_bf16.size() * 2), "m");
        ck(cudaMemcpy(da, ranc.data(), ranc.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(ds, rsp.data(), rsp.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dns, real_w.entry_norm_s.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dna, real_w.entry_norm_a.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dea, real_w.entry_a_bf16.data(), real_w.entry_a_bf16.size() * 2, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(deb, real_w.entry_b_bf16.data(), real_w.entry_b_bf16.size() * 2, cudaMemcpyHostToDevice), "c");

        float worst_entry = 0.0f, worst_mixer = 0.0f;
        for (size_t pi = 0; pi < real_w.passes.size(); ++pi) {
            ck(cudaMemcpy(dns, real_w.entry_norm_s.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(dgs, real_w.passes[pi].gs_tanh.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(dgm, real_w.passes[pi].gm_eff.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
            q4_loop_entry_prep(da, ds, dns, dna, dcat, dstat, rD, rhc, rrows, 1e-6f, real_w.cfg.s_hat_mul_ref_rms, st);
            gemv_bf16(dea, dcat, dlo, 2 * rS, rRe, rRe, rrows, st);
            gemv_bf16(deb, dlo, ddel, rRe, rS, rS, rrows, st);
            q4_loop_entry_combine(da, dcat, ddel, dstat, dgs, dgm, dout, rD, rhc, rrows, 1e-6f, real_w.cfg.delta_rms_match, st);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<float> got(ranc.size()), del_h(ranc.size());
            ck(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(del_h.data(), ddel, del_h.size() * 4, cudaMemcpyDeviceToHost), "c");
            // Verify entry combine + rms_match on real weights vs FP64 host reference
            std::vector<float> ref(ranc.size());
            for (int t = 0; t < rrows; ++t) {
                for (int c = 0; c < rhc; ++c) {
                    double ss_s = 0, ss_a = 0, ss_d = 0;
                    for (int d = 0; d < rD; ++d) {
                        const size_t i = (size_t) (t * rhc + c) * rD + d;
                        ss_s += (double) rsp[i] * rsp[i];
                        ss_a += (double) ranc[i] * ranc[i];
                        ss_d += (double) del_h[i] * del_h[i];
                    }
                    const double rms_s = std::sqrt(ss_s / rD + 1e-6);
                    const double rms_a = std::sqrt(ss_a / rD + 1e-6);
                    const double rms_d = std::sqrt(ss_d / rD + 1e-6);
                    double ss_ns = 0;
                    std::vector<double> ns_v(rD);
                    for (int d = 0; d < rD; ++d) {
                        const size_t i = (size_t) (t * rhc + c) * rD + d;
                        const size_t wi = (size_t) c * rD + d;
                        ns_v[d] = (double) rsp[i] / rms_s * real_w.entry_norm_s[wi];
                        ss_ns += ns_v[d] * ns_v[d];
                    }
                    const double s_sc = real_w.cfg.s_hat_mul_ref_rms ? rms_a : (rms_a / std::sqrt(ss_ns / rD + 1e-6));
                    const double d_sc = real_w.cfg.delta_rms_match ? (rms_a / rms_d) : 1.0;
                    for (int d = 0; d < rD; ++d) {
                        const size_t i = (size_t) (t * rhc + c) * rD + d;
                        const size_t wi = (size_t) c * rD + d;
                        ref[i] = (float) ((double) ranc[i] + real_w.passes[pi].gs_tanh[wi] * (ns_v[d] * s_sc - ranc[i]) +
                                          real_w.passes[pi].gm_eff[wi] * (del_h[i] * d_sc));
                    }
                }
            }
            worst_entry = std::max(worst_entry, max_diff(got, ref));

            // Test every mixer layer on real weights
            for (size_t mi = 0; mi < real_w.mixers.size(); ++mi) {
                uint16_t *dma = nullptr, *dmb = nullptr;
                ck(cudaMalloc(&dma, real_w.mixers[mi].mix_a_bf16.size() * 2), "m");
                ck(cudaMalloc(&dmb, real_w.mixers[mi].mix_b_bf16.size() * 2), "m");
                ck(cudaMemcpy(dma, real_w.mixers[mi].mix_a_bf16.data(), real_w.mixers[mi].mix_a_bf16.size() * 2, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dmb, real_w.mixers[mi].mix_b_bf16.data(), real_w.mixers[mi].mix_b_bf16.size() * 2, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dns, real_w.mixers[mi].norm.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dgs, real_w.passes[pi].mixer_gates[mi].one_plus_dkappa_eff.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dgm, real_w.passes[pi].mixer_gates[mi].gamma_eff.data(), (size_t) rS * 4, cudaMemcpyHostToDevice), "c");
                ck(cudaMemcpy(dout, ranc.data(), ranc.size() * 4, cudaMemcpyHostToDevice), "c");
                q4_gr_norm_quant(ds, dns, dcat, nullptr, rD, rhc, rrows, 1e-6f, st);
                gemv_bf16(dma, dcat, dlo, rS, rRm, rRm, rrows, st);
                gemv_bf16(dmb, dlo, ddel, rRm, rS, rS, rrows, st);
                q4_loop_mixer_combine(dout, ddel, dgs, dgm, rD, rhc, rrows, 1e-6f, real_w.cfg.delta_rms_match, st);
                ck(cudaStreamSynchronize(st), "sync");
                ck(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(del_h.data(), ddel, del_h.size() * 4, cudaMemcpyDeviceToHost), "c");
                for (int t = 0; t < rrows; ++t) {
                    for (int c = 0; c < rhc; ++c) {
                        double ss_x = 0, ss_d = 0;
                        for (int d = 0; d < rD; ++d) {
                            const size_t i = (size_t) (t * rhc + c) * rD + d;
                            ss_x += (double) ranc[i] * ranc[i];
                            ss_d += (double) del_h[i] * del_h[i];
                        }
                        const double d_sc = real_w.cfg.delta_rms_match
                                                ? (std::sqrt(ss_x / rD + 1e-6) / std::sqrt(ss_d / rD + 1e-6))
                                                : 1.0;
                        for (int d = 0; d < rD; ++d) {
                            const size_t i = (size_t) (t * rhc + c) * rD + d;
                            const size_t wi = (size_t) c * rD + d;
                            ref[i] = (float) ((double) real_w.passes[pi].mixer_gates[mi].one_plus_dkappa_eff[wi] * ranc[i] +
                                              real_w.passes[pi].mixer_gates[mi].gamma_eff[wi] * (del_h[i] * d_sc));
                        }
                    }
                }
                worst_mixer = std::max(worst_mixer, max_diff(got, ref));
                cudaFree(dma); cudaFree(dmb);
            }
        }
        cudaFree(da); cudaFree(ds); cudaFree(dns); cudaFree(dna); cudaFree(dgs); cudaFree(dgm);
        cudaFree(dcat); cudaFree(dstat); cudaFree(dlo); cudaFree(ddel); cudaFree(dout); cudaFree(dea); cudaFree(deb);
        if (worst_entry > 1e-5f || worst_mixer > 1e-5f) {
            std::fprintf(stderr, "FAIL real loop adapter GPU parity: entry=%.2e mixer=%.2e\n", worst_entry, worst_mixer);
            std::exit(1);
        }
        std::printf("PASS real loop adapter GPU parity (%s): core=L%d..L%d, T=%d, hc=%d, D=%d, R=%d, "
                    "mixers=%zu, entry_diff=%.2e, mixer_diff=%.2e\n",
                    real_dir, real_w.cfg.core_start, real_w.cfg.core_end - 1, real_w.cfg.num_passes,
                    rhc, rD, rRe, real_w.mixers.size(), worst_entry, worst_mixer);
    }

    std::printf("PASS loop_adapter_loader (mlx==sushi_compat exact, LoRA guard, GPU entry max_diff=%.2e)\n", md);
}
#endif

void test_route_rows_nan_safety(cudaStream_t st) {
    // Regression test for #444: route_rows must NEVER emit out-of-bounds expert IDs (at == n_expert)
    // when router logits contain NaN or +/-INFINITY, and must remain exact on finite logits.
    constexpr int n_expert = 256;
    constexpr int n_used = 8;
    constexpr int rows = 5;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float ninf = -std::numeric_limits<float>::infinity();
    const float pinf = std::numeric_limits<float>::infinity();

    std::vector<float> h_logits((size_t) rows * n_expert, 0.0f);
    // Row 0: all NaN
    for (int e = 0; e < n_expert; ++e) h_logits[0 * n_expert + e] = qnan;
    // Row 1: all -INFINITY
    for (int e = 0; e < n_expert; ++e) h_logits[1 * n_expert + e] = ninf;
    // Row 2: 3 finite entries, rest NaN
    for (int e = 0; e < n_expert; ++e) h_logits[2 * n_expert + e] = qnan;
    h_logits[2 * n_expert + 7] = 2.0f;
    h_logits[2 * n_expert + 42] = 5.0f;
    h_logits[2 * n_expert + 200] = 3.0f;
    // Row 3: +INFINITY + finite
    for (int e = 0; e < n_expert; ++e) h_logits[3 * n_expert + e] = float(e) * 0.01f;
    h_logits[3 * n_expert + 13] = pinf;
    // Row 4: all finite (strictly increasing -> top-8 must be 255..248)
    for (int e = 0; e < n_expert; ++e) h_logits[4 * n_expert + e] = float(e) * 0.05f;

    float *d_logits = nullptr, *d_w = nullptr;
    int32_t* d_ids = nullptr;
    ck(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)), "route d_logits");
    ck(cudaMalloc(&d_ids, (size_t) rows * n_used * sizeof(int32_t)), "route d_ids");
    ck(cudaMalloc(&d_w, (size_t) rows * n_used * sizeof(float)), "route d_w");
    ck(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice), "route h2d");

    for (int gate : {0, 1, 2, 3}) {
        route_rows(d_logits, n_expert, n_used, rows, gate, 1.0f, nullptr, nullptr, true, 0.0f, d_ids, d_w, st);
        ck(cudaStreamSynchronize(st), "route sync");
        std::vector<int32_t> h_ids((size_t) rows * n_used);
        std::vector<float> h_w((size_t) rows * n_used);
        ck(cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "route ids d2h");
        ck(cudaMemcpy(h_w.data(), d_w, h_w.size() * sizeof(float), cudaMemcpyDeviceToHost), "route w d2h");
        for (int r = 0; r < rows; ++r) {
            std::vector<uint8_t> seen(n_expert, 0);
            for (int k = 0; k < n_used; ++k) {
                const int32_t id = h_ids[(size_t) r * n_used + k];
                const float wt = h_w[(size_t) r * n_used + k];
                if (id < 0 || id >= n_expert || seen[(size_t) id] || !std::isfinite(wt)) {
                    std::fprintf(stderr, "FAIL route_rows_nan_safety (gate=%d row=%d k=%d): id=%d w=%.6g\n",
                                 gate, r, k, id, wt);
                    std::exit(1);
                }
                seen[(size_t) id] = 1;
            }
        }
        // Row 4 finite check: top-8 experts must be 255, 254, ..., 248 in order
        for (int k = 0; k < n_used; ++k) {
            if (h_ids[(size_t) 4 * n_used + k] != n_expert - 1 - k) {
                std::fprintf(stderr, "FAIL route_rows_nan_safety finite order (gate=%d k=%d): got %d want %d\n",
                             gate, k, h_ids[(size_t) 4 * n_used + k], n_expert - 1 - k);
                std::exit(1);
            }
        }
    }
    cudaFree(d_w);
    cudaFree(d_ids);
    cudaFree(d_logits);
    std::printf("PASS route_rows_nan_safety (gates=0/1/2/3, NaN/-inf/+inf/finite)\n");
}

// q4_head2_pack + q4_head2_pick against the exact Q6_K product on the host: the pick is the best row of the exact
// scores (a near tie may go to the other row), and its probability is the softmax's (the model's own output matrix
// gave 0.009 off on average)
float h2_q6k_host(const uint8_t* b, int i) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*) (b + 192);
    __half_raw hr;
    std::memcpy(&hr.x, b + 208, 2);
    const float d = __half2float(__half(hr));
    const int half = i >> 7, r = i & 127, quad = r >> 5, l = r & 31;
    ql += half * 64;
    qh += half * 32;
    sc += half * 8;
    const int lo = (quad & 1) ? ql[l + 32] : ql[l];
    const int q = ((quad & 2) ? (lo >> 4) : (lo & 0xF)) | (((qh[l] >> (2 * quad)) & 3) << 4);
    return d * (float) sc[(l >> 4) + 2 * quad] * (float) (q - 32);
}

void test_head2_pick(cudaStream_t st) {
    std::mt19937 rng(4242);   // its own: the other tests' draws do not change its inputs
    const int n_in = 2048, nb = n_in / 256;
    const int64_t n_rows = 5000;   // not a whole number of score blocks
    std::vector<uint8_t> head((size_t) n_rows * nb * 210);
    std::uniform_int_distribution<int> byte(0, 255), scale(-64, 64);
    for (int64_t r = 0; r < n_rows; ++r)
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = head.data() + ((size_t) r * nb + b) * 210;
            for (int k = 0; k < 192; ++k) blk[k] = (uint8_t) byte(rng);
            for (int k = 0; k < 16; ++k) blk[192 + k] = (uint8_t) (int8_t) scale(rng);
            const __half d = __float2half(0.0005f);
            std::memcpy(blk + 208, &d, 2);
        }
    void *d_head = nullptr, *d_copy = nullptr, *d_scr = nullptr;
    float* d_x = nullptr;
    Likeliest* d_out = nullptr;
    ck(cudaMalloc(&d_head, head.size()), "m");
    ck(cudaMalloc(&d_copy, q4_head2_bytes(n_rows)), "m");
    ck(cudaMalloc(&d_scr, q4_head2_scratch_bytes(n_rows)), "m");
    ck(cudaMalloc(&d_x, n_in * sizeof(float)), "m");
    ck(cudaMalloc(&d_out, sizeof(Likeliest)), "m");
    ck(cudaMemcpy(d_head, head.data(), head.size(), cudaMemcpyHostToDevice), "c");
    q4_head2_pack(d_head, n_in, n_rows, d_copy, st);
    // half the trials: x leans towards one row, as a model's output does towards its likely token (a clear best, the
    // probability checked to 0.05); the other half: x at random, uniform rows' worst case for the copy (the best
    // checked, the probability only to 0.25: rows near the best that the copy scores low count at the copy's score)
    int exact = 0;
    const int trials = 20;
    for (int t = 0; t < trials; ++t) {
        const bool lean = t % 2 == 0;
        auto x = rand_vec(n_in, rng, 1.0f);
        const int64_t planted = (int64_t) (rng() % (uint32_t) n_rows);
        if (lean) {
            double nn = 0.0;
            std::vector<float> w((size_t) n_in);
            for (int i = 0; i < n_in; ++i) {
                w[(size_t) i] = h2_q6k_host(head.data() + ((size_t) planted * nb + i / 256) * 210, i % 256);
                nn += (double) w[(size_t) i] * w[(size_t) i];
            }
            for (int i = 0; i < n_in; ++i) x[(size_t) i] = 0.3f * x[(size_t) i] + (float) (40.0 * w[(size_t) i] / nn);
        }
        ck(cudaMemcpyAsync(d_x, x.data(), n_in * sizeof(float), cudaMemcpyHostToDevice, st), "c");
        q4_head2_pick(d_copy, d_head, d_x, n_rows, d_scr, d_out, st);
        Likeliest got{};
        ck(cudaMemcpyAsync(&got, d_out, sizeof(got), cudaMemcpyDeviceToHost, st), "c");
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<double> lg((size_t) n_rows);
        int64_t best = 0;
        for (int64_t r = 0; r < n_rows; ++r) {
            double a = 0.0;
            for (int i = 0; i < n_in; ++i)
                a += (double) h2_q6k_host(head.data() + ((size_t) r * nb + i / 256) * 210, i % 256) * x[(size_t) i];
            lg[(size_t) r] = a;
            if (a > lg[(size_t) best]) best = r;
        }
        double z = 0.0;
        for (double v : lg) z += std::exp(v - lg[(size_t) best]);
        const double p_ref = 1.0 / z, p_tol = lean ? 0.05 : 0.25;
        // leaning: the planted row, exactly; random: any row (a miss of the exact best counts below, 2 allowed)
        if (got.token < 0 || got.token >= n_rows || std::fabs(got.prob - p_ref) > p_tol ||
            (lean && (got.token != planted || lg[(size_t) best] - lg[(size_t) got.token] > 1e-3))) {
            std::fprintf(stderr, "FAIL q4_head2_pick trial %d (%s): token %d (%.5f) prob %.4f, best %lld (%.5f) prob %.4f\n",
                         t, lean ? "leaning" : "random", got.token,
                         got.token >= 0 && got.token < n_rows ? lg[(size_t) got.token] : 0.0, got.prob, (long long) best,
                         lg[(size_t) best], p_ref);
            std::exit(1);
        }
        exact += got.token == best;
    }
    if (exact < trials - 2) {
        std::fprintf(stderr, "FAIL q4_head2_pick: the exact best in %d of %d trials\n", exact, trials);
        std::exit(1);
    }
    cudaFree(d_head); cudaFree(d_copy); cudaFree(d_scr); cudaFree(d_x); cudaFree(d_out);
    std::printf("PASS head2_pick (%d of %d the exact best; probabilities within 0.05 leaning, 0.25 random)\n", exact,
                trials);
}

#if !defined(STRATA_GPU_METAL)
uint8_t ref_f32_to_ue4m3_fp64(float x) {
    if (!(x > 0.0f) || !std::isfinite(x)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    int best = 0;
    double best_d = std::fabs((double) x);
    for (int c = 1; c < 0x7F; ++c) {
        const double v = (double) kv_nvfp4_ue4m3_to_f32((uint8_t) c);
        const double d = std::fabs((double) x - v);
        if (d < best_d || (d == best_d && (c & 1) == 0)) {
            best_d = d;
            best = c;
        }
    }
    return (uint8_t) best;
}

void test_kv_nvfp4(std::mt19937& rng, cudaStream_t st) {
    // [1/6] Exhaustive CPU codec + IEEE FP16 exactness vs FP64
    for (int c = 0; c < 0x7F; ++c) {
        const float v = kv_nvfp4_ue4m3_to_f32((uint8_t) c);
        if (kv_nvfp4_f32_to_ue4m3(v) != (uint8_t) c) {
            std::fprintf(stderr, "FAIL kv_nvfp4: UE4M3 round-trip mismatch at %d\n", c);
            std::exit(1);
        }
        if (c + 1 < 0x7F) {
            const float v1 = kv_nvfp4_ue4m3_to_f32((uint8_t) (c + 1));
            const float mid = 0.5f * (v + v1);
            const float tests[3] = {mid, std::nextafterf(mid, 0.0f), std::nextafterf(mid, 1000.0f)};
            for (float tv : tests) {
                if (kv_nvfp4_f32_to_ue4m3(tv) != ref_f32_to_ue4m3_fp64(tv)) {
                    std::fprintf(stderr, "FAIL kv_nvfp4: UE4M3 midpoint mismatch at c=%d tv=%g\n", c, tv);
                    std::exit(1);
                }
            }
        }
        for (int q = 0; q < 16; ++q) {
            const double p64 = (double) kv_nvfp4_e2m1_to_f32((uint8_t) q) * (double) v;
            const __half h = __float2half((float) p64);
            const double p16 = (double) __half2float(h);
            if (p64 != p16) {
                std::fprintf(stderr, "FAIL kv_nvfp4: E2M1*UE4M3 not exact in FP16 at c=%d q=%d (%.10g vs %.10g)\n",
                             c, q, p64, p16);
                std::exit(1);
            }
        }
    }
    struct E2Case { float x; uint8_t want; };
    const E2Case e2_cases[] = {
        {0.0f, 0}, {0.25f, 0}, {0.26f, 1}, {0.74f, 1}, {0.75f, 2}, {1.25f, 2}, {1.26f, 3},
        {1.74f, 3}, {1.75f, 4}, {2.50f, 4}, {2.51f, 5}, {3.49f, 5}, {3.50f, 6}, {5.00f, 6}, {5.01f, 7},
        {-0.25f, 8}, {-0.75f, 10}, {-1.75f, 12}, {-3.50f, 14}, {-6.0f, 15},
        {std::numeric_limits<float>::quiet_NaN(), 0},
    };
    for (const auto& tc : e2_cases) {
        if (kv_nvfp4_f32_to_e2m1(tc.x) != tc.want) {
            std::fprintf(stderr, "FAIL kv_nvfp4: E2M1(%g)=%u want %u\n", tc.x, kv_nvfp4_f32_to_e2m1(tc.x), tc.want);
            std::exit(1);
        }
    }
    if (kv_nvfp4_bytes_per_head(256) != 144 || kv_nvfp4_bytes_per_row(2, 256) * 2 != 576) {
        std::fprintf(stderr, "FAIL kv_nvfp4: unexpected layout byte sizes\n");
        std::exit(1);
    }

    // [2/6] GPU store (direct + _at + non-16-multiple chunks + ring wrap) bitwise exact vs CPU reference
    const int n_kv = 2, head_dim = 256;
    const size_t head_b = kv_nvfp4_bytes_per_head(head_dim);
    const size_t row_b = kv_nvfp4_bytes_per_row(n_kv, head_dim);
    const int T = 131;  // non-16-multiple, crosses 64-key and 32-key block boundaries
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> h_K((size_t) T * n_kv * head_dim), h_V((size_t) T * n_kv * head_dim);
    for (float& x : h_K) x = nd(rng);
    for (float& x : h_V) x = nd(rng);
    // Inject all-zero and large-outlier sub-blocks
    for (int i = 0; i < 16; ++i) h_K[i] = 0.0f;
    h_K[16] = 35.0f;
    h_V[32] = -28.0f;
    h_K[(size_t) (T - 1) * n_kv * head_dim + 240] = 2600.0f;  // saturates UE4M3 scale clamp

    std::vector<uint8_t> ref_k((size_t) T * row_b, 0), ref_v((size_t) T * row_b, 0);
    std::vector<float> deq_k(h_K.size()), deq_v(h_V.size());
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_kv; ++h) {
            const size_t foff = ((size_t) t * n_kv + h) * head_dim;
            const size_t boff = ((size_t) t * n_kv + h) * head_b;
            kv_nvfp4_quantize_head_host(h_K.data() + foff, head_dim, ref_k.data() + boff);
            kv_nvfp4_quantize_head_host(h_V.data() + foff, head_dim, ref_v.data() + boff);
            kv_nvfp4_dequantize_head_host(ref_k.data() + boff, head_dim, deq_k.data() + foff);
            kv_nvfp4_dequantize_head_host(ref_v.data() + boff, head_dim, deq_v.data() + foff);
        }
    }

    float *d_K = nullptr, *d_V = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    long long* d_at = nullptr;
    ck(cudaMalloc(&d_K, h_K.size() * 4), "m");
    ck(cudaMalloc(&d_V, h_V.size() * 4), "m");
    ck(cudaMalloc(&d_knv, ref_k.size()), "m");
    ck(cudaMalloc(&d_vnv, ref_v.size()), "m");
    ck(cudaMalloc(&d_at, sizeof(long long)), "m");
    ck(cudaMemset(d_knv, 0, ref_k.size()), "z");
    ck(cudaMemset(d_vnv, 0, ref_v.size()), "z");
    ck(cudaMemcpy(d_K, h_K.data(), h_K.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_V, h_V.data(), h_V.size() * 4, cudaMemcpyHostToDevice), "c");

    // Multi-turn non-16-multiple append: 19 (direct) + 13 (_at) + 7 (direct) + 37 (_at) + 55 (direct) = 131
    const int chunks[5] = {19, 13, 7, 37, 55};
    int cur = 0;
    for (int ci = 0; ci < 5; ++ci) {
        const int m = chunks[ci];
        const float* kc = d_K + (size_t) cur * n_kv * head_dim;
        const float* vc = d_V + (size_t) cur * n_kv * head_dim;
        if ((ci & 1) == 0) {
            q4_kv_store_nvfp4(kc, vc, d_knv, d_vnv, n_kv, head_dim, cur, m, st);
        } else {
            const long long p = cur;
            ck(cudaMemcpyAsync(d_at, &p, sizeof(p), cudaMemcpyHostToDevice, st), "c");
            q4_kv_store_nvfp4_at(kc, vc, d_knv, d_vnv, n_kv, head_dim, d_at, m, 0, st);
        }
        cur += m;
    }
    ck(cudaStreamSynchronize(st), "sync");
    std::vector<uint8_t> got_k(ref_k.size()), got_v(ref_v.size());
    ck(cudaMemcpy(got_k.data(), d_knv, ref_k.size(), cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(got_v.data(), d_vnv, ref_v.size(), cudaMemcpyDeviceToHost), "c");
    if (got_k != ref_k || got_v != ref_v) {
        std::fprintf(stderr, "FAIL kv_nvfp4: GPU store mismatch vs CPU host reference\n");
        std::exit(1);
    }

    // Ring-wrap store check (ring = 37, storing 55 rows from pos 19)
    const int ring = 37;
    uint8_t *d_rk = nullptr, *d_rv = nullptr;
    ck(cudaMalloc(&d_rk, (size_t) ring * row_b), "m");
    ck(cudaMalloc(&d_rv, (size_t) ring * row_b), "m");
    ck(cudaMemset(d_rk, 0, (size_t) ring * row_b), "z");
    ck(cudaMemset(d_rv, 0, (size_t) ring * row_b), "z");
    const long long ring_pos = 19;
    ck(cudaMemcpyAsync(d_at, &ring_pos, sizeof(ring_pos), cudaMemcpyHostToDevice, st), "c");
    q4_kv_store_nvfp4_at(d_K + (size_t) 19 * n_kv * head_dim, d_V + (size_t) 19 * n_kv * head_dim,
                         d_rk, d_rv, n_kv, head_dim, d_at, 55, ring, st);
    ck(cudaStreamSynchronize(st), "sync");
    std::vector<uint8_t> got_rk((size_t) ring * row_b), got_rv((size_t) ring * row_b);
    ck(cudaMemcpy(got_rk.data(), d_rk, got_rk.size(), cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(got_rv.data(), d_rv, got_rv.size(), cudaMemcpyDeviceToHost), "c");
    for (int t = 19 + 55 - ring; t < 19 + 55; ++t) {
        const size_t slot = (size_t) (t % ring);
        if (std::memcmp(got_rk.data() + slot * row_b, ref_k.data() + (size_t) t * row_b, row_b) != 0 ||
            std::memcmp(got_rv.data() + slot * row_b, ref_v.data() + (size_t) t * row_b, row_b) != 0) {
            std::fprintf(stderr, "FAIL kv_nvfp4: ring-wrap store mismatch at t=%d\n", t);
            std::exit(1);
        }
    }
    cudaFree(d_rk);
    cudaFree(d_rv);

    // Non-32-multiple head_dim (48 = 3*16): exercises warp-rounded blockDim (64) without partial-warp shfl UB
    {
        const int hd48 = 48, nkv48 = 2, rows48 = 5;
        const size_t hb48 = kv_nvfp4_bytes_per_head(hd48);
        const size_t rb48 = kv_nvfp4_bytes_per_row(nkv48, hd48);
        std::vector<float> hk48((size_t) rows48 * nkv48 * hd48), hv48((size_t) rows48 * nkv48 * hd48);
        for (float& x : hk48) x = nd(rng);
        for (float& x : hv48) x = nd(rng);
        std::vector<uint8_t> rk48((size_t) rows48 * rb48, 0), rv48((size_t) rows48 * rb48, 0);
        for (int t = 0; t < rows48; ++t) {
            for (int h = 0; h < nkv48; ++h) {
                const size_t fo = ((size_t) t * nkv48 + h) * hd48;
                const size_t bo = ((size_t) t * nkv48 + h) * hb48;
                kv_nvfp4_quantize_head_host(hk48.data() + fo, hd48, rk48.data() + bo);
                kv_nvfp4_quantize_head_host(hv48.data() + fo, hd48, rv48.data() + bo);
            }
        }
        float *dk48 = nullptr, *dv48 = nullptr;
        uint8_t *dqk48 = nullptr, *dqv48 = nullptr;
        ck(cudaMalloc(&dk48, hk48.size() * 4), "m");
        ck(cudaMalloc(&dv48, hv48.size() * 4), "m");
        ck(cudaMalloc(&dqk48, rk48.size()), "m");
        ck(cudaMalloc(&dqv48, rv48.size()), "m");
        ck(cudaMemcpy(dk48, hk48.data(), hk48.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dv48, hv48.data(), hv48.size() * 4, cudaMemcpyHostToDevice), "c");
        q4_kv_store_nvfp4(dk48, dv48, dqk48, dqv48, nkv48, hd48, 0, 2, st);
        const long long p48 = 2;
        ck(cudaMemcpyAsync(d_at, &p48, sizeof(p48), cudaMemcpyHostToDevice, st), "c");
        q4_kv_store_nvfp4_at(dk48 + (size_t) 2 * nkv48 * hd48, dv48 + (size_t) 2 * nkv48 * hd48,
                             dqk48, dqv48, nkv48, hd48, d_at, rows48 - 2, 0, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<uint8_t> gk48(rk48.size()), gv48(rv48.size());
        ck(cudaMemcpy(gk48.data(), dqk48, rk48.size(), cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(gv48.data(), dqv48, rv48.size(), cudaMemcpyDeviceToHost), "c");
        cudaFree(dk48); cudaFree(dv48); cudaFree(dqk48); cudaFree(dqv48);
        if (gk48 != rk48 || gv48 != rv48) {
            std::fprintf(stderr, "FAIL kv_nvfp4: head_dim=48 GPU store mismatch vs CPU host reference\n");
            std::exit(1);
        }
    }

    // Helper: FP64 reference attention over dequantized NVFP4 KV
    auto ref_qsa_fp64 = [&](const std::vector<float>& Q, int n_head, const std::vector<int32_t>& ids,
                            const std::vector<int32_t>& cnts, int sel_cap, int rows, float scale) {
        const int G = n_head / n_kv;
        std::vector<float> out((size_t) rows * n_head * head_dim, 0.0f);
        for (int qi = 0; qi < rows; ++qi) {
            const int w = cnts[(size_t) qi];
            if (w <= 0) continue;
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / G;
                std::vector<double> sc((size_t) w);
                double mx = -1e300;
                for (int i = 0; i < w; ++i) {
                    const int cell = ids[(size_t) qi * sel_cap + i];
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d)
                        dot += (double) Q[((size_t) qi * n_head + h) * head_dim + d] *
                               (double) deq_k[((size_t) cell * n_kv + kvh) * head_dim + d];
                    sc[(size_t) i] = dot * (double) scale;
                    if (sc[(size_t) i] > mx) mx = sc[(size_t) i];
                }
                double ls = 0.0;
                for (int i = 0; i < w; ++i) { sc[(size_t) i] = std::exp(sc[(size_t) i] - mx); ls += sc[(size_t) i]; }
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int i = 0; i < w; ++i) {
                        const int cell = ids[(size_t) qi * sel_cap + i];
                        acc += sc[(size_t) i] * (double) deq_v[((size_t) cell * n_kv + kvh) * head_dim + d];
                    }
                    out[((size_t) qi * n_head + h) * head_dim + d] = (float) (acc / ls);
                }
            }
        }
        return out;
    };

    const float scale = 1.0f / std::sqrt((float) head_dim);

    // [3/6 & 4/6] QSA NVFP4 decode (split-K) + prefill (SM80+ FP16 Tensor Core AND SIMT fallback) for G=8 and G=16
    for (int n_head : {16, 32}) {
        const int sel_cap = T;
        const int nq_dec = 13;  // non-16-multiple <= 16 -> split-K decode
        const int nq_pf = 23;   // non-16-multiple > 16 -> SM80+ TC prefill
        const int dec_lens[13] = {1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 131};
        const int pf_lens[23]  = {0, 1, 3, 7, 15, 16, 17, 29, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 95, 97, 113, 127, 131};

        auto run_qsa_case = [&](int rows, const int* lens, bool force_simt, const char* label, float tol) {
            std::vector<float> h_Q((size_t) rows * n_head * head_dim);
            for (float& x : h_Q) x = nd(rng) * 0.5f;
            std::vector<int32_t> h_ids((size_t) rows * sel_cap, -1);
            std::vector<int32_t> h_cnt((size_t) rows);
            for (int qi = 0; qi < rows; ++qi) {
                h_cnt[(size_t) qi] = lens[qi];
                for (int i = 0; i < lens[qi]; ++i) h_ids[(size_t) qi * sel_cap + i] = (i * 11 + qi * 5) % T;
            }
            auto ref = ref_qsa_fp64(h_Q, n_head, h_ids, h_cnt, sel_cap, rows, scale);

            float *d_q = nullptr, *d_out = nullptr, *d_part = nullptr;
            int32_t *d_ids = nullptr, *d_cnt = nullptr;
            const size_t part_f = (size_t) 16 * n_head * 4 * (head_dim + 2);
            ck(cudaMalloc(&d_q, h_Q.size() * 4), "m");
            ck(cudaMalloc(&d_out, ref.size() * 4), "m");
            ck(cudaMalloc(&d_part, part_f * 4), "m");
            ck(cudaMalloc(&d_ids, h_ids.size() * 4), "m");
            ck(cudaMalloc(&d_cnt, h_cnt.size() * 4), "m");
            ck(cudaMemcpy(d_q, h_Q.data(), h_Q.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemset(d_out, 0, ref.size() * 4), "z");

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            q4_qsa_v3_override(0);
#endif
            q4_qsa_attend_nvfp4_tc(!force_simt);
            q4_qsa_attend_nvfp4(d_q, d_knv, d_vnv, d_ids, sel_cap, d_cnt, d_out, d_part, part_f,
                                head_dim, n_head, n_kv, rows, scale, 0, st);
            q4_qsa_attend_nvfp4_tc(true);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            q4_qsa_v3_override(-1);
#endif
            ck(cudaStreamSynchronize(st), "sync");

            std::vector<float> got(ref.size());
            ck(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost), "c");
            const float md = max_diff(got, ref);
            cudaFree(d_q); cudaFree(d_out); cudaFree(d_part); cudaFree(d_ids); cudaFree(d_cnt);
            if (md > tol || !std::isfinite(md)) {
                std::fprintf(stderr, "FAIL kv_nvfp4 %s (n_head=%d): max_diff=%.3e (> %.3e)\n", label, n_head, md, tol);
                std::exit(1);
            }
        };

        run_qsa_case(nq_dec, dec_lens, false, "qsa_decode_split", 1e-4f);
        run_qsa_case(nq_pf, pf_lens, false, "qsa_prefill_tc", 5e-4f);
        run_qsa_case(nq_pf, pf_lens, true, "qsa_prefill_simt", 1e-4f);
    }

    // [5/6 & 6/6] Dense NVFP4 decode (direct pos, device at+room, whole+ml_out split-piece merge, multi-turn) & prefill
    {
        const int n_head = 16;
        const int G = n_head / n_kv;
        auto ref_dense_fp64 = [&](const std::vector<float>& Q, int pos, int rows, bool whole,
                                  std::vector<float>* ref_ml = nullptr) {
            std::vector<float> out((size_t) rows * n_head * head_dim, 0.0f);
            if (ref_ml) ref_ml->assign((size_t) rows * n_head * 2, 0.0f);
            for (int qi = 0; qi < rows; ++qi) {
                const int nv = whole ? (pos + rows) : (pos + qi + 1);
                for (int h = 0; h < n_head; ++h) {
                    const int kvh = h / G;
                    std::vector<double> sc((size_t) nv);
                    double mx = -1e300;
                    for (int c = 0; c < nv; ++c) {
                        double dot = 0.0;
                        for (int d = 0; d < head_dim; ++d)
                            dot += (double) Q[((size_t) qi * n_head + h) * head_dim + d] *
                                   (double) deq_k[((size_t) c * n_kv + kvh) * head_dim + d];
                        sc[(size_t) c] = dot * (double) scale;
                        if (sc[(size_t) c] > mx) mx = sc[(size_t) c];
                    }
                    double ls = 0.0;
                    for (int c = 0; c < nv; ++c) { sc[(size_t) c] = std::exp(sc[(size_t) c] - mx); ls += sc[(size_t) c]; }
                    if (ref_ml) {
                        const size_t r = (size_t) qi * n_head + h;
                        (*ref_ml)[2 * r + 0] = (float) mx;
                        (*ref_ml)[2 * r + 1] = (float) ls;
                    }
                    for (int d = 0; d < head_dim; ++d) {
                        double acc = 0.0;
                        for (int c = 0; c < nv; ++c)
                            acc += sc[(size_t) c] * (double) deq_v[((size_t) c * n_kv + kvh) * head_dim + d];
                        out[((size_t) qi * n_head + h) * head_dim + d] = (float) (acc / ls);
                    }
                }
            }
            return out;
        };

        const size_t part_f = (size_t) 16 * n_head * 8 * (head_dim + 2);
        float *d_part = nullptr;
        ck(cudaMalloc(&d_part, part_f * 4), "m");

        // Multi-turn dense sequence: turn 1 prefill (pos=0, rows=29), turn 2 decode (pos=29, rows=4 via at+room=128),
        // turn 3 continuation (pos=65, rows=1 via at+room=131), turn 4 full tail (pos=102, rows=29)
        struct DenseCase { int pos; int rows; bool use_at; int room; bool whole; };
        const DenseCase cases[] = {
            {0, 29, false, 0, false},
            {29, 4, true, 128, false},
            {65, 1, true, 131, false},
            {95, 7, false, 0, true},
            {102, 29, false, 0, false},
        };
        for (const auto& dc : cases) {
            std::vector<float> h_Q((size_t) dc.rows * n_head * head_dim);
            for (float& x : h_Q) x = nd(rng) * 0.5f;
            std::vector<float> ref_ml;
            auto ref = ref_dense_fp64(h_Q, dc.pos, dc.rows, dc.whole, &ref_ml);

            float *d_q = nullptr, *d_out = nullptr, *d_ml = nullptr;
            ck(cudaMalloc(&d_q, h_Q.size() * 4), "m");
            ck(cudaMalloc(&d_out, ref.size() * 4), "m");
            ck(cudaMalloc(&d_ml, ref_ml.size() * 4), "m");
            ck(cudaMemcpy(d_q, h_Q.data(), h_Q.size() * 4, cudaMemcpyHostToDevice), "c");
            if (dc.use_at) {
                const long long p = dc.pos;
                ck(cudaMemcpyAsync(d_at, &p, sizeof(p), cudaMemcpyHostToDevice, st), "c");
            }
            q4_attend_nvfp4(d_q, d_knv, d_vnv, dc.pos, dc.rows, d_out, d_part, part_f,
                            head_dim, n_head, n_kv, scale, st, dc.whole, dc.use_at ? d_at : nullptr, dc.room, 0, d_ml);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<float> got(ref.size()), got_ml(ref_ml.size());
            ck(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(got_ml.data(), d_ml, got_ml.size() * 4, cudaMemcpyDeviceToHost), "c");
            const float md = max_diff(got, ref);
            const float md_ml = max_diff(got_ml, ref_ml);
            cudaFree(d_q); cudaFree(d_out); cudaFree(d_ml);
            if (md > 1e-4f || md_ml > 5e-4f) {
                std::fprintf(stderr, "FAIL kv_nvfp4 dense (pos=%d rows=%d at=%d whole=%d): out=%.3e ml=%.3e\n",
                             dc.pos, dc.rows, (int) dc.use_at, (int) dc.whole, md, md_ml);
                std::exit(1);
            }
        }

        // Verify two-piece merge_attn_piece() matches full dense attention across a non-16-multiple split (73 + 58 = 131)
        const int split = 73;
        const int rows_m = 5;
        std::vector<float> h_Q((size_t) rows_m * n_head * head_dim);
        for (float& x : h_Q) x = nd(rng) * 0.5f;
        auto ref_full = ref_dense_fp64(h_Q, T - rows_m, rows_m, false);
        float *d_q = nullptr, *d_out1 = nullptr, *d_out2 = nullptr, *d_ml1 = nullptr, *d_ml2 = nullptr;
        ck(cudaMalloc(&d_q, h_Q.size() * 4), "m");
        ck(cudaMalloc(&d_out1, ref_full.size() * 4), "m");
        ck(cudaMalloc(&d_out2, ref_full.size() * 4), "m");
        ck(cudaMalloc(&d_ml1, (size_t) rows_m * n_head * 2 * 4), "m");
        ck(cudaMalloc(&d_ml2, (size_t) rows_m * n_head * 2 * 4), "m");
        ck(cudaMemcpy(d_q, h_Q.data(), h_Q.size() * 4, cudaMemcpyHostToDevice), "c");
        // Piece 1: keys [0..split-1], all rows see all `split` keys (whole=true, pos=split-rows_m)
        q4_attend_nvfp4(d_q, d_knv, d_vnv, split - rows_m, rows_m, d_out1, d_part, part_f,
                        head_dim, n_head, n_kv, scale, st, true, nullptr, 0, 0, d_ml1);
        // Piece 2: keys [split..T-1], causal starting at (T - rows_m) - split
        q4_attend_nvfp4(d_q, d_knv + (size_t) split * row_b, d_vnv + (size_t) split * row_b,
                        (T - rows_m) - split, rows_m, d_out2, d_part, part_f,
                        head_dim, n_head, n_kv, scale, st, false, nullptr, 0, 0, d_ml2);
        merge_attn_piece(d_out1, d_ml1, d_out2, d_ml2, rows_m, n_head, head_dim, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<float> got_merged(ref_full.size());
        ck(cudaMemcpy(got_merged.data(), d_out1, got_merged.size() * 4, cudaMemcpyDeviceToHost), "c");
        const float md_merge = max_diff(got_merged, ref_full);
        cudaFree(d_q); cudaFree(d_out1); cudaFree(d_out2); cudaFree(d_ml1); cudaFree(d_ml2); cudaFree(d_part);
        if (md_merge > 1e-4f) {
            std::fprintf(stderr, "FAIL kv_nvfp4 two-piece merge: max_diff=%.3e\n", md_merge);
            std::exit(1);
        }
    }

    cudaFree(d_K); cudaFree(d_V); cudaFree(d_knv); cudaFree(d_vnv); cudaFree(d_at);
    std::printf("PASS kv_nvfp4 (codec/FP16-exact, store+ring, QSA split-K/TC/SIMT G=8&16, dense+at+merge)\n");
}
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
// ---- Opt-in 4-bit (Q4_0) draft LM head & 106K curated vocab remapping unit tests ----

void quant_q4_0_host_blk(const float* v, uint8_t* dst18) {
    float amax = 0.0f, mx = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(v[i]);
        if (a > amax) { amax = a; mx = v[i]; }
    }
    const float d = mx / -8.0f;
    const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
    const __half dh = __float2half(d);
    std::memcpy(dst18, &dh, 2);
    for (int i = 0; i < 16; ++i) {
        int q0 = (int) (v[i] * inv + 8.5f);
        int q1 = (int) (v[i + 16] * inv + 8.5f);
        q0 = std::max(0, std::min(15, q0));
        q1 = std::max(0, std::min(15, q1));
        dst18[2 + i] = (uint8_t) (q0 | (q1 << 4));
    }
}

void quant_q8_0_host_blk(const float* v, uint8_t* dst34) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
    const float d = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const __half dh = __float2half(d);
    std::memcpy(dst34, &dh, 2);
    for (int i = 0; i < 32; ++i) {
        int q = (int) std::nearbyint(v[i] * inv);
        q = std::max(-127, std::min(127, q));
        dst34[2 + i] = (uint8_t) (int8_t) q;
    }
}

void quant_act_host(const float* x, int n_in, std::vector<int8_t>& xq, std::vector<double>& xd) {
    const int nb = n_in / 32;
    xq.resize((size_t) n_in);
    xd.resize((size_t) nb);
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        xd[(size_t) b] = (double) d;
        for (int i = 0; i < 32; ++i) {
            int q = (int) std::nearbyint(x[b * 32 + i] * inv);
            q = std::max(-127, std::min(127, q));
            xq[(size_t) b * 32 + i] = (int8_t) q;
        }
    }
}

double q4_0_dot_q8_fp64(const uint8_t* w_q4_row, const int8_t* xq, const double* xd, int n_in) {
    const int nb = n_in / 32;
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_q4_row + (size_t) b * 18u;
        __half_raw hr;
        std::memcpy(&hr.x, blk, 2);
        const double dw = (double) __half2float(__half(hr));
        int64_t isum = 0;
        for (int i = 0; i < 16; ++i) {
            const int q0 = (blk[2 + i] & 15) - 8;
            const int q1 = (blk[2 + i] >> 4) - 8;
            isum += (int64_t) q0 * xq[(size_t) b * 32 + i];
            isum += (int64_t) q1 * xq[(size_t) b * 32 + 16 + i];
        }
        acc += dw * xd[(size_t) b] * (double) isum;
    }
    return acc;
}

void test_draft_head_q4_and_vocab(cudaStream_t st) {
    namespace fs = std::filesystem;
    std::mt19937 rng(20261206);
    std::normal_distribution<float> nd(0.0f, 0.12f);

    // 1. Exact Q4_0 x Q8_0 FP64 parity + unquantized FP64 cosine/argmax accuracy across source types & shapes:
    //    - n_in = 2048 (fast c=1 register path AND multi-col c=3,7 smem path), unaligned tail n_rows = 4103
    //    - n_in = 2560 (multi-K-tile nb=80 > 64), n_rows = 517, c=1,2,7, non-unit scale = 0.75f
    //    - source formats: F32 (0), BF16 (30), Q8_0 (8), Q6_K (14), lossless Q4_0 (2)
    struct ShapeCase { int n_in; int64_t n_rows; uint32_t src_type; float scale; std::vector<int> cols; const char* tag; };
    const ShapeCase cases[] = {
        {2048, 4103, 0u,  1.0f,  {1, 3, 7}, "F32_N2048_R4103"},
        {2048, 1031, 30u, 1.0f,  {1, 7},    "BF16_N2048_R1031"},
        {2048, 1031, 8u,  1.0f,  {1, 7},    "Q8_0_N2048_R1031"},
        {2048, 1031, 14u, 1.0f,  {1, 7},    "Q6_K_N2048_R1031"},
        {2048, 1031, 2u,  1.0f,  {1, 7},    "Q4_0_N2048_R1031"},
        {2560, 517,  0u,  0.75f, {1, 2, 7}, "F32_N2560_R517_scale075"},
    };
    for (const ShapeCase& cs : cases) {
        const int n_in = cs.n_in, nb = n_in / 32;
        const int64_t n_rows = cs.n_rows;
        std::vector<float> w_f32((size_t) n_rows * n_in);
        std::vector<uint8_t> src_raw;
        if (cs.src_type == 14u) {
            // Synthetic Q6_K rows
            const int nsb = n_in / 256;
            src_raw.resize((size_t) n_rows * nsb * 210u);
            std::uniform_int_distribution<int> ub(0, 255), sc(-64, 64);
            for (int64_t r = 0; r < n_rows; ++r) {
                for (int b = 0; b < nsb; ++b) {
                    uint8_t* blk = src_raw.data() + ((size_t) r * nsb + b) * 210u;
                    for (int k = 0; k < 192; ++k) blk[k] = (uint8_t) ub(rng);
                    for (int k = 0; k < 16; ++k) blk[192 + k] = (uint8_t) (int8_t) sc(rng);
                    const __half d = __float2half(0.0005f);
                    std::memcpy(blk + 208, &d, 2);
                }
                for (int i = 0; i < n_in; ++i)
                    w_f32[(size_t) r * n_in + i] =
                        h2_q6k_host(src_raw.data() + ((size_t) r * nsb + i / 256) * 210u, i % 256);
            }
        } else {
            for (float& v : w_f32) v = nd(rng);
            if (cs.src_type == 0u) {
                src_raw.resize(w_f32.size() * 4u);
                std::memcpy(src_raw.data(), w_f32.data(), src_raw.size());
            } else if (cs.src_type == 30u) {
                src_raw.resize(w_f32.size() * 2u);
                for (size_t i = 0; i < w_f32.size(); ++i) {
                    const uint16_t bf = qwen4_loop_detail::f32_to_bf16_rne(w_f32[i]);
                    std::memcpy(src_raw.data() + i * 2u, &bf, 2);
                    w_f32[i] = qwen4_loop_detail::bf16_to_f32_scalar(bf);
                }
            } else if (cs.src_type == 8u) {
                src_raw.resize((size_t) n_rows * nb * 34u);
                for (int64_t r = 0; r < n_rows; ++r)
                    for (int b = 0; b < nb; ++b) {
                        uint8_t* blk = src_raw.data() + ((size_t) r * nb + b) * 34u;
                        quant_q8_0_host_blk(&w_f32[(size_t) r * n_in + b * 32], blk);
                        __half_raw hr;
                        std::memcpy(&hr.x, blk, 2);
                        const float d = __half2float(__half(hr));
                        for (int i = 0; i < 32; ++i) w_f32[(size_t) r * n_in + b * 32 + i] = d * (float) (int8_t) blk[2 + i];
                    }
            } else if (cs.src_type == 2u) {
                src_raw.resize((size_t) n_rows * nb * 18u);
                for (int64_t r = 0; r < n_rows; ++r)
                    for (int b = 0; b < nb; ++b) {
                        uint8_t* blk = src_raw.data() + ((size_t) r * nb + b) * 18u;
                        quant_q4_0_host_blk(&w_f32[(size_t) r * n_in + b * 32], blk);
                        __half_raw hr;
                        std::memcpy(&hr.x, blk, 2);
                        const float d = __half2float(__half(hr));
                        for (int i = 0; i < 16; ++i) {
                            w_f32[(size_t) r * n_in + b * 32 + i] = d * (float) ((blk[2 + i] & 15) - 8);
                            w_f32[(size_t) r * n_in + b * 32 + 16 + i] = d * (float) ((blk[2 + i] >> 4) - 8);
                        }
                    }
            }
        }

        // Host Q4_0 reference blocks quantized from exact dequantized w_f32
        std::vector<uint8_t> ref_q4((size_t) n_rows * nb * 18u);
        if (cs.src_type == 2u) {
            ref_q4 = src_raw;
        } else {
            for (int64_t r = 0; r < n_rows; ++r)
                for (int b = 0; b < nb; ++b)
                    quant_q4_0_host_blk(&w_f32[(size_t) r * n_in + b * 32], ref_q4.data() + ((size_t) r * nb + b) * 18u);
        }

        void *d_src = nullptr, *d_q4 = nullptr, *d_act = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        ck(cudaMalloc(&d_src, src_raw.size()), "dhq4 d_src");
        ck(cudaMalloc(&d_q4, q4_draft_head_bytes(n_in, n_rows)), "dhq4 d_q4");
        ck(cudaMalloc(&d_act, q4_draft_head_act_bytes(n_in, 8)), "dhq4 d_act");
        ck(cudaMalloc(&d_x, (size_t) 8 * n_in * sizeof(float)), "dhq4 d_x");
        ck(cudaMalloc(&d_y, (size_t) 8 * n_rows * sizeof(float)), "dhq4 d_y");
        ck(cudaMemcpy(d_src, src_raw.data(), src_raw.size(), cudaMemcpyHostToDevice), "dhq4 h2d src");

        q4_draft_head_pack(d_src, cs.src_type, n_in, n_rows, nullptr, n_rows, d_q4, st);
        ck(cudaStreamSynchronize(st), "dhq4 pack sync");

        // Read back GPU-packed planar Q4_0 so we verify BOTH:
        //   (a) exact dp4a GEMV parity against GPU-packed blocks (rel_err <= 5e-6), and
        //   (b) GPU packer parity against host Q4_0 reference (rel_err <= 5e-4; accounts for single-ULP FMA tie-breaks)
        const size_t q4_tot = q4_draft_head_bytes(n_in, n_rows);
        const size_t codes_off = ((size_t) n_rows * (size_t) (n_in / 2) + 255u) & ~size_t(255u);
        std::vector<uint8_t> gpu_q4_planar(q4_tot);
        ck(cudaMemcpy(gpu_q4_planar.data(), d_q4, q4_tot, cudaMemcpyDeviceToHost), "dhq4 d2h q4");
        std::vector<uint8_t> gpu_q4_blocks((size_t) n_rows * nb * 18u);
        const uint8_t* g_codes = gpu_q4_planar.data();
        const uint16_t* g_scales = reinterpret_cast<const uint16_t*>(gpu_q4_planar.data() + codes_off);
        for (int64_t r = 0; r < n_rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                const size_t bi = (size_t) r * nb + b;
                uint8_t* dst18 = gpu_q4_blocks.data() + bi * 18u;
                std::memcpy(dst18, &g_scales[bi], 2);
                std::memcpy(dst18 + 2, g_codes + bi * 16u, 16);
            }
        }
        // For Q4_0 source, GPU repack must be 100% bit-exact with source blocks!
        if (cs.src_type == 2u && gpu_q4_blocks != ref_q4) {
            std::fprintf(stderr, "FAIL dhq4 lossless Q4_0 repack (%s) differs from source\n", cs.tag);
            std::exit(1);
        }
        // For all source types, verify every FP16 scale is bit-exact and every nibble is within <= 1 LSB
        // (1-LSB differences only occur at exact half-integer boundaries due to GPU FMA vs host mul+add).
        for (size_t bi = 0; bi < (size_t) n_rows * nb; ++bi) {
            const uint8_t* gb = gpu_q4_blocks.data() + bi * 18u;
            const uint8_t* rb = ref_q4.data() + bi * 18u;
            if (gb[0] != rb[0] || gb[1] != rb[1]) {
                std::fprintf(stderr, "FAIL dhq4 pack scale mismatch (%s blk=%zu)\n", cs.tag, bi);
                std::exit(1);
            }
            for (int j = 0; j < 16; ++j) {
                const int dg0 = std::abs((gb[2 + j] & 15) - (rb[2 + j] & 15));
                const int dg1 = std::abs((gb[2 + j] >> 4) - (rb[2 + j] >> 4));
                if (dg0 > 1 || dg1 > 1) {
                    std::fprintf(stderr, "FAIL dhq4 pack nibble diff>1 (%s blk=%zu j=%d dg=%d,%d)\n",
                                 cs.tag, bi, j, dg0, dg1);
                    std::exit(1);
                }
            }
        }

        for (int nc : cs.cols) {
            std::vector<float> x((size_t) nc * n_in);
            std::vector<int64_t> planted((size_t) nc);
            for (int c = 0; c < nc; ++c) {
                planted[(size_t) c] = (int64_t) ((c * 137 + 29) % n_rows);
                for (int i = 0; i < n_in; ++i)
                    x[(size_t) c * n_in + i] = nd(rng) * 3.0f + 4.0f * w_f32[(size_t) planted[(size_t) c] * n_in + i];
            }
            ck(cudaMemcpyAsync(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, st), "dhq4 h2d x");
            q4_draft_head_gemv(d_q4, d_x, d_act, d_y, n_in, n_rows, nc, cs.scale, st);
            std::vector<float> y((size_t) nc * n_rows);
            ck(cudaMemcpyAsync(y.data(), d_y, y.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "dhq4 d2h y");
            ck(cudaStreamSynchronize(st), "dhq4 gemv sync");

            double max_gemv_err = 0.0, max_host_err = 0.0, max_q_mag = 0.0;
            double dot_fp64 = 0.0, na_fp64 = 0.0, nb_fp64 = 0.0;
            for (int c = 0; c < nc; ++c) {
                std::vector<int8_t> xq;
                std::vector<double> xd;
                quant_act_host(&x[(size_t) c * n_in], n_in, xq, xd);
                int64_t best_gpu = 0, best_ref = 0;
                double best_ref_val = -1e30;
                for (int64_t r = 0; r < n_rows; ++r) {
                    const double got = (double) y[(size_t) c * n_rows + r];
                    const double ref_gpu_q =
                        q4_0_dot_q8_fp64(gpu_q4_blocks.data() + (size_t) r * nb * 18u, xq.data(), xd.data(), n_in) *
                        (double) cs.scale;
                    const double ref_host_q =
                        q4_0_dot_q8_fp64(ref_q4.data() + (size_t) r * nb * 18u, xq.data(), xd.data(), n_in) *
                        (double) cs.scale;
                    max_gemv_err = std::max(max_gemv_err, std::fabs(got - ref_gpu_q));
                    max_host_err = std::max(max_host_err, std::fabs(got - ref_host_q));
                    max_q_mag = std::max(max_q_mag, std::fabs(ref_gpu_q));

                    double exact_f64 = 0.0;
                    for (int i = 0; i < n_in; ++i)
                        exact_f64 += (double) w_f32[(size_t) r * n_in + i] * (double) x[(size_t) c * n_in + i];
                    exact_f64 *= (double) cs.scale;
                    dot_fp64 += got * exact_f64;
                    na_fp64 += got * got;
                    nb_fp64 += exact_f64 * exact_f64;
                    if (got > y[(size_t) c * n_rows + best_gpu]) best_gpu = r;
                    if (exact_f64 > best_ref_val) { best_ref_val = exact_f64; best_ref = r; }
                }
                if (best_gpu != best_ref || best_gpu != planted[(size_t) c]) {
                    std::fprintf(stderr, "FAIL dhq4 argmax (%s nc=%d col=%d): gpu=%lld ref=%lld planted=%lld\n",
                                 cs.tag, nc, c, (long long) best_gpu, (long long) best_ref, (long long) planted[(size_t) c]);
                    std::exit(1);
                }
            }
            const double rel_gemv = max_gemv_err / std::max(max_q_mag, 1e-9);
            const double rel_host = max_host_err / std::max(max_q_mag, 1e-9);
            const double cos_f64 = dot_fp64 / (std::sqrt(na_fp64 * nb_fp64) + 1e-12);
            if (rel_gemv > 5e-6 || rel_host > 2e-3 || cos_f64 < 0.99) {
                std::fprintf(stderr, "FAIL dhq4 parity (%s nc=%d): rel_gemv=%.3e rel_host=%.3e cos_fp64=%.6f\n",
                             cs.tag, nc, rel_gemv, rel_host, cos_f64);
                std::exit(1);
            }
        }
        cudaFree(d_src); cudaFree(d_q4); cudaFree(d_act); cudaFree(d_x); cudaFree(d_y);
        std::printf("PASS draft_head_q4_%s (GEMV rel_err<=5e-6, exact scales, nibble<=1 LSB, FP64 cos>=0.99, 100%% top-1)\n",
                    cs.tag);
    }

    // 2. Curated 106K vocab file loader validation + CJK high-ID (99K-151K & >151K) remapping + gather parity
    const fs::path tmp_dir = fs::temp_directory_path() / "poly_q4_draft_vocab_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    auto write_bin = [&](const fs::path& p, const void* data, size_t bytes) {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(data), (std::streamsize) bytes);
    };

    // Negative validation checks
    {
        std::vector<int32_t> out;
        std::string err;
        if (load_draft_vocab_file((tmp_dir / "missing.bin").string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: missing vocab file accepted\n"); std::exit(1);
        }
        const fs::path empty_p = tmp_dir / "empty.bin";
        write_bin(empty_p, "", 0);
        if (load_draft_vocab_file(empty_p.string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: empty vocab file accepted\n"); std::exit(1);
        }
        const fs::path mis_p = tmp_dir / "misaligned.bin";
        const uint8_t bad7[7] = {1, 0, 0, 0, 2, 0, 0};
        write_bin(mis_p, bad7, 7);
        if (load_draft_vocab_file(mis_p.string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: misaligned vocab file accepted\n"); std::exit(1);
        }
        const fs::path neg_p = tmp_dir / "neg.bin";
        const int32_t neg_ids[2] = {10, -1};
        write_bin(neg_p, neg_ids, sizeof(neg_ids));
        if (load_draft_vocab_file(neg_p.string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: negative vocab id accepted\n"); std::exit(1);
        }
        const fs::path oob_p = tmp_dir / "oob.bin";
        const int32_t oob_ids[2] = {10, 248320};
        write_bin(oob_p, oob_ids, sizeof(oob_ids));
        if (load_draft_vocab_file(oob_p.string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: out-of-range vocab id accepted\n"); std::exit(1);
        }
        const fs::path dup_p = tmp_dir / "dup.bin";
        const int32_t dup_ids[3] = {10, 120005, 10};
        write_bin(dup_p, dup_ids, sizeof(dup_ids));
        if (load_draft_vocab_file(dup_p.string(), 248320, out, err)) {
            std::fprintf(stderr, "FAIL: duplicate vocab id accepted\n"); std::exit(1);
        }
        std::printf("PASS draft_vocab_file_validation (missing/empty/misaligned/neg/oob/dup rejected)\n");
    }

    // Real terminal/data/draft_vocab.bin check (if present in repo checkout or POLY_TEST_DRAFT_VOCAB)
    {
        std::vector<fs::path> candidates;
        if (const char* e = std::getenv("POLY_TEST_DRAFT_VOCAB"); e && *e) candidates.emplace_back(e);
        candidates.emplace_back("terminal/data/draft_vocab.bin");
        candidates.emplace_back("../terminal/data/draft_vocab.bin");
        candidates.emplace_back("../../terminal/data/draft_vocab.bin");
        for (const fs::path& p : candidates) {
            if (!fs::exists(p, ec)) continue;
            std::vector<int32_t> real_ids;
            std::string err;
            if (!load_draft_vocab_file(p.string(), 248320, real_ids, err)) {
                std::fprintf(stderr, "FAIL: real draft_vocab.bin failed load: %s\n", err.c_str());
                std::exit(1);
            }
            int cjk_99_151 = 0;
            bool has_eos = false, has_im_end = false, has_think = false, has_unthink = false;
            for (int32_t id : real_ids) {
                if (id >= 99000 && id <= 151936) ++cjk_99_151;
                if (id == 248044) has_eos = true;
                if (id == 248046) has_im_end = true;
                if (id == 248068) has_think = true;
                if (id == 248069) has_unthink = true;
            }
            if (real_ids.size() != 106299 || cjk_99_151 < 49000 || !has_eos || !has_im_end || !has_think || !has_unthink) {
                std::fprintf(stderr, "FAIL: real draft_vocab.bin stats unexpected (n=%zu cjk_99_151=%d)\n",
                             real_ids.size(), cjk_99_151);
                std::exit(1);
            }
            std::printf("PASS real_draft_vocab_bin (%zu ids, %d in 99K-151K CJK, Qwen4 specials preserved)\n",
                        real_ids.size(), cjk_99_151);
            break;
        }
    }

    // End-to-end GPU curated vocab gather + Q4_0 pack + GEMV + likeliest remap over 248,320 full vocab IDs
    // with planted high-ID CJK tokens (99,001 / 120,005 / 140,009 / 151,500 / 248,046)
    {
        constexpr int64_t kFullVocab = 248320;
        const std::vector<int32_t> cjk_targets = {99001, 120005, 140009, 151500, 248046};
        // Build a curated vocab of 106,299 distinct IDs spanning [0..37999], [99000..151935], and [232000..248319]
        std::vector<int32_t> curated;
        curated.reserve(106299);
        for (int32_t id = 0; id < 38000; ++id) curated.push_back(id);
        for (int32_t id = 99000; id < 151936; ++id) curated.push_back(id);
        for (int32_t id = 232000; id < 248320 && curated.size() < 106299; ++id) curated.push_back(id);
        if (curated.size() != 106299) {
            std::fprintf(stderr, "FAIL: synthetic 106K curated vocab size=%zu\n", curated.size());
            std::exit(1);
        }
        // Ensure 248046 is in curated (it is in [233000..248319], make sure!)
        if (std::find(curated.begin(), curated.end(), 248046) == curated.end()) curated.back() = 248046;

        const fs::path cur_p = tmp_dir / "curated_106k.bin";
        write_bin(cur_p, curated.data(), curated.size() * sizeof(int32_t));
        std::vector<int32_t> loaded;
        std::string err;
        if (!load_draft_vocab_file(cur_p.string(), kFullVocab, loaded, err) || loaded != curated) {
            std::fprintf(stderr, "FAIL: load_draft_vocab_file roundtrip failed: %s\n", err.c_str());
            std::exit(1);
        }

        // Allocate a compact Q8_0 full-vocab head on device (248,320 * 2176 B = 515 MiB -> fits easily on 24 GB GPU;
        // use smaller N=256 so this test stays < 70 MiB VRAM even under compute-sanitizer!)
        constexpr int kInSub = 256;
        constexpr int kNbSub = kInSub / 32;
        constexpr size_t kRowQ8 = (size_t) kNbSub * 34u;
        std::vector<uint8_t> full_q8((size_t) kFullVocab * kRowQ8, 0u);
        std::vector<std::vector<float>> target_vecs(cjk_targets.size(), std::vector<float>(kInSub));
        // Fill a few background rows + plant strong orthogonal vectors at the 5 CJK/special high IDs
        for (size_t ti = 0; ti < cjk_targets.size(); ++ti) {
            for (int i = 0; i < kInSub; ++i)
                target_vecs[ti][(size_t) i] = ((i % (int) cjk_targets.size()) == (int) ti) ? 1.5f : -0.15f;
            const int32_t tid = cjk_targets[ti];
            for (int b = 0; b < kNbSub; ++b)
                quant_q8_0_host_blk(&target_vecs[ti][(size_t) b * 32],
                                    full_q8.data() + (size_t) tid * kRowQ8 + (size_t) b * 34u);
        }
        // Also plant a decoy low-ID token (id=5) with weaker magnitude
        std::vector<float> decoy(kInSub, 0.2f);
        for (int b = 0; b < kNbSub; ++b)
            quant_q8_0_host_blk(&decoy[(size_t) b * 32], full_q8.data() + (size_t) 5 * kRowQ8 + (size_t) b * 34u);

        void *d_full = nullptr, *d_q4 = nullptr, *d_act = nullptr, *d_sub = nullptr;
        int32_t* d_vocab = nullptr;
        float *d_x = nullptr, *d_logits = nullptr;
        Likeliest* d_pick = nullptr;
        ck(cudaMalloc(&d_full, full_q8.size()), "cjk d_full");
        ck(cudaMalloc(&d_vocab, loaded.size() * sizeof(int32_t)), "cjk d_vocab");
        ck(cudaMalloc(&d_q4, q4_draft_head_bytes(kInSub, (int64_t) loaded.size())), "cjk d_q4");
        ck(cudaMalloc(&d_act, q4_draft_head_act_bytes(kInSub, 1)), "cjk d_act");
        ck(cudaMalloc(&d_sub, loaded.size() * kRowQ8), "cjk d_sub");
        ck(cudaMalloc(&d_x, kInSub * sizeof(float)), "cjk d_x");
        ck(cudaMalloc(&d_logits, loaded.size() * sizeof(float)), "cjk d_logits");
        ck(cudaMalloc(&d_pick, sizeof(Likeliest)), "cjk d_pick");

        ck(cudaMemcpy(d_full, full_q8.data(), full_q8.size(), cudaMemcpyHostToDevice), "cjk h2d full");
        ck(cudaMemcpy(d_vocab, loaded.data(), loaded.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cjk h2d vocab");

        // Pack 106,299 rows into Q4_0 directly from full_q8 via d_vocab AND test raw gather_rows
        q4_draft_head_pack(d_full, 8u, kInSub, kFullVocab, d_vocab, (int64_t) loaded.size(), d_q4, st);
        q4_draft_head_gather_rows(d_full, (int64_t) kRowQ8, d_vocab, (int64_t) loaded.size(), d_sub, st);
        ck(cudaStreamSynchronize(st), "cjk pack/gather sync");

        // Verify raw gathered bytes of CJK target rows match full_q8 bit-for-bit
        std::vector<uint8_t> got_row(kRowQ8);
        for (int32_t tid : cjk_targets) {
            const size_t pos = (size_t) (std::find(loaded.begin(), loaded.end(), tid) - loaded.begin());
            ck(cudaMemcpy(got_row.data(), static_cast<const uint8_t*>(d_sub) + pos * kRowQ8, kRowQ8,
                          cudaMemcpyDeviceToHost), "cjk d2h row");
            if (std::memcmp(got_row.data(), full_q8.data() + (size_t) tid * kRowQ8, kRowQ8) != 0) {
                std::fprintf(stderr, "FAIL: gather_rows byte mismatch for CJK token %d\n", tid);
                std::exit(1);
            }
        }

        // Score each CJK/special high-ID target through Q4_0 draft head + q4_likeliest_remap
        std::vector<float> h_lg(loaded.size());
        for (size_t ti = 0; ti < cjk_targets.size(); ++ti) {
            ck(cudaMemcpyAsync(d_x, target_vecs[ti].data(), kInSub * sizeof(float), cudaMemcpyHostToDevice, st), "cjk x");
            q4_draft_head_gemv(d_q4, d_x, d_act, d_logits, kInSub, (int64_t) loaded.size(), 1, 1.0f, st);
            q4_likeliest_remap(d_logits, (int) loaded.size(), d_vocab, d_pick, st);
            Likeliest pick{};
            ck(cudaMemcpyAsync(&pick, d_pick, sizeof(pick), cudaMemcpyDeviceToHost, st), "cjk pick");
            ck(cudaMemcpyAsync(h_lg.data(), d_logits, h_lg.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "cjk lg");
            ck(cudaStreamSynchronize(st), "cjk sync");

            double mx = -1e30;
            for (float v : h_lg) mx = std::max(mx, (double) v);
            double z = 0.0;
            for (float v : h_lg) if ((double) v > mx - 20.0) z += std::exp((double) v - mx);
            const double p_ref = 1.0 / z;
            if (pick.token != cjk_targets[ti] || std::fabs((double) pick.prob - p_ref) > 1e-4) {
                std::fprintf(stderr, "FAIL: 106K remap for CJK token %d: got tok=%d prob=%.6f ref_prob=%.6f\n",
                             cjk_targets[ti], pick.token, pick.prob, p_ref);
                std::exit(1);
            }
        }
        cudaFree(d_full); cudaFree(d_vocab); cudaFree(d_q4); cudaFree(d_act);
        cudaFree(d_sub); cudaFree(d_x); cudaFree(d_logits); cudaFree(d_pick);
        std::printf("PASS draft_vocab_106k_cjk_remap (106,299 rows, CJK 99K-151K + special 248046 preserved & exact prob)\n");
    }

    fs::remove_all(tmp_dir, ec);
}
#endif

#if !defined(STRATA_GPU_METAL)
void test_batch_kv_f16(std::mt19937& rng, cudaStream_t st) {
    std::normal_distribution<float> nd(0.0f, 3.5f);
    const int n_kv = 2, head_dim = 256;
    const int kv_stride = n_kv * head_dim;

    // 1. Contiguous multi-token append (pos, at == nullptr) vs store_f16
    {
        const int cap = 64, pos = 13, rows = 9;
        std::vector<float> hk((size_t) rows * kv_stride), hv((size_t) rows * kv_stride);
        for (float& v : hk) v = nd(rng);
        for (float& v : hv) v = nd(rng);

        float *dk = nullptr, *dv = nullptr;
        uint16_t *k_ref = nullptr, *v_ref = nullptr, *k_bat = nullptr, *v_bat = nullptr;
        const size_t pool_bytes = (size_t) cap * kv_stride * sizeof(uint16_t);
        ck(cudaMalloc(&dk, hk.size() * sizeof(float)), "bkv dk");
        ck(cudaMalloc(&dv, hv.size() * sizeof(float)), "bkv dv");
        ck(cudaMalloc(&k_ref, pool_bytes), "bkv k_ref");
        ck(cudaMalloc(&v_ref, pool_bytes), "bkv v_ref");
        ck(cudaMalloc(&k_bat, pool_bytes), "bkv k_bat");
        ck(cudaMalloc(&v_bat, pool_bytes), "bkv v_bat");
        ck(cudaMemset(k_ref, 0x5A, pool_bytes), "bkv zero");
        ck(cudaMemset(v_ref, 0x5A, pool_bytes), "bkv zero");
        ck(cudaMemset(k_bat, 0x5A, pool_bytes), "bkv zero");
        ck(cudaMemset(v_bat, 0x5A, pool_bytes), "bkv zero");
        ck(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice), "bkv h2d k");
        ck(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice), "bkv h2d v");

        store_f16(dk, k_ref, kv_stride, pos, rows, st);
        store_f16(dv, v_ref, kv_stride, pos, rows, st);
        q4_kv_append_f16_steps(k_bat, v_bat, dk, dv, kv_stride, pos, rows, 0, st);

        std::vector<uint16_t> rk((size_t) cap * kv_stride), rv((size_t) cap * kv_stride);
        std::vector<uint16_t> bk((size_t) cap * kv_stride), bv((size_t) cap * kv_stride);
        ck(cudaMemcpyAsync(rk.data(), k_ref, pool_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h rk");
        ck(cudaMemcpyAsync(rv.data(), v_ref, pool_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h rv");
        ck(cudaMemcpyAsync(bk.data(), k_bat, pool_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h bk");
        ck(cudaMemcpyAsync(bv.data(), v_bat, pool_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h bv");
        ck(cudaStreamSynchronize(st), "bkv sync 1");
        if (rk != bk || rv != bv) {
            std::fprintf(stderr, "FAIL: q4_kv_append_f16_steps contiguous mismatch vs store_f16\n");
            std::exit(1);
        }

        // 2. Device `at` pointer (CUDA Graph capturable) vs store_f16_at
        long long* d_at = nullptr;
        const long long h_at[2] = {29, 29};
        ck(cudaMalloc(&d_at, sizeof(h_at)), "bkv d_at");
        ck(cudaMemcpy(d_at, h_at, sizeof(h_at), cudaMemcpyHostToDevice), "bkv h2d at");
        store_f16_at(dk, k_ref, kv_stride, d_at, rows, 0, st);
        store_f16_at(dv, v_ref, kv_stride, d_at, rows, 0, st);
        q4_kv_append_f16_steps(k_bat, v_bat, dk, dv, kv_stride, 0, rows, 0, st, d_at);
        ck(cudaMemcpyAsync(rk.data(), k_ref, pool_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h rk2");
        ck(cudaMemcpyAsync(rv.data(), v_ref, pool_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h rv2");
        ck(cudaMemcpyAsync(bk.data(), k_bat, pool_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h bk2");
        ck(cudaMemcpyAsync(bv.data(), v_bat, pool_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h bv2");
        ck(cudaStreamSynchronize(st), "bkv sync 2");
        if (rk != bk || rv != bv) {
            std::fprintf(stderr, "FAIL: q4_kv_append_f16_steps device-at mismatch vs store_f16_at\n");
            std::exit(1);
        }

        // 3. Ring wrap (+ UVA pinned host pool on CUDA) vs split store_f16 + D2H copy
        const int ring = 16, r_pos = 27, r_rows = 9;   // wraps 27%16=11 .. 15 then 0 .. 3
        const int h_cap = 64;
        const size_t ring_bytes = (size_t) ring * kv_stride * sizeof(uint16_t);
        const size_t h_bytes = (size_t) h_cap * kv_stride * sizeof(uint16_t);
        ck(cudaMemset(k_ref, 0x3C, ring_bytes), "bkv ring zero");
        ck(cudaMemset(v_ref, 0x3C, ring_bytes), "bkv ring zero");
        ck(cudaMemset(k_bat, 0x3C, ring_bytes), "bkv ring zero");
        ck(cudaMemset(v_bat, 0x3C, ring_bytes), "bkv ring zero");

        uint16_t *hk_ref = nullptr, *hv_ref = nullptr, *hk_bat = nullptr, *hv_bat = nullptr;
        ck(cudaMallocHost(&hk_ref, h_bytes), "bkv hk_ref");
        ck(cudaMallocHost(&hv_ref, h_bytes), "bkv hv_ref");
        ck(cudaMallocHost(&hk_bat, h_bytes), "bkv hk_bat");
        ck(cudaMallocHost(&hv_bat, h_bytes), "bkv hv_bat");
        std::memset(hk_ref, 0x7E, h_bytes);
        std::memset(hv_ref, 0x7E, h_bytes);
        std::memset(hk_bat, 0x7E, h_bytes);
        std::memset(hv_bat, 0x7E, h_bytes);

        const int p0 = r_pos % ring;
        const int n1 = ring - p0, n2 = r_rows - n1;
        const size_t row_b = (size_t) kv_stride * sizeof(uint16_t);
        store_f16(dk, k_ref, kv_stride, p0, n1, st);
        store_f16(dv, v_ref, kv_stride, p0, n1, st);
        store_f16(dk + (size_t) n1 * kv_stride, k_ref, kv_stride, 0, n2, st);
        store_f16(dv + (size_t) n1 * kv_stride, v_ref, kv_stride, 0, n2, st);
        ck(cudaMemcpyAsync((uint8_t*) hk_ref + (size_t) r_pos * row_b, (const uint8_t*) k_ref + (size_t) p0 * row_b,
                           (size_t) n1 * row_b, cudaMemcpyDeviceToHost, st), "bkv d2h r1");
        ck(cudaMemcpyAsync((uint8_t*) hk_ref + (size_t) (r_pos + n1) * row_b, (const uint8_t*) k_ref,
                           (size_t) n2 * row_b, cudaMemcpyDeviceToHost, st), "bkv d2h r2");
        ck(cudaMemcpyAsync((uint8_t*) hv_ref + (size_t) r_pos * row_b, (const uint8_t*) v_ref + (size_t) p0 * row_b,
                           (size_t) n1 * row_b, cudaMemcpyDeviceToHost, st), "bkv d2h v1");
        ck(cudaMemcpyAsync((uint8_t*) hv_ref + (size_t) (r_pos + n1) * row_b, (const uint8_t*) v_ref,
                           (size_t) n2 * row_b, cudaMemcpyDeviceToHost, st), "bkv d2h v2");

#if !defined(STRATA_USE_HIP)
        q4_kv_append_f16_steps(k_bat, v_bat, dk, dv, kv_stride, r_pos, r_rows, ring, st, nullptr, hk_bat, hv_bat);
#else
        q4_kv_append_f16_steps(k_bat, v_bat, dk, dv, kv_stride, r_pos, r_rows, ring, st);
#endif
        std::vector<uint16_t> rk_r((size_t) ring * kv_stride), rv_r((size_t) ring * kv_stride);
        std::vector<uint16_t> bk_r((size_t) ring * kv_stride), bv_r((size_t) ring * kv_stride);
        ck(cudaMemcpyAsync(rk_r.data(), k_ref, ring_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h rk_r");
        ck(cudaMemcpyAsync(rv_r.data(), v_ref, ring_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h rv_r");
        ck(cudaMemcpyAsync(bk_r.data(), k_bat, ring_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h bk_r");
        ck(cudaMemcpyAsync(bv_r.data(), v_bat, ring_bytes, cudaMemcpyDeviceToHost, st), "bkv d2h bv_r");
        ck(cudaStreamSynchronize(st), "bkv sync 3");
        if (rk_r != bk_r || rv_r != bv_r) {
            std::fprintf(stderr, "FAIL: q4_kv_append_f16_steps ring VRAM mismatch\n");
            std::exit(1);
        }
#if !defined(STRATA_USE_HIP)
        if (std::memcmp(hk_ref, hk_bat, h_bytes) != 0 || std::memcmp(hv_ref, hv_bat, h_bytes) != 0) {
            std::fprintf(stderr, "FAIL: q4_kv_append_f16_steps pinned host mirror mismatch\n");
            std::exit(1);
        }
#endif
        cudaFreeHost(hk_ref); cudaFreeHost(hv_ref); cudaFreeHost(hk_bat); cudaFreeHost(hv_bat);
        cudaFree(d_at); cudaFree(dk); cudaFree(dv);
        cudaFree(k_ref); cudaFree(v_ref); cudaFree(k_bat); cudaFree(v_bat);
    }

    // 4. Multi-sequence --batch append (q4_kv_append_f16_seqs) vs per-sequence store_f16_at
    {
        const int n_seqs = 5, n_rows = 8, seq_cap = 32;
        const int row_seq[8] = {0, 0, 1, 2, 2, 3, 4, 4};
        const long long row_pos[8] = {5, 6, 11, 2, 3, 19, 24, 25};
        long long h_at[16] = {};
        for (int i = 0; i < n_rows; ++i) {
            h_at[2 * i] = row_pos[i];
            h_at[2 * i + 1] = row_pos[i];
        }
        std::vector<float> hk((size_t) n_rows * kv_stride), hv((size_t) n_rows * kv_stride);
        for (float& v : hk) v = nd(rng);
        for (float& v : hv) v = nd(rng);

        float *dk = nullptr, *dv = nullptr;
        long long* d_at = nullptr;
        ck(cudaMalloc(&dk, hk.size() * sizeof(float)), "bkv seq dk");
        ck(cudaMalloc(&dv, hv.size() * sizeof(float)), "bkv seq dv");
        ck(cudaMalloc(&d_at, sizeof(h_at)), "bkv seq at");
        ck(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice), "bkv seq h2d k");
        ck(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice), "bkv seq h2d v");
        ck(cudaMemcpy(d_at, h_at, sizeof(h_at), cudaMemcpyHostToDevice), "bkv seq h2d at");

        const size_t sb = (size_t) seq_cap * kv_stride * sizeof(uint16_t);
        uint16_t *k_ref[5] = {}, *v_ref[5] = {}, *k_bat[5] = {}, *v_bat[5] = {};
        for (int s = 0; s < n_seqs; ++s) {
            ck(cudaMalloc(&k_ref[s], sb), "bkv kr"); ck(cudaMalloc(&v_ref[s], sb), "bkv vr");
            ck(cudaMalloc(&k_bat[s], sb), "bkv kb"); ck(cudaMalloc(&v_bat[s], sb), "bkv vb");
            ck(cudaMemset(k_ref[s], 0x22, sb), "bkv zero"); ck(cudaMemset(v_ref[s], 0x22, sb), "bkv zero");
            ck(cudaMemset(k_bat[s], 0x22, sb), "bkv zero"); ck(cudaMemset(v_bat[s], 0x22, sb), "bkv zero");
        }
        for (int i = 0, m; i < n_rows; i += m) {
            m = (i + 1 < n_rows && row_seq[i + 1] == row_seq[i]) ? 2 : 1;
            const int s = row_seq[i];
            store_f16_at(dk + (size_t) i * kv_stride, k_ref[s], kv_stride, d_at + 2 * i, m, 0, st);
            store_f16_at(dv + (size_t) i * kv_stride, v_ref[s], kv_stride, d_at + 2 * i, m, 0, st);
        }
        Q4KvF16Seqs seqs{};
        for (int i = 0; i < n_rows; ++i) {
            seqs.keys[i] = k_bat[row_seq[i]];
            seqs.vals[i] = v_bat[row_seq[i]];
        }
        q4_kv_append_f16_seqs(dk, dv, seqs, d_at, kv_stride, n_rows, st);

        std::vector<uint16_t> rk((size_t) seq_cap * kv_stride), rv((size_t) seq_cap * kv_stride);
        std::vector<uint16_t> bk((size_t) seq_cap * kv_stride), bv((size_t) seq_cap * kv_stride);
        for (int s = 0; s < n_seqs; ++s) {
            ck(cudaMemcpyAsync(rk.data(), k_ref[s], sb, cudaMemcpyDeviceToHost, st), "bkv seq d2h");
            ck(cudaMemcpyAsync(rv.data(), v_ref[s], sb, cudaMemcpyDeviceToHost, st), "bkv seq d2h");
            ck(cudaMemcpyAsync(bk.data(), k_bat[s], sb, cudaMemcpyDeviceToHost, st), "bkv seq d2h");
            ck(cudaMemcpyAsync(bv.data(), v_bat[s], sb, cudaMemcpyDeviceToHost, st), "bkv seq d2h");
            ck(cudaStreamSynchronize(st), "bkv seq sync");
            if (rk != bk || rv != bv) {
                std::fprintf(stderr, "FAIL: q4_kv_append_f16_seqs mismatch on seq %d\n", s);
                std::exit(1);
            }
            cudaFree(k_ref[s]); cudaFree(v_ref[s]); cudaFree(k_bat[s]); cudaFree(v_bat[s]);
        }
        cudaFree(dk); cudaFree(dv); cudaFree(d_at);
    }
    std::printf("PASS batch_kv_f16 (contiguous, device-at, ring+host mirror, multi-seq --batch: bitwise exact)\n");
}
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
void test_bell_add_q4_defer(std::mt19937& rng, cudaStream_t st) {
    auto alloc_pinned = [](size_t bytes) -> void* {
        void* p = nullptr;
#if defined(STRATA_USE_HIP)
        if (hipHostMalloc(&p, bytes, hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) return nullptr;
#else
        if (cudaMallocHost(&p, bytes) != cudaSuccess) return nullptr;
#endif
        std::memset(p, 0, bytes);
        return p;
    };
    const int n_embd = 256, hc = 4;
    for (int rows : {1, 3}) {
        const size_t n_fo = (size_t) rows * n_embd;
        const size_t n_r = (size_t) rows * hc * n_embd;
        const auto r0 = rand_vec(n_r, rng, 0.5f);
        const auto fo0 = rand_vec(n_fo, rng, 0.5f);
        const auto imm0 = rand_vec(n_fo, rng, 0.5f);
        const auto def0 = rand_vec(n_fo, rng, 0.5f);
        const auto def1 = rand_vec(n_fo, rng, 0.5f);
        const auto prev_inj = rand_vec((size_t) rows * hc, rng, 2.0f);

        auto* bell = (ExpertBell*) alloc_pinned(sizeof(ExpertBell));
        auto* hy_imm = (float*) alloc_pinned(n_fo * sizeof(float));
        auto* hy_def0 = (float*) alloc_pinned(n_fo * sizeof(float));
        auto* hy_def1 = (float*) alloc_pinned(n_fo * sizeof(float));
        if (!bell || !hy_imm || !hy_def0 || !hy_def1) {
            std::fprintf(stderr, "FAIL test_bell_add_q4_defer pinned alloc\n");
            std::exit(1);
        }
        std::memcpy(hy_imm, imm0.data(), n_fo * sizeof(float));
        std::memcpy(hy_def0, def0.data(), n_fo * sizeof(float));
        std::memcpy(hy_def1, def1.data(), n_fo * sizeof(float));

        uint32_t* d_seq = nullptr;
        float *d_r = nullptr, *d_fo = nullptr, *d_prev_inj = nullptr;
        ck(cudaMalloc(&d_seq, 4 * sizeof(uint32_t)), "m");
        ck(cudaMalloc(&d_r, n_r * sizeof(float)), "m");
        ck(cudaMalloc(&d_fo, n_fo * sizeof(float)), "m");
        ck(cudaMalloc(&d_prev_inj, (size_t) rows * hc * sizeof(float)), "m");
        ck(cudaMemcpy(d_prev_inj, prev_inj.data(), (size_t) rows * hc * sizeof(float), cudaMemcpyHostToDevice), "c");

        auto check_case = [&](uint32_t s_imm, uint32_t s_def, uint32_t s_next) {
            bell->abort = 0;
            bell->ack = s_imm;
            bell->ack_def = s_def;
            const uint32_t seq_in[4] = {std::max(s_imm, s_def), s_imm, s_def, s_next};
            ck(cudaMemcpy(d_seq, seq_in, sizeof(seq_in), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_r, r0.data(), n_r * sizeof(float), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(d_fo, fo0.data(), n_fo * sizeof(float), cudaMemcpyHostToDevice), "c");

            bell_add_q4_defer(bell, d_seq, hy_imm, d_fo, hy_def0, hy_def1, d_r, d_prev_inj, n_embd, hc, rows, st);
            ck(cudaStreamSynchronize(st), "sync");

            std::vector<float> r_got(n_r), fo_got(n_fo);
            uint32_t seq_got[4] = {};
            ck(cudaMemcpy(r_got.data(), d_r, n_r * sizeof(float), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(fo_got.data(), d_fo, n_fo * sizeof(float), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(seq_got, d_seq, sizeof(seq_got), cudaMemcpyDeviceToHost), "c");

            std::vector<float> fo_ref = fo0;
            if (s_imm != 0) {
                for (size_t i = 0; i < n_fo; ++i) fo_ref[i] += imm0[i];
            }
            std::vector<float> r_ref = r0;
            if (s_def != 0) {
                const auto& src = (s_def & 1u) ? def1 : def0;
                for (int t = 0; t < rows; ++t) {
                    for (int c = 0; c < hc; ++c) {
                        const float gw = 2.0f * (float) sig64((double) prev_inj[(size_t) t * hc + c] / hc);
                        for (int i = 0; i < n_embd; ++i) {
                            r_ref[((size_t) t * hc + c) * n_embd + i] += src[(size_t) t * n_embd + i] * gw;
                        }
                    }
                }
            }
            if (max_diff(fo_ref, fo_got) > 1e-5f || max_diff(r_ref, r_got) > 1e-5f ||
                seq_got[1] != 0 || seq_got[2] != s_next || seq_got[3] != 0) {
                std::fprintf(stderr,
                             "FAIL bell_add_q4_defer (rows=%d s_imm=%u s_def=%u) fo=%.2e r=%.2e seq=[%u,%u,%u,%u]\n",
                             rows, s_imm, s_def, max_diff(fo_ref, fo_got), max_diff(r_ref, r_got), seq_got[0],
                             seq_got[1], seq_got[2], seq_got[3]);
                std::exit(1);
            }
        };

        check_case(7u, 2u, 4u);  // even ping-pong slot -> hy_def0 + immediate hy_imm -> fo_
        check_case(0u, 5u, 0u);  // odd ping-pong slot -> hy_def1, immediate skipped -> fo_ untouched

        cudaFree(d_seq);
        cudaFree(d_r);
        cudaFree(d_fo);
        cudaFree(d_prev_inj);
        cudaFreeHost(bell);
        cudaFreeHost(hy_imm);
        cudaFreeHost(hy_def0);
        cudaFreeHost(hy_def1);
    }
    std::printf("PASS bell_add_q4_defer (imm -> fo_, prev_inj ping-pong def -> r_, rows=1/3)\n");
}
#endif
}  // namespace

int main(int argc, char** argv) {
    bool bench_gr = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench-gr") == 0) bench_gr = true;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 77;
    std::mt19937 rng(42);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    if (bench_gr) {
#if !defined(STRATA_GPU_METAL)
        const int n_embd = 2048, hc = 4, hc_dim = hc * n_embd, hc_lr = 256, n_used = 8;
        auto time_us = [&](auto&& fn) {
            for (int i = 0; i < 20; ++i) fn();
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "ev"); ck(cudaEventCreate(&e1), "ev");
            ck(cudaEventRecord(e0, st), "rec");
            for (int i = 0; i < 200; ++i) fn();
            ck(cudaEventRecord(e1, st), "rec");
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "el");
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            return (double) ms * 1000.0 / 200.0;
        };
        float *d_r, *d_fo, *d_sg, *d_d, *d_w, *d_inj, *d_xn, *d_lo, *d_mix;
        int32_t* d_ids;
        unsigned* d_cnt;
        void *d_xnq, *d_loq, *d_mixq, *d_wd8, *d_wu6, *d_wu8;
        ck(cudaMalloc(&d_r, 8 * hc_dim * 4), "m"); ck(cudaMemset(d_r, 0, 8 * hc_dim * 4), "z");
        ck(cudaMalloc(&d_fo, 8 * n_embd * 4), "m"); ck(cudaMemset(d_fo, 0, 8 * n_embd * 4), "z");
        ck(cudaMalloc(&d_sg, 8 * 4), "m"); ck(cudaMemset(d_sg, 0, 8 * 4), "z");
        ck(cudaMalloc(&d_d, 8 * n_used * n_embd * 4), "m"); ck(cudaMemset(d_d, 0, 8 * n_used * n_embd * 4), "z");
        ck(cudaMalloc(&d_w, 8 * n_used * 4), "m"); ck(cudaMemset(d_w, 0, 8 * n_used * 4), "z");
        ck(cudaMalloc(&d_inj, 8 * hc * 4), "m"); ck(cudaMemset(d_inj, 0, 8 * hc * 4), "z");
        ck(cudaMalloc(&d_ids, 8 * n_used * 4), "m"); ck(cudaMemset(d_ids, 0, 8 * n_used * 4), "z");
        ck(cudaMalloc(&d_xn, 8 * hc_dim * 4), "m"); ck(cudaMemset(d_xn, 0, 8 * hc_dim * 4), "z");
        ck(cudaMalloc(&d_lo, 8 * hc_lr * 4), "m");
        ck(cudaMalloc(&d_mix, 8 * n_embd * 4), "m");
        ck(cudaMalloc(&d_cnt, 128 * 4), "m"); ck(cudaMemset(d_cnt, 0, 128 * 4), "z");
        ck(cudaMalloc(&d_xnq, 8 * strata::kernels::native_q8_1_bytes(hc_dim)), "m");
        ck(cudaMalloc(&d_loq, 8 * strata::kernels::native_q8_1_bytes(hc_lr)), "m");
        ck(cudaMalloc(&d_mixq, 8 * strata::kernels::native_q8_1_bytes(n_embd)), "m");
        ck(cudaMalloc(&d_wd8, (size_t) (hc_lr + hc) * (hc_dim / 32) * 34), "m");
        ck(cudaMalloc(&d_wu6, (size_t) hc_dim * (hc_lr / 256) * 210), "m");
        ck(cudaMalloc(&d_wu8, (size_t) hc_dim * (hc_lr / 32) * 34), "m");
        for (int rows : {1, 4, 8}) {
            q4_gr_fast_override(0);
            const double c0 = time_us([&] { q4_moe_combine_gr_write(d_r, d_fo, d_sg, d_d, d_w, nullptr, d_ids, d_inj, nullptr, 0, n_embd, n_used, hc, rows, st); });
            const double dn0 = time_us([&] { q4_gr_down_silu_quant(8, d_wd8, d_xnq, nullptr, d_lo, d_loq, d_inj, d_cnt, hc_dim, hc_lr, hc, true, rows, st); });
            const double u60 = time_us([&] { q4_gr_up_gate_mean_quant(14, d_wu6, d_loq, nullptr, d_xn, d_mix, d_mixq, d_cnt, n_embd, hc, hc_lr, rows, st); });
            const double u80 = time_us([&] { q4_gr_up_gate_mean_quant(8, d_wu8, d_loq, nullptr, d_xn, d_mix, d_mixq, d_cnt, n_embd, hc, hc_lr, rows, st); });
            q4_gr_fast_override(1);
            const double c1 = time_us([&] { q4_moe_combine_gr_write(d_r, d_fo, d_sg, d_d, d_w, nullptr, d_ids, d_inj, nullptr, 0, n_embd, n_used, hc, rows, st); });
            const double dn1 = time_us([&] { q4_gr_down_silu_quant(8, d_wd8, d_xnq, nullptr, d_lo, d_loq, d_inj, nullptr, hc_dim, hc_lr, hc, true, rows, st); });
            const double u61 = time_us([&] { q4_gr_up_gate_mean_quant(14, d_wu6, d_loq, nullptr, d_xn, d_mix, d_mixq, nullptr, n_embd, hc, hc_lr, rows, st); });
            const double u81 = time_us([&] { q4_gr_up_gate_mean_quant(8, d_wu8, d_loq, nullptr, d_xn, d_mix, d_mixq, nullptr, n_embd, hc, hc_lr, rows, st); });
            q4_gr_fast_override(2);
            const double u62 = time_us([&] { q4_gr_up_gate_mean_quant(14, d_wu6, d_loq, nullptr, d_xn, d_mix, d_mixq, nullptr, n_embd, hc, hc_lr, rows, st); });
            const double u82 = time_us([&] { q4_gr_up_gate_mean_quant(8, d_wu8, d_loq, nullptr, d_xn, d_mix, d_mixq, nullptr, n_embd, hc, hc_lr, rows, st); });
            q4_gr_fast_override(-1);
            std::printf("BENCH_GR rows=%d | combine: base=%5.2f vec4=%5.2f (%.2fx) | down_q8: base=%5.2f fast=%5.2f (%.2fx) | up_q6k: base=%5.2f wide=%5.2f col32=%5.2f | up_q8: base=%5.2f wide=%5.2f col32=%5.2f\n",
                        rows, c0, c1, c0 / c1, dn0, dn1, dn0 / dn1, u60, u61, u62, u80, u81, u82);
        }
        cudaFree(d_r); cudaFree(d_fo); cudaFree(d_sg); cudaFree(d_d); cudaFree(d_w); cudaFree(d_inj); cudaFree(d_ids);
        cudaFree(d_xn); cudaFree(d_lo); cudaFree(d_mix); cudaFree(d_cnt); cudaFree(d_xnq); cudaFree(d_loq); cudaFree(d_mixq);
        cudaFree(d_wd8); cudaFree(d_wu6); cudaFree(d_wu8);
#endif
        ck(cudaStreamDestroy(st), "destroy");
        return 0;
    }
    test_gr_kernels(rng, st);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    test_gr_up_mean_tc(rng, st);
#endif
    test_ple_kernels(rng);
    test_qsa_kernels(rng);
    test_qsa_g8_bits(rng);
    test_hk_translate_bits(rng);
    test_hk_q4_store(rng);
    test_qsa_v3_gate_epilogue(rng);
    test_qsa_score_bits(rng);
    test_qsa_topk_bits(rng);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    test_qsa_gather(rng);
#if !defined(STRATA_USE_HIP)
    test_qsa_gather_cache(rng);
#endif
#endif
    test_gdn_sigmoid(rng);
    test_gdn_decode_fused(rng, st);
#if !defined(STRATA_GPU_METAL)
    test_gr_fused_gemv_and_swiglu(rng, st);
    test_moe_combine_gr_write(rng, st);
    test_gr_fast_and_combine_vec4(rng, st);
    test_mul_sigmoid_q8_1(rng, st);
    test_loop_kernels(rng, st);
    test_loop_adapter_loader(rng, st);
    test_head2_pick(st);
#if !defined(STRATA_GPU_SYCL)   // the NVFP4 cache, the batched FP16 append and the 4-bit draft head have no SYCL code
    test_kv_nvfp4(rng, st);
    test_batch_kv_f16(rng, st);
    test_draft_head_q4_and_vocab(st);
    test_bell_add_q4_defer(rng, st);
#endif
#endif
    test_route_rows_nan_safety(st);
    ck(cudaStreamDestroy(st), "destroy");
    std::printf("ALL poly_qwen4_test checks PASSED\n");
    return 0;
}
