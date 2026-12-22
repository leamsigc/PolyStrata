// src/poly/qwen4_gr_fused_test.cu - Parity, CUDA-graph, sanitizer, and microbench test for qwen4_gr_fused.cu.
#include "qwen4_gr_fused.hpp"
#include "qwen4_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
    return md;
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale = 1.0f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

struct WeightBuf {
    int type = 0;
    std::vector<uint8_t> raw;
    std::vector<float> fp32;  // exact dequantized reference [n_out, n_in]
};

WeightBuf make_q8_0(int n_in, int n_out, std::mt19937& rng) {
    WeightBuf w;
    w.type = 8;
    const size_t nb = (size_t) n_out * (size_t) (n_in / 32);
    w.raw.resize(nb * 34);
    w.fp32.resize((size_t) n_out * (size_t) n_in);
    std::uniform_int_distribution<int> qd(-120, 120);
    std::uniform_real_distribution<float> sd(0.0001f, 0.0006f);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = w.raw.data() + b * 34;
        const __half h = __float2half(sd(rng));
        const float df = __half2float(h);
        std::memcpy(p, &h, 2);
        for (int i = 0; i < 32; ++i) {
            const int8_t q = (int8_t) qd(rng);
            p[2 + i] = (uint8_t) q;
            w.fp32[b * 32 + i] = df * (float) q;
        }
    }
    return w;
}

WeightBuf make_q6_k(int n_in, int n_out, std::mt19937& rng) {
    WeightBuf w;
    w.type = 14;
    const size_t nb = (size_t) n_out * (size_t) (n_in / 256);
    w.raw.resize(nb * 210);
    w.fp32.resize((size_t) n_out * (size_t) n_in);
    std::uniform_int_distribution<int> bd(0, 255);
    std::uniform_int_distribution<int> scd(-8, 8);
    std::uniform_real_distribution<float> sd(0.0001f, 0.0006f);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = w.raw.data() + b * 210;
        uint8_t* ql = p;
        uint8_t* qh = p + 128;
        int8_t* sc = reinterpret_cast<int8_t*>(p + 192);
        for (int i = 0; i < 128; ++i) ql[i] = (uint8_t) bd(rng);
        for (int i = 0; i < 64; ++i) qh[i] = (uint8_t) bd(rng);
        for (int i = 0; i < 16; ++i) sc[i] = (int8_t) scd(rng);
        const __half h = __float2half(sd(rng));
        const float d = __half2float(h);
        std::memcpy(p + 208, &h, 2);

        // Exact llama.cpp dequantize_row_q6_K
        float* y = w.fp32.data() + b * 256;
        for (int n = 0; n < 256; n += 128) {
            const uint8_t* qlp = ql + (n / 2);
            const uint8_t* qhp = qh + (n / 4);
            const int8_t* scp = sc + (n / 16);
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = (int8_t) ((qlp[l +  0] & 0xF) | (((qhp[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t) ((qlp[l + 32] & 0xF) | (((qhp[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t) ((qlp[l +  0] >>  4) | (((qhp[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t) ((qlp[l + 32] >>  4) | (((qhp[l] >> 6) & 3) << 4)) - 32;
                y[n + l +  0] = d * scp[is + 0] * q1;
                y[n + l + 32] = d * scp[is + 2] * q2;
                y[n + l + 64] = d * scp[is + 4] * q3;
                y[n + l + 96] = d * scp[is + 6] * q4;
            }
        }
    }
    return w;
}

WeightBuf make_bf16(int n_in, int n_out, std::mt19937& rng) {
    WeightBuf w;
    w.type = 30;
    const size_t n = (size_t) n_out * (size_t) n_in;
    auto f = rand_vec(n, rng, 0.08f);
    w.raw.resize(n * 2);
    w.fp32.resize(n);
    uint16_t* dst = reinterpret_cast<uint16_t*>(w.raw.data());
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &f[i], 4);
        dst[i] = (uint16_t) (u >> 16);
        u &= 0xffff0000u;
        std::memcpy(&w.fp32[i], &u, 4);
    }
    return w;
}

WeightBuf make_f16(int n_in, int n_out, std::mt19937& rng) {
    WeightBuf w;
    w.type = 1;
    const size_t n = (size_t) n_out * (size_t) n_in;
    auto f = rand_vec(n, rng, 0.08f);
    w.raw.resize(n * 2);
    w.fp32.resize(n);
    __half* dst = reinterpret_cast<__half*>(w.raw.data());
    for (size_t i = 0; i < n; ++i) {
        dst[i] = __float2half(f[i]);
        w.fp32[i] = __half2float(dst[i]);
    }
    return w;
}

WeightBuf make_weights(int type, int n_in, int n_out, std::mt19937& rng) {
    if (type == 8) return make_q8_0(n_in, n_out, rng);
    if (type == 14) return make_q6_k(n_in, n_out, rng);
    if (type == 30) return make_bf16(n_in, n_out, rng);
    return make_f16(n_in, n_out, rng);
}

void run_fp64_ref(const std::vector<float>& r0, const std::vector<float>& bo, const std::vector<float>& prev_inj,
                  const std::vector<float>& wnorm, const std::vector<float>& w_down, const std::vector<float>& w_up,
                  bool apply, bool has_inject, int n_embd, int hc, int hc_lr, int rows, float eps,
                  std::vector<float>& r_ref, std::vector<float>& inj_ref, std::vector<float>& mix_ref) {
    const int hc_dim = hc * n_embd;
    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;
    r_ref = r0;
    std::vector<double> xn((size_t) rows * hc_dim);
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < hc; ++c) {
            const double gw = apply ? 2.0 * sig64((double) prev_inj[t * hc + c] / hc) : 0.0;
            double ss = 0.0;
            for (int d = 0; d < n_embd; ++d) {
                double v = (double) r_ref[(t * hc + c) * n_embd + d];
                if (apply) {
                    v += (double) bo[t * n_embd + d] * gw;
                    r_ref[(t * hc + c) * n_embd + d] = (float) v;
                }
                ss += v * v;
            }
            const double rs = 1.0 / std::sqrt(ss / n_embd + (double) eps);
            for (int d = 0; d < n_embd; ++d) {
                xn[(t * hc + c) * n_embd + d] = (double) r_ref[(t * hc + c) * n_embd + d] * (double) wnorm[c * n_embd + d] * rs;
            }
        }
    }
    std::vector<double> lo((size_t) rows * hc_lr);
    inj_ref.assign((size_t) rows * hc, 0.0f);
    for (int t = 0; t < rows; ++t) {
        for (int r = 0; r < n_out; ++r) {
            double acc = 0.0;
            const float* wr = w_down.data() + (size_t) r * hc_dim;
            const double* xr = xn.data() + (size_t) t * hc_dim;
            for (int i = 0; i < hc_dim; ++i) acc += (double) wr[i] * xr[i];
            if (r < hc_lr) {
                const double x = acc / hc;
                lo[t * hc_lr + r] = x * sig64(x);
            } else {
                inj_ref[t * hc + (r - hc_lr)] = (float) acc;
            }
        }
    }
    mix_ref.assign((size_t) rows * n_embd, 0.0f);
    for (int t = 0; t < rows; ++t) {
        for (int d = 0; d < n_embd; ++d) {
            double ms = 0.0;
            for (int c = 0; c < hc; ++c) {
                const int wrow = c * n_embd + d;
                const float* wr = w_up.data() + (size_t) wrow * hc_lr;
                const double* lr = lo.data() + (size_t) t * hc_lr;
                double g = 0.0;
                for (int k = 0; k < hc_lr; ++k) g += (double) wr[k] * lr[k];
                ms += xn[(t * hc + c) * n_embd + d] * sig64(g);
            }
            mix_ref[t * n_embd + d] = (float) (ms / hc);
        }
    }
}

void test_case(int wt_down, int wt_up, bool apply, bool has_inject, bool split_inject, bool quant,
               int n_embd, int hc, int hc_lr, int rows, std::mt19937& rng, cudaStream_t st, bool test_graph) {
    const int hc_dim = hc * n_embd;
    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;
    const float eps = 1e-6f;

    auto r0 = rand_vec((size_t) rows * hc_dim, rng, 1.0f);
    auto bo = rand_vec((size_t) rows * n_embd, rng, 0.8f);
    auto prev_inj = rand_vec((size_t) rows * hc, rng, 1.5f);
    auto wnorm = rand_vec((size_t) hc_dim, rng, 1.0f);
    auto wd = make_weights(wt_down, hc_dim, n_out, rng);
    auto wu = make_weights(wt_up, hc_lr, hc_dim, rng);

    std::vector<float> r_ref, inj_ref, mix_ref;
    run_fp64_ref(r0, bo, prev_inj, wnorm, wd.fp32, wu.fp32, apply, has_inject, n_embd, hc, hc_lr, rows, eps,
                 r_ref, inj_ref, mix_ref);

    const auto scratch = q4_gr_fused_scratch_size(n_embd, hc, hc_lr, rows);
    const size_t xq_bytes = (size_t) rows * strata::kernels::native_q8_1_bytes(n_embd);

    float *d_r = nullptr, *d_bo = nullptr, *d_pinj = nullptr, *d_wn = nullptr;
    float *d_mix = nullptr, *d_inj = nullptr, *d_part = nullptr, *d_ssg = nullptr;
    void *d_wd = nullptr, *d_wi = nullptr, *d_wu = nullptr, *d_xq = nullptr, *d_xq_ref = nullptr;
    unsigned* d_cnt = nullptr;

    const size_t row_bytes_d = wd.raw.size() / (size_t) n_out;
    ck(cudaMalloc(&d_r, r0.size() * 4), "m");
    ck(cudaMalloc(&d_bo, bo.size() * 4), "m");
    ck(cudaMalloc(&d_pinj, prev_inj.size() * 4), "m");
    ck(cudaMalloc(&d_wn, wnorm.size() * 4), "m");
    ck(cudaMalloc(&d_mix, (size_t) rows * n_embd * 4), "m");
    ck(cudaMalloc(&d_inj, (size_t) rows * hc * 4), "m");
    ck(cudaMalloc(&d_part, scratch.part_floats * 4), "m");
    ck(cudaMalloc(&d_ssg, scratch.ssg_floats * 4), "m");
    ck(cudaMalloc(&d_wu, wu.raw.size()), "m");
    ck(cudaMalloc(&d_xq, xq_bytes), "m");
    ck(cudaMalloc(&d_xq_ref, xq_bytes), "m");
    ck(cudaMalloc(&d_cnt, (size_t) std::max(64, n_embd / 32) * sizeof(unsigned)), "m");
    ck(cudaMemset(d_cnt, 0, (size_t) std::max(64, n_embd / 32) * sizeof(unsigned)), "z");

    if (split_inject && has_inject) {
        ck(cudaMalloc(&d_wd, (size_t) hc_lr * row_bytes_d), "m");
        ck(cudaMalloc(&d_wi, (size_t) hc * row_bytes_d), "m");
        ck(cudaMemcpy(d_wd, wd.raw.data(), (size_t) hc_lr * row_bytes_d, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_wi, wd.raw.data() + (size_t) hc_lr * row_bytes_d, (size_t) hc * row_bytes_d, cudaMemcpyHostToDevice), "c");
    } else {
        ck(cudaMalloc(&d_wd, wd.raw.size()), "m");
        ck(cudaMemcpy(d_wd, wd.raw.data(), wd.raw.size(), cudaMemcpyHostToDevice), "c");
    }

    ck(cudaMemcpy(d_r, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_bo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_pinj, prev_inj.data(), prev_inj.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_wn, wnorm.data(), wnorm.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_wu, wu.raw.data(), wu.raw.size(), cudaMemcpyHostToDevice), "c");

    const bool ok = q4_gr_fused_read(wt_down, d_wd, split_inject ? wt_down : 0, split_inject ? d_wi : nullptr,
                                     has_inject, wt_up, d_wu, d_r,
                                     apply ? d_bo : nullptr, apply ? d_pinj : nullptr,
                                     d_wn, d_mix, quant ? d_xq : nullptr, has_inject ? d_inj : nullptr,
                                     d_part, d_ssg, d_cnt, n_embd, hc, hc_lr, rows, eps, st);
    if (!ok) {
        std::fprintf(stderr, "FAIL q4_gr_fused_read returned false (wd=%d wu=%d apply=%d inj=%d n=%d lr=%d T=%d)\n",
                     wt_down, wt_up, (int) apply, (int) has_inject, n_embd, hc_lr, rows);
        std::exit(1);
    }
    if (quant) strata::kernels::native_quantize_q8_1(d_mix, d_xq_ref, n_embd, rows, st);
    ck(cudaStreamSynchronize(st), "sync");

    std::vector<float> r_out(r0.size()), mix_out((size_t) rows * n_embd), inj_out((size_t) rows * hc);
    ck(cudaMemcpy(r_out.data(), d_r, r0.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(mix_out.data(), d_mix, mix_out.size() * 4, cudaMemcpyDeviceToHost), "c");
    if (has_inject) ck(cudaMemcpy(inj_out.data(), d_inj, inj_out.size() * 4, cudaMemcpyDeviceToHost), "c");

    const float dr = max_abs_diff(r_out, r_ref);
    const float dm = max_abs_diff(mix_out, mix_ref);
    const float di = has_inject ? max_abs_diff(inj_out, inj_ref) : 0.0f;
    bool q_eq = true;
    if (quant) {
        std::vector<uint8_t> q0(xq_bytes), q1(xq_bytes);
        ck(cudaMemcpy(q0.data(), d_xq, xq_bytes, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(q1.data(), d_xq_ref, xq_bytes, cudaMemcpyDeviceToHost), "c");
        q_eq = (q0 == q1);
    }

    const float tol_m = (wt_down == 30 || wt_down == 1) && (wt_up == 30 || wt_up == 1) ? 2e-4f : 1.5e-3f;
    const float tol_i = (wt_down == 30 || wt_down == 1) ? 2e-4f : 3e-2f;
    if (dr > 1e-5f || dm > tol_m || di > tol_i || !q_eq) {
        std::fprintf(stderr,
                     "FAIL parity (wd=%d wu=%d apply=%d inj=%d split=%d q=%d n=%d lr=%d T=%d): dr=%.2e dm=%.2e di=%.2e q_eq=%d\n",
                     wt_down, wt_up, (int) apply, (int) has_inject, (int) split_inject, (int) quant,
                     n_embd, hc_lr, rows, dr, dm, di, (int) q_eq);
        std::exit(1);
    }

    // Compare against stock GPU Q4 GR pipeline for Q8_0/Q6_K/BF16 (max abs error < 1e-3)
    if ((wt_down == 8 || wt_down == 14 || wt_down == 30) && (wt_up == 8 || wt_up == 14 || wt_up == 30) && !split_inject) {
        float *s_r, *s_xn, *s_lo, *s_inj, *s_mix;
        void *s_xnq, *s_loq, *s_mxq;
        const size_t xnq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(hc_dim);
        const size_t loq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(hc_lr);
        ck(cudaMalloc(&s_r, r0.size() * 4), "m");
        ck(cudaMalloc(&s_xn, (size_t) rows * hc_dim * 4), "m");
        ck(cudaMalloc(&s_lo, (size_t) rows * hc_lr * 4), "m");
        ck(cudaMalloc(&s_inj, (size_t) rows * hc * 4), "m");
        ck(cudaMalloc(&s_mix, (size_t) rows * n_embd * 4), "m");
        ck(cudaMalloc(&s_xnq, xnq_b), "m");
        ck(cudaMalloc(&s_loq, loq_b), "m");
        ck(cudaMalloc(&s_mxq, xq_bytes), "m");
        ck(cudaMemcpy(s_r, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");

        const bool q_first = (wt_down != 30);
        const bool q_up = (wt_up != 30);
        if (apply) q4_gr_write_norm_quant(s_r, d_bo, d_pinj, d_wn, s_xn, q_first ? s_xnq : nullptr, n_embd, hc, rows, eps, st);
        else q4_gr_norm_quant(s_r, d_wn, s_xn, q_first ? s_xnq : nullptr, n_embd, hc, rows, eps, st);
        if (!q4_gr_down_silu_quant(wt_down, d_wd, q_first ? s_xnq : nullptr, s_xn, s_lo, q_up ? s_loq : nullptr,
                                   has_inject ? s_inj : nullptr, d_cnt, hc_dim, hc_lr, hc, has_inject, rows, st)) {
            std::fprintf(stderr, "FAIL stock down returned false\n");
            std::exit(1);
        }
        if (!q4_gr_up_gate_mean_quant(wt_up, d_wu, q_up ? s_loq : nullptr, s_lo, s_xn, s_mix, quant ? s_mxq : nullptr,
                                      d_cnt, n_embd, hc, hc_lr, rows, st)) {
            std::fprintf(stderr, "FAIL stock up returned false\n");
            std::exit(1);
        }
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<float> smix((size_t) rows * n_embd), sinj((size_t) rows * hc);
        ck(cudaMemcpy(smix.data(), s_mix, smix.size() * 4, cudaMemcpyDeviceToHost), "c");
        if (has_inject) ck(cudaMemcpy(sinj.data(), s_inj, sinj.size() * 4, cudaMemcpyDeviceToHost), "c");
        const float dstock = max_abs_diff(mix_out, smix);
        const float dstock_inj = has_inject ? max_abs_diff(inj_out, sinj) : 0.0f;
        const float dstock_ref = max_abs_diff(smix, mix_ref);
        if (dstock > 1e-3f || dstock_inj > 1e-3f) {
            std::fprintf(stderr, "FAIL vs stock (wd=%d wu=%d n=%d lr=%d T=%d): mix=%.2e inj=%.2e fused_vs_fp64=%.2e stock_vs_fp64=%.2e\n",
                         wt_down, wt_up, n_embd, hc_lr, rows, dstock, dstock_inj, dm, dstock_ref);
            std::exit(1);
        }
        cudaFree(s_r); cudaFree(s_xn); cudaFree(s_lo); cudaFree(s_inj); cudaFree(s_mix);
        cudaFree(s_xnq); cudaFree(s_loq); cudaFree(s_mxq);
    }

    // CUDA Graph capture & replay parity
    if (test_graph) {
        ck(cudaMemcpy(d_r, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemset(d_mix, 0, mix_out.size() * 4), "z");
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin_cap");
        q4_gr_fused_read(wt_down, d_wd, split_inject ? wt_down : 0, split_inject ? d_wi : nullptr,
                         has_inject, wt_up, d_wu, d_r,
                         apply ? d_bo : nullptr, apply ? d_pinj : nullptr,
                         d_wn, d_mix, quant ? d_xq : nullptr, has_inject ? d_inj : nullptr,
                         d_part, d_ssg, d_cnt, n_embd, hc, hc_lr, rows, eps, st);
        ck(cudaStreamEndCapture(st, &g), "end_cap");
        ck(cudaGraphInstantiateWithFlags(&exec, g, 0), "inst");
        cudaGraphDestroy(g);

        ck(cudaGraphLaunch(exec, st), "launch");
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<float> gmix(mix_out.size()), gr(r_out.size());
        ck(cudaMemcpy(gmix.data(), d_mix, gmix.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(gr.data(), d_r, gr.size() * 4, cudaMemcpyDeviceToHost), "c");
        if (gmix != mix_out || gr != r_out) {
            std::fprintf(stderr, "FAIL graph replay mismatch (wd=%d wu=%d T=%d)\n", wt_down, wt_up, rows);
            std::exit(1);
        }
        cudaGraphExecDestroy(exec);
    }

    cudaFree(d_r); cudaFree(d_bo); cudaFree(d_pinj); cudaFree(d_wn);
    cudaFree(d_mix); cudaFree(d_inj); cudaFree(d_part); cudaFree(d_ssg);
    cudaFree(d_wd); if (d_wi) cudaFree(d_wi); cudaFree(d_wu);
    cudaFree(d_xq); cudaFree(d_xq_ref); cudaFree(d_cnt);
}

void run_bench(std::mt19937& rng, cudaStream_t st) {
    // Real Qwen4-35B-A3B UD-IQ2_XS geometry: n_embd=2048, hc=4, hc_lr=256, down=Q8_0, up=Q6_K, 80 calls/tok
    const int n_embd = 2048, hc = 4, hc_lr = 256, hc_dim = hc * n_embd, n_out = hc_lr + hc;
    const float eps = 1e-6f;
    // Allocate 8 distinct layers of weights (~32 MB) so L2 doesn't artificially cache weights
    constexpr int kBanks = 16;
    std::vector<void*> d_wd(kBanks), d_wu(kBanks);
    for (int b = 0; b < kBanks; ++b) {
        auto wd = make_q8_0(hc_dim, n_out, rng);
        auto wu = make_q6_k(hc_lr, hc_dim, rng);
        ck(cudaMalloc(&d_wd[b], wd.raw.size()), "m");
        ck(cudaMalloc(&d_wu[b], wu.raw.size()), "m");
        ck(cudaMemcpy(d_wd[b], wd.raw.data(), wd.raw.size(), cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_wu[b], wu.raw.data(), wu.raw.size(), cudaMemcpyHostToDevice), "c");
    }

    for (int rows : {1, 4, 8}) {
        auto r0 = rand_vec((size_t) rows * hc_dim, rng, 0.5f);
        auto bo = rand_vec((size_t) rows * n_embd, rng, 0.5f);
        auto pinj = rand_vec((size_t) rows * hc, rng, 0.5f);
        auto wn = rand_vec((size_t) hc_dim, rng, 1.0f);
        const auto sc = q4_gr_fused_scratch_size(n_embd, hc, hc_lr, rows);
        float *d_r, *d_bo, *d_pinj, *d_wn, *d_xn, *d_lo, *d_inj, *d_mix, *d_part, *d_ssg;
        void *d_xnq, *d_loq, *d_mxq;
        unsigned* d_cnt;
        ck(cudaMalloc(&d_r, r0.size() * 4), "m");
        ck(cudaMalloc(&d_bo, bo.size() * 4), "m");
        ck(cudaMalloc(&d_pinj, pinj.size() * 4), "m");
        ck(cudaMalloc(&d_wn, wn.size() * 4), "m");
        ck(cudaMalloc(&d_xn, (size_t) rows * hc_dim * 4), "m");
        ck(cudaMalloc(&d_lo, (size_t) rows * hc_lr * 4), "m");
        ck(cudaMalloc(&d_inj, (size_t) rows * hc * 4), "m");
        ck(cudaMalloc(&d_mix, (size_t) rows * n_embd * 4), "m");
        ck(cudaMalloc(&d_part, sc.part_floats * 4), "m");
        ck(cudaMalloc(&d_ssg, sc.ssg_floats * 4), "m");
        ck(cudaMalloc(&d_xnq, (size_t) rows * strata::kernels::native_q8_1_bytes(hc_dim)), "m");
        ck(cudaMalloc(&d_loq, (size_t) rows * strata::kernels::native_q8_1_bytes(hc_lr)), "m");
        ck(cudaMalloc(&d_mxq, (size_t) rows * strata::kernels::native_q8_1_bytes(n_embd)), "m");
        ck(cudaMalloc(&d_cnt, 128 * sizeof(unsigned)), "m");
        ck(cudaMemset(d_cnt, 0, 128 * sizeof(unsigned)), "z");
        ck(cudaMemcpy(d_r, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_bo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_pinj, pinj.data(), pinj.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_wn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice), "c");

        auto time_graph = [&](auto&& body) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ex = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "bc");
            for (int l = 0; l < 80; ++l) body(l);
            ck(cudaStreamEndCapture(st, &g), "ec");
            ck(cudaGraphInstantiateWithFlags(&ex, g, 0), "in");
            cudaGraphDestroy(g);
            for (int i = 0; i < 10; ++i) ck(cudaGraphLaunch(ex, st), "w");
            ck(cudaStreamSynchronize(st), "ws");
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "e0");
            ck(cudaEventCreate(&e1), "e1");
            constexpr int kReps = 50;
            ck(cudaEventRecord(e0, st), "r0");
            for (int i = 0; i < kReps; ++i) ck(cudaGraphLaunch(ex, st), "l");
            ck(cudaEventRecord(e1, st), "r1");
            ck(cudaEventSynchronize(e1), "s1");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "et");
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            cudaGraphExecDestroy(ex);
            return ms / kReps;
        };

        const float stock_ms = time_graph([&](int l) {
            const int b = l % kBanks;
            if (l & 1) q4_gr_write_norm_quant(d_r, d_bo, d_pinj, d_wn, d_xn, d_xnq, n_embd, hc, rows, eps, st);
            else q4_gr_norm_quant(d_r, d_wn, d_xn, d_xnq, n_embd, hc, rows, eps, st);
            q4_gr_down_silu_quant(8, d_wd[b], d_xnq, d_xn, d_lo, d_loq, d_inj, d_cnt, hc_dim, hc_lr, hc, true, rows, st);
            q4_gr_up_gate_mean_quant(14, d_wu[b], d_loq, d_lo, d_xn, d_mix, d_mxq, d_cnt, n_embd, hc, hc_lr, rows, st);
        });
        const float fused_ms = time_graph([&](int l) {
            const int b = l % kBanks;
            q4_gr_fused_read(8, d_wd[b], 0, nullptr, true, 14, d_wu[b], d_r,
                             (l & 1) ? d_bo : nullptr, (l & 1) ? d_pinj : nullptr,
                             d_wn, d_mix, d_mxq, d_inj, d_part, d_ssg, d_cnt, n_embd, hc, hc_lr, rows, eps, st);
        });
        std::printf("BENCH 80x GR (n=2048 hc=4 lr=256 Q8_0+Q6_K, T=%d): stock=%.3f ms/tok  fused=%.3f ms/tok  save=%.3f ms/tok (%.2fx)\n",
                    rows, stock_ms, fused_ms, stock_ms - fused_ms, stock_ms / fused_ms);

        cudaFree(d_r); cudaFree(d_bo); cudaFree(d_pinj); cudaFree(d_wn);
        cudaFree(d_xn); cudaFree(d_lo); cudaFree(d_inj); cudaFree(d_mix);
        cudaFree(d_part); cudaFree(d_ssg); cudaFree(d_xnq); cudaFree(d_loq);
        cudaFree(d_mxq); cudaFree(d_cnt);
    }
    for (int b = 0; b < kBanks; ++b) { cudaFree(d_wd[b]); cudaFree(d_wu[b]); }
}

}  // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(42);

    // 1. Real Qwen4 geometry (n_embd=2048, hc=4, hc_lr=256): Q8_0 down + Q6_K up, Q8_0+Q8_0, Q6_K+Q6_K, BF16+BF16, F16+F16
    for (int rows : {1, 2, 4, 8}) {
        test_case(8, 14, false, true, false, true,  2048, 4, 256, rows, rng, st, rows == 1 || rows == 4);
        test_case(8, 14, true,  true, false, true,  2048, 4, 256, rows, rng, st, rows == 1 || rows == 4);
        test_case(8, 8,  false, false, false, false, 2048, 4, 256, rows, rng, st, false);
    }
    // 2. All weight types + hc_lr=320 + n_embd=256 (KC=256 path) + split inject + odd rows=3
    test_case(14, 14, true,  true,  false, true,  512,  4, 256, 3, rng, st, true);
    test_case(30, 30, true,  true,  true,  true,  512,  4, 320, 3, rng, st, false);
    test_case(1,  1,  true,  true,  false, true,  512,  4, 320, 2, rng, st, false);
    test_case(8,  8,  true,  true,  true,  true,  256,  4, 320, 5, rng, st, false);
    test_case(8,  14, false, false, false, true,  256,  4, 256, 1, rng, st, false);

    std::printf("PASS qwen4_gr_fused_test (all quant types Q8_0/Q6_K/BF16/F16, KC=256/512, hc_lr=256/320, T=1..8, graph parity)\n");

    if (bench) run_bench(rng, st);

    cudaStreamDestroy(st);
    return 0;
}
