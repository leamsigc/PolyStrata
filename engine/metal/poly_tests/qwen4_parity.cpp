// metal/poly_tests/qwen4_parity.cpp - CPU reference parity tests for all Metal Qwen4 kernels + gdn_step_sigmoid.
#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "mmq.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/fp16.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

namespace p = strata::poly;
namespace k = strata::kernels;

namespace {

inline float sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }

int compare_q8_bytes(const Buffer& got_q, const Buffer& ref_q, size_t nbytes, const char* label) {
    auto gv = got_q.read<uint8_t>(nbytes);
    auto rv = ref_q.read<uint8_t>(nbytes);
    int bad = 0;
    for (size_t i = 0; i < nbytes; ++i) {
        if (gv[i] != rv[i]) {
            // Allow 1-LSB rounding difference in int8 code (bytes 4..35 of each 36-byte block) or half sum (bytes 2..3)
            const size_t off = i % 36;
            if (off >= 4 && std::abs(int(int8_t(gv[i])) - int(int8_t(rv[i]))) <= 1) continue;
            ++bad;
        }
    }
    std::printf("%s: %d byte mismatches out of %zu\n", label, bad, nbytes);
    return bad;
}

int test_gr(g::Stream s) {
    int bad = 0;
    const int n_embd = 256, hc = 4, hc_lr = 128, rows = 3;
    const float eps = 1e-6f;
    auto r = values(rows * hc * n_embd, 0.9f);
    auto bo = values(rows * n_embd, 0.5f);
    auto inj = values(rows * hc, 0.7f);
    auto wn = values(hc * n_embd, 0.2f);
    for (auto& v : wn) v += 1.0f;

    // 1) q4_gr_norm_quant & 2) q4_gr_write + q4_gr_write_norm_quant
    //    Test WRITE_PREV=0/1, QUANT=0/1, scalar fallback (n_embd=66), cached vec4 (256, 2048), uncached vec4 (4608).
    for (int ne : {66, 256, 2048, 4608}) {
        const int rcnt = (ne >= 2048) ? 2 : rows;
        auto rv = values(size_t(rcnt) * hc * ne, 0.9f);
        auto bov = values(size_t(rcnt) * ne, 0.5f);
        auto injv = values(size_t(rcnt) * hc, 0.7f);
        auto wnv = values(size_t(hc) * ne, 0.2f);
        for (auto& v : wnv) v += 1.0f;
        const bool can_q = (ne % 32) == 0;
        const size_t qb = can_q ? k::native_q8_1_bytes(ne, rcnt * hc) : 0;

        // WRITE_PREV = 0, QUANT = 0 and (when ne%32==0) QUANT = 1
        {
            Buffer dr(rv), dwn(wnv), dxn0(rv.size() * 4), dxn1(rv.size() * 4);
            Buffer dxq(std::max<size_t>(qb, 64)), dxq_ref(std::max<size_t>(qb, 64));
            p::q4_gr_norm_quant(dr.as(), dwn.as(), dxn0.as(), nullptr, ne, hc, rcnt, eps, s);
            if (can_q) {
                p::q4_gr_norm_quant(dr.as(), dwn.as(), dxn1.as(), dxq.ptr, ne, hc, rcnt, eps, s);
                k::native_quantize_q8_1(dxn1.as(), dxq_ref.ptr, ne * hc, rcnt, s);
            }
            ck(g::stream_synchronize(s));

            std::vector<float> ref_xn(rv.size());
            for (int t = 0; t < rcnt; ++t) {
                for (int c = 0; c < hc; ++c) {
                    double ss = 0;
                    const size_t off = size_t(t * hc + c) * ne;
                    for (int i = 0; i < ne; ++i) ss += double(rv[off + i]) * rv[off + i];
                    const float inv = 1.0f / std::sqrt(float(ss / ne) + eps);
                    for (int i = 0; i < ne; ++i) ref_xn[off + i] = rv[off + i] * inv * wnv[size_t(c) * ne + i];
                }
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_0_0 ne=%d xn", ne);
            bad += compare(dxn0.read(ref_xn.size()), ref_xn, lbl);
            if (can_q) {
                std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_0_1 ne=%d xn", ne);
                bad += compare(dxn1.read(ref_xn.size()), ref_xn, lbl);
                std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_0_1 ne=%d xq", ne);
                bad += compare_q8_bytes(dxq, dxq_ref, qb, lbl);
            }
        }

        // WRITE_PREV = 1, QUANT = 0 and (when ne%32==0) QUANT = 1
        {
            Buffer dr1(rv), dr2(rv), dr3(rv), dbo(bov), dinj(injv), dwn(wnv);
            Buffer dxn0(rv.size() * 4), dxn1(rv.size() * 4);
            Buffer dxq(std::max<size_t>(qb, 64)), dxq_ref(std::max<size_t>(qb, 64));
            p::q4_gr_write(dr1.as(), dbo.as(), dinj.as(), ne, hc, rcnt, s);
            p::q4_gr_write_norm_quant(dr2.as(), dbo.as(), dinj.as(), dwn.as(), dxn0.as(), nullptr, ne, hc, rcnt, eps, s);
            if (can_q) {
                p::q4_gr_write_norm_quant(dr3.as(), dbo.as(), dinj.as(), dwn.as(), dxn1.as(), dxq.ptr, ne, hc, rcnt, eps, s);
                k::native_quantize_q8_1(dxn1.as(), dxq_ref.ptr, ne * hc, rcnt, s);
            }
            ck(g::stream_synchronize(s));

            std::vector<float> ref_r = rv, ref_xn(rv.size());
            for (int t = 0; t < rcnt; ++t) {
                for (int c = 0; c < hc; ++c) {
                    const float gw = 2.0f * sig(injv[t * hc + c] / float(hc));
                    const size_t off = size_t(t * hc + c) * ne;
                    double ss = 0;
                    for (int i = 0; i < ne; ++i) {
                        ref_r[off + i] += bov[size_t(t) * ne + i] * gw;
                        ss += double(ref_r[off + i]) * ref_r[off + i];
                    }
                    const float inv = 1.0f / std::sqrt(float(ss / ne) + eps);
                    for (int i = 0; i < ne; ++i) ref_xn[off + i] = ref_r[off + i] * inv * wnv[size_t(c) * ne + i];
                }
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "q4_gr_write ne=%d r", ne);
            bad += compare(dr1.read(ref_r.size()), ref_r, lbl);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_1_0 ne=%d r", ne);
            bad += compare(dr2.read(ref_r.size()), ref_r, lbl);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_1_0 ne=%d xn", ne);
            bad += compare(dxn0.read(ref_xn.size()), ref_xn, lbl);
            if (can_q) {
                std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_1_1 ne=%d r", ne);
                bad += compare(dr3.read(ref_r.size()), ref_r, lbl);
                std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_1_1 ne=%d xn", ne);
                bad += compare(dxn1.read(ref_xn.size()), ref_xn, lbl);
                std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_1_1 ne=%d xq", ne);
                bad += compare_q8_bytes(dxq, dxq_ref, qb, lbl);
            }
        }
    }

    // 3) q4_gr_split_silu_quant + q4_gr_silu_quant
    {
        auto lo_inj = values(rows * (hc_lr + hc), 1.3f);
        Buffer dli(lo_inj), dlo(rows * hc_lr * 4), dinj_out(rows * hc * 4);
        const size_t qb = k::native_q8_1_bytes(hc_lr, rows);
        Buffer dq(qb), dq_ref(qb);
        p::q4_gr_split_silu_quant(dli.as(), dlo.as(), dq.ptr, dinj_out.as(), hc_lr, hc, rows, s);
        k::native_quantize_q8_1(dlo.as(), dq_ref.ptr, hc_lr, rows, s);
        ck(g::stream_synchronize(s));

        std::vector<float> ref_lo(rows * hc_lr), ref_inj(rows * hc);
        for (int t = 0; t < rows; ++t) {
            for (int k0 = 0; k0 < hc_lr; ++k0) {
                const float v = lo_inj[t * (hc_lr + hc) + k0] / float(hc);
                ref_lo[t * hc_lr + k0] = v * sig(v);
            }
            for (int c = 0; c < hc; ++c) ref_inj[t * hc + c] = lo_inj[t * (hc_lr + hc) + hc_lr + c];
        }
        bad += compare(dlo.read(ref_lo.size()), ref_lo, "q4_gr_split_silu_quant lo");
        bad += compare(dinj_out.read(ref_inj.size()), ref_inj, "q4_gr_split_silu_quant inj");
        bad += compare_q8_bytes(dq, dq_ref, qb, "q4_gr_split_silu_quant xq");

        // In-place q4_gr_silu_quant
        auto lo_in = values(rows * hc_lr, 1.1f);
        Buffer dlo2(lo_in), dq2(qb), dq2_ref(qb);
        p::q4_gr_silu_quant(dlo2.as(), dq2.ptr, hc_lr, hc, rows, s);
        k::native_quantize_q8_1(dlo2.as(), dq2_ref.ptr, hc_lr, rows, s);
        ck(g::stream_synchronize(s));
        std::vector<float> ref_lo2(rows * hc_lr);
        for (size_t i = 0; i < lo_in.size(); ++i) {
            const float v = lo_in[i] / float(hc);
            ref_lo2[i] = v * sig(v);
        }
        bad += compare(dlo2.read(ref_lo2.size()), ref_lo2, "q4_gr_silu_quant lo");
        bad += compare_q8_bytes(dq2, dq2_ref, qb, "q4_gr_silu_quant xq");
    }

    // 4) q4_gr_gate_mean_quant (hc=4 and hc=3; rows=1, 4, 64; n_embd=256, 2048; quant=true/false + scalar fallback)
    for (int hcv : {4, 3}) {
        for (int rcnt : {1, 4, 64}) {
            const int ne = (rcnt == 64 && hcv == 4) ? 2048 : n_embd;
            auto xn = values(size_t(rcnt) * hcv * ne, 0.8f);
            auto gate = values(size_t(rcnt) * hcv * ne, 1.2f);
            const size_t qb = k::native_q8_1_bytes(ne, rcnt);
            Buffer dxn(xn), dgate(gate), dmix(size_t(rcnt) * ne * 4), dmix_noq(size_t(rcnt) * ne * 4);
            Buffer dq(qb), dq_ref(qb);
            p::q4_gr_gate_mean_quant(dxn.as(), dgate.as(), dmix.as(), dq.ptr, ne, hcv, rcnt, s);
            p::q4_gr_gate_mean_quant(dxn.as(), dgate.as(), dmix_noq.as(), nullptr, ne, hcv, rcnt, s);
            k::native_quantize_q8_1(dmix.as(), dq_ref.ptr, ne, rcnt, s);
            ck(g::stream_synchronize(s));
            std::vector<float> ref_mix(size_t(rcnt) * ne, 0.0f);
            for (int t = 0; t < rcnt; ++t) {
                for (int d = 0; d < ne; ++d) {
                    float acc = 0;
                    for (int c = 0; c < hcv; ++c) {
                        const size_t idx = (size_t(t) * hcv + c) * ne + d;
                        acc += xn[idx] * sig(gate[idx]);
                    }
                    ref_mix[size_t(t) * ne + d] = acc / float(hcv);
                }
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "q4_gr_gate_mean hc=%d r=%d ne=%d", hcv, rcnt, ne);
            bad += compare(dmix.read(ref_mix.size()), ref_mix, lbl);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_gate_mean noq hc=%d r=%d ne=%d", hcv, rcnt, ne);
            bad += compare(dmix_noq.read(ref_mix.size()), ref_mix, lbl);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_gate_mean xq hc=%d r=%d ne=%d", hcv, rcnt, ne);
            bad += compare_q8_bytes(dq, dq_ref, qb, lbl);
        }
    }
    // Non-multiple-of-4 scalar fallback for q4_gr_gate_mean_quant (quant=false)
    {
        const int ne = 66, hcv = 4, rcnt = 4;
        auto xn = values(size_t(rcnt) * hcv * ne, 0.8f);
        auto gate = values(size_t(rcnt) * hcv * ne, 1.2f);
        Buffer dxn(xn), dgate(gate), dmix(size_t(rcnt) * ne * 4);
        p::q4_gr_gate_mean_quant(dxn.as(), dgate.as(), dmix.as(), nullptr, ne, hcv, rcnt, s);
        ck(g::stream_synchronize(s));
        std::vector<float> ref_mix(size_t(rcnt) * ne, 0.0f);
        for (int t = 0; t < rcnt; ++t) {
            for (int d = 0; d < ne; ++d) {
                float acc = 0;
                for (int c = 0; c < hcv; ++c) {
                    const size_t idx = (size_t(t) * hcv + c) * ne + d;
                    acc += xn[idx] * sig(gate[idx]);
                }
                ref_mix[size_t(t) * ne + d] = acc / float(hcv);
            }
        }
        bad += compare(dmix.read(ref_mix.size()), ref_mix, "q4_gr_gate_mean scalar fallback ne=66");
    }
    // Prefill microbenchmark for vectorized q4_gr_gate_mean_quant (512 x 2048 x hc=4 + Q8_1)
    {
        const int ne = 2048, hcv = 4, rcnt = 512;
        auto xn = values(size_t(rcnt) * hcv * ne, 0.8f);
        auto gate = values(size_t(rcnt) * hcv * ne, 1.2f);
        const size_t qb = k::native_q8_1_bytes(ne, rcnt);
        Buffer dxn(xn), dgate(gate), dmix(size_t(rcnt) * ne * 4), dq(qb);
        for (int it = 0; it < 3; ++it)
            p::q4_gr_gate_mean_quant(dxn.as(), dgate.as(), dmix.as(), dq.ptr, ne, hcv, rcnt, s);
        ck(g::stream_synchronize(s));
        const int iters = 20;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it)
            p::q4_gr_gate_mean_quant(dxn.as(), dgate.as(), dmix.as(), dq.ptr, ne, hcv, rcnt, s);
        ck(g::stream_synchronize(s));
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        const double bytes = double(size_t(rcnt) * (2 * hcv + 1) * ne * 4 + qb);
        std::printf("  bench q4_gr_gate_mean_vec4 r=512 ne=2048 hc=4 q8: %.3f ms/call (%.1f GB/s)\n",
                    ms, bytes / (ms * 1e6));
    }

    // 5) q4_shexp_gate_mul (rows=1, 4, 8)
    for (int sr : {1, 4, 8}) {
        auto wg = values(n_embd, 0.7f);
        auto x = values(sr * n_embd, 0.6f);
        auto fo = values(sr * n_embd, 0.9f);
        Buffer dwg(wg), dx(x), dfo(fo);
        p::q4_shexp_gate_mul(dwg.as(), dx.as(), dfo.as(), n_embd, sr, s);
        ck(g::stream_synchronize(s));
        std::vector<float> ref(sr * n_embd);
        for (int t = 0; t < sr; ++t) {
            double dot = 0.0;
            for (int d = 0; d < n_embd; ++d) dot += double(wg[d]) * double(x[size_t(t) * n_embd + d]);
            const float gval = sig(float(dot));
            for (int d = 0; d < n_embd; ++d) ref[size_t(t) * n_embd + d] = fo[size_t(t) * n_embd + d] * gval;
        }
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "q4_shexp_gate_mul rows=%d", sr);
        bad += compare(dfo.read(ref.size()), ref, lbl, 1e-5f);
    }

    // 6) q4_gr_up_gate_mean_quant (Q6_K, Q8_0, Q4_K; rows=1, 2, 4, 8; FP32 lo & Q8_1 lo; out_xq=non-null & null)
    for (int wt : {int(GGML_TYPE_Q6_K), int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q4_K)}) {
        const auto gt = ggml_type(wt);
        ggml_quantize_init(gt);
        const int ne = 256, hcv = 4, lr = 256;
        auto wf = values(hcv * ne * lr, 0.6f);
        std::vector<float> imp(lr, 1.0f);
        const size_t wb = k::native_mmvq_weight_bytes(wt, lr, hcv * ne);
        std::vector<uint8_t> packed(wb);
        ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, hcv * ne, lr, imp.data());
        std::vector<float> dwf(wf.size());
        ggml_get_type_traits(gt)->to_float(packed.data(), dwf.data(), dwf.size());
        Buffer dw(wb);
        dw.put(packed.data(), wb);

        for (int rcnt : {1, 2, 4, 8}) {
            auto lo = values(rcnt * lr, 0.8f);
            auto xn = values(rcnt * hcv * ne, 0.7f);
            const size_t lo_qb = k::native_q8_1_bytes(lr, rcnt);
            const size_t out_qb = k::native_q8_1_bytes(ne, rcnt);
            Buffer dlo(lo), dloq(lo_qb), dxn(xn);
            Buffer dgate(rcnt * hcv * ne * 4), dout_ref(rcnt * ne * 4), dq_ref(out_qb);
            Buffer dout_q8(rcnt * ne * 4), dout_q8_noq(rcnt * ne * 4), dq_q8(out_qb);
            Buffer dout_f32(rcnt * ne * 4), dout_f32_noq(rcnt * ne * 4), dq_f32(out_qb), dq_f32_ref(out_qb);

            // Legacy Q8_1 lo path vs unfused native_mmvq + q4_gr_gate_mean_quant
            k::native_quantize_q8_1(dlo.as(), dloq.ptr, lr, rcnt, s);
            k::native_mmvq(wt, dw.ptr, dloq.ptr, dgate.as(), lr, hcv * ne, rcnt, s);
            p::q4_gr_gate_mean_quant(dxn.as(), dgate.as(), dout_ref.as(), dq_ref.ptr, ne, hcv, rcnt, s);
            const bool ok_q8_1 = p::q4_gr_up_gate_mean_quant(dw.ptr, wt, dloq.ptr, dxn.as(), dout_q8.as(), dq_q8.ptr,
                                                             ne, hcv, lr, rcnt, s);
            const bool ok_q8_0 = p::q4_gr_up_gate_mean_quant(dw.ptr, wt, dloq.ptr, dxn.as(), dout_q8_noq.as(), nullptr,
                                                             ne, hcv, lr, rcnt, s);

            // Direct FP32 lo path (lo_xq = nullptr) vs exact CPU dequantized-weight reference
            const bool ok_f32_1 = p::q4_gr_up_gate_mean_quant(wt, dw.ptr, nullptr, dlo.as(), dxn.as(),
                                                              dout_f32.as(), dq_f32.ptr, nullptr, ne, hcv, lr, rcnt, s);
            const bool ok_f32_0 = p::q4_gr_up_gate_mean_quant(wt, dw.ptr, nullptr, dlo.as(), dxn.as(),
                                                              dout_f32_noq.as(), nullptr, nullptr, ne, hcv, lr, rcnt, s);
            k::native_quantize_q8_1(dout_f32.as(), dq_f32_ref.ptr, ne, rcnt, s);
            ck(g::stream_synchronize(s));
            if (!ok_q8_1 || !ok_q8_0 || !ok_f32_1 || !ok_f32_0) {
                std::printf("q4_gr_up_gate_mean_quant returned false for type=%s rows=%d\n", ggml_type_name(gt), rcnt);
                ++bad;
                continue;
            }

            std::vector<float> ref_f32(size_t(rcnt) * ne, 0.0f);
            for (int t = 0; t < rcnt; ++t) {
                for (int d = 0; d < ne; ++d) {
                    float acc = 0.0f;
                    for (int c = 0; c < hcv; ++c) {
                        const size_t wrow = size_t(c) * ne + d;
                        double dot = 0.0;
                        for (int k0 = 0; k0 < lr; ++k0)
                            dot += double(dwf[wrow * lr + k0]) * double(lo[size_t(t) * lr + k0]);
                        acc += xn[(size_t(t) * hcv + c) * ne + d] * sig(float(dot));
                    }
                    ref_f32[size_t(t) * ne + d] = acc * 0.25f;
                }
            }

            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up q8_lo %s r=%d q=1 out", ggml_type_name(gt), rcnt);
            bad += compare(dout_q8.read(rcnt * ne), dout_ref.read(rcnt * ne), lbl, 1e-4f);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up q8_lo %s r=%d q=0 out", ggml_type_name(gt), rcnt);
            bad += compare(dout_q8_noq.read(rcnt * ne), dout_ref.read(rcnt * ne), lbl, 1e-4f);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up q8_lo %s r=%d xq", ggml_type_name(gt), rcnt);
            bad += compare_q8_bytes(dq_q8, dq_ref, out_qb, lbl);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up f32_lo %s r=%d q=1 out", ggml_type_name(gt), rcnt);
            bad += compare(dout_f32.read(rcnt * ne), ref_f32, lbl, 1e-4f);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up f32_lo %s r=%d q=0 out", ggml_type_name(gt), rcnt);
            bad += compare(dout_f32_noq.read(rcnt * ne), ref_f32, lbl, 1e-4f);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up f32_lo %s r=%d xq", ggml_type_name(gt), rcnt);
            bad += compare_q8_bytes(dq_f32, dq_f32_ref, out_qb, lbl);
        }
    }

    // 7) swiglu_rows_quantize_q8_1 parity against swiglu_clamp_rows(INFINITY) + native_quantize_q8_1
    {
        const int nf = 512, sr = 16;
        auto gu = values(sr * 2 * nf, 1.5f);
        const size_t qb = k::native_q8_1_bytes(nf, sr);
        Buffer dgu(gu), dh(sr * nf * 4), dq_ref(qb), dq_got(qb);
        p::swiglu_clamp_rows(dgu.as(), dh.as(), nf, sr, INFINITY, s);
        k::native_quantize_q8_1(dh.as(), dq_ref.ptr, nf * sr, 1, s);
        p::swiglu_rows_quantize_q8_1(dgu.as(), dq_got.ptr, nf, sr, s);
        ck(g::stream_synchronize(s));
        bad += compare_q8_bytes(dq_got, dq_ref, qb, "swiglu_rows_quantize_q8_1");
    }

    // 8) q4_gr_down_silu_quant (Q8_0, Q4_K, Q6_K; has_inject=true/false; rows=1,2,4,8; quant=true/false)
    {
        Buffer dcnt(16 * sizeof(uint32_t));
        ck(g::memset_async(dcnt.ptr, 0, 16 * sizeof(uint32_t), s));
        for (int wt : {int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q6_K)}) {
            const auto gt = ggml_type(wt);
            ggml_quantize_init(gt);
            const int hc_dim = 1024, lr = 128, hcv = 4;
            std::vector<float> imp(hc_dim, 1.0f);
            for (bool has_inj : {true, false}) {
                const int n_out = has_inj ? (lr + hcv) : lr;
                auto wf = values(n_out * hc_dim, 0.5f);
                const size_t wb = k::native_mmvq_weight_bytes(wt, hc_dim, n_out);
                std::vector<uint8_t> packed(wb);
                ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, n_out, hc_dim, imp.data());
                std::vector<float> dwf(wf.size());
                ggml_get_type_traits(gt)->to_float(packed.data(), dwf.data(), dwf.size());
                Buffer dw(wb);
                dw.put(packed.data(), wb);

                for (int rcnt : {1, 2, 4, 8}) {
                    auto xn = values(rcnt * hc_dim, 0.6f);
                    const size_t xn_qb = k::native_q8_1_bytes(hc_dim, rcnt);
                    const size_t lo_qb = k::native_q8_1_bytes(lr, rcnt);
                    Buffer dxn(xn), dxnq(xn_qb);
                    k::native_quantize_q8_1(dxn.as(), dxnq.ptr, hc_dim, rcnt, s);
                    ck(g::stream_synchronize(s));

                    // Reconstruct exact dequantized Q8_1 input for CPU reference
                    auto xqb = dxnq.read<uint8_t>(xn_qb);
                    std::vector<float> xq_f(xn.size());
                    for (size_t i = 0; i < xn.size(); ++i) {
                        uint16_t dh;
                        std::memcpy(&dh, xqb.data() + (i / 32) * 36, 2);
                        xq_f[i] = ggml_fp16_to_fp32(dh) * float(reinterpret_cast<const int8_t*>(xqb.data())[(i / 32) * 36 + 4 + (i % 32)]);
                    }
                    std::vector<float> ref_lo(rcnt * lr), ref_inj(rcnt * hcv, 0.0f);
                    for (int t = 0; t < rcnt; ++t) {
                        for (int o = 0; o < n_out; ++o) {
                            double acc = 0.0;
                            for (int i = 0; i < hc_dim; ++i)
                                acc += double(dwf[size_t(o) * hc_dim + i]) * double(xq_f[size_t(t) * hc_dim + i]);
                            if (o < lr) {
                                const float v = float(acc) / float(hcv);
                                ref_lo[size_t(t) * lr + o] = v * sig(v);
                            } else {
                                ref_inj[size_t(t) * hcv + (o - lr)] = float(acc);
                            }
                        }
                    }

                    // Verify aliasing guard returns false, and null q8_cnt succeeds on Metal (fence-free follow-up quant).
                    if (has_inj && rcnt == 1) {
                        Buffer dlo_tmp(rcnt * lr * 4), dinj_tmp(rcnt * hcv * 4), dq_tmp(lo_qb);
                        if (p::q4_gr_down_silu_quant(wt, dw.ptr, dxnq.ptr, nullptr, dlo_tmp.as(), dxnq.ptr,
                                                     dinj_tmp.as(), dcnt.as<unsigned>(), hc_dim, lr, hcv, true, 1, s)) {
                            std::printf("FAIL: q4_gr_down_silu_quant allowed lo_xq == xn_xq\n");
                            ++bad;
                        }
                        if (!p::q4_gr_down_silu_quant(wt, dw.ptr, dxnq.ptr, nullptr, dlo_tmp.as(), dq_tmp.ptr,
                                                      dinj_tmp.as(), nullptr, hc_dim, lr, hcv, true, 1, s)) {
                            std::printf("FAIL: q4_gr_down_silu_quant rejected null q8_cnt on fence-free Metal path\n");
                            ++bad;
                        }
                    }

                    for (bool do_q : {true, false}) {
                        Buffer dlo_got(rcnt * lr * 4), dinj_got(rcnt * hcv * 4), dq_got(lo_qb), dq_ref(lo_qb);
                        ck(g::memset_async(dinj_got.ptr, 0, rcnt * hcv * 4, s));
                        const bool ok = p::q4_gr_down_silu_quant(
                            wt, dw.ptr, dxnq.ptr, nullptr, dlo_got.as(), do_q ? dq_got.ptr : nullptr,
                            has_inj ? dinj_got.as() : nullptr, do_q ? dcnt.as<unsigned>() : nullptr,
                            hc_dim, lr, hcv, has_inj, rcnt, s);
                        if (do_q) k::native_quantize_q8_1(dlo_got.as(), dq_ref.ptr, lr, rcnt, s);
                        ck(g::stream_synchronize(s));
                        if (!ok) {
                            std::printf("FAIL: q4_gr_down_silu_quant returned false (type=%s inj=%d r=%d q=%d)\n",
                                        ggml_type_name(gt), int(has_inj), rcnt, int(do_q));
                            ++bad;
                            continue;
                        }
                        char lbl[128];
                        std::snprintf(lbl, sizeof(lbl), "q4_gr_down %s inj=%d r=%d q=%d lo",
                                      ggml_type_name(gt), int(has_inj), rcnt, int(do_q));
                        bad += compare(dlo_got.read(ref_lo.size()), ref_lo, lbl, 1e-3f);
                        if (has_inj) {
                            std::snprintf(lbl, sizeof(lbl), "q4_gr_down %s inj=1 r=%d q=%d inj",
                                          ggml_type_name(gt), rcnt, int(do_q));
                            bad += compare(dinj_got.read(ref_inj.size()), ref_inj, lbl, 1e-3f);
                        }
                        if (do_q) {
                            std::snprintf(lbl, sizeof(lbl), "q4_gr_down %s inj=%d r=%d xq",
                                          ggml_type_name(gt), int(has_inj), rcnt);
                            bad += compare_q8_bytes(dq_got, dq_ref, lo_qb, lbl);
                        }
                    }
                }
            }
        }

        // 8b) 50-iteration back-to-back wait-free coherence & self-reset stress test (260 TGs, alternating inputs)
        const int s_hc_dim = 2048, s_lr = 256, s_hc = 4, s_nout = s_lr + s_hc, s_iters = 50;
        std::vector<float> s_imp(s_hc_dim, 1.0f);
        for (int wt : {int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q6_K)}) {
            const auto gt = ggml_type(wt);
            ggml_quantize_init(gt);
            auto wf = values(s_nout * s_hc_dim, 0.5f);
            const size_t wb = k::native_mmvq_weight_bytes(wt, s_hc_dim, s_nout);
            std::vector<uint8_t> packed(wb);
            ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, s_nout, s_hc_dim, s_imp.data());
            Buffer dw(wb);
            dw.put(packed.data(), wb);

            for (int rcnt : {1, 4, 8}) {
                auto xn_a = values(rcnt * s_hc_dim, 0.6f);
                auto xn_b = values(rcnt * s_hc_dim, 0.9f);
                for (size_t i = 0; i < xn_b.size(); ++i) xn_b[i] = -xn_b[i] * 0.7f + 0.15f;
                const size_t xn_qb = k::native_q8_1_bytes(s_hc_dim, rcnt);
                const size_t lo_qb = k::native_q8_1_bytes(s_lr, rcnt);
                Buffer dxna(xn_a), dxnb(xn_b), dxnqa(xn_qb), dxnqb(xn_qb);
                k::native_quantize_q8_1(dxna.as(), dxnqa.ptr, s_hc_dim, rcnt, s);
                k::native_quantize_q8_1(dxnb.as(), dxnqb.ptr, s_hc_dim, rcnt, s);

                // Compute exact reference Q8_1 for input A and input B via unfused native_mmvq + q4_gr_split_silu_quant
                Buffer dli_a(rcnt * s_nout * 4), dli_b(rcnt * s_nout * 4);
                Buffer dlo_ra(rcnt * s_lr * 4), dlo_rb(rcnt * s_lr * 4);
                Buffer dinj_ra(rcnt * s_hc * 4), dinj_rb(rcnt * s_hc * 4);
                Buffer dq_ra(lo_qb), dq_rb(lo_qb);
                k::native_mmvq(wt, dw.ptr, dxnqa.ptr, dli_a.as(), s_hc_dim, s_nout, rcnt, s);
                p::q4_gr_split_silu_quant(dli_a.as(), dlo_ra.as(), dq_ra.ptr, dinj_ra.as(), s_lr, s_hc, rcnt, s);
                k::native_mmvq(wt, dw.ptr, dxnqb.ptr, dli_b.as(), s_hc_dim, s_nout, rcnt, s);
                p::q4_gr_split_silu_quant(dli_b.as(), dlo_rb.as(), dq_rb.ptr, dinj_rb.as(), s_lr, s_hc, rcnt, s);

                // Launch 50 back-to-back fused dispatches with NO sync and NO counter re-zeroing in between!
                Buffer dlo_work(rcnt * s_lr * 4), dinj_work(rcnt * s_hc * 4);
                Buffer dq_all(size_t(s_iters) * lo_qb);
                ck(g::memset_async(dq_all.ptr, 0x5A, size_t(s_iters) * lo_qb, s));
                for (int it = 0; it < s_iters; ++it) {
                    const void* xq_in = (it & 1) ? dxnqb.ptr : dxnqa.ptr;
                    uint8_t* dst_q = static_cast<uint8_t*>(dq_all.ptr) + size_t(it) * lo_qb;
                    const bool ok = p::q4_gr_down_silu_quant(
                        wt, dw.ptr, xq_in, nullptr, dlo_work.as(), dst_q, dinj_work.as(),
                        dcnt.as<unsigned>(), s_hc_dim, s_lr, s_hc, true, rcnt, s);
                    if (!ok) ++bad;
                }
                ck(g::stream_synchronize(s));

                auto got_all = dq_all.read<uint8_t>(size_t(s_iters) * lo_qb);
                auto ref_a = dq_ra.read<uint8_t>(lo_qb);
                auto ref_b = dq_rb.read<uint8_t>(lo_qb);
                int stress_bad = 0;
                const size_t nblk = lo_qb / 36;
                for (int it = 0; it < s_iters; ++it) {
                    const uint8_t* gp = got_all.data() + size_t(it) * lo_qb;
                    const uint8_t* rp = (it & 1) ? ref_b.data() : ref_a.data();
                    for (size_t b = 0; b < nblk; ++b) {
                        uint16_t gd_h, gs_h, rd_h, rs_h;
                        std::memcpy(&gd_h, gp + b * 36, 2); std::memcpy(&gs_h, gp + b * 36 + 2, 2);
                        std::memcpy(&rd_h, rp + b * 36, 2); std::memcpy(&rs_h, rp + b * 36 + 2, 2);
                        const float gd = ggml_fp16_to_fp32(gd_h), gs = ggml_fp16_to_fp32(gs_h);
                        const float rd = ggml_fp16_to_fp32(rd_h), rs = ggml_fp16_to_fp32(rs_h);
                        if (std::abs(gd - rd) > 1e-4f + 2e-3f * std::abs(rd)) ++stress_bad;
                        if (std::abs(gs - rs) > 1e-3f + 2e-3f * std::abs(rs)) ++stress_bad;
                        for (int j = 0; j < 32; ++j) {
                            if (std::abs(int(int8_t(gp[b * 36 + 4 + j])) - int(int8_t(rp[b * 36 + 4 + j]))) > 1)
                                ++stress_bad;
                        }
                    }
                }
                auto cnt_vals = dcnt.read<uint32_t>(16);
                for (uint32_t v : cnt_vals) if (v != 0u) ++stress_bad;
                std::printf("q4_gr_down stress 50x %s r=%d: %d mismatches\n", ggml_type_name(gt), rcnt, stress_bad);
                bad += stress_bad;
            }
        }

        // 8c) Odd n_out tail test (hc=3, has_inject=true -> n_out=131) to exercise NR=2 odd tail
        {
            const int o_hc_dim = 512, o_lr = 128, o_hc = 3, o_nout = o_lr + o_hc, o_rows = 2;
            std::vector<float> o_imp(o_hc_dim, 1.0f);
            for (int wt : {int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q6_K)}) {
                const auto gt = ggml_type(wt);
                ggml_quantize_init(gt);
                auto wf = values(o_nout * o_hc_dim, 0.5f);
                const size_t wb = k::native_mmvq_weight_bytes(wt, o_hc_dim, o_nout);
                std::vector<uint8_t> packed(wb);
                ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, o_nout, o_hc_dim, o_imp.data());
                Buffer dw(wb);
                dw.put(packed.data(), wb);
                auto xn = values(o_rows * o_hc_dim, 0.6f);
                const size_t xn_qb = k::native_q8_1_bytes(o_hc_dim, o_rows);
                Buffer dxn(xn), dxnq(xn_qb), dli(o_rows * o_nout * 4);
                Buffer dlo_r(o_rows * o_lr * 4), dinj_r(o_rows * o_hc * 4);
                Buffer dlo_g(o_rows * o_lr * 4), dinj_g(o_rows * o_hc * 4);
                k::native_quantize_q8_1(dxn.as(), dxnq.ptr, o_hc_dim, o_rows, s);
                k::native_mmvq(wt, dw.ptr, dxnq.ptr, dli.as(), o_hc_dim, o_nout, o_rows, s);
                p::q4_gr_split_silu_quant(dli.as(), dlo_r.as(), nullptr, dinj_r.as(), o_lr, o_hc, o_rows, s);
                const bool ok = p::q4_gr_down_silu_quant(wt, dw.ptr, dxnq.ptr, nullptr, dlo_g.as(), nullptr,
                                                         dinj_g.as(), nullptr, o_hc_dim, o_lr, o_hc, true, o_rows, s);
                ck(g::stream_synchronize(s));
                if (!ok) { ++bad; continue; }
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "q4_gr_down odd_nout %s lo", ggml_type_name(gt));
                bad += compare(dlo_g.read(o_rows * o_lr), dlo_r.read(o_rows * o_lr), lbl, 1e-4f);
                std::snprintf(lbl, sizeof(lbl), "q4_gr_down odd_nout %s inj", ggml_type_name(gt));
                bad += compare(dinj_g.read(o_rows * o_hc), dinj_r.read(o_rows * o_hc), lbl, 1e-4f);
            }
        }

        // 8d) Metal Graph / ICB capture + replay parity for full 3-stage GR pipeline (norm -> down -> up),
        //     testing BOTH direct FP32-lo path (lo_xq=null) and legacy Q8_1-lo follow-up path (lo_xq!=null).
        {
            const int g_ne = 512, g_hc = 4, g_hcdim = g_ne * g_hc, g_lr = 256, g_nout = g_lr + g_hc;
            struct PairCase { int down_wt; int up_wt; bool use_f32_lo; bool out_q; };
            const PairCase pairs[] = {
                {int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q6_K), true,  true},
                {int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q4_K), true,  true},
                {int(GGML_TYPE_Q6_K), int(GGML_TYPE_Q8_0), true,  false},
                {int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q6_K), false, true},
                {int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q4_K), false, false},
            };
            for (const auto& pc : pairs) {
                const auto gd = ggml_type(pc.down_wt), gu = ggml_type(pc.up_wt);
                ggml_quantize_init(gd);
                ggml_quantize_init(gu);
                std::vector<float> imp_d(g_hcdim, 1.0f), imp_u(g_lr, 1.0f);
                auto wdf = values(size_t(g_nout) * g_hcdim, 0.4f);
                auto wuf = values(size_t(g_hcdim) * g_lr, 0.5f);
                const size_t wdb = k::native_mmvq_weight_bytes(pc.down_wt, g_hcdim, g_nout);
                const size_t wub = k::native_mmvq_weight_bytes(pc.up_wt, g_lr, g_hcdim);
                std::vector<uint8_t> pkd(wdb), pku(wub);
                ggml_quantize_chunk(gd, wdf.data(), pkd.data(), 0, g_nout, g_hcdim, imp_d.data());
                ggml_quantize_chunk(gu, wuf.data(), pku.data(), 0, g_hcdim, g_lr, imp_u.data());
                Buffer dwd(wdb), dwu(wub);
                dwd.put(pkd.data(), wdb);
                dwu.put(pku.data(), wub);

                auto wn_g = values(g_hcdim, 0.2f);
                for (auto& v : wn_g) v += 1.0f;
                Buffer dwn(wn_g);

                for (int rcnt : {1, 2, 4, 8}) {
                    auto rv = values(size_t(rcnt) * g_hcdim, 0.7f);
                    auto bov = values(size_t(rcnt) * g_ne, 0.4f);
                    auto pinj = values(size_t(rcnt) * g_hc, 0.5f);
                    const size_t xn_qb = k::native_q8_1_bytes(g_hcdim, rcnt);
                    const size_t lo_qb = k::native_q8_1_bytes(g_lr, rcnt);
                    const size_t out_qb = k::native_q8_1_bytes(g_ne, rcnt);

                    Buffer dr_dir(rv), dr_grp(rv), dbo(bov), dpinj(pinj);
                    Buffer dxn_dir(size_t(rcnt) * g_hcdim * 4), dxn_grp(size_t(rcnt) * g_hcdim * 4);
                    Buffer dxnq_dir(xn_qb), dxnq_grp(xn_qb);
                    Buffer dlo_dir(size_t(rcnt) * g_lr * 4), dlo_grp(size_t(rcnt) * g_lr * 4);
                    Buffer dloq_dir(lo_qb), dloq_grp(lo_qb);
                    Buffer dinj_dir(size_t(rcnt) * g_hc * 4), dinj_grp(size_t(rcnt) * g_hc * 4);
                    Buffer dout_dir(size_t(rcnt) * g_ne * 4), dout_grp(size_t(rcnt) * g_ne * 4);
                    Buffer doutq_dir(out_qb), doutq_grp(out_qb);

                    auto run_chain = [&](Buffer& dr, Buffer& dxn, Buffer& dxnq, Buffer& dlo, Buffer& dloq,
                                         Buffer& dinj, Buffer& dout, Buffer& doutq) {
                        p::q4_gr_write_norm_quant(dr.as(), dbo.as(), dpinj.as(), dwn.as(), dxn.as(), dxnq.ptr,
                                                  g_ne, g_hc, rcnt, 1e-6f, s);
                        const bool ok1 = p::q4_gr_down_silu_quant(
                            pc.down_wt, dwd.ptr, dxnq.ptr, nullptr, dlo.as(),
                            pc.use_f32_lo ? nullptr : dloq.ptr, dinj.as(), nullptr,
                            g_hcdim, g_lr, g_hc, true, rcnt, s);
                        const bool ok2 = pc.use_f32_lo
                            ? p::q4_gr_up_gate_mean_quant(pc.up_wt, dwu.ptr, nullptr, dlo.as(), dxn.as(),
                                                          dout.as(), pc.out_q ? doutq.ptr : nullptr, nullptr,
                                                          g_ne, g_hc, g_lr, rcnt, s)
                            : p::q4_gr_up_gate_mean_quant(dwu.ptr, pc.up_wt, dloq.ptr, dxn.as(),
                                                          dout.as(), pc.out_q ? doutq.ptr : nullptr,
                                                          g_ne, g_hc, g_lr, rcnt, s);
                        if (!ok1 || !ok2) ++bad;
                    };

                    // Direct stream execution
                    run_chain(dr_dir, dxn_dir, dxnq_dir, dlo_dir, dloq_dir, dinj_dir, dout_dir, doutq_dir);
                    ck(g::stream_synchronize(s));

                    // Captured Metal Graph / ICB replay (verify repeatability & hazard barriers)
                    g::Graph gr = nullptr;
                    g::GraphExec gx = nullptr;
                    ck(g::begin_capture(s));
                    run_chain(dr_grp, dxn_grp, dxnq_grp, dlo_grp, dloq_grp, dinj_grp, dout_grp, doutq_grp);
                    ck(g::end_capture(s, &gr));
                    ck(g::graph_instantiate(&gx, gr));
                    ck(g::graph_launch(gx, s));
                    ck(g::stream_synchronize(s));
                    ck(g::graph_exec_destroy(gx));
                    ck(g::graph_destroy(gr));

                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "q4_gr graph %s+%s f32lo=%d oq=%d r=%d out",
                                  ggml_type_name(gd), ggml_type_name(gu), int(pc.use_f32_lo), int(pc.out_q), rcnt);
                    bad += compare(dout_grp.read(size_t(rcnt) * g_ne), dout_dir.read(size_t(rcnt) * g_ne), lbl, 0.0f);
                    std::snprintf(lbl, sizeof(lbl), "q4_gr graph %s+%s f32lo=%d oq=%d r=%d inj",
                                  ggml_type_name(gd), ggml_type_name(gu), int(pc.use_f32_lo), int(pc.out_q), rcnt);
                    bad += compare(dinj_grp.read(size_t(rcnt) * g_hc), dinj_dir.read(size_t(rcnt) * g_hc), lbl, 0.0f);
                    if (pc.out_q) {
                        auto gv = doutq_grp.read<uint8_t>(out_qb);
                        auto dv = doutq_dir.read<uint8_t>(out_qb);
                        if (std::memcmp(gv.data(), dv.data(), out_qb) != 0) {
                            std::printf("FAIL: %s xq byte mismatch vs direct\n", lbl);
                            ++bad;
                        }
                    }
                }
            }
        }
    }

    // 9) q4_mul_sigmoid_q8_1 (rows = 1, 4, 8) against exact CPU reference and unfused mul_sigmoid + native_quantize_q8_1
    for (int rcnt : {1, 4, 8}) {
        const int head_dim = 256, n_head = 16;
        const int d_inner = n_head * head_dim;
        auto att = values(rcnt * d_inner, 0.8f);
        auto qg = values(rcnt * 2 * d_inner, 1.4f);
        const size_t qb = k::native_q8_1_bytes(d_inner, rcnt);
        Buffer datt_f(att), datt_u(att), dqg(qg), dq_fus(qb), dq_unf(qb), dq_cpu(qb);

        p::q4_mul_sigmoid_q8_1(datt_f.as(), dqg.as(), dq_fus.ptr, head_dim, n_head, rcnt, s);
        p::mul_sigmoid(datt_u.as(), dqg.as() + head_dim, head_dim, rcnt * n_head, 2 * head_dim, false, s);
        k::native_quantize_q8_1(datt_u.as(), dq_unf.ptr, d_inner, rcnt, s);

        std::vector<float> ref_y(rcnt * d_inner);
        for (int t = 0; t < rcnt; ++t) {
            for (int h = 0; h < n_head; ++h) {
                for (int d = 0; d < head_dim; ++d) {
                    const size_t ai = (size_t(t) * n_head + h) * head_dim + d;
                    const size_t gi = (size_t(t) * n_head + h) * (2 * head_dim) + head_dim + d;
                    ref_y[ai] = att[ai] * sig(qg[gi]);
                }
            }
        }
        Buffer dref_y(ref_y);
        k::native_quantize_q8_1(dref_y.as(), dq_cpu.ptr, d_inner, rcnt, s);
        ck(g::stream_synchronize(s));

        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "q4_mul_sigmoid_q8_1 r=%d vs unfused", rcnt);
        bad += compare_q8_bytes(dq_fus, dq_unf, qb, lbl);
        // Also verify against CPU FP32 reference (dequantized Q8_1 values + block scales/sums)
        auto gv = dq_fus.read<uint8_t>(qb);
        auto cv = dq_cpu.read<uint8_t>(qb);
        int cpu_bad = 0;
        const size_t nblk = qb / 36;
        for (size_t b = 0; b < nblk; ++b) {
            uint16_t gd_h, gs_h, cd_h, cs_h;
            std::memcpy(&gd_h, gv.data() + b * 36, 2);
            std::memcpy(&gs_h, gv.data() + b * 36 + 2, 2);
            std::memcpy(&cd_h, cv.data() + b * 36, 2);
            std::memcpy(&cs_h, cv.data() + b * 36 + 2, 2);
            const float gd = ggml_fp16_to_fp32(gd_h), gs = ggml_fp16_to_fp32(gs_h);
            const float cd = ggml_fp16_to_fp32(cd_h), cs = ggml_fp16_to_fp32(cs_h);
            if (std::abs(gd - cd) > 1e-4f + 2e-3f * std::abs(cd)) ++cpu_bad;
            if (std::abs(gs - cs) > 1e-3f + 2e-3f * std::abs(cs)) ++cpu_bad;
            for (int j = 0; j < 32; ++j) {
                if (std::abs(int(int8_t(gv[b * 36 + 4 + j])) - int(int8_t(cv[b * 36 + 4 + j]))) > 1) ++cpu_bad;
            }
        }
        std::printf("q4_mul_sigmoid_q8_1 r=%d vs cpu: %d mismatches across %zu blocks\n", rcnt, cpu_bad, nblk);
        bad += cpu_bad;
    }
    return bad;
}

void bench_gr_decode(g::Stream s) {
    const int ne = 2048, hc = 4, hc_dim = ne * hc, lr = 256, n_out = lr + hc;
    const int n_calls = 80; // exact Qwen4 calls/token (40 layers x 2 sub-layers)
    const int rounds = 5;
    const int reps_per_round = 16; // >= 25 ms/round so M4 GPU stays at peak clock

    auto bench_graph = [&](const char* label, double bytes_per_call, auto&& emit_one) {
        // Warmup once outside capture so pipeline is compiled
        emit_one(0);
        ck(g::stream_synchronize(s));

        g::Graph gr = nullptr;
        g::GraphExec gx = nullptr;
        ck(g::begin_capture(s));
        for (int i = 0; i < n_calls; ++i) emit_one(i);
        ck(g::end_capture(s, &gr));
        ck(g::graph_instantiate(&gx, gr));

        // Warmup graph
        ck(g::graph_launch(gx, s));
        ck(g::stream_synchronize(s));

        double best_us = 1e30;
        for (int rd = 0; rd < rounds; ++rd) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps_per_round; ++r) ck(g::graph_launch(gx, s));
            ck(g::stream_synchronize(s));
            const auto t1 = std::chrono::steady_clock::now();
            const double us_per_call =
                std::chrono::duration<double, std::micro>(t1 - t0).count() / double(reps_per_round * n_calls);
            best_us = std::min(best_us, us_per_call);
        }
        ck(g::graph_exec_destroy(gx));
        ck(g::graph_destroy(gr));
        const double ms_per_tok = (best_us * double(n_calls)) / 1000.0;
        const double gbps = bytes_per_call / (best_us * 1e3);
        std::printf("  bench %-40s: %6.2f us/call | %5.2f ms/80 | %6.2f GB/s\n",
                    label, best_us, ms_per_tok, gbps);
    };

    // 1) q4_gr_norm_quant (WRITE_PREV=0) & q4_gr_write_norm_quant (WRITE_PREV=1), QUANT=1
    for (int rcnt : {1, 2}) {
        const int w_copies = 80; // 80 * 32 KiB = 2.56 MiB (exact 40-layer x 2 footprint)
        auto r = values(size_t(rcnt) * hc_dim, 0.8f);
        auto bo = values(size_t(rcnt) * ne, 0.5f);
        auto inj = values(size_t(rcnt) * hc, 0.4f);
        auto wn1 = values(size_t(hc_dim), 0.2f);
        for (auto& v : wn1) v += 1.0f;
        Buffer dr(r), dbo(bo), dinj(inj), dxn(size_t(rcnt) * hc_dim * 4);
        const size_t xq_b = k::native_q8_1_bytes(ne, rcnt * hc);
        Buffer dxq(xq_b);
        Buffer dwn(size_t(w_copies) * hc_dim * 4);
        for (int c = 0; c < w_copies; ++c)
            ck(g::memcpy_sync(static_cast<uint8_t*>(dwn.ptr) + size_t(c) * hc_dim * 4,
                              wn1.data(), size_t(hc_dim) * 4, g::kHostToDevice));
        char lbl[96];
        const double bytes0 = double(2ULL * size_t(rcnt) * hc_dim * 4 + size_t(hc_dim) * 4 + xq_b);
        std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_0_1 r=%d", rcnt);
        bench_graph(lbl, bytes0, [&](int i) {
            const float* wnp = dwn.as() + size_t(i % w_copies) * hc_dim;
            p::q4_gr_norm_quant(dr.as(), wnp, dxn.as(), dxq.ptr, ne, hc, rcnt, 1e-6f, s);
        });
        const double bytes1 = double(3ULL * size_t(rcnt) * hc_dim * 4 + size_t(rcnt) * ne * 4 + size_t(hc_dim) * 4 + xq_b);
        std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_1_1 r=%d", rcnt);
        bench_graph(lbl, bytes1, [&](int i) {
            const float* wnp = dwn.as() + size_t(i % w_copies) * hc_dim;
            p::q4_gr_write_norm_quant(dr.as(), dbo.as(), dinj.as(), wnp, dxn.as(), dxq.ptr, ne, hc, rcnt, 1e-6f, s);
        });
    }

    // 2) q4_gr_down_silu_quant (Q8_0, Q6_K, Q4_K; rows=1, 2; with and without lo_xq)
    for (int wt : {int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q6_K), int(GGML_TYPE_Q4_K)}) {
        const auto gt = ggml_type(wt);
        ggml_quantize_init(gt);
        const size_t wb = k::native_mmvq_weight_bytes(wt, hc_dim, n_out);
        const int copies = std::max(1, int((15ULL << 20) / wb)); // ~15 MiB total (< 20 MiB VRAM, busts 8 MiB SLC)
        auto wf = values(size_t(n_out) * hc_dim, 0.5f);
        std::vector<float> imp(hc_dim, 1.0f);
        std::vector<uint8_t> packed(wb);
        ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, n_out, hc_dim, imp.data());
        Buffer dw(wb * size_t(copies));
        for (int c = 0; c < copies; ++c)
            ck(g::memcpy_sync(static_cast<uint8_t*>(dw.ptr) + size_t(c) * wb, packed.data(), wb, g::kHostToDevice));
        Buffer dcnt(16 * sizeof(uint32_t));
        ck(g::memset_async(dcnt.ptr, 0, 16 * sizeof(uint32_t), s));

        for (int rcnt : {1, 2}) {
            auto xn = values(size_t(rcnt) * hc_dim, 0.6f);
            const size_t xn_qb = k::native_q8_1_bytes(hc_dim, rcnt);
            const size_t lo_qb = k::native_q8_1_bytes(lr, rcnt);
            Buffer dxn(xn), dxnq(xn_qb), dlo(size_t(rcnt) * lr * 4), dinj(size_t(rcnt) * hc * 4), dloq(lo_qb);
            k::native_quantize_q8_1(dxn.as(), dxnq.ptr, hc_dim, rcnt, s);
            ck(g::stream_synchronize(s));

            for (bool do_q : {false, true}) {
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "q4_gr_down %s r=%d q=%d", ggml_type_name(gt), rcnt, int(do_q));
                const double bytes = double(wb + xn_qb + size_t(rcnt) * (lr + hc) * 4 + (do_q ? lo_qb : 0));
                bench_graph(lbl, bytes, [&](int i) {
                    const void* wp = static_cast<const uint8_t*>(dw.ptr) + size_t(i % copies) * wb;
                    p::q4_gr_down_silu_quant(wt, wp, dxnq.ptr, nullptr, dlo.as(),
                                             do_q ? dloq.ptr : nullptr, dinj.as(),
                                             do_q ? dcnt.as<unsigned>() : nullptr,
                                             hc_dim, lr, hc, true, rcnt, s);
                });
            }
        }
    }

    // 3) q4_gr_up_gate_mean_quant (Q6_K, Q4_K, Q8_0; rows=1, 2; QUANT=1)
    for (int wt : {int(GGML_TYPE_Q6_K), int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q8_0)}) {
        const auto gt = ggml_type(wt);
        ggml_quantize_init(gt);
        const size_t wb = k::native_mmvq_weight_bytes(wt, lr, hc_dim);
        const int copies = std::max(1, int((15ULL << 20) / wb)); // ~15 MiB total (< 20 MiB VRAM)
        auto wf = values(size_t(hc_dim) * lr, 0.6f);
        std::vector<float> imp(lr, 1.0f);
        std::vector<uint8_t> packed(wb);
        ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, hc_dim, lr, imp.data());
        Buffer dw(wb * size_t(copies));
        for (int c = 0; c < copies; ++c)
            ck(g::memcpy_sync(static_cast<uint8_t*>(dw.ptr) + size_t(c) * wb, packed.data(), wb, g::kHostToDevice));

        for (int rcnt : {1, 2}) {
            auto lo = values(size_t(rcnt) * lr, 0.8f);
            auto xn = values(size_t(rcnt) * hc_dim, 0.7f);
            const size_t lo_qb = k::native_q8_1_bytes(lr, rcnt);
            const size_t out_qb = k::native_q8_1_bytes(ne, rcnt);
            Buffer dlo(lo), dloq(lo_qb), dxn(xn), dout(size_t(rcnt) * ne * 4), doutq(out_qb);
            k::native_quantize_q8_1(dlo.as(), dloq.ptr, lr, rcnt, s);
            ck(g::stream_synchronize(s));

            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up %s r=%d f32_lo", ggml_type_name(gt), rcnt);
            const double bytes_f32 = double(wb + size_t(rcnt) * lr * 4 + size_t(rcnt) * (hc_dim + ne) * 4 + out_qb);
            bench_graph(lbl, bytes_f32, [&](int i) {
                const void* wp = static_cast<const uint8_t*>(dw.ptr) + size_t(i % copies) * wb;
                p::q4_gr_up_gate_mean_quant(wt, wp, nullptr, dlo.as(), dxn.as(), dout.as(), doutq.ptr, nullptr,
                                            ne, hc, lr, rcnt, s);
            });
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up %s r=%d q8_lo", ggml_type_name(gt), rcnt);
            const double bytes = double(wb + lo_qb + size_t(rcnt) * (hc_dim + ne) * 4 + out_qb);
            bench_graph(lbl, bytes, [&](int i) {
                const void* wp = static_cast<const uint8_t*>(dw.ptr) + size_t(i % copies) * wb;
                p::q4_gr_up_gate_mean_quant(wp, wt, dloq.ptr, dxn.as(), dout.as(), doutq.ptr,
                                            ne, hc, lr, rcnt, s);
            });
        }
    }

    // 4) Full 3-stage Qwen4 GR chain (write_norm -> down Q8_0 f32-lo -> up Q6_K f32-lo), 80 calls/tok (< 18 MiB VRAM)
    {
        const int wt_d = int(GGML_TYPE_Q8_0), wt_u = int(GGML_TYPE_Q6_K);
        ggml_quantize_init(ggml_type(wt_d));
        ggml_quantize_init(ggml_type(wt_u));
        const size_t wdb = k::native_mmvq_weight_bytes(wt_d, hc_dim, n_out);
        const size_t wub = k::native_mmvq_weight_bytes(wt_u, lr, hc_dim);
        const int copies = 4; // 4 * (2.16 + 1.64) = 15.2 MiB (< 20 MiB VRAM, busts 8 MiB SLC)
        auto wdf = values(size_t(n_out) * hc_dim, 0.4f);
        auto wuf = values(size_t(hc_dim) * lr, 0.5f);
        std::vector<float> imp_d(hc_dim, 1.0f), imp_u(lr, 1.0f);
        std::vector<uint8_t> pkd(wdb), pku(wub);
        ggml_quantize_chunk(ggml_type(wt_d), wdf.data(), pkd.data(), 0, n_out, hc_dim, imp_d.data());
        ggml_quantize_chunk(ggml_type(wt_u), wuf.data(), pku.data(), 0, hc_dim, lr, imp_u.data());
        Buffer dwd(wdb * copies), dwu(wub * copies);
        for (int c = 0; c < copies; ++c) {
            ck(g::memcpy_sync(static_cast<uint8_t*>(dwd.ptr) + size_t(c) * wdb, pkd.data(), wdb, g::kHostToDevice));
            ck(g::memcpy_sync(static_cast<uint8_t*>(dwu.ptr) + size_t(c) * wub, pku.data(), wub, g::kHostToDevice));
        }
        auto wn1 = values(hc_dim, 0.2f);
        for (auto& v : wn1) v += 1.0f;
        Buffer dwn(size_t(copies) * hc_dim * 4);
        for (int c = 0; c < copies; ++c)
            ck(g::memcpy_sync(static_cast<uint8_t*>(dwn.ptr) + size_t(c) * hc_dim * 4,
                              wn1.data(), size_t(hc_dim) * 4, g::kHostToDevice));

        for (int rcnt : {1, 2}) {
            auto r = values(size_t(rcnt) * hc_dim, 0.7f);
            auto bo = values(size_t(rcnt) * ne, 0.5f);
            auto pinj = values(size_t(rcnt) * hc, 0.4f);
            const size_t xn_qb = k::native_q8_1_bytes(hc_dim, rcnt);
            const size_t out_qb = k::native_q8_1_bytes(ne, rcnt);
            Buffer dr(r), dbo(bo), dpinj(pinj), dxn(size_t(rcnt) * hc_dim * 4), dxnq(xn_qb);
            Buffer dlo(size_t(rcnt) * lr * 4), dinj(size_t(rcnt) * hc * 4);
            Buffer dout(size_t(rcnt) * ne * 4), doutq(out_qb);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "q4_gr FULL chain Q8+Q6 r=%d", rcnt);
            const double bytes = double(wdb + wub + size_t(hc_dim) * 4 +
                                        size_t(rcnt) * (4 * hc_dim + 2 * ne + lr + hc) * 4 + xn_qb + out_qb);
            bench_graph(lbl, bytes, [&](int i) {
                const int idx = i % copies;
                const float* wnp = dwn.as() + size_t(idx) * hc_dim;
                const void* wdp = static_cast<const uint8_t*>(dwd.ptr) + size_t(idx) * wdb;
                const void* wup = static_cast<const uint8_t*>(dwu.ptr) + size_t(idx) * wub;
                p::q4_gr_write_norm_quant(dr.as(), dbo.as(), dpinj.as(), wnp, dxn.as(), dxnq.ptr, ne, hc, rcnt, 1e-6f, s);
                p::q4_gr_down_silu_quant(wt_d, wdp, dxnq.ptr, nullptr, dlo.as(), nullptr, dinj.as(), nullptr,
                                         hc_dim, lr, hc, true, rcnt, s);
                p::q4_gr_up_gate_mean_quant(wt_u, wup, nullptr, dlo.as(), dxn.as(), dout.as(), doutq.ptr, nullptr,
                                            ne, hc, lr, rcnt, s);
            });
        }
    }
}

int test_ple(g::Stream s) {
    int bad = 0;
    const int n_embd = 128, hc = 4, channels = n_embd * hc, conv_k = 4, dil = 3, hlen = (conv_k - 1) * dil;
    const float eps = 1e-6f;
    // 1) q4_ple_gate_norm
    {
        const int rows = 5;
        auto pk = values(rows * channels, 0.7f);
        auto pv = values(rows * n_embd, 0.6f);
        auto hid = values(rows * channels, 0.5f);
        auto wnk = values(channels, 0.2f), wnq = values(channels, 0.3f), wnc = values(channels, 0.1f);
        for (int i = 0; i < channels; ++i) { wnk[i] += 1.0f; wnq[i] += 1.0f; wnc[i] += 1.0f; }
        Buffer dpk(pk), dpv(pv), dhid(hid), dwnk(wnk), dwnq(wnq), dwnc(wnc), dgated(rows * channels * 4), dcin(rows * channels * 4);
        p::q4_ple_gate_norm(dpk.as(), dpv.as(), dhid.as(), dwnk.as(), dwnq.as(), dwnc.as(),
                            dgated.as(), dcin.as(), n_embd, hc, rows, eps, s);
        ck(g::stream_synchronize(s));
        std::vector<float> ref_g(rows * channels), ref_c(rows * channels);
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < hc; ++c) {
                const size_t off = size_t(t * hc + c) * n_embd;
                const size_t woff = size_t(c) * n_embd;
                double ssk = 0, ssq = 0;
                for (int d = 0; d < n_embd; ++d) {
                    ssk += double(pk[off + d]) * pk[off + d];
                    ssq += double(hid[off + d]) * hid[off + d];
                }
                const float ik = 1.0f / std::sqrt(float(ssk / n_embd) + eps);
                const float iq = 1.0f / std::sqrt(float(ssq / n_embd) + eps);
                double dot = 0;
                for (int d = 0; d < n_embd; ++d)
                    dot += double(pk[off + d] * ik * wnk[woff + d]) * double(hid[off + d] * iq * wnq[woff + d]);
                const float sv = float(dot) / std::sqrt(float(n_embd));
                const float mag = std::sqrt(std::max(std::abs(sv), 1e-6f));
                const float sgn = sv > 0 ? 1.0f : (sv < 0 ? -1.0f : 0.0f);
                const float gval = sig(sgn * mag);
                double ssg = 0;
                for (int d = 0; d < n_embd; ++d) {
                    const float gv = pv[size_t(t) * n_embd + d] * gval;
                    ref_g[off + d] = gv;
                    ssg += double(gv) * gv;
                }
                const float ig = 1.0f / std::sqrt(float(ssg / n_embd) + eps);
                for (int d = 0; d < n_embd; ++d) ref_c[off + d] = ref_g[off + d] * ig * wnc[woff + d];
            }
        }
        bad += compare(dgated.read(ref_g.size()), ref_g, "q4_ple_gate_norm gated");
        bad += compare(dcin.read(ref_c.size()), ref_c, "q4_ple_gate_norm conv_in");
    }

    // 2) q4_ple_conv_res (small with snaps AND batch >= 32)
    for (int rows : {6, 40}) {
        auto cin = values(rows * channels, 0.7f);
        auto gated = values(rows * channels, 0.4f);
        auto w = values(channels * conv_k, 0.3f);
        auto hist = values(channels * hlen, 0.2f);
        auto hid = values(rows * channels, 0.5f);
        const unsigned snaps = (rows == 6) ? 0x15u : 0u;
        const size_t stride = size_t(channels * hlen + 13);
        Buffer dcin(cin), dg(gated), dw(w), dhist(hist), dhid(hid), dsnap(stride * 3 * 4);
        ck(g::memset_async(dsnap.ptr, 0, stride * 3 * 4, s));

        std::vector<float> ref_hist = hist, ref_hid = hid, ref_snap(stride * 3, 0.0f);
        int saved = 0;
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < channels; ++c) {
                float* hc_p = ref_hist.data() + size_t(c) * hlen;
                const float* wc = w.data() + size_t(c) * conv_k;
                const float x_cur = cin[size_t(t) * channels + c];
                float sum = 0;
                for (int k0 = 0; k0 < conv_k - 1; ++k0) sum += hc_p[k0 * dil] * wc[k0];
                sum += x_cur * wc[conv_k - 1];
                ref_hid[size_t(t) * channels + c] += gated[size_t(t) * channels + c] + sum * sig(sum);
                for (int r = 0; r < hlen - 1; ++r) hc_p[r] = hc_p[r + 1];
                hc_p[hlen - 1] = x_cur;
            }
            if (snaps && t < 32 && ((snaps >> t) & 1u)) {
                std::copy(ref_hist.begin(), ref_hist.end(), ref_snap.begin() + size_t(saved++) * stride);
            }
        }
        p::q4_ple_conv_res(dcin.as(), dg.as(), dw.as(), dhist.as(), dhid.as(), channels, conv_k, dil, rows, s,
                           snaps ? dsnap.as() : nullptr, stride, snaps);
        ck(g::stream_synchronize(s));
        bad += compare(dhid.read(ref_hid.size()), ref_hid, rows == 6 ? "q4_ple_conv_res small hid" : "q4_ple_conv_res batch hid");
        bad += compare(dhist.read(ref_hist.size()), ref_hist, rows == 6 ? "q4_ple_conv_res small hist" : "q4_ple_conv_res batch hist");
        if (snaps) bad += compare(dsnap.read(ref_snap.size()), ref_snap, "q4_ple_conv_res snaps");
    }
    return bad;
}

int test_qsa(g::Stream s) {
    int bad = 0;
    const int idx_dim = 128, idx_block = 4, n_rot = 64, sections = 24, idx_heads = 4;
    const float theta_scale = std::pow(10000000.0f, -2.0f / float(n_rot));
    const float eps = 1e-6f;

    // 1) q4_idx_store_pool: large batch (133 tokens > kIdxRawRing-idx_block) then wide small (41) then small (5)
    {
        constexpr int kRing = 128;
        const int total_rows = 179;
        auto kraw = values(total_rows * idx_dim, 0.6f);
        auto wn = values(idx_dim, 0.2f);
        for (auto& v : wn) v += 1.0f;
        const int max_b = total_rows / idx_block;
        Buffer dkraw(kraw), dwn(wn), dring(kRing * idx_dim * 4), dpool(max_b * idx_dim * 4);
        ck(g::memset_async(dring.ptr, 0, kRing * idx_dim * 4, s));
        ck(g::memset_async(dpool.ptr, 0, max_b * idx_dim * 4, s));

        p::q4_idx_store_pool(dkraw.as(), dwn.as(), dring.as(), dpool.as(),
                             idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 133, eps, s);
        p::q4_idx_store_pool(dkraw.as() + 133 * idx_dim, dwn.as(), dring.as(), dpool.as(),
                             idx_dim, idx_block, n_rot, theta_scale, sections, 133, 133, 41, eps, s);
        p::q4_idx_store_pool(dkraw.as() + 174 * idx_dim, dwn.as(), dring.as(), dpool.as(),
                             idx_dim, idx_block, n_rot, theta_scale, sections, 174, 174, 5, eps, s);
        ck(g::stream_synchronize(s));

        std::vector<float> ref_pool(max_b * idx_dim, 0.0f);
        for (int b = 0; b < max_b; ++b) {
            std::vector<float> avg(idx_dim, 0.0f);
            for (int k0 = 0; k0 < idx_block; ++k0)
                for (int d = 0; d < idx_dim; ++d) avg[d] += kraw[size_t(b * idx_block + k0) * idx_dim + d];
            double ss = 0;
            for (int d = 0; d < idx_dim; ++d) { avg[d] /= float(idx_block); ss += double(avg[d]) * avg[d]; }
            const float inv = 1.0f / std::sqrt(float(ss / idx_dim) + eps);
            for (int d = 0; d < idx_dim; ++d) avg[d] *= inv * wn[d];
            const int half = n_rot / 2;
            const float rp = float(b * idx_block);
            for (int d = 0; d < half; ++d) {
                const float th = rp * std::pow(theta_scale, float(d));
                const float c = std::cos(th), sn = std::sin(th);
                ref_pool[size_t(b) * idx_dim + d] = avg[d] * c - avg[d + half] * sn;
                ref_pool[size_t(b) * idx_dim + d + half] = avg[d] * sn + avg[d + half] * c;
            }
            for (int d = n_rot; d < idx_dim; ++d) ref_pool[size_t(b) * idx_dim + d] = avg[d];
        }
        bad += compare(dpool.read(ref_pool.size()), ref_pool, "q4_idx_store_pool (large+small)");
    }

    // 2) q4_qsa_score + q4_qsa_topk (including ties!)
    {
        const int rows = 3, nv_max = 700, top_blocks = 512, sel_cap = top_blocks * idx_block + idx_block - 1;
        const int64_t pos = nv_max * idx_block - 2; // pos=2798 -> rows 2798,2799,2800 (nv=699,700,700, tail=3,0,1)
        auto iq = values(rows * idx_heads * idx_dim, 0.5f);
        auto pool = values(nv_max * idx_dim, 0.5f);
        // Force exact ties between several blocks
        for (int d = 0; d < idx_dim; ++d) {
            pool[17 * idx_dim + d] = pool[5 * idx_dim + d];
            pool[303 * idx_dim + d] = pool[5 * idx_dim + d];
        }
        Buffer diq(iq), dpool(pool), dscore(rows * nv_max * 4);
        Buffer dsel(rows * sel_cap * 4), dcnt(rows * 4);
        p::q4_qsa_score(diq.as(), dpool.as(), dscore.as(), nv_max, nv_max, idx_heads, idx_dim, idx_block, pos, rows, s);
        p::q4_qsa_topk(dscore.as(), nv_max, dsel.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), top_blocks, idx_block, pos, rows, s);
        ck(g::stream_synchronize(s));

        auto got_score = dscore.read(rows * nv_max);
        auto got_ids = dsel.read<int32_t>(rows * sel_cap);
        auto got_cnt = dcnt.read<int32_t>(rows);

        std::vector<float> ref_score(rows * nv_max, -INFINITY);
        int topk_bad = 0;
        for (int t = 0; t < rows; ++t) {
            const int n_kv = int(pos + t + 1);
            const int nv = n_kv / idx_block;
            const int n_tail = n_kv - nv * idx_block;
            for (int b = 0; b < nv; ++b) {
                float tot = 0;
                for (int h = 0; h < idx_heads; ++h) {
                    float d = 0;
                    for (int i = 0; i < idx_dim; ++i)
                        d += iq[(size_t(t) * idx_heads + h) * idx_dim + i] * pool[size_t(b) * idx_dim + i];
                    if (d > 0) tot += d;
                }
                ref_score[size_t(t) * nv_max + b] = tot / std::sqrt(float(idx_dim));
            }
            // Reference top-k on exact GPU scores so we test topk tie-breaking independently of 1-ulp score diffs
            std::vector<int> idx(nv);
            std::iota(idx.begin(), idx.end(), 0);
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
                return got_score[size_t(t) * nv_max + a] > got_score[size_t(t) * nv_max + b];
            });
            idx.resize(top_blocks);
            std::sort(idx.begin(), idx.end());
            const int want_cnt = top_blocks * idx_block + n_tail;
            if (got_cnt[t] != want_cnt) ++topk_bad;
            for (int k0 = 0; k0 < top_blocks; ++k0) {
                for (int c = 0; c < idx_block; ++c) {
                    if (got_ids[size_t(t) * sel_cap + k0 * idx_block + c] != idx[k0] * idx_block + c) ++topk_bad;
                }
            }
            for (int c = 0; c < n_tail; ++c) {
                if (got_ids[size_t(t) * sel_cap + top_blocks * idx_block + c] != nv * idx_block + c) ++topk_bad;
            }
        }
        // Mask -inf positions before compare
        for (size_t i = 0; i < ref_score.size(); ++i) {
            if (!std::isfinite(ref_score[i]) && got_score[i] == ref_score[i]) ref_score[i] = got_score[i] = 0.0f;
        }
        bad += compare(got_score, ref_score, "q4_qsa_score");
        std::printf("q4_qsa_topk: %d mismatches\n", topk_bad);
        bad += topk_bad;
    }

    // 2b) q4_qsa_score_batch_mma vs CPU reference across n={1,4,17,64}, max_blocks={16,100,1027}, pos={0,512,4096}
    //     + NaN-poisoned future pool slots, non-packed score_stride, top-K match, scalar fallback, and timing bench
    {
        const bool prev_opt = g::metal::optimize();
        struct ScoreCase {
            const char* name;
            int rows;
            int max_blocks;
            int score_stride;
            int64_t pos;
            int idx_heads;
            int idx_block;
        };
        const ScoreCase cases[] = {
            {"r1_b16_p0",      1,   16,   16,    0, 4, 4},
            {"r4_b16_p0",      4,   16,   16,    0, 4, 4},
            {"r4_b16_p0_zero", 4,   16,   16,    0, 4, 8},   // nv_max == 0: full-tile causal early-out
            {"r4_b100_p512",   4,  100,  113,  512, 4, 4},   // strided score buffer
            {"r17_b16_p0",    17,   16,   16,    0, 4, 4},
            {"r17_b100_p512", 17,  100,  100,  512, 4, 4},
            {"r17_b1027_p4k", 17, 1027, 1040, 4096, 4, 4},
            {"r64_b100_p0",   64,  100,  100,    0, 4, 4},   // partial causal triangle inside 64x100
            {"r64_b1027_p512",64, 1027, 1027,  512, 4, 4},
            {"r64_b1027_p4k", 64, 1027, 1027, 4096, 4, 4},
            {"r17_b100_h1",   17,  100,  100,  512, 1, 4},
            {"r17_b100_h8",   17,  100,  100,  512, 8, 4},
        };
        for (bool opt_mode : {true, false}) {
            g::metal::set_optimize(opt_mode);
            for (const auto& tc : cases) {
                auto iq = values(size_t(tc.rows) * tc.idx_heads * idx_dim, 0.5f);
                auto pool = values(size_t(tc.max_blocks) * idx_dim, 0.5f);
                // Poison future causal blocks (b >= nv_max) with NaN to ensure MMA never reads/leaks them
                const int64_t nv_max_all = (tc.pos + tc.rows) / tc.idx_block;
                for (int b = int(std::max<int64_t>(0, nv_max_all)); b < tc.max_blocks; ++b) {
                    for (int d = 0; d < idx_dim; ++d)
                        pool[size_t(b) * idx_dim + d] = std::numeric_limits<float>::quiet_NaN();
                }

                Buffer diq(iq), dpool(pool), dscore(size_t(tc.rows) * tc.score_stride * 4);
                // Poison score buffer with +1234.0f to verify every valid (t, b) is written and padding is untouched
                std::vector<float> init_sc(size_t(tc.rows) * tc.score_stride, 1234.0f);
                dscore.put(init_sc.data(), init_sc.size() * 4);

                p::q4_qsa_score(diq.as(), dpool.as(), dscore.as(), tc.score_stride, tc.max_blocks,
                                tc.idx_heads, idx_dim, tc.idx_block, tc.pos, tc.rows, s, nullptr);
                ck(g::stream_synchronize(s));
                auto got = dscore.read(size_t(tc.rows) * tc.score_stride);

                int case_bad = 0;
                float max_abs_err = 0.0f;
                const float tol = opt_mode ? 2e-2f : 1e-4f;
                const float inv_sqrt_d = 1.0f / std::sqrt(float(idx_dim));

                for (int t = 0; t < tc.rows; ++t) {
                    const int64_t nv = (tc.pos + t + 1) / tc.idx_block;
                    for (int b = 0; b < tc.max_blocks; ++b) {
                        const float gv = got[size_t(t) * tc.score_stride + b];
                        if (int64_t(b) >= nv) {
                            if (!(std::isinf(gv) && gv < 0.0f)) ++case_bad;
                        } else {
                            double tot = 0.0;
                            for (int h = 0; h < tc.idx_heads; ++h) {
                                double dot = 0.0;
                                for (int d = 0; d < idx_dim; ++d)
                                    dot += double(iq[(size_t(t) * tc.idx_heads + h) * idx_dim + d]) *
                                           double(pool[size_t(b) * idx_dim + d]);
                                if (dot > 0.0) tot += dot;
                            }
                            const float ref = float(tot) * inv_sqrt_d;
                            const float err = std::abs(gv - ref);
                            max_abs_err = std::max(max_abs_err, err);
                            if (!std::isfinite(gv) || err > tol) ++case_bad;
                        }
                    }
                    // Verify stride padding columns [max_blocks .. score_stride) were not overwritten
                    for (int b = tc.max_blocks; b < tc.score_stride; ++b) {
                        if (got[size_t(t) * tc.score_stride + b] != 1234.0f) ++case_bad;
                    }
                }
                std::printf("q4_qsa_score_%s %s: %d mismatches, max_abs_err=%g\n",
                            opt_mode ? "mma" : "scalar", tc.name, case_bad, max_abs_err);
                bad += case_bad;
            }
        }

        // Top-K exact index match test (distinct score gaps > 0.25 so FP16 MMA selects exact same top-K blocks as CPU)
        {
            g::metal::set_optimize(true);
            const int rows = 32, max_blocks = 256, top_blocks = 64, sel_cap = top_blocks * idx_block + idx_block - 1;
            const int64_t pos = max_blocks * idx_block - rows; // (pos + rows) / idx_block == max_blocks (causal boundary!)
            std::vector<float> iq(size_t(rows) * idx_heads * idx_dim, 0.0f);
            std::vector<float> pool(size_t(max_blocks) * idx_dim, 0.0f);
            for (int t = 0; t < rows; ++t) {
                for (int h = 0; h < idx_heads; ++h) {
                    iq[(size_t(t) * idx_heads + h) * idx_dim + (t % 32)] = 1.0f;
                    iq[(size_t(t) * idx_heads + h) * idx_dim + 64] = 1.0f;
                }
            }
            for (int b = 0; b < max_blocks; ++b) {
                // Distinct well-separated rank per block modulated by permutation
                const int rank = (b * 73 + 19) % max_blocks;
                pool[size_t(b) * idx_dim + 64] = float(rank) * 0.5f;
                pool[size_t(b) * idx_dim + (b % 32)] = 0.05f * float(b & 7);
            }
            Buffer diq(iq), dpool(pool), dscore(size_t(rows) * max_blocks * 4);
            Buffer dsel(size_t(rows) * sel_cap * 4), dcnt(size_t(rows) * 4);
            p::q4_qsa_score(diq.as(), dpool.as(), dscore.as(), max_blocks, max_blocks,
                            idx_heads, idx_dim, idx_block, pos, rows, s, nullptr);
            p::q4_qsa_topk(dscore.as(), max_blocks, dsel.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                           top_blocks, idx_block, pos, rows, s, nullptr);
            ck(g::stream_synchronize(s));
            auto got_ids = dsel.read<int32_t>(size_t(rows) * sel_cap);
            auto got_cnt = dcnt.read<int32_t>(rows);

            int topk_mma_bad = 0;
            const float inv_sqrt_d = 1.0f / std::sqrt(float(idx_dim));
            for (int t = 0; t < rows; ++t) {
                const int n_kv = int(pos + t + 1);
                const int nv = n_kv / idx_block;
                const int n_tail = n_kv - nv * idx_block;
                std::vector<float> ref_s(nv, 0.0f);
                for (int b = 0; b < nv; ++b) {
                    double tot = 0.0;
                    for (int h = 0; h < idx_heads; ++h) {
                        double dot = 0.0;
                        for (int d = 0; d < idx_dim; ++d)
                            dot += double(iq[(size_t(t) * idx_heads + h) * idx_dim + d]) *
                                   double(pool[size_t(b) * idx_dim + d]);
                        if (dot > 0.0) tot += dot;
                    }
                    ref_s[b] = float(tot) * inv_sqrt_d;
                }
                std::vector<int> idx(nv);
                std::iota(idx.begin(), idx.end(), 0);
                std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return ref_s[a] > ref_s[b]; });
                idx.resize(top_blocks);
                std::sort(idx.begin(), idx.end());
                if (got_cnt[t] != top_blocks * idx_block + n_tail) ++topk_mma_bad;
                for (int k0 = 0; k0 < top_blocks; ++k0) {
                    for (int c = 0; c < idx_block; ++c) {
                        if (got_ids[size_t(t) * sel_cap + k0 * idx_block + c] != idx[k0] * idx_block + c) ++topk_mma_bad;
                    }
                }
                for (int c = 0; c < n_tail; ++c) {
                    if (got_ids[size_t(t) * sel_cap + top_blocks * idx_block + c] != nv * idx_block + c) ++topk_mma_bad;
                }
            }
            std::printf("q4_qsa_score_batch_mma top-K exact match: %d mismatches\n", topk_mma_bad);
            bad += topk_mma_bad;
        }

        // Microbenchmark: 4K prefill tile (rows=512, max_blocks=1024, pos=3584, idx_heads=4, idx_dim=128)
        {
            const int rows = 512, max_blocks = 1024;
            const int64_t pos = 3584;
            auto iq = values(size_t(rows) * idx_heads * idx_dim, 0.5f);
            auto pool = values(size_t(max_blocks) * idx_dim, 0.5f);
            Buffer diq(iq), dpool(pool), dscore(size_t(rows) * max_blocks * 4);
            for (bool opt_mode : {false, true}) {
                g::metal::set_optimize(opt_mode);
                for (int it = 0; it < 3; ++it)
                    p::q4_qsa_score(diq.as(), dpool.as(), dscore.as(), max_blocks, max_blocks,
                                    idx_heads, idx_dim, idx_block, pos, rows, s, nullptr);
                ck(g::stream_synchronize(s));
                const int iters = 10;
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it)
                    p::q4_qsa_score(diq.as(), dpool.as(), dscore.as(), max_blocks, max_blocks,
                                    idx_heads, idx_dim, idx_block, pos, rows, s, nullptr);
                ck(g::stream_synchronize(s));
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
                const double flops = 2.0 * double(rows) * double(max_blocks) * double(idx_heads) * double(idx_dim);
                std::printf("  bench q4_qsa_score %s r=512 b=1024: %.3f ms/call (%.3f TFLOP/s)\n",
                            opt_mode ? "mma   " : "scalar", ms, (flops / (ms * 1e-3)) / 1e12);
            }
        }
        g::metal::set_optimize(prev_opt);
    }

    // 3) q4_qsa_attend (FP16 & Q8_0, split-K & batch)
    for (int use_q8 : {0, 1}) {
        for (int rows : {2, 20}) {
            const int dim = 256, n_head = 16, n_kv = 2, n_cache = 200, sel_cap = 150;
            const float scale = 1.0f / std::sqrt(float(dim));
            auto q = values(rows * n_head * dim, 0.4f);
            auto kf = values(n_cache * n_kv * dim, 0.5f);
            auto vf = values(n_cache * n_kv * dim, 0.5f);

            std::vector<int32_t> h_ids(rows * sel_cap, 0), h_cnt(rows, 0);
            for (int r = 0; r < rows; ++r) {
                h_cnt[r] = 70 + (r * 3) % 75;
                for (int j = 0; j < h_cnt[r]; ++j) h_ids[r * sel_cap + j] = (j * 7 + r * 5) % n_cache;
            }

            Buffer dq(q), dkf(kf), dvf(vf), dids(rows * sel_cap * 4), dcnt(rows * 4), dout(rows * n_head * dim * 4);
            dids.put(h_ids.data(), h_ids.size() * 4);
            dcnt.put(h_cnt.data(), h_cnt.size() * 4);

            Buffer dk16(n_cache * n_kv * dim * 2), dv16(n_cache * n_kv * dim * 2);
            Buffer dkc(n_cache * n_kv * dim), dks(n_cache * n_kv * (dim / 32) * 2);
            Buffer dvc(n_cache * n_kv * dim), dvs(n_cache * n_kv * (dim / 32) * 2);
            if (use_q8) {
                p::store_q8(dkf.as(), dkc.as<int8_t>(), dks.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
                p::store_q8(dvf.as(), dvc.as<int8_t>(), dvs.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
            } else {
                p::store_f16(dkf.as(), dk16.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
                p::store_f16(dvf.as(), dv16.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
            }

            const size_t part_floats = size_t(16) * n_head * ((sel_cap + 63) / 64) * (dim + 2);
            Buffer dpart(part_floats * 4);
            p::Kvq8 kq = use_q8 ? p::Kvq8{dkc.as<int8_t>(), dks.as<uint16_t>()} : p::Kvq8{};
            p::Kvq8 vq = use_q8 ? p::Kvq8{dvc.as<int8_t>(), dvs.as<uint16_t>()} : p::Kvq8{};
            p::q4_qsa_attend(dq.as(), use_q8 ? nullptr : dk16.as<uint16_t>(), use_q8 ? nullptr : dv16.as<uint16_t>(),
                             kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), dout.as(),
                             dpart.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, s);
            ck(g::stream_synchronize(s));

            // Reconstruct exact dequantized K/V on CPU for reference
            std::vector<float> kd(kf.size()), vd(vf.size());
            if (use_q8) {
                auto kc = dkc.read<int8_t>(kf.size());
                auto ks = dks.read<uint16_t>(kf.size() / 32);
                auto vc = dvc.read<int8_t>(vf.size());
                auto vs = dvs.read<uint16_t>(vf.size() / 32);
                for (size_t i = 0; i < kf.size(); ++i) {
                    kd[i] = float(kc[i]) * ggml_fp16_to_fp32(ks[i / 32]);
                    vd[i] = float(vc[i]) * ggml_fp16_to_fp32(vs[i / 32]);
                }
            } else {
                auto k16 = dk16.read<uint16_t>(kf.size());
                auto v16 = dv16.read<uint16_t>(vf.size());
                for (size_t i = 0; i < kf.size(); ++i) {
                    kd[i] = ggml_fp16_to_fp32(k16[i]);
                    vd[i] = ggml_fp16_to_fp32(v16[i]);
                }
            }

            std::vector<float> ref(rows * n_head * dim, 0.0f);
            const int G = n_head / n_kv;
            for (int r = 0; r < rows; ++r) {
                for (int h = 0; h < n_head; ++h) {
                    const int kvh = h / G;
                    const int cnt = h_cnt[r];
                    std::vector<double> sc(cnt);
                    double mx = -1e300;
                    for (int j = 0; j < cnt; ++j) {
                        const int cell = h_ids[r * sel_cap + j];
                        double dot = 0;
                        for (int d = 0; d < dim; ++d)
                            dot += double(q[(size_t(r) * n_head + h) * dim + d]) *
                                   double(kd[(size_t(cell) * n_kv + kvh) * dim + d]);
                        sc[j] = dot * scale;
                        if (sc[j] > mx) mx = sc[j];
                    }
                    double sum = 0;
                    for (int j = 0; j < cnt; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                    for (int d = 0; d < dim; ++d) {
                        double acc = 0;
                        for (int j = 0; j < cnt; ++j) {
                            const int cell = h_ids[r * sel_cap + j];
                            acc += sc[j] * double(vd[(size_t(cell) * n_kv + kvh) * dim + d]);
                        }
                        ref[(size_t(r) * n_head + h) * dim + d] = float(acc / sum);
                    }
                }
            }
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "q4_qsa_attend %s %s", use_q8 ? "q8" : "f16", rows <= 16 ? "split" : "batch");
            bad += compare(dout.read(ref.size()), ref, lbl, 1e-4f);
        }
    }

    // 4) q4_qsa_attend batch MMA parity matrix (rows=1,64,512; G=4,8; dim=256; n_ids=0,17,64,512,2048; ring=0 & >0; Q8_0 & FP16) + timing
    {
        struct BatchCase {
            const char* name;
            int rows;
            int G;
            int n_kv;
            int dim;
            int n_cache;
            int sel_cap;
            int n_ids;      // fixed n_ids, or -1 for mixed {0, 17, 64, 512}
            int ring;       // 0 or > 0
            bool strided;   // test non-default Q8 row stride
            bool bench;     // run timing microbenchmark
        };
        const BatchCase cases[] = {
            {"r1_G8_n0",        1,   8, 2, 256, 128,  64,    0,   0, false, false},
            {"r1_G4_n17",       1,   4, 2, 256, 128,  64,   17,   0, false, false},
            {"r1_G8_n64",       1,   8, 2, 256, 128,  64,   64,   0, false, false},
            {"r64_G4_n512_rng", 64,  4, 2, 256, 257, 512,   -1, 257, false, false},
            {"r64_G8_n2048",    64,  8, 2, 256, 2200, 2048, 2048, 0, false, false},
            {"r512_G8_n2048",   512, 8, 2, 256, 2200, 2048, 2048, 0, false, true},
            {"r20_G8_d128_fb",  20,  8, 2, 128, 160, 128,   80,   0, false, false},
            {"r20_G8_strided",  20,  8, 2, 256, 160, 128,   97,   0, true,  false},
        };
        for (const auto& tc : cases) {
            for (int use_q8 : {0, 1}) {
                if (tc.strided && !use_q8) continue;
                const int rows = tc.rows;
                const int n_kv = tc.n_kv;
                const int n_head = tc.G * n_kv;
                const int dim = tc.dim;
                const int n_cache = tc.n_cache;
                const int sel_cap = tc.sel_cap;
                const float scale = 1.0f / std::sqrt(float(dim));

                auto q = values(size_t(rows) * n_head * dim, 0.4f);
                auto kf = values(size_t(n_cache) * n_kv * dim, 0.5f);
                auto vf = values(size_t(n_cache) * n_kv * dim, 0.5f);

                std::vector<int32_t> h_ids(size_t(rows) * sel_cap, 0), h_cnt(rows, 0);
                const int mix_counts[4] = {0, 17, 64, 512};
                for (int r = 0; r < rows; ++r) {
                    const int cnt = (tc.n_ids >= 0) ? tc.n_ids : mix_counts[r & 3];
                    h_cnt[r] = cnt;
                    for (int j = 0; j < cnt; ++j) {
                        // When ring > 0, emit un-wrapped logical indices > ring to exercise modulo wrap
                        const int raw = (tc.ring > 0) ? (j * 7 + r * 13 + tc.ring) : ((j * 7 + r * 5) % n_cache);
                        h_ids[size_t(r) * sel_cap + j] = raw;
                    }
                }

                Buffer dq(q), dids(size_t(rows) * sel_cap * 4), dcnt(size_t(rows) * 4);
                Buffer dout(size_t(rows) * n_head * dim * 4);
                dids.put(h_ids.data(), h_ids.size() * 4);
                dcnt.put(h_cnt.data(), h_cnt.size() * 4);
                // Poison output buffer to prove n_ids == 0 explicitly zeroes out
                ck(g::memset_async(dout.ptr, 0x3f, size_t(rows) * n_head * dim * 4, s));

                const size_t kv_cols = size_t(n_kv) * dim;
                const size_t k_rs = tc.strided ? (kv_cols + 64) : kv_cols;
                const size_t v_rs = tc.strided ? (kv_cols + 96) : kv_cols;

                Buffer dk16(use_q8 ? 4 : size_t(n_cache) * kv_cols * 2);
                Buffer dv16(use_q8 ? 4 : size_t(n_cache) * kv_cols * 2);
                Buffer dkc(use_q8 ? size_t(n_cache) * k_rs : 4);
                Buffer dks(use_q8 ? size_t(n_cache) * (k_rs / 32) * 2 : 4);
                Buffer dvc(use_q8 ? size_t(n_cache) * v_rs : 4);
                Buffer dvs(use_q8 ? size_t(n_cache) * (v_rs / 32) * 2 : 4);

                if (use_q8) {
                    if (tc.strided) {
                        Buffer dkf(kf), dvf(vf);
                        Buffer tkc(size_t(n_cache) * kv_cols), tks(size_t(n_cache) * (kv_cols / 32) * 2);
                        Buffer tvc(size_t(n_cache) * kv_cols), tvs(size_t(n_cache) * (kv_cols / 32) * 2);
                        p::store_q8(dkf.as(), tkc.as<int8_t>(), tks.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                        p::store_q8(dvf.as(), tvc.as<int8_t>(), tvs.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                        ck(g::stream_synchronize(s));
                        auto hkc = tkc.read<int8_t>(size_t(n_cache) * kv_cols);
                        auto hks = tks.read<uint16_t>(size_t(n_cache) * (kv_cols / 32));
                        auto hvc = tvc.read<int8_t>(size_t(n_cache) * kv_cols);
                        auto hvs = tvs.read<uint16_t>(size_t(n_cache) * (kv_cols / 32));
                        std::vector<int8_t> pkc(size_t(n_cache) * k_rs, 0), pvc(size_t(n_cache) * v_rs, 0);
                        std::vector<uint16_t> pks(size_t(n_cache) * (k_rs / 32), 0), pvs(size_t(n_cache) * (v_rs / 32), 0);
                        for (int r = 0; r < n_cache; ++r) {
                            std::memcpy(pkc.data() + size_t(r) * k_rs, hkc.data() + size_t(r) * kv_cols, kv_cols);
                            std::memcpy(pks.data() + size_t(r) * (k_rs / 32), hks.data() + size_t(r) * (kv_cols / 32), (kv_cols / 32) * 2);
                            std::memcpy(pvc.data() + size_t(r) * v_rs, hvc.data() + size_t(r) * kv_cols, kv_cols);
                            std::memcpy(pvs.data() + size_t(r) * (v_rs / 32), hvs.data() + size_t(r) * (kv_cols / 32), (kv_cols / 32) * 2);
                        }
                        dkc.put(pkc.data(), pkc.size());
                        dks.put(pks.data(), pks.size() * 2);
                        dvc.put(pvc.data(), pvc.size());
                        dvs.put(pvs.data(), pvs.size() * 2);
                    } else {
                        Buffer dkf(kf), dvf(vf);
                        p::store_q8(dkf.as(), dkc.as<int8_t>(), dks.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                        p::store_q8(dvf.as(), dvc.as<int8_t>(), dvs.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                    }
                } else {
                    Buffer dkf(kf), dvf(vf);
                    p::store_f16(dkf.as(), dk16.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                    p::store_f16(dvf.as(), dv16.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                }

                p::Kvq8 kq = use_q8 ? p::Kvq8{dkc.as<int8_t>(), dks.as<uint16_t>(), tc.strided ? k_rs : 0} : p::Kvq8{};
                p::Kvq8 vq = use_q8 ? p::Kvq8{dvc.as<int8_t>(), dvs.as<uint16_t>(), tc.strided ? v_rs : 0} : p::Kvq8{};

                // Pass part_buf = nullptr so even rows == 1 routes through the batch kernel.
                p::q4_qsa_attend(dq.as(), use_q8 ? nullptr : dk16.as<uint16_t>(), use_q8 ? nullptr : dv16.as<uint16_t>(),
                                 kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), dout.as(),
                                 nullptr, 0, dim, n_head, n_kv, rows, scale, tc.ring, s);
                ck(g::stream_synchronize(s));

                // Reconstruct exact dequantized K/V on CPU
                std::vector<float> kd(size_t(n_cache) * kv_cols), vd(size_t(n_cache) * kv_cols);
                if (use_q8) {
                    auto kc = dkc.read<int8_t>(size_t(n_cache) * k_rs);
                    auto ks = dks.read<uint16_t>(size_t(n_cache) * (k_rs / 32));
                    auto vc = dvc.read<int8_t>(size_t(n_cache) * v_rs);
                    auto vs = dvs.read<uint16_t>(size_t(n_cache) * (v_rs / 32));
                    for (int r = 0; r < n_cache; ++r) {
                        for (size_t c = 0; c < kv_cols; ++c) {
                            kd[size_t(r) * kv_cols + c] = float(kc[size_t(r) * k_rs + c]) * ggml_fp16_to_fp32(ks[size_t(r) * (k_rs / 32) + c / 32]);
                            vd[size_t(r) * kv_cols + c] = float(vc[size_t(r) * v_rs + c]) * ggml_fp16_to_fp32(vs[size_t(r) * (v_rs / 32) + c / 32]);
                        }
                    }
                } else {
                    auto k16 = dk16.read<uint16_t>(size_t(n_cache) * kv_cols);
                    auto v16 = dv16.read<uint16_t>(size_t(n_cache) * kv_cols);
                    for (size_t i = 0; i < kd.size(); ++i) {
                        kd[i] = ggml_fp16_to_fp32(k16[i]);
                        vd[i] = ggml_fp16_to_fp32(v16[i]);
                    }
                }

                // Sample rows for large n_ids cases to keep CPU reference fast while covering boundaries
                std::vector<int> check_rows;
                if (rows <= 64 && sel_cap <= 512) {
                    check_rows.resize(rows);
                    std::iota(check_rows.begin(), check_rows.end(), 0);
                } else {
                    for (int r : {0, 1, 7, 17, 31, 63, 128, 255, 384, rows - 1}) {
                        if (r >= 0 && r < rows && (check_rows.empty() || check_rows.back() != r))
                            check_rows.push_back(r);
                    }
                }

                auto got_all = dout.read(size_t(rows) * n_head * dim);
                std::vector<float> got_sub(check_rows.size() * n_head * dim, 0.0f);
                std::vector<float> ref_sub(check_rows.size() * n_head * dim, 0.0f);
                for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                    const int r = check_rows[ri];
                    std::memcpy(got_sub.data() + ri * n_head * dim,
                                got_all.data() + size_t(r) * n_head * dim,
                                size_t(n_head) * dim * 4);
                    const int cnt = h_cnt[r];
                    if (cnt <= 0) continue;
                    std::vector<double> sc(cnt);
                    for (int h = 0; h < n_head; ++h) {
                        const int kvh = h / tc.G;
                        double mx = -1e300;
                        for (int j = 0; j < cnt; ++j) {
                            int cell = h_ids[size_t(r) * sel_cap + j];
                            if (tc.ring > 0) cell %= tc.ring;
                            double dot = 0.0;
                            for (int d = 0; d < dim; ++d)
                                dot += double(q[(size_t(r) * n_head + h) * dim + d]) *
                                       double(kd[(size_t(cell) * n_kv + kvh) * dim + d]);
                            sc[j] = dot * scale;
                            if (sc[j] > mx) mx = sc[j];
                        }
                        double sum = 0.0;
                        for (int j = 0; j < cnt; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                        for (int d = 0; d < dim; ++d) {
                            double acc = 0.0;
                            for (int j = 0; j < cnt; ++j) {
                                int cell = h_ids[size_t(r) * sel_cap + j];
                                if (tc.ring > 0) cell %= tc.ring;
                                acc += sc[j] * double(vd[(size_t(cell) * n_kv + kvh) * dim + d]);
                            }
                            ref_sub[(ri * n_head + h) * dim + d] = float(acc / sum);
                        }
                    }
                }

                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "q4_qsa_attend_batch %s %s", use_q8 ? "q8" : "f16", tc.name);
                const float tol = (dim == 256 && tc.G <= 8) ? 2e-4f : 1e-4f;
                bad += compare(got_sub, ref_sub, lbl, tol);

                if (tc.bench) {
                    const int warmup = 3, iters = 10;
                    for (int it = 0; it < warmup; ++it) {
                        p::q4_qsa_attend(dq.as(), use_q8 ? nullptr : dk16.as<uint16_t>(), use_q8 ? nullptr : dv16.as<uint16_t>(),
                                         kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), dout.as(),
                                         nullptr, 0, dim, n_head, n_kv, rows, scale, tc.ring, s);
                    }
                    ck(g::stream_synchronize(s));
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < iters; ++it) {
                        p::q4_qsa_attend(dq.as(), use_q8 ? nullptr : dk16.as<uint16_t>(), use_q8 ? nullptr : dv16.as<uint16_t>(),
                                         kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), dout.as(),
                                         nullptr, 0, dim, n_head, n_kv, rows, scale, tc.ring, s);
                    }
                    ck(g::stream_synchronize(s));
                    const auto t1 = std::chrono::steady_clock::now();
                    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
                    const double flops = 4.0 * double(rows) * double(n_head) * double(tc.n_ids) * double(dim);
                    const double tflops = (flops / (ms * 1e-3)) / 1e12;
                    std::printf("  bench %s: %.3f ms/call (%.2f TFLOP/s)\n", lbl, ms, tflops);
                }
            }
        }
    }
    return bad;
}

int test_mtp_split_and_gdn(g::Stream s) {
    int bad = 0;
    // 1) q4_mtp_eh_concat
    {
        const int n_embd = 256, hc = 4, rows = 3;
        const float eps = 1e-6f;
        auto e = values(rows * n_embd, 0.9f);
        auto h = values(rows * hc * n_embd, 0.7f);
        auto we = values(n_embd, 0.2f), wh = values(hc * n_embd, 0.2f);
        for (auto& v : we) v += 1.0f;
        for (auto& v : wh) v += 1.0f;
        Buffer de(e), dh(h), dwe(we), dwh(wh), dout(rows * hc * 2 * n_embd * 4);
        p::q4_mtp_eh_concat(de.as(), dh.as(), dwe.as(), dwh.as(), dout.as(), n_embd, hc, rows, eps, s);
        ck(g::stream_synchronize(s));
        std::vector<float> ref(rows * hc * 2 * n_embd);
        for (int t = 0; t < rows; ++t) {
            double sse = 0;
            for (int d = 0; d < n_embd; ++d) sse += double(e[size_t(t) * n_embd + d]) * e[size_t(t) * n_embd + d];
            const float ie = 1.0f / std::sqrt(float(sse / n_embd) + eps);
            for (int c = 0; c < hc; ++c) {
                double ssh = 0;
                const size_t hoff = (size_t(t) * hc + c) * n_embd;
                for (int d = 0; d < n_embd; ++d) ssh += double(h[hoff + d]) * h[hoff + d];
                const float ih = 1.0f / std::sqrt(float(ssh / n_embd) + eps);
                const size_t doff = (size_t(t) * hc + c) * 2 * n_embd;
                for (int d = 0; d < n_embd; ++d) {
                    ref[doff + d] = e[size_t(t) * n_embd + d] * ie * we[d];
                    ref[doff + n_embd + d] = h[hoff + d] * ih * wh[size_t(c) * n_embd + d];
                }
            }
        }
        bad += compare(dout.read(ref.size()), ref, "q4_mtp_eh_concat");
    }

    // 2) q4_split_2d (scalar non-multiple-of-4 fallback + vec4 bit-exact parity + prefill microbench)
    {
        struct SplitCase {
            const char* name;
            int na;
            int nb;
            int rows;
        };
        const SplitCase cases[] = {
            {"scalar_97_61_r5",       97,   61,    5},
            {"scalar_128_61_r7",     128,   61,    7},
            {"scalar_61_128_r7",      61,  128,    7},
            {"vec4_32_32_r1",         32,   32,    1},
            {"vec4_2048_2048_r4",   2048, 2048,    4},
            {"vec4_8192_4096_r17",  8192, 4096,   17},
            {"vec4_2048_2048_r1024",2048, 2048, 1024},
        };
        for (const auto& tc : cases) {
            const size_t width = size_t(tc.na) + size_t(tc.nb);
            auto in = values(size_t(tc.rows) * width, 1.0f);
            Buffer din(in), da(size_t(tc.rows) * tc.na * 4), db(size_t(tc.rows) * tc.nb * 4);
            p::q4_split_2d(din.as(), da.as(), db.as(), tc.na, tc.nb, tc.rows, s);
            ck(g::stream_synchronize(s));
            auto ga = da.read(size_t(tc.rows) * tc.na);
            auto gb = db.read(size_t(tc.rows) * tc.nb);
            std::vector<float> ra(size_t(tc.rows) * tc.na), rb(size_t(tc.rows) * tc.nb);
            for (int r = 0; r < tc.rows; ++r) {
                std::memcpy(ra.data() + size_t(r) * tc.na, in.data() + size_t(r) * width, size_t(tc.na) * 4);
                std::memcpy(rb.data() + size_t(r) * tc.nb, in.data() + size_t(r) * width + tc.na, size_t(tc.nb) * 4);
            }
            const int eq_a = (std::memcmp(ga.data(), ra.data(), ra.size() * 4) == 0) ? 0 : 1;
            const int eq_b = (std::memcmp(gb.data(), rb.data(), rb.size() * 4) == 0) ? 0 : 1;
            std::printf("q4_split_2d %s: bit-exact A=%s B=%s\n", tc.name, eq_a ? "FAIL" : "OK", eq_b ? "FAIL" : "OK");
            bad += eq_a + eq_b;
        }
        // Microbenchmark: 512 x (8192 + 4096) GDN qkv_gate split
        {
            const int na = 8192, nb = 4096, rows = 512;
            auto in = values(size_t(rows) * (na + nb), 1.0f);
            Buffer din(in), da(size_t(rows) * na * 4), db(size_t(rows) * nb * 4);
            for (int it = 0; it < 3; ++it) p::q4_split_2d(din.as(), da.as(), db.as(), na, nb, rows, s);
            ck(g::stream_synchronize(s));
            const int iters = 20;
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) p::q4_split_2d(din.as(), da.as(), db.as(), na, nb, rows, s);
            ck(g::stream_synchronize(s));
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            const double bytes = 2.0 * 4.0 * double(rows) * double(na + nb);
            std::printf("  bench q4_split_2d_vec4 r=512 na=8192 nb=4096: %.3f ms/call (%.1f GB/s)\n",
                        ms, bytes / (ms * 1e6));
        }
    }

    // 3) gdn_step_sigmoid (rows=5 and rows=40) + q4_gdn_decode_fused parity against conv4_silu + gdn_step_sigmoid
    {
        const int s_dim = 128, v_heads = 8, k_heads = 4, rows = 4;
        const int conv_dim = (2 * k_heads + v_heads) * s_dim;
        const int d_inner = v_heads * s_dim;
        const size_t past_n = size_t(3) * conv_dim, state_n = size_t(v_heads) * s_dim * s_dim;
        const size_t stride = past_n + state_n + 19;
        const unsigned snaps = 0x5u;

        auto qg = values(rows * (conv_dim + d_inner), 0.5f);
        auto ba = values(rows * 2 * v_heads, 0.3f);
        auto cw = values(conv_dim * 4, 0.25f);
        auto past0 = values(past_n, 0.1f);
        auto dt = values(v_heads, 0.1f);
        auto a_vec = values(v_heads, 0.1f);
        for (auto& v : a_vec) v = -0.4f - std::abs(v);
        auto state0 = values(state_n, 0.02f);
        auto onorm = values(s_dim, 0.1f);
        for (auto& v : onorm) v += 1.0f;

        // Reference via split + conv4_silu + gdn_step_sigmoid + native_quantize_q8_1
        Buffer dqg(qg), dba(ba), dcw(cw), ddt(dt), da_vec(a_vec), donorm(onorm);
        Buffer dproj(rows * conv_dim * 4), dz(rows * d_inner * 4);
        Buffer dbeta(rows * v_heads * 4), dalpha(rows * v_heads * 4);
        Buffer dpast_r(past0), dqkv_r(rows * conv_dim * 4), dstate_r(state0), dout_r(rows * d_inner * 4);
        Buffer dsnap_r(stride * 2 * 4);
        const size_t qb = k::native_q8_1_bytes(d_inner, rows);
        Buffer dxq_r(qb);
        ck(g::memset_async(dsnap_r.ptr, 0, stride * 2 * 4, s));

        p::q4_split_2d(dqg.as(), dproj.as(), dz.as(), conv_dim, d_inner, rows, s);
        p::q4_split_2d(dba.as(), dbeta.as(), dalpha.as(), v_heads, v_heads, rows, s);
        p::conv4_silu(dproj.as(), dpast_r.as(), dcw.as(), dqkv_r.as(), conv_dim, rows, s, dsnap_r.as(), stride, snaps);
        p::gdn_step_sigmoid(dqkv_r.as(), dalpha.as(), dbeta.as(), ddt.as(), da_vec.as(), dstate_r.as(),
                            dz.as(), donorm.as(), dout_r.as(), s_dim, v_heads, k_heads, rows, 1e-6f, s,
                            dsnap_r.as() + past_n, stride, snaps);
        k::native_quantize_q8_1(dout_r.as(), dxq_r.ptr, d_inner, rows, s);

        // Fused path
        Buffer dpast_f(past0), dqkv_f(rows * conv_dim * 4), dalpha_f(rows * v_heads * 4), dbeta_f(rows * v_heads * 4);
        Buffer dstate_f(state0), dout_f(rows * d_inner * 4), dxq_f(qb), dsnap_f(stride * 2 * 4);
        ck(g::memset_async(dsnap_f.ptr, 0, stride * 2 * 4, s));
        p::q4_gdn_decode_fused(dqg.as(), dba.as(), dcw.as(), dpast_f.as(), dqkv_f.as(), dalpha_f.as(), dbeta_f.as(),
                               ddt.as(), da_vec.as(), dstate_f.as(), donorm.as(), dout_f.as(), dxq_f.ptr,
                               s_dim, v_heads, k_heads, rows, 1e-6f, s, dsnap_f.as(), dsnap_f.as() + past_n,
                               stride, snaps);
        ck(g::stream_synchronize(s));

        bad += compare(dout_f.read(rows * d_inner), dout_r.read(rows * d_inner), "q4_gdn_decode_fused out", 1e-4f);
        bad += compare(dpast_f.read(past_n), dpast_r.read(past_n), "q4_gdn_decode_fused past", 1e-5f);
        bad += compare(dstate_f.read(state_n), dstate_r.read(state_n), "q4_gdn_decode_fused state", 1e-4f);
        bad += compare(dsnap_f.read(stride * 2), dsnap_r.read(stride * 2), "q4_gdn_decode_fused snaps", 1e-4f);
        bad += compare_q8_bytes(dxq_f, dxq_r, qb, "q4_gdn_decode_fused out_xq");
    }

    // 4) Multi-sequence q4_gdn_decode_fused_seqs parity (4 seqs, mixed m = 1,2, mixed snaps, out_xq null & non-null,
    //    plus Metal Graph capture/replay) against sequential q4_gdn_decode_fused
    {
        const int s_dim = 128, v_heads = 8, k_heads = 4;
        const int conv_dim = (2 * k_heads + v_heads) * s_dim;
        const int d_inner = v_heads * s_dim;
        const int n_seqs = 4;
        const int seq_rows[n_seqs] = {1, 2, 1, 2};
        const bool has_snap[n_seqs] = {false, true, true, false};
        int seq_first[n_seqs] = {};
        int total_rows = 0;
        for (int si = 0; si < n_seqs; ++si) {
            seq_first[si] = total_rows;
            total_rows += seq_rows[si];
        }
        const size_t past_n = size_t(3) * conv_dim;
        const size_t state_n = size_t(v_heads) * s_dim * s_dim;
        const size_t stride = past_n + state_n + 13;
        const size_t qg_row = size_t(conv_dim + d_inner);
        const size_t ba_row = size_t(2 * v_heads);
        const size_t qb = k::native_q8_1_bytes(d_inner, total_rows);

        auto qg = values(size_t(total_rows) * qg_row, 0.5f);
        auto ba = values(size_t(total_rows) * ba_row, 0.3f);
        auto cw = values(size_t(conv_dim) * 4, 0.25f);
        auto dt = values(v_heads, 0.1f);
        auto a_vec = values(v_heads, 0.1f);
        for (auto& v : a_vec) v = -0.4f - std::abs(v);
        auto onorm = values(s_dim, 0.1f);
        for (auto& v : onorm) v += 1.0f;

        std::vector<std::vector<float>> past0(n_seqs), state0(n_seqs);
        for (int si = 0; si < n_seqs; ++si) {
            past0[si] = values(past_n, 0.1f * float(si + 1));
            state0[si] = values(state_n, 0.02f * float(si + 1));
            for (size_t i = 0; i < past_n; ++i) past0[si][i] += 0.03f * float(si - 1);
            for (size_t i = 0; i < state_n; ++i) state0[si][i] -= 0.005f * float(si);
        }

        Buffer dqg(qg), dba(ba), dcw(cw), ddt(dt), da_vec(a_vec), donorm(onorm);

        for (int pass = 0; pass < 3; ++pass) {
            const bool want_xq = (pass != 0);
            const bool use_graph = (pass == 2);
            const char* tag = pass == 0 ? "null_xq" : (pass == 1 ? "with_xq" : "graph_with_xq");

            // Reference: sequential single-sequence q4_gdn_decode_fused
            std::deque<Buffer> r_past, r_state, r_snap;
            for (int si = 0; si < n_seqs; ++si) {
                r_past.emplace_back(past0[si]);
                r_state.emplace_back(state0[si]);
                r_snap.emplace_back(stride * 4);
                ck(g::memset_async(r_snap.back().ptr, 0, stride * 4, s));
            }
            Buffer r_qkv(size_t(total_rows) * conv_dim * 4), r_alpha(size_t(total_rows) * v_heads * 4),
                r_beta(size_t(total_rows) * v_heads * 4), r_out(size_t(total_rows) * d_inner * 4), r_xq(qb);
            ck(g::memset_async(r_out.ptr, 0, size_t(total_rows) * d_inner * 4, s));
            ck(g::memset_async(r_xq.ptr, 0, qb, s));

            const size_t q8_row_b = k::native_q8_1_bytes(d_inner, 1);
            for (int si = 0; si < n_seqs; ++si) {
                const int f = seq_first[si];
                const int m = seq_rows[si];
                p::q4_gdn_decode_fused(dqg.as() + size_t(f) * qg_row,
                                       dba.as() + size_t(f) * ba_row,
                                       dcw.as(), r_past[si].as(),
                                       r_qkv.as() + size_t(f) * conv_dim,
                                       r_alpha.as() + size_t(f) * v_heads,
                                       r_beta.as() + size_t(f) * v_heads,
                                       ddt.as(), da_vec.as(), r_state[si].as(), donorm.as(),
                                       r_out.as() + size_t(f) * d_inner,
                                       want_xq ? (static_cast<uint8_t*>(r_xq.ptr) + size_t(f) * q8_row_b) : nullptr,
                                       s_dim, v_heads, k_heads, m, 1e-6f, s,
                                       has_snap[si] ? r_snap[si].as() : nullptr,
                                       has_snap[si] ? (r_snap[si].as() + past_n) : nullptr,
                                       stride, has_snap[si] ? 1u : 0u);
            }

            // Multi-sequence fused kernel
            std::deque<Buffer> f_past, f_state, f_snap;
            p::SeqStates conv{}, delta{};
            conv.n = delta.n = n_seqs;
            for (int si = 0; si < n_seqs; ++si) {
                f_past.emplace_back(past0[si]);
                f_state.emplace_back(state0[si]);
                f_snap.emplace_back(stride * 4);
                ck(g::memset_async(f_snap.back().ptr, 0, stride * 4, s));
                conv.first[si] = delta.first[si] = seq_first[si];
                conv.rows[si] = delta.rows[si] = seq_rows[si];
                conv.state[si] = f_past[si].as();
                delta.state[si] = f_state[si].as();
                conv.snap[si] = has_snap[si] ? f_snap[si].as() : nullptr;
                delta.snap[si] = has_snap[si] ? (f_snap[si].as() + past_n) : nullptr;
            }
            Buffer f_qkv(size_t(total_rows) * conv_dim * 4), f_alpha(size_t(total_rows) * v_heads * 4),
                f_beta(size_t(total_rows) * v_heads * 4), f_out(size_t(total_rows) * d_inner * 4), f_xq(qb);
            ck(g::memset_async(f_out.ptr, 0, size_t(total_rows) * d_inner * 4, s));
            ck(g::memset_async(f_xq.ptr, 0, qb, s));

            auto run_seqs = [&] {
                p::q4_gdn_decode_fused_seqs(dqg.as(), dba.as(), dcw.as(), conv,
                                            f_qkv.as(), f_alpha.as(), f_beta.as(),
                                            ddt.as(), da_vec.as(), delta, donorm.as(),
                                            f_out.as(), want_xq ? f_xq.ptr : nullptr,
                                            s_dim, v_heads, k_heads, total_rows, 1e-6f, s, stride);
            };
            if (use_graph) {
                g::Graph graph = nullptr;
                g::GraphExec exec = nullptr;
                ck(g::begin_capture(s));
                run_seqs();
                ck(g::end_capture(s, &graph));
                ck(g::graph_instantiate(&exec, graph));
                ck(g::graph_destroy(graph));
                ck(g::graph_launch(exec, s));
                ck(g::stream_synchronize(s));
                ck(g::graph_exec_destroy(exec));
            } else {
                run_seqs();
                ck(g::stream_synchronize(s));
            }

            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "q4_gdn_decode_fused_seqs[%s] out", tag);
            bad += compare(f_out.read(size_t(total_rows) * d_inner), r_out.read(size_t(total_rows) * d_inner), lbl, 1e-5f);
            for (int si = 0; si < n_seqs; ++si) {
                std::snprintf(lbl, sizeof(lbl), "q4_gdn_decode_fused_seqs[%s] past[%d]", tag, si);
                bad += compare(f_past[si].read(past_n), r_past[si].read(past_n), lbl, 1e-5f);
                std::snprintf(lbl, sizeof(lbl), "q4_gdn_decode_fused_seqs[%s] state[%d]", tag, si);
                bad += compare(f_state[si].read(state_n), r_state[si].read(state_n), lbl, 1e-5f);
                std::snprintf(lbl, sizeof(lbl), "q4_gdn_decode_fused_seqs[%s] snap[%d]", tag, si);
                bad += compare(f_snap[si].read(stride), r_snap[si].read(stride), lbl, 1e-5f);
            }
            if (want_xq) {
                std::snprintf(lbl, sizeof(lbl), "q4_gdn_decode_fused_seqs[%s] out_xq", tag);
                bad += compare_q8_bytes(f_xq, r_xq, qb, lbl);
            }
        }
    }
    return bad;
}

inline uint16_t f32_to_bf16_rne_ref(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

inline float bf16_to_f32_ref(uint16_t h) {
    uint32_t bits = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float fp16_clamp_round_ref(float x, bool& ovf) {
    if (!std::isfinite(x) || std::fabs(x) > 65504.0f) {
        ovf = true;
        x = std::isnan(x) ? 0.0f : (x > 0.0f ? 65504.0f : -65504.0f);
    }
    const _Float16 h = static_cast<_Float16>(x);
    return static_cast<float>(h);
}

int test_snap16_parity(g::Stream s) {
    int bad = 0;

    // 1) q4_gdn_decode_fused_seqs (and q4_gdn_decode_fused window snap_mask) in FP16 and BF16:
    //    exact round-trip vs CPU-rounded F32 snapshot + zero overflow flag on normal inputs.
    for (int fmt : {p::kSnapFP16, p::kSnapBF16}) {
        const char* fn = fmt == p::kSnapFP16 ? "fp16" : "bf16";
        const int s_dim = 128, v_heads = 4, k_heads = 2;
        const int conv_dim = (2 * k_heads + v_heads) * s_dim;
        const int d_inner = v_heads * s_dim;
        const int n_seqs = 2;
        const int seq_rows[n_seqs] = {2, 2};
        const int total_rows = 4;
        const size_t past_n = size_t(3) * conv_dim;
        const size_t state_n = size_t(v_heads) * s_dim * s_dim;
        const size_t stride = (past_n + state_n + 15u) & ~size_t(15u);
        const size_t qg_row = size_t(conv_dim + d_inner);
        const size_t ba_row = size_t(2 * v_heads);

        auto qg = values(size_t(total_rows) * qg_row, 0.4f);
        auto ba = values(size_t(total_rows) * ba_row, 0.3f);
        auto cw = values(size_t(conv_dim) * 4, 0.25f);
        auto dt = values(v_heads, 0.1f);
        auto a_vec = values(v_heads, 0.1f);
        for (auto& v : a_vec) v = -0.4f - std::abs(v);
        auto onorm = values(s_dim, 0.1f);
        for (auto& v : onorm) v += 1.0f;

        std::vector<std::vector<float>> past0(n_seqs), state0(n_seqs);
        for (int si = 0; si < n_seqs; ++si) {
            past0[si] = values(past_n, 0.2f * float(si + 1));
            state0[si] = values(state_n, 0.05f * float(si + 1));
            // Embed FP16 subnormals and BF16 extreme values into past0/state0 (preserved across shift/decay)
            past0[si][0] = 1e-6f;
            past0[si][1] = 1e-7f;
            if (fmt == p::kSnapBF16) {
                past0[si][2] = 1e-30f;
                past0[si][3] = 1e20f;
            }
        }

        Buffer dqg(qg), dba(ba), dcw(cw), ddt(dt), da_vec(a_vec), donorm(onorm);
        Buffer qkv(size_t(total_rows) * conv_dim * 4), alpha(size_t(total_rows) * v_heads * 4),
            beta(size_t(total_rows) * v_heads * 4), out(size_t(total_rows) * d_inner * 4);

        // Reference F32 snapshot
        std::deque<Buffer> ref_past, ref_state, ref_snap;
        p::SeqStates rconv{}, rdelta{};
        rconv.n = rdelta.n = n_seqs;
        for (int si = 0; si < n_seqs; ++si) {
            ref_past.emplace_back(past0[si]);
            ref_state.emplace_back(state0[si]);
            ref_snap.emplace_back(stride * 4);
            ck(g::memset_async(ref_snap.back().ptr, 0, stride * 4, s));
            rconv.first[si] = rdelta.first[si] = si * 2;
            rconv.rows[si] = rdelta.rows[si] = seq_rows[si];
            rconv.state[si] = ref_past[si].as();
            rdelta.state[si] = ref_state[si].as();
            rconv.snap[si] = ref_snap[si].as();
            rdelta.snap[si] = ref_snap[si].as() + past_n;
        }
        p::q4_gdn_decode_fused_seqs(dqg.as(), dba.as(), dcw.as(), rconv, qkv.as(), alpha.as(), beta.as(),
                                    ddt.as(), da_vec.as(), rdelta, donorm.as(), out.as(), nullptr,
                                    s_dim, v_heads, k_heads, total_rows, 1e-6f, s, stride);

        // 16-bit snapshot + restore
        std::deque<Buffer> f_past, f_state, f_snap16, f_restored;
        Buffer ovf_buf(sizeof(uint32_t));
        ck(g::memset_async(ovf_buf.ptr, 0, sizeof(uint32_t), s));
        p::SeqStates fconv{}, fdelta{};
        fconv.n = fdelta.n = n_seqs;
        fconv.snap_fmt = fdelta.snap_fmt = fmt;
        fconv.snap_ovf = fdelta.snap_ovf = ovf_buf.as<uint32_t>();
        for (int si = 0; si < n_seqs; ++si) {
            f_past.emplace_back(past0[si]);
            f_state.emplace_back(state0[si]);
            f_snap16.emplace_back(stride * sizeof(uint16_t));
            f_restored.emplace_back((past_n + state_n) * sizeof(float));
            ck(g::memset_async(f_snap16.back().ptr, 0, stride * sizeof(uint16_t), s));
            fconv.first[si] = fdelta.first[si] = si * 2;
            fconv.rows[si] = fdelta.rows[si] = seq_rows[si];
            fconv.state[si] = f_past[si].as();
            fdelta.state[si] = f_state[si].as();
            fconv.snap[si] = f_snap16[si].ptr;
            fdelta.snap[si] = static_cast<uint16_t*>(f_snap16[si].ptr) + past_n;
        }
        p::q4_gdn_decode_fused_seqs(dqg.as(), dba.as(), dcw.as(), fconv, qkv.as(), alpha.as(), beta.as(),
                                    ddt.as(), da_vec.as(), fdelta, donorm.as(), out.as(), nullptr,
                                    s_dim, v_heads, k_heads, total_rows, 1e-6f, s, stride);
        for (int si = 0; si < n_seqs; ++si) {
            if (fmt == p::kSnapFP16) {
                p::f16_to_f32(static_cast<const uint16_t*>(f_snap16[si].ptr), f_restored[si].as(), past_n + state_n, s);
            } else {
                p::bf16_to_f32(static_cast<const uint16_t*>(f_snap16[si].ptr), f_restored[si].as(), past_n + state_n, s);
            }
        }
        ck(g::stream_synchronize(s));

        const uint32_t ovf_val = ovf_buf.read<uint32_t>(1)[0];
        if (ovf_val != 0u) {
            std::printf("snap16 gdn_seqs (%s): unexpected overflow flag=%u\n", fn, ovf_val);
            ++bad;
        }
        for (int si = 0; si < n_seqs; ++si) {
            auto ref_all = ref_snap[si].read(past_n + state_n);
            std::vector<float> exp_all(past_n + state_n);
            bool ref_ovf = false;
            for (size_t i = 0; i < exp_all.size(); ++i) {
                exp_all[i] = (fmt == p::kSnapFP16) ? fp16_clamp_round_ref(ref_all[i], ref_ovf)
                                                   : bf16_to_f32_ref(f32_to_bf16_rne_ref(ref_all[i]));
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "snap16 gdn_seqs (%s) seq[%d]", fn, si);
            bad += compare(f_restored[si].read(past_n + state_n), exp_all, lbl, 0.0f);
        }

        // Also verify single-seq window() snap_mask path (q4_gdn_decode_fused)
        Buffer w_past(past0[0]), w_state(state0[0]), w_snap(2 * stride * sizeof(uint16_t)),
            w_restored((past_n + state_n) * sizeof(float));
        ck(g::memset_async(ovf_buf.ptr, 0, sizeof(uint32_t), s));
        p::q4_gdn_decode_fused(dqg.as(), dba.as(), dcw.as(), w_past.as(), qkv.as(), alpha.as(), beta.as(),
                               ddt.as(), da_vec.as(), w_state.as(), donorm.as(), out.as(), nullptr,
                               s_dim, v_heads, k_heads, 2, 1e-6f, s,
                               w_snap.ptr, static_cast<uint16_t*>(w_snap.ptr) + past_n, stride, 1u,
                               fmt, ovf_buf.as<uint32_t>());
        if (fmt == p::kSnapFP16) {
            p::f16_to_f32(static_cast<const uint16_t*>(w_snap.ptr), w_restored.as(), past_n + state_n, s);
        } else {
            p::bf16_to_f32(static_cast<const uint16_t*>(w_snap.ptr), w_restored.as(), past_n + state_n, s);
        }
        ck(g::stream_synchronize(s));
        auto ref0 = ref_snap[0].read(past_n + state_n);
        std::vector<float> exp0(past_n + state_n);
        bool ref_ovf0 = false;
        for (size_t i = 0; i < exp0.size(); ++i) {
            exp0[i] = (fmt == p::kSnapFP16) ? fp16_clamp_round_ref(ref0[i], ref_ovf0)
                                            : bf16_to_f32_ref(f32_to_bf16_rne_ref(ref0[i]));
        }
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "snap16 gdn_window (%s)", fn);
        bad += compare(w_restored.read(past_n + state_n), exp0, lbl, 0.0f);
    }

    // 2) FP16 finite-clamp + overflow detection & subnormal preservation on q4_ple_conv_res / _seqs
    //    and unfused conv4_silu + gdn_step_sigmoid
    {
        const int channels = 64, conv_k = 4, dil = 1, hlen = 3;
        const size_t hist_n = size_t(channels) * hlen;
        std::vector<float> cin(size_t(2) * channels, 0.25f);
        std::vector<float> gated(size_t(2) * channels, 0.1f);
        std::vector<float> w(size_t(channels) * conv_k, 0.01f);
        std::vector<float> hid(size_t(2) * channels, 0.0f);
        std::vector<float> hist(hist_n, 0.5f);
        // After t=0 shift: hist[c*3 + 0] gets old hist[c*3 + 1], hist[c*3 + 1] gets old hist[c*3 + 2],
        // hist[c*3 + 2] gets cin[0*channels + c]. Put special values in cin[0..5] so they land directly in snap!
        cin[0] = 70000.0f;                                      // +overflow -> +65504.0f
        cin[1] = -90000.0f;                                     // -overflow -> -65504.0f
        cin[2] = std::numeric_limits<float>::infinity();        // +Inf -> +65504.0f
        cin[3] = std::numeric_limits<float>::quiet_NaN();       // NaN -> 0.0f
        cin[4] = 1e-6f;                                         // FP16 subnormal -> preserved non-zero
        cin[5] = 1e-7f;                                         // FP16 tiny subnormal -> preserved non-zero

        Buffer dcin(cin), dg(gated), dw(w), dhid(hid), dhist(hist);
        Buffer snap16(hist_n * sizeof(uint16_t)), restored(hist_n * sizeof(float)), ovf(sizeof(uint32_t));
        ck(g::memset_async(ovf.ptr, 0, sizeof(uint32_t), s));
        p::SeqStates ss{};
        ss.n = 1;
        ss.first[0] = 0;
        ss.rows[0] = 2;
        ss.state[0] = dhist.as();
        ss.snap[0] = snap16.ptr;
        ss.snap_fmt = p::kSnapFP16;
        ss.snap_ovf = ovf.as<uint32_t>();
        p::q4_ple_conv_res_seqs(dcin.as(), dg.as(), dw.as(), ss, dhid.as(), channels, conv_k, dil, s);
        p::f16_to_f32(static_cast<const uint16_t*>(snap16.ptr), restored.as(), hist_n, s);
        ck(g::stream_synchronize(s));

        const uint32_t ovf_flag = ovf.read<uint32_t>(1)[0];
        auto got = restored.read(hist_n);
        if (ovf_flag == 0u) {
            std::printf("snap16 ple_seqs FP16 overflow: expected ovf != 0, got 0\n");
            ++bad;
        }
        bool ok = got[0 * hlen + 2] == 65504.0f && got[1 * hlen + 2] == -65504.0f &&
                  got[2 * hlen + 2] == 65504.0f && got[3 * hlen + 2] == 0.0f &&
                  got[4 * hlen + 2] > 0.0f && std::fabs(got[4 * hlen + 2] - float(_Float16(1e-6f))) == 0.0f &&
                  got[5 * hlen + 2] > 0.0f && std::fabs(got[5 * hlen + 2] - float(_Float16(1e-7f))) == 0.0f;
        if (!ok) {
            std::printf("snap16 ple_seqs FP16 clamp/subnormal mismatch: got=[%g,%g,%g,%g,%g,%g]\n",
                        got[0 * hlen + 2], got[1 * hlen + 2], got[2 * hlen + 2], got[3 * hlen + 2],
                        got[4 * hlen + 2], got[5 * hlen + 2]);
            ++bad;
        } else {
            std::printf("snap16 ple_seqs FP16 overflow clamp + subnormals: OK (ovf=%u)\n", ovf_flag);
        }

        // Unfused conv4_silu + gdn_step_sigmoid BF16 & FP16 overflow check
        const int cd = 64;
        std::vector<float> cx(size_t(2) * cd, 0.25f), cpast(size_t(3) * cd, 0.1f), cw4(size_t(cd) * 4, 0.1f);
        cx[0] = 80000.0f;
        cx[1] = 1e-30f;
        cx[2] = 1e20f;
        Buffer dcx(cx), dcp_fp16(cpast), dcp_bf16(cpast), dcw4(cw4), dcy(size_t(2) * cd * 4);
        Buffer csnap_fp16(size_t(3) * cd * sizeof(uint16_t)), csnap_bf16(size_t(3) * cd * sizeof(uint16_t));
        Buffer crest_fp16(size_t(3) * cd * sizeof(float)), crest_bf16(size_t(3) * cd * sizeof(float));
        Buffer covf_fp16(sizeof(uint32_t)), covf_bf16(sizeof(uint32_t));
        ck(g::memset_async(covf_fp16.ptr, 0, sizeof(uint32_t), s));
        ck(g::memset_async(covf_bf16.ptr, 0, sizeof(uint32_t), s));
        p::conv4_silu(dcx.as(), dcp_fp16.as(), dcw4.as(), dcy.as(), cd, 2, s, csnap_fp16.ptr,
                      size_t(3) * cd, 1u, p::kSnapFP16, covf_fp16.as<uint32_t>());
        p::conv4_silu(dcx.as(), dcp_bf16.as(), dcw4.as(), dcy.as(), cd, 2, s, csnap_bf16.ptr,
                      size_t(3) * cd, 1u, p::kSnapBF16, covf_bf16.as<uint32_t>());
        p::f16_to_f32(static_cast<const uint16_t*>(csnap_fp16.ptr), crest_fp16.as(), size_t(3) * cd, s);
        p::bf16_to_f32(static_cast<const uint16_t*>(csnap_bf16.ptr), crest_bf16.as(), size_t(3) * cd, s);
        ck(g::stream_synchronize(s));
        auto rf = crest_fp16.read(size_t(3) * cd);
        auto rb = crest_bf16.read(size_t(3) * cd);
        const bool conv_ok = covf_fp16.read<uint32_t>(1)[0] != 0u && covf_bf16.read<uint32_t>(1)[0] == 0u &&
                             rf[0 * 3 + 2] == 65504.0f &&
                             rb[0 * 3 + 2] == bf16_to_f32_ref(f32_to_bf16_rne_ref(80000.0f)) &&
                             rb[1 * 3 + 2] == bf16_to_f32_ref(f32_to_bf16_rne_ref(1e-30f)) &&
                             rb[2 * 3 + 2] == bf16_to_f32_ref(f32_to_bf16_rne_ref(1e20f));
        if (!conv_ok) {
            std::printf("snap16 conv4_silu FP16/BF16 mismatch\n");
            ++bad;
        } else {
            std::printf("snap16 conv4_silu FP16 overflow + BF16 extremes: OK\n");
        }
    }

    return bad;
}

int test_gdn_wy_mpp_parity(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);

    // Parity against poly_gdn_scan_128 across chunk-aligned, non-aligned, and long prefill shapes.
    const int dim = 128, keys = 16, heads = 32;
    const float eps = 1e-6f;
    for (int rows : {32, 64, 97, 256, 1024}) {
        const size_t qkv_n = size_t(rows) * size_t(2 * keys + heads) * size_t(dim);
        const size_t gate_n = size_t(rows) * size_t(heads);
        const size_t state_n = size_t(heads) * size_t(dim) * size_t(dim);
        const size_t out_n = size_t(rows) * size_t(heads) * size_t(dim);

        auto qkv = values(qkv_n, 0.8f);
        auto alpha = values(gate_n, 1.0f);
        auto beta = values(gate_n, 1.0f);
        auto dt = values(heads, 0.5f);
        auto a = values(heads, 0.3f);
        for (float& v : a) v = -0.05f - std::fabs(v);  // realistic negative decay A < 0
        auto state0 = values(state_n, 0.2f);
        auto z = values(out_n, 0.7f);
        auto norm = values(dim, 0.2f);
        for (float& v : norm) v += 1.0f;

        Buffer dqkv0(qkv), da0(alpha), db0(beta), ddt(dt), da_w(a), dst0(state0), dz(z), dnorm(norm), dout0(out_n * 4);
        Buffer dqkv1(qkv), da1(alpha), db1(beta), dst1(state0), dout1(out_n * 4);

        setenv("STRATA_METAL_GDN_MPP", "0", 1);
        p::gdn_step_sigmoid(dqkv0.as(), da0.as(), db0.as(), ddt.as(), da_w.as(), dst0.as(),
                            dz.as(), dnorm.as(), dout0.as(), dim, heads, keys, rows, eps, s);
        setenv("STRATA_METAL_GDN_MPP", "1", 1);
        p::gdn_step_sigmoid(dqkv1.as(), da1.as(), db1.as(), ddt.as(), da_w.as(), dst1.as(),
                            dz.as(), dnorm.as(), dout1.as(), dim, heads, keys, rows, eps, s);
        ck(g::stream_synchronize(s));

        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "gdn_wy_mpp rows=%d out", rows);
        bad += compare(dout1.read(out_n), dout0.read(out_n), lbl, 2e-3f);
        std::snprintf(lbl, sizeof(lbl), "gdn_wy_mpp rows=%d state", rows);
        bad += compare(dst1.read(state_n), dst0.read(state_n), lbl, 1e-3f);
    }

    // Microbenchmark: rows=4096, dim=128, keys=16, heads=32 (1 Qwen4 GDN prefill layer).
    {
        const int rows = 4096;
        const size_t qkv_n = size_t(rows) * size_t(2 * keys + heads) * size_t(dim);
        const size_t gate_n = size_t(rows) * size_t(heads);
        const size_t state_n = size_t(heads) * size_t(dim) * size_t(dim);
        const size_t out_n = size_t(rows) * size_t(heads) * size_t(dim);
        auto qkv = values(qkv_n, 0.8f);
        auto alpha = values(gate_n, 1.0f);
        auto beta = values(gate_n, 1.0f);
        auto dt = values(heads, 0.5f);
        auto a = values(heads, 0.3f);
        for (float& v : a) v = -0.05f - std::fabs(v);
        auto state0 = values(state_n, 0.2f);
        auto z = values(out_n, 0.7f);
        auto norm = values(dim, 0.2f);
        for (float& v : norm) v += 1.0f;

        Buffer dqkv(qkv), da(alpha), db(beta), ddt(dt), da_w(a), dst(state0), dz(z), dnorm(norm), dout(out_n * 4);
        const double gflop = 6.0 * double(rows) * double(heads) * double(dim) * double(dim) * 1e-9;

        for (int mode = 0; mode < 2; ++mode) {
            setenv("STRATA_METAL_GDN_MPP", mode ? "1" : "0", 1);
            for (int it = 0; it < 2; ++it) {
                p::gdn_step_sigmoid(dqkv.as(), da.as(), db.as(), ddt.as(), da_w.as(), dst.as(),
                                    dz.as(), dnorm.as(), dout.as(), dim, heads, keys, rows, eps, s);
            }
            ck(g::stream_synchronize(s));
            const int iters = 10;
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                p::gdn_step_sigmoid(dqkv.as(), da.as(), db.as(), ddt.as(), da_w.as(), dst.as(),
                                    dz.as(), dnorm.as(), dout.as(), dim, heads, keys, rows, eps, s);
            }
            ck(g::stream_synchronize(s));
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            std::printf("  bench gdn_step_sigmoid rows=4096 (%s): %.3f ms/layer (%.2f TFLOP/s)\n",
                        mode ? "WY-MPP" : "scan_tb8", ms, gflop / ms);
        }
    }

    unsetenv("STRATA_METAL_GDN_MPP");
    g::metal::set_optimize(prev_opt);
    return bad;
}

int test_qsa_union_mpp_parity(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);

    // 1) q4_qsa_score with device pos (at != nullptr) for rows = 8, 15, 64 (real Qwen4 idx_heads = 16)
    {
        const int idx_dim = 128, idx_heads = 16, idx_block = 64, max_blocks = 1024;
        const int64_t pos = 65000;
        std::vector<int64_t> h_at = {pos};
        Buffer dat(8);
        dat.put(h_at.data(), 8);
        auto pool = values(size_t(max_blocks) * idx_dim, 0.5f);
        Buffer dpool(pool);
        for (int rows : {8, 15, 64}) {
            auto iq = values(size_t(rows) * idx_heads * idx_dim, 0.5f);
            Buffer diq(iq), dsc0(size_t(rows) * max_blocks * 4), dsc1(size_t(rows) * max_blocks * 4);
            setenv("STRATA_METAL_QSA_MPP", "0", 1);
            p::q4_qsa_score(diq.as(), dpool.as(), dsc0.as(), max_blocks, max_blocks,
                            idx_heads, idx_dim, idx_block, 0, rows, s, dat.as<long long>());
            setenv("STRATA_METAL_QSA_MPP", "1", 1);
            p::q4_qsa_score(diq.as(), dpool.as(), dsc1.as(), max_blocks, max_blocks,
                            idx_heads, idx_dim, idx_block, 0, rows, s, dat.as<long long>());
            ck(g::stream_synchronize(s));
            auto g0 = dsc0.read(size_t(rows) * max_blocks);
            auto g1 = dsc1.read(size_t(rows) * max_blocks);
            for (size_t i = 0; i < g0.size(); ++i) {
                if (!std::isfinite(g0[i]) && g0[i] == g1[i]) g0[i] = g1[i] = 0.0f;
            }
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "q4_qsa_score_mpp(at!=null) r=%d", rows);
            bad += compare(g1, g0, lbl, 2e-2f);
        }
        // Microbench rows=15 (DF2 RO verify at 64K, at!=null) & rows=512 (prefill at 64K)
        for (int rows : {15, 512}) {
            auto iq = values(size_t(rows) * idx_heads * idx_dim, 0.5f);
            Buffer diq(iq), dsc(size_t(rows) * max_blocks * 4);
            const long long* at_p = (rows <= 16) ? dat.as<long long>() : nullptr;
            for (int mode : {0, 1}) {
                setenv("STRATA_METAL_QSA_MPP", mode ? "1" : "0", 1);
                for (int it = 0; it < 3; ++it)
                    p::q4_qsa_score(diq.as(), dpool.as(), dsc.as(), max_blocks, max_blocks,
                                    idx_heads, idx_dim, idx_block, pos, rows, s, at_p);
                ck(g::stream_synchronize(s));
                const int iters = 20;
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it)
                    p::q4_qsa_score(diq.as(), dpool.as(), dsc.as(), max_blocks, max_blocks,
                                    idx_heads, idx_dim, idx_block, pos, rows, s, at_p);
                ck(g::stream_synchronize(s));
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
                const double flops = 2.0 * double(rows) * double(max_blocks) * double(idx_heads) * double(idx_dim);
                std::printf("  bench q4_qsa_score r=%d b=%d (%s): %.3f ms (%.2f TFLOP/s)\n",
                            rows, max_blocks, mode ? "MPP   " : "legacy", ms, (flops / (ms * 1e-3)) / 1e12);
            }
        }
    }

    // 2) q4_qsa_attend Union-Block MPP parity & bench with realistic 64-token sorted blocks + boundary-crossing tails!
    {
        const int dim = 256, n_head = 16, n_kv = 2, idx_block = 64, top_blocks = 32;
        const int n_cache = 4096;  // 64 blocks
        const int sel_cap = top_blocks * idx_block + idx_block;
        const float scale = 1.0f / std::sqrt(float(dim));
        auto kf = values(size_t(n_cache) * n_kv * dim, 0.5f);
        auto vf = values(size_t(n_cache) * n_kv * dim, 0.5f);
        Buffer dkf(kf), dvf(vf);
        Buffer dk16(size_t(n_cache) * n_kv * dim * 2), dv16(size_t(n_cache) * n_kv * dim * 2);
        Buffer dkc(size_t(n_cache) * n_kv * dim), dks(size_t(n_cache) * n_kv * (dim / 32) * 2);
        Buffer dvc(size_t(n_cache) * n_kv * dim), dvs(size_t(n_cache) * n_kv * (dim / 32) * 2);
        p::store_q8(dkf.as(), dkc.as<int8_t>(), dks.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
        p::store_q8(dvf.as(), dvc.as<int8_t>(), dvs.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
        p::store_f16(dkf.as(), dk16.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
        p::store_f16(dvf.as(), dv16.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
        ck(g::stream_synchronize(s));

        for (int rows : {8, 15, 64}) {
            // Position rows so they cross a 64-token block boundary (pos = 62*64 + 61 -> tail len 62, 63, 0, 1, ...)
            std::vector<int32_t> h_ids(size_t(rows) * sel_cap, 0), h_cnt(rows, 0);
            for (int r = 0; r < rows; ++r) {
                const int p_tok = 61 * 64 + 61 + r;
                const int nv = (p_tok + 1) / 64;
                const int n_tail = (p_tok + 1) - nv * 64;
                // Pick 32 sorted blocks: 28 shared + 4 slightly varying per token (realistic ~88% overlap!)
                std::vector<int> blks;
                for (int b = 0; b < 28; ++b) blks.push_back(b * 2);
                for (int k0 = 0; k0 < 4; ++k0) blks.push_back(1 + ((r + k0 * 3) % 27) * 2);
                std::sort(blks.begin(), blks.end());
                blks.erase(std::unique(blks.begin(), blks.end()), blks.end());
                while ((int) blks.size() < top_blocks) blks.push_back(blks.back() + 1);
                int w = 0;
                for (int b : blks) {
                    for (int c = 0; c < 64; ++c) h_ids[size_t(r) * sel_cap + w++] = b * 64 + c;
                }
                for (int c = 0; c < n_tail; ++c) h_ids[size_t(r) * sel_cap + w++] = nv * 64 + c;
                h_cnt[r] = w;
            }
            auto q = values(size_t(rows) * n_head * dim, 0.4f);
            Buffer dq(q), dids(h_ids.size() * 4), dcnt(rows * 4);
            dids.put(h_ids.data(), h_ids.size() * 4);
            dcnt.put(h_cnt.data(), h_cnt.size() * 4);
            const size_t part_floats = size_t(16) * n_head * ((sel_cap + 63) / 64) * (dim + 2);
            Buffer dpart(part_floats * 4), dout0(size_t(rows) * n_head * dim * 4), dout1(size_t(rows) * n_head * dim * 4);

            for (int use_q8 : {1, 0}) {
                p::Kvq8 kq = use_q8 ? p::Kvq8{dkc.as<int8_t>(), dks.as<uint16_t>()} : p::Kvq8{};
                p::Kvq8 vq = use_q8 ? p::Kvq8{dvc.as<int8_t>(), dvs.as<uint16_t>()} : p::Kvq8{};
                setenv("STRATA_METAL_QSA_MPP", "0", 1);
                p::q4_qsa_attend(dq.as(), use_q8 ? nullptr : dk16.as<uint16_t>(), use_q8 ? nullptr : dv16.as<uint16_t>(),
                                 kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), dout0.as(),
                                 dpart.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, s);
                setenv("STRATA_METAL_QSA_MPP", "1", 1);
                p::q4_qsa_attend(dq.as(), use_q8 ? nullptr : dk16.as<uint16_t>(), use_q8 ? nullptr : dv16.as<uint16_t>(),
                                 kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), dout1.as(),
                                 dpart.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, s);
                ck(g::stream_synchronize(s));
                char lbl[80];
                std::snprintf(lbl, sizeof(lbl), "q4_qsa_attend_union_mpp %s r=%d", use_q8 ? "q8" : "f16", rows);
                bad += compare(dout1.read(size_t(rows) * n_head * dim), dout0.read(size_t(rows) * n_head * dim), lbl, 1e-3f);
            }
        }

        // Also verify real Qwen4 idx_block=4 (512 blocks x 4 = 2048 tokens, partial tail 0..3) at r=15 and r=64!
        {
            const int blk4 = 4, top4 = 512, sc4 = top4 * blk4 + blk4;
            for (int rows : {15, 64}) {
                std::vector<int32_t> h_ids(size_t(rows) * sc4, 0), h_cnt(rows, 0);
                for (int r = 0; r < rows; ++r) {
                    const int p_tok = 4000 + r;
                    const int nv = (p_tok + 1) / blk4;
                    const int n_tail = (p_tok + 1) - nv * blk4;
                    std::vector<int> blks;
                    for (int b = 0; b < 460; ++b) blks.push_back(b * 2);
                    for (int k0 = 0; k0 < 52; ++k0) blks.push_back(1 + ((r + k0 * 7) % 450) * 2);
                    std::sort(blks.begin(), blks.end());
                    blks.erase(std::unique(blks.begin(), blks.end()), blks.end());
                    while ((int) blks.size() < top4) blks.push_back(blks.back() + 1);
                    int w = 0;
                    for (int b : blks) for (int c = 0; c < blk4; ++c) h_ids[size_t(r) * sc4 + w++] = b * blk4 + c;
                    for (int c = 0; c < n_tail; ++c) h_ids[size_t(r) * sc4 + w++] = nv * blk4 + c;
                    h_cnt[r] = w;
                }
                auto q = values(size_t(rows) * n_head * dim, 0.4f);
                Buffer dq(q), dids(h_ids.size() * 4), dcnt(rows * 4);
                dids.put(h_ids.data(), h_ids.size() * 4);
                dcnt.put(h_cnt.data(), h_cnt.size() * 4);
                const size_t part_floats = size_t(16) * n_head * ((sc4 + 63) / 64) * (dim + 2);
                Buffer dpart(part_floats * 4), dout0(size_t(rows) * n_head * dim * 4), dout1(size_t(rows) * n_head * dim * 4);
                p::Kvq8 kq{dkc.as<int8_t>(), dks.as<uint16_t>()}, vq{dvc.as<int8_t>(), dvs.as<uint16_t>()};
                setenv("STRATA_METAL_QSA_MPP", "0", 1);
                p::q4_qsa_attend(dq.as(), nullptr, nullptr, kq, vq, dids.as<int32_t>(), sc4, dcnt.as<int32_t>(),
                                 dout0.as(), dpart.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, s);
                setenv("STRATA_METAL_QSA_MPP", "1", 1);
                p::q4_qsa_attend(dq.as(), nullptr, nullptr, kq, vq, dids.as<int32_t>(), sc4, dcnt.as<int32_t>(),
                                 dout1.as(), dpart.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, s);
                ck(g::stream_synchronize(s));
                char lbl[80];
                std::snprintf(lbl, sizeof(lbl), "q4_qsa_attend_union_mpp idx_block=4 q8 r=%d", rows);
                bad += compare(dout1.read(size_t(rows) * n_head * dim), dout0.read(size_t(rows) * n_head * dim), lbl, 1e-3f);
            }
        }

        // Microbench realistic Q8_0 union-block attention: r=15 (DF2 B=8->15) & r=512 (Prefill)
        for (int rows : {15, 512}) {
            std::vector<int32_t> h_ids(size_t(rows) * sel_cap, 0), h_cnt(rows, 0);
            for (int r = 0; r < rows; ++r) {
                std::vector<int> blks;
                for (int b = 0; b < 29; ++b) blks.push_back(b * 2);
                for (int k0 = 0; k0 < 3; ++k0) blks.push_back(1 + (((r >> 2) + k0 * 3 + (r & 3)) % 28) * 2);
                std::sort(blks.begin(), blks.end());
                blks.erase(std::unique(blks.begin(), blks.end()), blks.end());
                while ((int) blks.size() < top_blocks) blks.push_back(blks.back() + 1);
                int w = 0;
                for (int b : blks) for (int c = 0; c < 64; ++c) h_ids[size_t(r) * sel_cap + w++] = b * 64 + c;
                h_cnt[r] = w;
            }
            auto q = values(size_t(rows) * n_head * dim, 0.4f);
            Buffer dq(q), dids(h_ids.size() * 4), dcnt(rows * 4), dout(size_t(rows) * n_head * dim * 4);
            dids.put(h_ids.data(), h_ids.size() * 4);
            dcnt.put(h_cnt.data(), h_cnt.size() * 4);
            const size_t part_floats = size_t(16) * n_head * ((sel_cap + 63) / 64) * (dim + 2);
            Buffer dpart(part_floats * 4);
            p::Kvq8 kq{dkc.as<int8_t>(), dks.as<uint16_t>()}, vq{dvc.as<int8_t>(), dvs.as<uint16_t>()};
            for (int mode : {0, 1}) {
                setenv("STRATA_METAL_QSA_MPP", mode ? "1" : "0", 1);
                for (int it = 0; it < 2; ++it)
                    p::q4_qsa_attend(dq.as(), nullptr, nullptr, kq, vq, dids.as<int32_t>(), sel_cap,
                                     dcnt.as<int32_t>(), dout.as(), dpart.as(), part_floats,
                                     dim, n_head, n_kv, rows, scale, 0, s);
                ck(g::stream_synchronize(s));
                const int iters = (rows <= 16) ? 20 : 10;
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it)
                    p::q4_qsa_attend(dq.as(), nullptr, nullptr, kq, vq, dids.as<int32_t>(), sel_cap,
                                     dcnt.as<int32_t>(), dout.as(), dpart.as(), part_floats,
                                     dim, n_head, n_kv, rows, scale, 0, s);
                ck(g::stream_synchronize(s));
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
                const double flops = 4.0 * double(rows) * double(n_head) * double(top_blocks * 64) * double(dim);
                std::printf("  bench q4_qsa_attend_q8 r=%d n=2048 (%s): %.3f ms (%.2f TFLOP/s)\n",
                            rows, mode ? "Union-MPP" : "legacy   ", ms, (flops / (ms * 1e-3)) / 1e12);
            }
        }
        // 3) Verify coalesced float4 + s_cand + single-pass q4_qsa_topk at 64K (nv=16384 & non-mul4 nv=16387, with ties!)
        {
            const int top_b = 512, blk = 4, sc_cap = top_b * blk + blk;
            for (int nv : {16384, 16387}) {
                const int stride = (nv + 3) & ~3;
                const int64_t p_tok = int64_t(nv) * blk + 2;
                std::vector<float> h_sc(size_t(stride), -1e9f);
                for (int b = 0; b < nv; ++b) {
                    // Inject frequent exact ties near the 512th score boundary to stress tie-breaking!
                    if (b % 31 == 0) h_sc[b] = 12.5f;
                    else h_sc[b] = std::sin(float(b) * 0.137f) * 10.0f + float(b % 17) * 0.5f;
                }
                std::vector<int> ord(nv);
                std::iota(ord.begin(), ord.end(), 0);
                std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return h_sc[a] > h_sc[b]; });
                std::vector<int> ref_blks(ord.begin(), ord.begin() + top_b);
                std::sort(ref_blks.begin(), ref_blks.end());
                std::vector<int32_t> ref_ids;
                for (int b : ref_blks) for (int c = 0; c < blk; ++c) ref_ids.push_back(b * blk + c);
                for (int c = 0; c < 3; ++c) ref_ids.push_back(nv * blk + c);

                Buffer dsc(h_sc), dids(size_t(sc_cap) * 4), dcnt(4);
                p::q4_qsa_topk(dsc.as(), stride, dids.as<int32_t>(), sc_cap, dcnt.as<int32_t>(),
                               top_b, blk, p_tok, 1, s, nullptr);
                ck(g::stream_synchronize(s));
                int32_t got_cnt = 0;
                std::vector<int32_t> got_ids(size_t(sc_cap), 0);
                ck(g::memcpy_sync(&got_cnt, dcnt.ptr, 4, g::kDeviceToHost));
                ck(g::memcpy_sync(got_ids.data(), dids.ptr, size_t(sc_cap) * 4, g::kDeviceToHost));
                int mm = (got_cnt != int(ref_ids.size())) ? 1 : 0;
                for (size_t i = 0; i < ref_ids.size() && mm == 0; ++i) {
                    if (got_ids[i] != ref_ids[i]) mm = 1;
                }
                if (mm) {
                    std::printf("FAIL q4_qsa_topk_64k nv=%d got_cnt=%d ref_cnt=%zu\n", nv, got_cnt, ref_ids.size());
                    ++bad;
                } else {
                    std::printf("q4_qsa_topk_64k nv=%d: 0 mismatches (exact %d tokens)\n", nv, got_cnt);
                }
            }
        }
    }

    unsetenv("STRATA_METAL_QSA_MPP");
    g::metal::set_optimize(prev_opt);
    return bad;
}

// 9) Regression tests for Apple10 decode optimizations:
//    - q4_qsa_topk_small_{4,16} (register-cached parallel radix top-K for score_stride <= 4096)
//    - q4_qsa_attend_gated_try / q4_qsa_merge_gate_q8_kernel (fused merge + sigmoid gate + Q8_1 quant)
int test_qsa_topk_small_and_attend_gated(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);
    std::mt19937 rng(202604);

    // 9a) Verify hw_topo + STRATA_METAL_AUTOTUNE + STRATA_METAL_M5_DECODE default gating when env vars are unset.
    auto check_auto_gate = [&](const char* env_name, auto set_ov, auto fn) {
        if (p::metal_detail::parse_optional_bool_env(env_name) >= 0) return;
        if (p::metal_detail::parse_optional_bool_env("STRATA_METAL_M5_DECODE") >= 0) return;
        set_ov(-1);
        p::metal_detail::MetalHwTopo t = p::metal_detail::hw_topo();
        t.is_apple10 = true;
        p::metal_detail::set_hw_topo_override_for_test(&t);
        p::metal_detail::set_metal_autotune_override_for_test(1);
        p::metal_detail::set_m5_decode_for_test(-1);
        if (!fn()) {
            std::printf("FAIL %s gate: expected true on simulated apple10 with autotune=1\n", env_name);
            ++bad;
        }
        p::metal_detail::set_metal_autotune_override_for_test(0);
        if (fn()) {
            std::printf("FAIL %s gate: expected false when autotune=0\n", env_name);
            ++bad;
        }
        p::metal_detail::set_metal_autotune_override_for_test(1);
        p::metal_detail::set_m5_decode_for_test(0);
        if (fn()) {
            std::printf("FAIL %s gate: expected false when m5_decode=0\n", env_name);
            ++bad;
        }
        p::metal_detail::set_m5_decode_for_test(-1);
        t.is_apple10 = false;
        p::metal_detail::set_hw_topo_override_for_test(&t);
        if (fn()) {
            std::printf("FAIL %s gate: expected false on simulated non-apple10\n", env_name);
            ++bad;
        }
        p::metal_detail::set_m5_decode_for_test(-1);
        p::metal_detail::set_metal_autotune_override_for_test(-1);
        p::metal_detail::set_hw_topo_override_for_test(nullptr);
    };
    check_auto_gate("STRATA_METAL_QSA_TOPK_SMALL", p::set_qsa_topk_small_for_test, p::q4_metal_qsa_topk_small_enabled);
    check_auto_gate("STRATA_METAL_QSA_MERGE_GATE_Q8", p::set_qsa_merge_gate_q8_for_test, p::q4_metal_qsa_merge_gate_q8_enabled);

    // 9b) q4_qsa_topk_small_{4,16} bit-exact parity vs q4_qsa_topk_kernel across shapes, ties, NaN/Inf/-0/+0, at!=null, graph replay.
    {
        struct TopkCase {
            const char* name;
            int rows;
            int score_stride;
            int top_blocks;
            int idx_block;
            int64_t pos;
            bool use_at;
            int pattern;  // 0=random, 1=heavy_ties, 2=all_equal, 3=nan_inf_signed_zero
        };
        const TopkCase cases[] = {
            {"trivial_small4",     4,  512, 512, 4,  1000, false, 0},
            {"nv600_small4_r1",    1,  600, 512, 4,  2399, false, 0},
            {"nv1024_small4_r4",   4, 1024, 512, 4,  4092, false, 0},
            {"nv1024_ties_r8",     8, 1024, 512, 4,  4088, false, 1},
            {"nv1024_equal_r2",    2, 1024, 256, 4,  4094, true,  2},
            {"nv1024_nan_inf_r4",  4, 1024, 512, 4,  4092, true,  3},
            {"nv1500_small16_r4",  4, 1536, 512, 4,  5996, false, 0},
            {"nv4096_small16_r4",  4, 4096, 512, 4, 16380, false, 1},
            {"nv4096_nan_at_r2",   2, 4096, 512, 4, 16382, true,  3},
        };
        std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
        for (const auto& tc : cases) {
            const int sel_cap = tc.top_blocks * tc.idx_block + tc.idx_block;
            std::vector<float> h_sc(size_t(tc.rows) * size_t(tc.score_stride), -INFINITY);
            for (int r = 0; r < tc.rows; ++r) {
                const int nv = int((tc.pos + r + 1) / tc.idx_block);
                for (int b = 0; b < nv && b < tc.score_stride; ++b) {
                    float v = dist(rng);
                    if (tc.pattern == 1) {
                        // Heavy exact ties near threshold + distinct tails
                        v = (b % 7 == 0) ? 3.25f : ((b % 13 == 0) ? -1.5f : float((b * 17 + r * 3) % 29) * 0.25f);
                    } else if (tc.pattern == 2) {
                        v = 1.75f;
                    } else if (tc.pattern == 3) {
                        const int m = (b + r * 5) % 19;
                        if (m == 0) v = std::numeric_limits<float>::quiet_NaN();
                        else if (m == 1) v = -INFINITY;
                        else if (m == 2) v = INFINITY;
                        else if (m == 3) v = -0.0f;
                        else if (m == 4) v = +0.0f;
                    }
                    h_sc[size_t(r) * size_t(tc.score_stride) + size_t(b)] = v;
                }
            }
            Buffer dsc(h_sc);
            Buffer dids0(size_t(tc.rows) * size_t(sel_cap) * 4), dcnt0(size_t(tc.rows) * 4);
            Buffer dids1(size_t(tc.rows) * size_t(sel_cap) * 4), dcnt1(size_t(tc.rows) * 4);
            Buffer dat(8);
            const long long h_at = static_cast<long long>(tc.pos);
            dat.put(&h_at, 8);
            const long long* at_ptr = tc.use_at ? dat.as<long long>() : nullptr;
            const int64_t call_pos = tc.use_at ? 0 : tc.pos;

            p::set_qsa_topk_small_for_test(0);
            p::q4_qsa_topk(dsc.as(), tc.score_stride, dids0.as<int32_t>(), sel_cap, dcnt0.as<int32_t>(),
                           tc.top_blocks, tc.idx_block, call_pos, tc.rows, s, at_ptr);
            p::set_qsa_topk_small_for_test(1);
            p::q4_qsa_topk(dsc.as(), tc.score_stride, dids1.as<int32_t>(), sel_cap, dcnt1.as<int32_t>(),
                           tc.top_blocks, tc.idx_block, call_pos, tc.rows, s, at_ptr);
            ck(g::stream_synchronize(s));

            auto c0 = dcnt0.read<int32_t>(size_t(tc.rows));
            auto c1 = dcnt1.read<int32_t>(size_t(tc.rows));
            auto i0 = dids0.read<int32_t>(size_t(tc.rows) * size_t(sel_cap));
            auto i1 = dids1.read<int32_t>(size_t(tc.rows) * size_t(sel_cap));
            int mm = 0;
            for (int r = 0; r < tc.rows; ++r) {
                if (c0[size_t(r)] != c1[size_t(r)]) {
                    if (mm < 4) std::printf("FAIL q4_qsa_topk_small %s r=%d cnt=%d ref=%d\n", tc.name, r, c1[size_t(r)], c0[size_t(r)]);
                    ++mm;
                    continue;
                }
                for (int j = 0; j < c0[size_t(r)]; ++j) {
                    const size_t idx = size_t(r) * size_t(sel_cap) + size_t(j);
                    if (i0[idx] != i1[idx]) {
                        if (mm < 4) std::printf("FAIL q4_qsa_topk_small %s r=%d j=%d id=%d ref=%d\n", tc.name, r, j, i1[idx], i0[idx]);
                        ++mm;
                    }
                }
            }
            std::printf("q4_qsa_topk_small %s: %d mismatches\n", tc.name, mm);
            bad += mm;
        }

        // Graph capture + 2 replays for q4_qsa_topk_small_4 & q4_qsa_topk_small_16
        for (int stride : {1024, 4096}) {
            const int rows = 4, top_blocks = 512, idx_block = 4, sel_cap = top_blocks * idx_block + idx_block;
            const int64_t pos = int64_t(stride) * idx_block - rows;
            Buffer dsc(size_t(rows) * size_t(stride) * 4);
            Buffer dids_g(size_t(rows) * size_t(sel_cap) * 4), dcnt_g(size_t(rows) * 4);
            Buffer dids_r(size_t(rows) * size_t(sel_cap) * 4), dcnt_r(size_t(rows) * 4);

            p::set_qsa_topk_small_for_test(1);
            g::Graph gr = nullptr;
            g::GraphExec gx = nullptr;
            ck(g::begin_capture(s));
            p::q4_qsa_topk(dsc.as(), stride, dids_g.as<int32_t>(), sel_cap, dcnt_g.as<int32_t>(),
                           top_blocks, idx_block, pos, rows, s, nullptr);
            ck(g::end_capture(s, &gr));
            ck(g::graph_instantiate(&gx, gr));

            int gmm = 0;
            for (int rep = 0; rep < 2; ++rep) {
                std::vector<float> h_sc(size_t(rows) * size_t(stride));
                for (float& v : h_sc) v = dist(rng);
                dsc.put(h_sc.data(), h_sc.size() * 4);
                ck(g::graph_launch(gx, s));
                p::set_qsa_topk_small_for_test(0);
                p::q4_qsa_topk(dsc.as(), stride, dids_r.as<int32_t>(), sel_cap, dcnt_r.as<int32_t>(),
                               top_blocks, idx_block, pos, rows, s, nullptr);
                ck(g::stream_synchronize(s));
                auto cg = dcnt_g.read<int32_t>(size_t(rows)), cr = dcnt_r.read<int32_t>(size_t(rows));
                auto ig = dids_g.read<int32_t>(size_t(rows) * size_t(sel_cap)), ir = dids_r.read<int32_t>(size_t(rows) * size_t(sel_cap));
                for (int r = 0; r < rows; ++r) {
                    if (cg[size_t(r)] != cr[size_t(r)]) ++gmm;
                    else for (int j = 0; j < cr[size_t(r)]; ++j)
                        if (ig[size_t(r) * size_t(sel_cap) + size_t(j)] != ir[size_t(r) * size_t(sel_cap) + size_t(j)]) ++gmm;
                }
            }
            ck(g::graph_exec_destroy(gx));
            ck(g::graph_destroy(gr));
            std::printf("q4_qsa_topk_small graph stride=%d: %d mismatches\n", stride, gmm);
            bad += gmm;
        }
        p::set_qsa_topk_small_for_test(-1);
    }

    // 9c) q4_qsa_attend_gated_try / q4_qsa_merge_gate_q8_kernel parity + guards (null_q8_scales, rows>16, small scratch) + graph replay.
    {
        struct GateCase {
            const char* name;
            int rows;
            int dim;
            int n_head;
            int n_kv;
            int use_q8;
            bool write_out;
            int mpp_mode;  // 0=standard split, 1=union-MPP split if ready
        };
        const GateCase cases[] = {
            {"f16_d128_r1_noout",  1, 128,  8, 2, 0, false, 0},
            {"q8_d128_r2_out",     2, 128,  8, 2, 1, true,  0},
            {"f16_d256_r1_noout",  1, 256, 16, 2, 0, false, 0},
            {"q8_d256_r1_out",     1, 256, 16, 2, 1, true,  0},
            {"q8_d256_r4_std",     4, 256, 16, 2, 1, false, 0},
            {"q8_d256_r4_mpp",     4, 256, 16, 2, 1, false, 1},
            {"f16_d256_r4_mpp",    4, 256, 16, 2, 0, true,  1},
        };
        const int n_cache = 256, sel_cap = 160;
        for (const auto& tc : cases) {
            setenv("STRATA_METAL_QSA_MPP", tc.mpp_mode ? "1" : "0", 1);
            const float scale = 1.0f / std::sqrt(float(tc.dim));
            auto q = values(size_t(tc.rows) * size_t(tc.n_head) * size_t(tc.dim), 0.4f);
            auto qg = values(size_t(tc.rows) * size_t(tc.n_head) * size_t(2 * tc.dim), 0.7f);
            auto kf = values(size_t(n_cache) * size_t(tc.n_kv) * size_t(tc.dim), 0.5f);
            auto vf = values(size_t(n_cache) * size_t(tc.n_kv) * size_t(tc.dim), 0.5f);
            std::vector<int32_t> h_ids(size_t(tc.rows) * size_t(sel_cap), 0), h_cnt(size_t(tc.rows), 0);
            for (int r = 0; r < tc.rows; ++r) {
                h_cnt[size_t(r)] = 96 + (r * 13) % 60;
                for (int j = 0; j < h_cnt[size_t(r)]; ++j)
                    h_ids[size_t(r) * size_t(sel_cap) + size_t(j)] = (j * 5 + r * 3) % n_cache;
            }
            Buffer dq(q), dqg(qg), dkf(kf), dvf(vf), dids(h_ids.size() * 4), dcnt(size_t(tc.rows) * 4);
            dids.put(h_ids.data(), h_ids.size() * 4);
            dcnt.put(h_cnt.data(), h_cnt.size() * 4);

            const size_t kv_cols = size_t(tc.n_kv) * size_t(tc.dim);
            Buffer dk16(tc.use_q8 ? 4 : size_t(n_cache) * kv_cols * 2);
            Buffer dv16(tc.use_q8 ? 4 : size_t(n_cache) * kv_cols * 2);
            Buffer dkc(tc.use_q8 ? size_t(n_cache) * kv_cols : 4);
            Buffer dks(tc.use_q8 ? size_t(n_cache) * (kv_cols / 32) * 2 : 4);
            Buffer dvc(tc.use_q8 ? size_t(n_cache) * kv_cols : 4);
            Buffer dvs(tc.use_q8 ? size_t(n_cache) * (kv_cols / 32) * 2 : 4);
            if (tc.use_q8) {
                p::store_q8(dkf.as(), dkc.as<int8_t>(), dks.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                p::store_q8(dvf.as(), dvc.as<int8_t>(), dvs.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
            } else {
                p::store_f16(dkf.as(), dk16.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                p::store_f16(dvf.as(), dv16.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
            }

            const size_t n_chunks = size_t((sel_cap + 63) / 64);
            const size_t part_floats = size_t(tc.rows) * size_t(tc.n_head) * n_chunks * size_t(tc.dim + 2);
            const size_t q8_b = k::native_q8_1_bytes(tc.n_head * tc.dim, tc.rows);
            Buffer dpart(part_floats * 4);
            Buffer dout_ref(size_t(tc.rows) * size_t(tc.n_head) * size_t(tc.dim) * 4);
            Buffer dout_got(size_t(tc.rows) * size_t(tc.n_head) * size_t(tc.dim) * 4);
            Buffer dq8_ref(q8_b), dq8_got(q8_b);
            std::vector<float> sentinel(size_t(tc.rows) * size_t(tc.n_head) * size_t(tc.dim), 777.0f);
            dout_got.put(sentinel.data(), sentinel.size() * 4);

            p::Kvq8 kq = tc.use_q8 ? p::Kvq8{dkc.as<int8_t>(), dks.as<uint16_t>()} : p::Kvq8{};
            p::Kvq8 vq = tc.use_q8 ? p::Kvq8{dvc.as<int8_t>(), dvs.as<uint16_t>()} : p::Kvq8{};

            // Baseline unfused: q4_qsa_attend + q4_mul_sigmoid_q8_1
            const uint64_t u0 = g::metal::stats().dispatches;
            p::q4_qsa_attend(dq.as(), tc.use_q8 ? nullptr : dk16.as<uint16_t>(), tc.use_q8 ? nullptr : dv16.as<uint16_t>(),
                             kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), dout_ref.as(),
                             dpart.as(), part_floats, tc.dim, tc.n_head, tc.n_kv, tc.rows, scale, 0, s);
            p::q4_mul_sigmoid_q8_1(dout_ref.as(), dqg.as(), dq8_ref.ptr, tc.dim, tc.n_head, tc.rows, s);
            const uint64_t u1 = g::metal::stats().dispatches;

            // Fused: q4_qsa_attend_gated_try
            p::set_qsa_merge_gate_q8_for_test(1);
            const uint64_t f0 = g::metal::stats().dispatches;
            const bool ok = p::q4_qsa_attend_gated_try(
                dq.as(), tc.use_q8 ? nullptr : dk16.as<uint16_t>(), tc.use_q8 ? nullptr : dv16.as<uint16_t>(),
                kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                tc.write_out ? dout_got.as() : nullptr, dqg.as(), dq8_got.ptr,
                dpart.as(), part_floats, tc.dim, tc.n_head, tc.n_kv, tc.rows, scale, 0, s);
            const uint64_t f1 = g::metal::stats().dispatches;
            ck(g::stream_synchronize(s));

            if (!ok || (f1 - f0) + 1 != (u1 - u0)) {
                std::printf("FAIL q4_qsa_attend_gated %s: ok=%d fused_disp=%llu unfused_disp=%llu\n",
                            tc.name, int(ok),
                            static_cast<unsigned long long>(f1 - f0),
                            static_cast<unsigned long long>(u1 - u0));
                ++bad;
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "q4_qsa_attend_gated %s q8", tc.name);
            bad += compare_q8_bytes(dq8_got, dq8_ref, q8_b, lbl);
            if (tc.write_out) {
                std::snprintf(lbl, sizeof(lbl), "q4_qsa_attend_gated %s out", tc.name);
                bad += compare(dout_got.read(sentinel.size()), dout_ref.read(sentinel.size()), lbl, 1e-5f);
            } else {
                auto got_o = dout_got.read(sentinel.size());
                int touched = 0;
                for (float v : got_o) if (v != 777.0f) ++touched;
                if (touched != 0) {
                    std::printf("FAIL q4_qsa_attend_gated %s: nullptr out unexpectedly modified (%d elems)\n", tc.name, touched);
                    ++bad;
                }
            }
        }

        // Guard checks (disabled, rows=20, part_floats too small, null_q8_scales) must all return false with 0 dispatches.
        {
            setenv("STRATA_METAL_QSA_MPP", "0", 1);
            const int dim = 256, n_head = 16, n_kv = 2, rows = 2;
            const size_t q8_b = k::native_q8_1_bytes(n_head * dim, rows);
            const size_t part_floats = size_t(rows) * size_t(n_head) * 3u * size_t(dim + 2);
            Buffer dq(size_t(rows) * n_head * dim * 4), dqg(size_t(rows) * n_head * 2 * dim * 4);
            Buffer dkc(64 * n_kv * dim), dks(64 * n_kv * (dim / 32) * 2);
            Buffer dvc(64 * n_kv * dim), dvs(64 * n_kv * (dim / 32) * 2);
            Buffer dids(size_t(rows) * sel_cap * 4), dcnt(size_t(rows) * 4), dpart(part_floats * 4), dq8(q8_b);
            p::Kvq8 kq{dkc.as<int8_t>(), dks.as<uint16_t>()}, vq{dvc.as<int8_t>(), dvs.as<uint16_t>()};

            auto expect_false = [&](const char* lbl, int r_in, size_t pf_in, p::Kvq8 k_in, p::Kvq8 v_in, int en) {
                p::set_qsa_merge_gate_q8_for_test(en);
                const uint64_t d0 = g::metal::stats().dispatches;
                const bool ok = p::q4_qsa_attend_gated_try(
                    dq.as(), nullptr, nullptr, k_in, v_in, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                    nullptr, dqg.as(), dq8.ptr, dpart.as(), pf_in, dim, n_head, n_kv, r_in, 0.0625f, 0, s);
                const uint64_t d1 = g::metal::stats().dispatches;
                if (ok || d1 != d0) {
                    std::printf("FAIL q4_qsa_attend_gated guard %s: ok=%d dispatches=%llu (want false, 0)\n",
                                lbl, int(ok), static_cast<unsigned long long>(d1 - d0));
                    ++bad;
                }
            };
            expect_false("disabled",       rows, part_floats, kq, vq, 0);
            expect_false("rows_gt_16",     20,   part_floats * 10, kq, vq, 1);
            expect_false("small_scratch",  rows, 16, kq, vq, 1);
            expect_false("null_kq8_scale", rows, part_floats, p::Kvq8{dkc.as<int8_t>(), nullptr}, vq, 1);
            expect_false("null_vq8_scale", rows, part_floats, kq, p::Kvq8{dvc.as<int8_t>(), nullptr}, 1);
        }

        // Graph capture + 2 replays for q4_qsa_attend_gated_try (Q8_0 KV, rows=1, dim=256)
        {
            setenv("STRATA_METAL_QSA_MPP", "0", 1);
            const int rows = 1, dim = 256, n_head = 16, n_kv = 2;
            const float scale = 1.0f / std::sqrt(float(dim));
            const size_t kv_cols = size_t(n_kv) * size_t(dim);
            auto kf = values(size_t(n_cache) * kv_cols, 0.5f);
            auto vf = values(size_t(n_cache) * kv_cols, 0.5f);
            std::vector<int32_t> h_ids(size_t(sel_cap), 0), h_cnt(1, 128);
            for (int j = 0; j < 128; ++j) h_ids[size_t(j)] = (j * 2) % n_cache;
            Buffer dkf(kf), dvf(vf), dkc(size_t(n_cache) * kv_cols), dks(size_t(n_cache) * (kv_cols / 32) * 2);
            Buffer dvc(size_t(n_cache) * kv_cols), dvs(size_t(n_cache) * (kv_cols / 32) * 2);
            p::store_q8(dkf.as(), dkc.as<int8_t>(), dks.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
            p::store_q8(dvf.as(), dvc.as<int8_t>(), dvs.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
            Buffer dids(size_t(sel_cap) * 4), dcnt(4);
            dids.put(h_ids.data(), h_ids.size() * 4);
            dcnt.put(h_cnt.data(), 4);
            const size_t part_floats = size_t(n_head) * size_t((sel_cap + 63) / 64) * size_t(dim + 2);
            const size_t q8_b = k::native_q8_1_bytes(n_head * dim, rows);
            Buffer dq(size_t(n_head) * size_t(dim) * 4), dqg(size_t(n_head) * size_t(2 * dim) * 4);
            Buffer dpart(part_floats * 4), dout_ref(size_t(n_head) * size_t(dim) * 4), dq8_g(q8_b), dq8_r(q8_b);
            p::Kvq8 kq{dkc.as<int8_t>(), dks.as<uint16_t>()}, vq{dvc.as<int8_t>(), dvs.as<uint16_t>()};

            p::set_qsa_merge_gate_q8_for_test(1);
            g::Graph gr = nullptr;
            g::GraphExec gx = nullptr;
            ck(g::begin_capture(s));
            const bool cap_ok = p::q4_qsa_attend_gated_try(
                dq.as(), nullptr, nullptr, kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                nullptr, dqg.as(), dq8_g.ptr, dpart.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, s);
            ck(g::end_capture(s, &gr));
            ck(g::graph_instantiate(&gx, gr));
            if (!cap_ok) { std::printf("FAIL q4_qsa_attend_gated graph capture returned false\n"); ++bad; }

            for (int rep = 0; rep < 2; ++rep) {
                auto q = values(size_t(n_head) * size_t(dim), 0.35f + 0.1f * rep);
                auto qg = values(size_t(n_head) * size_t(2 * dim), 0.6f + 0.15f * rep);
                dq.put(q.data(), q.size() * 4);
                dqg.put(qg.data(), qg.size() * 4);
                ck(g::graph_launch(gx, s));
                p::q4_qsa_attend(dq.as(), nullptr, nullptr, kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                 dout_ref.as(), dpart.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, s);
                p::q4_mul_sigmoid_q8_1(dout_ref.as(), dqg.as(), dq8_r.ptr, dim, n_head, rows, s);
                ck(g::stream_synchronize(s));
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "q4_qsa_attend_gated graph rep=%d", rep);
                bad += compare_q8_bytes(dq8_g, dq8_r, q8_b, lbl);
            }
            ck(g::graph_exec_destroy(gx));
            ck(g::graph_destroy(gr));
        }

        unsetenv("STRATA_METAL_QSA_MPP");
        p::set_qsa_merge_gate_q8_for_test(-1);
    }

    g::metal::set_optimize(prev_opt);
    return bad;
}

int test_multi_seq_qsa_and_ro_gdn(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);

    auto make_buf = [](const auto& vec) {
        auto b = std::make_unique<Buffer>(vec.size() * sizeof(vec[0]));
        b->put(vec.data(), vec.size() * sizeof(vec[0]));
        return b;
    };

    // 1) q4_idx_store_pool_seqs: 3 sequences with m = {1, 5, 3} rows spanning block boundaries
    {
        const int idx_dim = 128, idx_block = 4, n_rot = 64, sections = 24;
        const float theta_scale = std::pow(10000000.0f, -2.0f / float(n_rot));
        const float eps = 1e-6f;
        constexpr int kRing = 128;
        const int seq_pos0[3] = {15, 22, 31};
        const int seq_m[3] = {1, 5, 3};
        const int total_rows = 9;
        const int max_b = 12;

        auto kraw = values(total_rows * idx_dim, 0.5f);
        auto wn = values(idx_dim, 0.2f);
        for (auto& v : wn) v += 1.0f;

        std::vector<long long> h_at(total_rows * 2);
        std::vector<std::unique_ptr<Buffer>> rings_ref, rings_got, pools_ref, pools_got;
        for (int si = 0; si < 3; ++si) {
            auto rinit = values(kRing * idx_dim, 0.4f + 0.1f * si);
            auto pinit = std::vector<float>(max_b * idx_dim, 0.0f);
            rings_ref.push_back(make_buf(rinit));
            rings_got.push_back(make_buf(rinit));
            pools_ref.push_back(make_buf(pinit));
            pools_got.push_back(make_buf(pinit));
        }
        Buffer dkraw(kraw), dwn(wn);
        p::Q4IdxSeqs iseq{};
        int row = 0;
        for (int si = 0; si < 3; ++si) {
            for (int j = 0; j < seq_m[si]; ++j) {
                h_at[2 * row] = seq_pos0[si] + j;
                h_at[2 * row + 1] = seq_pos0[si] + j;
                iseq.raw_ring[row] = rings_got[si]->as();
                iseq.pool[row] = pools_got[si]->as();
                ++row;
            }
        }
        auto dat = make_buf(h_at);
        p::q4_idx_store_pool_seqs(dkraw.as(), dwn.as(), iseq, dat->as<long long>(),
                                  idx_dim, idx_block, n_rot, theta_scale, sections, total_rows, eps, s);
        row = 0;
        for (int si = 0; si < 3; ++si) {
            p::q4_idx_store_pool(dkraw.as() + size_t(row) * idx_dim, dwn.as(),
                                 rings_ref[si]->as(), pools_ref[si]->as(),
                                 idx_dim, idx_block, n_rot, theta_scale, sections,
                                 seq_pos0[si], seq_pos0[si], seq_m[si], eps, s);
            row += seq_m[si];
        }
        ck(g::stream_synchronize(s));
        for (int si = 0; si < 3; ++si) {
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "q4_idx_store_pool_seqs pool[%d]", si);
            bad += compare(pools_got[si]->read(max_b * idx_dim), pools_ref[si]->read(max_b * idx_dim), lbl, 1e-6f);
            std::snprintf(lbl, sizeof(lbl), "q4_idx_store_pool_seqs ring[%d]", si);
            bad += compare(rings_got[si]->read(kRing * idx_dim), rings_ref[si]->read(kRing * idx_dim), lbl, 0.0f);
        }
    }

    // 2) q4_qsa_score_seqs_metal + q4_qsa_topk_seqs_metal + q4_attend_seqs_256_qsa_metal (FP16 + Q8_0, mixed dense+sparse)
    for (int is_q8 : {0, 1}) {
        const int dim = 256, n_head = 16, n_kv = 2, idx_heads = 4, idx_dim = 128, idx_block = 4;
        const int top_blocks = 512;
        const int sel_cap = top_blocks * idx_block + idx_block - 1;
        const float scale = 1.0f / std::sqrt(float(dim));
        // Seq 0: dense (pos 600..601, nv=150 <= 512), Seq 1: sparse (pos 2600..2603, nv=650 > 512), Seq 2: sparse (pos 2400)
        const int seq_pos0[3] = {600, 2600, 2400};
        const int seq_m[3] = {2, 4, 1};
        const int rows = 7;
        const int max_kv_len = 2610;
        const int max_blocks = max_kv_len / idx_block;

        auto iq = values(size_t(rows) * idx_heads * idx_dim, 0.4f);
        auto q = values(size_t(rows) * n_head * dim, 0.35f);
        auto qg = values(size_t(rows) * n_head * (2 * dim), 0.5f);
        std::vector<long long> h_at(size_t(rows) * 2);

        std::vector<std::unique_ptr<Buffer>> pools, kf16, vf16, kq8c, kq8s, vq8c, vq8s;
        for (int si = 0; si < 3; ++si) {
            const int nb = (seq_pos0[si] + seq_m[si]) / idx_block + 2;
            pools.push_back(make_buf(values(size_t(nb) * idx_dim, 0.45f + 0.05f * si)));
            const int kv_len = seq_pos0[si] + seq_m[si] + 4;
            if (!is_q8) {
                auto kf = values(size_t(kv_len) * n_kv * dim, 0.3f + 0.05f * si);
                auto vf = values(size_t(kv_len) * n_kv * dim, 0.3f + 0.07f * si);
                std::vector<uint16_t> kh(kf.size()), vh(vf.size());
                for (size_t i = 0; i < kf.size(); ++i) { kh[i] = ggml_fp32_to_fp16(kf[i]); vh[i] = ggml_fp32_to_fp16(vf[i]); }
                kf16.push_back(make_buf(kh));
                vf16.push_back(make_buf(vh));
            } else {
                const size_t n_el = size_t(kv_len) * n_kv * dim;
                std::vector<int8_t> kc(n_el), vc(n_el);
                std::vector<uint16_t> ks(n_el / 32), vs(n_el / 32);
                for (size_t i = 0; i < n_el; ++i) {
                    kc[i] = int8_t(((int(i * 17 + si * 31) % 201) - 100));
                    vc[i] = int8_t(((int(i * 23 + si * 13) % 201) - 100));
                }
                for (size_t i = 0; i < n_el / 32; ++i) {
                    ks[i] = ggml_fp32_to_fp16(0.004f + 0.001f * float((i + si) % 5));
                    vs[i] = ggml_fp32_to_fp16(0.005f + 0.001f * float((i + si) % 7));
                }
                kq8c.push_back(make_buf(kc)); kq8s.push_back(make_buf(ks));
                vq8c.push_back(make_buf(vc)); vq8s.push_back(make_buf(vs));
            }
        }

        const float* pool_ptrs[32]{};
        p::Q4MetalKvSeqs kv_seqs{};
        kv_seqs.n_rows = rows;
        kv_seqs.is_q8 = is_q8;
        int r = 0;
        for (int si = 0; si < 3; ++si) {
            for (int j = 0; j < seq_m[si]; ++j) {
                h_at[2 * r] = seq_pos0[si] + j;
                h_at[2 * r + 1] = seq_pos0[si] + j;
                pool_ptrs[r] = pools[si]->as();
                if (!is_q8) {
                    kv_seqs.k_data[r] = kf16[si]->ptr;
                    kv_seqs.v_data[r] = vf16[si]->ptr;
                } else {
                    kv_seqs.k_data[r] = kq8c[si]->ptr;
                    kv_seqs.k_scales[r] = kq8s[si]->ptr;
                    kv_seqs.v_data[r] = vq8c[si]->ptr;
                    kv_seqs.v_scales[r] = vq8s[si]->ptr;
                }
                ++r;
            }
        }

        Buffer diq(iq), dq(q), dqg(qg);
        auto dat = make_buf(h_at);
        Buffer dscore(size_t(rows) * max_blocks * 4);
        Buffer dids(size_t(rows) * sel_cap * 4), dcnt(size_t(rows) * 4);
        Buffer dout_got(size_t(rows) * n_head * dim * 4), dout_ref(size_t(rows) * n_head * dim * 4);
        const size_t q8_b = k::native_q8_1_bytes(n_head * dim, rows);
        Buffer dq8_got(q8_b), dq8_ref(q8_b);

        p::q4_qsa_score_seqs_metal(diq.as(), pool_ptrs, dscore.as(), max_blocks, max_blocks,
                                   idx_heads, idx_dim, idx_block, dat->as<long long>(), rows, s);
        p::q4_qsa_topk_seqs_metal(dscore.as(), max_blocks, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                  top_blocks, idx_block, dat->as<long long>(), rows, s);
        bool ok_att = p::q4_attend_seqs_256_qsa_metal(dq.as(), kv_seqs, dids.as<int32_t>(), sel_cap,
                                                      dcnt.as<int32_t>(), sel_cap, dout_got.as(), nullptr, nullptr,
                                                      n_head, n_kv, scale, s);
        bool ok_att_q8 = p::q4_attend_seqs_256_qsa_metal(dq.as(), kv_seqs, dids.as<int32_t>(), sel_cap,
                                                         dcnt.as<int32_t>(), sel_cap, nullptr, dqg.as(), dq8_got.ptr,
                                                         n_head, n_kv, scale, s);
        if (!ok_att || !ok_att_q8) { std::printf("q4_attend_seqs_256_qsa_metal(%s) returned false!\n", is_q8 ? "q8" : "f16"); ++bad; }

        const size_t part_floats = size_t(4) * n_head * 64 * (dim + 2);
        Buffer dpart(part_floats * 4), dscore_r(size_t(4) * max_blocks * 4);
        Buffer dids_r(size_t(4) * sel_cap * 4), dcnt_r(size_t(4) * 4);
        r = 0;
        for (int si = 0; si < 3; ++si) {
            const int m = seq_m[si];
            const int nb = (seq_pos0[si] + m) / idx_block;
            p::q4_qsa_score(diq.as() + size_t(r) * idx_heads * idx_dim, pools[si]->as(), dscore_r.as(), nb, nb,
                            idx_heads, idx_dim, idx_block, seq_pos0[si], m, s);
            p::q4_qsa_topk(dscore_r.as(), nb, dids_r.as<int32_t>(), sel_cap, dcnt_r.as<int32_t>(),
                           top_blocks, idx_block, seq_pos0[si], m, s);
            p::Kvq8 kq{}, vq{};
            const uint16_t *kp = nullptr, *vp = nullptr;
            if (is_q8) {
                kq = {kq8c[si]->as<int8_t>(), kq8s[si]->as<uint16_t>(), size_t(n_kv * dim)};
                vq = {vq8c[si]->as<int8_t>(), vq8s[si]->as<uint16_t>(), size_t(n_kv * dim)};
            } else {
                kp = kf16[si]->as<uint16_t>();
                vp = vf16[si]->as<uint16_t>();
            }
            p::q4_qsa_attend(dq.as() + size_t(r) * n_head * dim, kp, vp, kq, vq,
                             dids_r.as<int32_t>(), sel_cap, dcnt_r.as<int32_t>(),
                             dout_ref.as() + size_t(r) * n_head * dim, dpart.as(), part_floats,
                             dim, n_head, n_kv, m, scale, 0, s);
            r += m;
        }
        // Fused gate + Q8_1 parity vs unfused q4_mul_sigmoid_q8_1 on the exact same dout_got
        p::q4_mul_sigmoid_q8_1(dout_got.as(), dqg.as(), dq8_ref.ptr, dim, n_head, rows, s);
        ck(g::stream_synchronize(s));
        bad += compare(dout_got.read(size_t(rows) * n_head * dim), dout_ref.read(size_t(rows) * n_head * dim),
                       is_q8 ? "q4_attend_seqs_256_qsa f32 q8" : "q4_attend_seqs_256_qsa f32 f16", 1e-4f);
        bad += compare_q8_bytes(dq8_got, dq8_ref, q8_b,
                                is_q8 ? "q4_attend_seqs_256_qsa fused_q8 q8" : "q4_attend_seqs_256_qsa fused_q8 f16");
    }

    // 3) q4_gdn_decode_fused_seqs_ro + q4_gdn_commit_seqs_all_layers: 3 seqs, m={4,5,2}, keep={2,5,1}, 2 layers
    {
        const int s_dim = 128, v_heads = 4, k_heads = 2, n_layers = 2;
        const int conv_dim = (2 * k_heads + v_heads) * s_dim;
        const int d_inner = v_heads * s_dim;
        const int seq_m[3] = {4, 5, 2};
        const int seq_first[3] = {0, 4, 9};
        const int seq_keep[3] = {2, 5, 1};
        const int total_rows = 11;
        const float eps = 1e-6f;

        const size_t past_f = size_t(conv_dim) * 3;
        const size_t st_f = size_t(v_heads) * s_dim * s_dim;
        const size_t layer_f = past_f + st_f;
        const size_t seq_state_f = size_t(n_layers) * layer_f;

        std::vector<std::unique_ptr<Buffer>> seq_got, seq_ref;
        for (int si = 0; si < 3; ++si) {
            auto init = values(seq_state_f, 0.25f + 0.05f * si);
            seq_got.push_back(make_buf(init));
            seq_ref.push_back(make_buf(init));
        }

        std::vector<std::unique_ptr<Buffer>> ro_raw, ro_qkv, ro_a, ro_b;
        std::vector<p::Q4GdnRoSeqLayer> h_ro_layers(n_layers);
        for (int l = 0; l < n_layers; ++l) {
            ro_raw.push_back(std::make_unique<Buffer>(size_t(total_rows) * conv_dim * 4));
            ro_qkv.push_back(std::make_unique<Buffer>(size_t(total_rows) * conv_dim * 4));
            ro_a.push_back(std::make_unique<Buffer>(size_t(total_rows) * v_heads * 4));
            ro_b.push_back(std::make_unique<Buffer>(size_t(total_rows) * v_heads * 4));
            h_ro_layers[l].past_off = uint64_t(l) * layer_f;
            h_ro_layers[l].state_off = uint64_t(l) * layer_f + past_f;
            h_ro_layers[l].raw_qkv = ro_raw[l]->as();
            h_ro_layers[l].qkv = ro_qkv[l]->as();
            h_ro_layers[l].alpha = ro_a[l]->as();
            h_ro_layers[l].beta = ro_b[l]->as();
        }

        auto qg_h = values(size_t(total_rows) * (conv_dim + d_inner), 0.35f);
        auto ba_h = values(size_t(total_rows) * (2 * v_heads), 0.4f);
        auto cw_h = values(size_t(conv_dim) * 4, 0.2f);
        auto dt_h = values(v_heads, 0.1f);
        auto av_h = values(v_heads, -0.5f);
        for (auto& v : av_h) v = -std::abs(v) - 0.1f;
        auto on_h = values(s_dim, 0.2f);
        for (auto& v : on_h) v += 1.0f;
        Buffer dqg(qg_h), dba(ba_h), dcw(cw_h), ddt(dt_h), dav(av_h), don(on_h);

        Buffer dout_ro(size_t(total_rows) * d_inner * 4), dout_ref(size_t(total_rows) * d_inner * 4);
        Buffer dqkv_tmp(size_t(total_rows) * conv_dim * 4);
        Buffer da_tmp(size_t(total_rows) * v_heads * 4), db_tmp(size_t(total_rows) * v_heads * 4);
        const size_t xq_b = k::native_q8_1_bytes(d_inner, total_rows);
        Buffer dxq_ro(xq_b), dxq_ref(xq_b);

        for (int l = 0; l < n_layers; ++l) {
            p::SeqStates conv{}, delta{};
            conv.n = delta.n = 3;
            for (int si = 0; si < 3; ++si) {
                conv.first[si] = delta.first[si] = seq_first[si];
                conv.rows[si] = delta.rows[si] = seq_m[si];
                conv.state[si] = seq_got[si]->as() + h_ro_layers[l].past_off;
                delta.state[si] = seq_got[si]->as() + h_ro_layers[l].state_off;
            }
            p::q4_gdn_decode_fused_seqs_ro(dqg.as(), dba.as(), dcw.as(), conv,
                                           h_ro_layers[l].raw_qkv, h_ro_layers[l].qkv,
                                           h_ro_layers[l].alpha, h_ro_layers[l].beta,
                                           ddt.as(), dav.as(), delta, don.as(),
                                           dout_ro.as(), dxq_ro.ptr, s_dim, v_heads, k_heads, total_rows, eps, s);
            for (int si = 0; si < 3; ++si) {
                const int f = seq_first[si];
                Buffer tmp_st(seq_ref[si]->read(seq_state_f));
                p::q4_gdn_decode_fused(dqg.as() + size_t(f) * (conv_dim + d_inner),
                                       dba.as() + size_t(f) * (2 * v_heads), dcw.as(),
                                       tmp_st.as() + h_ro_layers[l].past_off,
                                       dqkv_tmp.as(), da_tmp.as(), db_tmp.as(),
                                       ddt.as(), dav.as(), tmp_st.as() + h_ro_layers[l].state_off,
                                       don.as(), dout_ref.as() + size_t(f) * d_inner,
                                       static_cast<uint8_t*>(dxq_ref.ptr) + size_t(f) * k::native_q8_1_bytes(d_inner, 1),
                                       s_dim, v_heads, k_heads, seq_m[si], eps, s);
                p::q4_gdn_decode_fused(dqg.as() + size_t(f) * (conv_dim + d_inner),
                                       dba.as() + size_t(f) * (2 * v_heads), dcw.as(),
                                       seq_ref[si]->as() + h_ro_layers[l].past_off,
                                       dqkv_tmp.as(), da_tmp.as(), db_tmp.as(),
                                       ddt.as(), dav.as(), seq_ref[si]->as() + h_ro_layers[l].state_off,
                                       don.as(), dout_ref.as() + size_t(f) * d_inner, nullptr,
                                       s_dim, v_heads, k_heads, seq_keep[si], eps, s);
            }
            ck(g::stream_synchronize(s));
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "q4_gdn_decode_fused_seqs_ro layer=%d xq", l);
            bad += compare_q8_bytes(dxq_ro, dxq_ref, xq_b, lbl);
        }

        float* seq_ptrs[3] = {seq_got[0]->as(), seq_got[1]->as(), seq_got[2]->as()};
        p::q4_gdn_commit_seqs_all_layers(h_ro_layers.data(), n_layers, seq_ptrs, seq_first, seq_keep, 3,
                                         s_dim, v_heads, k_heads, s);
        ck(g::stream_synchronize(s));
        for (int si = 0; si < 3; ++si) {
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "q4_gdn_commit_seqs_all_layers seq=%d", si);
            bad += compare(seq_got[si]->read(seq_state_f), seq_ref[si]->read(seq_state_f), lbl, 1e-6f);
        }
    }

    g::metal::set_optimize(prev_opt);
    return bad;
}

int test_commit_compact_layer_cache_invalidation(g::Stream s) {
    int bad = 0;

    auto compare_exact_bytes = [](const Buffer& got, const void* ref, size_t nbytes, const char* label) -> int {
        auto gv = got.read<uint8_t>(nbytes);
        const auto* rv = static_cast<const uint8_t*>(ref);
        int mm = 0;
        for (size_t i = 0; i < nbytes; ++i) {
            if (gv[i] != rv[i]) ++mm;
        }
        if (mm > 0) std::printf("FAIL %s: %d byte mismatches out of %zu\n", label, mm, nbytes);
        return mm;
    };

    auto make_kv_codes = [](uint32_t tag, int n_slots, size_t cs) {
        std::vector<int8_t> v(size_t(n_slots) * cs);
        for (int t = 0; t < n_slots; ++t) {
            for (size_t j = 0; j < cs; ++j) {
                const uint32_t h = (tag * 37u + uint32_t(t) * 19u + uint32_t(j) * 5u) % 241u;
                v[size_t(t) * cs + j] = static_cast<int8_t>(int(h) - 120);
            }
        }
        return v;
    };
    auto make_kv_scales = [](uint32_t tag, int n_slots, size_t ss) {
        std::vector<uint16_t> v(size_t(n_slots) * ss);
        for (int t = 0; t < n_slots; ++t) {
            for (size_t j = 0; j < ss; ++j) {
                v[size_t(t) * ss + j] =
                    static_cast<uint16_t>(0x3000u + ((tag * 41u + uint32_t(t) * 17u + uint32_t(j) * 7u) & 0x0FFFu));
            }
        }
        return v;
    };
    auto compact_rows_ref = [](auto& vec, size_t row_elems, int64_t pos0, int n_keep, const p::Q4CommitPath& path) {
        using Elem = typename std::remove_reference_t<decltype(vec)>::value_type;
        for (int step = 1; step < n_keep; ++step) {
            const int src = int(path.idx[step]);
            if (src == step) continue;
            std::memcpy(vec.data() + size_t(pos0 + step) * row_elems,
                        vec.data() + size_t(pos0 + src) * row_elems,
                        row_elems * sizeof(Elem));
        }
    };

    // 1) q4_kv_compact_all_layers: stale-cache + async back-to-back safety + >64-layer growth + capture safety.
    {
        const int n_kv = 2, head_dim = 64, n_slots = 12, n_keep = 3;
        const size_t q8_rs = 128, ss = q8_rs >> 5;
        const int64_t pos0 = 4;
        p::Q4CommitPath path{};
        path.idx[0] = 0;
        path.idx[1] = 2;
        path.idx[2] = 4;

        struct KvLayerBufs {
            std::vector<int8_t> kc_init, vc_init;
            std::vector<uint16_t> ks_init, vs_init;
            Buffer kc, vc, ks, vs;
            KvLayerBufs(std::vector<int8_t> kci, std::vector<int8_t> vci,
                        std::vector<uint16_t> ksi, std::vector<uint16_t> vsi)
                : kc_init(std::move(kci)), vc_init(std::move(vci)),
                  ks_init(std::move(ksi)), vs_init(std::move(vsi)),
                  kc(kc_init.size()), vc(vc_init.size()),
                  ks(ks_init.size() * sizeof(uint16_t)), vs(vs_init.size() * sizeof(uint16_t)) {
                kc.put(kc_init.data(), kc_init.size());
                vc.put(vc_init.data(), vc_init.size());
                ks.put(ks_init.data(), ks_init.size() * sizeof(uint16_t));
                vs.put(vs_init.data(), vs_init.size() * sizeof(uint16_t));
            }
            void reset() {
                kc.put(kc_init.data(), kc_init.size());
                vc.put(vc_init.data(), vc_init.size());
                ks.put(ks_init.data(), ks_init.size() * sizeof(uint16_t));
                vs.put(vs_init.data(), vs_init.size() * sizeof(uint16_t));
            }
            p::Q4KvCompactLayer desc() const {
                return p::Q4KvCompactLayer{kc.ptr, vc.ptr, ks.ptr, vs.ptr, nullptr, nullptr};
            }
        };

        // 1a) Back-to-back async calls reusing exact d_layers and hl[0].k_primary while replacing all other pointers.
        KvLayerBufs a0(make_kv_codes(1, n_slots, q8_rs), make_kv_codes(2, n_slots, q8_rs),
                       make_kv_scales(3, n_slots, ss), make_kv_scales(4, n_slots, ss));
        KvLayerBufs a1(make_kv_codes(5, n_slots, q8_rs), make_kv_codes(6, n_slots, q8_rs),
                       make_kv_scales(7, n_slots, ss), make_kv_scales(8, n_slots, ss));
        KvLayerBufs b0(make_kv_codes(9, n_slots, q8_rs), make_kv_codes(10, n_slots, q8_rs),
                       make_kv_scales(11, n_slots, ss), make_kv_scales(12, n_slots, ss));
        KvLayerBufs b1(make_kv_codes(13, n_slots, q8_rs), make_kv_codes(14, n_slots, q8_rs),
                       make_kv_scales(15, n_slots, ss), make_kv_scales(16, n_slots, ss));

        Buffer d_layers(2 * sizeof(p::Q4KvCompactLayer));
        p::Q4KvCompactLayer hl_a[2] = {a0.desc(), a1.desc()};
        p::Q4KvCompactLayer hl_b[2] = {
            p::Q4KvCompactLayer{a0.kc.ptr, b0.vc.ptr, b0.ks.ptr, b0.vs.ptr, nullptr, nullptr},
            b1.desc()
        };
        std::memcpy(g::host_view(d_layers.ptr), hl_a, sizeof(hl_a));

        // Call #1 on (A0, A1)
        p::q4_kv_compact_all_layers(d_layers.as<p::Q4KvCompactLayer>(), 2, 1, n_kv, head_dim, q8_rs, pos0, n_keep, path, s);
        // No sync! Immediately overwrite d_layers in-place keeping d_layers and hl[0].k_primary identical.
        std::memcpy(g::host_view(d_layers.ptr), hl_b, sizeof(hl_b));
        // Call #2 on ({A0.kc, B0.vc/ks/vs}, B1)
        p::q4_kv_compact_all_layers(d_layers.as<p::Q4KvCompactLayer>(), 2, 1, n_kv, head_dim, q8_rs, pos0, n_keep, path, s);
        ck(g::stream_synchronize(s));

        auto ref_a0_kc = a0.kc_init;
        compact_rows_ref(ref_a0_kc, q8_rs, pos0, n_keep, path);
        compact_rows_ref(ref_a0_kc, q8_rs, pos0, n_keep, path);  // shared across Call #1 and Call #2
        auto ref_a0_vc = a0.vc_init; compact_rows_ref(ref_a0_vc, q8_rs, pos0, n_keep, path);
        auto ref_a0_ks = a0.ks_init; compact_rows_ref(ref_a0_ks, ss, pos0, n_keep, path);
        auto ref_a0_vs = a0.vs_init; compact_rows_ref(ref_a0_vs, ss, pos0, n_keep, path);

        auto ref_a1_kc = a1.kc_init; compact_rows_ref(ref_a1_kc, q8_rs, pos0, n_keep, path);
        auto ref_a1_vc = a1.vc_init; compact_rows_ref(ref_a1_vc, q8_rs, pos0, n_keep, path);
        auto ref_a1_ks = a1.ks_init; compact_rows_ref(ref_a1_ks, ss, pos0, n_keep, path);
        auto ref_a1_vs = a1.vs_init; compact_rows_ref(ref_a1_vs, ss, pos0, n_keep, path);

        auto ref_b0_vc = b0.vc_init; compact_rows_ref(ref_b0_vc, q8_rs, pos0, n_keep, path);
        auto ref_b0_ks = b0.ks_init; compact_rows_ref(ref_b0_ks, ss, pos0, n_keep, path);
        auto ref_b0_vs = b0.vs_init; compact_rows_ref(ref_b0_vs, ss, pos0, n_keep, path);

        auto ref_b1_kc = b1.kc_init; compact_rows_ref(ref_b1_kc, q8_rs, pos0, n_keep, path);
        auto ref_b1_vc = b1.vc_init; compact_rows_ref(ref_b1_vc, q8_rs, pos0, n_keep, path);
        auto ref_b1_ks = b1.ks_init; compact_rows_ref(ref_b1_ks, ss, pos0, n_keep, path);
        auto ref_b1_vs = b1.vs_init; compact_rows_ref(ref_b1_vs, ss, pos0, n_keep, path);

        int kv_bad = 0;
        kv_bad += compare_exact_bytes(a0.kc, ref_a0_kc.data(), ref_a0_kc.size(), "kv_compact stale A0.kc");
        kv_bad += compare_exact_bytes(a0.vc, ref_a0_vc.data(), ref_a0_vc.size(), "kv_compact stale A0.vc");
        kv_bad += compare_exact_bytes(a0.ks, ref_a0_ks.data(), ref_a0_ks.size() * 2, "kv_compact stale A0.ks");
        kv_bad += compare_exact_bytes(a0.vs, ref_a0_vs.data(), ref_a0_vs.size() * 2, "kv_compact stale A0.vs");
        kv_bad += compare_exact_bytes(a1.kc, ref_a1_kc.data(), ref_a1_kc.size(), "kv_compact stale A1.kc");
        kv_bad += compare_exact_bytes(a1.vc, ref_a1_vc.data(), ref_a1_vc.size(), "kv_compact stale A1.vc");
        kv_bad += compare_exact_bytes(a1.ks, ref_a1_ks.data(), ref_a1_ks.size() * 2, "kv_compact stale A1.ks");
        kv_bad += compare_exact_bytes(a1.vs, ref_a1_vs.data(), ref_a1_vs.size() * 2, "kv_compact stale A1.vs");
        kv_bad += compare_exact_bytes(b0.vc, ref_b0_vc.data(), ref_b0_vc.size(), "kv_compact stale B0.vc");
        kv_bad += compare_exact_bytes(b0.ks, ref_b0_ks.data(), ref_b0_ks.size() * 2, "kv_compact stale B0.ks");
        kv_bad += compare_exact_bytes(b0.vs, ref_b0_vs.data(), ref_b0_vs.size() * 2, "kv_compact stale B0.vs");
        kv_bad += compare_exact_bytes(b1.kc, ref_b1_kc.data(), ref_b1_kc.size(), "kv_compact stale B1.kc");
        kv_bad += compare_exact_bytes(b1.vc, ref_b1_vc.data(), ref_b1_vc.size(), "kv_compact stale B1.vc");
        kv_bad += compare_exact_bytes(b1.ks, ref_b1_ks.data(), ref_b1_ks.size() * 2, "kv_compact stale B1.ks");
        kv_bad += compare_exact_bytes(b1.vs, ref_b1_vs.data(), ref_b1_vs.size() * 2, "kv_compact stale B1.vs");
        std::printf("q4_kv_compact_all_layers stale-cache & async: %d byte mismatches\n", kv_bad);
        bad += kv_bad;

        // 1b) Call #3: grow n_layers = 65 (> initial 64-entry cap) and verify layer 0 and layer 64 (and all layers).
        {
            const int n65 = 65;
            const size_t code_layer_b = size_t(n_slots) * q8_rs;
            const size_t scale_layer_n = size_t(n_slots) * ss;
            std::vector<int8_t> h_kc(size_t(n65) * code_layer_b), h_vc(size_t(n65) * code_layer_b);
            std::vector<uint16_t> h_ks(size_t(n65) * scale_layer_n), h_vs(size_t(n65) * scale_layer_n);
            for (int l = 0; l < n65; ++l) {
                auto lc = make_kv_codes(uint32_t(20 + l * 2), n_slots, q8_rs);
                auto lvc = make_kv_codes(uint32_t(21 + l * 2), n_slots, q8_rs);
                auto ls = make_kv_scales(uint32_t(20 + l * 2), n_slots, ss);
                auto lvs = make_kv_scales(uint32_t(21 + l * 2), n_slots, ss);
                std::memcpy(h_kc.data() + size_t(l) * code_layer_b, lc.data(), code_layer_b);
                std::memcpy(h_vc.data() + size_t(l) * code_layer_b, lvc.data(), code_layer_b);
                std::memcpy(h_ks.data() + size_t(l) * scale_layer_n, ls.data(), scale_layer_n * sizeof(uint16_t));
                std::memcpy(h_vs.data() + size_t(l) * scale_layer_n, lvs.data(), scale_layer_n * sizeof(uint16_t));
            }
            Buffer d_kc(h_kc.size()), d_vc(h_vc.size());
            Buffer d_ks(h_ks.size() * sizeof(uint16_t)), d_vs(h_vs.size() * sizeof(uint16_t));
            d_kc.put(h_kc.data(), h_kc.size());
            d_vc.put(h_vc.data(), h_vc.size());
            d_ks.put(h_ks.data(), h_ks.size() * sizeof(uint16_t));
            d_vs.put(h_vs.data(), h_vs.size() * sizeof(uint16_t));

            Buffer d_layers65(size_t(n65) * sizeof(p::Q4KvCompactLayer));
            std::vector<p::Q4KvCompactLayer> hl65(static_cast<size_t>(n65));
            for (int l = 0; l < n65; ++l) {
                hl65[size_t(l)] = p::Q4KvCompactLayer{
                    static_cast<uint8_t*>(d_kc.ptr) + size_t(l) * code_layer_b,
                    static_cast<uint8_t*>(d_vc.ptr) + size_t(l) * code_layer_b,
                    static_cast<uint16_t*>(d_ks.ptr) + size_t(l) * scale_layer_n,
                    static_cast<uint16_t*>(d_vs.ptr) + size_t(l) * scale_layer_n,
                    nullptr, nullptr
                };
            }
            std::memcpy(g::host_view(d_layers65.ptr), hl65.data(), size_t(n65) * sizeof(p::Q4KvCompactLayer));
            p::q4_kv_compact_all_layers(d_layers65.as<p::Q4KvCompactLayer>(), n65, 1, n_kv, head_dim, q8_rs, pos0, n_keep, path, s);
            ck(g::stream_synchronize(s));

            for (int l = 0; l < n65; ++l) {
                std::vector<int8_t> lc(h_kc.begin() + ptrdiff_t(size_t(l) * code_layer_b),
                                       h_kc.begin() + ptrdiff_t(size_t(l + 1) * code_layer_b));
                std::vector<int8_t> lvc(h_vc.begin() + ptrdiff_t(size_t(l) * code_layer_b),
                                        h_vc.begin() + ptrdiff_t(size_t(l + 1) * code_layer_b));
                std::vector<uint16_t> ls(h_ks.begin() + ptrdiff_t(size_t(l) * scale_layer_n),
                                         h_ks.begin() + ptrdiff_t(size_t(l + 1) * scale_layer_n));
                std::vector<uint16_t> lvs(h_vs.begin() + ptrdiff_t(size_t(l) * scale_layer_n),
                                          h_vs.begin() + ptrdiff_t(size_t(l + 1) * scale_layer_n));
                compact_rows_ref(lc, q8_rs, pos0, n_keep, path);
                compact_rows_ref(lvc, q8_rs, pos0, n_keep, path);
                compact_rows_ref(ls, ss, pos0, n_keep, path);
                compact_rows_ref(lvs, ss, pos0, n_keep, path);
                std::memcpy(h_kc.data() + size_t(l) * code_layer_b, lc.data(), code_layer_b);
                std::memcpy(h_vc.data() + size_t(l) * code_layer_b, lvc.data(), code_layer_b);
                std::memcpy(h_ks.data() + size_t(l) * scale_layer_n, ls.data(), scale_layer_n * sizeof(uint16_t));
                std::memcpy(h_vs.data() + size_t(l) * scale_layer_n, lvs.data(), scale_layer_n * sizeof(uint16_t));
            }
            int g_bad = 0;
            g_bad += compare_exact_bytes(d_kc, h_kc.data(), h_kc.size(), "kv_compact grow65 kc");
            g_bad += compare_exact_bytes(d_vc, h_vc.data(), h_vc.size(), "kv_compact grow65 vc");
            g_bad += compare_exact_bytes(d_ks, h_ks.data(), h_ks.size() * 2, "kv_compact grow65 ks");
            g_bad += compare_exact_bytes(d_vs, h_vs.data(), h_vs.size() * 2, "kv_compact grow65 vs");
            std::printf("q4_kv_compact_all_layers grow n_layers=65: %d byte mismatches\n", g_bad);
            bad += g_bad;
        }

        // 1c) Stream capture with cache-hit pinning, >=4 dispatches (ICB compilation path), stale-in-capture, and replay.
        {
            KvLayerBufs c1(make_kv_codes(201, n_slots, q8_rs), make_kv_codes(202, n_slots, q8_rs),
                           make_kv_scales(203, n_slots, ss), make_kv_scales(204, n_slots, ss));
            KvLayerBufs c2(make_kv_codes(205, n_slots, q8_rs), make_kv_codes(206, n_slots, q8_rs),
                           make_kv_scales(207, n_slots, ss), make_kv_scales(208, n_slots, ss));
            KvLayerBufs c3(make_kv_codes(209, n_slots, q8_rs), make_kv_codes(210, n_slots, q8_rs),
                           make_kv_scales(211, n_slots, ss), make_kv_scales(212, n_slots, ss));
            KvLayerBufs c4(make_kv_codes(213, n_slots, q8_rs), make_kv_codes(214, n_slots, q8_rs),
                           make_kv_scales(215, n_slots, ss), make_kv_scales(216, n_slots, ss));
            KvLayerBufs c5(make_kv_codes(217, n_slots, q8_rs), make_kv_codes(218, n_slots, q8_rs),
                           make_kv_scales(219, n_slots, ss), make_kv_scales(220, n_slots, ss));
            KvLayerBufs c6(make_kv_codes(221, n_slots, q8_rs), make_kv_codes(222, n_slots, q8_rs),
                           make_kv_scales(223, n_slots, ss), make_kv_scales(224, n_slots, ss));
            KvLayerBufs c7(make_kv_codes(225, n_slots, q8_rs), make_kv_codes(226, n_slots, q8_rs),
                           make_kv_scales(227, n_slots, ss), make_kv_scales(228, n_slots, ss));
            Buffer d_cap(sizeof(p::Q4KvCompactLayer));
            p::Q4KvCompactLayer d1 = c1.desc(), d2 = c2.desc(), d3 = c3.desc(), d4 = c4.desc();
            p::Q4KvCompactLayer d5 = c5.desc(), d6 = c6.desc(), d7 = c7.desc();

            // Prime C1 non-capturing so the first captured call is a cache hit, then reset C1 before capture.
            std::memcpy(g::host_view(d_cap.ptr), &d1, sizeof(d1));
            p::q4_kv_compact_all_layers(d_cap.as<p::Q4KvCompactLayer>(), 1, 1, n_kv, head_dim, q8_rs, pos0, n_keep, path, s);
            ck(g::stream_synchronize(s));
            c1.reset();

            // 4 dispatches inside capture -> triggers Metal ICB compilation (last_bal_disp >= 4):
            // C1 (cache hit -> pins pre-capture table), C2/C3/C4 (in-capture misses -> retire & allocate fresh).
            g::Graph gr = nullptr;
            g::GraphExec gx = nullptr;
            ck(g::begin_capture(s));
            p::q4_kv_compact_all_layers(d_cap.as<p::Q4KvCompactLayer>(), 1, 1, n_kv, head_dim, q8_rs, pos0, n_keep, path, s);
            std::memcpy(g::host_view(d_cap.ptr), &d2, sizeof(d2));
            p::q4_kv_compact_all_layers(d_cap.as<p::Q4KvCompactLayer>(), 1, 1, n_kv, head_dim, q8_rs, pos0, n_keep, path, s);
            std::memcpy(g::host_view(d_cap.ptr), &d3, sizeof(d3));
            p::q4_kv_compact_all_layers(d_cap.as<p::Q4KvCompactLayer>(), 1, 1, n_kv, head_dim, q8_rs, pos0, n_keep, path, s);
            std::memcpy(g::host_view(d_cap.ptr), &d4, sizeof(d4));
            p::q4_kv_compact_all_layers(d_cap.as<p::Q4KvCompactLayer>(), 1, 1, n_kv, head_dim, q8_rs, pos0, n_keep, path, s);
            ck(g::end_capture(s, &gr));
            ck(g::graph_instantiate(&gx, gr));

            // Non-capturing stale refresh before launching the captured ICB graph must not clobber captured tables.
            std::memcpy(g::host_view(d_cap.ptr), &d5, sizeof(d5));
            p::q4_kv_compact_all_layers(d_cap.as<p::Q4KvCompactLayer>(), 1, 1, n_kv, head_dim, q8_rs, pos0, n_keep, path, s);
            ck(g::graph_launch(gx, s));
            ck(g::stream_synchronize(s));
            ck(g::graph_exec_destroy(gx));
            ck(g::graph_destroy(gr));

            // Pure capture-hit pinning check: prime C6 non-capturing, capture only a cache hit on C6, then
            // force a non-capturing miss (C7) before replay to prove hit-side pinning blocks in-place overwrite.
            std::memcpy(g::host_view(d_cap.ptr), &d6, sizeof(d6));
            p::q4_kv_compact_all_layers(d_cap.as<p::Q4KvCompactLayer>(), 1, 1, n_kv, head_dim, q8_rs, pos0, n_keep, path, s);
            ck(g::stream_synchronize(s));
            c6.reset();
            g::Graph gr_hit = nullptr;
            g::GraphExec gx_hit = nullptr;
            ck(g::begin_capture(s));
            p::q4_kv_compact_all_layers(d_cap.as<p::Q4KvCompactLayer>(), 1, 1, n_kv, head_dim, q8_rs, pos0, n_keep, path, s);
            ck(g::end_capture(s, &gr_hit));
            ck(g::graph_instantiate(&gx_hit, gr_hit));
            std::memcpy(g::host_view(d_cap.ptr), &d7, sizeof(d7));
            p::q4_kv_compact_all_layers(d_cap.as<p::Q4KvCompactLayer>(), 1, 1, n_kv, head_dim, q8_rs, pos0, n_keep, path, s);
            ck(g::graph_launch(gx_hit, s));
            ck(g::stream_synchronize(s));
            ck(g::graph_exec_destroy(gx_hit));
            ck(g::graph_destroy(gr_hit));

            auto check_kv_once = [&](const KvLayerBufs& buf, const char* tag) {
                auto rkc = buf.kc_init; compact_rows_ref(rkc, q8_rs, pos0, n_keep, path);
                auto rvc = buf.vc_init; compact_rows_ref(rvc, q8_rs, pos0, n_keep, path);
                auto rks = buf.ks_init; compact_rows_ref(rks, ss, pos0, n_keep, path);
                auto rvs = buf.vs_init; compact_rows_ref(rvs, ss, pos0, n_keep, path);
                int m = 0;
                m += compare_exact_bytes(buf.kc, rkc.data(), rkc.size(), tag);
                m += compare_exact_bytes(buf.vc, rvc.data(), rvc.size(), tag);
                m += compare_exact_bytes(buf.ks, rks.data(), rks.size() * 2, tag);
                m += compare_exact_bytes(buf.vs, rvs.data(), rvs.size() * 2, tag);
                return m;
            };
            int cap_bad = 0;
            cap_bad += check_kv_once(c1, "kv_compact capture C1");
            cap_bad += check_kv_once(c2, "kv_compact capture C2");
            cap_bad += check_kv_once(c3, "kv_compact capture C3");
            cap_bad += check_kv_once(c4, "kv_compact capture C4");
            cap_bad += check_kv_once(c5, "kv_compact capture C5");
            cap_bad += check_kv_once(c6, "kv_compact capture-hit C6");
            cap_bad += check_kv_once(c7, "kv_compact capture-hit C7");
            std::printf("q4_kv_compact_all_layers capture+ICB+replay: %d byte mismatches\n", cap_bad);
            bad += cap_bad;
        }
    }

    // 2) q4_gdn_commit_all_layers: stale-cache + async back-to-back safety + >64-layer growth + capture safety.
    {
        auto gdn_commit_ref = [](std::vector<float>& past, std::vector<float>& state,
                                 const std::vector<float>& raw_qkv, const std::vector<float>& qkv,
                                 const std::vector<float>& alpha, const std::vector<float>& beta,
                                 int s_dim, int v_heads, int k_heads, int n_keep, const p::Q4CommitPath& path) {
            const int conv_heads = 2 * k_heads + v_heads;
            const int conv_dim = conv_heads * s_dim;
            for (int c = 0; c < conv_dim; ++c) {
                float s0 = past[size_t(c) * 3 + 0];
                float s1 = past[size_t(c) * 3 + 1];
                float s2 = past[size_t(c) * 3 + 2];
                for (int step = 0; step < n_keep; ++step) {
                    const int row = int(path.idx[step]);
                    const float v = raw_qkv[size_t(row) * size_t(conv_dim) + size_t(c)];
                    s0 = s1;
                    s1 = s2;
                    s2 = v;
                }
                past[size_t(c) * 3 + 0] = s0;
                past[size_t(c) * 3 + 1] = s1;
                past[size_t(c) * 3 + 2] = s2;
            }
            const size_t keys = size_t(s_dim) * size_t(k_heads);
            const size_t row_n = size_t(conv_dim);
            for (int h = 0; h < v_heads; ++h) {
                const int hk = h % k_heads;
                for (int j = 0; j < s_dim; ++j) {
                    float* col = state.data() + (size_t(h) * size_t(s_dim) + size_t(j)) * size_t(s_dim);
                    for (int step = 0; step < n_keep; ++step) {
                        const int row = int(path.idx[step]);
                        const float* x = qkv.data() + size_t(row) * row_n;
                        const float* ka = x + keys + size_t(hk) * size_t(s_dim);
                        const float va = x[2 * keys + size_t(h) * size_t(s_dim) + size_t(j)];
                        const float da = alpha[size_t(row) * size_t(v_heads) + size_t(h)];
                        const float sa = beta[size_t(row) * size_t(v_heads) + size_t(h)];
                        double sk = 0.0;
                        for (int i = 0; i < s_dim; ++i) sk += double(da * col[i]) * double(ka[i]);
                        const float delta = (va - float(sk)) * sa;
                        for (int i = 0; i < s_dim; ++i) col[i] = da * col[i] + ka[i] * delta;
                    }
                }
            }
        };

        auto make_floats = [](size_t n, float scale, float phase, float bias = 0.0f) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = bias + scale * std::sin(float(i) * 0.29f + phase);
            return v;
        };

        struct GdnLayerBufs {
            std::vector<float> past_init, state_init, raw_init, qkv_init, alpha_init, beta_init;
            Buffer past, state, raw_qkv, qkv, alpha, beta;
            GdnLayerBufs(int s_dim, int v_heads, int k_heads, int max_rows, float phase,
                         const decltype(make_floats)& mk)
                : past_init(mk(size_t(2 * k_heads + v_heads) * size_t(s_dim) * 3u, 0.5f, phase + 0.1f, 0.0f)),
                  state_init(mk(size_t(v_heads) * size_t(s_dim) * size_t(s_dim), 0.2f, phase + 0.7f, 0.0f)),
                  raw_init(mk(size_t(max_rows) * size_t(2 * k_heads + v_heads) * size_t(s_dim), 0.8f, phase + 1.3f, 0.0f)),
                  qkv_init(mk(size_t(max_rows) * size_t(2 * k_heads + v_heads) * size_t(s_dim), 0.08f, phase + 2.1f, 0.0f)),
                  alpha_init(mk(size_t(max_rows) * size_t(v_heads), 0.12f, phase + 3.0f, 0.78f)),
                  beta_init(mk(size_t(max_rows) * size_t(v_heads), 0.12f, phase + 4.0f, 0.30f)),
                  past(past_init), state(state_init), raw_qkv(raw_init),
                  qkv(qkv_init), alpha(alpha_init), beta(beta_init) {}
            void reset_live() {
                past.put(past_init.data(), past_init.size() * sizeof(float));
                state.put(state_init.data(), state_init.size() * sizeof(float));
            }
            p::Q4GdnRoLayer desc() const {
                return p::Q4GdnRoLayer{past.as(), state.as(), raw_qkv.as(), qkv.as(), alpha.as(), beta.as()};
            }
        };

        // 2a) Back-to-back async calls reusing exact d_layers, h_layers[0].past, h_layers[0].raw_qkv.
        {
            const int s_dim = 128, v_heads = 2, k_heads = 2, n_keep = 2, max_rows = 4;
            p::Q4CommitPath path{};
            path.idx[0] = 0;
            path.idx[1] = 2;

            GdnLayerBufs ga0(s_dim, v_heads, k_heads, max_rows, 0.5f, make_floats);
            GdnLayerBufs ga1(s_dim, v_heads, k_heads, max_rows, 2.3f, make_floats);
            GdnLayerBufs gb0(s_dim, v_heads, k_heads, max_rows, 5.1f, make_floats);
            GdnLayerBufs gb1(s_dim, v_heads, k_heads, max_rows, 7.9f, make_floats);

            Buffer d_layers(2 * sizeof(p::Q4GdnRoLayer));
            p::Q4GdnRoLayer hl_a[2] = {ga0.desc(), ga1.desc()};
            p::Q4GdnRoLayer hl_b[2] = {
                p::Q4GdnRoLayer{ga0.past.as(), gb0.state.as(), ga0.raw_qkv.as(),
                                gb0.qkv.as(), gb0.alpha.as(), gb0.beta.as()},
                gb1.desc()
            };
            std::memcpy(g::host_view(d_layers.ptr), hl_a, sizeof(hl_a));

            // Call #1 on (G_A0, G_A1)
            p::q4_gdn_commit_all_layers(d_layers.as<p::Q4GdnRoLayer>(), 2, s_dim, v_heads, k_heads, n_keep, &path, s);
            // No sync! Immediately overwrite d_layers keeping d_layers, h_layers[0].past, h_layers[0].raw_qkv identical.
            std::memcpy(g::host_view(d_layers.ptr), hl_b, sizeof(hl_b));
            // Call #2 on ({G_A0.past/raw_qkv, G_B0.state/qkv/alpha/beta}, G_B1)
            p::q4_gdn_commit_all_layers(d_layers.as<p::Q4GdnRoLayer>(), 2, s_dim, v_heads, k_heads, n_keep, &path, s);
            ck(g::stream_synchronize(s));

            auto ref_ga0_past = ga0.past_init, ref_ga0_state = ga0.state_init;
            gdn_commit_ref(ref_ga0_past, ref_ga0_state, ga0.raw_init, ga0.qkv_init, ga0.alpha_init, ga0.beta_init,
                           s_dim, v_heads, k_heads, n_keep, path);
            // Call #2 updated ga0.past a second time (with ga0.raw_qkv) and updated gb0.state (with gb0.qkv/alpha/beta).
            auto ref_gb0_state = gb0.state_init;
            gdn_commit_ref(ref_ga0_past, ref_gb0_state, ga0.raw_init, gb0.qkv_init, gb0.alpha_init, gb0.beta_init,
                           s_dim, v_heads, k_heads, n_keep, path);

            auto ref_ga1_past = ga1.past_init, ref_ga1_state = ga1.state_init;
            gdn_commit_ref(ref_ga1_past, ref_ga1_state, ga1.raw_init, ga1.qkv_init, ga1.alpha_init, ga1.beta_init,
                           s_dim, v_heads, k_heads, n_keep, path);

            auto ref_gb1_past = gb1.past_init, ref_gb1_state = gb1.state_init;
            gdn_commit_ref(ref_gb1_past, ref_gb1_state, gb1.raw_init, gb1.qkv_init, gb1.alpha_init, gb1.beta_init,
                           s_dim, v_heads, k_heads, n_keep, path);

            bad += compare(ga0.past.read(ref_ga0_past.size()), ref_ga0_past, "gdn_commit stale GA0.past", 1e-5f);
            bad += compare(ga0.state.read(ref_ga0_state.size()), ref_ga0_state, "gdn_commit stale GA0.state", 1e-4f);
            bad += compare(ga1.past.read(ref_ga1_past.size()), ref_ga1_past, "gdn_commit stale GA1.past", 1e-5f);
            bad += compare(ga1.state.read(ref_ga1_state.size()), ref_ga1_state, "gdn_commit stale GA1.state", 1e-4f);
            bad += compare(gb0.state.read(ref_gb0_state.size()), ref_gb0_state, "gdn_commit stale GB0.state", 1e-4f);
            bad += compare(gb1.past.read(ref_gb1_past.size()), ref_gb1_past, "gdn_commit stale GB1.past", 1e-5f);
            bad += compare(gb1.state.read(ref_gb1_state.size()), ref_gb1_state, "gdn_commit stale GB1.state", 1e-4f);
        }

        // 2b) Grow n_layers = 65 (> initial 64-entry cap) and verify layer 0 and layer 64.
        {
            const int n65 = 65, s_dim = 128, v_heads = 1, k_heads = 1, n_keep = 2, max_rows = 4;
            const size_t conv_dim = size_t(2 * k_heads + v_heads) * size_t(s_dim);
            const size_t past_n = conv_dim * 3u;
            const size_t state_n = size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
            const size_t qkv_n = size_t(max_rows) * conv_dim;
            const size_t ab_n = size_t(max_rows) * size_t(v_heads);
            p::Q4CommitPath path{};
            path.idx[0] = 0;
            path.idx[1] = 2;

            auto h_past = make_floats(size_t(n65) * past_n, 0.5f, 1.1f);
            auto h_state = make_floats(size_t(n65) * state_n, 0.2f, 2.2f);
            auto h_raw = make_floats(size_t(n65) * qkv_n, 0.8f, 3.3f);
            auto h_qkv = make_floats(size_t(n65) * qkv_n, 0.08f, 4.4f);
            auto h_alpha = make_floats(size_t(n65) * ab_n, 0.12f, 5.5f, 0.78f);
            auto h_beta = make_floats(size_t(n65) * ab_n, 0.12f, 6.6f, 0.30f);

            Buffer d_past(h_past), d_state(h_state), d_raw(h_raw), d_qkv(h_qkv), d_alpha(h_alpha), d_beta(h_beta);
            Buffer d_layers65(size_t(n65) * sizeof(p::Q4GdnRoLayer));
            std::vector<p::Q4GdnRoLayer> hl65(static_cast<size_t>(n65));
            for (int l = 0; l < n65; ++l) {
                hl65[size_t(l)] = p::Q4GdnRoLayer{
                    d_past.as() + size_t(l) * past_n,
                    d_state.as() + size_t(l) * state_n,
                    d_raw.as() + size_t(l) * qkv_n,
                    d_qkv.as() + size_t(l) * qkv_n,
                    d_alpha.as() + size_t(l) * ab_n,
                    d_beta.as() + size_t(l) * ab_n
                };
            }
            std::memcpy(g::host_view(d_layers65.ptr), hl65.data(), size_t(n65) * sizeof(p::Q4GdnRoLayer));
            p::q4_gdn_commit_all_layers(d_layers65.as<p::Q4GdnRoLayer>(), n65, s_dim, v_heads, k_heads, n_keep, &path, s);
            ck(g::stream_synchronize(s));

            auto got_past = d_past.read(h_past.size());
            auto got_state = d_state.read(h_state.size());
            for (int l : {0, 64}) {
                std::vector<float> rp(h_past.begin() + ptrdiff_t(size_t(l) * past_n),
                                      h_past.begin() + ptrdiff_t(size_t(l + 1) * past_n));
                std::vector<float> rs(h_state.begin() + ptrdiff_t(size_t(l) * state_n),
                                      h_state.begin() + ptrdiff_t(size_t(l + 1) * state_n));
                std::vector<float> rr(h_raw.begin() + ptrdiff_t(size_t(l) * qkv_n),
                                      h_raw.begin() + ptrdiff_t(size_t(l + 1) * qkv_n));
                std::vector<float> rq(h_qkv.begin() + ptrdiff_t(size_t(l) * qkv_n),
                                      h_qkv.begin() + ptrdiff_t(size_t(l + 1) * qkv_n));
                std::vector<float> ra(h_alpha.begin() + ptrdiff_t(size_t(l) * ab_n),
                                      h_alpha.begin() + ptrdiff_t(size_t(l + 1) * ab_n));
                std::vector<float> rb(h_beta.begin() + ptrdiff_t(size_t(l) * ab_n),
                                      h_beta.begin() + ptrdiff_t(size_t(l + 1) * ab_n));
                gdn_commit_ref(rp, rs, rr, rq, ra, rb, s_dim, v_heads, k_heads, n_keep, path);
                std::vector<float> gp(got_past.begin() + ptrdiff_t(size_t(l) * past_n),
                                      got_past.begin() + ptrdiff_t(size_t(l + 1) * past_n));
                std::vector<float> gs(got_state.begin() + ptrdiff_t(size_t(l) * state_n),
                                      got_state.begin() + ptrdiff_t(size_t(l + 1) * state_n));
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "gdn_commit grow65 L%d.past", l);
                bad += compare(gp, rp, lbl, 1e-5f);
                std::snprintf(lbl, sizeof(lbl), "gdn_commit grow65 L%d.state", l);
                bad += compare(gs, rs, lbl, 1e-4f);
            }
        }

        // 2c) Stream capture with cache-hit pinning, >=4 dispatches (ICB compilation path), stale-in-capture, and replay.
        {
            const int s_dim = 128, v_heads = 1, k_heads = 1, n_keep = 2, max_rows = 4;
            p::Q4CommitPath path{};
            path.idx[0] = 0;
            path.idx[1] = 2;

            GdnLayerBufs gc1(s_dim, v_heads, k_heads, max_rows, 11.1f, make_floats);
            GdnLayerBufs gc2(s_dim, v_heads, k_heads, max_rows, 13.7f, make_floats);
            GdnLayerBufs gc3(s_dim, v_heads, k_heads, max_rows, 17.3f, make_floats);
            GdnLayerBufs gc4(s_dim, v_heads, k_heads, max_rows, 19.9f, make_floats);
            GdnLayerBufs gc5(s_dim, v_heads, k_heads, max_rows, 23.5f, make_floats);
            GdnLayerBufs gc6(s_dim, v_heads, k_heads, max_rows, 27.1f, make_floats);
            GdnLayerBufs gc7(s_dim, v_heads, k_heads, max_rows, 31.7f, make_floats);
            Buffer d_cap(sizeof(p::Q4GdnRoLayer));
            p::Q4GdnRoLayer d1 = gc1.desc(), d2 = gc2.desc(), d3 = gc3.desc(), d4 = gc4.desc();
            p::Q4GdnRoLayer d5 = gc5.desc(), d6 = gc6.desc(), d7 = gc7.desc();

            // Prime GC1 non-capturing so the first captured call is a cache hit, then reset GC1 before capture.
            std::memcpy(g::host_view(d_cap.ptr), &d1, sizeof(d1));
            p::q4_gdn_commit_all_layers(d_cap.as<p::Q4GdnRoLayer>(), 1, s_dim, v_heads, k_heads, n_keep, &path, s);
            ck(g::stream_synchronize(s));
            gc1.reset_live();

            // 4 dispatches inside capture -> triggers Metal ICB compilation (last_bal_disp >= 4).
            g::Graph gr = nullptr;
            g::GraphExec gx = nullptr;
            ck(g::begin_capture(s));
            p::q4_gdn_commit_all_layers(d_cap.as<p::Q4GdnRoLayer>(), 1, s_dim, v_heads, k_heads, n_keep, &path, s);
            std::memcpy(g::host_view(d_cap.ptr), &d2, sizeof(d2));
            p::q4_gdn_commit_all_layers(d_cap.as<p::Q4GdnRoLayer>(), 1, s_dim, v_heads, k_heads, n_keep, &path, s);
            std::memcpy(g::host_view(d_cap.ptr), &d3, sizeof(d3));
            p::q4_gdn_commit_all_layers(d_cap.as<p::Q4GdnRoLayer>(), 1, s_dim, v_heads, k_heads, n_keep, &path, s);
            std::memcpy(g::host_view(d_cap.ptr), &d4, sizeof(d4));
            p::q4_gdn_commit_all_layers(d_cap.as<p::Q4GdnRoLayer>(), 1, s_dim, v_heads, k_heads, n_keep, &path, s);
            ck(g::end_capture(s, &gr));
            ck(g::graph_instantiate(&gx, gr));

            std::memcpy(g::host_view(d_cap.ptr), &d5, sizeof(d5));
            p::q4_gdn_commit_all_layers(d_cap.as<p::Q4GdnRoLayer>(), 1, s_dim, v_heads, k_heads, n_keep, &path, s);
            ck(g::graph_launch(gx, s));
            ck(g::stream_synchronize(s));
            ck(g::graph_exec_destroy(gx));
            ck(g::graph_destroy(gr));

            // Pure capture-hit pinning check: prime GC6 non-capturing, capture only a cache hit on GC6, then
            // force a non-capturing miss (GC7) before replay.
            std::memcpy(g::host_view(d_cap.ptr), &d6, sizeof(d6));
            p::q4_gdn_commit_all_layers(d_cap.as<p::Q4GdnRoLayer>(), 1, s_dim, v_heads, k_heads, n_keep, &path, s);
            ck(g::stream_synchronize(s));
            gc6.reset_live();
            g::Graph gr_hit = nullptr;
            g::GraphExec gx_hit = nullptr;
            ck(g::begin_capture(s));
            p::q4_gdn_commit_all_layers(d_cap.as<p::Q4GdnRoLayer>(), 1, s_dim, v_heads, k_heads, n_keep, &path, s);
            ck(g::end_capture(s, &gr_hit));
            ck(g::graph_instantiate(&gx_hit, gr_hit));
            std::memcpy(g::host_view(d_cap.ptr), &d7, sizeof(d7));
            p::q4_gdn_commit_all_layers(d_cap.as<p::Q4GdnRoLayer>(), 1, s_dim, v_heads, k_heads, n_keep, &path, s);
            ck(g::graph_launch(gx_hit, s));
            ck(g::stream_synchronize(s));
            ck(g::graph_exec_destroy(gx_hit));
            ck(g::graph_destroy(gr_hit));

            auto check_gdn_once = [&](const GdnLayerBufs& buf, const char* tag) {
                auto rp = buf.past_init, rs = buf.state_init;
                gdn_commit_ref(rp, rs, buf.raw_init, buf.qkv_init, buf.alpha_init, buf.beta_init,
                               s_dim, v_heads, k_heads, n_keep, path);
                char lp[64], ls[64];
                std::snprintf(lp, sizeof(lp), "%s.past", tag);
                std::snprintf(ls, sizeof(ls), "%s.state", tag);
                return compare(buf.past.read(rp.size()), rp, lp, 1e-5f) +
                       compare(buf.state.read(rs.size()), rs, ls, 1e-4f);
            };
            bad += check_gdn_once(gc1, "gdn_commit capture GC1");
            bad += check_gdn_once(gc2, "gdn_commit capture GC2");
            bad += check_gdn_once(gc3, "gdn_commit capture GC3");
            bad += check_gdn_once(gc4, "gdn_commit capture GC4");
            bad += check_gdn_once(gc5, "gdn_commit capture GC5");
            bad += check_gdn_once(gc6, "gdn_commit capture-hit GC6");
            bad += check_gdn_once(gc7, "gdn_commit capture-hit GC7");
        }
    }

    return bad;
}

int test_qsa_prefill_mpp_and_topk2pass(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);
    std::mt19937 rng(202612);

    // 1) q4_qsa_score_mpp_64x64_f16k: parity vs legacy across rows={32,64,512}, max_blocks={64,1027,16384},
    //    at==nullptr and at!=nullptr (including NaN-poisoned future blocks & non-packed score_stride) + 64K bench.
    {
        const int idx_dim = 128, idx_heads = 16, idx_block = 4;
        struct ScorePrefillCase {
            const char* name;
            int rows;
            int max_blocks;
            int score_stride;
            int64_t pos;
            bool use_at;
        };
        const ScorePrefillCase cases[] = {
            {"r32_b64_host",        32,    64,    64,   200, false},
            {"r32_b64_at",          32,    64,    71,   180, true},
            {"r32_b1027_host",      32,  1027,  1027,  3000, false},
            {"r64_b1027_at",        64,  1027,  1040,  4050, true},
            {"r64_b16384_host",     64, 16384, 16384, 65000, false},
            {"r512_b64_at",        512,    64,    64,     0, true},   // causal partial + NaN future blocks
            {"r512_b1027_host",    512,  1027,  1027,  3500, false},
            {"r512_b16384_host",   512, 16384, 16384, 65024, false},
            {"r512_b16384_at",     512, 16384, 16384, 64000, true},   // causal boundary inside 64K with NaN tail
        };
        for (const auto& tc : cases) {
            auto iq = values(size_t(tc.rows) * idx_heads * idx_dim, 0.5f);
            auto pool = values(size_t(tc.max_blocks) * idx_dim, 0.5f);
            const int64_t nv_max_all = (tc.pos + tc.rows) / idx_block;
            for (int b = int(std::max<int64_t>(0, nv_max_all)); b < tc.max_blocks; ++b) {
                for (int d = 0; d < idx_dim; ++d)
                    pool[size_t(b) * idx_dim + d] = std::numeric_limits<float>::quiet_NaN();
            }
            Buffer diq(iq), dpool(pool);
            Buffer dsc0(size_t(tc.rows) * tc.score_stride * 4), dsc1(size_t(tc.rows) * tc.score_stride * 4);
            std::vector<float> init_sc(size_t(tc.rows) * tc.score_stride, 777.0f);
            dsc0.put(init_sc.data(), init_sc.size() * 4);
            dsc1.put(init_sc.data(), init_sc.size() * 4);

            Buffer dat(8);
            const long long h_at = static_cast<long long>(tc.pos);
            dat.put(&h_at, 8);
            const long long* at_p = tc.use_at ? dat.as<long long>() : nullptr;
            const int64_t call_pos = tc.use_at ? 0 : tc.pos;

            setenv("STRATA_METAL_QSA_MPP", "0", 1);
            p::q4_qsa_score(diq.as(), dpool.as(), dsc0.as(), tc.score_stride, tc.max_blocks,
                            idx_heads, idx_dim, idx_block, call_pos, tc.rows, s, at_p);
            setenv("STRATA_METAL_QSA_MPP", "1", 1);
            p::q4_qsa_score(diq.as(), dpool.as(), dsc1.as(), tc.score_stride, tc.max_blocks,
                            idx_heads, idx_dim, idx_block, call_pos, tc.rows, s, at_p);
            ck(g::stream_synchronize(s));

            auto g0 = dsc0.read(size_t(tc.rows) * tc.score_stride);
            auto g1 = dsc1.read(size_t(tc.rows) * tc.score_stride);
            int mm = 0;
            float max_err = 0.0f;
            for (int t = 0; t < tc.rows; ++t) {
                for (int b = 0; b < tc.score_stride; ++b) {
                    const size_t idx = size_t(t) * tc.score_stride + b;
                    const float a = g0[idx], c = g1[idx];
                    if (b >= tc.max_blocks) {
                        if (a != 777.0f || c != 777.0f) ++mm;
                    } else if (!std::isfinite(a) || !std::isfinite(c)) {
                        if (!(std::isinf(a) && std::isinf(c) && a < 0.0f && c < 0.0f)) ++mm;
                    } else {
                        const float err = std::abs(c - a);
                        max_err = std::max(max_err, err);
                        if (err > 2e-2f) ++mm;
                    }
                }
            }
            std::printf("q4_qsa_score_mpp_64x64_f16k %s: %d mismatches, max_abs_err=%g\n", tc.name, mm, max_err);
            bad += mm;
        }

        // 64K bench: rows=512, max_blocks=16384, idx_heads=16, idx_dim=128
        {
            const int rows = 512, max_blocks = 16384;
            const int64_t pos = 65024;
            auto iq = values(size_t(rows) * idx_heads * idx_dim, 0.5f);
            auto pool = values(size_t(max_blocks) * idx_dim, 0.5f);
            Buffer diq(iq), dpool(pool), dsc(size_t(rows) * max_blocks * 4);
            for (int mode : {0, 1}) {
                setenv("STRATA_METAL_QSA_MPP", mode ? "1" : "0", 1);
                for (int it = 0; it < 2; ++it)
                    p::q4_qsa_score(diq.as(), dpool.as(), dsc.as(), max_blocks, max_blocks,
                                    idx_heads, idx_dim, idx_block, pos, rows, s, nullptr);
                ck(g::stream_synchronize(s));
                const int iters = 10;
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it)
                    p::q4_qsa_score(diq.as(), dpool.as(), dsc.as(), max_blocks, max_blocks,
                                    idx_heads, idx_dim, idx_block, pos, rows, s, nullptr);
                ck(g::stream_synchronize(s));
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
                const double flops = 2.0 * double(rows) * double(max_blocks) * double(idx_heads) * double(idx_dim);
                std::printf("  bench q4_qsa_score_64k r=%d b=%d (%s): %.3f ms (%.2f TFLOP/s)\n",
                            rows, max_blocks, mode ? "MPP-64x64-f16k" : "legacy        ", ms, (flops / (ms * 1e-3)) / 1e12);
            }
        }
    }

    // 2) q4_qsa_topk_large_2pass: bit-exact (0 mismatches) parity vs q4_qsa_topk_kernel across nv={4097,8192,16384,16387},
    //    mul4 & non-mul4 score_stride, heavy ties at 512th threshold, pathological all-equal fallback (bkt_cnt > 2048),
    //    NaN/-INF/+0/-0, at!=nullptr, Metal Graph capture + 2 replays, and 64K prefill bench (rows=512, nv=16384).
    {
        struct Topk2PassCase {
            const char* name;
            int rows;
            int nv;
            int score_stride;
            int top_blocks;
            int idx_block;
            bool use_at;
            int pattern;  // 0=random, 1=heavy_ties_fast(bkt<=2048), 2=all_equal_fallback(bkt>2048), 3=nan_inf_signed_zero
        };
        const Topk2PassCase cases[] = {
            {"nv4097_nonmul4_rand",   4,  4097,  4097, 512, 4, false, 0},
            {"nv4097_mul4_top257",    4,  4097,  4100, 257, 4, true,  0},
            {"nv8192_heavy_ties",     4,  8192,  8192, 512, 4, false, 1},
            {"nv8192_all_equal_fb",   4,  8192,  8192, 512, 4, true,  2},
            {"nv16384_nan_inf_z0",    4, 16384, 16384, 512, 4, true,  3},
            {"nv16384_ties_at",       4, 16384, 16384, 512, 4, true,  1},
            {"nv16387_nonmul4_rand",  4, 16387, 16387, 512, 4, false, 0},
            {"nv16387_mul4_ties",     4, 16387, 16388, 512, 4, false, 1},
            {"nv400_trivial_large_s", 4,   400,  8192, 512, 4, false, 0},
        };
        std::uniform_real_distribution<float> dist(-20.0f, 20.0f);
        for (const auto& tc : cases) {
            const int sel_cap = tc.top_blocks * tc.idx_block + tc.idx_block;
            // Position so row 0 has exact nv blocks and partial tail 0..idx_block-1
            const int64_t base_pos = int64_t(tc.nv) * tc.idx_block - 1;
            std::vector<float> h_sc(size_t(tc.rows) * size_t(tc.score_stride), -INFINITY);
            for (int r = 0; r < tc.rows; ++r) {
                const int nv_r = int((base_pos + r + 1) / tc.idx_block);
                const int lim = std::min(nv_r, tc.score_stride);
                for (int b = 0; b < lim; ++b) {
                    float v = dist(rng);
                    if (tc.pattern == 1) {
                        // ~300 blocks strictly above 5.5f, ~900 blocks tied at exactly 5.5f (<= 2048 -> fast path tie-break!), rest below
                        if ((b + r * 3) % 53 == 0 && b < 15000) v = 10.0f + float(b % 11) * 0.125f;
                        else if ((b + r * 7) % 17 == 0) v = 5.5f;
                        else v = -5.0f + std::sin(float(b + r) * 0.13f) * 4.0f;
                    } else if (tc.pattern == 2) {
                        // Pathological all-equal scores: bkt_cnt == nv > 2048 -> exercises exact 4-pass fallback!
                        v = 2.25f;
                    } else if (tc.pattern == 3) {
                        // Heavy NaN, -INF, +INF, +0.0f, -0.0f including +/-0 ties right at the 512th threshold!
                        const int m = (b + r * 5) % 23;
                        if (m == 0) v = std::numeric_limits<float>::quiet_NaN();
                        else if (m == 1) v = -INFINITY;
                        else if (m == 2 && b < 2000) v = INFINITY;
                        else if (m == 3 || m == 4) v = (b & 1) ? -0.0f : +0.0f;
                        else if (m == 5 && b < 3000) v = 1.0f + float(b % 13) * 0.01f;
                        else v = -1.0f - float(b % 29) * 0.1f;
                    }
                    h_sc[size_t(r) * size_t(tc.score_stride) + size_t(b)] = v;
                }
            }
            Buffer dsc(h_sc);
            Buffer dids0(size_t(tc.rows) * size_t(sel_cap) * 4), dcnt0(size_t(tc.rows) * 4);
            Buffer dids1(size_t(tc.rows) * size_t(sel_cap) * 4), dcnt1(size_t(tc.rows) * 4);
            Buffer dat(8);
            const long long h_at = static_cast<long long>(base_pos);
            dat.put(&h_at, 8);
            const long long* at_p = tc.use_at ? dat.as<long long>() : nullptr;
            const int64_t call_pos = tc.use_at ? 0 : base_pos;

            g::metal::set_optimize(false);
            p::q4_qsa_topk(dsc.as(), tc.score_stride, dids0.as<int32_t>(), sel_cap, dcnt0.as<int32_t>(),
                           tc.top_blocks, tc.idx_block, call_pos, tc.rows, s, at_p);
            g::metal::set_optimize(true);
            p::q4_qsa_topk(dsc.as(), tc.score_stride, dids1.as<int32_t>(), sel_cap, dcnt1.as<int32_t>(),
                           tc.top_blocks, tc.idx_block, call_pos, tc.rows, s, at_p);
            ck(g::stream_synchronize(s));

            auto c0 = dcnt0.read<int32_t>(size_t(tc.rows));
            auto c1 = dcnt1.read<int32_t>(size_t(tc.rows));
            auto i0 = dids0.read<int32_t>(size_t(tc.rows) * size_t(sel_cap));
            auto i1 = dids1.read<int32_t>(size_t(tc.rows) * size_t(sel_cap));
            int mm = 0;
            for (int r = 0; r < tc.rows; ++r) {
                if (c0[size_t(r)] != c1[size_t(r)]) {
                    if (mm < 4) std::printf("FAIL q4_qsa_topk_large_2pass %s r=%d cnt=%d ref=%d\n",
                                            tc.name, r, c1[size_t(r)], c0[size_t(r)]);
                    ++mm;
                    continue;
                }
                for (int j = 0; j < c0[size_t(r)]; ++j) {
                    const size_t idx = size_t(r) * size_t(sel_cap) + size_t(j);
                    if (i0[idx] != i1[idx]) {
                        if (mm < 4) std::printf("FAIL q4_qsa_topk_large_2pass %s r=%d j=%d id=%d ref=%d\n",
                                                tc.name, r, j, i1[idx], i0[idx]);
                        ++mm;
                    }
                }
            }
            std::printf("q4_qsa_topk_large_2pass %s: %d mismatches\n", tc.name, mm);
            bad += mm;
        }

        // Also test q4_qsa_topk_seqs_metal (per-row at[2*qi]) at score_stride=8192
        {
            const int rows = 4, stride = 8192, top_b = 512, blk = 4, sel_cap = top_b * blk + blk;
            std::vector<float> h_sc(size_t(rows) * stride);
            for (float& v : h_sc) v = dist(rng);
            std::vector<long long> h_at(size_t(rows) * 2, 0);
            h_at[0] = 500 * blk + 1;   // trivial
            h_at[2] = 4500 * blk + 2;
            h_at[4] = 8191 * blk + 3;
            h_at[6] = 6000 * blk;
            Buffer dsc(h_sc), dat(h_at.size() * sizeof(long long));
            dat.put(h_at.data(), h_at.size() * sizeof(long long));
            Buffer dids0(size_t(rows) * sel_cap * 4), dcnt0(size_t(rows) * 4);
            Buffer dids1(size_t(rows) * sel_cap * 4), dcnt1(size_t(rows) * 4);

            g::metal::set_optimize(false);
            p::q4_qsa_topk_seqs_metal(dsc.as(), stride, dids0.as<int32_t>(), sel_cap, dcnt0.as<int32_t>(),
                                      top_b, blk, dat.as<long long>(), rows, s);
            g::metal::set_optimize(true);
            p::q4_qsa_topk_seqs_metal(dsc.as(), stride, dids1.as<int32_t>(), sel_cap, dcnt1.as<int32_t>(),
                                      top_b, blk, dat.as<long long>(), rows, s);
            ck(g::stream_synchronize(s));
            auto c0 = dcnt0.read<int32_t>(rows), c1 = dcnt1.read<int32_t>(rows);
            auto i0 = dids0.read<int32_t>(size_t(rows) * sel_cap), i1 = dids1.read<int32_t>(size_t(rows) * sel_cap);
            int mm = 0;
            for (int r = 0; r < rows; ++r) {
                if (c0[r] != c1[r]) { ++mm; continue; }
                for (int j = 0; j < c0[r]; ++j)
                    if (i0[size_t(r) * sel_cap + j] != i1[size_t(r) * sel_cap + j]) ++mm;
            }
            std::printf("q4_qsa_topk_large_2pass seqs stride=%d: %d mismatches\n", stride, mm);
            bad += mm;
        }

        // Metal Graph capture + 2 replays for q4_qsa_topk_large_2pass (stride=16384, at!=nullptr)
        {
            const int rows = 4, stride = 16384, top_b = 512, blk = 4, sel_cap = top_b * blk + blk;
            const int64_t pos = int64_t(stride) * blk - rows;
            Buffer dsc(size_t(rows) * stride * 4), dat(8);
            const long long h_at = static_cast<long long>(pos);
            dat.put(&h_at, 8);
            Buffer dids_g(size_t(rows) * sel_cap * 4), dcnt_g(size_t(rows) * 4);
            Buffer dids_r(size_t(rows) * sel_cap * 4), dcnt_r(size_t(rows) * 4);

            g::metal::set_optimize(true);
            g::Graph gr = nullptr;
            g::GraphExec gx = nullptr;
            ck(g::begin_capture(s));
            p::q4_qsa_topk(dsc.as(), stride, dids_g.as<int32_t>(), sel_cap, dcnt_g.as<int32_t>(),
                           top_b, blk, 0, rows, s, dat.as<long long>());
            ck(g::end_capture(s, &gr));
            ck(g::graph_instantiate(&gx, gr));

            int gmm = 0;
            for (int rep = 0; rep < 2; ++rep) {
                std::vector<float> h_sc(size_t(rows) * stride);
                for (size_t i = 0; i < h_sc.size(); ++i) {
                    h_sc[i] = (rep == 1 && (i % 19 == 0)) ? 4.5f : dist(rng);
                }
                dsc.put(h_sc.data(), h_sc.size() * 4);
                ck(g::graph_launch(gx, s));
                g::metal::set_optimize(false);
                p::q4_qsa_topk(dsc.as(), stride, dids_r.as<int32_t>(), sel_cap, dcnt_r.as<int32_t>(),
                               top_b, blk, 0, rows, s, dat.as<long long>());
                ck(g::stream_synchronize(s));
                auto cg = dcnt_g.read<int32_t>(rows), cr = dcnt_r.read<int32_t>(rows);
                auto ig = dids_g.read<int32_t>(size_t(rows) * sel_cap), ir = dids_r.read<int32_t>(size_t(rows) * sel_cap);
                for (int r = 0; r < rows; ++r) {
                    if (cg[r] != cr[r]) ++gmm;
                    else for (int j = 0; j < cr[r]; ++j)
                        if (ig[size_t(r) * sel_cap + j] != ir[size_t(r) * sel_cap + j]) ++gmm;
                }
            }
            ck(g::graph_exec_destroy(gx));
            ck(g::graph_destroy(gr));
            std::printf("q4_qsa_topk_large_2pass graph stride=%d (2 replays): %d mismatches\n", stride, gmm);
            bad += gmm;
        }

        // 64K prefill bench: rows=512, nv=16384 (legacy q4_qsa_topk_kernel vs q4_qsa_topk_large_2pass)
        {
            const int rows = 512, nv = 16384, top_b = 512, blk = 4, sel_cap = top_b * blk + blk;
            const int64_t pos = int64_t(nv) * blk - rows;
            std::vector<float> h_sc(size_t(rows) * nv);
            for (float& v : h_sc) v = dist(rng);
            Buffer dsc(h_sc), dids(size_t(rows) * sel_cap * 4), dcnt(size_t(rows) * 4);
            for (bool opt_mode : {false, true}) {
                g::metal::set_optimize(opt_mode);
                for (int it = 0; it < 2; ++it)
                    p::q4_qsa_topk(dsc.as(), nv, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                   top_b, blk, pos, rows, s, nullptr);
                ck(g::stream_synchronize(s));
                const int iters = 10;
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it)
                    p::q4_qsa_topk(dsc.as(), nv, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                   top_b, blk, pos, rows, s, nullptr);
                ck(g::stream_synchronize(s));
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
                const double gb_s = double(size_t(rows) * nv * 4) / (ms * 1e6);
                std::printf("  bench q4_qsa_topk_64k r=%d nv=%d (%s): %.3f ms (%.1f GB/s eff)\n",
                            rows, nv, opt_mode ? "large_2pass" : "legacy_4p  ", ms, gb_s);
            }
        }
    }

    unsetenv("STRATA_METAL_QSA_MPP");
    g::metal::set_optimize(prev_opt);
    return bad;
}

int test_gr_up_mean_mpp(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    const char* prev_env_raw = std::getenv("STRATA_METAL_GR_FUSED");
    const bool had_prev_env = (prev_env_raw != nullptr);
    const std::string prev_env = had_prev_env ? std::string(prev_env_raw) : std::string();

    auto restore_env = [&]() {
        if (had_prev_env) setenv("STRATA_METAL_GR_FUSED", prev_env.c_str(), 1);
        else unsetenv("STRATA_METAL_GR_FUSED");
    };

    g::metal::set_optimize(true);
    p::metal_detail::MetalHwTopo topo = p::metal_detail::hw_topo();
    topo.is_apple10 = true;
    p::metal_detail::set_hw_topo_override_for_test(&topo);
    setenv("STRATA_METAL_GR_FUSED", "1", 1);

    const int n_embd = 2048, hc = 4, hc_lr = 256;
    const int n_out = hc * n_embd;

    struct PackedW {
        std::vector<uint8_t> bytes;
        std::vector<float> deq;
    };
    auto pack_weights = [&](int wt, const std::vector<float>& wf) -> PackedW {
        PackedW out;
        out.deq.resize(wf.size());
        if (wt == int(GGML_TYPE_F16)) {
            out.bytes.resize(wf.size() * 2);
            auto* dst = reinterpret_cast<ggml_fp16_t*>(out.bytes.data());
            for (size_t i = 0; i < wf.size(); ++i) {
                dst[i] = ggml_fp32_to_fp16(wf[i]);
                out.deq[i] = ggml_fp16_to_fp32(dst[i]);
            }
        } else if (wt == int(GGML_TYPE_BF16)) {
            out.bytes.resize(wf.size() * 2);
            auto* dst = reinterpret_cast<ggml_bf16_t*>(out.bytes.data());
            for (size_t i = 0; i < wf.size(); ++i) {
                dst[i] = ggml_fp32_to_bf16(wf[i]);
                out.deq[i] = ggml_bf16_to_fp32(dst[i]);
            }
        } else {
            const ggml_type gt = ggml_type(wt);
            ggml_quantize_init(gt);
            const size_t wb = k::native_mmvq_weight_bytes(wt, hc_lr, n_out);
            out.bytes.resize(wb);
            std::vector<float> imp(hc_lr, 1.0f);
            ggml_quantize_chunk(gt, wf.data(), out.bytes.data(), 0, n_out, hc_lr, imp.data());
            ggml_get_type_traits(gt)->to_float(out.bytes.data(), out.deq.data(), out.deq.size());
        }
        return out;
    };

    auto w_base = values(size_t(n_out) * size_t(hc_lr), 0.35f);
    auto w_f16 = pack_weights(int(GGML_TYPE_F16), w_base);
    Buffer d_wf16(w_f16.bytes.size());
    d_wf16.put(w_f16.bytes.data(), w_f16.bytes.size());

    // 1) Guard & rollback checks
    {
        const int g_rows = 32;
        auto lo = values(size_t(g_rows) * hc_lr, 0.5f);
        auto r = values(size_t(g_rows) * hc * n_embd, 0.7f);
        auto inv = values(size_t(g_rows) * hc, 0.5f);
        auto wn = values(size_t(hc) * n_embd, 0.2f);
        Buffer d_lo(lo), d_r(r), d_inv(inv), d_wn(wn), d_out(size_t(g_rows) * n_embd * 4);

        auto expect_false = [&](bool got, const char* what) {
            if (got) {
                std::printf("FAIL gr_up_mean_mpp guard (%s): expected false, got true\n", what);
                ++bad;
            }
        };
        expect_false(p::q4_gr_up_mean_mpp_try(int(GGML_TYPE_F16), d_wf16.ptr, d_lo.as(), d_r.as(), d_inv.as(),
                                              d_wn.as(), d_out.as(), n_embd, hc, hc_lr, 16, s),
                     "rows=16");
        expect_false(p::q4_gr_up_mean_mpp_try(int(GGML_TYPE_F16), d_wf16.ptr, d_lo.as(), d_r.as(), d_inv.as(),
                                              d_wn.as(), d_out.as(), n_embd, 2, hc_lr, g_rows, s),
                     "hc=2");
        expect_false(p::q4_gr_up_mean_mpp_try(int(GGML_TYPE_F16), d_wf16.ptr, d_lo.as(), d_r.as(), d_inv.as(),
                                              d_wn.as(), d_out.as(), n_embd, hc, 128, g_rows, s),
                     "hc_lr=128");
        expect_false(p::q4_gr_up_mean_mpp_try(int(GGML_TYPE_F16), d_wf16.ptr, d_lo.as(), d_r.as(), d_inv.as(),
                                              d_wn.as(), d_out.as(), 96, hc, hc_lr, g_rows, s),
                     "n_embd=96");
        expect_false(p::q4_gr_up_mean_mpp_try(int(GGML_TYPE_F32), d_wf16.ptr, d_lo.as(), d_r.as(), d_inv.as(),
                                              d_wn.as(), d_out.as(), n_embd, hc, hc_lr, g_rows, s),
                     "w_type=F32");
        expect_false(p::q4_gr_up_mean_mpp_try(int(GGML_TYPE_F16), d_wf16.ptr, d_lo.as(), d_r.as(), d_inv.as(),
                                              d_wn.as(), d_r.as(), n_embd, hc, hc_lr, g_rows, s),
                     "alias out==r");

        // Rollback via STRATA_METAL_GR_FUSED=0 / false / off
        for (const char* off_val : {"0", "false", "off"}) {
            setenv("STRATA_METAL_GR_FUSED", off_val, 1);
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "STRATA_METAL_GR_FUSED=%s", off_val);
            expect_false(p::q4_gr_up_mean_mpp_try(int(GGML_TYPE_F16), d_wf16.ptr, d_lo.as(), d_r.as(), d_inv.as(),
                                                  d_wn.as(), d_out.as(), n_embd, hc, hc_lr, g_rows, s),
                         lbl);
        }
        setenv("STRATA_METAL_GR_FUSED", "1", 1);

        // Non-Apple10 guard
        topo.is_apple10 = false;
        p::metal_detail::set_hw_topo_override_for_test(&topo);
        expect_false(p::q4_gr_up_mean_mpp_try(int(GGML_TYPE_F16), d_wf16.ptr, d_lo.as(), d_r.as(), d_inv.as(),
                                              d_wn.as(), d_out.as(), n_embd, hc, hc_lr, g_rows, s),
                     "is_apple10=false");
        topo.is_apple10 = true;
        p::metal_detail::set_hw_topo_override_for_test(&topo);

        // optimize=false guard
        g::metal::set_optimize(false);
        expect_false(p::q4_gr_up_mean_mpp_try(int(GGML_TYPE_F16), d_wf16.ptr, d_lo.as(), d_r.as(), d_inv.as(),
                                              d_wn.as(), d_out.as(), n_embd, hc, hc_lr, g_rows, s),
                     "optimize=false");
        g::metal::set_optimize(true);
    }

    p::Mmq mmq;
    const int weight_types[] = {
        int(GGML_TYPE_F16),
        int(GGML_TYPE_BF16),
        int(GGML_TYPE_Q8_0),
        int(GGML_TYPE_Q4_K),
        int(GGML_TYPE_Q5_K),
        int(GGML_TYPE_Q6_K),
    };

    // 2) Full parity matrix across F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K x rows={32, 65, 512, 1024}
    //    Includes non-unit gr_inv, distinct per-stream w_norm[4, n_embd], and extreme +/- logits for sigmoid saturation.
    {
        std::vector<float> wn(size_t(hc) * size_t(n_embd));
        auto wn_noise = values(wn.size(), 0.25f);
        for (int c = 0; c < hc; ++c) {
            for (int d = 0; d < n_embd; ++d) {
                wn[size_t(c) * n_embd + d] = 0.65f + 0.45f * float(c) + wn_noise[size_t(c) * n_embd + d];
            }
        }
        Buffer d_wn(wn);

        const int max_rows = 1024;
        auto lo_all = values(size_t(max_rows) * hc_lr, 0.7f);
        // Saturate gate logits to extreme positive/negative values on rows 0..3 and rows 64..67
        for (int t : {0, 1, 2, 3, 64, 65, 66, 67}) {
            const float scale = (t & 1) ? -25.0f : 25.0f;
            for (int i = 0; i < hc_lr; ++i) lo_all[size_t(t) * hc_lr + i] *= scale;
        }
        auto r_all = values(size_t(max_rows) * hc * n_embd, 1.3f);
        auto inv_all = values(size_t(max_rows) * hc, 0.9f);
        for (float& v : inv_all) v = 1.4f + v;  // strictly positive non-unit scales in [0.5, 2.3]

        Buffer d_lo(lo_all), d_r(r_all), d_inv(inv_all);
        Buffer d_lo_h(size_t(max_rows) * hc_lr * 2);
        Buffer d_lo_q(p::Mmq::q8_bytes(max_rows, hc_lr));
        Buffer d_gate_ref(size_t(max_rows) * n_out * 4);
        Buffer d_out_ref(size_t(max_rows) * n_embd * 4);
        Buffer d_out_got(size_t(max_rows) * n_embd * 4);

        for (int wt : weight_types) {
            const ggml_type gt = ggml_type(wt);
            const char* tname = ggml_type_name(gt);
            PackedW pw = pack_weights(wt, w_base);
            Buffer d_w(pw.bytes.size());
            d_w.put(pw.bytes.data(), pw.bytes.size());

            for (int rows : {32, 65, 512, 1024}) {
                // Reference unfused GPU path: mat(w_up, lo) -> d_gate_ref, then q4_gr_gate_mean_r
                if (wt == int(GGML_TYPE_F16) || wt == int(GGML_TYPE_BF16)) {
                    p::metal_detail::to_half(d_lo.as(), d_lo_h.ptr, hc_lr, hc_lr, rows, s);
                    const auto prec = (wt == int(GGML_TYPE_BF16)) ? p::metal_detail::GemmPrec::F16_BF16
                                                                  : p::metal_detail::GemmPrec::F16;
                    if (!p::metal_detail::mm_gemm_ex(d_lo_h.ptr, d_w.ptr, d_gate_ref.as(), rows, n_out, hc_lr, prec, s)) {
                        std::printf("FAIL gr_up_mean_mpp ref mm_gemm_ex returned false (%s rows=%d)\n", tname, rows);
                        ++bad;
                        continue;
                    }
                } else {
                    p::Mmq::quantize(d_lo.as(), nullptr, d_lo_q.ptr, wt, hc_lr, hc_lr, rows, s);
                    mmq.mul(d_w.ptr, wt, n_out, hc_lr, 0, 1, d_lo_q.ptr, nullptr, nullptr, rows, rows,
                            d_gate_ref.as(), n_out, s);
                }
                p::q4_gr_gate_mean_r(d_r.as(), d_inv.as(), d_wn.as(), d_gate_ref.as(), d_out_ref.as(),
                                     nullptr, n_embd, hc, rows, s);

                // Fused Metal 4 MPP path
                ck(g::memset_async(d_out_got.ptr, 0, size_t(rows) * n_embd * 4, s));
                const bool ok = p::q4_gr_up_mean_mpp_try(wt, d_w.ptr, d_lo.as(), d_r.as(), d_inv.as(),
                                                         d_wn.as(), d_out_got.as(), n_embd, hc, hc_lr, rows, s);
                ck(g::stream_synchronize(s));
                if (!ok) {
                    std::printf("FAIL q4_gr_up_mean_mpp_try returned false (%s rows=%d)\n", tname, rows);
                    ++bad;
                    continue;
                }
                const size_t out_n = size_t(rows) * n_embd;
                auto got_v = d_out_got.read(out_n);
                auto ref_v = d_out_ref.read(out_n);
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "gr_up_mean_mpp %s rows=%d vs gpu_ref", tname, rows);
                bad += compare(got_v, ref_v, lbl, 1e-3f);

                // Independent CPU FP64 reference check at non-aligned rows=65 across all weight types
                if (rows == 65) {
                    std::vector<float> cpu_ref(out_n, 0.0f);
                    for (int t = 0; t < rows; ++t) {
                        for (int d = 0; d < n_embd; ++d) {
                            double acc = 0.0;
                            for (int c = 0; c < hc; ++c) {
                                const size_t w_row = size_t(c * n_embd + d) * hc_lr;
                                double g_dot = 0.0;
                                for (int kk = 0; kk < hc_lr; ++kk) {
                                    g_dot += double(lo_all[size_t(t) * hc_lr + kk]) * double(pw.deq[w_row + kk]);
                                }
                                const double g = 1.0 / (1.0 + std::exp(-g_dot));
                                const double x = (double(r_all[(size_t(t) * hc + c) * n_embd + d]) *
                                                  double(inv_all[size_t(t) * hc + c])) *
                                                 double(wn[size_t(c) * n_embd + d]);
                                acc += g * x;
                            }
                            cpu_ref[size_t(t) * n_embd + d] = float(acc * 0.25);
                        }
                    }
                    std::snprintf(lbl, sizeof(lbl), "gr_up_mean_mpp %s rows=65 vs cpu_fp64", tname);
                    bad += compare(got_v, cpu_ref, lbl, 3e-3f);
                }
            }
        }

        // 3) Verify shared layer_dq_cache() reuse across consecutive calls for quantized w_up
        {
            const int rows = 65;
            PackedW pw8 = pack_weights(int(GGML_TYPE_Q8_0), w_base);
            Buffer d_w8(pw8.bytes.size());
            d_w8.put(pw8.bytes.data(), pw8.bytes.size());
            Buffer d_o1(size_t(rows) * n_embd * 4), d_o2(size_t(rows) * n_embd * 4);

            p::dq_cache_begin_layer(s);
            p::metal_detail::dq_cache_reset_stats();
            const bool ok1 = p::q4_gr_up_mean_mpp_try(int(GGML_TYPE_Q8_0), d_w8.ptr, d_lo.as(), d_r.as(), d_inv.as(),
                                                      d_wn.as(), d_o1.as(), n_embd, hc, hc_lr, rows, s);
            const bool ok2 = p::q4_gr_up_mean_mpp_try(int(GGML_TYPE_Q8_0), d_w8.ptr, d_lo.as(), d_r.as(), d_inv.as(),
                                                      d_wn.as(), d_o2.as(), n_embd, hc, hc_lr, rows, s);
            ck(g::stream_synchronize(s));
            const auto st = p::metal_detail::dq_cache_stats();
            p::dq_cache_end_read(s);
            if (!ok1 || !ok2) {
                std::printf("FAIL gr_up_mean_mpp layer_dq_cache call returned false\n");
                ++bad;
            } else {
                bad += compare(d_o2.read(size_t(rows) * n_embd), d_o1.read(size_t(rows) * n_embd),
                               "gr_up_mean_mpp layer_dq_cache repeat", 0.0f);
                if (st.active && (st.misses != 1 || st.hits != 1)) {
                    std::printf("FAIL gr_up_mean_mpp layer_dq_cache stats: misses=%llu hits=%llu (expected 1, 1)\n",
                                (unsigned long long) st.misses, (unsigned long long) st.hits);
                    ++bad;
                } else {
                    std::printf("gr_up_mean_mpp layer_dq_cache: active=%d misses=%llu hits=%llu OK\n",
                                int(st.active), (unsigned long long) st.misses, (unsigned long long) st.hits);
                }
            }
        }

        // 4) Prefill microbenchmark: rows=512 & 1024, n_embd=2048, BF16 & Q8_0 (unfused vs fused 64x64_sg8)
        {
            PackedW pw_bf16 = pack_weights(int(GGML_TYPE_BF16), w_base);
            PackedW pw_q8 = pack_weights(int(GGML_TYPE_Q8_0), w_base);
            Buffer d_wbf(pw_bf16.bytes.size()), d_wq8(pw_q8.bytes.size());
            d_wbf.put(pw_bf16.bytes.data(), pw_bf16.bytes.size());
            d_wq8.put(pw_q8.bytes.data(), pw_q8.bytes.size());

            const int warmup = 3, iters = 20;
            for (int wt : {int(GGML_TYPE_BF16), int(GGML_TYPE_Q8_0)}) {
                const bool is_bf16 = (wt == int(GGML_TYPE_BF16));
                const void* dw = is_bf16 ? d_wbf.ptr : d_wq8.ptr;
                const char* tname = is_bf16 ? "BF16" : "Q8_0";
                p::dq_cache_begin_layer(s);
                for (int rows : {512, 1024}) {
                    auto run_unfused = [&]() {
                        if (is_bf16) {
                            p::metal_detail::to_half(d_lo.as(), d_lo_h.ptr, hc_lr, hc_lr, rows, s);
                            p::metal_detail::mm_gemm_ex(d_lo_h.ptr, dw, d_gate_ref.as(), rows, n_out, hc_lr,
                                                        p::metal_detail::GemmPrec::F16_BF16, s);
                        } else {
                            p::Mmq::quantize(d_lo.as(), nullptr, d_lo_q.ptr, wt, hc_lr, hc_lr, rows, s);
                            mmq.mul(dw, wt, n_out, hc_lr, 0, 1, d_lo_q.ptr, nullptr, nullptr, rows, rows,
                                    d_gate_ref.as(), n_out, s);
                        }
                        p::q4_gr_gate_mean_r(d_r.as(), d_inv.as(), d_wn.as(), d_gate_ref.as(), d_out_ref.as(),
                                             nullptr, n_embd, hc, rows, s);
                    };
                    auto run_fused = [&]() {
                        p::q4_gr_up_mean_mpp_try(wt, dw, d_lo.as(), d_r.as(), d_inv.as(), d_wn.as(),
                                                 d_out_got.as(), n_embd, hc, hc_lr, rows, s);
                    };
                    for (int i = 0; i < warmup; ++i) run_unfused();
                    ck(g::stream_synchronize(s));
                    const auto u0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < iters; ++i) run_unfused();
                    ck(g::stream_synchronize(s));
                    const auto u1 = std::chrono::steady_clock::now();
                    const double ms_unfused = std::chrono::duration<double, std::milli>(u1 - u0).count() / iters;

                    for (int i = 0; i < warmup; ++i) run_fused();
                    ck(g::stream_synchronize(s));
                    const auto f0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < iters; ++i) run_fused();
                    ck(g::stream_synchronize(s));
                    const auto f1 = std::chrono::steady_clock::now();
                    const double ms_fused = std::chrono::duration<double, std::milli>(f1 - f0).count() / iters;

                    std::printf("  bench gr_up_mean_mpp %s rows=%d n_embd=%d: unfused=%.3f ms  fused=%.3f ms  speedup=%.2fx\n",
                                tname, rows, n_embd, ms_unfused, ms_fused, ms_unfused / std::max(ms_fused, 1e-6));
                }
                p::dq_cache_end_read(s);
            }
        }
    }

    p::metal_detail::set_hw_topo_override_for_test(nullptr);
    restore_env();
    g::metal::set_optimize(prev_opt);
    return bad;
}

// 11) Bit-exactness of cross-layer deferred GR write + norm fusion across multi-pack window slices
//     with offset agg_fo_ and agg_tail_ pointers (both q4_gr_write_norm_half no_xn=false/true and
//     q4_gr_write_norm_quant for short tail packs < 32).
int test_gr_agg_defer_parity(g::Stream s) {
    int bad = 0;
    const int hc = 4;
    const float eps = 1e-6f;
    const int packs[] = {64, 64, 37};
    const int win_rows = 64 + 64 + 37;

    for (int ne : {256, 2048, 5120}) {
        const size_t r_elems = size_t(win_rows) * size_t(hc) * size_t(ne);
        const size_t fo_elems = size_t(win_rows) * size_t(ne);
        const size_t inj_elems = size_t(win_rows) * size_t(hc);
        const size_t wn_elems = size_t(hc) * size_t(ne);

        auto h_r = values(r_elems, 0.9f);
        auto h_fo = values(fo_elems, 0.5f);
        auto h_inj = values(inj_elems, 0.7f);
        auto h_wn = values(wn_elems, 0.2f);
        for (auto& v : h_wn) v += 1.0f;

        Buffer d_agg_fo(h_fo);
        Buffer d_agg_tail(h_inj);
        Buffer d_wn(h_wn);

        for (bool no_xn : {false, true}) {
            Buffer d_r_ref(h_r);
            Buffer d_r_got(h_r);
            const size_t max_m = 64;
            const size_t pack_r_elems = max_m * size_t(hc) * size_t(ne);
            Buffer d_xn_ref(pack_r_elems * sizeof(float));
            Buffer d_xn_got(pack_r_elems * sizeof(float));
            Buffer d_mq_ref(pack_r_elems * sizeof(uint16_t));
            Buffer d_mq_got(pack_r_elems * sizeof(uint16_t));
            Buffer d_inv_ref(max_m * size_t(hc) * sizeof(float));
            Buffer d_inv_got(max_m * size_t(hc) * sizeof(float));

            int local_at = 0;
            for (int pi = 0; pi < 3; ++pi) {
                const int m = packs[pi];
                const size_t r_off = size_t(local_at) * size_t(hc) * size_t(ne);
                const size_t fo_off = size_t(local_at) * size_t(ne);
                const size_t inj_off = size_t(local_at) * size_t(hc);
                const size_t cur_r_elems = size_t(m) * size_t(hc) * size_t(ne);
                const size_t cur_inv_elems = size_t(m) * size_t(hc);

                // Reference: separate Phase C q4_gr_write + next-layer q4_gr_norm_half
                p::q4_gr_write(d_r_ref.as() + r_off, d_agg_fo.as() + fo_off, d_agg_tail.as() + inj_off,
                               ne, hc, m, s);
                p::q4_gr_norm_half(d_r_ref.as() + r_off, d_wn.as(), d_xn_ref.as(), d_mq_ref.ptr,
                                   ne, hc, m, eps, s, no_xn ? d_inv_ref.as() : nullptr);

                // Fused deferred: single q4_gr_write_norm_half using offset agg_fo_ and agg_tail_ slices
                p::q4_gr_write_norm_half(d_r_got.as() + r_off, d_agg_fo.as() + fo_off, d_agg_tail.as() + inj_off,
                                         d_wn.as(), d_xn_got.as(), d_mq_got.ptr,
                                         ne, hc, m, eps, s, no_xn ? d_inv_got.as() : nullptr);
                ck(g::stream_synchronize(s));

                auto mq_ref = d_mq_ref.read<uint16_t>(cur_r_elems);
                auto mq_got = d_mq_got.read<uint16_t>(cur_r_elems);
                if (std::memcmp(mq_ref.data(), mq_got.data(), cur_r_elems * sizeof(uint16_t)) != 0) {
                    std::printf("FAIL gr_agg_defer mq mismatch ne=%d no_xn=%d pack=%d (local_at=%d m=%d)\n",
                                ne, int(no_xn), pi, local_at, m);
                    ++bad;
                }
                if (!no_xn) {
                    auto xn_ref = d_xn_ref.read<uint32_t>(cur_r_elems);
                    auto xn_got = d_xn_got.read<uint32_t>(cur_r_elems);
                    if (std::memcmp(xn_ref.data(), xn_got.data(), cur_r_elems * sizeof(uint32_t)) != 0) {
                        std::printf("FAIL gr_agg_defer xn mismatch ne=%d pack=%d (local_at=%d m=%d)\n",
                                    ne, pi, local_at, m);
                        ++bad;
                    }
                } else {
                    auto inv_ref = d_inv_ref.read<uint32_t>(cur_inv_elems);
                    auto inv_got = d_inv_got.read<uint32_t>(cur_inv_elems);
                    if (std::memcmp(inv_ref.data(), inv_got.data(), cur_inv_elems * sizeof(uint32_t)) != 0) {
                        std::printf("FAIL gr_agg_defer inv mismatch ne=%d pack=%d (local_at=%d m=%d)\n",
                                    ne, pi, local_at, m);
                        ++bad;
                    }
                }
                local_at += m;
            }

            auto r_ref_all = d_r_ref.read<uint32_t>(r_elems);
            auto r_got_all = d_r_got.read<uint32_t>(r_elems);
            if (std::memcmp(r_ref_all.data(), r_got_all.data(), r_elems * sizeof(uint32_t)) != 0) {
                std::printf("FAIL gr_agg_defer r mismatch ne=%d no_xn=%d\n", ne, int(no_xn));
                ++bad;
            }
        }

        // Also check short tail pack (m=15 < 32) through q4_gr_write_norm_quant at non-zero offset
        const int tail_at = 128;
        const int tail_m = 15;
        const size_t r_off = size_t(tail_at) * size_t(hc) * size_t(ne);
        const size_t fo_off = size_t(tail_at) * size_t(ne);
        const size_t inj_off = size_t(tail_at) * size_t(hc);
        const size_t cur_r_elems = size_t(tail_m) * size_t(hc) * size_t(ne);
        const size_t qb = k::native_q8_1_bytes(ne, tail_m * hc);

        Buffer d_r_ref(h_r), d_r_got(h_r);
        Buffer d_xn_ref(cur_r_elems * sizeof(float)), d_xn_got(cur_r_elems * sizeof(float));
        Buffer d_xq_ref(qb), d_xq_got(qb);

        p::q4_gr_write(d_r_ref.as() + r_off, d_agg_fo.as() + fo_off, d_agg_tail.as() + inj_off,
                       ne, hc, tail_m, s);
        p::q4_gr_norm_quant(d_r_ref.as() + r_off, d_wn.as(), d_xn_ref.as(), d_xq_ref.ptr,
                            ne, hc, tail_m, eps, s);
        p::q4_gr_write_norm_quant(d_r_got.as() + r_off, d_agg_fo.as() + fo_off, d_agg_tail.as() + inj_off,
                                  d_wn.as(), d_xn_got.as(), d_xq_got.ptr,
                                  ne, hc, tail_m, eps, s);
        ck(g::stream_synchronize(s));

        auto rr = d_r_ref.read<uint32_t>(r_elems);
        auto rg = d_r_got.read<uint32_t>(r_elems);
        auto xr = d_xn_ref.read<uint32_t>(cur_r_elems);
        auto xg = d_xn_got.read<uint32_t>(cur_r_elems);
        auto qr = d_xq_ref.read<uint8_t>(qb);
        auto qg = d_xq_got.read<uint8_t>(qb);
        if (std::memcmp(rr.data(), rg.data(), r_elems * sizeof(uint32_t)) != 0 ||
            std::memcmp(xr.data(), xg.data(), cur_r_elems * sizeof(uint32_t)) != 0 ||
            std::memcmp(qr.data(), qg.data(), qb) != 0) {
            std::printf("FAIL gr_agg_defer short tail q4_gr_write_norm_quant ne=%d\n", ne);
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("gr_agg_defer_parity: 0-bit diff across ne={256,2048,5120}, no_xn={0,1}, multi-pack + tail\n");
    }
    return bad;
}

int test_qsa_256k_decode_and_score_sizing(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    std::mt19937 rng(256001);

    // 1) Shared-K multi-row q4_qsa_score with at != nullptr (q4_qsa_score_batch_mma & Metal 4 q4_qsa_score_mpp_16x32)
    //    across rows={2,3,4,8,16} and causal block-4 boundary positions {2046,2047,2048,2049} + NaN future pool slots.
    {
        const int idx_heads = 16, idx_dim = 128, idx_block = 4;
        const float inv_sqrt_d = 1.0f / std::sqrt(float(idx_dim));

        struct DecodeScoreCase {
            int rows;
            int max_blocks;
            int score_stride;
            int64_t pos;
        };
        const DecodeScoreCase cases[] = {
            {2,  100,  100, 200},   // rows=2, max_blocks < 512 -> scalar fallback
            {2,  512,  520, 2046},  // rows=2, max_blocks == 512 threshold + causal boundary crossing
            {2, 1024, 1040, 2046},
            {2, 1024, 1040, 2047},
            {2, 1024, 1040, 2048},
            {2, 1024, 1040, 2049},
            {3, 1024, 1040, 2046},
            {4, 1024, 1040, 2046},
            {4, 1024, 1040, 2047},
            {4, 1024, 1040, 2048},
            {4, 1024, 1040, 2049},
            {8, 1024, 1040, 2046},
            {8, 1024, 1040, 2049},
            {16, 1024, 1040, 2047},
        };

        const char* prev_mpp_env = std::getenv("STRATA_METAL_QSA_MPP");
        const std::string prev_mpp = prev_mpp_env ? std::string(prev_mpp_env) : std::string();
        const bool had_mpp_env = (prev_mpp_env != nullptr);
        for (int mpp_mode : {0, 1}) {
            setenv("STRATA_METAL_QSA_MPP", mpp_mode ? "1" : "0", 1);
            int mode_bad = 0;
            float mode_max_err = 0.0f;
            for (const auto& tc : cases) {
                auto iq = values(size_t(tc.rows) * idx_heads * idx_dim, 0.5f);
                auto pool = values(size_t(tc.max_blocks) * idx_dim, 0.5f);
                const int64_t nv_max_all = (tc.pos + tc.rows) / idx_block;
                for (int b = int(std::max<int64_t>(0, nv_max_all)); b < tc.max_blocks; ++b) {
                    for (int d = 0; d < idx_dim; ++d)
                        pool[size_t(b) * idx_dim + d] = std::numeric_limits<float>::quiet_NaN();
                }

                Buffer diq(iq), dpool(pool);
                const size_t sc_elems = size_t(tc.rows) * size_t(tc.score_stride);
                std::vector<float> init_sc(sc_elems, 987.5f);
                Buffer dsc_at(sc_elems * 4), dsc_host(sc_elems * 4), dsc_ref(sc_elems * 4);
                dsc_at.put(init_sc.data(), sc_elems * 4);
                dsc_host.put(init_sc.data(), sc_elems * 4);
                dsc_ref.put(init_sc.data(), sc_elems * 4);

                Buffer dat(8);
                const long long h_at = static_cast<long long>(tc.pos);
                dat.put(&h_at, 8);

                g::metal::set_optimize(true);
                p::q4_qsa_score(diq.as(), dpool.as(), dsc_at.as(), tc.score_stride, tc.max_blocks,
                                idx_heads, idx_dim, idx_block, 0, tc.rows, s, dat.as<long long>());
                p::q4_qsa_score(diq.as(), dpool.as(), dsc_host.as(), tc.score_stride, tc.max_blocks,
                                idx_heads, idx_dim, idx_block, tc.pos, tc.rows, s, nullptr);
                g::metal::set_optimize(false);
                p::q4_qsa_score(diq.as(), dpool.as(), dsc_ref.as(), tc.score_stride, tc.max_blocks,
                                idx_heads, idx_dim, idx_block, 0, tc.rows, s, dat.as<long long>());
                ck(g::stream_synchronize(s));

                auto g_at = dsc_at.read(sc_elems);
                auto g_host = dsc_host.read(sc_elems);
                auto g_ref = dsc_ref.read(sc_elems);
                for (int t = 0; t < tc.rows; ++t) {
                    const int64_t nv = (tc.pos + t + 1) / idx_block;
                    for (int b = 0; b < tc.score_stride; ++b) {
                        const size_t idx = size_t(t) * size_t(tc.score_stride) + size_t(b);
                        const float va = g_at[idx], vh = g_host[idx], vr = g_ref[idx];
                        if (b >= tc.max_blocks) {
                            if (va != 987.5f || vh != 987.5f) ++mode_bad;
                            continue;
                        }
                        if (int64_t(b) >= nv) {
                            if (!(std::isinf(va) && va < 0.0f && std::isinf(vh) && vh < 0.0f)) ++mode_bad;
                            continue;
                        }
                        // Exact parity between at != nullptr and at == nullptr (same kernel)
                        if (va != vh) ++mode_bad;
                        // FP64 CPU reference check
                        double tot = 0.0;
                        for (int h = 0; h < idx_heads; ++h) {
                            double dot = 0.0;
                            for (int d = 0; d < idx_dim; ++d)
                                dot += double(iq[(size_t(t) * idx_heads + h) * idx_dim + d]) *
                                       double(pool[size_t(b) * idx_dim + d]);
                            if (dot > 0.0) tot += dot;
                        }
                        const float cpu_ref = float(tot) * inv_sqrt_d;
                        const float err_cpu = std::abs(va - cpu_ref);
                        const float err_gpu = std::abs(va - vr);
                        mode_max_err = std::max(mode_max_err, std::max(err_cpu, err_gpu));
                        if (!std::isfinite(va) || err_cpu > 2e-2f || err_gpu > 2e-2f) ++mode_bad;
                    }
                }
            }
            std::printf("q4_qsa_score(at!=null) mpp=%d (r=2,3,4,8,16 boundary): %d mismatches, max_abs_err=%g\n",
                        mpp_mode, mode_bad, mode_max_err);
            bad += mode_bad;

            // Metal Graph capture + 2 replays with dynamic *at advancing across block-4 boundary (2046 -> 2049)
            {
                const int rows = 4, max_blocks = 1024, stride = 1040;
                auto iq = values(size_t(rows) * idx_heads * idx_dim, 0.5f);
                auto pool = values(size_t(max_blocks) * idx_dim, 0.5f);
                Buffer diq(iq), dpool(pool);
                Buffer dsc_g(size_t(rows) * stride * 4), dsc_r(size_t(rows) * stride * 4), dat(8);
                const long long pos0 = 2046;
                dat.put(&pos0, 8);

                g::metal::set_optimize(true);
                g::Graph gr = nullptr;
                g::GraphExec gx = nullptr;
                ck(g::begin_capture(s));
                p::q4_qsa_score(diq.as(), dpool.as(), dsc_g.as(), stride, max_blocks,
                                idx_heads, idx_dim, idx_block, 0, rows, s, dat.as<long long>());
                ck(g::end_capture(s, &gr));
                ck(g::graph_instantiate(&gx, gr));

                int gmm = 0;
                for (long long rp : {2046LL, 2049LL}) {
                    dat.put(&rp, 8);
                    ck(g::graph_launch(gx, s));
                    g::metal::set_optimize(false);
                    p::q4_qsa_score(diq.as(), dpool.as(), dsc_r.as(), stride, max_blocks,
                                    idx_heads, idx_dim, idx_block, 0, rows, s, dat.as<long long>());
                    ck(g::stream_synchronize(s));
                    auto gg = dsc_g.read(size_t(rows) * stride);
                    auto grv = dsc_r.read(size_t(rows) * stride);
                    for (int t = 0; t < rows; ++t) {
                        const int64_t nv = (rp + t + 1) / idx_block;
                        for (int b = 0; b < max_blocks; ++b) {
                            const size_t idx = size_t(t) * stride + b;
                            if (int64_t(b) >= nv) {
                                if (!(std::isinf(gg[idx]) && gg[idx] < 0.0f)) ++gmm;
                            } else if (!std::isfinite(gg[idx]) || std::abs(gg[idx] - grv[idx]) > 2e-2f) {
                                ++gmm;
                            }
                        }
                    }
                }
                ck(g::graph_exec_destroy(gx));
                ck(g::graph_destroy(gr));
                std::printf("q4_qsa_score(at!=null) graph mpp=%d (2 replays 2046->2049): %d mismatches\n",
                            mpp_mode, gmm);
                bad += gmm;
            }
        }
        if (had_mpp_env) setenv("STRATA_METAL_QSA_MPP", prev_mpp.c_str(), 1);
        else unsetenv("STRATA_METAL_QSA_MPP");
    }

    // 2) q4_qsa_topk_large_2pass at 256K (nv=65535, 65536) & beyond (nv=70000) vs BOTH CPU exact reference & legacy kernel
    {
        auto order_key_cpu = [](float s_in) -> uint32_t {
            uint32_t b = 0;
            std::memcpy(&b, &s_in, 4);
            if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0u;  // NaN -> 0
            if ((b & 0x7FFFFFFFu) == 0u) b = 0u;              // -0.0f -> +0.0f
            return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
        };

        struct Topk256kCase {
            const char* name;
            int rows;
            int nv;
            int score_stride;
            int tail;
            int top_blocks;
            int idx_block;
            bool use_at;
            int pattern;  // 0=gaussian_random, 1=ties_at_high_ids, 2=all_equal_fb, 3=nan_inf_z0, 4=exact_eq_high_ids
        };
        const Topk256kCase cases[] = {
            {"nv65535_p262139_ties_at",   4, 65535, 65536, 0, 512, 4, true,  1},
            {"nv65535_p262141_tail2",     2, 65535, 65536, 2, 512, 4, false, 1},
            {"nv65536_p262143_ties_at",   4, 65536, 65536, 0, 512, 4, true,  1},
            {"nv65536_p262145_nan_tail2", 2, 65536, 65536, 2, 512, 4, false, 3},
            {"nv65536_all_equal_fb",      2, 65536, 65536, 1, 512, 4, true,  2},
            {"nv70000_mul4_ties_3p",      4, 70000, 70004, 3, 512, 4, true,  1},
            {"nv70000_nonmul4_ties_3p",   4, 70000, 70001, 3, 512, 4, false, 1},
            {"nv70000_top257_sentinel",   2, 70000, 70004, 2, 257, 4, true,  0},
            {"nv70000_top257_eq_direct",  2, 70000, 70004, 1, 257, 4, false, 4},
            {"nv70000_rand_eq_direct",    2, 70000, 70004, 0, 512, 4, false, 0},
        };
        std::normal_distribution<float> gauss(2.0f, 1.5f);
        for (const auto& tc : cases) {
            const int sel_cap = tc.top_blocks * tc.idx_block + tc.idx_block;
            const int64_t base_pos = int64_t(tc.nv) * tc.idx_block + tc.tail - 1;
            std::vector<float> h_sc(size_t(tc.rows) * size_t(tc.score_stride), -INFINITY);
            for (int r = 0; r < tc.rows; ++r) {
                const int nv_r = int((base_pos + r + 1) / tc.idx_block);
                const int lim = std::min(nv_r, tc.score_stride);
                for (int b = 0; b < lim; ++b) {
                    float v = std::max(0.0f, gauss(rng));
                    if (tc.pattern == 0) {
                        // Distinct Gaussian tail (bkt_cnt <= 2048, n_eq <= eq_budget) + guaranteed high-ID winners >= 65535
                        if (b == 65535 || b == 65536 || b == lim - 1) v = 14.0f + float(b & 7) * 0.25f;
                    } else if (tc.pattern == 1) {
                        // ~280-320 blocks strictly above 6.25f, ~900-1000 blocks tied at exactly 6.25f (<= 2048 -> fast path!)
                        // Explicitly exercise ties at 65534/65535 and (for nv > 65536, r >= 2) id_thr crossing 65536!
                        if (lim > 65536 && r >= 2) {
                            if ((b + r * 5) % 251 == 0) v = 10.0f + float(b % 13) * 0.25f;
                            else if (b >= 65000 && (b % 5 == 0)) v = 6.25f;
                            else v = -4.0f + std::sin(float(b + r) * 0.07f) * 3.0f;
                        } else if (b >= lim - 120) {
                            v = (b % 3 == 0) ? 11.5f : ((b % 3 == 1) ? 6.25f : -3.0f);
                        } else if ((b + r * 5) % 251 == 0) {
                            v = 10.0f + float(b % 13) * 0.25f;
                        } else if ((b + r * 7) % 79 == 0) {
                            v = 6.25f;
                        } else {
                            v = -4.0f + std::sin(float(b + r) * 0.07f) * 3.0f;
                        }
                    } else if (tc.pattern == 2) {
                        v = 1.5f;
                    } else if (tc.pattern == 3) {
                        const int m = (b + r * 5) % 29;
                        if (m == 0) v = std::numeric_limits<float>::quiet_NaN();
                        else if (m == 1) v = -INFINITY;
                        else if (m == 2 && b < 2000) v = INFINITY;
                        else if ((m == 3 || m == 4) && b > lim - 20000) v = (b & 1) ? -0.0f : +0.0f;
                        else if (m == 5 && b < 4000) v = 2.0f + float(b % 7) * 0.1f;
                        else v = -2.0f - float(b % 19) * 0.1f;
                    } else if (tc.pattern == 4) {
                        // Exact n_eq == eq_budget == 5 with all 5 threshold IDs >= 65535 (direct hist -> s_gt copy!)
                        const int gt_cnt = tc.top_blocks - 5;
                        if (b < gt_cnt) v = 12.0f + float(b % 17) * 0.125f;
                        else if (b == 65535 || b == 65536 || b == 66000 || b == 68000 || b == lim - 1) v = 6.25f;
                        else v = -3.0f + std::sin(float(b + r) * 0.11f) * 2.0f;
                    }
                    h_sc[size_t(r) * size_t(tc.score_stride) + size_t(b)] = v;
                }
            }

            Buffer dsc(h_sc);
            Buffer dids0(size_t(tc.rows) * size_t(sel_cap) * 4), dcnt0(size_t(tc.rows) * 4);
            Buffer dids1(size_t(tc.rows) * size_t(sel_cap) * 4), dcnt1(size_t(tc.rows) * 4);
            Buffer dat(8);
            const long long h_at = static_cast<long long>(base_pos);
            dat.put(&h_at, 8);
            const long long* at_p = tc.use_at ? dat.as<long long>() : nullptr;
            const int64_t call_pos = tc.use_at ? 0 : base_pos;

            g::metal::set_optimize(false);
            p::q4_qsa_topk(dsc.as(), tc.score_stride, dids0.as<int32_t>(), sel_cap, dcnt0.as<int32_t>(),
                           tc.top_blocks, tc.idx_block, call_pos, tc.rows, s, at_p);
            g::metal::set_optimize(true);
            p::q4_qsa_topk(dsc.as(), tc.score_stride, dids1.as<int32_t>(), sel_cap, dcnt1.as<int32_t>(),
                           tc.top_blocks, tc.idx_block, call_pos, tc.rows, s, at_p);
            ck(g::stream_synchronize(s));

            auto c0 = dcnt0.read<int32_t>(size_t(tc.rows));
            auto c1 = dcnt1.read<int32_t>(size_t(tc.rows));
            auto i0 = dids0.read<int32_t>(size_t(tc.rows) * size_t(sel_cap));
            auto i1 = dids1.read<int32_t>(size_t(tc.rows) * size_t(sel_cap));

            int mm = 0;
            for (int r = 0; r < tc.rows; ++r) {
                const int64_t p_r = base_pos + r;
                const int n_kv = int(p_r + 1);
                const int nv_r = n_kv / tc.idx_block;
                const int n_tail = n_kv - nv_r * tc.idx_block;
                const int ref_cnt = tc.top_blocks * tc.idx_block + n_tail;
                if (c1[size_t(r)] != ref_cnt || c0[size_t(r)] != ref_cnt) {
                    if (mm < 4) std::printf("FAIL topk256k %s r=%d cnt=%d gpu_ref=%d cpu_ref=%d\n",
                                            tc.name, r, c1[size_t(r)], c0[size_t(r)], ref_cnt);
                    ++mm;
                    continue;
                }
                // Independent CPU exact top-K (descending order_key_cpu, ascending block id tie-break, sorted ascending)
                std::vector<std::pair<uint32_t, int>> blk(static_cast<size_t>(nv_r));
                for (int b = 0; b < nv_r; ++b) {
                    const float sc_v = (b < tc.score_stride) ? h_sc[size_t(r) * size_t(tc.score_stride) + size_t(b)] : -INFINITY;
                    blk[size_t(b)] = {order_key_cpu(sc_v), b};
                }
                auto cmp = [](const std::pair<uint32_t, int>& a, const std::pair<uint32_t, int>& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                };
                std::nth_element(blk.begin(), blk.begin() + tc.top_blocks, blk.end(), cmp);
                std::vector<int> win(size_t(tc.top_blocks));
                for (int j = 0; j < tc.top_blocks; ++j) win[size_t(j)] = blk[size_t(j)].second;
                std::sort(win.begin(), win.end());

                for (int j = 0; j < ref_cnt; ++j) {
                    const int expected = (j < tc.top_blocks * tc.idx_block)
                        ? (win[size_t(j / tc.idx_block)] * tc.idx_block + (j % tc.idx_block))
                        : (nv_r * tc.idx_block + (j - tc.top_blocks * tc.idx_block));
                    const size_t idx = size_t(r) * size_t(sel_cap) + size_t(j);
                    if (i1[idx] != expected || i1[idx] != i0[idx]) {
                        if (mm < 4) std::printf("FAIL topk256k %s r=%d j=%d got=%d gpu_ref=%d cpu_ref=%d\n",
                                                tc.name, r, j, i1[idx], i0[idx], expected);
                        ++mm;
                    }
                }
            }
            std::printf("q4_qsa_topk_large_2pass 256k %s: %d mismatches\n", tc.name, mm);
            bad += mm;
        }

        // q4_qsa_topk_seqs_metal (per-row at[2*qi]) at 256K+ (nv up to 70000)
        {
            const int rows = 4, stride = 70004, top_b = 512, blk = 4, sel_cap = top_b * blk + blk;
            std::vector<float> h_sc(size_t(rows) * stride, -INFINITY);
            std::vector<long long> h_at(size_t(rows) * 2, 0);
            h_at[0] = 500LL * blk + 1;      // trivial (nv <= top_b)
            h_at[2] = 65535LL * blk + 2;    // 256K cliff edge (nv = 65535, tail = 3)
            h_at[4] = 65536LL * blk + 1;    // 256K exact (nv = 65536, tail = 2)
            h_at[6] = 70000LL * blk + 2;    // >256K (nv = 70000, tail = 3, start_shift = 16)
            for (int r = 0; r < rows; ++r) {
                const int nv_r = int((h_at[size_t(2 * r)] + 1) / blk);
                for (int b = 0; b < nv_r; ++b) {
                    float v = std::max(0.0f, gauss(rng));
                    if (r == 3) {
                        if (b % 251 == 0) v = 11.0f + float(b % 7) * 0.25f;
                        else if (b >= 65000 && (b % 5 == 0)) v = 6.25f;
                        else v = -3.0f + std::sin(float(b) * 0.09f) * 2.0f;
                    }
                    h_sc[size_t(r) * stride + size_t(b)] = v;
                }
            }
            Buffer dsc(h_sc), dat(h_at.size() * sizeof(long long));
            dat.put(h_at.data(), h_at.size() * sizeof(long long));
            Buffer dids0(size_t(rows) * sel_cap * 4), dcnt0(size_t(rows) * 4);
            Buffer dids1(size_t(rows) * sel_cap * 4), dcnt1(size_t(rows) * 4);

            g::metal::set_optimize(false);
            p::q4_qsa_topk_seqs_metal(dsc.as(), stride, dids0.as<int32_t>(), sel_cap, dcnt0.as<int32_t>(),
                                      top_b, blk, dat.as<long long>(), rows, s);
            g::metal::set_optimize(true);
            p::q4_qsa_topk_seqs_metal(dsc.as(), stride, dids1.as<int32_t>(), sel_cap, dcnt1.as<int32_t>(),
                                      top_b, blk, dat.as<long long>(), rows, s);
            ck(g::stream_synchronize(s));
            auto c0 = dcnt0.read<int32_t>(rows), c1 = dcnt1.read<int32_t>(rows);
            auto i0 = dids0.read<int32_t>(size_t(rows) * sel_cap), i1 = dids1.read<int32_t>(size_t(rows) * sel_cap);
            int mm = 0;
            for (int r = 0; r < rows; ++r) {
                if (c0[r] != c1[r]) { ++mm; continue; }
                for (int j = 0; j < c0[r]; ++j)
                    if (i0[size_t(r) * sel_cap + j] != i1[size_t(r) * sel_cap + j]) ++mm;
            }
            std::printf("q4_qsa_topk_large_2pass 256k seqs (nv up to 70000): %d mismatches\n", mm);
            bad += mm;
        }

        // Metal Graph capture + 2 replays crossing nv = 65535 -> 65537 (start_shift switching 8 -> 16)
        {
            const int rows = 4, stride = 65544, top_b = 512, blk = 4, sel_cap = top_b * blk + blk;
            Buffer dsc(size_t(rows) * stride * 4), dat(8);
            const long long init_pos = 65535LL * blk - 1;
            dat.put(&init_pos, 8);
            Buffer dids_g(size_t(rows) * sel_cap * 4), dcnt_g(size_t(rows) * 4);
            Buffer dids_r(size_t(rows) * sel_cap * 4), dcnt_r(size_t(rows) * 4);

            g::metal::set_optimize(true);
            g::Graph gr = nullptr;
            g::GraphExec gx = nullptr;
            ck(g::begin_capture(s));
            p::q4_qsa_topk(dsc.as(), stride, dids_g.as<int32_t>(), sel_cap, dcnt_g.as<int32_t>(),
                           top_b, blk, 0, rows, s, dat.as<long long>());
            ck(g::end_capture(s, &gr));
            ck(g::graph_instantiate(&gx, gr));

            int gmm = 0;
            const long long replay_pos[2] = {65535LL * blk - 1, 65537LL * blk - 1};
            for (int rep = 0; rep < 2; ++rep) {
                const long long rp = replay_pos[rep];
                dat.put(&rp, 8);
                std::vector<float> h_sc(size_t(rows) * stride, -INFINITY);
                for (int r = 0; r < rows; ++r) {
                    const int nv_r = int((rp + r + 1) / blk);
                    for (int b = 0; b < nv_r; ++b) {
                        float v = -3.0f + std::sin(float(b + r) * 0.07f) * 2.0f;
                        if ((b + r * 3) % 251 == 0) v = 10.5f + float(b % 9) * 0.25f;
                        else if (b >= 65000 && (b % 3 == 0)) v = 6.25f;
                        h_sc[size_t(r) * stride + size_t(b)] = v;
                    }
                }
                dsc.put(h_sc.data(), h_sc.size() * 4);
                ck(g::graph_launch(gx, s));
                g::metal::set_optimize(false);
                p::q4_qsa_topk(dsc.as(), stride, dids_r.as<int32_t>(), sel_cap, dcnt_r.as<int32_t>(),
                               top_b, blk, 0, rows, s, dat.as<long long>());
                ck(g::stream_synchronize(s));
                auto cg = dcnt_g.read<int32_t>(rows), cr = dcnt_r.read<int32_t>(rows);
                auto ig = dids_g.read<int32_t>(size_t(rows) * sel_cap), ir = dids_r.read<int32_t>(size_t(rows) * sel_cap);
                for (int r = 0; r < rows; ++r) {
                    if (cg[r] != cr[r]) ++gmm;
                    else for (int j = 0; j < cr[r]; ++j)
                        if (ig[size_t(r) * sel_cap + j] != ir[size_t(r) * sel_cap + j]) ++gmm;
                }
            }
            ck(g::graph_exec_destroy(gx));
            ck(g::graph_destroy(gr));
            std::printf("q4_qsa_topk_large_2pass graph 256k (nv 65535->65537): %d mismatches\n", gmm);
            bad += gmm;
        }

        // 256K decode bench: rows=4, nv=65536 with realistic Gaussian tail (bkt_cnt <= 2048 -> 2-pass fast path)
        {
            const int rows = 4, nv = 65536, top_b = 512, blk = 4, sel_cap = top_b * blk + blk;
            const int64_t pos = int64_t(nv) * blk - rows;
            std::normal_distribution<float> nd(2.0f, 1.5f);
            std::vector<float> h_sc(size_t(rows) * nv);
            for (float& v : h_sc) v = std::max(0.0f, nd(rng));
            Buffer dsc(h_sc), dids(size_t(rows) * sel_cap * 4), dcnt(size_t(rows) * 4);
            for (bool opt_mode : {false, true}) {
                g::metal::set_optimize(opt_mode);
                for (int it = 0; it < 3; ++it)
                    p::q4_qsa_topk(dsc.as(), nv, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                   top_b, blk, pos, rows, s, nullptr);
                ck(g::stream_synchronize(s));
                const int iters = 20;
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it)
                    p::q4_qsa_topk(dsc.as(), nv, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                   top_b, blk, pos, rows, s, nullptr);
                ck(g::stream_synchronize(s));
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
                const double gb_s = double(size_t(rows) * nv * 4) / (ms * 1e6);
                std::printf("  bench q4_qsa_topk_256k r=%d nv=%d (%s): %.3f ms (%.1f GB/s eff)\n",
                            rows, nv, opt_mode ? "large_2pass" : "legacy_4p  ", ms, gb_s);
            }
        }
    }

    // 3) Metal score_floats_ sizing check (batch vs few scratch at 64K, 128K, 256K & 1M, BasinKV, non-QSA NVFP4/F16)
    {
        int sz_bad = 0;
        const size_t qsa_part = 16ULL * 16ULL * 33ULL * 258ULL;            // 8.31 MiB (split-K partials)
        const size_t sf_64k_batch  = p::q4_metal_score_floats(65536,   16, 256, 8,  2051, 4, false, true,  true);
        const size_t sf_64k_few    = p::q4_metal_score_floats(65536,   16, 256, 8,  2051, 4, false, true,  false);
        const size_t sf_128k_batch = p::q4_metal_score_floats(131072,  16, 256, 8,  2051, 4, false, true,  true);
        const size_t sf_128k_few   = p::q4_metal_score_floats(131072,  16, 256, 8,  2051, 4, false, true,  false);
        const size_t sf_256k_batch = p::q4_metal_score_floats(262144,  16, 256, 8,  2051, 4, false, true,  true);
        const size_t sf_256k_few   = p::q4_metal_score_floats(262144,  16, 256, 8,  2051, 4, false, true,  false);
        const size_t sf_1m_batch   = p::q4_metal_score_floats(1048576, 16, 256, 8,  2051, 4, false, true,  true);
        const size_t sf_1m_few     = p::q4_metal_score_floats(1048576, 16, 256, 8,  2051, 4, false, true,  false);
        const size_t sf_1m_w80     = p::q4_metal_score_floats(1048576, 16, 256, 80, 2051, 4, false, true,  true);
        const size_t sf_basinkv    = p::q4_metal_score_floats(262144,  16, 256, 8,  2051, 4, true,  false, true);
        const size_t sf_dense_f16  = p::q4_metal_score_floats(262144,  16, 256, 8,  0,    0, false, false, true);
        const size_t sf_dense_nv4  = p::q4_metal_score_floats(262144,  16, 256, 8,  0,    0, false, true,  false);

        if (sf_64k_batch  != (8ULL << 20)) ++sz_bad;                       // 512 * 16384 = 32.00 MiB (1 chunk/512)
        if ((sf_64k_batch / 16384ULL) != 512ULL) ++sz_bad;
        if (sf_64k_few    != qsa_part) ++sz_bad;                           // 8.31 MiB resident decode scratch
        if (sf_128k_batch != (16ULL << 20)) ++sz_bad;                      // 512 * 32768 = 64.00 MiB (1 chunk/512)
        if ((sf_128k_batch / 32768ULL) != 512ULL) ++sz_bad;
        if (sf_128k_few   != qsa_part) ++sz_bad;                           // 8.31 MiB resident decode scratch
        if (sf_256k_batch != (16ULL << 20)) ++sz_bad;                      // 256 * 65536 = 64.00 MiB (2 chunks/512)
        if ((sf_256k_batch / 65536ULL) != 256ULL) ++sz_bad;
        if (sf_256k_few   != qsa_part) ++sz_bad;                           // 8.31 MiB resident decode scratch
        if ((sf_256k_few / 65536ULL) < 16ULL) ++sz_bad;                    // covers decode & ro_burst_graph (<= 15)
        if (sf_1m_batch   != (16ULL << 20)) ++sz_bad;                      // 64 * 262144 = 64.00 MiB (64-row MPP floor)
        if ((sf_1m_batch / 262144ULL) != 64ULL) ++sz_bad;
        if (sf_1m_few     != (16ULL * 262144ULL)) ++sz_bad;                // 16.00 MiB (covers ro_burst_graph <= 15)
        if ((sf_1m_few / 262144ULL) != 16ULL) ++sz_bad;
        if (sf_1m_w80     != (80ULL * 262144ULL)) ++sz_bad;                // respects window > min_rows
        if (sf_basinkv    != 0ULL) ++sz_bad;                               // 0 under BasinKV
        if (sf_dense_f16  != 0ULL) ++sz_bad;                               // 0 for non-QSA F16/Q8 on Metal
        if (sf_dense_nv4  != (16ULL * 16ULL * 32ULL * 258ULL)) ++sz_bad;   // keeps NVFP4 split-K for non-QSA
        std::printf("q4_metal_score_floats sizing (64K/128K/256K/1M batch=%.0f/%.0f/%.0f/%.0f MiB, few=%.2f/%.2f/%.2f/%.2f MiB): %d mismatches\n",
                    double(sf_64k_batch * 4ULL) / 1048576.0, double(sf_128k_batch * 4ULL) / 1048576.0,
                    double(sf_256k_batch * 4ULL) / 1048576.0, double(sf_1m_batch * 4ULL) / 1048576.0,
                    double(sf_64k_few * 4ULL) / 1048576.0, double(sf_128k_few * 4ULL) / 1048576.0,
                    double(sf_256k_few * 4ULL) / 1048576.0, double(sf_1m_few * 4ULL) / 1048576.0, sz_bad);
        bad += sz_bad;
    }

    g::metal::set_optimize(prev_opt);
    return bad;
}


int test_qsa_idx_pool_f16_parity(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    const char* prev_mpp_raw = std::getenv("STRATA_METAL_QSA_MPP");
    const bool had_prev_mpp = (prev_mpp_raw != nullptr);
    const std::string prev_mpp = had_prev_mpp ? std::string(prev_mpp_raw) : std::string();
    auto restore_env = [&]() {
        if (had_prev_mpp) setenv("STRATA_METAL_QSA_MPP", prev_mpp.c_str(), 1);
        else unsetenv("STRATA_METAL_QSA_MPP");
        g::metal::set_optimize(prev_opt);
    };
    g::metal::set_optimize(true);

    auto f32_to_clamped_f16 = [](float x) -> uint16_t {
        if (std::isnan(x)) return 0x7E00u;
        const float c = x < -65504.0f ? -65504.0f : (x > 65504.0f ? 65504.0f : x);
        return strata::quant::fp32_to_fp16(c);
    };
    auto make_buf = [&](const auto& vec) {
        auto b = std::make_unique<Buffer>(vec.size() * sizeof(vec[0]));
        b->put(vec.data(), vec.size() * sizeof(vec[0]));
        return b;
    };

    const int idx_dim = 128, idx_block = 4, n_rot = 64, sections = 24;
    const float theta_scale = std::pow(10000000.0f, -2.0f / float(n_rot));
    const float eps = 1e-6f;

    // 1) q4_idx_store_pool_f16: large batch (pool_only + save_tail, rows=133) + small (41, 5) + overflow clamp + block_axes
    {
        constexpr int kRing = 128;
        const int total_rows = 179;
        auto kraw = values(total_rows * idx_dim, 0.6f);
        auto wn = values(idx_dim, 0.2f);
        for (auto& v : wn) v += 1.0f;
        // Inject extreme weights on two lanes to verify [-65504, 65504] clamping prevents FP16 +/-Inf
        wn[3] = 2.0e5f;
        wn[97] = -2.0e5f;
        const int max_b = total_rows / idx_block;
        std::vector<int32_t> h_axes(size_t(total_rows) * 3);
        for (int t = 0; t < total_rows; ++t) {
            h_axes[size_t(t) * 3 + 0] = t / 4;
            h_axes[size_t(t) * 3 + 1] = (t % 7) + 1;
            h_axes[size_t(t) * 3 + 2] = (t % 5) + 2;
        }
        Buffer dkraw(kraw), dwn(wn), daxes(h_axes.size() * sizeof(int32_t));
        daxes.put(h_axes.data(), h_axes.size() * sizeof(int32_t));
        Buffer dring_f32(kRing * idx_dim * 4), dring_f16(kRing * idx_dim * 4);
        Buffer dpool_f32(max_b * idx_dim * 4), dpool_f16(max_b * idx_dim * 2);
        ck(g::memset_async(dring_f32.ptr, 0, kRing * idx_dim * 4, s));
        ck(g::memset_async(dring_f16.ptr, 0, kRing * idx_dim * 4, s));
        ck(g::memset_async(dpool_f32.ptr, 0, max_b * idx_dim * 4, s));
        ck(g::memset_async(dpool_f16.ptr, 0, max_b * idx_dim * 2, s));

        p::q4_idx_store_pool(dkraw.as(), dwn.as(), dring_f32.as(), dpool_f32.as(),
                             idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 133, eps, s, nullptr, daxes.as<int32_t>());
        p::q4_idx_store_pool(dkraw.as() + 133 * idx_dim, dwn.as(), dring_f32.as(), dpool_f32.as(),
                             idx_dim, idx_block, n_rot, theta_scale, sections, 133, 133, 41, eps, s);
        p::q4_idx_store_pool(dkraw.as() + 174 * idx_dim, dwn.as(), dring_f32.as(), dpool_f32.as(),
                             idx_dim, idx_block, n_rot, theta_scale, sections, 174, 174, 5, eps, s);

        p::q4_idx_store_pool_f16(dkraw.as(), dwn.as(), dring_f16.as(), dpool_f16.as<uint16_t>(),
                                 idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 133, eps, s, nullptr, daxes.as<int32_t>());
        p::q4_idx_store_pool_f16(dkraw.as() + 133 * idx_dim, dwn.as(), dring_f16.as(), dpool_f16.as<uint16_t>(),
                                 idx_dim, idx_block, n_rot, theta_scale, sections, 133, 133, 41, eps, s);
        p::q4_idx_store_pool_f16(dkraw.as() + 174 * idx_dim, dwn.as(), dring_f16.as(), dpool_f16.as<uint16_t>(),
                                 idx_dim, idx_block, n_rot, theta_scale, sections, 174, 174, 5, eps, s);
        ck(g::stream_synchronize(s));

        auto ref_f32 = dpool_f32.read(size_t(max_b) * idx_dim);
        auto got_f16 = dpool_f16.read<uint16_t>(size_t(max_b) * idx_dim);
        int bit_mm = 0, inf_cnt = 0;
        for (size_t i = 0; i < ref_f32.size(); ++i) {
            const uint16_t exp_h = f32_to_clamped_f16(ref_f32[i]);
            if (got_f16[i] != exp_h) ++bit_mm;
            if ((got_f16[i] & 0x7FFFu) >= 0x7C00u) ++inf_cnt;
        }
        auto ring_ref = dring_f32.read<uint32_t>(kRing * idx_dim);
        auto ring_got = dring_f16.read<uint32_t>(kRing * idx_dim);
        const int ring_mm = (std::memcmp(ring_ref.data(), ring_got.data(), ring_ref.size() * 4) != 0) ? 1 : 0;
        std::printf("q4_idx_store_pool_f16 (large+small+axes+clamp): %d bit mismatches, %d non-finite, %d ring diff\n",
                    bit_mm, inf_cnt, ring_mm);
        bad += bit_mm + inf_cnt + ring_mm;
    }

    // 2) q4_idx_store_pool_seqs_f16: 3 sequences with m = {1, 5, 3} spanning block boundaries -> 0 bit mismatches vs FP32 cast
    {
        constexpr int kRing = 128;
        const int seq_pos0[3] = {15, 22, 31};
        const int seq_m[3] = {1, 5, 3};
        const int total_rows = 9;
        const int max_b = 12;

        auto kraw = values(total_rows * idx_dim, 0.5f);
        auto wn = values(idx_dim, 0.2f);
        for (auto& v : wn) v += 1.0f;
        wn[11] = 1.5e5f;

        std::vector<long long> h_at(total_rows * 2);
        std::vector<std::unique_ptr<Buffer>> rings_f32, rings_f16, pools_f32, pools_f16;
        for (int si = 0; si < 3; ++si) {
            auto rinit = values(kRing * idx_dim, 0.4f + 0.1f * si);
            auto pinit32 = std::vector<float>(max_b * idx_dim, 0.0f);
            auto pinit16 = std::vector<uint16_t>(max_b * idx_dim, 0u);
            rings_f32.push_back(make_buf(rinit));
            rings_f16.push_back(make_buf(rinit));
            pools_f32.push_back(make_buf(pinit32));
            pools_f16.push_back(make_buf(pinit16));
        }
        Buffer dkraw(kraw), dwn(wn);
        p::Q4IdxSeqs iseq32{};
        p::Q4IdxSeqsF16 iseq16{};
        int row = 0;
        for (int si = 0; si < 3; ++si) {
            for (int j = 0; j < seq_m[si]; ++j) {
                h_at[2 * row] = seq_pos0[si] + j;
                h_at[2 * row + 1] = seq_pos0[si] + j;
                iseq32.raw_ring[row] = rings_f32[si]->as();
                iseq32.pool[row] = pools_f32[si]->as();
                iseq16.raw_ring[row] = rings_f16[si]->as();
                iseq16.pool[row] = pools_f16[si]->as<uint16_t>();
                ++row;
            }
        }
        auto dat = make_buf(h_at);
        p::q4_idx_store_pool_seqs(dkraw.as(), dwn.as(), iseq32, dat->as<long long>(),
                                  idx_dim, idx_block, n_rot, theta_scale, sections, total_rows, eps, s);
        p::q4_idx_store_pool_seqs_f16(dkraw.as(), dwn.as(), iseq16, dat->as<long long>(),
                                      idx_dim, idx_block, n_rot, theta_scale, sections, total_rows, eps, s);
        ck(g::stream_synchronize(s));
        int bit_mm = 0, ring_mm = 0;
        for (int si = 0; si < 3; ++si) {
            auto pf32 = pools_f32[si]->read(max_b * idx_dim);
            auto pf16 = pools_f16[si]->read<uint16_t>(max_b * idx_dim);
            for (size_t i = 0; i < pf32.size(); ++i) {
                if (pf16[i] != f32_to_clamped_f16(pf32[i])) ++bit_mm;
            }
            auto r32 = rings_f32[si]->read<uint32_t>(kRing * idx_dim);
            auto r16 = rings_f16[si]->read<uint32_t>(kRing * idx_dim);
            if (std::memcmp(r32.data(), r16.data(), r32.size() * 4) != 0) ++ring_mm;
        }
        std::printf("q4_idx_store_pool_seqs_f16: %d bit mismatches, %d ring diff\n", bit_mm, ring_mm);
        bad += bit_mm + ring_mm;
    }

    // 3) q4_qsa_score_f16 across ALL 4 score kernels:
    //    - q4_qsa_score_f16_kernel (rows=1, bpw=1/4, idx_dim=128 & 64, multi-row at!=null MPP=0)
    //    - q4_qsa_score_batch_mma_f16 (rows=4/17, MPP=0, at==null)
    //    - q4_qsa_score_mpp_32x64_f16 (rows=24, MPP=1; rows=64 max_blocks=40 MPP=1)
    //    - q4_qsa_score_mpp_64x64_f16k DIRECT on idx_pool_f16 without pack_k (max_blocks=64, 100 exact-size, 1027, 16384)
    {
        struct F16ScoreCase {
            const char* name;
            int rows;
            int max_blocks;
            int score_stride;
            int64_t pos;
            int idx_heads;
            int idx_dim;
            bool use_at;
            int mpp_mode;  // 0 or 1
        };
        const F16ScoreCase cases[] = {
            {"scalar_r1_b100_d128",      1,   100,   100,   380, 16, 128, false, 0},
            {"scalar_r1_b1027_bpw4",     1,  1027,  1040,  4050, 16, 128, true,  0},
            {"scalar_r1_b100_d64",       1,   100,   100,   350,  8,  64, false, 0},
            {"scalar_r4_b100_at",        4,   100,   100,   320, 16, 128, true,  0},
            {"mma_r4_b100",              4,   100,   100,   300, 16, 128, false, 0},
            {"mma_r17_b1027",           17,  1027,  1040,  3500, 16, 128, false, 0},
            {"mpp32x64_r24_b100_host",  24,   100,   100,   300, 16, 128, false, 1},
            {"mpp32x64_r24_b100_at",    24,   100,   108,   280, 16, 128, true,  1},
            {"mpp32x64_r64_b40_small",  64,    40,    40,   100, 16, 128, false, 1},
            {"mpp64x64_r64_b64_mul64",  64,    64,    64,   200, 16, 128, false, 1},
            {"mpp64x64_r64_b100_full",  64,   100,   100,   396, 16, 128, false, 1}, // non-mul64 exact buf, nv_max > max_blocks
            {"mpp64x64_r64_b100_part",  64,   100,   100,   236, 16, 128, true,  1}, // non-mul64 exact buf, nv_max=75 < 100 + NaN tail
            {"mpp64x64_r64_b1027_at",   64,  1027,  1040,  3500, 16, 128, true,  1},
            {"mpp64x64_r512_b16384",   512, 16384, 16384, 64000, 16, 128, false, 1},
        };
        for (const auto& tc : cases) {
            auto iq = values(size_t(tc.rows) * tc.idx_heads * tc.idx_dim, 0.5f);
            auto pool_f32 = values(size_t(tc.max_blocks) * tc.idx_dim, 0.5f);
            std::vector<uint16_t> pool_f16(size_t(tc.max_blocks) * tc.idx_dim);
            const int64_t nv_max_all = (tc.pos + tc.rows) / idx_block;
            for (int b = 0; b < tc.max_blocks; ++b) {
                for (int d = 0; d < tc.idx_dim; ++d) {
                    const size_t i = size_t(b) * tc.idx_dim + d;
                    if (b >= int(std::max<int64_t>(0, nv_max_all))) {
                        pool_f32[i] = std::numeric_limits<float>::quiet_NaN();
                        pool_f16[i] = 0x7E00u;
                    } else {
                        pool_f16[i] = f32_to_clamped_f16(pool_f32[i]);
                    }
                }
            }
            Buffer diq(iq), dpool32(pool_f32);
            // Exact byte size (NOT padded to 64 blocks) to catch any OOB read in mpp_64x64_f16k
            Buffer dpool16(pool_f16.size() * sizeof(uint16_t));
            dpool16.put(pool_f16.data(), pool_f16.size() * sizeof(uint16_t));
            Buffer dsc32(size_t(tc.rows) * tc.score_stride * 4), dsc16(size_t(tc.rows) * tc.score_stride * 4);
            std::vector<float> init_sc(size_t(tc.rows) * tc.score_stride, 777.0f);
            dsc32.put(init_sc.data(), init_sc.size() * 4);
            dsc16.put(init_sc.data(), init_sc.size() * 4);

            Buffer dat(8);
            const long long h_at = static_cast<long long>(tc.pos);
            dat.put(&h_at, 8);
            const long long* at_p = tc.use_at ? dat.as<long long>() : nullptr;
            const int64_t call_pos = tc.use_at ? 0 : tc.pos;

            setenv("STRATA_METAL_QSA_MPP", tc.mpp_mode ? "1" : "0", 1);
            p::q4_qsa_score(diq.as(), dpool32.as(), dsc32.as(), tc.score_stride, tc.max_blocks,
                            tc.idx_heads, tc.idx_dim, idx_block, call_pos, tc.rows, s, at_p);
            p::q4_qsa_score_f16(diq.as(), dpool16.as<uint16_t>(), dsc16.as(), tc.score_stride, tc.max_blocks,
                                tc.idx_heads, tc.idx_dim, idx_block, call_pos, tc.rows, s, at_p);
            ck(g::stream_synchronize(s));

            auto g32 = dsc32.read(size_t(tc.rows) * tc.score_stride);
            auto g16 = dsc16.read(size_t(tc.rows) * tc.score_stride);
            int mm = 0;
            float max_err = 0.0f;
            for (int t = 0; t < tc.rows; ++t) {
                for (int b = 0; b < tc.score_stride; ++b) {
                    const size_t idx = size_t(t) * tc.score_stride + b;
                    const float a = g32[idx], c = g16[idx];
                    if (b >= tc.max_blocks) {
                        if (a != 777.0f || c != 777.0f) ++mm;
                    } else if (!std::isfinite(a) || !std::isfinite(c)) {
                        if (!(std::isinf(a) && std::isinf(c) && a < 0.0f && c < 0.0f)) ++mm;
                    } else {
                        const float err = std::abs(c - a);
                        max_err = std::max(max_err, err);
                        if (err > 2e-3f) ++mm;
                    }
                }
            }
            std::printf("q4_qsa_score_f16 %s: %d mismatches, max_abs_err=%g\n", tc.name, mm, max_err);
            bad += mm;
        }
    }

    // 4) q4_qsa_score_seqs_metal_f16 vs q4_qsa_score_seqs_metal (3 seqs, mixed dense+sparse)
    {
        const int idx_heads = 16;
        const int seq_pos0[3] = {600, 2600, 2400};
        const int seq_m[3] = {2, 4, 1};
        const int rows = 7;
        const int max_blocks = 2610 / idx_block;
        auto iq = values(size_t(rows) * idx_heads * idx_dim, 0.4f);
        std::vector<long long> h_at(size_t(rows) * 2);
        std::vector<std::unique_ptr<Buffer>> pools32, pools16;
        for (int si = 0; si < 3; ++si) {
            const int nb = (seq_pos0[si] + seq_m[si]) / idx_block + 2;
            auto pf32 = values(size_t(nb) * idx_dim, 0.45f + 0.05f * si);
            std::vector<uint16_t> pf16(pf32.size());
            for (size_t i = 0; i < pf32.size(); ++i) pf16[i] = f32_to_clamped_f16(pf32[i]);
            pools32.push_back(make_buf(pf32));
            pools16.push_back(make_buf(pf16));
        }
        const float* ptrs32[32]{};
        const uint16_t* ptrs16[32]{};
        int r = 0;
        for (int si = 0; si < 3; ++si) {
            for (int j = 0; j < seq_m[si]; ++j) {
                h_at[2 * r] = seq_pos0[si] + j;
                h_at[2 * r + 1] = seq_pos0[si] + j;
                ptrs32[r] = pools32[si]->as();
                ptrs16[r] = pools16[si]->as<uint16_t>();
                ++r;
            }
        }
        Buffer diq(iq);
        auto dat = make_buf(h_at);
        Buffer dsc32(size_t(rows) * max_blocks * 4), dsc16(size_t(rows) * max_blocks * 4);
        p::q4_qsa_score_seqs_metal(diq.as(), ptrs32, dsc32.as(), max_blocks, max_blocks,
                                   idx_heads, idx_dim, idx_block, dat->as<long long>(), rows, s);
        p::q4_qsa_score_seqs_metal_f16(diq.as(), ptrs16, dsc16.as(), max_blocks, max_blocks,
                                       idx_heads, idx_dim, idx_block, dat->as<long long>(), rows, s);
        ck(g::stream_synchronize(s));
        auto g32 = dsc32.read(size_t(rows) * max_blocks);
        auto g16 = dsc16.read(size_t(rows) * max_blocks);
        int mm = 0;
        float max_err = 0.0f;
        for (size_t i = 0; i < g32.size(); ++i) {
            const float a = g32[i], c = g16[i];
            if (!std::isfinite(a) || !std::isfinite(c)) {
                if (!(std::isinf(a) && std::isinf(c) && a < 0.0f && c < 0.0f)) ++mm;
            } else {
                const float err = std::abs(c - a);
                max_err = std::max(max_err, err);
                if (err > 2e-3f) ++mm;
            }
        }
        std::printf("q4_qsa_score_seqs_metal_f16: %d mismatches, max_abs_err=%g\n", mm, max_err);
        bad += mm;
    }

    // 5) FP16 <-> FP32 serialization round-trip (all 65536 half bit patterns + unaligned save/load block mapping)
    {
        int rt_mm = 0;
        for (uint32_t h = 0; h < 65536u; ++h) {
            const uint16_t h16 = static_cast<uint16_t>(h);
            const uint16_t exp_bits = h16 & 0x7C00u;
            const float f = strata::quant::fp16_to_fp32(h16);
            const uint16_t back = f32_to_clamped_f16(f);
            if (exp_bits < 0x7C00u) {
                // Every finite FP16 (normal, subnormal, +0, -0) round-trips bit-identically through FP32
                if (back != h16) ++rt_mm;
            } else if ((h16 & 0x03FFu) == 0u) {
                // +/-Inf clamps to +/-65504 (0x7BFF / 0xFBFF)
                const uint16_t want = (h16 & 0x8000u) ? 0xFBFFu : 0x7BFFu;
                if (back != want) ++rt_mm;
            } else {
                // NaN maps to canonical quiet NaN 0x7E00
                if (back != 0x7E00u) ++rt_mm;
            }
        }
        if (f32_to_clamped_f16(1e9f) != 0x7BFFu || f32_to_clamped_f16(-1e9f) != 0xFBFFu) ++rt_mm;

        // Unaligned save/load card-row mapping (first=1, n=15, r=4 -> blocks 0..3 at rows 2,6,10,14)
        const int64_t r = 4, first = 1, n = 15;
        const int64_t b0 = (first + r) / r - 1;
        const int64_t b1 = (first + n) / r;
        const size_t nb = size_t(b1 - b0);
        const size_t f32_key_b = size_t(idx_dim) * sizeof(float);
        auto src_f = values(size_t(b1) * idx_dim, 5.0f);
        std::vector<uint16_t> dev_f16(size_t(b1) * idx_dim);
        for (size_t i = 0; i < src_f.size(); ++i) dev_f16[i] = f32_to_clamped_f16(src_f[i]);
        std::vector<uint8_t> card(size_t(n) * f32_key_b, 0u);
        for (size_t bi = 0; bi < nb; ++bi) {
            std::vector<float> tmp(idx_dim);
            for (int d = 0; d < idx_dim; ++d)
                tmp[d] = strata::quant::fp16_to_fp32(dev_f16[size_t(b0 + int64_t(bi)) * idx_dim + d]);
            const size_t row_idx = size_t((b0 + int64_t(bi)) * r + r - 1 - first);
            std::memcpy(card.data() + row_idx * f32_key_b, tmp.data(), f32_key_b);
        }
        std::vector<uint16_t> restored_f16(size_t(b1) * idx_dim, 0xBEEFu);
        for (size_t bi = 0; bi < nb; ++bi) {
            std::vector<float> tmp(idx_dim);
            const size_t row_idx = size_t((b0 + int64_t(bi)) * r + r - 1 - first);
            std::memcpy(tmp.data(), card.data() + row_idx * f32_key_b, f32_key_b);
            for (int d = 0; d < idx_dim; ++d)
                restored_f16[size_t(b0 + int64_t(bi)) * idx_dim + d] = f32_to_clamped_f16(tmp[d]);
        }
        for (size_t i = size_t(b0) * idx_dim; i < size_t(b1) * idx_dim; ++i) {
            if (restored_f16[i] != dev_f16[i]) ++rt_mm;
        }
        std::printf("qsa_idx_pool_f16 save/load round-trip: %d mismatches\n", rt_mm);
        bad += rt_mm;
    }

    restore_env();
    return bad;
}

int test_kv_seqs_nvfp4_parity(g::Stream s) {
    int bad = 0;
    auto make_buf = [](const auto& vec) {
        auto b = std::make_unique<Buffer>(vec.size() * sizeof(vec[0]));
        b->put(vec.data(), vec.size() * sizeof(vec[0]));
        return b;
    };

    // 0) Default env gate check (STRATA_METAL_BATCH_NVFP4 defaults ON when unset) + n_head <= 0 safety guard
    if (std::getenv("STRATA_METAL_BATCH_NVFP4") == nullptr && !p::q4_metal_batch_nvfp4_enabled()) {
        std::printf("FAIL: q4_metal_batch_nvfp4_enabled() expected true by default\n");
        ++bad;
    }
    {
        p::Q4MetalKvSeqs dummy{};
        dummy.n_rows = 1;
        dummy.is_nvfp4 = 1;
        float f = 0.0f;
        long long ll = 0;
        int32_t i32 = 0;
        if (p::q4_attend_seqs_256_metal(&f, dummy, &ll, 16, &f, nullptr, nullptr, 0, 2, 1.0f, s) ||
            p::q4_attend_seqs_256_qsa_metal(&f, dummy, &i32, 16, &i32, 16, &f, nullptr, nullptr, 0, 2, 1.0f, s)) {
            std::printf("FAIL: q4_attend_seqs_256*_metal must reject n_head <= 0\n");
            ++bad;
        }
    }

    // 1) q4_kv_store_seqs_metal (is_nvfp4=1): 0-byte exact vs q4_kv_store_nvfp4,
    //    including non-adjacent shared-sequence rows and both dim=256 and dim=48 (dim%32==16).
    for (int dim : {256, 48}) {
        const int n_kv = 2;
        const int kv_elems = n_kv * dim;
        const int n_rows = 8;
        const int n_seqs = 4;
        const int max_pos = 128;
        const size_t row_b = p::kv_nvfp4_bytes_per_row(n_kv, dim);
        const size_t pool_b = size_t(max_pos) * row_b;

        const int seq_of[8] = {0, 1, 0, 2, 1, 3, 2, 0};
        const long long pos_of[8] = {0, 17, 5, 102, 18, 0, 103, 12};

        auto hk = values(size_t(n_rows) * kv_elems, 3.5f);
        auto hv = values(size_t(n_rows) * kv_elems, 3.5f);
        // Inject edge values (0, tiny subnormals, saturation > 448*6) into row 0
        hk[0] = 0.0f; hk[1] = -0.0f; hk[2] = 1e-4f; hk[3] = 5000.0f; hk[4] = -5000.0f;
        hv[0] = 0.0f; hv[1] = 0.002f; hv[2] = -0.002f; hv[3] = 100.0f;

        std::vector<long long> h_at(size_t(n_rows) * 2, 0);
        for (int r = 0; r < n_rows; ++r) {
            h_at[2 * r] = pos_of[r];
            h_at[2 * r + 1] = pos_of[r];
        }

        std::vector<uint8_t> sentinel(pool_b, 0xA5u);
        std::vector<std::unique_ptr<Buffer>> kg, vg, kr, vr;
        for (int si = 0; si < n_seqs; ++si) {
            kg.push_back(make_buf(sentinel));
            vg.push_back(make_buf(sentinel));
            kr.push_back(make_buf(sentinel));
            vr.push_back(make_buf(sentinel));
        }

        Buffer dk(hk), dv(hv);
        auto dat = make_buf(h_at);

        p::Q4MetalKvSeqs kv_seqs{};
        kv_seqs.n_rows = n_rows;
        kv_seqs.is_nvfp4 = 1;
        for (int r = 0; r < n_rows; ++r) {
            kv_seqs.k_data[r] = kg[seq_of[r]]->ptr;
            kv_seqs.v_data[r] = vg[seq_of[r]]->ptr;
        }
        p::q4_kv_store_seqs_metal(dk.as(), dv.as(), kv_seqs, dat->as<long long>(), kv_elems, s, dim);

        for (int r = 0; r < n_rows; ++r) {
            p::q4_kv_store_nvfp4(dk.as() + size_t(r) * kv_elems, dv.as() + size_t(r) * kv_elems,
                                 kr[seq_of[r]]->as<uint8_t>(), vr[seq_of[r]]->as<uint8_t>(),
                                 n_kv, dim, pos_of[r], 1, s, 0);
        }
        ck(g::stream_synchronize(s));

        int mm = 0;
        for (int si = 0; si < n_seqs; ++si) {
            auto gk = kg[si]->read<uint8_t>(pool_b);
            auto rk = kr[si]->read<uint8_t>(pool_b);
            auto gv = vg[si]->read<uint8_t>(pool_b);
            auto rv = vr[si]->read<uint8_t>(pool_b);
            for (size_t i = 0; i < pool_b; ++i) {
                if (gk[i] != rk[i]) ++mm;
                if (gv[i] != rv[i]) ++mm;
            }
        }
        std::printf("q4_kv_store_seqs_metal nvfp4 dim=%d: %d byte mismatches out of %zu\n",
                    dim, mm, size_t(n_seqs) * pool_b * 2);
        bad += mm;
    }

    // 2) q4_attend_seqs_256_metal (dense NVFP4): n_rows in {1, 2, 4, 8}, splits==1 & splits>1,
    //    pos==0 single-token, non-adjacent shared seqs, partial GQA tile (n_head=6), FP32 + gated FP32 + fused Q8_1.
    struct DenseCase {
        int n_rows;
        int n_head;
        int n_kv;
        int max_room;
        long long pos[8];
        int seq[8];
    };
    const DenseCase dense_cases[] = {
        {1, 16, 2,   16, {0},                          {0}},
        {1, 16, 2,  512, {255},                        {0}},
        {2, 16, 2,   32, {0, 15},                      {0, 1}},
        {2,  6, 2,  640, {0, 310},                     {0, 1}},
        {4, 16, 2,  600, {0, 37, 290, 64},             {0, 1, 2, 0}},
        {8, 16, 2, 1024, {0, 19, 1, 511, 140, 32, 512, 65}, {0, 1, 0, 2, 1, 3, 2, 0}},
    };
    for (const DenseCase& dc : dense_cases) {
        const int dim = 256;
        const int n_rows = dc.n_rows;
        const int n_head = dc.n_head;
        const int n_kv = dc.n_kv;
        const float scale = 1.0f / std::sqrt(float(dim));
        int n_seqs = 0;
        long long max_seq_len[8]{};
        for (int r = 0; r < n_rows; ++r) {
            n_seqs = std::max(n_seqs, dc.seq[r] + 1);
            max_seq_len[dc.seq[r]] = std::max(max_seq_len[dc.seq[r]], dc.pos[r] + 1);
        }

        const size_t row_b = p::kv_nvfp4_bytes_per_row(n_kv, dim);
        std::vector<std::unique_ptr<Buffer>> knv4, vnv4;
        for (int si = 0; si < n_seqs; ++si) {
            const int len = int(max_seq_len[si]) + 2;
            auto kf = values(size_t(len) * n_kv * dim, 0.7f + 0.1f * si);
            auto vf = values(size_t(len) * n_kv * dim, 0.7f + 0.13f * si);
            Buffer dkf(kf), dvf(vf);
            auto dkn = std::make_unique<Buffer>(size_t(len) * row_b);
            auto dvn = std::make_unique<Buffer>(size_t(len) * row_b);
            p::q4_kv_store_nvfp4(dkf.as(), dvf.as(), dkn->as<uint8_t>(), dvn->as<uint8_t>(),
                                 n_kv, dim, 0, len, s, 0);
            knv4.push_back(std::move(dkn));
            vnv4.push_back(std::move(dvn));
        }

        auto q = values(size_t(n_rows) * n_head * dim, 0.45f);
        auto qg = values(size_t(n_rows) * n_head * (2 * dim), 0.6f);
        std::vector<long long> h_at(size_t(n_rows) * 2);
        p::Q4MetalKvSeqs kv_seqs{};
        kv_seqs.n_rows = n_rows;
        kv_seqs.is_nvfp4 = 1;
        for (int r = 0; r < n_rows; ++r) {
            h_at[2 * r] = dc.pos[r];
            h_at[2 * r + 1] = dc.pos[r];
            kv_seqs.k_data[r] = knv4[dc.seq[r]]->ptr;
            kv_seqs.v_data[r] = vnv4[dc.seq[r]]->ptr;
        }

        Buffer dq(q), dqg(qg);
        auto dat = make_buf(h_at);
        const size_t out_n = size_t(n_rows) * n_head * dim;
        const size_t q8_b = k::native_q8_1_bytes(n_head * dim, n_rows);
        Buffer dout_got(out_n * 4), dout_gated(out_n * 4), dout_ref(out_n * 4);
        Buffer dq8_got(q8_b), dq8_ref(q8_b);

        bool ok0 = p::q4_attend_seqs_256_metal(dq.as(), kv_seqs, dat->as<long long>(), dc.max_room,
                                               dout_got.as(), nullptr, nullptr, n_head, n_kv, scale, s);
        bool ok1 = p::q4_attend_seqs_256_metal(dq.as(), kv_seqs, dat->as<long long>(), dc.max_room,
                                               dout_gated.as(), dqg.as(), nullptr, n_head, n_kv, scale, s);
        bool ok2 = p::q4_attend_seqs_256_metal(dq.as(), kv_seqs, dat->as<long long>(), dc.max_room,
                                               nullptr, dqg.as(), dq8_got.ptr, n_head, n_kv, scale, s);
        if (!ok0 || !ok1 || !ok2) {
            std::printf("FAIL: q4_attend_seqs_256_metal(nvfp4) returned false (n_rows=%d n_head=%d)\n", n_rows, n_head);
            ++bad;
            continue;
        }

        const size_t part_floats = size_t(4) * n_head * 32 * (dim + 2);
        Buffer dpart(part_floats * 4);
        for (int r = 0; r < n_rows; ++r) {
            p::q4_attend_nvfp4(dq.as() + size_t(r) * n_head * dim,
                               knv4[dc.seq[r]]->as<uint8_t>(), vnv4[dc.seq[r]]->as<uint8_t>(),
                               dc.pos[r], 1, dout_ref.as() + size_t(r) * n_head * dim,
                               dpart.as(), part_floats, dim, n_head, n_kv, scale, s);
        }
        p::q4_mul_sigmoid_q8_1(dout_got.as(), dqg.as(), dq8_ref.ptr, dim, n_head, n_rows, s);
        ck(g::stream_synchronize(s));

        auto got_f32 = dout_got.read(out_n);
        auto ref_f32 = dout_ref.read(out_n);
        auto got_gate = dout_gated.read(out_n);
        std::vector<float> ref_gate(out_n);
        for (int r = 0; r < n_rows; ++r) {
            for (int h = 0; h < n_head; ++h) {
                for (int d = 0; d < dim; ++d) {
                    const size_t oi = (size_t(r) * n_head + h) * dim + d;
                    const size_t gi = (size_t(r) * n_head + h) * (2 * dim) + dim + d;
                    ref_gate[oi] = ref_f32[oi] * sig(qg[gi]);
                }
            }
        }
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "q4_attend_seqs_256_nvfp4 f32 r=%d h=%d rm=%d", n_rows, n_head, dc.max_room);
        bad += compare(got_f32, ref_f32, lbl, 1e-4f);
        std::snprintf(lbl, sizeof(lbl), "q4_attend_seqs_256_nvfp4 gate r=%d h=%d rm=%d", n_rows, n_head, dc.max_room);
        bad += compare(got_gate, ref_gate, lbl, 1e-4f);
        std::snprintf(lbl, sizeof(lbl), "q4_attend_seqs_256_nvfp4 q8 r=%d h=%d rm=%d", n_rows, n_head, dc.max_room);
        bad += compare_q8_bytes(dq8_got, dq8_ref, q8_b, lbl);
    }

    // 3) q4_attend_seqs_256_qsa_metal (sparse QSA NVFP4): n_rows in {1, 2, 4, 8},
    //    sel_count[r] == 0, partial sel_count[r] < max_sel, splits==1 & splits>1, FP32 + fused Q8_1.
    struct QsaCase {
        int n_rows;
        int max_sel;
        int sel_cnt[8];
        int seq[8];
    };
    const QsaCase qsa_cases[] = {
        {1,  32, {0},                              {0}},
        {1, 260, {0},                              {0}},
        {1, 260, {137},                            {0}},
        {2,  32, {0, 19},                          {0, 1}},
        {2, 260, {0, 259},                         {0, 1}},
        {4, 260, {0, 1, 73, 256},                  {0, 1, 2, 0}},
        {8, 260, {0, 17, 1, 260, 145, 32, 0, 99},  {0, 1, 0, 2, 1, 3, 2, 0}},
    };
    for (const QsaCase& qc : qsa_cases) {
        const int dim = 256, n_head = 16, n_kv = 2;
        const int n_rows = qc.n_rows;
        const int sel_cap = 260;
        const int kv_len = 600;
        const float scale = 1.0f / std::sqrt(float(dim));
        int n_seqs = 0;
        for (int r = 0; r < n_rows; ++r) n_seqs = std::max(n_seqs, qc.seq[r] + 1);

        const size_t row_b = p::kv_nvfp4_bytes_per_row(n_kv, dim);
        std::vector<std::unique_ptr<Buffer>> knv4, vnv4;
        for (int si = 0; si < n_seqs; ++si) {
            auto kf = values(size_t(kv_len) * n_kv * dim, 0.65f + 0.08f * si);
            auto vf = values(size_t(kv_len) * n_kv * dim, 0.65f + 0.11f * si);
            Buffer dkf(kf), dvf(vf);
            auto dkn = std::make_unique<Buffer>(size_t(kv_len) * row_b);
            auto dvn = std::make_unique<Buffer>(size_t(kv_len) * row_b);
            p::q4_kv_store_nvfp4(dkf.as(), dvf.as(), dkn->as<uint8_t>(), dvn->as<uint8_t>(),
                                 n_kv, dim, 0, kv_len, s, 0);
            knv4.push_back(std::move(dkn));
            vnv4.push_back(std::move(dvn));
        }

        auto q = values(size_t(n_rows) * n_head * dim, 0.4f);
        auto qg = values(size_t(n_rows) * n_head * (2 * dim), 0.55f);
        std::vector<int32_t> h_ids(size_t(n_rows) * sel_cap, 0);
        std::vector<int32_t> h_cnt(size_t(n_rows), 0);
        for (int r = 0; r < n_rows; ++r) {
            h_cnt[r] = qc.sel_cnt[r];
            for (int j = 0; j < qc.sel_cnt[r]; ++j) {
                h_ids[size_t(r) * sel_cap + j] = int32_t((j * 2 + (r % 3)) % kv_len);
            }
        }

        p::Q4MetalKvSeqs kv_seqs{};
        kv_seqs.n_rows = n_rows;
        kv_seqs.is_nvfp4 = 1;
        for (int r = 0; r < n_rows; ++r) {
            kv_seqs.k_data[r] = knv4[qc.seq[r]]->ptr;
            kv_seqs.v_data[r] = vnv4[qc.seq[r]]->ptr;
        }

        Buffer dq(q), dqg(qg);
        auto dids = make_buf(h_ids);
        auto dcnt = make_buf(h_cnt);
        const size_t out_n = size_t(n_rows) * n_head * dim;
        const size_t q8_b = k::native_q8_1_bytes(n_head * dim, n_rows);
        Buffer dout_got(out_n * 4), dout_ref(out_n * 4);
        Buffer dq8_got(q8_b), dq8_ref(q8_b);

        bool ok0 = p::q4_attend_seqs_256_qsa_metal(dq.as(), kv_seqs, dids->as<int32_t>(), sel_cap,
                                                   dcnt->as<int32_t>(), qc.max_sel, dout_got.as(), nullptr, nullptr,
                                                   n_head, n_kv, scale, s);
        bool ok1 = p::q4_attend_seqs_256_qsa_metal(dq.as(), kv_seqs, dids->as<int32_t>(), sel_cap,
                                                   dcnt->as<int32_t>(), qc.max_sel, nullptr, dqg.as(), dq8_got.ptr,
                                                   n_head, n_kv, scale, s);
        if (!ok0 || !ok1) {
            std::printf("FAIL: q4_attend_seqs_256_qsa_metal(nvfp4) returned false (n_rows=%d max_sel=%d)\n",
                        n_rows, qc.max_sel);
            ++bad;
            continue;
        }

        const size_t part_floats = size_t(4) * n_head * 64 * (dim + 2);
        Buffer dpart(part_floats * 4);
        std::vector<float> ref_f32(out_n, 0.0f);
        for (int r = 0; r < n_rows; ++r) {
            if (qc.sel_cnt[r] == 0) continue;
            p::q4_qsa_attend_nvfp4(dq.as() + size_t(r) * n_head * dim,
                                   knv4[qc.seq[r]]->as<uint8_t>(), vnv4[qc.seq[r]]->as<uint8_t>(),
                                   dids->as<int32_t>() + size_t(r) * sel_cap, sel_cap,
                                   dcnt->as<int32_t>() + r,
                                   dout_ref.as() + size_t(r) * n_head * dim,
                                   dpart.as(), part_floats, dim, n_head, n_kv, 1, scale, 0, s);
        }
        p::q4_mul_sigmoid_q8_1(dout_got.as(), dqg.as(), dq8_ref.ptr, dim, n_head, n_rows, s);
        ck(g::stream_synchronize(s));

        auto got_f32 = dout_got.read(out_n);
        auto dev_ref = dout_ref.read(out_n);
        for (int r = 0; r < n_rows; ++r) {
            if (qc.sel_cnt[r] == 0) continue;
            const size_t off = size_t(r) * n_head * dim;
            std::copy_n(dev_ref.data() + off, size_t(n_head) * dim, ref_f32.data() + off);
        }
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "q4_attend_seqs_256_qsa_nvfp4 f32 r=%d ms=%d", n_rows, qc.max_sel);
        bad += compare(got_f32, ref_f32, lbl, 1e-4f);
        std::snprintf(lbl, sizeof(lbl), "q4_attend_seqs_256_qsa_nvfp4 q8 r=%d ms=%d", n_rows, qc.max_sel);
        bad += compare_q8_bytes(dq8_got, dq8_ref, q8_b, lbl);
    }

    return bad;
}

}  // namespace

int main() {
    g::Stream s;
    ck(g::stream_create(&s));
    int bad = 0;
    bad += test_gr(s);
    bench_gr_decode(s);
    bad += test_ple(s);
    bad += test_qsa(s);
    bad += test_mtp_split_and_gdn(s);
    bad += test_snap16_parity(s);
    bad += test_gdn_wy_mpp_parity(s);
    bad += test_qsa_union_mpp_parity(s);
    bad += test_qsa_prefill_mpp_and_topk2pass(s);
    bad += test_qsa_topk_small_and_attend_gated(s);
    bad += test_multi_seq_qsa_and_ro_gdn(s);
    bad += test_commit_compact_layer_cache_invalidation(s);
    bad += test_gr_up_mean_mpp(s);
    bad += test_gr_agg_defer_parity(s);
    bad += test_qsa_256k_decode_and_score_sizing(s);
    bad += test_qsa_idx_pool_f16_parity(s);
    bad += test_kv_seqs_nvfp4_parity(s);
    ck(g::stream_destroy(s));
    if (bad) std::printf("FAIL: %d total mismatches\n", bad);
    else std::printf("PASS: all Qwen4 Metal parity checks\n");
    return bad ? 1 : 0;
}
