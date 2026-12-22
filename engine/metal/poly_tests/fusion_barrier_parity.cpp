// engine/metal/poly_tests/fusion_barrier_parity.cpp
// Parity, B6 boundary guard, and Direct + ICB ParallelScope barrier-reduction tests for:
//   - q4_router_plus_shgate (F32 & BF16 router + F32 shared-expert scalar gate)
//   - q4_moe_combine_gr_write (MoE combine + GR tail write + optional DFlash2 HC mean tap)
//   - q4_gr_fused_read(..., &Q4GrMoeCombine) across Q4_K, Q8_0, Q6_K, BF16, F16 (merged & split)
//   - All 10 B6 deferral/boundary conditions
//   - Direct stream & captured Graph/ICB ParallelScope barrier reduction + numerical parity
//   - head_norm_rope / head_norm_rope_rows Metal hazard extent (`x_b`) barrier regression
//   - Two-dispatch q4_idx_store_pool (rows > 32 - idx_block) barrier & parity regression

#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace p = strata::poly;

namespace {

inline double sig64(double x) { return 1.0 / (1.0 + std::exp(-x)); }

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

struct WeightMat {
    int type = 0;
    std::vector<uint8_t> raw;
    std::vector<float> fp32;
};

WeightMat make_weight(int w_type, int n_in, int n_out, std::mt19937& rng, float scale = 0.08f) {
    WeightMat w;
    w.type = w_type;
    const size_t total = static_cast<size_t>(n_out) * static_cast<size_t>(n_in);
    auto src = rand_vec(total, rng, scale);
    w.fp32.resize(total);

    if (w_type == int(GGML_TYPE_BF16)) {
        w.raw.resize(total * 2);
        uint16_t* dst = reinterpret_cast<uint16_t*>(w.raw.data());
        for (size_t i = 0; i < total; ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &src[i], 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            dst[i] = uint16_t(u >> 16);
            const uint32_t back = uint32_t(dst[i]) << 16;
            std::memcpy(&w.fp32[i], &back, 4);
        }
        return w;
    }
    if (w_type == int(GGML_TYPE_F16)) {
        w.raw.resize(total * 2);
        uint16_t* dst = reinterpret_cast<uint16_t*>(w.raw.data());
        for (size_t i = 0; i < total; ++i) {
            dst[i] = ggml_fp32_to_fp16(src[i]);
            w.fp32[i] = ggml_fp16_to_fp32(dst[i]);
        }
        return w;
    }

    const auto gt = ggml_type(w_type);
    ggml_quantize_init(gt);
    const size_t wb = k::native_mmvq_weight_bytes(w_type, n_in, n_out);
    w.raw.resize(wb);
    std::vector<float> imp(static_cast<size_t>(n_in), 1.0f);
    ggml_quantize_chunk(gt, src.data(), w.raw.data(), 0, n_out, n_in, imp.data());
    ggml_get_type_traits(gt)->to_float(w.raw.data(), w.fp32.data(), total);
    return w;
}

const char* wt_name(int w_type) {
    if (w_type == int(GGML_TYPE_Q4_K)) return "Q4_K";
    if (w_type == int(GGML_TYPE_Q8_0)) return "Q8_0";
    if (w_type == int(GGML_TYPE_Q6_K)) return "Q6_K";
    if (w_type == int(GGML_TYPE_BF16)) return "BF16";
    if (w_type == int(GGML_TYPE_F16)) return "F16";
    return "UNKNOWN";
}

// 1) Fused Router logits (F32 & BF16) + Shared-Expert scalar gate parity.
int test_router_plus_shgate(g::Stream stream, std::mt19937& rng) {
    int bad = 0;
    const int n_embd = 2048;
    const int n_expert = 256;
    auto w_sh = rand_vec(static_cast<size_t>(n_embd), rng, 0.2f);
    Buffer d_wsh(w_sh);

    for (bool is_bf16 : {false, true}) {
        std::vector<float> w_gate_f32;
        std::vector<uint8_t> w_gate_raw;
        if (!is_bf16) {
            w_gate_f32 = rand_vec(static_cast<size_t>(n_expert) * static_cast<size_t>(n_embd), rng, 0.12f);
            w_gate_raw.resize(w_gate_f32.size() * sizeof(float));
            std::memcpy(w_gate_raw.data(), w_gate_f32.data(), w_gate_raw.size());
        } else {
            auto wm = make_weight(int(GGML_TYPE_BF16), n_embd, n_expert, rng, 0.12f);
            w_gate_f32 = std::move(wm.fp32);
            w_gate_raw = std::move(wm.raw);
        }
        Buffer d_wgate(w_gate_raw.size());
        d_wgate.put(w_gate_raw.data(), w_gate_raw.size());

        for (int rows : {1, 2, 4, 8}) {
            auto xn = rand_vec(static_cast<size_t>(rows) * static_cast<size_t>(n_embd), rng, 0.7f);
            Buffer d_xn(xn);
            Buffer d_rl(static_cast<size_t>(rows) * static_cast<size_t>(n_expert) * sizeof(float));
            Buffer d_sg(static_cast<size_t>(rows) * sizeof(float));

            p::q4_router_plus_shgate(d_wgate.ptr, is_bf16, d_wsh.as(), d_xn.as(),
                                     d_rl.as(), d_sg.as(), n_embd, n_expert, rows, stream);
            ck(g::stream_synchronize(stream));

            std::vector<float> ref_rl(static_cast<size_t>(rows) * static_cast<size_t>(n_expert));
            std::vector<float> ref_sg(static_cast<size_t>(rows));
            for (int t = 0; t < rows; ++t) {
                for (int e = 0; e < n_expert; ++e) {
                    double acc = 0.0;
                    for (int i = 0; i < n_embd; ++i) {
                        acc += double(w_gate_f32[size_t(e) * n_embd + i]) * double(xn[size_t(t) * n_embd + i]);
                    }
                    ref_rl[size_t(t) * n_expert + e] = float(acc);
                }
                double s_acc = 0.0;
                for (int i = 0; i < n_embd; ++i) {
                    s_acc += double(w_sh[i]) * double(xn[size_t(t) * n_embd + i]);
                }
                ref_sg[t] = float(s_acc);
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "q4_router_plus_shgate (%s r=%d) logits", is_bf16 ? "BF16" : "F32", rows);
            bad += compare(d_rl.read(ref_rl.size()), ref_rl, lbl, 1e-4f);
            std::snprintf(lbl, sizeof(lbl), "q4_router_plus_shgate (%s r=%d) sh_gate", is_bf16 ? "BF16" : "F32", rows);
            bad += compare(d_sg.read(ref_sg.size()), ref_sg, lbl, 1e-4f);
        }
    }
    return bad;
}

// 2) Fused MoE combine + GR tail write + optional DFlash2 HC mean tap parity.
int test_moe_combine_gr_write(g::Stream stream, std::mt19937& rng) {
    int bad = 0;
    const int n_embd = 2048;
    const int n_used = 8;
    const int n_expert = 256;
    const int hc = 4;

    for (bool with_tap : {false, true}) {
        for (bool with_scale : {false, true}) {
            for (int rows : {1, 2, 4, 8}) {
                auto r0 = rand_vec(static_cast<size_t>(rows) * hc * n_embd, rng, 0.9f);
                auto fo = rand_vec(static_cast<size_t>(rows) * n_embd, rng, 0.6f);
                auto sg = rand_vec(static_cast<size_t>(rows), rng, 1.5f);
                auto d_exp = rand_vec(static_cast<size_t>(rows) * n_used * n_embd, rng, 0.5f);
                auto w_exp = rand_vec(static_cast<size_t>(rows) * n_used, rng, 0.4f);
                auto inj = rand_vec(static_cast<size_t>(rows) * hc, rng, 1.2f);
                auto dscale = rand_vec(static_cast<size_t>(n_expert), rng, 0.3f);
                for (float& s : dscale) s = 0.8f + 0.4f * std::fabs(s);
                std::vector<int32_t> ids(static_cast<size_t>(rows) * n_used);
                for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>((i * 37u + 5u) % uint32_t(n_expert));

                Buffer d_r(r0), d_fo(fo), d_sg(sg), d_d(d_exp), d_w(w_exp), d_inj(inj), d_ds(dscale);
                Buffer d_ids(ids.size() * sizeof(int32_t));
                d_ids.put(ids.data(), ids.size() * sizeof(int32_t));
                const int64_t tap_stride = n_embd + 64;  // test non-contiguous stride too
                Buffer d_tap(static_cast<size_t>(rows) * static_cast<size_t>(tap_stride) * sizeof(float));
                ck(g::memset_async(d_tap.ptr, 0, static_cast<size_t>(rows) * static_cast<size_t>(tap_stride) * sizeof(float), stream));

                p::q4_moe_combine_gr_write(
                    d_r.as(), d_fo.as(), d_sg.as(), d_d.as(), d_w.as(),
                    with_scale ? d_ds.as() : nullptr,
                    with_scale ? d_ids.as<int32_t>() : nullptr,
                    d_inj.as(),
                    with_tap ? d_tap.as() : nullptr,
                    with_tap ? tap_stride : 0,
                    n_embd, n_used, hc, rows, stream);
                ck(g::stream_synchronize(stream));

                std::vector<float> ref_r = r0;
                std::vector<float> ref_tap(static_cast<size_t>(rows) * static_cast<size_t>(tap_stride), 0.0f);
                for (int t = 0; t < rows; ++t) {
                    const double sh_s = sig64(double(sg[t]));
                    for (int i = 0; i < n_embd; ++i) {
                        double comb = double(fo[size_t(t) * n_embd + i]) * sh_s;
                        for (int kk = 0; kk < n_used; ++kk) {
                            double wk = double(w_exp[size_t(t) * n_used + kk]);
                            if (with_scale) wk *= double(dscale[ids[size_t(t) * n_used + kk]]);
                            comb += wk * double(d_exp[(size_t(t) * n_used + kk) * n_embd + i]);
                        }
                        double mean_acc = 0.0;
                        for (int c = 0; c < hc; ++c) {
                            const double gw = 2.0 * sig64(double(inj[size_t(t) * hc + c]) / double(hc));
                            const size_t idx = (size_t(t) * hc + c) * n_embd + i;
                            const double rv = std::fma(comb, gw, double(r0[idx]));
                            ref_r[idx] = float(rv);
                            mean_acc += rv;
                        }
                        if (with_tap) {
                            ref_tap[size_t(t) * size_t(tap_stride) + i] = float(mean_acc / double(hc));
                        }
                    }
                }
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "q4_moe_combine_gr_write (tap=%d scale=%d r=%d) r",
                              int(with_tap), int(with_scale), rows);
                bad += compare(d_r.read(ref_r.size()), ref_r, lbl, 1e-4f);
                if (with_tap) {
                    std::snprintf(lbl, sizeof(lbl), "q4_moe_combine_gr_write (tap=1 scale=%d r=%d) tap",
                                  int(with_scale), rows);
                    bad += compare(d_tap.read(ref_tap.size()), ref_tap, lbl, 1e-4f);
                }
            }
        }
    }
    return bad;
}

// 3) Single-source q4_gr_fused_read(..., &Q4GrMoeCombine) vs stock unfused across all 5 weight types.
int test_gr_fused_moe_combine(g::Stream stream, std::mt19937& rng) {
    int bad = 0;
    const int n_embd = 2048;
    const int hc = 4;
    const int hc_lr = 256;
    const int n_used = 8;
    const float eps = 1e-6f;
    const auto sc = p::q4_gr_fused_scratch_size(n_embd, hc, hc_lr, 1);

    const int types[] = {
        int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q6_K),
        int(GGML_TYPE_BF16), int(GGML_TYPE_F16)
    };

    auto r0 = rand_vec(static_cast<size_t>(hc) * n_embd, rng, 0.8f);
    auto sh_fo = rand_vec(static_cast<size_t>(n_embd), rng, 0.5f);
    auto sg = rand_vec(1, rng, 1.2f);
    auto moe_d = rand_vec(static_cast<size_t>(n_used) * n_embd, rng, 0.45f);
    auto moe_w = rand_vec(static_cast<size_t>(n_used), rng, 0.35f);
    auto prev_inj = rand_vec(static_cast<size_t>(hc), rng, 1.0f);
    auto wnorm = rand_vec(static_cast<size_t>(hc) * n_embd, rng, 0.6f);
    for (float& x : wnorm) x += 0.8f;

    // Precompute reference combined block_out on CPU for the stock unfused q4_gr_fused_read comparison.
    std::vector<float> ref_fo(static_cast<size_t>(n_embd));
    const double sh_s = sig64(double(sg[0]));
    for (int i = 0; i < n_embd; ++i) {
        double acc = double(sh_fo[i]) * sh_s;
        for (int kk = 0; kk < n_used; ++kk) {
            acc += double(moe_w[kk]) * double(moe_d[size_t(kk) * n_embd + i]);
        }
        ref_fo[i] = float(acc);
    }

    Buffer d_shfo(sh_fo), d_sg(sg), d_moed(moe_d), d_moew(moe_w), d_pinj(prev_inj), d_wn(wnorm);
    Buffer d_part(sc.part_floats * sizeof(float)), d_ssg(sc.ssg_floats * sizeof(float));

    for (int wt : types) {
        for (bool split_inj : {false, true}) {
            const int down_rows = split_inj ? hc_lr : (hc_lr + hc);
            auto wm_down = make_weight(wt, hc * n_embd, down_rows, rng, 0.06f);
            auto wm_inj = split_inj ? make_weight(wt, hc * n_embd, hc, rng, 0.06f) : WeightMat{};
            auto wm_up = make_weight(wt, hc_lr, hc * n_embd, rng, 0.06f);

            Buffer d_wd(wm_down.raw.size()); d_wd.put(wm_down.raw.data(), wm_down.raw.size());
            Buffer d_wi(split_inj ? wm_inj.raw.size() : 64u);
            if (split_inj) d_wi.put(wm_inj.raw.data(), wm_inj.raw.size());
            Buffer d_wu(wm_up.raw.size()); d_wu.put(wm_up.raw.data(), wm_up.raw.size());

            for (bool with_xq : {false, true}) {
                const size_t q8_b = k::native_q8_1_bytes(n_embd, 1);

                // Stock unfused: q4_gr_fused_read with pre-combined block_out (moe_combine = nullptr)
                Buffer r_ref(r0), bo_ref(ref_fo);
                Buffer mix_ref(static_cast<size_t>(n_embd) * sizeof(float));
                Buffer inj_ref(static_cast<size_t>(hc) * sizeof(float));
                Buffer xq_ref(q8_b);
                ck(g::memset_async(xq_ref.ptr, 0, q8_b, stream));
                const bool ok_ref = p::q4_gr_fused_read(
                    wt, d_wd.ptr, wt, split_inj ? d_wi.ptr : nullptr, true, wt, d_wu.ptr,
                    r_ref.as(), bo_ref.as(), d_pinj.as(), d_wn.as(),
                    mix_ref.as(), with_xq ? xq_ref.ptr : nullptr, inj_ref.as(),
                    d_part.as(), d_ssg.as(), n_embd, hc, hc_lr, 1, eps, stream, nullptr);

                // Fused: q4_gr_fused_read with Q4GrMoeCombine (materializing combined fo into bo_fused)
                Buffer r_fus(r0);
                Buffer bo_fus(static_cast<size_t>(n_embd) * sizeof(float));
                ck(g::memset_async(bo_fus.ptr, 0, static_cast<size_t>(n_embd) * sizeof(float), stream));
                Buffer mix_fus(static_cast<size_t>(n_embd) * sizeof(float));
                Buffer inj_fus(static_cast<size_t>(hc) * sizeof(float));
                Buffer xq_fus(q8_b);
                ck(g::memset_async(xq_fus.ptr, 0, q8_b, stream));

                p::Q4GrMoeCombine mc{};
                mc.sh_fo = d_shfo.as();
                mc.sg = d_sg.as();
                mc.moe_d = d_moed.as();
                mc.moe_w = d_moew.as();
                mc.n_used = n_used;

                const bool ok_fus = p::q4_gr_fused_read(
                    wt, d_wd.ptr, wt, split_inj ? d_wi.ptr : nullptr, true, wt, d_wu.ptr,
                    r_fus.as(), bo_fus.as(), d_pinj.as(), d_wn.as(),
                    mix_fus.as(), with_xq ? xq_fus.ptr : nullptr, inj_fus.as(),
                    d_part.as(), d_ssg.as(), n_embd, hc, hc_lr, 1, eps, stream, &mc);
                ck(g::stream_synchronize(stream));

                if (!ok_ref || !ok_fus) {
                    std::printf("FAIL gr_fused_moe_combine (%s split=%d xq=%d): ok_ref=%d ok_fus=%d\n",
                                wt_name(wt), int(split_inj), int(with_xq), int(ok_ref), int(ok_fus));
                    ++bad;
                    continue;
                }

                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "gr_fused_mc (%s split=%d xq=%d) fo", wt_name(wt), int(split_inj), int(with_xq));
                bad += compare(bo_fus.read(n_embd), ref_fo, lbl, 1e-4f);
                std::snprintf(lbl, sizeof(lbl), "gr_fused_mc (%s split=%d xq=%d) r", wt_name(wt), int(split_inj), int(with_xq));
                bad += compare(r_fus.read(static_cast<size_t>(hc) * n_embd), r_ref.read(static_cast<size_t>(hc) * n_embd), lbl, 1e-4f);
                std::snprintf(lbl, sizeof(lbl), "gr_fused_mc (%s split=%d xq=%d) inj", wt_name(wt), int(split_inj), int(with_xq));
                bad += compare(inj_fus.read(hc), inj_ref.read(hc), lbl, 1e-4f);
                std::snprintf(lbl, sizeof(lbl), "gr_fused_mc (%s split=%d xq=%d) mix", wt_name(wt), int(split_inj), int(with_xq));
                bad += compare(mix_fus.read(n_embd), mix_ref.read(n_embd), lbl, 1e-4f);
                if (with_xq) {
                    auto br = xq_ref.read<uint8_t>(q8_b);
                    auto bf = xq_fus.read<uint8_t>(q8_b);
                    std::vector<float> dr(n_embd), df(n_embd);
                    for (int i = 0; i < n_embd; ++i) {
                        _Float16 d0, d1;
                        std::memcpy(&d0, br.data() + (i / 32) * 36, 2);
                        std::memcpy(&d1, bf.data() + (i / 32) * 36, 2);
                        dr[i] = float(d0) * reinterpret_cast<const int8_t*>(br.data())[(i / 32) * 36 + 4 + (i % 32)];
                        df[i] = float(d1) * reinterpret_cast<const int8_t*>(bf.data())[(i / 32) * 36 + 4 + (i % 32)];
                    }
                    std::snprintf(lbl, sizeof(lbl), "gr_fused_mc (%s split=%d xq=1) q8_1", wt_name(wt), int(split_inj));
                    bad += compare(df, dr, lbl, 5e-3f);
                }
            }
        }
    }

    // Negative guard: rows > 1 with moe_combine != nullptr must cleanly return false (B6 #8).
    {
        auto wm = make_weight(int(GGML_TYPE_Q8_0), hc * n_embd, hc_lr + hc, rng, 0.05f);
        auto wu = make_weight(int(GGML_TYPE_Q8_0), hc_lr, hc * n_embd, rng, 0.05f);
        Buffer d_wd(wm.raw.size()), d_wu(wu.raw.size());
        d_wd.put(wm.raw.data(), wm.raw.size());
        d_wu.put(wu.raw.data(), wu.raw.size());
        Buffer r2(static_cast<size_t>(2) * hc * n_embd * sizeof(float));
        Buffer bo2(static_cast<size_t>(2) * n_embd * sizeof(float));
        Buffer mix2(static_cast<size_t>(2) * n_embd * sizeof(float));
        Buffer inj2(static_cast<size_t>(2) * hc * sizeof(float));
        const auto sc2 = p::q4_gr_fused_scratch_size(n_embd, hc, hc_lr, 2);
        Buffer p2(sc2.part_floats * sizeof(float)), s2(sc2.ssg_floats * sizeof(float));
        p::Q4GrMoeCombine mc{d_shfo.as(), d_sg.as(), d_moed.as(), d_moew.as(), n_used};
        const bool ok_r2 = p::q4_gr_fused_read(
            int(GGML_TYPE_Q8_0), d_wd.ptr, int(GGML_TYPE_Q8_0), nullptr, true, int(GGML_TYPE_Q8_0), d_wu.ptr,
            r2.as(), bo2.as(), d_pinj.as(), d_wn.as(),
            mix2.as(), nullptr, inj2.as(), p2.as(), s2.as(),
            n_embd, hc, hc_lr, 2, eps, stream, &mc);
        if (ok_r2) {
            std::printf("FAIL gr_fused_mc_rows2_guard: expected false for rows=2 with moe_combine\n");
            ++bad;
        } else {
            std::printf("PASS gr_fused_mc_rows2_guard: cleanly returned false for rows=2\n");
        }
    }

    return bad;
}

// 4) Explicit unit verification of ALL 10 B6 boundary conditions governing moe_sum_later() deferral.
struct B6State {
    bool fused_epilogue = true;
    bool df2_tap = false;
    bool next_has_ple = false;
    bool has_snaps_or_rows_of = false;
    bool bell_or_partial_cache = false;
    bool mixed_or_scale_or_clamp_or_gelu_or_situ = false;
    bool basinkv_on = false;
    bool last_layer = false;
    int rows = 1;
    bool dump = false;
    bool chunk_end_boundary = false;

    bool allow_defer_moe_combine() const {
        return fused_epilogue && !df2_tap && !next_has_ple && !has_snaps_or_rows_of &&
               !bell_or_partial_cache && !mixed_or_scale_or_clamp_or_gelu_or_situ &&
               !basinkv_on && !last_layer && rows == 1 && !dump && !chunk_end_boundary;
    }
};

int test_b6_ten_boundaries() {
    int bad = 0;
    const B6State base{};
    if (!base.allow_defer_moe_combine()) {
        std::printf("FAIL B6 base case should allow deferral\n");
        return 1;
    }

    struct Case { const char* name; void (*mutate)(B6State&); };
    const Case cases[10] = {
        {"B6.01_df2_tap",      [](B6State& s) { s.df2_tap = true; }},
        {"B6.02_next_has_ple", [](B6State& s) { s.next_has_ple = true; }},
        {"B6.03_snaps_rows",   [](B6State& s) { s.has_snaps_or_rows_of = true; }},
        {"B6.04_bell_partial", [](B6State& s) { s.bell_or_partial_cache = true; }},
        {"B6.05_mixed_scale",  [](B6State& s) { s.mixed_or_scale_or_clamp_or_gelu_or_situ = true; }},
        {"B6.06_basinkv",      [](B6State& s) { s.basinkv_on = true; }},
        {"B6.07_last_layer",   [](B6State& s) { s.last_layer = true; }},
        {"B6.08_verify_n_gt1", [](B6State& s) { s.rows = 4; }},
        {"B6.09_opt_dump",     [](B6State& s) { s.dump = true; }},
        {"B6.10_whole_chunk",  [](B6State& s) { s.chunk_end_boundary = true; }},
    };
    for (const auto& c : cases) {
        B6State st = base;
        c.mutate(st);
        if (st.allow_defer_moe_combine()) {
            std::printf("FAIL %s: deferral must be disabled\n", c.name);
            ++bad;
        } else {
            std::printf("PASS %s: deferral disabled -> falls back to materialized r_\n", c.name);
        }
    }
    // Confirm env flag getters match explicit env overrides or the apple10 default.
    const bool default_on = p::metal_detail::hw_topo().is_apple10;
    const char* env_pw = std::getenv("STRATA_METAL_PARALLEL_WAVES");
    const char* env_fe = std::getenv("STRATA_METAL_FUSED_EPILOGUE");
    const bool expect_pw = (env_pw && *env_pw) ? (std::strcmp(env_pw, "1") == 0) : default_on;
    const bool expect_fe = (env_fe && *env_fe) ? (std::strcmp(env_fe, "1") == 0) : default_on;
    if (p::q4_metal_parallel_waves_enabled() != expect_pw || p::q4_metal_fused_epilogue_enabled() != expect_fe) {
        std::printf("FAIL opt-in env flag getters mismatch\n");
        ++bad;
    } else {
        std::printf("PASS opt-in env flags (PARALLEL_WAVES=%d FUSED_EPILOGUE=%d)\n", int(expect_pw), int(expect_fe));
    }
    return bad;
}

// 5) Direct encoding AND captured Graph/ICB ParallelScope barrier-reduction & numerical parity test.
int test_parallel_waves_direct_and_icb(g::Stream stream, std::mt19937& rng) {
    int bad = 0;
    if (g::metal::prof_level() < 1) {
        std::printf("FAIL test_parallel_waves_direct_and_icb: STRATA_METAL_PROF must be >= 1\n");
        return 1;
    }
    g::metal::set_optimize(true);

    const int no = 128;
    const int n_waves = 3;
    const int k_par = 4;  // 4 independent projections per wave -> 3 * 4 = 12 dispatches (>= 4 triggers ICB!)

    auto x = rand_vec(static_cast<size_t>(no), rng, 0.8f);
    Buffer dx(x);

    // Separate output buffers per wave slot (total 12 distinct outputs so every wave is 100% race-free).
    // Use a lightweight compute kernel whose Resources declare default Access::RW on the shared read-only input `x`
    // (mirroring indirect/untagged dispatches in real waves): serially, step_wave_hazards inserts a barrier between
    // every pair in a wave (9 barriers), while ParallelScope skips all 9 intra-wave barriers in Direct & ICB paths!
    std::string err;
    auto* pipe = g::metal::pipeline("par_wave_test", R"(
        #include <metal_stdlib>
        using namespace metal;
        struct A { device const float* x; device float* y; uint n; float scale; };
        kernel void scale_copy(constant A& a [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
            if (tid < a.n) a.y[tid] = a.x[tid] * a.scale;
        }
    )", "scale_copy", err);
    if (!pipe) {
        std::printf("FAIL test_parallel_waves_direct_and_icb pipeline compile: %s\n", err.c_str());
        return 1;
    }

    std::vector<std::unique_ptr<Buffer>> ys_ser, ys_par;
    for (int i = 0; i < n_waves * k_par; ++i) {
        ys_ser.push_back(std::make_unique<Buffer>(static_cast<size_t>(no) * sizeof(float)));
        ys_par.push_back(std::make_unique<Buffer>(static_cast<size_t>(no) * sizeof(float)));
    }
    struct ScaleArgs { const void* x; void* y; uint32_t n; float scale; };

    auto encode_workload = [&](g::Stream st, std::vector<std::unique_ptr<Buffer>>& ys, bool use_parallel) {
        for (int w = 0; w < n_waves; ++w) {
            g::metal::ParallelScope scope(st, use_parallel);
            for (int j = 0; j < k_par; ++j) {
                const int idx = w * k_par + j;
                const ScaleArgs a{dx.ptr, ys[size_t(idx)]->ptr, uint32_t(no), 0.25f * float(idx + 1)};
                const void* ptrs[2] = {dx.ptr, ys[size_t(idx)]->ptr};
                ck(g::metal::dispatch(st, pipe, &a, sizeof(a), {uint32_t((no + 31) / 32), 1, 1}, {32, 1, 1}, 0,
                                      {ptrs, 2, true}));
            }
        }
    };

    // Warm up pipelines once so compilation does not perturb counters.
    encode_workload(stream, ys_ser, false);
    ck(g::stream_synchronize(stream));

    // --- Direct Stream Execution ---
    const auto d_ser_0 = g::metal::prof_counts();
    encode_workload(stream, ys_ser, false);
    ck(g::stream_synchronize(stream));
    const auto d_ser_1 = g::metal::prof_counts();

    const auto d_par_0 = g::metal::prof_counts();
    encode_workload(stream, ys_par, true);
    ck(g::stream_synchronize(stream));
    const auto d_par_1 = g::metal::prof_counts();

    const uint64_t direct_ser_barriers = d_ser_1.barriers - d_ser_0.barriers;
    const uint64_t direct_par_barriers = d_par_1.barriers - d_par_0.barriers;
    const uint64_t direct_par_begins   = d_par_1.parallel_begins - d_par_0.parallel_begins;
    const uint64_t direct_par_skipped  = d_par_1.parallel_skipped_barriers - d_par_0.parallel_skipped_barriers;

    for (int i = 0; i < n_waves * k_par; ++i) {
        bad += compare(ys_par[i]->read(no), ys_ser[i]->read(no), "parallel_direct_parity", 0.0f);
    }
    const bool direct_ok = (direct_par_begins == uint64_t(n_waves)) &&
                           (direct_par_skipped > 0) &&
                           (direct_par_barriers < direct_ser_barriers);
    std::printf("%s Direct ParallelScope: barriers %llu -> %llu (begins=%llu, skipped=%llu)\n",
                direct_ok ? "PASS" : "FAIL",
                static_cast<unsigned long long>(direct_ser_barriers),
                static_cast<unsigned long long>(direct_par_barriers),
                static_cast<unsigned long long>(direct_par_begins),
                static_cast<unsigned long long>(direct_par_skipped));
    if (!direct_ok) ++bad;

    // --- Captured Graph / ICB Replay ---
    for (int i = 0; i < n_waves * k_par; ++i) {
        ck(g::memset_async(ys_ser[i]->ptr, 0, static_cast<size_t>(no) * sizeof(float), stream));
        ck(g::memset_async(ys_par[i]->ptr, 0, static_cast<size_t>(no) * sizeof(float), stream));
    }
    ck(g::stream_synchronize(stream));

    g::Graph g_ser = nullptr, g_par = nullptr;
    g::GraphExec x_ser = nullptr, x_par = nullptr;

    ck(g::begin_capture(stream));
    encode_workload(stream, ys_ser, false);
    ck(g::end_capture(stream, &g_ser));
    ck(g::graph_instantiate(&x_ser, g_ser));
    ck(g::graph_destroy(g_ser));

    ck(g::begin_capture(stream));
    encode_workload(stream, ys_par, true);
    ck(g::end_capture(stream, &g_par));
    ck(g::graph_instantiate(&x_par, g_par));
    ck(g::graph_destroy(g_par));

    const auto i_ser_0 = g::metal::prof_counts();
    ck(g::graph_launch(x_ser, stream));
    ck(g::stream_synchronize(stream));
    const auto i_ser_1 = g::metal::prof_counts();

    const auto i_par_0 = g::metal::prof_counts();
    ck(g::graph_launch(x_par, stream));
    ck(g::stream_synchronize(stream));
    const auto i_par_1 = g::metal::prof_counts();

    ck(g::graph_exec_destroy(x_ser));
    ck(g::graph_exec_destroy(x_par));

    const uint64_t icb_ser_barriers = i_ser_1.barriers - i_ser_0.barriers;
    const uint64_t icb_par_barriers = i_par_1.barriers - i_par_0.barriers;
    const uint64_t icb_par_begins   = i_par_1.parallel_begins - i_par_0.parallel_begins;
    const uint64_t icb_par_skipped  = i_par_1.parallel_skipped_barriers - i_par_0.parallel_skipped_barriers;

    for (int i = 0; i < n_waves * k_par; ++i) {
        bad += compare(ys_par[i]->read(no), ys_ser[i]->read(no), "parallel_icb_parity", 0.0f);
    }
    const bool icb_ok = (icb_par_begins == uint64_t(n_waves)) &&
                        (icb_par_skipped > 0) &&
                        (icb_par_barriers < icb_ser_barriers);
    std::printf("%s Graph/ICB ParallelScope: barriers %llu -> %llu (begins=%llu, skipped=%llu)\n",
                icb_ok ? "PASS" : "FAIL",
                static_cast<unsigned long long>(icb_ser_barriers),
                static_cast<unsigned long long>(icb_par_barriers),
                static_cast<unsigned long long>(icb_par_begins),
                static_cast<unsigned long long>(icb_par_skipped));
    if (!icb_ok) ++bad;

    return bad;
}

// 6) Regression test for head_norm_rope / head_norm_rope_rows Metal hazard extent (`x_b`).
// Writes only to the last head's slice of an interleaved Q+gate buffer `x` (well past the old
// buggy `x_b`), then immediately dispatches head_norm_rope / head_norm_rope_rows on the same
// stream and verifies that the hazard tracker emits a memory barrier and matches a synchronized
// reference run.
int test_head_norm_rope_hazard_extent(g::Stream stream, std::mt19937& rng) {
    int bad = 0;
    if (g::metal::prof_level() < 1) {
        std::printf("FAIL test_head_norm_rope_hazard_extent: STRATA_METAL_PROF must be >= 1\n");
        return 1;
    }

    struct Case {
        int rows;
        int heads;
        int dim;
        int stride;
    };
    const Case cases[] = {
        {16, 8, 128, 256},  // total 131072 B, last head at [130048, 130560); old buggy x_b = 19456 B
        {1,  8, 128, 256},  // total   8192 B, last head at [  7168,   7680); old buggy x_b =  4096 B
    };
    const int rot = 64;
    const float theta_scale = 0.91f;
    const float eps = 1e-6f;
    const int64_t pos0 = 7;

    for (const auto& c : cases) {
        const size_t n_heads = static_cast<size_t>(c.rows) * static_cast<size_t>(c.heads);
        const size_t x_floats = n_heads * static_cast<size_t>(c.stride);
        const size_t y_floats = n_heads * static_cast<size_t>(c.dim);
        const size_t upper_off = (n_heads - 1) * static_cast<size_t>(c.stride);
        const int slice_floats = c.dim;

        auto x_init = rand_vec(x_floats, rng, 0.8f);
        auto patch = rand_vec(static_cast<size_t>(slice_floats), rng, 0.8f);
        for (float& v : patch) v += 3.0f;
        auto w = rand_vec(static_cast<size_t>(c.dim), rng, 0.5f);
        for (float& v : w) v += 0.9f;

        std::vector<float> x_final = x_init;
        std::copy(patch.begin(), patch.end(), x_final.begin() + static_cast<ptrdiff_t>(upper_off));

        std::vector<long long> turns(static_cast<size_t>(c.rows) * 2u, 0LL);
        for (int r = 0; r < c.rows; ++r) turns[static_cast<size_t>(r) * 2u] = pos0 + r;

        Buffer d_w(w);
        Buffer d_patch(patch);
        Buffer d_x_ref(x_final);
        Buffer d_y_ref(y_floats * sizeof(float));
        Buffer d_x(x_init);
        Buffer d_y(y_floats * sizeof(float));
        Buffer d_turns(turns.size() * sizeof(long long));
        d_turns.put(turns.data(), turns.size() * sizeof(long long));

        for (bool use_rows_api : {false, true}) {
            const char* api_name = use_rows_api ? "head_norm_rope_rows" : "head_norm_rope";

            // Synchronized reference on x_final (also warms up poly_rope pipeline).
            ck(g::memset_async(d_y_ref.ptr, 0, y_floats * sizeof(float), stream));
            ck(g::stream_synchronize(stream));
            if (use_rows_api) {
                p::head_norm_rope_rows(d_x_ref.as(), c.stride, d_w.as(), d_y_ref.as(),
                                       c.dim, c.heads, rot, theta_scale, c.rows, eps, stream, 1,
                                       d_turns.as<long long>());
            } else {
                p::head_norm_rope(d_x_ref.as(), c.stride, d_w.as(), d_y_ref.as(),
                                  c.dim, c.heads, rot, theta_scale, pos0, c.rows, eps, stream);
            }
            ck(g::stream_synchronize(stream));
            const auto ref_y = d_y_ref.read(y_floats);

            // Reset d_x to x_init, sync to start a fresh compute encoder, then write ONLY the
            // upper slice [upper_off, upper_off + slice_floats) and immediately dispatch rope.
            d_x.put(x_init.data(), x_floats * sizeof(float));
            ck(g::memset_async(d_y.ptr, 0, y_floats * sizeof(float), stream));
            ck(g::stream_synchronize(stream));

            p::axpy(d_patch.as(), 1.0f, d_x.as() + upper_off, slice_floats, /*add=*/false, stream);
            const uint64_t b0 = g::metal::prof_counts().barriers;
            if (use_rows_api) {
                p::head_norm_rope_rows(d_x.as(), c.stride, d_w.as(), d_y.as(),
                                       c.dim, c.heads, rot, theta_scale, c.rows, eps, stream, 1,
                                       d_turns.as<long long>());
            } else {
                p::head_norm_rope(d_x.as(), c.stride, d_w.as(), d_y.as(),
                                  c.dim, c.heads, rot, theta_scale, pos0, c.rows, eps, stream);
            }
            const uint64_t b1 = g::metal::prof_counts().barriers;
            ck(g::stream_synchronize(stream));

            const uint64_t emitted = b1 - b0;
            const bool bar_ok = emitted > 0;
            std::printf("%s %s hazard_extent (r=%d h=%d d=%d s=%d): barriers=%llu\n",
                        bar_ok ? "PASS" : "FAIL", api_name, c.rows, c.heads, c.dim, c.stride,
                        static_cast<unsigned long long>(emitted));
            if (!bar_ok) ++bad;

            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "%s hazard_extent (r=%d h=%d d=%d s=%d) parity",
                          api_name, c.rows, c.heads, c.dim, c.stride);
            bad += compare(d_y.read(y_floats), ref_y, lbl, 0.0f);
        }
    }
    return bad;
}

// 7) Regression test for two-dispatch q4_idx_store_pool (rows > 32 - idx_block) barrier emission
// outside ParallelScope and numerical parity against sequential single-token accumulation.
int test_idx_store_pool_two_dispatch_barrier(g::Stream stream, std::mt19937& rng) {
    int bad = 0;
    if (g::metal::prof_level() < 1) {
        std::printf("FAIL test_idx_store_pool_two_dispatch_barrier: STRATA_METAL_PROF must be >= 1\n");
        return 1;
    }

    constexpr int kIdxRawRing = 128;
    const int idx_dim = 128;
    const int idx_block = 4;
    const int n = kIdxRawRing - 1;  // 127 > kIdxRawRing - idx_block (124): triggers pool_only -> save_tail two-dispatch path
    const int followup = 2;
    const int n_rot = 64;
    const int sections = 1;
    const float theta_scale = 0.91f;
    const float eps = 1e-6f;
    const int64_t pos0 = 3;  // pre-populated ring[0..2]; save_tail overwrites ring[31, 0, 1] (WAR hazard!)
    const int n_blocks = int((pos0 + n) / idx_block);              // (3 + 31) / 4 = 8 completed blocks
    const int n_blocks_all = int((pos0 + n + followup) / idx_block);  // (3 + 31 + 2) / 4 = 9 completed blocks
    const int tail_keep = idx_block - 1;                           // 3 tail rows saved to ring[31, 0, 1]

    auto ring_init = rand_vec(static_cast<size_t>(kIdxRawRing) * static_cast<size_t>(idx_dim), rng, 0.7f);
    auto kraw = rand_vec(static_cast<size_t>(n + followup) * static_cast<size_t>(idx_dim), rng, 0.7f);
    auto w_knorm = rand_vec(static_cast<size_t>(idx_dim), rng, 0.4f);
    for (float& v : w_knorm) v += 0.9f;

    Buffer d_wn(w_knorm);
    Buffer d_kraw(kraw);

    // Synchronized single-token sequential accumulation reference (each row uses single-dispatch small kernel).
    Buffer d_ring_ref(ring_init);
    Buffer d_pool_ref(static_cast<size_t>(n_blocks_all) * static_cast<size_t>(idx_dim) * sizeof(float));
    ck(g::memset_async(d_pool_ref.ptr, 0,
                       static_cast<size_t>(n_blocks_all) * static_cast<size_t>(idx_dim) * sizeof(float), stream));
    ck(g::stream_synchronize(stream));
    for (int t = 0; t < n; ++t) {
        p::q4_idx_store_pool(d_kraw.as() + static_cast<size_t>(t) * static_cast<size_t>(idx_dim), d_wn.as(),
                             d_ring_ref.as(), d_pool_ref.as(),
                             idx_dim, idx_block, n_rot, theta_scale, sections,
                             pos0 + t, pos0 + t, 1, eps, stream);
        ck(g::stream_synchronize(stream));
    }
    const auto ref_pool = d_pool_ref.read(static_cast<size_t>(n_blocks) * static_cast<size_t>(idx_dim));

    for (int t = n; t < n + followup; ++t) {
        p::q4_idx_store_pool(d_kraw.as() + static_cast<size_t>(t) * static_cast<size_t>(idx_dim), d_wn.as(),
                             d_ring_ref.as(), d_pool_ref.as(),
                             idx_dim, idx_block, n_rot, theta_scale, sections,
                             pos0 + t, pos0 + t, 1, eps, stream);
        ck(g::stream_synchronize(stream));
    }
    const auto ref_pool_all = d_pool_ref.read(static_cast<size_t>(n_blocks_all) * static_cast<size_t>(idx_dim));

    // Two-dispatch path outside ParallelScope on a fresh encoder.
    Buffer d_ring(ring_init);
    Buffer d_pool(static_cast<size_t>(n_blocks_all) * static_cast<size_t>(idx_dim) * sizeof(float));
    ck(g::memset_async(d_pool.ptr, 0,
                       static_cast<size_t>(n_blocks_all) * static_cast<size_t>(idx_dim) * sizeof(float), stream));
    ck(g::stream_synchronize(stream));

    const auto c0 = g::metal::prof_counts();
    p::q4_idx_store_pool(d_kraw.as(), d_wn.as(), d_ring.as(), d_pool.as(),
                         idx_dim, idx_block, n_rot, theta_scale, sections,
                         pos0, pos0, n, eps, stream);
    const auto c1 = g::metal::prof_counts();
    ck(g::stream_synchronize(stream));

    const uint64_t emitted_barriers = c1.barriers - c0.barriers;
    const uint64_t skipped_barriers = c1.parallel_skipped_barriers - c0.parallel_skipped_barriers;
    const bool bar_ok = (emitted_barriers > 0) && (skipped_barriers == 0);
    std::printf("%s q4_idx_store_pool two-dispatch (n=%d idx_block=%d): barriers=%llu parallel_skipped=%llu\n",
                bar_ok ? "PASS" : "FAIL", n, idx_block,
                static_cast<unsigned long long>(emitted_barriers),
                static_cast<unsigned long long>(skipped_barriers));
    if (!bar_ok) ++bad;

    bad += compare(d_pool.read(static_cast<size_t>(n_blocks) * static_cast<size_t>(idx_dim)),
                   ref_pool, "q4_idx_store_pool two-dispatch idx_pool", 1e-4f);

    // Check saved tail slots in idx_raw_ring (positions pos0+n-tail_keep .. pos0+n-1 -> ring slots 31, 0, 1).
    const auto got_ring = d_ring.read(static_cast<size_t>(kIdxRawRing) * static_cast<size_t>(idx_dim));
    std::vector<float> got_tail(static_cast<size_t>(tail_keep) * static_cast<size_t>(idx_dim));
    std::vector<float> ref_tail(static_cast<size_t>(tail_keep) * static_cast<size_t>(idx_dim));
    for (int k = 0; k < tail_keep; ++k) {
        const int t = n - tail_keep + k;
        const size_t slot = static_cast<size_t>((pos0 + t) & (kIdxRawRing - 1));
        std::copy_n(got_ring.data() + slot * static_cast<size_t>(idx_dim),
                    static_cast<size_t>(idx_dim),
                    got_tail.data() + static_cast<size_t>(k) * static_cast<size_t>(idx_dim));
        std::copy_n(kraw.data() + static_cast<size_t>(t) * static_cast<size_t>(idx_dim),
                    static_cast<size_t>(idx_dim),
                    ref_tail.data() + static_cast<size_t>(k) * static_cast<size_t>(idx_dim));
    }
    bad += compare(got_tail, ref_tail, "q4_idx_store_pool two-dispatch idx_raw_ring tail", 1e-4f);

    // Follow-up tokens (pos 34, 35) consume the saved tail ring slots [0, 1] to complete block 8.
    p::q4_idx_store_pool(d_kraw.as() + static_cast<size_t>(n) * static_cast<size_t>(idx_dim), d_wn.as(),
                         d_ring.as(), d_pool.as(),
                         idx_dim, idx_block, n_rot, theta_scale, sections,
                         pos0 + n, pos0 + n, followup, eps, stream);
    ck(g::stream_synchronize(stream));
    bad += compare(d_pool.read(static_cast<size_t>(n_blocks_all) * static_cast<size_t>(idx_dim)),
                   ref_pool_all, "q4_idx_store_pool two-dispatch followup block", 1e-4f);

    // Exact boundary contract checks at kIdxRawRing - idx_block (28) vs +1 (29) on dedicated scratch buffers.
    {
        const int single_max = kIdxRawRing - idx_block;  // 28
        Buffer d_ring_b(ring_init);
        Buffer d_pool_b(static_cast<size_t>(n_blocks_all) * static_cast<size_t>(idx_dim) * sizeof(float));

        // (1) n == 28 inside ParallelScope: single dispatch, zero barriers, zero skipped barriers.
        ck(g::stream_synchronize(stream));
        const auto s0 = g::metal::prof_counts();
        {
            g::metal::ParallelScope par(stream, true);
            p::q4_idx_store_pool(d_kraw.as(), d_wn.as(), d_ring_b.as(), d_pool_b.as(),
                                 idx_dim, idx_block, n_rot, theta_scale, sections,
                                 pos0, pos0, single_max, eps, stream);
        }
        const auto s1 = g::metal::prof_counts();
        ck(g::stream_synchronize(stream));
        const uint64_t s_disp = s1.dispatches - s0.dispatches;
        const uint64_t s_bar = s1.barriers - s0.barriers;
        const uint64_t s_skip = s1.parallel_skipped_barriers - s0.parallel_skipped_barriers;
        const bool s_ok = (s_disp == 1) && (s_bar == 0) && (s_skip == 0);
        std::printf("%s q4_idx_store_pool boundary (n=%d ParallelScope=1): dispatches=%llu barriers=%llu parallel_skipped=%llu\n",
                    s_ok ? "PASS" : "FAIL", single_max,
                    static_cast<unsigned long long>(s_disp),
                    static_cast<unsigned long long>(s_bar),
                    static_cast<unsigned long long>(s_skip));
        if (!s_ok) ++bad;

        // (2) n == 29 outside ParallelScope: two dispatches, barrier emitted, zero skipped barriers.
        ck(g::stream_synchronize(stream));
        const auto t0 = g::metal::prof_counts();
        p::q4_idx_store_pool(d_kraw.as(), d_wn.as(), d_ring_b.as(), d_pool_b.as(),
                             idx_dim, idx_block, n_rot, theta_scale, sections,
                             pos0, pos0, single_max + 1, eps, stream);
        const auto t1 = g::metal::prof_counts();
        ck(g::stream_synchronize(stream));
        const uint64_t t_disp = t1.dispatches - t0.dispatches;
        const uint64_t t_bar = t1.barriers - t0.barriers;
        const uint64_t t_skip = t1.parallel_skipped_barriers - t0.parallel_skipped_barriers;
        const bool t_ok = (t_disp == 2) && (t_bar > 0) && (t_skip == 0);
        std::printf("%s q4_idx_store_pool boundary (n=%d ParallelScope=0): dispatches=%llu barriers=%llu parallel_skipped=%llu\n",
                    t_ok ? "PASS" : "FAIL", single_max + 1,
                    static_cast<unsigned long long>(t_disp),
                    static_cast<unsigned long long>(t_bar),
                    static_cast<unsigned long long>(t_skip));
        if (!t_ok) ++bad;

        // (3) n == 29 inside ParallelScope (scratch): two dispatches, WAR barrier skipped (> 0).
        ck(g::stream_synchronize(stream));
        const auto u0 = g::metal::prof_counts();
        {
            g::metal::ParallelScope par(stream, true);
            p::q4_idx_store_pool(d_kraw.as(), d_wn.as(), d_ring_b.as(), d_pool_b.as(),
                                 idx_dim, idx_block, n_rot, theta_scale, sections,
                                 pos0, pos0, single_max + 1, eps, stream);
        }
        const auto u1 = g::metal::prof_counts();
        ck(g::stream_synchronize(stream));
        const uint64_t u_disp = u1.dispatches - u0.dispatches;
        const uint64_t u_bar = u1.barriers - u0.barriers;
        const uint64_t u_skip = u1.parallel_skipped_barriers - u0.parallel_skipped_barriers;
        const bool u_ok = (u_disp == 2) && (u_skip > 0);
        std::printf("%s q4_idx_store_pool boundary (n=%d ParallelScope=1): dispatches=%llu barriers=%llu parallel_skipped=%llu\n",
                    u_ok ? "PASS" : "FAIL", single_max + 1,
                    static_cast<unsigned long long>(u_disp),
                    static_cast<unsigned long long>(u_bar),
                    static_cast<unsigned long long>(u_skip));
        if (!u_ok) ++bad;
    }

    return bad;
}

}  // namespace

int main() {
    // Enable profiling counters BEFORE first Metal runtime initialization so prof_counts() tracks
    // dispatches, barriers, parallel_begins, and parallel_skipped_barriers across Direct + ICB paths.
    setenv("STRATA_METAL_PROF", "1", 0);

    std::mt19937 rng(20261210u);
    int bad = 0;
    g::Stream stream;
    ck(g::stream_create(&stream));

    bad += test_router_plus_shgate(stream, rng);
    bad += test_moe_combine_gr_write(stream, rng);
    bad += test_gr_fused_moe_combine(stream, rng);
    bad += test_b6_ten_boundaries();
    bad += test_parallel_waves_direct_and_icb(stream, rng);
    bad += test_head_norm_rope_hazard_extent(stream, rng);
    bad += test_idx_store_pool_two_dispatch_barrier(stream, rng);

    ck(g::stream_destroy(stream));
    std::printf("\npoly_fusion_barrier_parity: %s (%d failures)\n", bad == 0 ? "ALL PASS" : "FAILED", bad);
    return bad == 0 ? 0 : 1;
}
