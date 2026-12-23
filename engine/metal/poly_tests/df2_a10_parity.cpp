// metal/poly_tests/df2_a10_parity.cpp - Unit & synthetic E2E parity tests for the
// DFlash2 Turbo Suite on Metal:
//   - STRATA_METAL_DF2_CONV_VEC (vectorized conv_rms_quant for BOTH FP16/F32 and Q8_0!)
//   - STRATA_POLY_DF2_KV_FP16 (FP16 KV rings in single-slot + multi-slot + copy_slot_ring + chain)
//   - Direct FP16 producers (df2_f32_to_half, rms_quant, conv_quant, conv_rms_quant, swiglu_quant, attn_merge)
//   - STRATA_METAL_DF2_A10 / STRATA_METAL_DF2_SPLITK / STRATA_METAL_DF2_Q8_V2 (policy/zero-VRAM on non-Apple10;
//     live Metal 4 COOP_K4 GEMM + Split-K + v2 M=17..32 + ICB Graph + synthetic E2E on Apple10)
//   - Q4_0 fast-path regression check alongside DF2_CONV_VEC & DF2_KV_FP16
#include "test_utils.hpp"
#include "../src/poly/dflash2_a10_test.hpp"
#include "../src/poly/hw_topo.hpp"
#include "dflash2_poly.hpp"
#include "strata/gpu/metal.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 64u);
    return uint16_t((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

inline int fp16_ordered(uint16_t h) {
    const int mag = int(h & 0x7FFFu);
    return (h & 0x8000u) ? -mag : mag;
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

int compare_f16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref,
                int ulp_tol, const char* label) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    int max_ulp = 0;
    size_t nonfin = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ggml_fp16_to_fp32(got[i]))) ++nonfin;
        max_ulp = std::max(max_ulp, std::abs(fp16_ordered(got[i]) - fp16_ordered(ref[i])));
    }
    if (nonfin > 0 || max_ulp > ulp_tol) {
        std::printf("FAIL %s: nonfin=%zu max_ulp=%d (tol=%d)\n", label, nonfin, max_ulp, ulp_tol);
        return 1;
    }
    return 0;
}

int compare_rel(const std::vector<float>& got, const std::vector<float>& ref,
                float tol, const char* label) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    float max_abs = 0.0f, max_ref = 0.0f;
    int nonfin = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) ++nonfin;
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const float rel = max_abs / (1e-5f + max_ref);
    if (nonfin > 0 || rel > tol) {
        std::printf("FAIL %s: nonfin=%d max_abs=%g rel=%g (tol=%g)\n", label, nonfin, max_abs, rel, tol);
        return 1;
    }
    return 0;
}

struct ResetOverrides {
    ~ResetOverrides() {
        md::df2_a10_set_override(-1);
        md::df2_splitk_set_override(-1);
        md::df2_q8_v2_set_override(-1);
        md::df2_conv_vec_set_override(-1);
        md::df2_kv_fp16_set_override(-1);
    }
};

int test_policy_and_zero_vram(bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };
    ResetOverrides guard;

    // Default-OFF verification
    if (!std::getenv("STRATA_METAL_DF2_A10")) {
        expect(!md::df2_a10_enabled(), "DF2_A10 must default OFF");
        expect(!md::df2_splitk_enabled(), "DF2_SPLITK must be inactive when DF2_A10=0");
    }
    if (!std::getenv("STRATA_METAL_DF2_Q8_V2")) {
        expect(md::df2_q8_v2_mode() == 0, "DF2_Q8_V2 must default OFF");
    }
    if (!std::getenv("STRATA_METAL_DF2_CONV_VEC")) {
        expect(!md::df2_conv_vec_enabled(), "DF2_CONV_VEC must default OFF");
    }
    if (!std::getenv("STRATA_POLY_DF2_KV_FP16")) {
        expect(!md::df2_kv_fp16_enabled(), "DF2_KV_FP16 must default OFF");
    }

    // Cross-chip toggle checks
    md::df2_conv_vec_set_override(1);
    expect(md::df2_conv_vec_enabled(), "DF2_CONV_VEC override=1 must enable");
    md::df2_conv_vec_set_override(0);
    expect(!md::df2_conv_vec_enabled(), "DF2_CONV_VEC override=0 must disable");

    md::df2_kv_fp16_set_override(1);
    expect(md::df2_kv_fp16_enabled(), "DF2_KV_FP16 override=1 must enable");
    md::df2_kv_fp16_set_override(0);
    expect(!md::df2_kv_fp16_enabled(), "DF2_KV_FP16 override=0 must disable");

    // Pick-label checks (Split-K rollback)
    md::df2_splitk_set_override(1);
    expect(std::strcmp(md::df2_a10_pick_label(8192, 2048), "16_k4_s4") == 0, "pick_label 8192x2048 sk=4");
    expect(std::strcmp(md::df2_a10_pick_label(2048, 2048), "16_k8_s2") == 0, "pick_label 2048x2048 sk=2");
    md::df2_splitk_set_override(0);
    expect(std::strcmp(md::df2_a10_pick_label(8192, 2048), "16_k8") == 0, "pick_label splitk=0 -> 16_k8");
    expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 2048, 24), "none") == 0,
           "v2 pick_label splitk=0 2048x2048 -> none");
    expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 12288, 24), "pad_m32_32_k4") == 0,
           "v2 pick_label 2048x12288 -> pad_m32_32_k4");
    md::df2_splitk_set_override(-1);

    if (!is_a10) {
        md::df2_a10_set_override(1);
        md::df2_q8_v2_set_override(1);
        expect(!md::df2_a10_enabled(), "non-Apple10: DF2_A10 must remain OFF even with override=1");
        expect(!md::df2_splitk_enabled(), "non-Apple10: DF2_SPLITK must remain OFF");
        expect(md::df2_q8_v2_mode() == 0, "non-Apple10: DF2_Q8_V2 must remain OFF");
        expect(md::df2_a10_scratch_allocated_bytes() == 0, "non-Apple10: Df2A10Scratch must remain 0 bytes");
    } else {
        md::df2_a10_set_override(0);
        md::df2_q8_v2_set_override(1);
        expect(!md::df2_a10_enabled(), "Apple10: DF2_A10 override=0 must disable");
        expect(md::df2_q8_v2_mode() == 0, "Apple10: DF2_A10=0 must disable Q8_V2");
        md::df2_a10_set_override(1);
        expect(md::df2_a10_enabled(), "Apple10: DF2_A10 override=1 must enable");
        expect(md::df2_splitk_enabled(), "Apple10: DF2_SPLITK defaults ON inside DF2_A10=1");
        md::df2_splitk_set_override(0);
        expect(!md::df2_splitk_enabled(), "Apple10: DF2_SPLITK override=0 disables Split-K");
        md::df2_splitk_set_override(1);
        expect(md::df2_q8_v2_mode() == 1, "Apple10: DF2_A10=1 + Q8_V2=1 must enable v2");
    }

    std::printf("policy_and_zero_vram: %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_fp16_producers_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    // 1) df2_f32_to_half (aligned multiple of 4 + unaligned tail + clamp)
    for (int n : {1024, 1027}) {
        std::vector<float> h_in = rand_vec(size_t(n), rng, -100.0f, 100.0f);
        h_in[0] = 100000.0f;
        h_in[1] = -100000.0f;
        h_in[2] = 0.0f;
        Buffer d_in(h_in);
        Buffer d_out(size_t(n) * sizeof(uint16_t));
        ck(g::memset_device(d_out.ptr, 0xFF, size_t(n) * sizeof(uint16_t)));
        md::df2_f32_to_half_raw(d_in.as<float>(), d_out.ptr, n, s);
        ck(g::stream_synchronize(s));
        std::vector<uint16_t> ref(static_cast<size_t>(n), 0u);
        for (int i = 0; i < n; ++i) {
            const float c = std::clamp(h_in[size_t(i)], -65504.0f, 65504.0f);
            ref[size_t(i)] = ggml_fp32_to_fp16(c);
        }
        char lbl[64];
        std::snprintf(lbl, sizeof lbl, "f32_to_half(n=%d)", n);
        bad += compare_f16(d_out.read<uint16_t>(size_t(n)), ref, 0, lbl);
    }
    // 1b) df2_f32_to_half unaligned src/dst pointer scalar fallback check (multiple-of-4 count, non-16B/8B ptrs)
    {
        const int n = 64;
        std::vector<float> h_in = rand_vec(size_t(n) + 4u, rng, -50.0f, 50.0f);
        h_in[1] = 80000.0f;
        h_in[2] = -80000.0f;
        Buffer d_in(h_in);
        Buffer d_out((size_t(n) + 4u) * sizeof(uint16_t));
        ck(g::memset_device(d_out.ptr, 0xFF, (size_t(n) + 4u) * sizeof(uint16_t)));
        md::df2_f32_to_half_raw(d_in.as<float>() + 1, static_cast<uint16_t*>(d_out.ptr) + 1, n, s);
        ck(g::stream_synchronize(s));
        auto got_all = d_out.read<uint16_t>(size_t(n) + 2u);
        std::vector<uint16_t> got(got_all.begin() + 1, got_all.begin() + 1 + n);
        std::vector<uint16_t> ref(static_cast<size_t>(n), 0u);
        for (int i = 0; i < n; ++i) {
            ref[size_t(i)] = ggml_fp32_to_fp16(std::clamp(h_in[size_t(i + 1)], -65504.0f, 65504.0f));
        }
        bad += compare_f16(got, ref, 0, "f32_to_half(unaligned_ptrs)");
    }

    // 2) df2_rms_quant optional xh
    {
        const int N = 1024, B = 8;
        auto h_x = rand_vec(size_t(B) * size_t(N), rng, -2.0f, 2.0f);
        auto h_g = rand_vec(size_t(N), rng, 0.5f, 1.5f);
        Buffer d_x(h_x), d_g(h_g);
        Buffer d_xn(size_t(B) * size_t(N) * sizeof(float));
        Buffer d_xh(size_t(B) * size_t(N) * sizeof(uint16_t));
        Buffer d_xh_ref(size_t(B) * size_t(N) * sizeof(uint16_t));
        md::df2_rms_quant_raw(d_x.as<float>(), d_g.as<float>(), d_xn.as<float>(),
                              nullptr, nullptr, d_xh.ptr, N, 1e-6f, B, s);
        md::df2_f32_to_half_raw(d_xn.as<float>(), d_xh_ref.ptr, int64_t(B) * N, s);
        ck(g::stream_synchronize(s));
        bad += compare_f16(d_xh.read<uint16_t>(size_t(B) * size_t(N)),
                           d_xh_ref.read<uint16_t>(size_t(B) * size_t(N)), 0, "rms_quant_xh");
    }

    // 3) df2_conv_quant optional xh (including multi-slot blk_len=8, B=16)
    {
        const int H = 1024, group = 16, B = 16, blk_len = 8;
        const int dyn_stride = 2 * 2 * (H / group);
        auto h_x = rand_vec(size_t(B) * size_t(H), rng, -1.5f, 1.5f);
        auto h_dyn = rand_vec(size_t(B) * size_t(dyn_stride), rng, -0.5f, 0.5f);
        auto h_base = rand_vec(size_t(2 * H), rng, -0.5f, 0.5f);
        Buffer d_x(h_x), d_dyn(h_dyn), d_base(h_base);
        Buffer d_xc(size_t(B) * size_t(H) * sizeof(float));
        Buffer d_xh(size_t(B) * size_t(H) * sizeof(uint16_t));
        Buffer d_xh_ref(size_t(B) * size_t(H) * sizeof(uint16_t));
        md::df2_conv_quant_raw(d_x.as<float>(), d_dyn.as<float>(), dyn_stride, d_base.as<float>(),
                               d_xc.as<float>(), nullptr, nullptr, d_xh.ptr, H, group, B, blk_len, s);
        md::df2_f32_to_half_raw(d_xc.as<float>(), d_xh_ref.ptr, int64_t(B) * H, s);
        ck(g::stream_synchronize(s));
        bad += compare_f16(d_xh.read<uint16_t>(size_t(B) * size_t(H)),
                           d_xh_ref.read<uint16_t>(size_t(B) * size_t(H)), 0, "conv_quant_xh");
    }

    // 4) df2_swiglu_quant optional xh
    {
        const int I = 1024, B = 8;
        auto h_g = rand_vec(size_t(B) * size_t(I), rng, -3.0f, 3.0f);
        auto h_u = rand_vec(size_t(B) * size_t(I), rng, -2.0f, 2.0f);
        Buffer d_g(h_g), d_u(h_u);
        Buffer d_f(size_t(B) * size_t(I) * sizeof(float));
        Buffer d_xh(size_t(B) * size_t(I) * sizeof(uint16_t));
        Buffer d_xh_ref(size_t(B) * size_t(I) * sizeof(uint16_t));
        md::df2_swiglu_quant_raw(d_g.as<float>(), d_u.as<float>(), d_f.as<float>(),
                                 nullptr, nullptr, d_xh.ptr, I, B, s);
        md::df2_f32_to_half_raw(d_f.as<float>(), d_xh_ref.ptr, int64_t(B) * I, s);
        ck(g::stream_synchronize(s));
        bad += compare_f16(d_xh.read<uint16_t>(size_t(B) * size_t(I)),
                           d_xh_ref.read<uint16_t>(size_t(B) * size_t(I)), 0, "swiglu_quant_xh");
    }

    // 5) df2_attn_merge optional xh (multi-slot n_slots=2, B=8)
    {
        const int n_heads = 8, n_kv = 2, gqa = 4, q_tiles = 1, B = 8, n_slots = 2, win = 2048;
        const int n_tiles = n_kv * q_tiles;
        const int hq = n_heads * 128;
        const int M = n_slots * B;
        const size_t part_n = size_t(n_slots) * 33u * size_t(n_tiles) * 32u * 130u;
        std::vector<float> h_part(part_n, 0.0f);
        std::uniform_real_distribution<float> pd(-1.0f, 1.0f);
        std::uniform_real_distribution<float> ld(0.2f, 4.0f);
        for (int si = 0; si < n_slots; ++si) {
            for (int c = 0; c < 4; ++c) {
                for (int t = 0; t < n_tiles; ++t) {
                    for (int row = 0; row < 32; ++row) {
                        const size_t base = (((size_t(si) * 33u + size_t(c)) * size_t(n_tiles) + size_t(t)) * 32u + size_t(row)) * 130u;
                        h_part[base + 0] = pd(rng);
                        h_part[base + 1] = ld(rng);
                        for (int d = 0; d < 128; ++d) h_part[base + 2 + d] = pd(rng);
                    }
                }
            }
        }
        const int32_t h_s[2] = {150, 200};
        Buffer d_part(h_part);
        Buffer d_s(sizeof(h_s));
        d_s.put(h_s, sizeof(h_s));
        Buffer d_ao(size_t(M) * size_t(hq) * sizeof(float));
        Buffer d_xh(size_t(M) * size_t(hq) * sizeof(uint16_t));
        Buffer d_xh_ref(size_t(M) * size_t(hq) * sizeof(uint16_t));
        md::df2_attn_merge_raw(d_part.as<float>(), d_s.as<int32_t>(), d_ao.as<float>(),
                               nullptr, nullptr, d_xh.ptr, win, n_heads, n_kv, q_tiles, B, n_slots, s);
        md::df2_f32_to_half_raw(d_ao.as<float>(), d_xh_ref.ptr, int64_t(M) * hq, s);
        ck(g::stream_synchronize(s));
        bad += compare_f16(d_xh.read<uint16_t>(size_t(M) * size_t(hq)),
                           d_xh_ref.read<uint16_t>(size_t(M) * size_t(hq)), 0, "attn_merge_xh");
    }

    std::printf("fp16_producers_parity (all 5 kernels): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int compare_cos_rmse(const std::vector<float>& got, const std::vector<float>& ref,
                     double min_cos, double max_rmse, const char* label) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    double mse = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    int nonfin = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) ++nonfin;
        const double a = got[i], b = ref[i];
        mse += (a - b) * (a - b);
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    const double rmse = std::sqrt(mse / double(std::max<size_t>(1, ref.size())));
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    if (nonfin > 0 || cos_sim < min_cos || rmse > max_rmse) {
        std::printf("FAIL %s: nonfin=%d cos=%.7f (min=%.6f) rmse=%.6f (max=%.6f)\n",
                    label, nonfin, cos_sim, min_cos, rmse, max_rmse);
        return 1;
    }
    return 0;
}

int test_conv_vec_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    struct Case { int H; int group; int B; int blk_len; bool want_q8; bool want_xh; };
    const Case cases[] = {
        {512,  16,  8, 0, true,  false},  // Q8_0 decode (M4 Apple9 primary hot path!)
        {2048, 16,  8, 0, true,  false},  // Qwen4 DFlash2 hidden_size=2048 Q8_0
        {3072, 16,  8, 0, true,  true},   // max H=3072 simultaneous Q8_0 + FP16 + FP32
        {2048, 16, 16, 8, true,  false},  // multi-slot blk_len=8 Q8_0
        {2048, 16,  8, 0, false, true},   // Apple10 FP16-only path (xq == nullptr)
        {1024,  4,  1, 0, true,  true},   // min group=4, B=1
        {768,   6,  8, 0, true,  true},   // negative guard: non-power-of-two group must safely fall back to scalar!
    };

    for (const auto& c : cases) {
        const int dyn_stride = 2 * 2 * (c.H / c.group);
        const size_t n_el = size_t(c.B) * size_t(c.H);
        const size_t nb_el = size_t(c.B) * size_t(c.H >> 5);
        auto h_x = rand_vec(n_el, rng, -1.5f, 1.5f);
        auto h_dyn = rand_vec(size_t(c.B) * size_t(dyn_stride), rng, -0.4f, 0.4f);
        auto h_base = rand_vec(size_t(2 * c.H), rng, -0.4f, 0.4f);
        auto h_h0 = rand_vec(n_el, rng, -1.0f, 1.0f);
        auto h_g = rand_vec(size_t(c.H), rng, 0.5f, 1.5f);

        Buffer d_x(h_x), d_dyn(h_dyn), d_base(h_base), d_g(h_g);
        Buffer d_h_ref(h_h0), d_h_vec(h_h0);
        Buffer d_xn_ref(n_el * sizeof(float)), d_xn_vec(n_el * sizeof(float));
        Buffer d_xq_ref(std::max<size_t>(64, n_el)), d_xq_vec(std::max<size_t>(64, n_el));
        Buffer d_xd_ref(std::max<size_t>(64, nb_el * sizeof(float))), d_xd_vec(std::max<size_t>(64, nb_el * sizeof(float)));
        Buffer d_xh_ref(std::max<size_t>(64, n_el * sizeof(uint16_t))), d_xh_vec(std::max<size_t>(64, n_el * sizeof(uint16_t)));

        ck(g::memset_device(d_xq_vec.ptr, 0xFF, std::max<size_t>(64, n_el)));
        ck(g::memset_device(d_xh_vec.ptr, 0xFF, std::max<size_t>(64, n_el * sizeof(uint16_t))));

        md::df2_conv_rms_quant_raw(d_x.as<float>(), d_dyn.as<float>(), dyn_stride, d_base.as<float>(),
                                   d_h_ref.as<float>(), d_g.as<float>(), d_xn_ref.as<float>(),
                                   c.H, c.group, 1e-6f,
                                   c.want_q8 ? d_xq_ref.ptr : nullptr, c.want_q8 ? d_xd_ref.as<float>() : nullptr,
                                   c.want_xh ? d_xh_ref.ptr : nullptr, c.B, c.blk_len, /*use_vec=*/false, s);
        md::df2_conv_rms_quant_raw(d_x.as<float>(), d_dyn.as<float>(), dyn_stride, d_base.as<float>(),
                                   d_h_vec.as<float>(), d_g.as<float>(), d_xn_vec.as<float>(),
                                   c.H, c.group, 1e-6f,
                                   c.want_q8 ? d_xq_vec.ptr : nullptr, c.want_q8 ? d_xd_vec.as<float>() : nullptr,
                                   c.want_xh ? d_xh_vec.ptr : nullptr, c.B, c.blk_len, /*use_vec=*/true, s);
        ck(g::stream_synchronize(s));

        char lbl[128];
        std::snprintf(lbl, sizeof lbl, "conv_vec_h(H=%d,B=%d,blk=%d)", c.H, c.B, c.blk_len);
        bad += compare(d_h_vec.read<float>(n_el), d_h_ref.read<float>(n_el), lbl, 1e-6f);
        std::snprintf(lbl, sizeof lbl, "conv_vec_xn(H=%d,B=%d,blk=%d)", c.H, c.B, c.blk_len);
        bad += compare(d_xn_vec.read<float>(n_el), d_xn_ref.read<float>(n_el), lbl, 1e-5f);
        if (c.want_xh) {
            std::snprintf(lbl, sizeof lbl, "conv_vec_xh(H=%d,B=%d,blk=%d)", c.H, c.B, c.blk_len);
            bad += compare_f16(d_xh_vec.read<uint16_t>(n_el), d_xh_ref.read<uint16_t>(n_el), 1, lbl);
        }
        if (c.want_q8) {
            auto xd_v = d_xd_vec.read<float>(nb_el);
            auto xd_r = d_xd_ref.read<float>(nb_el);
            std::snprintf(lbl, sizeof lbl, "conv_vec_xd(H=%d,B=%d,blk=%d)", c.H, c.B, c.blk_len);
            bad += compare(xd_v, xd_r, lbl, 1e-5f);
            auto xq_v = d_xq_vec.read<int8_t>(n_el);
            auto xq_r = d_xq_ref.read<int8_t>(n_el);
            int max_qdiff = 0;
            for (size_t i = 0; i < n_el; ++i) max_qdiff = std::max(max_qdiff, std::abs(int(xq_v[i]) - int(xq_r[i])));
            if (max_qdiff > 1) {
                std::printf("FAIL conv_vec_xq(H=%d,B=%d,blk=%d): max_qdiff=%d\n", c.H, c.B, c.blk_len, max_qdiff);
                ++bad;
            }
        }
    }

    // Negative alignment guard: misaligned xq_out (+1 byte) must safely fall back to scalar df2_conv_rms_quant
    {
        const int H = 512, group = 16, B = 4, dyn_stride = 2 * 2 * (H / group);
        const size_t n_el = size_t(B) * size_t(H), nb_el = size_t(B) * size_t(H >> 5);
        auto h_x = rand_vec(n_el, rng, -1.0f, 1.0f);
        auto h_dyn = rand_vec(size_t(B) * size_t(dyn_stride), rng, -0.3f, 0.3f);
        auto h_base = rand_vec(size_t(2 * H), rng, -0.3f, 0.3f);
        auto h_h0 = rand_vec(n_el, rng, -0.5f, 0.5f);
        auto h_g = rand_vec(size_t(H), rng, 0.8f, 1.2f);
        Buffer d_x(h_x), d_dyn(h_dyn), d_base(h_base), d_h_ref(h_h0), d_h_vec(h_h0), d_g(h_g);
        Buffer d_xn_ref(n_el * sizeof(float)), d_xn_vec(n_el * sizeof(float));
        Buffer d_xq_ref(n_el + 16), d_xq_vec(n_el + 16);
        Buffer d_xd_ref(nb_el * sizeof(float)), d_xd_vec(nb_el * sizeof(float));
        void* unaligned_ref = static_cast<uint8_t*>(d_xq_ref.ptr) + 1;
        void* unaligned_vec = static_cast<uint8_t*>(d_xq_vec.ptr) + 1;
        md::df2_conv_rms_quant_raw(d_x.as<float>(), d_dyn.as<float>(), dyn_stride, d_base.as<float>(),
                                   d_h_ref.as<float>(), d_g.as<float>(), d_xn_ref.as<float>(), H, group, 1e-6f,
                                   unaligned_ref, d_xd_ref.as<float>(), nullptr, B, 0, /*use_vec=*/false, s);
        md::df2_conv_rms_quant_raw(d_x.as<float>(), d_dyn.as<float>(), dyn_stride, d_base.as<float>(),
                                   d_h_vec.as<float>(), d_g.as<float>(), d_xn_vec.as<float>(), H, group, 1e-6f,
                                   unaligned_vec, d_xd_vec.as<float>(), nullptr, B, 0, /*use_vec=*/true, s);
        ck(g::stream_synchronize(s));
        bad += compare(d_xn_vec.read<float>(n_el), d_xn_ref.read<float>(n_el), "conv_vec_unaligned_xq_fallback", 0.0f);
        auto q_ref = d_xq_ref.read<int8_t>(n_el + 1);
        auto q_vec = d_xq_vec.read<int8_t>(n_el + 1);
        for (size_t i = 1; i < n_el + 1; ++i) {
            if (q_ref[i] != q_vec[i]) {
                std::printf("FAIL conv_vec_unaligned_xq_fallback: byte mismatch at %zu\n", i);
                ++bad;
                break;
            }
        }
    }

    // Metal ICB Graph capture + 3x replay for df2_conv_rms_quant_vec (Q8_0 + FP16)
    {
        const int H = 2048, group = 16, B = 8, dyn_stride = 2 * 2 * (H / group);
        const size_t n_el = size_t(B) * size_t(H), nb_el = size_t(B) * size_t(H >> 5);
        auto h_x = rand_vec(n_el, rng, -1.0f, 1.0f);
        auto h_dyn = rand_vec(size_t(B) * size_t(dyn_stride), rng, -0.3f, 0.3f);
        auto h_base = rand_vec(size_t(2 * H), rng, -0.3f, 0.3f);
        auto h_h0 = rand_vec(n_el, rng, -0.5f, 0.5f);
        auto h_g = rand_vec(size_t(H), rng, 0.8f, 1.2f);
        Buffer d_x(h_x), d_dyn(h_dyn), d_base(h_base), d_h(h_h0), d_g(h_g);
        Buffer d_xn(n_el * sizeof(float)), d_xq(n_el), d_xd(nb_el * sizeof(float)), d_xh(n_el * sizeof(uint16_t));
        Buffer d_href(h_h0), d_xnref(n_el * sizeof(float)), d_xqref(n_el), d_xdref(nb_el * sizeof(float));

        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        md::df2_conv_rms_quant_raw(d_x.as<float>(), d_dyn.as<float>(), dyn_stride, d_base.as<float>(),
                                   d_h.as<float>(), d_g.as<float>(), d_xn.as<float>(), H, group, 1e-6f,
                                   d_xq.ptr, d_xd.as<float>(), d_xh.ptr, B, 0, /*use_vec=*/true, s);
        ck(g::end_capture(s, &graph));
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));

        for (int it = 0; it < 3; ++it) {
            auto nx = rand_vec(n_el, rng, -1.0f, 1.0f);
            d_x.put(nx.data(), n_el * sizeof(float));
            d_h.put(h_h0.data(), n_el * sizeof(float));
            d_href.put(h_h0.data(), n_el * sizeof(float));
            ck(g::graph_launch(exec, s));
            md::df2_conv_rms_quant_raw(d_x.as<float>(), d_dyn.as<float>(), dyn_stride, d_base.as<float>(),
                                       d_href.as<float>(), d_g.as<float>(), d_xnref.as<float>(), H, group, 1e-6f,
                                       d_xqref.ptr, d_xdref.as<float>(), nullptr, B, 0, /*use_vec=*/false, s);
            ck(g::stream_synchronize(s));
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "conv_vec_graph_it%d", it);
            bad += compare(d_xn.read<float>(n_el), d_xnref.read<float>(n_el), lbl, 1e-5f);
        }
        ck(g::graph_exec_destroy(exec));
    }

    std::printf("conv_vec_parity (Q8_0 + FP16 + blk_len + ICB): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

// Minimal synthetic DFlash2 model fixture builder
struct SynthDf2Fixture {
    std::filesystem::path dir;
    int N = 512, L = 2, NH = 8, NKV = 2, HD = 128, I = 512, V = 64, B = 8;
    int win = 2048, ks = 2, grp = 16, rank = 256, mask_id = 63;
    std::vector<float> embed;
    std::vector<float> head;

    explicit SynthDf2Fixture(std::mt19937& rng) {
        dir = std::filesystem::temp_directory_path() / "poly_df2_a10_parity_synth";
        std::filesystem::create_directories(dir);

        struct StTensor { std::string name; std::vector<int64_t> shape; std::vector<uint16_t> bf16; };
        std::vector<StTensor> tensors;
        auto add_t = [&](const std::string& name, std::vector<int64_t> shape, float scale, float bias = 0.0f) {
            int64_t n = 1;
            for (int64_t d : shape) n *= d;
            StTensor t{name, shape, std::vector<uint16_t>(size_t(n))};
            std::uniform_real_distribution<float> dist(-scale, scale);
            for (int64_t i = 0; i < n; ++i) t.bf16[size_t(i)] = f32_to_bf16(bias + dist(rng));
            tensors.push_back(std::move(t));
        };

        const int HQ = NH * HD, KV = NKV * HD, TAP_N = 2 * N, DYN_R = 2 * ks * (N / grp);
        add_t("fc.weight", {N, TAP_N}, 0.05f);
        add_t("hidden_norm.weight", {N}, 0.1f, 1.0f);
        add_t("norm.weight", {N}, 0.1f, 1.0f);
        add_t("candidate_selector.hidden_projection.weight", {rank, N}, 0.05f);
        add_t("candidate_selector.predecessor_codebook", {V, rank}, 0.1f);
        add_t("candidate_selector.successor_codebook", {V, rank}, 0.1f);
        for (int l = 0; l < L; ++l) {
            const std::string pr = "layers." + std::to_string(l) + ".";
            add_t(pr + "input_layernorm.weight", {N}, 0.1f, 1.0f);
            add_t(pr + "post_attention_layernorm.weight", {N}, 0.1f, 1.0f);
            add_t(pr + "self_attn.q_norm.weight", {HD}, 0.1f, 1.0f);
            add_t(pr + "self_attn.k_norm.weight", {HD}, 0.1f, 1.0f);
            add_t(pr + "attention_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f);
            add_t(pr + "mlp_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f);
            add_t(pr + "attention_conv.kernel_projection.weight", {DYN_R, N}, 0.05f);
            add_t(pr + "mlp_conv.kernel_projection.weight", {DYN_R, N}, 0.05f);
            add_t(pr + "self_attn.q_proj.weight", {HQ, N}, 0.05f);
            add_t(pr + "self_attn.k_proj.weight", {KV, N}, 0.05f);
            add_t(pr + "self_attn.v_proj.weight", {KV, N}, 0.05f);
            add_t(pr + "self_attn.o_proj.weight", {N, HQ}, 0.05f);
            add_t(pr + "mlp.gate_proj.weight", {I, N}, 0.05f);
            add_t(pr + "mlp.up_proj.weight", {I, N}, 0.05f);
            add_t(pr + "mlp.down_proj.weight", {N, I}, 0.05f);
        }

        std::ostringstream hdr;
        hdr << "{";
        uint64_t off = 0;
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& t = tensors[i];
            const uint64_t bytes = uint64_t(t.bf16.size()) * 2u;
            if (i) hdr << ",";
            hdr << "\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
            for (size_t d = 0; d < t.shape.size(); ++d) hdr << (d ? "," : "") << t.shape[d];
            hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
            off += bytes;
        }
        hdr << "}";
        std::string hs = hdr.str();
        while ((8 + hs.size()) % 8 != 0) hs.push_back(' ');
        const uint64_t hlen = uint64_t(hs.size());
        {
            std::ofstream sf(dir / "model.safetensors", std::ios::binary);
            sf.write(reinterpret_cast<const char*>(&hlen), 8);
            sf.write(hs.data(), std::streamsize(hs.size()));
            for (const auto& t : tensors) {
                sf.write(reinterpret_cast<const char*>(t.bf16.data()), std::streamsize(t.bf16.size() * 2u));
            }
        }
        {
            std::ofstream cf(dir / "config.json");
            cf << "{\n"
               << "  \"hidden_size\": " << N << ",\n"
               << "  \"vocab_size\": " << V << ",\n"
               << "  \"draft_vocab_size\": " << V << ",\n"
               << "  \"num_hidden_layers\": " << L << ",\n"
               << "  \"intermediate_size\": " << I << ",\n"
               << "  \"rms_norm_eps\": 1e-6,\n"
               << "  \"num_attention_heads\": " << NH << ",\n"
               << "  \"num_key_value_heads\": " << NKV << ",\n"
               << "  \"head_dim\": " << HD << ",\n"
               << "  \"is_causal\": true,\n"
               << "  \"sliding_window\": " << win << ",\n"
               << "  \"use_sliding_window\": true,\n"
               << "  \"rope_theta\": 10000000.0,\n"
               << "  \"block_size\": " << B << ",\n"
               << "  \"dflash_config\": {\n"
               << "    \"block_size\": " << B << ",\n"
               << "    \"target_layer_ids\": [1, 3],\n"
               << "    \"mask_token_id\": " << mask_id << ",\n"
               << "    \"conv_kernel_size\": " << ks << ",\n"
               << "    \"conv_group_size\": " << grp << ",\n"
               << "    \"selector_rank\": " << rank << ",\n"
               << "    \"selector_top_k\": 16,\n"
               << "    \"output_multiplier\": 1.0,\n"
               << "    \"final_logit_softcapping\": null\n"
               << "  }\n"
               << "}\n";
        }
        embed = rand_vec(size_t(V) * size_t(N), rng, -0.5f, 0.5f);
        head = rand_vec(size_t(V) * size_t(N), rng, -0.25f, 0.25f);
    }

    ~SynthDf2Fixture() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

int test_synthetic_drafter_e2e(std::mt19937& rng, bool is_a10) {
    int bad = 0;
    ResetOverrides guard;
    SynthDf2Fixture fx(rng);
    const int TAP_N = 2 * fx.N;
    const int n_ctx = 40;
    const int n_new = 4;
    const auto h_taps_ctx = rand_vec(size_t(n_ctx) * size_t(TAP_N), rng, -0.5f, 0.5f);
    const auto h_taps_step = rand_vec(size_t(n_new) * size_t(TAP_N), rng, -0.5f, 0.5f);
    const auto h_taps_s2 = rand_vec(size_t(12) * size_t(TAP_N), rng, -0.5f, 0.5f);
    Buffer d_taps_ctx(h_taps_ctx), d_taps_step(h_taps_step), d_taps_s2(h_taps_s2);
    Buffer d_embed(fx.embed), d_head(fx.head);

    auto load_drafter = [&](p::DFlash2Drafter& d, p::DFlash2Drafter::WeightQuant wq, std::string& err) -> bool {
        p::DFlash2Drafter::LoadOptions opt;
        opt.quant = wq;
        opt.target_n_layer = 8;
        if (!d.load(fx.dir.string(), 0, err, opt)) return false;
        if (!d.bind_device_embed(d_embed.ptr, 0u, fx.V, err)) return false;
        if (!d.bind_head(d_head.ptr, 0u, fx.V, {}, err)) return false;
        return true;
    };

    struct RunResult {
        uint64_t vram_1slot = 0;
        uint64_t vram_4slots = 0;
        std::vector<float> fn_solo;
        std::vector<int32_t> tok_solo, tok_chain;
        std::vector<float> prob_solo, prob_chain;
        std::vector<int32_t> tok_ms[4];
        std::vector<float> prob_ms[4];
    };

    auto run_full_flow = [&](p::DFlash2Drafter& d, RunResult& res, const char* tag) -> bool {
        std::string err;
        d.reset();
        res.vram_1slot = d.vram_bytes();
        if (!d.context(d_taps_ctx.as<float>(), n_ctx, 0, err)) {
            std::printf("FAIL %s context: %s\n", tag, err.c_str());
            return false;
        }
        res.tok_solo.resize(size_t(fx.B - 1));
        res.prob_solo.resize(size_t(fx.B - 1));
        // Run twice to exercise both capture + ICB replay
        if (!d.draft(d_taps_step.as<float>(), n_new, n_ctx, 5, res.tok_solo.data(), res.prob_solo.data(), err)) {
            std::printf("FAIL %s draft1: %s\n", tag, err.c_str());
            return false;
        }
        if (!d.draft(d_taps_step.as<float>(), n_new, n_ctx, 5, res.tok_solo.data(), res.prob_solo.data(), err)) {
            std::printf("FAIL %s draft2(ICB): %s\n", tag, err.c_str());
            return false;
        }
        if (!d.debug_final_hidden(res.fn_solo, err)) {
            std::printf("FAIL %s debug_final_hidden: %s\n", tag, err.c_str());
            return false;
        }
        res.tok_chain.resize(size_t(fx.B - 1));
        res.prob_chain.resize(size_t(fx.B - 1));
        if (!d.draft_chain(n_ctx + n_new + fx.B - 1, res.tok_solo.back(),
                           res.tok_chain.data(), res.prob_chain.data(), err)) {
            std::printf("FAIL %s draft_chain: %s\n", tag, err.c_str());
            return false;
        }
        // Multi-slot flow: 4 slots -> M = 4 * 8 = 32 rows (exercises DF2_Q8_V2 on Apple10 too!)
        if (!d.init_slot_rings(4, err)) {
            std::printf("FAIL %s init_slot_rings: %s\n", tag, err.c_str());
            return false;
        }
        res.vram_4slots = d.vram_bytes();
        if (!d.copy_slot_ring(0, 1, err) || !d.copy_slot_ring(0, 3, err)) {
            std::printf("FAIL %s copy_slot_ring: %s\n", tag, err.c_str());
            return false;
        }
        if (!d.context_slot(2, d_taps_s2.as<float>(), 12, 0, err)) {
            std::printf("FAIL %s context_slot: %s\n", tag, err.c_str());
            return false;
        }
        p::DFlash2Drafter::SlotDraftItem items[4]{};
        for (int s_i = 0; s_i < 4; ++s_i) {
            res.tok_ms[s_i].resize(size_t(fx.B - 1));
            res.prob_ms[s_i].resize(size_t(fx.B - 1));
            items[s_i].slot = s_i;
            items[s_i].taps = (s_i % 2 == 0) ? d_taps_step.as<float>() : nullptr;
            items[s_i].n_new = (s_i % 2 == 0) ? 2 : 0;
            items[s_i].pos0 = (s_i == 2) ? 12 : (n_ctx + n_new);
            items[s_i].anchor = 7 + s_i;
            items[s_i].drafts = res.tok_ms[s_i].data();
            items[s_i].probs = res.prob_ms[s_i].data();
        }
        if (!d.draft_slots(items, 4, fx.B - 1, err) || !d.draft_slots(items, 4, fx.B - 1, err)) {
            std::printf("FAIL %s draft_slots: %s\n", tag, err.c_str());
            return false;
        }
        return true;
    };

    // 1) Baseline Q8_0 (ALL PR4 flags OFF)
    md::df2_a10_set_override(0);
    md::df2_q8_v2_set_override(0);
    md::df2_conv_vec_set_override(0);
    md::df2_kv_fp16_set_override(0);
    RunResult base_q8{};
    {
        p::DFlash2Drafter d;
        std::string err;
        if (!load_drafter(d, p::DFlash2Drafter::WeightQuant::kQ8_0, err) ||
            !run_full_flow(d, base_q8, "base_q8")) {
            std::printf("FAIL base_q8 setup: %s\n", err.c_str());
            return 1;
        }
        if (md::df2_a10_scratch_allocated_bytes() != 0) {
            std::printf("FAIL base_q8: scratch bytes=%zu != 0\n", md::df2_a10_scratch_allocated_bytes());
            ++bad;
        }
        // Toggle DF2_CONV_VEC=1 mid-lifetime on the SAME drafter (tests RuntimeModeKey graph invalidation!)
        md::df2_conv_vec_set_override(1);
        d.reset();
        for (int s_i = 1; s_i < 4; ++s_i) d.reset_slot(s_i);
        RunResult cvec_same{};
        if (!run_full_flow(d, cvec_same, "q8_conv_vec_hot_toggle")) return 1;
        bad += compare_cos_rmse(cvec_same.fn_solo, base_q8.fn_solo, 0.9999, 5e-3, "q8_conv_vec_fn_solo");
        bad += compare_rel(cvec_same.prob_solo, base_q8.prob_solo, 5e-3f, "q8_conv_vec_prob_solo");
        for (int s_i = 0; s_i < 4; ++s_i) {
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "q8_conv_vec_prob_ms_s%d", s_i);
            bad += compare_rel(cvec_same.prob_ms[s_i], base_q8.prob_ms[s_i], 5e-3f, lbl);
        }
    }

    // 1b) BF16 exact FP16-KV parity (no Q8_0 activation rint() noise -> strict rmse < 1e-3, cos >= 0.99999!)
    RunResult bf16_base{};
    {
        md::df2_conv_vec_set_override(0);
        md::df2_kv_fp16_set_override(0);
        p::DFlash2Drafter db0;
        std::string err;
        if (!load_drafter(db0, p::DFlash2Drafter::WeightQuant::kBF16, err) ||
            !run_full_flow(db0, bf16_base, "bf16_base")) {
            std::printf("FAIL bf16_base: %s\n", err.c_str());
            return 1;
        }
        md::df2_conv_vec_set_override(1);
        md::df2_kv_fp16_set_override(1);
        p::DFlash2Drafter db1;
        RunResult bf16_kv16{};
        if (!load_drafter(db1, p::DFlash2Drafter::WeightQuant::kBF16, err) ||
            !run_full_flow(db1, bf16_kv16, "bf16_kv_fp16")) {
            std::printf("FAIL bf16_kv_fp16: %s\n", err.c_str());
            return 1;
        }
        bad += compare_cos_rmse(bf16_kv16.fn_solo, bf16_base.fn_solo, 0.99999, 1e-3, "kv_fp16_bf16_fn_solo");
        bad += compare_rel(bf16_kv16.prob_solo, bf16_base.prob_solo, 2e-3f, "kv_fp16_bf16_prob_solo");
        bad += compare_rel(bf16_kv16.prob_chain, bf16_base.prob_chain, 2e-3f, "kv_fp16_bf16_prob_chain");
        for (int s_i = 0; s_i < 4; ++s_i) {
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "kv_fp16_bf16_prob_ms_s%d", s_i);
            bad += compare_rel(bf16_kv16.prob_ms[s_i], bf16_base.prob_ms[s_i], 2e-3f, lbl);
        }
    }

    // 2) STRATA_POLY_DF2_KV_FP16=1 + STRATA_METAL_DF2_CONV_VEC=1 on Q8_0 (runs on BOTH M4 and Apple10!)
    md::df2_kv_fp16_set_override(1);
    md::df2_conv_vec_set_override(1);
    {
        p::DFlash2Drafter d;
        std::string err;
        RunResult kv16_q8{};
        if (!load_drafter(d, p::DFlash2Drafter::WeightQuant::kQ8_0, err) ||
            !run_full_flow(d, kv16_q8, "kv_fp16_q8")) {
            std::printf("FAIL kv_fp16_q8: %s\n", err.c_str());
            return 1;
        }
        const uint64_t expected_slot_saving =
            uint64_t(fx.L) * 2ULL * uint64_t(p::DFlash2Drafter::kRing) * uint64_t(fx.NKV) * uint64_t(fx.HD) * 2ULL;
        if (base_q8.vram_1slot - kv16_q8.vram_1slot != expected_slot_saving) {
            std::printf("FAIL kv_fp16 vram_1slot saving: got=%llu expected=%llu\n",
                        (unsigned long long)(base_q8.vram_1slot - kv16_q8.vram_1slot),
                        (unsigned long long)expected_slot_saving);
            ++bad;
        }
        if (base_q8.vram_4slots - kv16_q8.vram_4slots != 4ULL * expected_slot_saving) {
            std::printf("FAIL kv_fp16 vram_4slots saving: got=%llu expected=%llu\n",
                        (unsigned long long)(base_q8.vram_4slots - kv16_q8.vram_4slots),
                        (unsigned long long)(4ULL * expected_slot_saving));
            ++bad;
        }
        bad += compare_cos_rmse(kv16_q8.fn_solo, base_q8.fn_solo, 0.999, 2e-2, "kv_fp16_q8_fn_solo");
        bad += compare_rel(kv16_q8.prob_solo, base_q8.prob_solo, 6e-2f, "kv_fp16_q8_prob_solo");
        bad += compare_rel(kv16_q8.prob_chain, base_q8.prob_chain, 6e-2f, "kv_fp16_q8_prob_chain");
        for (int s_i = 0; s_i < 4; ++s_i) {
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "kv_fp16_q8_prob_ms_s%d", s_i);
            bad += compare_rel(kv16_q8.prob_ms[s_i], base_q8.prob_ms[s_i], 6e-2f, lbl);
        }
    }

    // 3) Q4_0 regression check (baseline vs DF2_CONV_VEC=1 + DF2_KV_FP16=1)
    {
        md::df2_conv_vec_set_override(0);
        md::df2_kv_fp16_set_override(0);
        p::DFlash2Drafter d0;
        std::string err;
        RunResult q4_base{};
        if (!load_drafter(d0, p::DFlash2Drafter::WeightQuant::kQ4_0, err) ||
            !run_full_flow(d0, q4_base, "q4_base")) {
            std::printf("FAIL q4_base: %s\n", err.c_str());
            return 1;
        }
        md::df2_conv_vec_set_override(1);
        md::df2_kv_fp16_set_override(1);
        p::DFlash2Drafter d1;
        RunResult q4_opt{};
        if (!load_drafter(d1, p::DFlash2Drafter::WeightQuant::kQ4_0, err) ||
            !run_full_flow(d1, q4_opt, "q4_conv_vec_kv16")) {
            std::printf("FAIL q4_conv_vec_kv16: %s\n", err.c_str());
            return 1;
        }
        bad += compare_cos_rmse(q4_opt.fn_solo, q4_base.fn_solo, 0.999, 2e-2, "q4_opt_fn_solo");
        bad += compare_rel(q4_opt.prob_solo, q4_base.prob_solo, 6e-2f, "q4_opt_prob_solo");
    }

    // 4) Apple10 live E2E with DF2_A10=1 + DF2_Q8_V2=1 + DF2_CONV_VEC=1 (both KV_FP16=0 and KV_FP16=1)
    if (is_a10) {
        md::df2_a10_set_override(1);
        md::df2_splitk_set_override(1);
        md::df2_q8_v2_set_override(1);
        md::df2_conv_vec_set_override(1);
        for (int kv16 = 0; kv16 < 2; ++kv16) {
            md::df2_kv_fp16_set_override(kv16);
            p::DFlash2Drafter da10;
            std::string err;
            RunResult a10_res{};
            const char* tag = kv16 ? "apple10_q8_kv16" : "apple10_q8_kv32";
            if (!load_drafter(da10, p::DFlash2Drafter::WeightQuant::kQ8_0, err) ||
                !run_full_flow(da10, a10_res, tag)) {
                std::printf("FAIL %s: %s\n", tag, err.c_str());
                return 1;
            }
            // DF2_A10=1 uses FP16 activations (higher precision than base_q8's INT8 activations),
            // so verify both tight fidelity against the unquantized BF16 reference AND parity vs base_q8.
            const double min_cos = 0.999;
            const double max_rmse = 2e-2;
            const float prob_tol = 1e-1f;
            bad += compare_cos_rmse(a10_res.fn_solo, bf16_base.fn_solo, 0.9995, 2.5e-2,
                                    kv16 ? "apple10_q8_kv16_vs_bf16_fn_solo" : "apple10_q8_kv32_vs_bf16_fn_solo");
            bad += compare_cos_rmse(a10_res.fn_solo, base_q8.fn_solo, min_cos, max_rmse,
                                    kv16 ? "apple10_q8_kv16_fn_solo" : "apple10_q8_kv32_fn_solo");
            bad += compare_rel(a10_res.prob_solo, base_q8.prob_solo, prob_tol,
                               kv16 ? "apple10_q8_kv16_prob_solo" : "apple10_q8_kv32_prob_solo");
            for (int s_i = 0; s_i < 4; ++s_i) {
                char lbl[64];
                std::snprintf(lbl, sizeof lbl, "%s_prob_ms_s%d", tag, s_i);
                bad += compare_rel(a10_res.prob_ms[s_i], base_q8.prob_ms[s_i], prob_tol, lbl);
            }
            if (!md::df2_a10_tile_arrive_all_zero()) {
                std::printf("FAIL %s: tile_arrive counters not reset to 0\n", tag);
                ++bad;
            }
        }
    }

    std::printf("synthetic_drafter_e2e (KV_FP16 + CONV_VEC + Q4_0 + multi-slot): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_apple10_gemms(g::Stream s, std::mt19937& rng, bool is_a10) {
    if (!is_a10) {
        std::printf("apple10_gemms: SKIP live Metal 4 COOP_K4 GEMM on non-Apple10 (policy/zero-VRAM verified)\n");
        return 0;
    }
    int bad = 0;
    ResetOverrides guard;
    md::df2_a10_set_override(1);
    md::df2_splitk_set_override(1);
    md::df2_q8_v2_set_override(1);

    if (!md::df2_a10_compile_all_pipelines() || !md::df2_a10_v2_compile_all_pipelines()) {
        std::printf("FAIL apple10_gemms: Metal 4 pipeline compilation failed\n");
        return 1;
    }

    std::uniform_int_distribution<int> cdist(-127, 127);
    std::uniform_real_distribution<float> sdist(0.002f, 0.015f);

    auto run_shape = [&](int n_in, const std::vector<int>& n_outs_vec, const std::vector<int>& ncols_list,
                         int splitk_ov, const char* tag) {
        md::df2_splitk_set_override(splitk_ov);
        const int n_mats = int(n_outs_vec.size());
        const int nb = n_in >> 5;
        int n_outs[3]{};
        std::vector<std::unique_ptr<Buffer>> d_wq, d_wd;
        const void* wq_ptrs[3]{};
        const void* wd_ptrs[3]{};
        for (int j = 0; j < n_mats; ++j) {
            n_outs[j] = n_outs_vec[size_t(j)];
            std::vector<int8_t> hq(size_t(n_outs[j]) * size_t(n_in));
            std::vector<uint16_t> hd(size_t(n_outs[j]) * size_t(nb));
            for (auto& c : hq) c = int8_t(cdist(rng));
            for (auto& d : hd) d = ggml_fp32_to_fp16(sdist(rng));
            d_wq.push_back(std::make_unique<Buffer>(hq.size()));
            d_wq.back()->put(hq.data(), hq.size());
            d_wd.push_back(std::make_unique<Buffer>(hd.size() * 2u));
            d_wd.back()->put(hd.data(), hd.size() * 2u);
            wq_ptrs[j] = d_wq.back()->ptr;
            wd_ptrs[j] = d_wd.back()->ptr;
        }

        for (int ncols : ncols_list) {
            auto h_x = rand_vec(size_t(ncols) * size_t(n_in), rng, -1.0f, 1.0f);
            Buffer d_x(h_x);
            Buffer d_xh(size_t(ncols) * size_t(n_in) * sizeof(uint16_t));
            Buffer d_xq(size_t(ncols) * size_t(n_in));
            Buffer d_xd(size_t(ncols) * size_t(nb) * sizeof(float));
            md::df2_f32_to_half_raw(d_x.as<float>(), d_xh.ptr, int64_t(ncols) * n_in, s);
            md::df2_baseline_quant_rows(d_x.as<float>(), n_in, d_xq.ptr, d_xd.as<float>(), ncols, s);

            std::vector<std::unique_ptr<Buffer>> d_y_ref, d_y_got;
            float* yref_p[3]{};
            float* ygot_p[3]{};
            for (int j = 0; j < n_mats; ++j) {
                const size_t bytes = size_t(ncols) * size_t(n_outs[j]) * sizeof(float);
                d_y_ref.push_back(std::make_unique<Buffer>(bytes));
                d_y_got.push_back(std::make_unique<Buffer>(bytes));
                ck(g::memset_device(d_y_got.back()->ptr, 0xFF, bytes));
                yref_p[j] = d_y_ref.back()->as<float>();
                ygot_p[j] = d_y_got.back()->as<float>();
            }
            md::df2_baseline_gemm_q8(wq_ptrs, wd_ptrs, d_xq.ptr, d_xd.as<float>(),
                                     yref_p, n_outs, n_mats, n_in, ncols,
                                     ncols > 8 ? "df2_gemm_q8_ctx_mma" : "df2_gemm_q8_2", s);
            bool ok = false;
            if (ncols <= 16) {
                ok = md::df2_a10_gemm_q8(wq_ptrs, wd_ptrs, d_xh.ptr, ygot_p, n_outs, n_mats, n_in, ncols, s);
            } else {
                ok = md::df2_a10_v2_gemm_q8(wq_ptrs, wd_ptrs, d_xh.ptr, ygot_p, n_outs, n_mats, n_in, ncols, 1, s);
            }
            ck(g::stream_synchronize(s));
            if (!ok) {
                std::printf("FAIL apple10_gemms %s launch ncols=%d\n", tag, ncols);
                ++bad;
                continue;
            }
            for (int j = 0; j < n_mats; ++j) {
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "a10_%s(M=%d,mat=%d)", tag, ncols, j);
                bad += compare_rel(d_y_got[j]->read<float>(size_t(ncols) * size_t(n_outs[j])),
                                   d_y_ref[j]->read<float>(size_t(ncols) * size_t(n_outs[j])), 2e-2f, lbl);
            }
            if (!md::df2_a10_tile_arrive_all_zero()) {
                std::printf("FAIL apple10_gemms %s ncols=%d: tile_arrive non-zero\n", tag, ncols);
                ++bad;
            }
        }
    };

    // Cover all auto-selected v1 + v2 shapes + Split-K rollback + non-TN-multiple tail masking
    run_shape(2048, {512, 1024, 256},  {4, 8, 16, 17, 24, 32}, 1, "std_2k_sk");         // 16_k8_sk + pad_m32_16_k8_sk
    run_shape(8192, {512, 1024, 256},  {4, 8, 16},             1, "k8192_sk4");         // 16_k4_sk (sk=4)
    run_shape(2048, {4096, 4096, 2048},{4, 8, 16, 24, 32},     1, "rows10240_tn32");    // 32_k4 + pad_m32_32_k4 (TN=32 hoisted)
    run_shape(2048, {512, 256},        {8, 24, 32},            1, "rows768_pad_gz2");   // 16_k8_sk + pad_16_k8_sk (gz=2)
    run_shape(2048, {512, 1024, 256},  {8, 16},                0, "sk0_16k8");          // splitk=0 -> 16_k8
    run_shape(2048, {2048, 2048},      {8, 16},                0, "sk0_16k4");          // splitk=0 -> 16_k4 (total_rows=4096)
    run_shape(192,  {512, 256},        {8},                    0, "sk0_16k2");          // splitk=0 -> 16_k2 (n_in%128!=0)
    run_shape(2048, {515, 259},        {8, 24},                1, "tail_mask_tn16");    // non-16-multiple tail masking
    run_shape(2048, {5123, 5125},      {8, 24},                1, "tail_mask_tn32");    // non-32-multiple TN=32 tail masking

    // Explicitly exercise df2_a10_q8_16_k2_sk (sk=2 & sk=4) + multi-stream concurrent Split-K isolation
    md::df2_splitk_set_override(1);
    {
        const int n_in = 1024, nb = n_in >> 5, ncols = 8;
        const int n_outs[2] = {512, 256};
        std::vector<std::unique_ptr<Buffer>> d_wq, d_wd;
        const void* wq_p[2]{};
        const void* wd_p[2]{};
        for (int j = 0; j < 2; ++j) {
            std::vector<int8_t> hq(size_t(n_outs[j]) * size_t(n_in));
            std::vector<uint16_t> hd(size_t(n_outs[j]) * size_t(nb));
            for (auto& c : hq) c = int8_t(cdist(rng));
            for (auto& d : hd) d = ggml_fp32_to_fp16(sdist(rng));
            d_wq.push_back(std::make_unique<Buffer>(hq.size()));
            d_wq.back()->put(hq.data(), hq.size());
            d_wd.push_back(std::make_unique<Buffer>(hd.size() * 2u));
            d_wd.back()->put(hd.data(), hd.size() * 2u);
            wq_p[j] = d_wq.back()->ptr;
            wd_p[j] = d_wd.back()->ptr;
        }
        auto h_x1 = rand_vec(size_t(ncols) * size_t(n_in), rng, -1.0f, 1.0f);
        auto h_x2 = rand_vec(size_t(24) * size_t(n_in), rng, -1.0f, 1.0f);
        Buffer d_x1(h_x1), d_x2(h_x2);
        Buffer d_xh1(size_t(ncols) * size_t(n_in) * 2u), d_xq1(size_t(ncols) * size_t(n_in)), d_xd1(size_t(ncols) * size_t(nb) * 4u);
        Buffer d_xh2(size_t(24) * size_t(n_in) * 2u), d_xq2(size_t(24) * size_t(n_in)), d_xd2(size_t(24) * size_t(nb) * 4u);
        md::df2_f32_to_half_raw(d_x1.as<float>(), d_xh1.ptr, int64_t(ncols) * n_in, s);
        md::df2_baseline_quant_rows(d_x1.as<float>(), n_in, d_xq1.ptr, d_xd1.as<float>(), ncols, s);
        md::df2_f32_to_half_raw(d_x2.as<float>(), d_xh2.ptr, int64_t(24) * n_in, s);
        md::df2_baseline_quant_rows(d_x2.as<float>(), n_in, d_xq2.ptr, d_xd2.as<float>(), 24, s);
        Buffer d_yr10(size_t(ncols) * size_t(n_outs[0]) * 4u), d_yr11(size_t(ncols) * size_t(n_outs[1]) * 4u);
        Buffer d_yg10(size_t(ncols) * size_t(n_outs[0]) * 4u), d_yg11(size_t(ncols) * size_t(n_outs[1]) * 4u);
        Buffer d_yr20(size_t(24) * size_t(n_outs[0]) * 4u), d_yr21(size_t(24) * size_t(n_outs[1]) * 4u);
        Buffer d_yg20(size_t(24) * size_t(n_outs[0]) * 4u), d_yg21(size_t(24) * size_t(n_outs[1]) * 4u);
        float* yr1[2] = {d_yr10.as<float>(), d_yr11.as<float>()};
        float* yg1[2] = {d_yg10.as<float>(), d_yg11.as<float>()};
        float* yr2[2] = {d_yr20.as<float>(), d_yr21.as<float>()};
        float* yg2[2] = {d_yg20.as<float>(), d_yg21.as<float>()};
        md::df2_baseline_gemm_q8(wq_p, wd_p, d_xq1.ptr, d_xd1.as<float>(), yr1, n_outs, 2, n_in, ncols, "df2_gemm_q8_2", s);
        md::df2_baseline_gemm_q8(wq_p, wd_p, d_xq2.ptr, d_xd2.as<float>(), yr2, n_outs, 2, n_in, 24, "df2_gemm_q8_ctx_mma", s);
        ck(g::stream_synchronize(s));

        g::Stream s1 = nullptr, s2 = nullptr;
        ck(g::stream_create(&s1));
        ck(g::stream_create(&s2));
        // Concurrent Split-K dispatches across two distinct streams (exercises per-stream Df2A10Scratch isolation!)
        const bool ok1 = md::df2_a10_gemm_q8_cfg_sk(wq_p, wd_p, d_xh1.ptr, yg1, n_outs, 2, n_in, ncols, 16, 2, 4, s1);
        const bool ok2 = md::df2_a10_v2_gemm_q8(wq_p, wd_p, d_xh2.ptr, yg2, n_outs, 2, n_in, 24, 1, s2);
        ck(g::stream_synchronize(s1));
        ck(g::stream_synchronize(s2));
        ck(g::stream_destroy(s1));
        ck(g::stream_destroy(s2));
        if (!ok1 || !ok2) {
            std::printf("FAIL apple10_gemms multi-stream concurrent Split-K ok1=%d ok2=%d\n", int(ok1), int(ok2));
            ++bad;
        } else {
            bad += compare_rel(d_yg10.read<float>(size_t(ncols) * size_t(n_outs[0])),
                               d_yr10.read<float>(size_t(ncols) * size_t(n_outs[0])), 2e-2f, "a10_ms_s1_k2sk4_m0");
            bad += compare_rel(d_yg11.read<float>(size_t(ncols) * size_t(n_outs[1])),
                               d_yr11.read<float>(size_t(ncols) * size_t(n_outs[1])), 2e-2f, "a10_ms_s1_k2sk4_m1");
            bad += compare_rel(d_yg20.read<float>(size_t(24) * size_t(n_outs[0])),
                               d_yr20.read<float>(size_t(24) * size_t(n_outs[0])), 2e-2f, "a10_ms_s2_v2_m0");
            bad += compare_rel(d_yg21.read<float>(size_t(24) * size_t(n_outs[1])),
                               d_yr21.read<float>(size_t(24) * size_t(n_outs[1])), 2e-2f, "a10_ms_s2_v2_m1");
        }
        if (!md::df2_a10_tile_arrive_all_zero()) {
            std::printf("FAIL apple10_gemms multi-stream: tile_arrive non-zero\n");
            ++bad;
        }
    }

    std::printf("apple10_gemms (all 10 pipelines + tail mask + multi-stream): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_df2_gemm_q8_mma32_and_policy(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    auto check_pick = [&](const md::MetalHwTopo& topo, uint64_t ram_bytes, int env, bool autotune, bool optimize,
                          int ncols, int n_in, int total_rows, bool all_mult8,
                          const char* exp_name, uint32_t exp_rptg, uint32_t exp_threads, const char* tag) {
        uint32_t rptg = 0, threads = 0;
        const char* got = md::df2_gemm_q8_kernel_name(topo, ram_bytes, env, autotune, optimize,
                                                      ncols, n_in, total_rows, all_mult8, &rptg, &threads);
        if (std::strcmp(got, exp_name) != 0 || rptg != exp_rptg || threads != exp_threads) {
            std::printf("FAIL df2_q8_policy [%s]: got=%s(rptg=%u,thr=%u) expected=%s(rptg=%u,thr=%u)\n",
                        tag, got, rptg, threads, exp_name, exp_rptg, exp_threads);
            ++bad;
        }
    };

    // 1) Tier policy verification across Apple9 M4, unmeasured Apple9, and Apple10
    constexpr uint64_t k16G = uint64_t(16) << 30;
    constexpr uint64_t k24G = uint64_t(24) << 30;
    constexpr uint64_t k32G = uint64_t(32) << 30;
    constexpr uint64_t k64G = uint64_t(64) << 30;

    md::MetalHwTopo m4{};
    m4.is_apple10 = false;
    m4.gpu_gen = 16;
    m4.gpu_cores = 10;
    m4.host_ram_bytes = k16G;

    // Apple9 M4 default ON (autotune=1) for both 8c (binned Air) and 10c (full base M4):
    // 512..3072 -> mma32, 4096/8192 -> mma64, 256 -> k4
    for (int cores : {8, 10}) {
        md::MetalHwTopo m4_c = m4;
        m4_c.gpu_cores = cores;
        for (int rows : {512, 1024, 2048, 3072})
            check_pick(m4_c, k16G, -1, true, true, 8, 2048, rows, true, "df2_gemm_q8_mma32", 32u, 128u, "m4_mma32");
        for (int rows : {4096, 8192})
            check_pick(m4_c, k16G, -1, true, true, 8, 2048, rows, true, "df2_gemm_q8_mma64", 64u, 128u, "m4_mma64");
        check_pick(m4_c, k16G, -1, true, true, 8, 2048, 256, true, "df2_gemm_q8_k4", 1u, 128u, "m4_256_k4");
    }
    // Upper verified boundary (16c, 24 GiB) -> ON
    md::MetalHwTopo m4_hi = m4;
    m4_hi.gpu_cores = 16;
    m4_hi.host_ram_bytes = k24G;
    check_pick(m4_hi, k24G, -1, true, true, 4, 1024, 2048, true, "df2_gemm_q8_mma32", 32u, 128u, "m4_16c_24g");
    // Rollback switches & guards on Apple9 M4
    check_pick(m4, k16G, -1, false, true, 8, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, "m4_autotune0");
    check_pick(m4, k16G, -1, false, true, 8, 2048, 512, true, "df2_gemm_q8_k4", 1u, 128u, "m4_autotune0_512");
    check_pick(m4, k16G, 0, true, true, 8, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, "m4_env0_2048");
    check_pick(m4, k16G, 0, true, true, 8, 2048, 8192, true, "df2_gemm_q8_2", 2u, 64u, "m4_env0_8192");
    check_pick(m4, k16G, 1, false, true, 8, 2048, 2048, true, "df2_gemm_q8_mma32", 32u, 128u, "m4_env1_override");
    check_pick(m4, k16G, -1, true, false, 8, 2048, 2048, true, "df2_gemm_q8", 4u, 128u, "m4_opt0");
    check_pick(m4, k16G, -1, true, true, 8, 2048, 2048, false, "df2_gemm_q8_2", 2u, 64u, "m4_not_mult8");
    check_pick(m4, k16G, -1, true, true, 3, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, "m4_ncols3");
    check_pick(m4, k16G, -1, true, true, 8, 128, 2048, true, "df2_gemm_q8_2", 2u, 64u, "m4_nin128");

    // Unmeasured Apple9 tiers: default OFF (_2), explicit env=1 -> mma32/mma64
    auto check_unmeasured_a9 = [&](md::MetalHwTopo t, uint64_t ram, const char* tag) {
        check_pick(t, ram, -1, true, true, 8, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, tag);
        check_pick(t, ram, -1, true, true, 8, 2048, 8192, true, "df2_gemm_q8_2", 2u, 64u, tag);
        check_pick(t, ram, 1, true, true, 8, 2048, 2048, true, "df2_gemm_q8_mma32", 32u, 128u, tag);
        check_pick(t, ram, 1, true, true, 8, 2048, 4096, true, "df2_gemm_q8_mma64", 64u, 128u, tag);
    };
    { auto t = m4; t.gpu_gen = 15; t.gpu_cores = 8; check_unmeasured_a9(t, k16G, "a9_gen15_8c"); }
    { auto t = m4; t.gpu_gen = 15; t.gpu_cores = 10; check_unmeasured_a9(t, k16G, "a9_gen15_10c"); }
    { auto t = m4; t.gpu_cores = 7; check_unmeasured_a9(t, k16G, "a9_7c"); }
    { auto t = m4; t.gpu_cores = 20; check_unmeasured_a9(t, k16G, "a9_20c"); }
    { auto t = m4; t.host_ram_bytes = k32G; check_unmeasured_a9(t, k32G, "a9_32g"); }
    { auto t = m4; t.host_ram_bytes = 0; check_unmeasured_a9(t, 0, "a9_ram0"); }

    // Apple10: byte-identical to origin/main (2048/4096 -> _2, 8192 -> mma64, never mma32)
    md::MetalHwTopo a10{};
    a10.is_apple10 = true;
    a10.gpu_gen = 17;
    a10.gpu_cores = 20;
    a10.host_ram_bytes = k64G;
    check_pick(a10, k64G, -1, true, true, 8, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, "a10_2048");
    check_pick(a10, k64G, -1, true, true, 8, 2048, 4096, true, "df2_gemm_q8_2", 2u, 64u, "a10_4096");
    check_pick(a10, k64G, -1, true, true, 8, 2048, 8192, true, "df2_gemm_q8_mma64", 64u, 128u, "a10_8192");
    check_pick(a10, k64G, 1, true, true, 8, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, "a10_env1_no_mma32");
    check_pick(a10, k64G, -1, false, true, 8, 2048, 8192, true, "df2_gemm_q8_2", 2u, 64u, "a10_autotune0");
    check_pick(a10, k64G, 0, true, true, 8, 2048, 8192, true, "df2_gemm_q8_2", 2u, 64u, "a10_env0");

    // 2) Live GPU numerical parity: df2_gemm_q8_mma32 vs df2_gemm_q8_2 (runs on both Apple9 and Apple10!)
    std::uniform_int_distribution<int> cdist(-127, 127);
    std::uniform_real_distribution<float> sdist(0.002f, 0.015f);
    struct Shape { std::vector<int> n_outs; const char* tag; };
    const Shape shapes[] = {
        {{512},             "512_1m"},
        {{256, 256},        "512_2m"},
        {{512, 512},        "1024_2m"},
        {{1024, 512, 512},  "2048_3m"},
        {{1024, 1024, 1024},"3072_3m"},
        {{256, 264},        "520_tail2m"},
        {{1024, 512, 520},  "2056_tail3m"},
    };
    constexpr int kGuardFloats = 16;
    constexpr float kGuardVal = -98765.25f;

    for (int n_in : {1024, 2048}) {
        const int nb = n_in >> 5;
        for (const auto& sh : shapes) {
            const int n_mats = int(sh.n_outs.size());
            int n_outs[3]{};
            std::vector<std::unique_ptr<Buffer>> d_wq, d_wd;
            const void* wq_p[3]{};
            const void* wd_p[3]{};
            for (int j = 0; j < n_mats; ++j) {
                n_outs[j] = sh.n_outs[size_t(j)];
                std::vector<int8_t> hq(size_t(n_outs[j]) * size_t(n_in));
                std::vector<uint16_t> hd(size_t(n_outs[j]) * size_t(nb));
                for (auto& c : hq) c = int8_t(cdist(rng));
                for (auto& d : hd) d = ggml_fp32_to_fp16(sdist(rng));
                d_wq.push_back(std::make_unique<Buffer>(hq.size()));
                d_wq.back()->put(hq.data(), hq.size());
                d_wd.push_back(std::make_unique<Buffer>(hd.size() * 2u));
                d_wd.back()->put(hd.data(), hd.size() * 2u);
                wq_p[j] = d_wq.back()->ptr;
                wd_p[j] = d_wd.back()->ptr;
            }
            for (int ncols : {4, 6, 8}) {
                auto h_x = rand_vec(size_t(ncols) * size_t(n_in), rng, -1.0f, 1.0f);
                Buffer d_x(h_x);
                Buffer d_xq(size_t(ncols) * size_t(n_in));
                Buffer d_xd(size_t(ncols) * size_t(nb) * sizeof(float));
                md::df2_baseline_quant_rows(d_x.as<float>(), n_in, d_xq.ptr, d_xd.as<float>(), ncols, s);

                std::vector<std::unique_ptr<Buffer>> d_yref, d_ygot;
                float* yref_p[3]{};
                float* ygot_p[3]{};
                for (int j = 0; j < n_mats; ++j) {
                    const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                    std::vector<float> init(n_el + kGuardFloats, NAN);
                    for (int g_i = 0; g_i < kGuardFloats; ++g_i) init[n_el + size_t(g_i)] = kGuardVal;
                    d_yref.push_back(std::make_unique<Buffer>(n_el * sizeof(float)));
                    d_ygot.push_back(std::make_unique<Buffer>(init.size() * sizeof(float)));
                    d_ygot.back()->put(init.data(), init.size() * sizeof(float));
                    yref_p[j] = d_yref.back()->as<float>();
                    ygot_p[j] = d_ygot.back()->as<float>();
                }
                md::df2_baseline_gemm_q8(wq_p, wd_p, d_xq.ptr, d_xd.as<float>(),
                                         yref_p, n_outs, n_mats, n_in, ncols, "df2_gemm_q8_2", s);
                md::df2_baseline_gemm_q8(wq_p, wd_p, d_xq.ptr, d_xd.as<float>(),
                                         ygot_p, n_outs, n_mats, n_in, ncols, "df2_gemm_q8_mma32", s);
                ck(g::stream_synchronize(s));
                for (int j = 0; j < n_mats; ++j) {
                    const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                    auto got_full = d_ygot[j]->read<float>(n_el + kGuardFloats);
                    int oob = 0;
                    for (int g_i = 0; g_i < kGuardFloats; ++g_i)
                        if (got_full[n_el + size_t(g_i)] != kGuardVal) ++oob;
                    if (oob) {
                        std::printf("FAIL mma32_%s(K=%d,M=%d,mat=%d): %d OOB guard writes\n",
                                    sh.tag, n_in, ncols, j, oob);
                        bad += oob;
                    }
                    std::vector<float> got(got_full.begin(), got_full.begin() + ptrdiff_t(n_el));
                    char lbl[96];
                    std::snprintf(lbl, sizeof lbl, "mma32_%s(K=%d,M=%d,mat=%d)", sh.tag, n_in, ncols, j);
                    bad += compare_rel(got, d_yref[j]->read<float>(n_el), 1e-4f, lbl);
                }
            }
        }
    }

    std::printf("df2_gemm_q8_mma32_and_policy: %s\n", bad ? "FAIL" : "OK");
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);
    const bool is_a10 = md::df2_is_apple10();
    std::mt19937 rng(0xDF2A10u);

    int bad = 0;
    bad += test_policy_and_zero_vram(is_a10);
    bad += test_df2_gemm_q8_mma32_and_policy(s, rng);
    bad += test_fp16_producers_parity(s, rng);
    bad += test_conv_vec_parity(s, rng);
    bad += test_synthetic_drafter_e2e(rng, is_a10);
    bad += test_apple10_gemms(s, rng, is_a10);

    ck(g::stream_destroy(s));
    std::printf("poly_df2_a10_parity: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
