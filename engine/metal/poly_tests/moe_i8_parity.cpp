// metal/poly_tests/moe_i8_parity.cpp - Parity tests for Wave 3B Batched Multi-Expert INT8 MoE (moe_i8.*):
//  1) Default OFF / generational guard checks (Apple10-only unless STRATA_METAL_MOE_I8_FORCE=1).
//  2) poly_gather_i8_row across cols={2048 (<=4096), 6144 (<=8192), 10240 (>8192 2-pass)} with OOB/negative
//     token IDs, repeated token IDs, zero rows, and NaN/+Inf/-Inf clamping vs CPU reference.
//  3) poly_swiglu_clamp_i8_{row,k256} vs Metal swiglu_clamp_rows + CPU reference for limit=0 (unclamped),
//     limit=INF (unclamped), and limit=7.0f (clamped), including ff=512 and ff=4608 (2-pass), plus NaN/Inf.
//  4) All 9 community quant types (Q4_K, Q5_K, Q6_K, Q8_0, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S) on gu (N=1024, K=2048) and
//     down (N=2048, K=512, both row & k256, fused SwiGLU & src_f16 fallback), with cosine >= 0.999 and tight rel_l2.
//  5) Variable bounds (len=0 empty expert, len=17 tail, len=128, len=311, len=512) and multi-chunk m_sub=24
//     (16 + 8 experts with non-zero bounds[e0]).
//  6) All 3 weight addressing modes: d_at byte offsets, uniform w_stride, and d_ptrs/h_ptrs heterogeneous
//     pointers across two separate Metal device allocations.
//  7) GuOnly mode gating and dq_store() 64 MiB overflow graceful fallback.
#include "test_utils.hpp"
#include "mmq.hpp"
#include "../src/poly/moe_i8.hpp"
#include "../src/poly/quantized.hpp"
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
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace k = strata::kernels;
namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::vector<float> rand_values(size_t n, float scale, uint64_t seed) {
    std::vector<float> v(n);
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        const float u0 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        const float u1 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        v[i] = scale * (u0 + u1 - 1.0f);
    }
    return v;
}

struct QuantExperts {
    int type = 0;
    int m_exp = 0;
    int nr = 0;
    int nc = 0;
    size_t exp_bytes = 0;
    std::vector<uint8_t> packed;  // [m_exp, exp_bytes]
    std::vector<float> dwf;       // [m_exp, nr, nc]
};

QuantExperts make_quant_experts(int type, int m_exp, int nr, int nc, float scale, uint64_t seed) {
    const auto gt = ggml_type(type);
    ggml_quantize_init(gt);
    const size_t exp_b = k::native_mmvq_weight_bytes(type, nc, nr);
    const size_t exp_elts = size_t(nr) * size_t(nc);
    QuantExperts qe{type, m_exp, nr, nc, exp_b, std::vector<uint8_t>(size_t(m_exp) * exp_b),
                    std::vector<float>(size_t(m_exp) * exp_elts)};
    std::vector<float> imp(size_t(nc), 1.0f);
    for (int e = 0; e < m_exp; ++e) {
        auto wf = rand_values(exp_elts, scale, seed + uint64_t(e) * 1315423911ULL);
        uint8_t* dst_p = qe.packed.data() + size_t(e) * exp_b;
        float* dst_f = qe.dwf.data() + size_t(e) * exp_elts;
        ggml_quantize_chunk(gt, wf.data(), dst_p, 0, nr, nc, imp.data());
        ggml_get_type_traits(gt)->to_float(dst_p, dst_f, int64_t(exp_elts));
    }
    return qe;
}

int check_accuracy(const std::vector<float>& got, const std::vector<float>& ref, const char* label,
                   double min_cos = 0.999, double max_rel_l2 = 0.020) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    size_t non_finite = 0;
    double dot = 0.0, ng = 0.0, nr = 0.0, nd = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++non_finite;
            continue;
        }
        const double gv = double(got[i]);
        const double rv = double(ref[i]);
        const double d = gv - rv;
        dot += gv * rv;
        ng += gv * gv;
        nr += rv * rv;
        nd += d * d;
        max_abs = std::max(max_abs, std::abs(d));
    }
    const double cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 1.0;
    const double rel_l2 = (nr > 0.0) ? std::sqrt(nd / nr) : std::sqrt(nd);
    const bool ok = (non_finite == 0) && (cos_sim >= min_cos) && (rel_l2 <= max_rel_l2);
    std::printf("%s %s: non_finite=%zu cos=%.6f rel_l2=%.3f%% max_abs=%.4g\n",
                ok ? "PASS" : "FAIL", label, non_finite, cos_sim, rel_l2 * 100.0, max_abs);
    return ok ? 0 : 1;
}

float cpu_swiglu_clamp(float g, float u, float limit) {
    if (limit > 0.0f && std::isfinite(limit)) {
        g = std::min(g, limit);
        u = std::clamp(u, -limit, limit);
    }
    const float res = (g / (1.0f + std::exp(-g))) * u;
    return std::isfinite(res) ? res : 0.0f;
}

// CPU reference for batched multi-expert GEMM (optional expert remapping via exp_idx[e]).
std::vector<float> cpu_moe_gemm_ref(const QuantExperts& qe, const std::vector<float>& x_rows,
                                    const std::vector<int32_t>& bounds, int ld,
                                    const std::vector<int>* exp_idx = nullptr) {
    const int m_sub = int(bounds.size()) - 1;
    const int sub_rows = bounds.back();
    const size_t exp_elts = size_t(qe.nr) * size_t(qe.nc);
    std::vector<float> ref(size_t(sub_rows) * size_t(ld), 0.0f);
    for (int e = 0; e < m_sub; ++e) {
        const int b0 = bounds[size_t(e)];
        const int b1 = bounds[size_t(e + 1)];
        const int we = exp_idx ? (*exp_idx)[size_t(e)] : e;
        const float* w_e = qe.dwf.data() + size_t(we) * exp_elts;
        for (int r = b0; r < b1; ++r) {
            const float* xr = x_rows.data() + size_t(r) * size_t(qe.nc);
            float* yr = ref.data() + size_t(r) * size_t(ld);
            for (int o = 0; o < qe.nr; ++o) {
                const float* wo = w_e + size_t(o) * size_t(qe.nc);
                double sum = 0.0;
                for (int i = 0; i < qe.nc; ++i) sum += double(wo[i]) * double(xr[i]);
                yr[o] = float(sum);
            }
        }
    }
    return ref;
}

int test_gather_i8_row(g::Stream s) {
    int bad = 0;
    const std::vector<int> col_tiers = {2048, 6144, 10240};  // <=4096 (16/th), <=8192 (32/th), >8192 (2-pass)
    for (int cols : col_tiers) {
        const int n_tok = 19;
        const std::vector<int32_t> tok_ids = {
            0, 5, 5, 18, -1, 19, 100, 3, 7, 12, 0, -42, 11, 14, 14, 2
        };
        const int sub_rows = int(tok_ids.size());
        auto xf = rand_values(size_t(n_tok) * size_t(cols), 1.5f, 0x1100ULL + uint64_t(cols));
        std::vector<_Float16> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = _Float16(xf[i]);
        // Row 3: all zero; Row 7: NaN/+Inf/-Inf in multiple chunks (>4096 & >8192).
        std::fill(xh.begin() + 3 * size_t(cols), xh.begin() + 4 * size_t(cols), _Float16(0.0f));
        xh[7 * size_t(cols) + 17] = _Float16(std::numeric_limits<float>::quiet_NaN());
        xh[7 * size_t(cols) + 1025] = _Float16(std::numeric_limits<float>::infinity());
        if (cols > 4096) xh[7 * size_t(cols) + 4111] = _Float16(-std::numeric_limits<float>::infinity());
        if (cols > 8192) xh[7 * size_t(cols) + 8209] = _Float16(std::numeric_limits<float>::quiet_NaN());

        Buffer d_src(xh.size() * sizeof(_Float16));
        d_src.put(xh.data(), xh.size() * sizeof(_Float16));
        Buffer d_ids(tok_ids.size() * sizeof(int32_t));
        d_ids.put(tok_ids.data(), tok_ids.size() * sizeof(int32_t));
        Buffer d_i8(size_t(sub_rows) * size_t(cols));
        Buffer d_s(size_t(sub_rows) * sizeof(float));
        // Poison output buffers first to prove OOB/zero rows overwrite with exact zeros.
        std::vector<int8_t> poison_i8(size_t(sub_rows) * size_t(cols), int8_t(77));
        std::vector<float> poison_s(size_t(sub_rows), 99.0f);
        d_i8.put(poison_i8.data(), poison_i8.size());
        d_s.put(poison_s.data(), poison_s.size() * sizeof(float));

        md::moe_i8_gather_row_for_test(d_src.ptr, d_ids.as<int32_t>(), d_i8.as<int8_t>(), d_s.as<float>(),
                                       cols, sub_rows, n_tok, s);
        ck(g::stream_synchronize(s));

        auto got_i8 = d_i8.read<int8_t>(size_t(sub_rows) * size_t(cols));
        auto got_s = d_s.read<float>(size_t(sub_rows));

        size_t q_err = 0, s_err = 0, oob_err = 0;
        for (int r = 0; r < sub_rows; ++r) {
            const int tid = tok_ids[size_t(r)];
            if (tid < 0 || tid >= n_tok) {
                if (got_s[size_t(r)] != 0.0f) ++oob_err;
                for (int c = 0; c < cols; ++c) {
                    if (got_i8[size_t(r) * size_t(cols) + size_t(c)] != 0) ++oob_err;
                }
                continue;
            }
            float amax = 0.0f;
            for (int c = 0; c < cols; ++c) {
                const float v = float(xh[size_t(tid) * size_t(cols) + size_t(c)]);
                if (std::isfinite(v)) amax = std::max(amax, std::abs(v));
            }
            const float want_s = amax * (1.0f / 127.0f);
            if (!std::isfinite(got_s[size_t(r)]) || std::abs(got_s[size_t(r)] - want_s) > 1e-6f * (1.0f + want_s)) {
                ++s_err;
            }
            const float inv = (amax > 0.0f && std::isfinite(amax)) ? (127.0f / amax) : 0.0f;
            for (int c = 0; c < cols; ++c) {
                const float raw = float(xh[size_t(tid) * size_t(cols) + size_t(c)]);
                const float v = std::isfinite(raw) ? raw : 0.0f;
                const int want_q = int(std::clamp(std::nearbyint(v * inv), -127.0f, 127.0f));
                const int got_q = int(got_i8[size_t(r) * size_t(cols) + size_t(c)]);
                if (std::abs(got_q - want_q) > 1) ++q_err;
            }
        }
        const bool ok = (q_err == 0 && s_err == 0 && oob_err == 0);
        std::printf("%s poly_gather_i8_row cols=%d: q_err=%zu s_err=%zu oob_err=%zu\n",
                    ok ? "PASS" : "FAIL", cols, q_err, s_err, oob_err);
        if (!ok) ++bad;
    }
    return bad;
}

int test_swiglu_clamp_i8(g::Stream s) {
    int bad = 0;
    struct Case { int ff; int rows; float limit; bool k256; const char* tag; };
    const std::vector<Case> cases = {
        {512,  64, 0.0f,                                   false, "row ff=512 limit=0(unclamped)"},
        {512,  64, std::numeric_limits<float>::infinity(), false, "row ff=512 limit=inf(unclamped)"},
        {512,  64, 7.0f,                                   false, "row ff=512 limit=7.0(clamped)"},
        {4608, 16, 7.0f,                                   false, "row ff=4608(2pass) limit=7.0(clamped)"},
        {512,  64, 0.0f,                                   true,  "k256 ff=512 limit=0(unclamped)"},
        {512,  64, std::numeric_limits<float>::infinity(), true,  "k256 ff=512 limit=inf(unclamped)"},
        {512,  64, 7.0f,                                   true,  "k256 ff=512 limit=7.0(clamped)"},
    };
    for (const auto& tc : cases) {
        auto gu = rand_values(size_t(tc.rows) * size_t(2 * tc.ff), 12.0f,
                              0x2200ULL + uint64_t(tc.ff) * 17 + (tc.k256 ? 3 : 0) + (tc.limit > 0 && std::isfinite(tc.limit) ? 7 : 0));
        // Zero row 0 to test amax=0 safety.
        std::fill(gu.begin(), gu.begin() + size_t(2 * tc.ff), 0.0f);

        Buffer d_gu(gu);
        const size_t n_blk = tc.k256 ? size_t(tc.ff / 256) : 1u;
        Buffer d_i8(size_t(tc.rows) * size_t(tc.ff));
        Buffer d_s(size_t(tc.rows) * n_blk * sizeof(float));
        Buffer d_ref_mtl(size_t(tc.rows) * size_t(tc.ff) * sizeof(float));

        md::moe_i8_swiglu_clamp_for_test(d_gu.as<float>(), d_i8.as<int8_t>(), d_s.as<float>(),
                                         tc.ff, tc.rows, tc.limit, tc.k256, s);
        // Compare against Metal swiglu_clamp_rows (which uses +INF for unclamped).
        const float mtl_limit = (tc.limit > 0.0f && std::isfinite(tc.limit))
            ? tc.limit
            : std::numeric_limits<float>::infinity();
        p::swiglu_clamp_rows(d_gu.as<float>(), d_ref_mtl.as<float>(), tc.ff, tc.rows, mtl_limit, s);
        ck(g::stream_synchronize(s));

        auto got_i8 = d_i8.read<int8_t>(size_t(tc.rows) * size_t(tc.ff));
        auto got_s = d_s.read<float>(size_t(tc.rows) * n_blk);
        auto ref_mtl = d_ref_mtl.read<float>(size_t(tc.rows) * size_t(tc.ff));

        std::vector<float> deq_got(size_t(tc.rows) * size_t(tc.ff));
        std::vector<float> ref_cpu(size_t(tc.rows) * size_t(tc.ff));
        size_t zero_err = 0, q_err = 0, s_err = 0;
        for (int r = 0; r < tc.rows; ++r) {
            const float* gr = gu.data() + size_t(r) * size_t(2 * tc.ff);
            const float* ur = gr + size_t(tc.ff);
            for (int c = 0; c < tc.ff; ++c) {
                const size_t idx = size_t(r) * size_t(tc.ff) + size_t(c);
                const size_t s_idx = tc.k256 ? (size_t(r) * n_blk + size_t(c / 256)) : size_t(r);
                deq_got[idx] = float(got_i8[idx]) * got_s[s_idx];
                ref_cpu[idx] = cpu_swiglu_clamp(gr[c], ur[c], tc.limit);
                if (r == 0 && (got_i8[idx] != 0 || got_s[s_idx] != 0.0f)) ++zero_err;
            }
            // Exact int8 + scale match against CPU-quantized ref_cpu (within 1 step for expf ULP).
            const int blk_len = tc.k256 ? 256 : tc.ff;
            for (size_t b = 0; b < n_blk; ++b) {
                const int c0 = int(b) * blk_len;
                float amax = 0.0f;
                for (int j = 0; j < blk_len; ++j)
                    amax = std::max(amax, std::abs(ref_cpu[size_t(r) * size_t(tc.ff) + size_t(c0 + j)]));
                const float want_s = amax * (1.0f / 127.0f);
                const float gs = got_s[size_t(r) * n_blk + b];
                if (!std::isfinite(gs) || std::abs(gs - want_s) > 1e-5f * (1.0f + want_s)) ++s_err;
                const float inv = (amax > 0.0f && std::isfinite(amax)) ? (127.0f / amax) : 0.0f;
                for (int j = 0; j < blk_len; ++j) {
                    const size_t idx = size_t(r) * size_t(tc.ff) + size_t(c0 + j);
                    const int want_q = int(std::clamp(std::nearbyint(ref_cpu[idx] * inv), -127.0f, 127.0f));
                    if (std::abs(int(got_i8[idx]) - want_q) > 1) ++q_err;
                }
            }
        }
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "swiglu_i8 %s vs CPU", tc.tag);
        bad += check_accuracy(deq_got, ref_cpu, lbl, 0.9999, 0.015);
        std::snprintf(lbl, sizeof(lbl), "swiglu_i8 %s vs Metal swiglu_clamp_rows", tc.tag);
        bad += check_accuracy(deq_got, ref_mtl, lbl, 0.9999, 0.015);
        if (zero_err != 0 || q_err != 0 || s_err != 0) {
            std::printf("FAIL swiglu_i8 %s exact-quant: zero_err=%zu q_err=%zu s_err=%zu\n",
                        tc.tag, zero_err, q_err, s_err);
            ++bad;
        } else {
            std::printf("PASS swiglu_i8 %s exact-quant: q_err=0 s_err=0 zero_err=0\n", tc.tag);
        }
    }
    // Non-finite input sanitization for poly_swiglu_clamp_i8_{row,k256}: NaN/+Inf/-Inf must never poison scales/quants.
    for (bool k256 : {false, true}) {
        const int ff = 512, rows = 8;
        auto gu = rand_values(size_t(rows) * size_t(2 * ff), 2.0f, 0x2900ULL + (k256 ? 1 : 0));
        gu[0] = std::numeric_limits<float>::quiet_NaN();
        gu[size_t(ff) + 1] = std::numeric_limits<float>::infinity();
        gu[size_t(2 * ff) + 7] = -std::numeric_limits<float>::infinity();
        gu[size_t(4 * ff) + 300] = std::numeric_limits<float>::quiet_NaN();
        Buffer d_gu(gu);
        const size_t n_blk = k256 ? size_t(ff / 256) : 1u;
        Buffer d_i8(size_t(rows) * size_t(ff));
        Buffer d_s(size_t(rows) * n_blk * sizeof(float));
        md::moe_i8_swiglu_clamp_for_test(d_gu.as<float>(), d_i8.as<int8_t>(), d_s.as<float>(), ff, rows, 0.0f, k256, s);
        ck(g::stream_synchronize(s));
        auto got_s = d_s.read<float>(size_t(rows) * n_blk);
        size_t nf = 0;
        for (float v : got_s) if (!std::isfinite(v)) ++nf;
        std::printf("%s swiglu_i8 %s non-finite sanitization: non_finite=%zu\n",
                    nf == 0 ? "PASS" : "FAIL", k256 ? "k256" : "row", nf);
        if (nf != 0) ++bad;
    }
    return bad;
}

int test_all_nine_types_gu_and_down(g::Stream s) {
    int bad = 0;
    const int types[9] = {12, 13, 14, 8, 18, 21, 16, 17, 22};  // Q4_K, Q5_K, Q6_K, Q8_0, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S
    // Variable bounds including len=0 (empty), len=17 (tail), len=128, len=311, len=512.
    const std::vector<int> lens = {0, 17, 128, 311, 512, 0, 145};
    const int m_sub = int(lens.size());
    std::vector<int32_t> bounds(size_t(m_sub) + 1, 0);
    for (int e = 0; e < m_sub; ++e) bounds[size_t(e + 1)] = bounds[size_t(e)] + lens[size_t(e)];
    const int sub_rows = bounds.back();
    const int n_tok = 640;

    // Build token gather mapping with repeated tokens & shuffled indices.
    std::vector<int32_t> tok_ids(static_cast<size_t>(sub_rows));
    uint64_t tseed = 0x3300ULL;
    for (int r = 0; r < sub_rows; ++r) tok_ids[size_t(r)] = int32_t(splitmix64(tseed) % uint64_t(n_tok));

    Buffer d_bounds(bounds.size() * sizeof(int32_t));
    d_bounds.put(bounds.data(), bounds.size() * sizeof(int32_t));
    Buffer d_tok_ids(tok_ids.size() * sizeof(int32_t));
    d_tok_ids.put(tok_ids.data(), tok_ids.size() * sizeof(int32_t));

    // 1. gu: N=1024, K=2048 (matches Qwen4-35B-A3B gu shape!)
    {
        const int nr = 1024, nc = 2048;
        auto x_src = rand_values(size_t(n_tok) * size_t(nc), 0.7f, 0x4100ULL);
        std::vector<_Float16> x_src_h(x_src.size());
        for (size_t i = 0; i < x_src.size(); ++i) x_src_h[i] = _Float16(x_src[i]);
        std::vector<float> x_gathered(size_t(sub_rows) * size_t(nc));
        for (int r = 0; r < sub_rows; ++r) {
            const int tid = tok_ids[size_t(r)];
            for (int c = 0; c < nc; ++c) {
                x_gathered[size_t(r) * size_t(nc) + size_t(c)] = float(x_src_h[size_t(tid) * size_t(nc) + size_t(c)]);
            }
        }
        Buffer d_x_src(x_src_h.size() * sizeof(_Float16));
        d_x_src.put(x_src_h.data(), x_src_h.size() * sizeof(_Float16));
        Buffer d_y(size_t(sub_rows) * size_t(nr) * sizeof(float));

        md::set_moe_i8_override_for_test(int(md::MoeI8Mode::Row), /*force=*/true, 64);
        for (int t : types) {
            auto qe = make_quant_experts(t, m_sub, nr, nc, 0.5f, 0x4200ULL + uint64_t(t) * 97ULL);
            auto ref = cpu_moe_gemm_ref(qe, x_gathered, bounds, nr);
            Buffer d_w(qe.packed.size());
            d_w.put(qe.packed.data(), qe.packed.size());

            md::MoeI8GuParams gp{};
            gp.w_base = d_w.ptr;
            gp.w_stride = qe.exp_bytes;
            gp.type = t;
            gp.nr = nr;
            gp.nc = nc;
            gp.src_x_f16 = d_x_src.ptr;
            gp.d_tok_ids = d_tok_ids.as<int32_t>();
            gp.n_tok = n_tok;
            gp.d_bounds = d_bounds.as<int32_t>();
            gp.h_slice_len = lens.data();
            gp.m_sub = m_sub;
            gp.sub_rows = sub_rows;
            gp.y = d_y.as<float>();
            gp.ld = nr;
            gp.stream = s;
            if (!md::metal_moe_i8_gu(gp)) {
                std::printf("FAIL gu %s: metal_moe_i8_gu returned false\n", ggml_type_name(ggml_type(t)));
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "gu row %s N=%d K=%d var-bounds", ggml_type_name(ggml_type(t)), nr, nc);
            bad += check_accuracy(d_y.read<float>(size_t(sub_rows) * size_t(nr)), ref, lbl, 0.999, 0.020);
        }
    }

    // 2. down: N=2048, K=512 (matches Qwen4-35B-A3B down shape!) in BOTH row and k256 modes,
    //    testing fused SwiGLU (limit=7.0f) AND src_f16 fallback.
    {
        const int nr = 2048, nc = 512;
        const float limit = 7.0f;
        auto gu_in = rand_values(size_t(sub_rows) * size_t(2 * nc), 2.5f, 0x5100ULL);
        std::vector<float> act_ref(size_t(sub_rows) * size_t(nc));
        std::vector<_Float16> act_h(size_t(sub_rows) * size_t(nc));
        std::vector<float> act_h_f32(size_t(sub_rows) * size_t(nc));
        for (int r = 0; r < sub_rows; ++r) {
            const float* gr = gu_in.data() + size_t(r) * size_t(2 * nc);
            const float* ur = gr + size_t(nc);
            for (int c = 0; c < nc; ++c) {
                const float v = cpu_swiglu_clamp(gr[c], ur[c], limit);
                const size_t idx = size_t(r) * size_t(nc) + size_t(c);
                act_ref[idx] = v;
                act_h[idx] = _Float16(v);
                act_h_f32[idx] = float(act_h[idx]);
            }
        }
        Buffer d_gu(gu_in);
        Buffer d_f16(act_h.size() * sizeof(_Float16));
        d_f16.put(act_h.data(), act_h.size() * sizeof(_Float16));
        Buffer d_y(size_t(sub_rows) * size_t(nr) * sizeof(float));

        for (int t : types) {
            auto qe = make_quant_experts(t, m_sub, nr, nc, 0.5f, 0x5200ULL + uint64_t(t) * 131ULL);
            auto ref_fused = cpu_moe_gemm_ref(qe, act_ref, bounds, nr);
            auto ref_f16 = cpu_moe_gemm_ref(qe, act_h_f32, bounds, nr);
            Buffer d_w(qe.packed.size());
            d_w.put(qe.packed.data(), qe.packed.size());

            for (md::MoeI8Mode mode : {md::MoeI8Mode::Row, md::MoeI8Mode::K256Down}) {
                md::set_moe_i8_override_for_test(int(mode), /*force=*/true, 64);
                md::MoeI8DownParams dp{};
                dp.w_base = d_w.ptr;
                dp.w_stride = qe.exp_bytes;
                dp.type = t;
                dp.nr = nr;
                dp.nc = nc;
                dp.gu_f32 = d_gu.as<float>();
                dp.clamp_limit = limit;
                dp.d_bounds = d_bounds.as<int32_t>();
                dp.h_slice_len = lens.data();
                dp.m_sub = m_sub;
                dp.sub_rows = sub_rows;
                dp.y = d_y.as<float>();
                dp.ld = nr;
                dp.stream = s;
                if (!md::metal_moe_i8_down(dp)) {
                    std::printf("FAIL down %s (%s): returned false\n",
                                ggml_type_name(ggml_type(t)), mode == md::MoeI8Mode::K256Down ? "k256" : "row");
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "down %s %s N=%d K=%d fused-swiglu",
                              mode == md::MoeI8Mode::K256Down ? "k256" : "row", ggml_type_name(ggml_type(t)), nr, nc);
                bad += check_accuracy(d_y.read<float>(size_t(sub_rows) * size_t(nr)), ref_fused, lbl, 0.999, 0.020);

                // Also verify src_f16 fallback path on Q4_K and Q8_0 (exercises poly_half_to_i8_{row,k256}_moe).
                if (t == 12 || t == 8) {
                    dp.gu_f32 = nullptr;
                    dp.src_f16 = d_f16.ptr;
                    if (!md::metal_moe_i8_down(dp)) {
                        std::printf("FAIL down src_f16 %s: returned false\n", ggml_type_name(ggml_type(t)));
                        ++bad;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    std::snprintf(lbl, sizeof(lbl), "down %s %s N=%d K=%d src_f16",
                                  mode == md::MoeI8Mode::K256Down ? "k256" : "row", ggml_type_name(ggml_type(t)), nr, nc);
                    bad += check_accuracy(d_y.read<float>(size_t(sub_rows) * size_t(nr)), ref_f16, lbl, 0.999, 0.020);
                }
            }
        }
    }
    return bad;
}

int test_multichunk_and_addressing(g::Stream s) {
    int bad = 0;
    // m_sub = 24 experts forces multi-chunk (16 + 8) on gu with non-zero bounds[e0] on chunk 2!
    // Include len=0 (empty), len=17 (tail), len=64 (64_64 tile), len=128 & len=193 (128_64 tile), and an all-zero chunk test.
    const std::vector<int> lens = {
        128, 17, 0, 193, 64, 130, 0, 77,
        128, 45, 160, 0, 19, 129, 88, 140,   // chunk 0 (16 experts)
        135, 0, 17, 192, 64, 128, 33, 150    // chunk 1 (8 experts, bounds[16] > 0!)
    };
    const int m_sub = int(lens.size());
    std::vector<int32_t> bounds(size_t(m_sub) + 1, 0);
    for (int e = 0; e < m_sub; ++e) bounds[size_t(e + 1)] = bounds[size_t(e)] + lens[size_t(e)];
    const int sub_rows = bounds.back();
    const int n_tok = 512;

    std::vector<int32_t> tok_ids(static_cast<size_t>(sub_rows));
    uint64_t tseed = 0x6100ULL;
    for (int r = 0; r < sub_rows; ++r) tok_ids[size_t(r)] = int32_t(splitmix64(tseed) % uint64_t(n_tok));

    Buffer d_bounds(bounds.size() * sizeof(int32_t));
    d_bounds.put(bounds.data(), bounds.size() * sizeof(int32_t));
    Buffer d_tok_ids(tok_ids.size() * sizeof(int32_t));
    d_tok_ids.put(tok_ids.data(), tok_ids.size() * sizeof(int32_t));

    // gu shape N=1024, K=1024, Q4_K (exp_bytes ~ 576 KiB -> fits easily, 24 experts forces 16 + 8 chunking!).
    // Use non-tight ld = nr + 64 to verify ld handling too!
    const int nr = 1024, nc = 1024, ld = nr + 64;
    const int type = 12;  // Q4_K
    auto qe = make_quant_experts(type, m_sub, nr, nc, 0.5f, 0x6200ULL);
    auto x_src = rand_values(size_t(n_tok) * size_t(nc), 0.7f, 0x6300ULL);
    std::vector<_Float16> x_src_h(x_src.size());
    for (size_t i = 0; i < x_src.size(); ++i) x_src_h[i] = _Float16(x_src[i]);
    std::vector<float> x_gathered(size_t(sub_rows) * size_t(nc));
    for (int r = 0; r < sub_rows; ++r) {
        const int tid = tok_ids[size_t(r)];
        for (int c = 0; c < nc; ++c) {
            x_gathered[size_t(r) * size_t(nc) + size_t(c)] = float(x_src_h[size_t(tid) * size_t(nc) + size_t(c)]);
        }
    }
    Buffer d_x_src(x_src_h.size() * sizeof(_Float16));
    d_x_src.put(x_src_h.data(), x_src_h.size() * sizeof(_Float16));

    // Mode A: uniform w_stride with non-tight ld
    {
        auto ref = cpu_moe_gemm_ref(qe, x_gathered, bounds, ld);
        Buffer d_w(qe.packed.size());
        d_w.put(qe.packed.data(), qe.packed.size());
        Buffer d_y(size_t(sub_rows) * size_t(ld) * sizeof(float));
        std::vector<float> zeros(size_t(sub_rows) * size_t(ld), 0.0f);
        d_y.put(zeros.data(), zeros.size() * sizeof(float));

        md::set_moe_i8_override_for_test(int(md::MoeI8Mode::Row), true, 64);
        md::MoeI8GuParams gp{};
        gp.w_base = d_w.ptr;
        gp.w_stride = qe.exp_bytes;
        gp.type = type;
        gp.nr = nr;
        gp.nc = nc;
        gp.src_x_f16 = d_x_src.ptr;
        gp.d_tok_ids = d_tok_ids.as<int32_t>();
        gp.n_tok = n_tok;
        gp.d_bounds = d_bounds.as<int32_t>();
        gp.h_slice_len = lens.data();
        gp.m_sub = m_sub;
        gp.sub_rows = sub_rows;
        gp.y = d_y.as<float>();
        gp.ld = ld;
        gp.stream = s;
        if (!md::metal_moe_i8_gu(gp)) {
            std::printf("FAIL multichunk uniform-stride: returned false\n");
            ++bad;
        } else {
            ck(g::stream_synchronize(s));
            bad += check_accuracy(d_y.read<float>(size_t(sub_rows) * size_t(ld)), ref,
                                  "multichunk(24=16+8) uniform-stride non-tight-ld", 0.999, 0.020);
        }
    }

    // Mode B: use_by_at (permuted byte offsets with padding gaps in a single allocation)
    {
        const size_t slot_stride = (qe.exp_bytes + 4095u) & ~size_t(4095u);
        std::vector<int> perm(static_cast<size_t>(m_sub));
        for (int e = 0; e < m_sub; ++e) perm[size_t(e)] = (e * 7 + 5) % m_sub;
        std::vector<uint8_t> slab(size_t(m_sub) * slot_stride, 0);
        for (int e = 0; e < m_sub; ++e) {
            std::memcpy(slab.data() + size_t(e) * slot_stride,
                        qe.packed.data() + size_t(e) * qe.exp_bytes, qe.exp_bytes);
        }
        std::vector<int64_t> at_off(static_cast<size_t>(m_sub));
        for (int e = 0; e < m_sub; ++e) at_off[size_t(e)] = int64_t(size_t(perm[size_t(e)]) * slot_stride);
        auto ref = cpu_moe_gemm_ref(qe, x_gathered, bounds, nr, &perm);

        Buffer d_slab(slab.size());
        d_slab.put(slab.data(), slab.size());
        Buffer d_at(at_off.size() * sizeof(int64_t));
        d_at.put(at_off.data(), at_off.size() * sizeof(int64_t));
        Buffer d_y(size_t(sub_rows) * size_t(nr) * sizeof(float));

        md::MoeI8GuParams gp{};
        gp.w_base = d_slab.ptr;
        gp.d_at = d_at.as<int64_t>();
        gp.type = type;
        gp.nr = nr;
        gp.nc = nc;
        gp.src_x_f16 = d_x_src.ptr;
        gp.d_tok_ids = d_tok_ids.as<int32_t>();
        gp.n_tok = n_tok;
        gp.d_bounds = d_bounds.as<int32_t>();
        gp.h_slice_len = lens.data();
        gp.m_sub = m_sub;
        gp.sub_rows = sub_rows;
        gp.y = d_y.as<float>();
        gp.ld = nr;
        gp.stream = s;
        if (!md::metal_moe_i8_gu(gp)) {
            std::printf("FAIL multichunk d_at: returned false\n");
            ++bad;
        } else {
            ck(g::stream_synchronize(s));
            bad += check_accuracy(d_y.read<float>(size_t(sub_rows) * size_t(nr)), ref,
                                  "multichunk(24=16+8) use_by_at(permuted offsets)", 0.999, 0.020);
        }
    }

    // Mode C: heterogeneous sub_w_ptr pointer array across TWO separate Metal device allocations!
    // Also exercise down in K256Down mode with heterogeneous pointers and 2 chunks (force max_e < 24 by large nr*nc or 36 experts!).
    {
        const int half_m = m_sub / 2;
        Buffer d_w0(size_t(half_m) * qe.exp_bytes);
        Buffer d_w1(size_t(m_sub - half_m) * qe.exp_bytes);
        d_w0.put(qe.packed.data(), size_t(half_m) * qe.exp_bytes);
        d_w1.put(qe.packed.data() + size_t(half_m) * qe.exp_bytes, size_t(m_sub - half_m) * qe.exp_bytes);

        std::vector<int> perm(static_cast<size_t>(m_sub));
        std::vector<const uint8_t*> h_ptrs(static_cast<size_t>(m_sub));
        std::vector<uint64_t> raw_ptrs(static_cast<size_t>(m_sub));
        for (int e = 0; e < m_sub; ++e) {
            // Interleave experts from allocation 0 and allocation 1 across both chunks!
            const int src_e = (e % 2 == 0) ? (e / 2) : (half_m + e / 2);
            perm[size_t(e)] = src_e;
            const uint8_t* ptr = (src_e < half_m)
                ? (static_cast<const uint8_t*>(d_w0.ptr) + size_t(src_e) * qe.exp_bytes)
                : (static_cast<const uint8_t*>(d_w1.ptr) + size_t(src_e - half_m) * qe.exp_bytes);
            // Set empty-expert pointers to nullptr to verify null-pointer safety on len==0 experts!
            if (lens[size_t(e)] == 0) ptr = nullptr;
            h_ptrs[size_t(e)] = ptr;
            raw_ptrs[size_t(e)] = reinterpret_cast<uint64_t>(ptr);
        }
        auto ref = cpu_moe_gemm_ref(qe, x_gathered, bounds, nr, &perm);
        Buffer d_ptrs(raw_ptrs.size() * sizeof(uint64_t));
        d_ptrs.put(raw_ptrs.data(), raw_ptrs.size() * sizeof(uint64_t));
        Buffer d_y(size_t(sub_rows) * size_t(nr) * sizeof(float));

        md::MoeI8GuParams gp{};
        gp.d_ptrs = d_ptrs.as<uint64_t>();
        gp.h_ptrs = h_ptrs.data();
        gp.type = type;
        gp.nr = nr;
        gp.nc = nc;
        gp.src_x_f16 = d_x_src.ptr;
        gp.d_tok_ids = d_tok_ids.as<int32_t>();
        gp.n_tok = n_tok;
        gp.d_bounds = d_bounds.as<int32_t>();
        gp.h_slice_len = lens.data();
        gp.m_sub = m_sub;
        gp.sub_rows = sub_rows;
        gp.y = d_y.as<float>();
        gp.ld = nr;
        gp.stream = s;
        if (!md::metal_moe_i8_gu(gp)) {
            std::printf("FAIL multichunk heterogeneous d_ptrs: returned false\n");
            ++bad;
        } else {
            ck(g::stream_synchronize(s));
            bad += check_accuracy(d_y.read<float>(size_t(sub_rows) * size_t(nr)), ref,
                                  "multichunk(24=16+8) heterogeneous d_ptrs (2 Metal buffers)", 0.999, 0.020);
        }

        // Also test down K256Down with the same heterogeneous 2-buffer d_ptrs across 24 experts!
        auto gu_in = rand_values(size_t(sub_rows) * size_t(2 * nc), 2.0f, 0x6400ULL);
        std::vector<float> act_ref(size_t(sub_rows) * size_t(nc));
        for (int r = 0; r < sub_rows; ++r) {
            const float* gr = gu_in.data() + size_t(r) * size_t(2 * nc);
            const float* ur = gr + size_t(nc);
            for (int c = 0; c < nc; ++c) {
                act_ref[size_t(r) * size_t(nc) + size_t(c)] = cpu_swiglu_clamp(gr[c], ur[c], 0.0f);
            }
        }
        auto ref_dn = cpu_moe_gemm_ref(qe, act_ref, bounds, nr, &perm);
        Buffer d_gu(gu_in);

        md::set_moe_i8_override_for_test(int(md::MoeI8Mode::K256Down), true, 64);
        md::MoeI8DownParams dp{};
        dp.d_ptrs = d_ptrs.as<uint64_t>();
        dp.h_ptrs = h_ptrs.data();
        dp.type = type;
        dp.nr = nr;
        dp.nc = nc;
        dp.gu_f32 = d_gu.as<float>();
        dp.clamp_limit = 0.0f;
        dp.d_bounds = d_bounds.as<int32_t>();
        dp.h_slice_len = lens.data();
        dp.m_sub = m_sub;
        dp.sub_rows = sub_rows;
        dp.y = d_y.as<float>();
        dp.ld = nr;
        dp.stream = s;
        if (!md::metal_moe_i8_down(dp)) {
            std::printf("FAIL down k256 heterogeneous d_ptrs: returned false\n");
            ++bad;
        } else {
            ck(g::stream_synchronize(s));
            bad += check_accuracy(d_y.read<float>(size_t(sub_rows) * size_t(nr)), ref_dn,
                                  "down k256 heterogeneous d_ptrs (24 experts, 2 Metal buffers)", 0.999, 0.020);
        }
    }

    // Also test Q8_0 1-pass >4096 tier (K=4608, N=256) on gu to cover all Q8_0 row tiers.
    {
        const int nr_q8 = 256, nc_q8 = 4608;
        const std::vector<int> q8_lens = {64, 130};
        const std::vector<int32_t> q8_bounds = {0, 64, 194};
        const int q8_rows = 194;
        auto qe_q8 = make_quant_experts(8, 2, nr_q8, nc_q8, 0.5f, 0x6500ULL);
        auto xs = rand_values(size_t(q8_rows) * size_t(nc_q8), 0.7f, 0x6600ULL);
        std::vector<_Float16> xsh(xs.size());
        std::vector<float> xsf(xs.size());
        for (size_t i = 0; i < xs.size(); ++i) { xsh[i] = _Float16(xs[i]); xsf[i] = float(xsh[i]); }
        std::vector<int32_t> q8_tids(static_cast<size_t>(q8_rows));
        for (int r = 0; r < q8_rows; ++r) q8_tids[size_t(r)] = r;
        auto ref = cpu_moe_gemm_ref(qe_q8, xsf, q8_bounds, nr_q8);

        Buffer d_w(qe_q8.packed.size());
        d_w.put(qe_q8.packed.data(), qe_q8.packed.size());
        Buffer d_x(xsh.size() * sizeof(_Float16));
        d_x.put(xsh.data(), xsh.size() * sizeof(_Float16));
        Buffer d_t(q8_tids.size() * sizeof(int32_t));
        d_t.put(q8_tids.data(), q8_tids.size() * sizeof(int32_t));
        Buffer d_b(q8_bounds.size() * sizeof(int32_t));
        d_b.put(q8_bounds.data(), q8_bounds.size() * sizeof(int32_t));
        Buffer d_y(size_t(q8_rows) * size_t(nr_q8) * sizeof(float));

        md::set_moe_i8_override_for_test(int(md::MoeI8Mode::Row), true, 64);
        md::MoeI8GuParams gp{};
        gp.w_base = d_w.ptr;
        gp.w_stride = qe_q8.exp_bytes;
        gp.type = 8;
        gp.nr = nr_q8;
        gp.nc = nc_q8;
        gp.src_x_f16 = d_x.ptr;
        gp.d_tok_ids = d_t.as<int32_t>();
        gp.n_tok = q8_rows;
        gp.d_bounds = d_b.as<int32_t>();
        gp.h_slice_len = q8_lens.data();
        gp.m_sub = 2;
        gp.sub_rows = q8_rows;
        gp.y = d_y.as<float>();
        gp.ld = nr_q8;
        gp.stream = s;
        if (!md::metal_moe_i8_gu(gp)) {
            std::printf("FAIL gu q8_0 K=4608: returned false\n");
            ++bad;
        } else {
            ck(g::stream_synchronize(s));
            bad += check_accuracy(d_y.read<float>(size_t(q8_rows) * size_t(nr_q8)), ref,
                                  "gu row q8_0 K=4608 (<=8192 1-pass tier)", 0.999, 0.020);
        }
    }

    // Exercise poly_dq_i8_row_moe_q8_0 >8192 2-pass tier (K=8448, N=64, m_e=64).
    {
        const int nr_q8 = 64, nc_q8 = 8448;
        const std::vector<int> q8_lens = {64, 32};
        const std::vector<int32_t> q8_bounds = {0, 64, 96};
        const int q8_rows = 96;
        auto qe_q8 = make_quant_experts(8, 2, nr_q8, nc_q8, 0.5f, 0x6700ULL);
        auto xs = rand_values(size_t(q8_rows) * size_t(nc_q8), 0.7f, 0x6800ULL);
        std::vector<_Float16> xsh(xs.size());
        std::vector<float> xsf(xs.size());
        for (size_t i = 0; i < xs.size(); ++i) { xsh[i] = _Float16(xs[i]); xsf[i] = float(xsh[i]); }
        std::vector<int32_t> q8_tids(static_cast<size_t>(q8_rows));
        for (int r = 0; r < q8_rows; ++r) q8_tids[size_t(r)] = r;
        auto ref = cpu_moe_gemm_ref(qe_q8, xsf, q8_bounds, nr_q8);

        Buffer d_w(qe_q8.packed.size());
        d_w.put(qe_q8.packed.data(), qe_q8.packed.size());
        Buffer d_x(xsh.size() * sizeof(_Float16));
        d_x.put(xsh.data(), xsh.size() * sizeof(_Float16));
        Buffer d_t(q8_tids.size() * sizeof(int32_t));
        d_t.put(q8_tids.data(), q8_tids.size() * sizeof(int32_t));
        Buffer d_b(q8_bounds.size() * sizeof(int32_t));
        d_b.put(q8_bounds.data(), q8_bounds.size() * sizeof(int32_t));
        Buffer d_y(size_t(q8_rows) * size_t(nr_q8) * sizeof(float));

        md::set_moe_i8_override_for_test(int(md::MoeI8Mode::Row), true, 64);
        md::MoeI8GuParams gp{};
        gp.w_base = d_w.ptr;
        gp.w_stride = qe_q8.exp_bytes;
        gp.type = 8;
        gp.nr = nr_q8;
        gp.nc = nc_q8;
        gp.src_x_f16 = d_x.ptr;
        gp.d_tok_ids = d_t.as<int32_t>();
        gp.n_tok = q8_rows;
        gp.d_bounds = d_b.as<int32_t>();
        gp.h_slice_len = q8_lens.data();
        gp.m_sub = 2;
        gp.sub_rows = q8_rows;
        gp.y = d_y.as<float>();
        gp.ld = nr_q8;
        gp.stream = s;
        if (!md::metal_moe_i8_gu(gp)) {
            std::printf("FAIL gu q8_0 K=8448: returned false\n");
            ++bad;
        } else {
            ck(g::stream_synchronize(s));
            bad += check_accuracy(d_y.read<float>(size_t(q8_rows) * size_t(nr_q8)), ref,
                                  "gu row q8_0 K=8448 (>8192 2-pass tier)", 0.999, 0.020);
        }
    }

    // Exercise poly_gemm_i8_k256_moe_64_64 (K256Down with nr=256 < 512, m_e=96 < 128 => use_128==false).
    {
        const int nr_k = 256, nc_k = 512;
        const std::vector<int> k_lens = {96, 64};
        const std::vector<int32_t> k_bounds = {0, 96, 160};
        const int k_rows = 160;
        auto qe_k = make_quant_experts(12, 2, nr_k, nc_k, 0.5f, 0x6900ULL);
        auto gu_in = rand_values(size_t(k_rows) * 2u * size_t(nc_k), 1.4f, 0x6a00ULL);
        std::vector<float> swiglu_f(size_t(k_rows) * size_t(nc_k));
        for (int r = 0; r < k_rows; ++r) {
            for (int c = 0; c < nc_k; ++c) {
                const float gv = gu_in[size_t(r) * 2u * size_t(nc_k) + size_t(c)];
                const float uv = gu_in[size_t(r) * 2u * size_t(nc_k) + size_t(nc_k) + size_t(c)];
                swiglu_f[size_t(r) * size_t(nc_k) + size_t(c)] = (gv / (1.0f + std::exp(-gv))) * uv;
            }
        }
        auto ref = cpu_moe_gemm_ref(qe_k, swiglu_f, k_bounds, nr_k);

        Buffer d_w(qe_k.packed.size());
        d_w.put(qe_k.packed.data(), qe_k.packed.size());
        Buffer d_gu(gu_in.size() * sizeof(float));
        d_gu.put(gu_in.data(), gu_in.size() * sizeof(float));
        Buffer d_b(k_bounds.size() * sizeof(int32_t));
        d_b.put(k_bounds.data(), k_bounds.size() * sizeof(int32_t));
        Buffer d_y(size_t(k_rows) * size_t(nr_k) * sizeof(float));

        md::set_moe_i8_override_for_test(int(md::MoeI8Mode::K256Down), true, 64);
        md::MoeI8DownParams dp{};
        dp.w_base = d_w.ptr;
        dp.w_stride = qe_k.exp_bytes;
        dp.type = 12;
        dp.nr = nr_k;
        dp.nc = nc_k;
        dp.gu_f32 = d_gu.as<float>();
        dp.clamp_limit = 0.0f;
        dp.d_bounds = d_b.as<int32_t>();
        dp.h_slice_len = k_lens.data();
        dp.m_sub = 2;
        dp.sub_rows = k_rows;
        dp.y = d_y.as<float>();
        dp.ld = nr_k;
        dp.stream = s;
        if (!md::metal_moe_i8_down(dp)) {
            std::printf("FAIL down k256_moe_64_64 (nr=256, nc=512, m_e=96): returned false\n");
            ++bad;
        } else {
            ck(g::stream_synchronize(s));
            bad += check_accuracy(d_y.read<float>(size_t(k_rows) * size_t(nr_k)), ref,
                                  "down k256 q4_K N=256 K=512 m_e=96 (poly_gemm_i8_k256_moe_64_64)", 0.999, 0.020);
        }
    }
    return bad;
}

int test_mode_gating_and_budget_fallback(g::Stream s) {
    int bad = 0;
    const int lens[1] = {64};
    const int32_t bounds[2] = {0, 64};
    Buffer dummy(4096);

    // 1. GuOnly mode: metal_moe_i8_down MUST return false immediately!
    md::set_moe_i8_override_for_test(int(md::MoeI8Mode::GuOnly), true, 64);
    {
        md::MoeI8DownParams dp{};
        dp.w_base = dummy.ptr;
        dp.type = 12;
        dp.nr = 512;
        dp.nc = 512;
        dp.gu_f32 = dummy.as<float>();
        dp.d_bounds = dummy.as<int32_t>();
        dp.h_slice_len = lens;
        dp.m_sub = 1;
        dp.sub_rows = 64;
        dp.y = dummy.as<float>();
        dp.ld = 512;
        dp.stream = s;
        if (md::metal_moe_i8_down(dp)) {
            std::printf("FAIL GuOnly: metal_moe_i8_down returned true\n");
            ++bad;
        } else {
            std::printf("PASS GuOnly: metal_moe_i8_down cleanly returns false\n");
        }
    }

    // 2. dq_store() 64 MiB budget overflow: huge single expert (nr=32768, nc=4096 -> 128 MiB > 64 MiB) MUST return false!
    md::set_moe_i8_override_for_test(int(md::MoeI8Mode::Row), true, 64);
    {
        md::MoeI8GuParams gp{};
        gp.w_base = dummy.ptr;
        gp.type = 12;
        gp.nr = 32768;
        gp.nc = 4096;
        gp.src_x_f16 = dummy.ptr;
        gp.d_tok_ids = dummy.as<int32_t>();
        gp.n_tok = 64;
        gp.d_bounds = dummy.as<int32_t>();
        gp.h_slice_len = lens;
        gp.m_sub = 1;
        gp.sub_rows = 64;
        gp.y = dummy.as<float>();
        gp.ld = 32768;
        gp.stream = s;
        if (md::metal_moe_i8_gu(gp)) {
            std::printf("FAIL budget overflow: metal_moe_i8_gu returned true for >64 MiB expert\n");
            ++bad;
        } else {
            std::printf("PASS budget overflow: metal_moe_i8_gu cleanly returns false (fallback)\n");
        }
    }

    // 3. Unsupported quant type (Q2_K = 10) MUST return false cleanly!
    {
        md::MoeI8GuParams gp{};
        gp.w_base = dummy.ptr;
        gp.type = 10;
        gp.nr = 512;
        gp.nc = 512;
        gp.src_x_f16 = dummy.ptr;
        gp.d_tok_ids = dummy.as<int32_t>();
        gp.n_tok = 64;
        gp.d_bounds = dummy.as<int32_t>();
        gp.h_slice_len = lens;
        gp.m_sub = 1;
        gp.sub_rows = 64;
        gp.y = dummy.as<float>();
        gp.ld = 512;
        gp.stream = s;
        if (md::metal_moe_i8_gu(gp)) {
            std::printf("FAIL unsupported type: metal_moe_i8_gu returned true for Q2_K\n");
            ++bad;
        } else {
            std::printf("PASS unsupported type: metal_moe_i8_gu cleanly returns false for Q2_K\n");
        }
    }

    // 4. Negative API validation: d_at && d_ptrs mutually exclusive, and active expert with null h_ptrs[j].
    {
        const int lens2[2] = {64, 64};
        const uint8_t* ptrs_with_null[2] = {static_cast<const uint8_t*>(dummy.ptr), nullptr};

        md::MoeI8GuParams gp{};
        gp.w_base = dummy.ptr;
        gp.d_at = dummy.as<int64_t>();
        gp.d_ptrs = dummy.as<uint64_t>();
        gp.h_ptrs = ptrs_with_null;
        gp.type = 12;
        gp.nr = 512;
        gp.nc = 512;
        gp.src_x_f16 = dummy.ptr;
        gp.d_tok_ids = dummy.as<int32_t>();
        gp.n_tok = 128;
        gp.d_bounds = dummy.as<int32_t>();
        gp.h_slice_len = lens2;
        gp.m_sub = 2;
        gp.sub_rows = 128;
        gp.y = dummy.as<float>();
        gp.ld = 512;
        gp.stream = s;
        if (md::metal_moe_i8_gu(gp)) {
            std::printf("FAIL validation: metal_moe_i8_gu accepted d_at && d_ptrs\n");
            ++bad;
        } else {
            std::printf("PASS validation: metal_moe_i8_gu rejects d_at && d_ptrs\n");
        }
        gp.d_at = nullptr;
        gp.w_base = nullptr;
        if (md::metal_moe_i8_gu(gp)) {
            std::printf("FAIL validation: metal_moe_i8_gu accepted null h_ptrs[j] on active expert\n");
            ++bad;
        } else {
            std::printf("PASS validation: metal_moe_i8_gu rejects null h_ptrs[j] on active expert\n");
        }

        md::MoeI8DownParams dp{};
        dp.w_base = dummy.ptr;
        dp.d_at = dummy.as<int64_t>();
        dp.d_ptrs = dummy.as<uint64_t>();
        dp.h_ptrs = ptrs_with_null;
        dp.type = 12;
        dp.nr = 512;
        dp.nc = 512;
        dp.gu_f32 = dummy.as<float>();
        dp.d_bounds = dummy.as<int32_t>();
        dp.h_slice_len = lens2;
        dp.m_sub = 2;
        dp.sub_rows = 128;
        dp.y = dummy.as<float>();
        dp.ld = 512;
        dp.stream = s;
        if (md::metal_moe_i8_down(dp)) {
            std::printf("FAIL validation: metal_moe_i8_down accepted d_at && d_ptrs\n");
            ++bad;
        } else {
            std::printf("PASS validation: metal_moe_i8_down rejects d_at && d_ptrs\n");
        }
        dp.d_at = nullptr;
        dp.w_base = nullptr;
        if (md::metal_moe_i8_down(dp)) {
            std::printf("FAIL validation: metal_moe_i8_down accepted null h_ptrs[j] on active expert\n");
            ++bad;
        } else {
            std::printf("PASS validation: metal_moe_i8_down rejects null h_ptrs[j] on active expert\n");
        }
    }

    // 5. ScopedSuppressDenseI8: Mmq::mul stays bit-exact FP16 inside guard even when STRATA_METAL_DENSE_I8 is active.
    {
        p::Mmq mmq;
        const int sm = 128, sn = 512, sk = 512;
        auto qe = make_quant_experts(12, 1, sn, sk, 0.5f, 0x7100ULL);
        auto xs = rand_values(size_t(sm) * size_t(sk), 0.7f, 0x7200ULL);
        Buffer d_w(qe.packed.size());
        d_w.put(qe.packed.data(), qe.packed.size());
        Buffer d_xf(xs.size() * sizeof(float));
        d_xf.put(xs.data(), xs.size() * sizeof(float));
        Buffer d_qx(p::Mmq::q8_bytes(sm, sk));
        p::Mmq::quantize(d_xf.as<float>(), nullptr, d_qx.ptr, 12, sk, sk, sm, s);
        Buffer y_fp16(size_t(sm) * size_t(sn) * sizeof(float));
        Buffer y_sup(size_t(sm) * size_t(sn) * sizeof(float));
        Buffer y_i8(size_t(sm) * size_t(sn) * sizeof(float));

        md::set_dense_i8_mode(0, false, -1, -1, -1);
        mmq.mul(d_w.ptr, 12, sn, sk, 0, 1, d_qx.ptr, nullptr, nullptr, sm, sm, y_fp16.as<float>(), sn, s);

        md::set_dense_i8_mode(2, true, 1, 512, 0);
        {
            md::ScopedSuppressDenseI8 suppress(true);
            mmq.mul(d_w.ptr, 12, sn, sk, 0, 1, d_qx.ptr, nullptr, nullptr, sm, sm, y_sup.as<float>(), sn, s);
        }
        mmq.mul(d_w.ptr, 12, sn, sk, 0, 1, d_qx.ptr, nullptr, nullptr, sm, sm, y_i8.as<float>(), sn, s);
        ck(g::stream_synchronize(s));
        md::set_dense_i8_mode(-1, false, -1, -1, -1);

        auto v_fp16 = y_fp16.read<float>(size_t(sm) * size_t(sn));
        auto v_sup = y_sup.read<float>(size_t(sm) * size_t(sn));
        auto v_i8 = y_i8.read<float>(size_t(sm) * size_t(sn));
        size_t sup_diffs = 0, i8_diffs = 0;
        for (size_t i = 0; i < v_fp16.size(); ++i) {
            if (std::memcmp(&v_fp16[i], &v_sup[i], sizeof(float)) != 0) ++sup_diffs;
            if (std::memcmp(&v_fp16[i], &v_i8[i], sizeof(float)) != 0) ++i8_diffs;
        }
        if (sup_diffs != 0 || i8_diffs == 0) {
            std::printf("FAIL ScopedSuppressDenseI8: sup_diffs=%zu (want 0) i8_diffs=%zu (want >0)\n",
                        sup_diffs, i8_diffs);
            ++bad;
        } else {
            std::printf("PASS ScopedSuppressDenseI8: 0 bit diffs vs FP16 inside guard (i8_diffs=%zu outside)\n",
                        i8_diffs);
        }
    }
    (void) bounds;
    return bad;
}

int test_env_validation_strict() {
    int bad = 0;
    struct EnvRestore {
        const char* name;
        std::string prev;
        bool had;
        explicit EnvRestore(const char* n) : name(n), had(std::getenv(n) != nullptr) {
            if (had) prev = std::getenv(n);
        }
        ~EnvRestore() {
            if (had) setenv(name, prev.c_str(), 1);
            else unsetenv(name);
        }
    } r_min("STRATA_METAL_MOE_I8_MIN_ROWS");

    for (const char* bad_val : {" 128", "+128", "-1", "abc", "128x"}) {
        setenv("STRATA_METAL_MOE_I8_MIN_ROWS", bad_val, 1);
        bool threw = false;
        try {
            md::moe_i8_validate_env();
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("STRATA_METAL_MOE_I8_MIN_ROWS") != std::string::npos;
        }
        if (!threw) {
            std::printf("FAIL env validation: STRATA_METAL_MOE_I8_MIN_ROWS='%s' did not throw\n", bad_val);
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS strict STRATA_METAL_MOE_I8_MIN_ROWS rejects whitespace/+/-/non-int\n");
    }
    return bad;
}

int test_dq_store_bounded_growth() {
    int bad = 0;
    const size_t max_b = md::dq_store_max_bytes();
    const size_t min_b = size_t(1u) << 20;
    for (int i = 0; i < 50; ++i) {
        const size_t req = (i == 49) ? max_b : (min_b + (size_t(i) * (max_b - min_b)) / 49u);
        void* p = md::dq_store_ensure(req);
        const size_t cap = md::dq_store_cap_bytes();
        const size_t ret = md::dq_store_retired_bytes();
        if (!p || cap < req || cap > max_b || ret >= max_b) {
            std::printf("FAIL DqStore bounded growth step %d (req=%zu cap=%zu retired=%zu max=%zu)\n",
                        i, req, cap, ret, max_b);
            ++bad;
            break;
        }
    }
    const size_t final_cap = md::dq_store_cap_bytes();
    const size_t final_ret = md::dq_store_retired_bytes();
    if (final_cap != max_b || final_ret >= max_b) {
        std::printf("FAIL DqStore final bounds: cap=%zu (want %zu) retired=%zu (want < %zu)\n",
                    final_cap, max_b, final_ret, max_b);
        ++bad;
    } else if (bad == 0) {
        std::printf("PASS DqStore bounded growth (50 monotonic 1..64 MiB): cap=%zu MiB, retired=%zu MiB (< %zu MiB)\n",
                    final_cap >> 20, final_ret >> 20, max_b >> 20);
    }
    return bad;
}

}  // namespace

int main() {
    int bad = 0;
    g::Stream s = nullptr;
    ck(g::stream_create(&s));

    g::metal::set_optimize(true);
    md::allow_mm_rows(true);
    if (!md::mm_gemm_ready()) {
        std::printf("SKIP poly_moe_i8_parity: Metal 4 matmul2d unavailable on this device\n");
        g::stream_destroy(s);
        return 0;
    }

    g::DeviceProp prop{};
    ck(g::get_device_properties(&prop, 0));
    const bool is_a10 = md::is_apple10();
    std::printf("Device: %s (gcnArchName=%s, is_apple10=%d)\n", prop.name, prop.gcnArchName, is_a10 ? 1 : 0);

    // Validate env parsing succeeds cleanly under current env, plus strict negative env checks.
    md::moe_i8_validate_env();
    const bool env_active = md::metal_moe_i8_active();
    bad += test_env_validation_strict();

    // 1. Always verify explicit OFF disables moe_i8 cleanly on every GPU.
    md::set_moe_i8_override_for_test(0, false, -1);
    if (md::metal_moe_i8_active()) {
        std::printf("FAIL: metal_moe_i8_active() returned true when mode=Off\n");
        ++bad;
    } else {
        std::printf("PASS mode=Off disables moe_i8 cleanly\n");
    }
    if (md::metal_moe_i8_gu({}) || md::metal_moe_i8_down({})) {
        std::printf("FAIL: metal_moe_i8_gu/down returned true when mode=Off\n");
        ++bad;
    }

    // 2. Generational guard check: on non-Apple10, mode=Row without force MUST stay inactive!
    md::set_moe_i8_override_for_test(int(md::MoeI8Mode::Row), /*force=*/false, 64);
    if (!is_a10) {
        if (md::metal_moe_i8_active()) {
            std::printf("FAIL: generational guard allowed moe_i8 on non-Apple10 without force\n");
            ++bad;
        } else {
            std::printf("PASS generational guard blocks non-Apple10 without force\n");
        }
    } else {
        if (!md::metal_moe_i8_active()) {
            std::printf("FAIL: Apple10 did not activate moe_i8 with mode=Row\n");
            ++bad;
        } else {
            std::printf("PASS Apple10 activates moe_i8 without force\n");
        }
    }

    // Restore env default before deciding whether to run full GPU parity.
    md::set_moe_i8_override_for_test(-1, false, -1);

    if (!env_active) {
        std::printf("SKIP poly_moe_i8_parity GPU subtests: STRATA_METAL_MOE_I8 is default OFF / inactive "
                    "(run with STRATA_METAL_MOE_I8=1 STRATA_METAL_MOE_I8_FORCE=1 to execute full parity)\n");
        g::stream_destroy(s);
        return bad != 0;
    }

    bad += test_gather_i8_row(s);
    bad += test_swiglu_clamp_i8(s);
    bad += test_all_nine_types_gu_and_down(s);
    bad += test_multichunk_and_addressing(s);
    bad += test_mode_gating_and_budget_fallback(s);
    bad += test_dq_store_bounded_growth();

    md::set_moe_i8_override_for_test(-1, false, -1);
    g::stream_destroy(s);
    std::printf("poly_moe_i8_parity: %s (bad=%d)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad != 0;
}
