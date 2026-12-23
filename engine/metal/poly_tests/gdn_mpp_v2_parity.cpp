// metal/poly_tests/gdn_mpp_v2_parity.cpp - Unit parity, policy/zero-VRAM gates, compile-check,
// and A/B benchmark for Apple10 Metal 4 fused zero-split_2d GDN prefill (STRATA_METAL_PREFILL_A10_GDN,
// STRATA_METAL_GDN_WY_V3, STRATA_METAL_GDN_V2_FP16_OUT).
//
// Runs live GPU parity on BOTH M4 (non-Apple10, Metal 4 MPP live) and Apple10 via metal_detail::gdn_mpp_v2_prefill_raw
// while keeping GdnMppStore at 0 bytes when disabled or on non-Apple10.
#include "test_utils.hpp"
#include "../src/poly/gdn_mpp_v2.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "gdn_state_bf16.hpp"
#include "mmq.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

constexpr const char* kAllPipelines[] = {
    "poly_a10_gdn_wy_conv_norm_pack",
    "poly_a10_gdn_update_past",
    "poly_a10_gdn_wy_prepare_v2",
    "poly_a10_gdn_wy_state_scan_v2",
    "poly_a10_gdn_wy_out_norm_gate_v2",
    "poly_a10_gdn_wy_out_norm_gate_v2_h16",
};

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

struct AccuracyStat {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cos_sim = 0.0;
    bool all_finite = true;
};

AccuracyStat compute_accuracy(const std::vector<float>& got, const std::vector<float>& ref) {
    AccuracyStat st;
    if (got.size() != ref.size()) {
        st.all_finite = false;
        return st;
    }
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    double got_sq = 0.0;
    double dot = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float gv = got[i];
        const float rv = ref[i];
        if (!std::isfinite(gv) || !std::isfinite(rv)) {
            st.all_finite = false;
            return st;
        }
        const double d = double(gv) - double(rv);
        st.max_abs = std::max(st.max_abs, std::fabs(d));
        diff_sq += d * d;
        ref_sq += double(rv) * double(rv);
        got_sq += double(gv) * double(gv);
        dot += double(gv) * double(rv);
    }
    st.rel_l2 = std::sqrt(diff_sq) / (1e-12 + std::sqrt(ref_sq));
    const double denom = std::sqrt(got_sq) * std::sqrt(ref_sq);
    st.cos_sim = (denom > 1e-18) ? (dot / denom) : (diff_sq < 1e-18 ? 1.0 : 0.0);
    return st;
}

int check_accuracy(const std::vector<float>& got, const std::vector<float>& ref, const char* label,
                   double max_rel_err, double min_cos, double max_abs_limit = -1.0) {
    const auto st = compute_accuracy(got, ref);
    bool ok = st.all_finite && st.rel_l2 < max_rel_err && st.cos_sim > min_cos;
    if (max_abs_limit >= 0.0) ok = ok && st.max_abs <= max_abs_limit;
    if (!ok) {
        std::printf("FAIL %s: finite=%d max_abs=%.3e rel_l2=%.3e (tol %.3e) cos=%.7f (min %.6f)\n",
                    label, int(st.all_finite), st.max_abs, st.rel_l2, max_rel_err, st.cos_sim, min_cos);
        return 1;
    }
    return 0;
}

void poison_buffer(const Buffer& buf, size_t bytes) {
    ck(g::memset_device(buf.ptr, 0xFF, bytes));
}

std::vector<uint16_t> pack_bf16_vec(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = p::gdn_f32_to_bf16_rtne(v[i]);
    return out;
}

std::vector<float> unpack_bf16_vec(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        const uint32_t u = p::gdn_bf16_to_f32_bits(v[i]);
        std::memcpy(&out[i], &u, sizeof(float));
    }
    return out;
}

struct PolicyOverrideGuard {
    ~PolicyOverrideGuard() {
        md::set_prefill_a10_for_test(-1, -1, false);
        p::metal_prefill_a10_gdn_set_override(-1);
        p::metal_gdn_mpp_v2_fp16_out_set_override(-1);
        p::metal_gdn_wy_v3_set_override(-1);
    }
};

int check_compile_all_pipelines() {
    const auto& src = md::gdn_mpp_v2_source();
    if (src.empty()) {
        std::printf("FAIL compile: gdn_mpp_v2.metal source is empty\n");
        return 1;
    }
    int bad = 0;
    for (const char* fn : kAllPipelines) {
        std::string err;
        if (!g::metal::pipeline("poly_gdn_mpp_v2", src.c_str(), fn, err)) {
            std::printf("FAIL compile %s: %s\n", fn, err.c_str());
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS compile-check: %zu/%zu gdn_mpp_v2.metal pipelines compiled\n",
                    std::size(kAllPipelines), std::size(kAllPipelines));
    }
    return bad;
}

int test_policy_and_zero_vram(g::Stream s, bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };
    PolicyOverrideGuard guard;

    const size_t initial_store_bytes = md::gdn_mpp_store_allocated_bytes();
    const int env_master = md::parse_optional_bool_env("STRATA_METAL_PREFILL_A10");
    const int env_gdn = md::parse_optional_bool_env("STRATA_METAL_PREFILL_A10_GDN");
    const int env_wy_v3 = md::parse_optional_bool_env("STRATA_METAL_GDN_WY_V3");

    // 1) PREFILL_A10=0 must disable gdn_mpp_v2 and wy_v3 even when overrides are 1.
    md::set_prefill_a10_for_test(0, -1, false);
    p::metal_prefill_a10_gdn_set_override(1);
    p::metal_gdn_wy_v3_set_override(1);
    expect(!p::metal_prefill_a10_gdn_enabled(), "PREFILL_A10=0 must disable metal_prefill_a10_gdn_enabled()");
    expect(!p::metal_gdn_wy_v3_enabled(), "PREFILL_A10=0 must disable metal_gdn_wy_v3_enabled()");
    p::warm_gdn_mpp_v2_pipelines();
    expect(md::gdn_mpp_store_allocated_bytes() == initial_store_bytes,
           "PREFILL_A10=0 warm must allocate 0 GdnMppStore bytes");
    expect(!p::metal_gdn_mpp_v2_prefill(nullptr, 12288, nullptr, 12288, nullptr, nullptr, 64,
                                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        128, 32, 16, 64, 1e-6f, true, s),
           "PREFILL_A10=0 metal_gdn_mpp_v2_prefill must return false");

    // 2) PREFILL_A10=1 + PREFILL_A10_GDN=0 must disable gdn_mpp_v2 and wy_v3 (clean fallback).
    md::set_prefill_a10_for_test(1, -1, true);
    p::metal_prefill_a10_gdn_set_override(0);
    p::metal_gdn_wy_v3_set_override(1);
    expect(!p::metal_prefill_a10_gdn_enabled(), "PREFILL_A10_GDN=0 must disable metal_prefill_a10_gdn_enabled()");
    expect(!p::metal_gdn_wy_v3_enabled(), "PREFILL_A10_GDN=0 must disable metal_gdn_wy_v3_enabled()");
    p::warm_gdn_mpp_v2_pipelines();
    expect(md::gdn_mpp_store_allocated_bytes() == initial_store_bytes,
           "PREFILL_A10_GDN=0 warm must allocate 0 GdnMppStore bytes");

    // 3) PREFILL_A10=1 + PREFILL_A10_GDN=1 (forced on for test) must enable gdn_mpp_v2 iff Metal 4 MPP is active;
    //    STRATA_METAL_GDN_WY_V3 must default OFF when env is unset, and honor override(1/0/-1).
    const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    p::metal_prefill_a10_gdn_set_override(1);
    p::metal_gdn_wy_v3_set_override(-1);
    expect(p::metal_prefill_a10_gdn_enabled() == has_m4,
           has_m4 ? "forced PREFILL_A10=1 + PREFILL_A10_GDN=1 must enable"
                  : "GDN v2 must stay disabled without Metal 4 MPP");
    if (env_wy_v3 < 0) {
        expect(!p::metal_gdn_wy_v3_enabled(), "STRATA_METAL_GDN_WY_V3 must default OFF when env is unset");
    } else {
        expect(p::metal_gdn_wy_v3_enabled() == (has_m4 && env_wy_v3 == 1),
               "STRATA_METAL_GDN_WY_V3 override=-1 must match has_m4 && env");
    }
    p::metal_gdn_wy_v3_set_override(0);
    expect(!p::metal_gdn_wy_v3_enabled(), "wy_v3 override=0 must disable");
    p::metal_gdn_wy_v3_set_override(1);
    expect(p::metal_gdn_wy_v3_enabled() == has_m4,
           has_m4 ? "wy_v3 override=1 must enable when PREFILL_A10=1 + GDN=1"
                  : "wy_v3 must stay disabled without Metal 4 MPP");
    p::metal_gdn_wy_v3_set_override(-1);
    expect(p::metal_gdn_wy_v3_enabled() == (has_m4 && env_wy_v3 == 1),
           "wy_v3 override=-1 must restore env default");

    // 4) Reset overrides and check real device default policy + zero-VRAM on non-Apple10.
    md::set_prefill_a10_for_test(-1, -1, false);
    p::metal_prefill_a10_gdn_set_override(-1);
    p::metal_gdn_wy_v3_set_override(-1);

    if (!is_a10) {
        expect(!p::metal_prefill_a10_gdn_enabled(),
               "non-Apple10: metal_prefill_a10_gdn_enabled() must be false even with STRATA_METAL_PREFILL_A10=1");
        expect(!p::metal_gdn_wy_v3_enabled(),
               "non-Apple10: metal_gdn_wy_v3_enabled() must be false");
        p::warm_gdn_mpp_v2_pipelines();
        expect(md::gdn_mpp_store_allocated_bytes() == initial_store_bytes,
               "non-Apple10: warm_gdn_mpp_v2_pipelines must allocate 0 GdnMppStore bytes");
        expect(!p::metal_gdn_mpp_v2_prefill(nullptr, 12288, nullptr, 12288, nullptr, nullptr, 64,
                                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                            128, 32, 16, 64, 1e-6f, true, s),
               "non-Apple10: metal_gdn_mpp_v2_prefill must return false");
        expect(md::gdn_mpp_store_allocated_bytes() == initial_store_bytes,
               "non-Apple10: GdnMppStore must remain 0 extra bytes after policy checks");
    } else {
        const bool expected_env = has_m4 && (env_master == 1) && (env_gdn != 0);
        expect(p::metal_prefill_a10_gdn_enabled() == expected_env,
               "Apple10: default metal_prefill_a10_gdn_enabled() must match has_m4 && PREFILL_A10 && (GDN != 0)");
        expect(p::metal_gdn_wy_v3_enabled() == (expected_env && env_wy_v3 == 1),
               "Apple10: default metal_gdn_wy_v3_enabled() must match GDN && (WY_V3 == 1)");
    }

    // 5) Verify v2 workspace eliminates s_chunks and V3 adds 0 extra workspace bytes.
    p::metal_gdn_wy_v3_set_override(0);
    const size_t v2_ws = md::gdn_mpp_v2_work_bytes(2048, 32, 16);
    p::metal_gdn_wy_v3_set_override(1);
    const size_t v3_ws = md::gdn_mpp_v2_work_bytes(2048, 32, 16);
    p::metal_gdn_wy_v3_set_override(-1);
    const size_t legacy_schunk = 32ULL * 32ULL * 16384ULL * 2ULL;  // 32 MiB
    const size_t legacy_total = v2_ws + legacy_schunk;
    expect(v2_ws > 0 && v2_ws < legacy_total, "v2 scratch must eliminate s_chunks (32 MiB saving at n=2048)");
    expect(v3_ws == v2_ws, "wy_v3 must require 0 extra workspace bytes");

    if (bad == 0) {
        std::printf("PASS policy & zero-VRAM gates (is_apple10=%d, v2_ws_2048=%.2f MiB vs legacy %.2f MiB, "
                    "store_bytes=%zu)\n",
                    int(is_a10), double(v2_ws) / (1024.0 * 1024.0), double(legacy_total) / (1024.0 * 1024.0),
                    md::gdn_mpp_store_allocated_bytes());
    }
    return bad;
}

struct CaseSpec {
    const char* name;
    int rows;
    int k_heads;
    int v_heads;
    bool strided;
    bool sigmoid_gate;
    bool extreme_decay;
    uint32_t seed;
};

int run_parity_case(g::Stream s, const CaseSpec& tc) {
    constexpr int kDim = 128;
    const int conv_dim = (2 * tc.k_heads + tc.v_heads) * kDim;
    const int d_inner = tc.v_heads * kDim;
    const int qkv_stride = tc.strided ? (conv_dim + d_inner) : conv_dim;
    const int z_stride = tc.strided ? (conv_dim + d_inner) : d_inner;
    const int ab_stride = tc.strided ? (2 * tc.v_heads) : tc.v_heads;
    const float eps = 1e-6f;

    std::mt19937 rng(tc.seed);
    std::vector<float> h_qkv_gate;
    std::vector<float> h_proj;
    std::vector<float> h_z;
    if (tc.strided) {
        h_qkv_gate = rand_vec(size_t(tc.rows) * size_t(conv_dim + d_inner), rng, -1.2f, 1.2f);
    } else {
        h_proj = rand_vec(size_t(tc.rows) * size_t(conv_dim), rng, -1.2f, 1.2f);
        h_z = rand_vec(size_t(tc.rows) * size_t(d_inner), rng, -1.5f, 1.5f);
    }

    std::vector<float> h_ba;
    std::vector<float> h_alpha;
    std::vector<float> h_beta;
    if (tc.strided) {
        h_ba = rand_vec(size_t(tc.rows) * size_t(2 * tc.v_heads), rng, -2.0f, 2.0f);
        if (tc.extreme_decay) {
            for (int t = 0; t < tc.rows; ++t) {
                for (int h = 0; h < tc.v_heads; ++h) {
                    if (h % 2 == 0) {
                        h_ba[size_t(t) * size_t(2 * tc.v_heads) + size_t(tc.v_heads + h)] = (t % 7 == 0) ? 22.0f : 3.5f;
                    }
                }
            }
        }
    } else {
        h_alpha = rand_vec(size_t(tc.rows) * size_t(tc.v_heads), rng, -2.0f, 2.0f);
        h_beta = rand_vec(size_t(tc.rows) * size_t(tc.v_heads), rng, -2.0f, 2.0f);
        if (tc.extreme_decay) {
            for (int t = 0; t < tc.rows; ++t) {
                for (int h = 0; h < tc.v_heads; ++h) {
                    if (h % 2 == 0) h_alpha[size_t(t) * size_t(tc.v_heads) + size_t(h)] = (t % 7 == 0) ? 22.0f : 3.5f;
                }
            }
        }
    }

    auto h_conv_w = rand_vec(size_t(conv_dim) * 4ULL, rng, -0.5f, 0.5f);
    auto h_past0 = rand_vec(size_t(conv_dim) * 3ULL, rng, -1.0f, 1.0f);
    auto h_dt = rand_vec(size_t(tc.v_heads), rng, -0.8f, 0.8f);
    auto h_a_vec = rand_vec(size_t(tc.v_heads), rng, tc.extreme_decay ? -2.0f : -0.6f, -0.05f);
    auto h_state0 = rand_vec(size_t(tc.v_heads) * 128ULL * 128ULL, rng, -0.4f, 0.4f);
    auto h_o_norm = rand_vec(128ULL, rng, 0.5f, 1.6f);

    Buffer d_conv_w(h_conv_w);
    Buffer d_dt(h_dt);
    Buffer d_a_vec(h_a_vec);
    Buffer d_o_norm(h_o_norm);

    Buffer d_qkv_gate(tc.strided ? h_qkv_gate : std::vector<float>(1, 0.0f));
    Buffer d_proj_in(tc.strided ? std::vector<float>(1, 0.0f) : h_proj);
    Buffer d_z_in(tc.strided ? std::vector<float>(1, 0.0f) : h_z);
    Buffer d_ba(tc.strided ? h_ba : std::vector<float>(1, 0.0f));
    Buffer d_alpha_in(tc.strided ? std::vector<float>(1, 0.0f) : h_alpha);
    Buffer d_beta_in(tc.strided ? std::vector<float>(1, 0.0f) : h_beta);

    // ---- Reference path: q4_split_2d (when strided) + conv4_silu + gdn_step[_sigmoid] ----
    Buffer d_proj_ref(size_t(tc.rows) * size_t(conv_dim) * sizeof(float));
    Buffer d_z_ref(size_t(tc.rows) * size_t(d_inner) * sizeof(float));
    Buffer d_qkv_ref(size_t(tc.rows) * size_t(conv_dim) * sizeof(float));
    Buffer d_alpha_ref(size_t(tc.rows) * size_t(tc.v_heads) * sizeof(float));
    Buffer d_beta_ref(size_t(tc.rows) * size_t(tc.v_heads) * sizeof(float));
    Buffer d_past_ref(h_past0);
    Buffer d_state_ref(h_state0);
    Buffer d_out_ref(size_t(tc.rows) * size_t(d_inner) * sizeof(float));

    const float* ref_proj_ptr = nullptr;
    const float* ref_z_ptr = nullptr;
    if (tc.strided) {
        p::q4_split_2d(d_qkv_gate.as(), d_proj_ref.as(), d_z_ref.as(), conv_dim, d_inner, tc.rows, s);
        p::q4_split_2d(d_ba.as(), d_beta_ref.as(), d_alpha_ref.as(), tc.v_heads, tc.v_heads, tc.rows, s);
        ref_proj_ptr = d_proj_ref.as();
        ref_z_ptr = d_z_ref.as();
    } else {
        ck(g::memcpy_sync(d_alpha_ref.ptr, h_alpha.data(), h_alpha.size() * sizeof(float), g::kHostToDevice));
        ck(g::memcpy_sync(d_beta_ref.ptr, h_beta.data(), h_beta.size() * sizeof(float), g::kHostToDevice));
        ref_proj_ptr = d_proj_in.as();
        ref_z_ptr = d_z_in.as();
    }

    p::conv4_silu(ref_proj_ptr, d_past_ref.as(), d_conv_w.as(), d_qkv_ref.as(), conv_dim, tc.rows, s);
    if (tc.sigmoid_gate) {
        p::gdn_step_sigmoid(d_qkv_ref.as(), d_alpha_ref.as(), d_beta_ref.as(), d_dt.as(), d_a_vec.as(),
                            d_state_ref.as(), ref_z_ptr, d_o_norm.as(), d_out_ref.as(),
                            kDim, tc.v_heads, tc.k_heads, tc.rows, eps, s);
    } else {
        p::gdn_step(d_qkv_ref.as(), d_alpha_ref.as(), d_beta_ref.as(), d_dt.as(), d_a_vec.as(),
                    d_state_ref.as(), ref_z_ptr, d_o_norm.as(), d_out_ref.as(),
                    kDim, tc.v_heads, tc.k_heads, tc.rows, eps, s);
    }
    ck(g::stream_synchronize(s));

    // ---- Candidate path: gdn_mpp_v2_prefill_raw (0xFF poisoned out & work!) ----
    const size_t work_b = md::gdn_mpp_v2_work_bytes(tc.rows, tc.v_heads, tc.k_heads);
    Buffer d_work(work_b);
    Buffer d_past_got(h_past0);
    Buffer d_state_got(h_state0);
    Buffer d_out_got(size_t(tc.rows) * size_t(d_inner) * sizeof(float));
    poison_buffer(d_work, work_b);
    poison_buffer(d_out_got, size_t(tc.rows) * size_t(d_inner) * sizeof(float));

    const float* qkv_src = tc.strided ? d_qkv_gate.as() : d_proj_in.as();
    const float* z_src = tc.strided ? (d_qkv_gate.as() + conv_dim) : d_z_in.as();
    const float* a_src = tc.strided ? (d_ba.as() + tc.v_heads) : d_alpha_in.as();
    const float* b_src = tc.strided ? d_ba.as() : d_beta_in.as();

    const bool ok = md::gdn_mpp_v2_prefill_raw(qkv_src, qkv_stride, z_src, z_stride, a_src, b_src, ab_stride,
                                               d_conv_w.as(), d_past_got.as(), d_dt.as(), d_a_vec.as(),
                                               d_state_got.as(), d_o_norm.as(), d_out_got.as(),
                                               d_work.ptr, work_b,
                                               kDim, tc.v_heads, tc.k_heads, tc.rows, eps, tc.sigmoid_gate, s);
    if (!ok) {
        std::printf("FAIL %s: gdn_mpp_v2_prefill_raw returned false\n", tc.name);
        return 1;
    }
    ck(g::stream_synchronize(s));

    auto got_out = d_out_got.read<float>(size_t(tc.rows) * size_t(d_inner));
    auto ref_out = d_out_ref.read<float>(size_t(tc.rows) * size_t(d_inner));
    auto got_state = d_state_got.read<float>(size_t(tc.v_heads) * 128ULL * 128ULL);
    auto ref_state = d_state_ref.read<float>(size_t(tc.v_heads) * 128ULL * 128ULL);
    auto got_past = d_past_got.read<float>(size_t(conv_dim) * 3ULL);
    auto ref_past = d_past_ref.read<float>(size_t(conv_dim) * 3ULL);

    int bad = 0;
    char lbl[192];
    std::snprintf(lbl, sizeof(lbl), "%s [past]", tc.name);
    bad += check_accuracy(got_past, ref_past, lbl, 1e-6, 0.999999, 1e-6);
    std::snprintf(lbl, sizeof(lbl), "%s [gated_out]", tc.name);
    bad += check_accuracy(got_out, ref_out, lbl, 2e-3, 0.99995);
    std::snprintf(lbl, sizeof(lbl), "%s [state]", tc.name);
    bad += check_accuracy(got_state, ref_state, lbl, 2e-3, 0.99995);

    if (bad == 0) {
        const auto so = compute_accuracy(got_out, ref_out);
        const auto ss = compute_accuracy(got_state, ref_state);
        const auto sp = compute_accuracy(got_past, ref_past);
        std::printf("PASS %-36s out(rel=%.2e cos=%.6f) state(rel=%.2e cos=%.6f) past(max=%.1e)\n",
                    tc.name, so.rel_l2, so.cos_sim, ss.rel_l2, ss.cos_sim, sp.max_abs);
    }
    return bad;
}

int test_fp16_out_parity(g::Stream s) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL fp16_out: %s\n", msg);
            ++bad;
        }
    };

    const size_t initial_store_bytes = md::gdn_mpp_store_allocated_bytes();
    PolicyOverrideGuard guard;

    // 1) Default policy check (when env is unset, fp16_out must default to false) + override gating.
    const char* fp16_env = std::getenv("STRATA_METAL_GDN_V2_FP16_OUT");
    const bool fp16_env_set = (fp16_env != nullptr && *fp16_env != '\0');
    if (!fp16_env_set) {
        expect(!p::metal_gdn_mpp_v2_fp16_out_enabled(),
               "default metal_gdn_mpp_v2_fp16_out_enabled() must be false when env is unset");
    }

    md::set_prefill_a10_for_test(1, -1, true);
    p::metal_prefill_a10_gdn_set_override(1);
    p::metal_gdn_mpp_v2_fp16_out_set_override(0);
    expect(!p::metal_gdn_mpp_v2_fp16_out_enabled(), "fp16_out override=0 must disable");
    expect(!p::metal_gdn_mpp_v2_prefill_h16(nullptr, 12288, nullptr, 12288, nullptr, nullptr, 64,
                                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                            128, 32, 16, 65, 1e-6f, true, s),
           "disabled metal_gdn_mpp_v2_prefill_h16 must return false");
    p::metal_prefill_a10_gdn_set_override(0);
    p::metal_gdn_mpp_v2_fp16_out_set_override(1);
    expect(!p::metal_gdn_mpp_v2_fp16_out_enabled(), "PREFILL_A10_GDN=0 must disable fp16_out even with override=1");
    p::metal_prefill_a10_gdn_set_override(1);
    expect(p::metal_gdn_mpp_v2_fp16_out_enabled(), "forced PREFILL_A10=1 + GDN=1 + fp16_out=1 must enable");

    // 2) Element-wise FP16 vs FP32 parity (strided Qwen4 shape, full chunk + tail row) for sigmoid and SiLU gates,
    //    plus misaligned out_ptr safety checks (must return false without touching memory or GdnMppStore).
    constexpr int kDim = 128;
    constexpr int kKh = 16;
    constexpr int kVh = 32;
    constexpr int kRows = 65;
    constexpr int kConvDim = (2 * kKh + kVh) * kDim;
    constexpr int kInner = kVh * kDim;
    constexpr int kQkvStride = kConvDim + kInner;
    constexpr int kAbStride = 2 * kVh;
    constexpr float eps = 1e-6f;
    const size_t n_out = size_t(kRows) * size_t(kInner);
    const size_t out_h_bytes = n_out * sizeof(uint16_t);
    const size_t work_b = md::gdn_mpp_v2_work_bytes(kRows, kVh, kKh);

    Buffer d_work(work_b);
    Buffer d_out_f32(n_out * sizeof(float));
    Buffer d_out_h(out_h_bytes);
    Buffer d_out_h_f32(n_out * sizeof(float));
    Buffer d_out_h_guard(out_h_bytes + 16);

    for (bool sigmoid_gate : {true, false}) {
        const int bad_before = bad;
        const char* gate_name = sigmoid_gate ? "sigmoid" : "silu";
        std::mt19937 rng(sigmoid_gate ? 0xF16001u : 0xF16002u);
        auto h_qg = rand_vec(size_t(kRows) * size_t(kQkvStride), rng, -1.2f, 1.2f);
        auto h_ba = rand_vec(size_t(kRows) * size_t(kAbStride), rng, -2.0f, 2.0f);
        auto h_conv_w = rand_vec(size_t(kConvDim) * 4ULL, rng, -0.5f, 0.5f);
        auto h_past0 = rand_vec(size_t(kConvDim) * 3ULL, rng, -1.0f, 1.0f);
        auto h_dt = rand_vec(kVh, rng, -0.8f, 0.8f);
        auto h_a_vec = rand_vec(kVh, rng, -0.6f, -0.05f);
        auto h_state0 = rand_vec(size_t(kVh) * 128ULL * 128ULL, rng, -0.4f, 0.4f);
        auto h_o_norm = rand_vec(128ULL, rng, 0.5f, 1.6f);

        Buffer d_qg(h_qg), d_ba(h_ba), d_conv_w(h_conv_w), d_dt(h_dt), d_a_vec(h_a_vec), d_o_norm(h_o_norm);
        Buffer d_past_f32(h_past0), d_state_f32(h_state0);
        Buffer d_past_h(h_past0), d_state_h(h_state0);

        const float* qkv_src = d_qg.as();
        const float* z_src = d_qg.as() + kConvDim;
        const float* a_src = d_ba.as() + kVh;
        const float* b_src = d_ba.as();

        if (sigmoid_gate) {
            for (size_t mis_off : {size_t(2), size_t(4)}) {
                poison_buffer(d_out_h_guard, out_h_bytes + 16);
                void* mis_ptr = static_cast<uint8_t*>(d_out_h_guard.ptr) + mis_off;
                expect((reinterpret_cast<uintptr_t>(mis_ptr) & 7u) != 0u,
                       "misaligned test pointer must not be 8-byte aligned");
                const bool raw_ok = md::gdn_mpp_v2_prefill_h16_raw(
                    qkv_src, kQkvStride, z_src, kQkvStride, a_src, b_src, kAbStride,
                    d_conv_w.as(), d_past_h.as(), d_dt.as(), d_a_vec.as(), d_state_h.as(),
                    d_o_norm.as(), mis_ptr, d_work.ptr, work_b,
                    kDim, kVh, kKh, kRows, eps, true, s);
                expect(!raw_ok, "gdn_mpp_v2_prefill_h16_raw must reject non-8-byte-aligned out_ptr");
                const bool pub_ok = p::metal_gdn_mpp_v2_prefill_h16(
                    qkv_src, kQkvStride, z_src, kQkvStride, a_src, b_src, kAbStride,
                    d_conv_w.as(), d_past_h.as(), d_dt.as(), d_a_vec.as(), d_state_h.as(),
                    d_o_norm.as(), mis_ptr, kDim, kVh, kKh, kRows, eps, true, s);
                expect(!pub_ok, "metal_gdn_mpp_v2_prefill_h16 must reject non-8-byte-aligned out_ptr");
                ck(g::stream_synchronize(s));
                auto guard_bytes = d_out_h_guard.read<uint8_t>(out_h_bytes + 16);
                const bool untouched = std::all_of(guard_bytes.begin(), guard_bytes.end(),
                                                   [](uint8_t v) { return v == 0xFFu; });
                expect(untouched, "misaligned h16 call must not write out_ptr buffer");
            }
        }

        poison_buffer(d_work, work_b);
        poison_buffer(d_out_f32, n_out * sizeof(float));
        const bool ok_f32 = md::gdn_mpp_v2_prefill_raw(
            qkv_src, kQkvStride, z_src, kQkvStride, a_src, b_src, kAbStride,
            d_conv_w.as(), d_past_f32.as(), d_dt.as(), d_a_vec.as(), d_state_f32.as(),
            d_o_norm.as(), d_out_f32.as(), d_work.ptr, work_b,
            kDim, kVh, kKh, kRows, eps, sigmoid_gate, s);
        if (!ok_f32) {
            std::printf("FAIL fp16_out [%s]: gdn_mpp_v2_prefill_raw returned false\n", gate_name);
            return bad + 1;
        }
        ck(g::stream_synchronize(s));

        poison_buffer(d_work, work_b);
        poison_buffer(d_out_h, out_h_bytes);
        const bool ok_h16 = md::gdn_mpp_v2_prefill_h16_raw(
            qkv_src, kQkvStride, z_src, kQkvStride, a_src, b_src, kAbStride,
            d_conv_w.as(), d_past_h.as(), d_dt.as(), d_a_vec.as(), d_state_h.as(),
            d_o_norm.as(), d_out_h.ptr, d_work.ptr, work_b,
            kDim, kVh, kKh, kRows, eps, sigmoid_gate, s);
        if (!ok_h16) {
            std::printf("FAIL fp16_out [%s]: gdn_mpp_v2_prefill_h16_raw returned false\n", gate_name);
            return bad + 1;
        }
        p::f16_to_f32(d_out_h.as<uint16_t>(), d_out_h_f32.as(), n_out, s);
        ck(g::stream_synchronize(s));

        auto got_out = d_out_h_f32.read<float>(n_out);
        auto ref_out = d_out_f32.read<float>(n_out);
        auto got_state = d_state_h.read<float>(size_t(kVh) * 128ULL * 128ULL);
        auto ref_state = d_state_f32.read<float>(size_t(kVh) * 128ULL * 128ULL);
        auto got_past = d_past_h.read<float>(size_t(kConvDim) * 3ULL);
        auto ref_past = d_past_f32.read<float>(size_t(kConvDim) * 3ULL);

        char lbl[192];
        std::snprintf(lbl, sizeof(lbl), "fp16_out_%s [past]", gate_name);
        bad += check_accuracy(got_past, ref_past, lbl, 1e-6, 0.999999, 1e-6);
        std::snprintf(lbl, sizeof(lbl), "fp16_out_%s [state]", gate_name);
        bad += check_accuracy(got_state, ref_state, lbl, 1e-6, 0.999999, 1e-6);
        std::snprintf(lbl, sizeof(lbl), "fp16_out_%s [out]", gate_name);
        bad += check_accuracy(got_out, ref_out, lbl, 1e-3, 0.99999);

        size_t elem_mismatches = 0;
        double worst_elem = 0.0;
        for (size_t i = 0; i < n_out; ++i) {
            const double diff = std::fabs(double(got_out[i]) - double(ref_out[i]));
            worst_elem = std::max(worst_elem, diff);
            if (!std::isfinite(got_out[i]) || diff > 1e-3 * (1.0 + std::fabs(double(ref_out[i])))) {
                ++elem_mismatches;
            }
        }
        if (elem_mismatches != 0) {
            std::printf("FAIL fp16_out_%s [elem]: %zu mismatches (max_abs=%.3e)\n",
                        gate_name, elem_mismatches, worst_elem);
            ++bad;
        } else if (bad == bad_before) {
            const auto so = compute_accuracy(got_out, ref_out);
            std::printf("PASS fp16_out_%-7s (n=%d) out(max=%.2e rel=%.2e cos=%.6f)\n",
                        gate_name, kRows, so.max_abs, so.rel_l2, so.cos_sim);
        }
    }

    expect(md::gdn_mpp_store_allocated_bytes() == initial_store_bytes,
           "test_fp16_out_parity must not allocate GdnMppStore bytes");
    return bad;
}

void cpu_gdn_reference(const std::vector<float>& qg, int qkv_stride, int z_off, int z_stride,
                       const std::vector<float>& ba, int a_off, int b_off, int ab_stride,
                       const std::vector<float>& conv_w, std::vector<float>& past,
                       const std::vector<float>& dt, const std::vector<float>& a_vec,
                       std::vector<float>& state, const std::vector<float>& o_norm,
                       std::vector<float>& out,
                       int v_heads, int k_heads, int rows, float eps, bool sigmoid_gate) {
    constexpr int kDim = 128;
    const int conv_dim = (2 * k_heads + v_heads) * kDim;
    const int d_inner = v_heads * kDim;
    out.assign(size_t(rows) * size_t(d_inner), 0.0f);

    // 1) Causal 4-tap depthwise conv1d + SiLU + update past.
    std::vector<float> qkv(size_t(rows) * size_t(conv_dim), 0.0f);
    for (int ch = 0; ch < conv_dim; ++ch) {
        double p0 = past[size_t(ch) * 3 + 0];
        double p1 = past[size_t(ch) * 3 + 1];
        double p2 = past[size_t(ch) * 3 + 2];
        const double w0 = conv_w[size_t(ch) * 4 + 0];
        const double w1 = conv_w[size_t(ch) * 4 + 1];
        const double w2 = conv_w[size_t(ch) * 4 + 2];
        const double w3 = conv_w[size_t(ch) * 4 + 3];
        for (int t = 0; t < rows; ++t) {
            const double x = qg[size_t(t) * size_t(qkv_stride) + size_t(ch)];
            double y = p0 * w0 + p1 * w1 + p2 * w2 + x * w3;
            p0 = p1;
            p1 = p2;
            p2 = x;
            const double ny = std::clamp(-y, -80.0, 80.0);
            y = y / (1.0 + std::exp(ny));
            qkv[size_t(t) * size_t(conv_dim) + size_t(ch)] = float(y);
        }
        past[size_t(ch) * 3 + 0] = float(p0);
        past[size_t(ch) * 3 + 1] = float(p1);
        past[size_t(ch) * 3 + 2] = float(p2);
    }

    // 2) Q/K L2-norm (Q scaled by 1/sqrt(128)).
    const double inv_sqrt_d = 1.0 / std::sqrt(double(kDim));
    for (int t = 0; t < rows; ++t) {
        float* row = qkv.data() + size_t(t) * size_t(conv_dim);
        for (int hk = 0; hk < k_heads; ++hk) {
            double ss_q = 0.0;
            double ss_k = 0.0;
            float* q = row + size_t(hk) * kDim;
            float* k = row + size_t(k_heads + hk) * kDim;
            for (int d = 0; d < kDim; ++d) {
                ss_q += double(q[d]) * double(q[d]);
                ss_k += double(k[d]) * double(k[d]);
            }
            const double iq = inv_sqrt_d / std::sqrt(ss_q + double(eps));
            const double ik = 1.0 / std::sqrt(ss_k + double(eps));
            for (int d = 0; d < kDim; ++d) {
                q[d] = float(double(q[d]) * iq);
                k[d] = float(double(k[d]) * ik);
            }
        }
    }

    // 3) Sequential delta-rule recurrence + per-head RMSNorm + gate.
    std::vector<double> oraw(kDim);
    for (int h = 0; h < v_heads; ++h) {
        const int hk = h % k_heads;
        std::vector<double> S(kDim * kDim);
        for (int i = 0; i < kDim * kDim; ++i) {
            S[i] = double(state[size_t(h) * kDim * kDim + size_t(i)]);
        }
        for (int t = 0; t < rows; ++t) {
            const float* row = qkv.data() + size_t(t) * size_t(conv_dim);
            const float* q = row + size_t(hk) * kDim;
            const float* k = row + size_t(k_heads + hk) * kDim;
            const float* v = row + size_t(2 * k_heads + h) * kDim;

            const double g_raw = double(ba[size_t(t) * size_t(ab_stride) + size_t(a_off + h)]) + double(dt[h]);
            const double gv = (g_raw > 20.0 ? g_raw : std::log(1.0 + std::exp(g_raw))) * double(a_vec[h]);
            const double decay = std::exp(gv);
            const double bv = 1.0 / (1.0 + std::exp(-double(ba[size_t(t) * size_t(ab_stride) + size_t(b_off + h)])));

            for (int vi = 0; vi < kDim; ++vi) {
                double* s_row = S.data() + vi * kDim;
                double dot_sk = 0.0;
                for (int ki = 0; ki < kDim; ++ki) {
                    s_row[ki] *= decay;
                    dot_sk += s_row[ki] * double(k[ki]);
                }
                const double dv = bv * (double(v[vi]) - dot_sk);
                double dot_sq = 0.0;
                for (int ki = 0; ki < kDim; ++ki) {
                    s_row[ki] += dv * double(k[ki]);
                    dot_sq += s_row[ki] * double(q[ki]);
                }
                oraw[vi] = dot_sq;
            }

            double ss = 0.0;
            for (int vi = 0; vi < kDim; ++vi) ss += oraw[vi] * oraw[vi];
            const double inv = 1.0 / std::sqrt(ss / double(kDim) + double(eps));
            for (int vi = 0; vi < kDim; ++vi) {
                const double zv = double(qg[size_t(t) * size_t(z_stride) + size_t(z_off + h * kDim + vi)]);
                const double g = sigmoid_gate ? (1.0 / (1.0 + std::exp(-zv))) : (zv / (1.0 + std::exp(-zv)));
                out[size_t(t) * size_t(d_inner) + size_t(h * kDim + vi)] =
                    float(oraw[vi] * inv * double(o_norm[vi]) * g);
            }
        }
        for (int i = 0; i < kDim * kDim; ++i) {
            state[size_t(h) * kDim * kDim + size_t(i)] = float(S[i]);
        }
    }
}

int test_wy_v3_parity(g::Stream s, const md::MetalHwTopo& topo) {
    int bad = 0;
    PolicyOverrideGuard guard;
    const size_t initial_store_bytes = md::gdn_mpp_store_allocated_bytes();
    const bool hw_bf16 = topo.is_apple10 || topo.gpu_gen >= 15;

    // 1) Compile & max_threads >= 128 check for V3 FP32 and V2/V3 BF16 pipelines (fast_math=false).
    {
        const std::string& src = md::gdn_mpp_v2_source();
        std::string err;
        auto* p3 = g::metal::pipeline("poly_gdn_mpp_v2", src.c_str(),
                                      "poly_a10_gdn_wy_state_scan_v3", err, /*fast_math=*/false);
        if (!p3 || g::metal::max_threads(p3) < 128u) {
            std::printf("FAIL wy_v3 compile: poly_a10_gdn_wy_state_scan_v3 p=%p max_t=%u err=%s\n",
                        static_cast<void*>(p3), p3 ? g::metal::max_threads(p3) : 0u, err.c_str());
            return 1;
        }
        if (hw_bf16) {
            const std::string bf16_src = std::string("#define STRATA_GDN_BF16 1\n") + src;
            err.clear();
            auto* p2b = g::metal::pipeline("poly_gdn_mpp_v2_bf16", bf16_src.c_str(),
                                           "poly_a10_gdn_wy_state_scan_v2_bf16", err, /*fast_math=*/false);
            if (!p2b || g::metal::max_threads(p2b) < 128u) {
                std::printf("FAIL wy_v3 compile: poly_a10_gdn_wy_state_scan_v2_bf16 p=%p max_t=%u err=%s\n",
                            static_cast<void*>(p2b), p2b ? g::metal::max_threads(p2b) : 0u, err.c_str());
                return 1;
            }
            err.clear();
            auto* p3b = g::metal::pipeline("poly_gdn_mpp_v2_bf16", bf16_src.c_str(),
                                           "poly_a10_gdn_wy_state_scan_v3_bf16", err, /*fast_math=*/false);
            if (!p3b || g::metal::max_threads(p3b) < 128u) {
                std::printf("FAIL wy_v3 compile: poly_a10_gdn_wy_state_scan_v3_bf16 p=%p max_t=%u err=%s\n",
                            static_cast<void*>(p3b), p3b ? g::metal::max_threads(p3b) : 0u, err.c_str());
                return 1;
            }
        }
        std::printf("PASS wy_v3 compile-check: v3 (max_threads=%u)%s\n",
                    g::metal::max_threads(p3), hw_bf16 ? " + v2_bf16 + v3_bf16" : " (bf16 skipped)");
    }

    struct V3CaseSpec {
        const char* name;
        int rows;
        int k_heads;
        int v_heads;
        bool sigmoid_gate;
        bool state_bf16;
        bool out_h16;
        bool check_cpu_ref;
        uint32_t seed;
    };

    const V3CaseSpec cases[] = {
        {"v3_qwen4_n16_f32_f32_sig",    16,  16, 32, true,  false, false, false, 3001},
        {"v3_qwen4_n63_f32_f32_sig",    63,  16, 32, true,  false, false, false, 3002},
        {"v3_qwen4_n64_f32_f32_sig",    64,  16, 32, true,  false, false, false, 3003},
        {"v3_qwen4_n65_f32_f32_sig",    65,  16, 32, true,  false, false, false, 3004},
        {"v3_qwen4_n130_f32_f32_sig",   130, 16, 32, true,  false, false, false, 3005},
        {"v3_qwen4_n512_f32_f32_sig",   512, 16, 32, true,  false, false, false, 3006},
        {"v3_qwen4_n65_f32_h16_sig",    65,  16, 32, true,  false, true,  false, 3007},
        {"v3_qwen4_n130_f32_f32_silu",  130, 16, 32, false, false, false, false, 3008},
        {"v3_qwen4_n65_f32_h16_silu",   65,  16, 32, false, false, true,  false, 3009},
        {"v3_qwen4_n65_bf16_f32_sig",   65,  16, 32, true,  true,  false, false, 3010},
        {"v3_qwen4_n130_bf16_h16_sig",  130, 16, 32, true,  true,  true,  false, 3011},
        {"v3_qwen4_n512_bf16_f32_silu", 512, 16, 32, false, true,  false, false, 3012},
        {"v3_gqa8x4_n16_f32_f32_sig",   16,  4,  8,  true,  false, false, true,  3013},
        {"v3_gqa8x4_n63_bf16_h16_silu", 63,  4,  8,  false, true,  true,  false, 3014},
        {"v3_gqa8x4_n64_f32_f32_silu",  64,  4,  8,  false, false, false, true,  3015},
        {"v3_gqa8x4_n65_f32_f32_sig",   65,  4,  8,  true,  false, false, true,  3016},
        {"v3_gqa8x4_n130_bf16_f32_sig", 130, 4,  8,  true,  true,  false, true,  3017},
        {"v3_gqa8x4_n512_f32_h16_sig",  512, 4,  8,  true,  false, true,  false, 3018},
    };

    constexpr int kDim = 128;
    constexpr float eps = 1e-6f;

    for (const auto& tc : cases) {
        if (tc.state_bf16 && !hw_bf16) continue;
        const int bad_before = bad;
        const int conv_dim = (2 * tc.k_heads + tc.v_heads) * kDim;
        const int d_inner = tc.v_heads * kDim;
        const int qkv_stride = conv_dim + d_inner;
        const int ab_stride = 2 * tc.v_heads;
        const size_t n_out = size_t(tc.rows) * size_t(d_inner);
        const size_t n_state = size_t(tc.v_heads) * 128ULL * 128ULL;
        const size_t state_bytes = n_state * (tc.state_bf16 ? sizeof(uint16_t) : sizeof(float));
        const size_t out_bytes = n_out * (tc.out_h16 ? sizeof(uint16_t) : sizeof(float));
        const size_t work_b = md::gdn_mpp_v2_work_bytes(tc.rows, tc.v_heads, tc.k_heads);

        std::mt19937 rng(tc.seed);
        auto h_qg = rand_vec(size_t(tc.rows) * size_t(qkv_stride), rng, -1.2f, 1.2f);
        auto h_ba = rand_vec(size_t(tc.rows) * size_t(ab_stride), rng, -2.0f, 2.0f);
        auto h_conv_w = rand_vec(size_t(conv_dim) * 4ULL, rng, -0.5f, 0.5f);
        auto h_past0 = rand_vec(size_t(conv_dim) * 3ULL, rng, -1.0f, 1.0f);
        auto h_dt = rand_vec(size_t(tc.v_heads), rng, -0.8f, 0.8f);
        auto h_a_vec = rand_vec(size_t(tc.v_heads), rng, -0.6f, -0.05f);
        auto h_state0 = rand_vec(n_state, rng, -0.4f, 0.4f);
        auto h_o_norm = rand_vec(128ULL, rng, 0.5f, 1.6f);
        std::vector<uint16_t> h_state0_bf16;
        if (tc.state_bf16) h_state0_bf16 = pack_bf16_vec(h_state0);

        Buffer d_qg(h_qg), d_ba(h_ba), d_conv_w(h_conv_w), d_dt(h_dt), d_a_vec(h_a_vec), d_o_norm(h_o_norm);
        Buffer d_work(work_b);
        Buffer d_past_v2(h_past0), d_past_v3(h_past0);
        Buffer d_state_v2(state_bytes), d_state_v3(state_bytes);
        if (tc.state_bf16) {
            d_state_v2.put(h_state0_bf16.data(), state_bytes);
            d_state_v3.put(h_state0_bf16.data(), state_bytes);
        } else {
            d_state_v2.put(h_state0.data(), state_bytes);
            d_state_v3.put(h_state0.data(), state_bytes);
        }
        Buffer d_out_v2(out_bytes), d_out_v3(out_bytes);
        Buffer d_out_v2_f32(tc.out_h16 ? n_out * sizeof(float) : 4ULL);
        Buffer d_out_v3_f32(tc.out_h16 ? n_out * sizeof(float) : 4ULL);

        const float* qkv_src = d_qg.as();
        const float* z_src = d_qg.as() + conv_dim;
        const float* a_src = d_ba.as() + tc.v_heads;
        const float* b_src = d_ba.as();

        auto run_mode = [&](int v3_mode, Buffer& d_past, Buffer& d_state, Buffer& d_out) -> bool {
            p::metal_gdn_wy_v3_set_override(v3_mode);
            poison_buffer(d_work, work_b);
            poison_buffer(d_out, out_bytes);
            if (tc.out_h16) {
                return md::gdn_mpp_v2_prefill_h16_raw(
                    qkv_src, qkv_stride, z_src, qkv_stride, a_src, b_src, ab_stride,
                    d_conv_w.as(), d_past.as(), d_dt.as(), d_a_vec.as(), d_state.as(),
                    d_o_norm.as(), d_out.ptr, d_work.ptr, work_b,
                    kDim, tc.v_heads, tc.k_heads, tc.rows, eps, tc.sigmoid_gate, s, tc.state_bf16);
            }
            return md::gdn_mpp_v2_prefill_raw(
                qkv_src, qkv_stride, z_src, qkv_stride, a_src, b_src, ab_stride,
                d_conv_w.as(), d_past.as(), d_dt.as(), d_a_vec.as(), d_state.as(),
                d_o_norm.as(), d_out.as(), d_work.ptr, work_b,
                kDim, tc.v_heads, tc.k_heads, tc.rows, eps, tc.sigmoid_gate, s, tc.state_bf16);
        };

        const bool ok_v2 = run_mode(0, d_past_v2, d_state_v2, d_out_v2);
        ck(g::stream_synchronize(s));
        const bool ok_v3 = run_mode(1, d_past_v3, d_state_v3, d_out_v3);
        p::metal_gdn_wy_v3_set_override(-1);
        if (!ok_v2 || !ok_v3) {
            std::printf("FAIL %s: ok_v2=%d ok_v3=%d\n", tc.name, int(ok_v2), int(ok_v3));
            ++bad;
            continue;
        }
        if (tc.out_h16) {
            p::f16_to_f32(d_out_v2.as<uint16_t>(), d_out_v2_f32.as(), n_out, s);
            p::f16_to_f32(d_out_v3.as<uint16_t>(), d_out_v3_f32.as(), n_out, s);
        }
        ck(g::stream_synchronize(s));

        auto out_v2 = tc.out_h16 ? d_out_v2_f32.read<float>(n_out) : d_out_v2.read<float>(n_out);
        auto out_v3 = tc.out_h16 ? d_out_v3_f32.read<float>(n_out) : d_out_v3.read<float>(n_out);
        auto st_v2 = tc.state_bf16 ? unpack_bf16_vec(d_state_v2.read<uint16_t>(n_state)) : d_state_v2.read<float>(n_state);
        auto st_v3 = tc.state_bf16 ? unpack_bf16_vec(d_state_v3.read<uint16_t>(n_state)) : d_state_v3.read<float>(n_state);
        auto past_v2 = d_past_v2.read<float>(size_t(conv_dim) * 3ULL);
        auto past_v3 = d_past_v3.read<float>(size_t(conv_dim) * 3ULL);

        char lbl[192];
        std::snprintf(lbl, sizeof(lbl), "%s [vs V2 past]", tc.name);
        bad += check_accuracy(past_v3, past_v2, lbl, 1e-6, 0.999999, 1e-6);
        std::snprintf(lbl, sizeof(lbl), "%s [vs V2 out]", tc.name);
        bad += check_accuracy(out_v3, out_v2, lbl, 1e-4, 0.99999);
        std::snprintf(lbl, sizeof(lbl), "%s [vs V2 state]", tc.name);
        bad += check_accuracy(st_v3, st_v2, lbl, 1e-5, 0.999999);

        if (tc.check_cpu_ref) {
            std::vector<float> cpu_past = h_past0;
            std::vector<float> cpu_state = tc.state_bf16 ? unpack_bf16_vec(h_state0_bf16) : h_state0;
            std::vector<float> cpu_out;
            cpu_gdn_reference(h_qg, qkv_stride, conv_dim, qkv_stride,
                              h_ba, tc.v_heads, 0, ab_stride,
                              h_conv_w, cpu_past, h_dt, h_a_vec, cpu_state, h_o_norm, cpu_out,
                              tc.v_heads, tc.k_heads, tc.rows, eps, tc.sigmoid_gate);
            const double out_tol = tc.state_bf16 ? 2e-2 : 2e-3;
            const double st_tol = tc.state_bf16 ? 2e-2 : 2e-3;
            const double min_cos = tc.state_bf16 ? 0.999 : 0.99995;
            std::snprintf(lbl, sizeof(lbl), "%s [vs CPU past]", tc.name);
            bad += check_accuracy(past_v3, cpu_past, lbl, 1e-6, 0.999999, 1e-6);
            std::snprintf(lbl, sizeof(lbl), "%s [vs CPU out]", tc.name);
            bad += check_accuracy(out_v3, cpu_out, lbl, out_tol, min_cos);
            std::snprintf(lbl, sizeof(lbl), "%s [vs CPU state]", tc.name);
            bad += check_accuracy(st_v3, cpu_state, lbl, st_tol, min_cos);
        }

        if (bad == bad_before) {
            const auto so = compute_accuracy(out_v3, out_v2);
            const auto ss = compute_accuracy(st_v3, st_v2);
            std::printf("PASS %-30s vs_V2: out(rel=%.2e cos=%.7f) state(rel=%.2e cos=%.7f)%s\n",
                        tc.name, so.rel_l2, so.cos_sim, ss.rel_l2, ss.cos_sim,
                        tc.check_cpu_ref ? " [+CPU]" : "");
        }
    }

    if (md::gdn_mpp_store_allocated_bytes() != initial_store_bytes) {
        std::printf("FAIL wy_v3: test_wy_v3_parity allocated unexpected GdnMppStore bytes (%zu -> %zu)\n",
                    initial_store_bytes, md::gdn_mpp_store_allocated_bytes());
        ++bad;
    }
    return bad;
}

int test_two_call_continuity_and_public_entry(g::Stream s) {
    // Exercise the public entry point metal_gdn_mpp_v2_prefill() across two consecutive calls
    // (n1 = 65 followed by n2 = 63) reusing updated S.past and S.s!
    constexpr int kDim = 128;
    constexpr int kKh = 16;
    constexpr int kVh = 32;
    constexpr int kConvDim = (2 * kKh + kVh) * kDim;
    constexpr int kInner = kVh * kDim;
    constexpr int kN1 = 65;
    constexpr int kN2 = 63;
    constexpr float eps = 1e-6f;

    std::mt19937 rng(0x51A710u);
    auto h_qg1 = rand_vec(size_t(kN1) * size_t(kConvDim + kInner), rng, -1.0f, 1.0f);
    auto h_ba1 = rand_vec(size_t(kN1) * size_t(2 * kVh), rng, -1.8f, 1.8f);
    auto h_qg2 = rand_vec(size_t(kN2) * size_t(kConvDim + kInner), rng, -1.0f, 1.0f);
    auto h_ba2 = rand_vec(size_t(kN2) * size_t(2 * kVh), rng, -1.8f, 1.8f);
    auto h_conv_w = rand_vec(size_t(kConvDim) * 4ULL, rng, -0.4f, 0.4f);
    auto h_past0 = rand_vec(size_t(kConvDim) * 3ULL, rng, -0.8f, 0.8f);
    auto h_dt = rand_vec(kVh, rng, -0.5f, 0.5f);
    auto h_a_vec = rand_vec(kVh, rng, -0.6f, -0.05f);
    auto h_state0 = rand_vec(size_t(kVh) * 128ULL * 128ULL, rng, -0.3f, 0.3f);
    auto h_o_norm = rand_vec(128ULL, rng, 0.6f, 1.4f);

    Buffer d_qg1(h_qg1), d_ba1(h_ba1), d_qg2(h_qg2), d_ba2(h_ba2);
    Buffer d_conv_w(h_conv_w), d_dt(h_dt), d_a_vec(h_a_vec), d_o_norm(h_o_norm);

    // Reference two-call run.
    Buffer d_proj(size_t(kN1) * size_t(kConvDim) * sizeof(float));
    Buffer d_z(size_t(kN1) * size_t(kInner) * sizeof(float));
    Buffer d_qkv(size_t(kN1) * size_t(kConvDim) * sizeof(float));
    Buffer d_alpha(size_t(kN1) * size_t(kVh) * sizeof(float));
    Buffer d_beta(size_t(kN1) * size_t(kVh) * sizeof(float));
    Buffer d_past_ref(h_past0), d_state_ref(h_state0);
    Buffer d_out_ref(size_t(kN1) * size_t(kInner) * sizeof(float));

    auto run_ref_step = [&](const Buffer& qg, const Buffer& ba, int n) {
        p::q4_split_2d(qg.as(), d_proj.as(), d_z.as(), kConvDim, kInner, n, s);
        p::q4_split_2d(ba.as(), d_beta.as(), d_alpha.as(), kVh, kVh, n, s);
        p::conv4_silu(d_proj.as(), d_past_ref.as(), d_conv_w.as(), d_qkv.as(), kConvDim, n, s);
        p::gdn_step_sigmoid(d_qkv.as(), d_alpha.as(), d_beta.as(), d_dt.as(), d_a_vec.as(),
                            d_state_ref.as(), d_z.as(), d_o_norm.as(), d_out_ref.as(),
                            kDim, kVh, kKh, n, eps, s);
    };
    run_ref_step(d_qg1, d_ba1, kN1);
    run_ref_step(d_qg2, d_ba2, kN2);
    ck(g::stream_synchronize(s));

    // Candidate two-call run via public entry point for both V2 and V3 (forced on for test, restored via RAII!).
    Buffer d_past_got(h_past0), d_state_got(h_state0);
    Buffer d_out_got(size_t(kN1) * size_t(kInner) * sizeof(float));
    poison_buffer(d_out_got, size_t(kN1) * size_t(kInner) * sizeof(float));

    Buffer d_past_v3(h_past0), d_state_v3(h_state0);
    Buffer d_out_v3(size_t(kN1) * size_t(kInner) * sizeof(float));
    poison_buffer(d_out_v3, size_t(kN1) * size_t(kInner) * sizeof(float));

    bool ok1 = false, ok2 = false, ok3 = false, ok4 = false;
    {
        PolicyOverrideGuard guard;
        md::set_prefill_a10_for_test(1, -1, true);
        p::metal_prefill_a10_gdn_set_override(1);

        p::metal_gdn_wy_v3_set_override(0);
        ok1 = p::metal_gdn_mpp_v2_prefill(
            d_qg1.as(), kConvDim + kInner, d_qg1.as() + kConvDim, kConvDim + kInner,
            d_ba1.as() + kVh, d_ba1.as(), 2 * kVh, d_conv_w.as(), d_past_got.as(),
            d_dt.as(), d_a_vec.as(), d_state_got.as(), d_o_norm.as(), d_out_got.as(),
            kDim, kVh, kKh, kN1, eps, true, s);
        ok2 = p::metal_gdn_mpp_v2_prefill(
            d_qg2.as(), kConvDim + kInner, d_qg2.as() + kConvDim, kConvDim + kInner,
            d_ba2.as() + kVh, d_ba2.as(), 2 * kVh, d_conv_w.as(), d_past_got.as(),
            d_dt.as(), d_a_vec.as(), d_state_got.as(), d_o_norm.as(), d_out_got.as(),
            kDim, kVh, kKh, kN2, eps, true, s);

        p::metal_gdn_wy_v3_set_override(1);
        ok3 = p::metal_gdn_mpp_v2_prefill(
            d_qg1.as(), kConvDim + kInner, d_qg1.as() + kConvDim, kConvDim + kInner,
            d_ba1.as() + kVh, d_ba1.as(), 2 * kVh, d_conv_w.as(), d_past_v3.as(),
            d_dt.as(), d_a_vec.as(), d_state_v3.as(), d_o_norm.as(), d_out_v3.as(),
            kDim, kVh, kKh, kN1, eps, true, s);
        ok4 = p::metal_gdn_mpp_v2_prefill(
            d_qg2.as(), kConvDim + kInner, d_qg2.as() + kConvDim, kConvDim + kInner,
            d_ba2.as() + kVh, d_ba2.as(), 2 * kVh, d_conv_w.as(), d_past_v3.as(),
            d_dt.as(), d_a_vec.as(), d_state_v3.as(), d_o_norm.as(), d_out_v3.as(),
            kDim, kVh, kKh, kN2, eps, true, s);
    }

    if (!ok1 || !ok2 || !ok3 || !ok4) {
        std::printf("FAIL two-call continuity: ok1=%d ok2=%d ok3=%d ok4=%d\n",
                    int(ok1), int(ok2), int(ok3), int(ok4));
        return 1;
    }
    ck(g::stream_synchronize(s));

    auto got_out = d_out_got.read<float>(size_t(kN2) * size_t(kInner));
    auto ref_out = d_out_ref.read<float>(size_t(kN2) * size_t(kInner));
    auto got_state = d_state_got.read<float>(size_t(kVh) * 128ULL * 128ULL);
    auto ref_state = d_state_ref.read<float>(size_t(kVh) * 128ULL * 128ULL);
    auto got_past = d_past_got.read<float>(size_t(kConvDim) * 3ULL);
    auto ref_past = d_past_ref.read<float>(size_t(kConvDim) * 3ULL);
    auto v3_out = d_out_v3.read<float>(size_t(kN2) * size_t(kInner));
    auto v3_state = d_state_v3.read<float>(size_t(kVh) * 128ULL * 128ULL);
    auto v3_past = d_past_v3.read<float>(size_t(kConvDim) * 3ULL);

    int bad = 0;
    bad += check_accuracy(got_past, ref_past, "two-call [past]", 1e-6, 0.999999, 1e-6);
    bad += check_accuracy(got_out, ref_out, "two-call [gated_out]", 2e-3, 0.99995);
    bad += check_accuracy(got_state, ref_state, "two-call [state]", 2e-3, 0.99995);
    bad += check_accuracy(v3_past, got_past, "two-call V3 vs V2 [past]", 1e-6, 0.999999, 1e-6);
    bad += check_accuracy(v3_out, got_out, "two-call V3 vs V2 [gated_out]", 1e-4, 0.99999);
    bad += check_accuracy(v3_state, got_state, "two-call V3 vs V2 [state]", 1e-5, 0.999999);
    if (bad == 0) {
        const auto so = compute_accuracy(got_out, ref_out);
        const auto ss = compute_accuracy(got_state, ref_state);
        const auto sv3o = compute_accuracy(v3_out, got_out);
        const auto sv3s = compute_accuracy(v3_state, got_state);
        std::printf("PASS two-call continuity (65->63, public API): V2_vs_ref out(rel=%.2e) state(rel=%.2e) "
                    "V3_vs_V2 out(rel=%.2e) state(rel=%.2e)\n",
                    so.rel_l2, ss.rel_l2, sv3o.rel_l2, sv3s.rel_l2);
    }
    return bad;
}

int test_h16_clears_dense_i8_prequant_pending(g::Stream s) {
    // Regression check: gdn_mpp_v2_prefill_h16_raw() overwrites `out_h` (typically mqx_) and must
    // clear DenseI8XCache::prequant_pending so a subsequent Mmq::mul() never reuses stale pre-quantized INT8.
    constexpr int kDim = 128;
    constexpr int kKh = 4;
    constexpr int kVh = 8;
    constexpr int kRows = 128;
    constexpr int kNc = kVh * kDim;  // 1024
    constexpr int kNr = 256;
    constexpr int kConvDim = (2 * kKh + kVh) * kDim;
    constexpr int kQkvStride = kConvDim + kNc;
    constexpr int kAbStride = 2 * kVh;
    constexpr float kEps = 1e-6f;

    struct Restore {
        ~Restore() {
            md::set_dense_i8_mode(-1, false);
            p::set_dense_i8_x_epoch(0);
            p::invalidate_dense_i8_x_cache();
        }
    } restore;
    md::set_dense_i8_mode(2, /*force_non_a10=*/true, /*min_n=*/64, /*min_k=*/512, /*max_k=*/0);
    p::set_dense_i8_x_cache_enabled(true);
    p::set_dense_i8_x_epoch(0);

    std::mt19937 rng(0x6D1816u);
    auto h_qg = rand_vec(size_t(kRows) * size_t(kQkvStride), rng, -0.8f, 0.8f);
    auto h_ba = rand_vec(size_t(kRows) * size_t(kAbStride), rng, -1.5f, 1.5f);
    auto h_conv_w = rand_vec(size_t(kConvDim) * 4ULL, rng, -0.4f, 0.4f);
    auto h_past = rand_vec(size_t(kConvDim) * 3ULL, rng, -0.5f, 0.5f);
    auto h_dt = rand_vec(kVh, rng, -0.5f, 0.5f);
    auto h_a = rand_vec(kVh, rng, -0.6f, -0.05f);
    auto h_state = rand_vec(size_t(kVh) * 128ULL * 128ULL, rng, -0.3f, 0.3f);
    auto h_o_norm = rand_vec(128ULL, rng, 0.6f, 1.4f);

    std::vector<float> h_w_f32(size_t(kNr) * size_t(kNc), 0.1f);
    std::vector<uint8_t> h_w_q8(ggml_row_size(GGML_TYPE_Q8_0, kNc) * size_t(kNr));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_w_f32.data(), h_w_q8.data(), 0, kNr, kNc, nullptr);

    Buffer d_qg(h_qg), d_ba(h_ba), d_conv_w(h_conv_w), d_past(h_past), d_dt(h_dt), d_a(h_a);
    Buffer d_state(h_state), d_o_norm(h_o_norm);
    Buffer d_w(h_w_q8.size());
    d_w.put(h_w_q8.data(), h_w_q8.size());
    Buffer d_out_h(size_t(kRows) * size_t(kNc) * sizeof(uint16_t));
    Buffer d_y(size_t(kRows) * size_t(kNr) * sizeof(float));
    const size_t work_b = md::gdn_mpp_v2_work_bytes(kRows, kVh, kKh);
    Buffer d_work(work_b);
    p::Mmq mmq;

    // 1) Control check: prepare + commit prequant_pending WITHOUT h16 overwrite -> Mmq::mul MUST hit (+1/+0).
    {
        md::DenseI8PrequantSlot slot;
        if (!md::dense_i8_prepare_prequant_row_x(d_out_h.ptr, kRows, kNc, s, slot)) {
            std::printf("FAIL h16_prequant_clear: dense_i8_prepare_prequant_row_x failed (control)\n");
            return 1;
        }
        md::dense_i8_commit_prequant_row_x(d_out_h.ptr, kRows, kNc, s, slot);
        slot.release_lease();
        const uint64_t h0 = md::dense_i8_x_cache_hits();
        const uint64_t m0 = md::dense_i8_x_cache_misses();
        mmq.mul(d_w.ptr, 8, kNr, kNc, 0, 1, d_out_h.ptr, nullptr, nullptr, kRows, kRows, d_y.as(), kNr, s);
        ck(g::stream_synchronize(s));
        if (md::dense_i8_x_cache_hits() != h0 + 1 || md::dense_i8_x_cache_misses() != m0) {
            std::printf("FAIL h16_prequant_clear: control hit expected (+1,+0), got (+%llu,+%llu)\n",
                        (unsigned long long) (md::dense_i8_x_cache_hits() - h0),
                        (unsigned long long) (md::dense_i8_x_cache_misses() - m0));
            return 1;
        }
    }

    // 2) Overwrite check: prepare + commit prequant_pending, then gdn_mpp_v2_prefill_h16_raw(..., d_out_h.ptr) ->
    //    prequant_pending MUST be cleared so Mmq::mul records a MISS (+0/+1).
    {
        md::DenseI8PrequantSlot slot;
        if (!md::dense_i8_prepare_prequant_row_x(d_out_h.ptr, kRows, kNc, s, slot)) {
            std::printf("FAIL h16_prequant_clear: dense_i8_prepare_prequant_row_x failed (overwrite)\n");
            return 1;
        }
        md::dense_i8_commit_prequant_row_x(d_out_h.ptr, kRows, kNc, s, slot);
        slot.release_lease();
        const bool ok = md::gdn_mpp_v2_prefill_h16_raw(
            d_qg.as(), kQkvStride, d_qg.as() + kConvDim, kQkvStride,
            d_ba.as() + kVh, d_ba.as(), kAbStride,
            d_conv_w.as(), d_past.as(), d_dt.as(), d_a.as(), d_state.as(), d_o_norm.as(),
            d_out_h.ptr, d_work.ptr, work_b, kDim, kVh, kKh, kRows, kEps, /*sigmoid_gate=*/true, s);
        if (!ok) {
            std::printf("FAIL h16_prequant_clear: gdn_mpp_v2_prefill_h16_raw returned false\n");
            return 1;
        }
        const uint64_t h0 = md::dense_i8_x_cache_hits();
        const uint64_t m0 = md::dense_i8_x_cache_misses();
        mmq.mul(d_w.ptr, 8, kNr, kNc, 0, 1, d_out_h.ptr, nullptr, nullptr, kRows, kRows, d_y.as(), kNr, s);
        ck(g::stream_synchronize(s));
        if (md::dense_i8_x_cache_hits() != h0 || md::dense_i8_x_cache_misses() != m0 + 1) {
            std::printf("FAIL h16_prequant_clear: expected MISS (+0,+1) after h16 overwrite, got (+%llu,+%llu)\n",
                        (unsigned long long) (md::dense_i8_x_cache_hits() - h0),
                        (unsigned long long) (md::dense_i8_x_cache_misses() - m0));
            return 1;
        }
    }

    std::printf("PASS h16_clears_dense_i8_prequant_pending (control HIT -> h16 overwrite -> MISS)\n");
    return 0;
}

int run_bench(g::Stream s) {
    constexpr int kDim = 128;
    constexpr int kKh = 16;
    constexpr int kVh = 32;
    constexpr int kRows = 2048;
    constexpr int kConvDim = (2 * kKh + kVh) * kDim;
    constexpr int kInner = kVh * kDim;
    constexpr float eps = 1e-6f;
    constexpr int kWarmup = 3;
    constexpr int kIters = 15;

    std::mt19937 rng(0xBE4C11u);
    Buffer d_qg(rand_vec(size_t(kRows) * size_t(kConvDim + kInner), rng, -1.0f, 1.0f));
    Buffer d_ba(rand_vec(size_t(kRows) * size_t(2 * kVh), rng, -1.5f, 1.5f));
    Buffer d_conv_w(rand_vec(size_t(kConvDim) * 4ULL, rng, -0.4f, 0.4f));
    Buffer d_past(rand_vec(size_t(kConvDim) * 3ULL, rng, -0.8f, 0.8f));
    Buffer d_dt(rand_vec(kVh, rng, -0.5f, 0.5f));
    Buffer d_a_vec(rand_vec(kVh, rng, -0.6f, -0.05f));
    Buffer d_state(rand_vec(size_t(kVh) * 128ULL * 128ULL, rng, -0.3f, 0.3f));
    Buffer d_o_norm(rand_vec(128ULL, rng, 0.6f, 1.4f));
    Buffer d_out(size_t(kRows) * size_t(kInner) * sizeof(float));

    Buffer d_proj(size_t(kRows) * size_t(kConvDim) * sizeof(float));
    Buffer d_z(size_t(kRows) * size_t(kInner) * sizeof(float));
    Buffer d_qkv(size_t(kRows) * size_t(kConvDim) * sizeof(float));
    Buffer d_alpha(size_t(kRows) * size_t(kVh) * sizeof(float));
    Buffer d_beta(size_t(kRows) * size_t(kVh) * sizeof(float));

    const size_t work_b = md::gdn_mpp_v2_work_bytes(kRows, kVh, kKh);
    Buffer d_work(work_b);

    auto run_legacy = [&]() {
        p::q4_split_2d(d_qg.as(), d_proj.as(), d_z.as(), kConvDim, kInner, kRows, s);
        p::q4_split_2d(d_ba.as(), d_beta.as(), d_alpha.as(), kVh, kVh, kRows, s);
        p::conv4_silu(d_proj.as(), d_past.as(), d_conv_w.as(), d_qkv.as(), kConvDim, kRows, s);
        p::gdn_step_sigmoid(d_qkv.as(), d_alpha.as(), d_beta.as(), d_dt.as(), d_a_vec.as(),
                            d_state.as(), d_z.as(), d_o_norm.as(), d_out.as(),
                            kDim, kVh, kKh, kRows, eps, s);
    };
    auto run_v2 = [&]() {
        const bool ok = md::gdn_mpp_v2_prefill_raw(
            d_qg.as(), kConvDim + kInner, d_qg.as() + kConvDim, kConvDim + kInner,
            d_ba.as() + kVh, d_ba.as(), 2 * kVh, d_conv_w.as(), d_past.as(),
            d_dt.as(), d_a_vec.as(), d_state.as(), d_o_norm.as(), d_out.as(),
            d_work.ptr, work_b, kDim, kVh, kKh, kRows, eps, true, s);
        if (!ok) throw std::runtime_error("bench v2 failed");
    };

    for (int i = 0; i < kWarmup; ++i) run_legacy();
    ck(g::stream_synchronize(s));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) run_legacy();
    ck(g::stream_synchronize(s));
    const auto t1 = std::chrono::steady_clock::now();
    const double legacy_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / double(kIters);

    for (int i = 0; i < kWarmup; ++i) run_v2();
    ck(g::stream_synchronize(s));
    const auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) run_v2();
    ck(g::stream_synchronize(s));
    const auto t3 = std::chrono::steady_clock::now();
    const double v2_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / double(kIters);

    const char* mpp_env = std::getenv("STRATA_METAL_GDN_MPP");
    const bool legacy_is_mpp = (mpp_env && *mpp_env) ? (std::string_view(mpp_env) != "0") : md::hw_topo().is_apple10;
    std::printf("BENCH Qwen4 16K pack (n=%d, kh=%d, vh=%d, d=%d, device=%s, legacy_backend=%s):\n",
                kRows, kKh, kVh, kDim, md::hw_topo().device_name.c_str(),
                legacy_is_mpp ? "gdn_mpp_v1" : "legacy_fp32_scan");
    std::printf("  legacy (2x split_2d + conv4 + gdn_step_sigmoid): %.3f ms/call  (240 calls = %.1f ms)\n",
                legacy_ms, legacy_ms * 240.0);
    std::printf("  gdn_mpp_v2 (fused zero-split_2d MPP v2):         %.3f ms/call  (240 calls = %.1f ms)\n",
                v2_ms, v2_ms * 240.0);
    std::printf("  speedup: %.2fx (delta = %.1f ms across 240 calls)\n",
                legacy_ms / v2_ms, (legacy_ms - v2_ms) * 240.0);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") do_bench = true;
    }

    g::metal::set_optimize(true);
    g::Stream s = nullptr;
    ck(g::stream_create(&s));

    const auto& topo = md::hw_topo();
    std::printf("gdn_mpp_v2_parity: device=%s is_apple10=%d gpu_cores=%d\n",
                topo.device_name.c_str(), int(topo.is_apple10), topo.gpu_cores);

    int bad = 0;
    // Run policy & zero-VRAM checks FIRST before anything allocates GdnMppStore.
    bad += test_policy_and_zero_vram(s, topo.is_apple10);
    if (md::mm_backend() != md::MmBackend::Metal4Mpp) {
        std::printf("[SKIP] Metal 4 MPP backend unavailable (mm_backend=%s)\n", md::mm_backend_name());
        ck(g::stream_destroy(s));
        return bad ? 1 : 0;
    }
    bad += check_compile_all_pipelines();

    if (bad == 0) {
        const CaseSpec cases[] = {
            // Qwen4 exact GQA 2:1 (kh=16, vh=32), strided (qkv_str=12288, ab_str=64), sigmoid gate
            {"qwen4_strided_n16",          16,   16, 32, true,  true,  false, 101},
            {"qwen4_strided_n63",          63,   16, 32, true,  true,  false, 102},
            {"qwen4_strided_n64",          64,   16, 32, true,  true,  false, 103},
            {"qwen4_strided_n65",          65,   16, 32, true,  true,  false, 104},
            {"qwen4_strided_n128",         128,  16, 32, true,  true,  false, 105},
            {"qwen4_strided_n257",         257,  16, 32, true,  true,  false, 106},
            {"qwen4_strided_n1024",        1024, 16, 32, true,  true,  false, 107},
            {"qwen4_strided_n2048",        2048, 16, 32, true,  true,  false, 108},
            // Packed inputs (qkv_str=8192, z_str=4096, ab_str=32)
            {"qwen4_packed_n65",           65,   16, 32, false, true,  false, 201},
            {"qwen4_packed_n257",          257,  16, 32, false, true,  false, 202},
            // Non-GQA 1:1 (kh=8, vh=8), strided and packed
            {"nongqa_strided_n65",         65,   8,  8,  true,  true,  false, 301},
            {"nongqa_packed_n128",         128,  8,  8,  false, true,  false, 302},
            // SiLU gate (sigmoid_gate=false)
            {"qwen35_silu_strided_n128",   128,  16, 32, true,  false, false, 401},
            // Extreme negative decay (g_cum < -50 -> safe exp fallback + g > 20 softplus)
            {"extreme_decay_strided_n64",  64,   16, 32, true,  true,  true,  501},
            {"extreme_decay_strided_n257", 257,  16, 32, true,  true,  true,  502},
            {"extreme_decay_packed_n128",  128,  8,  8,  false, true,  true,  503},
        };
        for (const auto& tc : cases) {
            bad += run_parity_case(s, tc);
        }
        bad += test_fp16_out_parity(s);
        bad += test_h16_clears_dense_i8_prequant_pending(s);
        bad += test_wy_v3_parity(s, topo);
        bad += test_two_call_continuity_and_public_entry(s);
    }

    if (bad == 0 && do_bench) {
        bad += run_bench(s);
    }

    ck(g::stream_destroy(s));
    if (bad != 0) {
        std::printf("FAILED: %d error(s)\n", bad);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}
