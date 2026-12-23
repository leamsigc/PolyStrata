// metal/poly_tests/gdn_a10_parity.cpp - Unit parity, coherence stress, ICB Graph replay,
// and 30-layer SLC-cold A/B benchmark for Apple10 fused GDN decode + direct FP16 (STRATA_METAL_GDN_A10).
//
// Runs live GPU parity on BOTH non-Apple10 (e.g. M4) and Apple10 via metal_detail raw launchers
// (keeping GdnA10Scratch & DenseA10Scratch at 0 bytes on non-Apple10 or when disabled).
#include "test_utils.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/gdn_a10.hpp"
#include "../src/poly/hw_topo.hpp"
#include "poly_tree.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"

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
    "poly_a10_gdn_fused_ro_p8",
    "poly_a10_gdn_fused_ro_p16",
    "poly_a10_gdn_fused_ro_seqs_p8",
    "poly_a10_gdn_fused_ro_seqs_p16",
    "poly_a10_gdn_state_out_h_ro_p16",
    "poly_a10_gdn_state_out_h_mut_p16",
    "poly_a10_gdn_state_out_h_ro_tree16_p32",
    "poly_a10_gdn_state_out_h_ro_tree16_p16_b2",
    "poly_a10_gdn_state_out_h_ro_tree16_p32_b2",
    "poly_a10_gdn_state_out_h_ro_tree16_p16_b4",
};

inline int fp16_ordered(uint16_t h) {
    const int mag = int(h & 0x7FFFu);
    return (h & 0x8000u) ? -mag : mag;
}

struct F32Stat {
    float max_abs = 0.0f;
    float rel_err = 0.0f;
    size_t bit_diffs = 0;
    bool ok = true;
};

F32Stat check_f32(const std::vector<float>& got, const std::vector<float>& ref, float rel_tol = 1e-4f) {
    F32Stat st;
    if (got.size() != ref.size()) {
        st.ok = false;
        return st;
    }
    float max_ref = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            st.max_abs = std::numeric_limits<float>::infinity();
            st.rel_err = std::numeric_limits<float>::infinity();
            st.ok = false;
            return st;
        }
        uint32_t ga = 0, ra = 0;
        std::memcpy(&ga, &got[i], 4);
        std::memcpy(&ra, &ref[i], 4);
        if (ga != ra) ++st.bit_diffs;
        max_ref = std::max(max_ref, std::fabs(ref[i]));
        st.max_abs = std::max(st.max_abs, std::fabs(got[i] - ref[i]));
    }
    st.rel_err = st.max_abs / (1e-6f + max_ref);
    st.ok = std::isfinite(st.max_abs) && st.rel_err <= rel_tol;
    return st;
}

struct F16Stat {
    float max_abs = 0.0f;
    float rel_err = 0.0f;
    int max_ulp = 0;
    size_t bit_diffs = 0;
    bool ok = true;
};

F16Stat check_f16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref,
                  float rel_tol = 1e-4f, int ulp_tol = 1) {
    F16Stat st;
    if (got.size() != ref.size()) {
        st.ok = false;
        return st;
    }
    float max_ref = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float gf = ggml_fp16_to_fp32(got[i]);
        const float rf = ggml_fp16_to_fp32(ref[i]);
        if (!std::isfinite(gf) || !std::isfinite(rf)) {
            st.max_abs = std::numeric_limits<float>::infinity();
            st.rel_err = std::numeric_limits<float>::infinity();
            st.max_ulp = std::numeric_limits<int>::max();
            st.ok = false;
            return st;
        }
        if (got[i] != ref[i]) ++st.bit_diffs;
        const int ulp = std::abs(fp16_ordered(got[i]) - fp16_ordered(ref[i]));
        st.max_ulp = std::max(st.max_ulp, ulp);
        max_ref = std::max(max_ref, std::fabs(rf));
        st.max_abs = std::max(st.max_abs, std::fabs(gf - rf));
    }
    st.rel_err = st.max_abs / (1e-6f + max_ref);
    st.ok = std::isfinite(st.max_abs) && st.rel_err <= rel_tol && st.max_ulp <= ulp_tol;
    return st;
}

bool check_head_done_zero(const Buffer& d_head_done, int v_heads, const char* label) {
    auto hd = d_head_done.read<uint32_t>(size_t(v_heads));
    for (int h = 0; h < v_heads; ++h) {
        if (hd[size_t(h)] != 0u) {
            std::printf("FAIL %s: head_done[%d] = %u (expected 0)\n", label, h, hd[size_t(h)]);
            return false;
        }
    }
    return true;
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

struct GdnTestCase {
    int s_dim = 128;
    int v_heads = 32;
    int k_heads = 16;
    int rows = 16;
    int conv_dim = 0;
    int d_inner = 0;
    float eps = 1e-6f;

    std::vector<float> qkv_gate;
    std::vector<float> beta_alpha;
    std::vector<float> conv_w;
    std::vector<float> past;
    std::vector<float> dt;
    std::vector<float> a_vec;
    std::vector<float> state;
    std::vector<float> o_norm;

    GdnTestCase(int vh, int kh, int r, std::mt19937& rng)
        : v_heads(vh), k_heads(kh), rows(r),
          conv_dim((2 * kh + vh) * 128), d_inner(vh * 128) {
        qkv_gate = rand_vec(size_t(rows) * size_t(conv_dim + d_inner), rng, -1.5f, 1.5f);
        beta_alpha = rand_vec(size_t(rows) * size_t(2 * v_heads), rng, -2.5f, 2.5f);
        // Exercise both branches of softplus (g > 20.0f and g <= 20.0f) in beta_alpha + dt.
        if (rows >= 1 && v_heads >= 2) {
            beta_alpha[size_t(v_heads + 0)] = 22.5f;
            beta_alpha[size_t(v_heads + 1)] = -8.0f;
        }
        conv_w = rand_vec(size_t(conv_dim) * 4ULL, rng, -0.6f, 0.6f);
        past = rand_vec(size_t(conv_dim) * 3ULL, rng, -1.2f, 1.2f);
        dt = rand_vec(size_t(v_heads), rng, -1.0f, 1.0f);
        a_vec = rand_vec(size_t(v_heads), rng, -1.5f, -0.05f);
        state = rand_vec(size_t(v_heads) * 128ULL * 128ULL, rng, -0.5f, 0.5f);
        o_norm = rand_vec(128ULL, rng, 0.5f, 1.8f);
    }
};

int check_compile_all_pipelines() {
    const auto& src = md::gdn_a10_source();
    int bad = 0;
    for (const char* fn : kAllPipelines) {
        std::string err;
        if (!g::metal::pipeline("poly_gdn_a10", src.c_str(), fn, err)) {
            std::printf("FAIL compile %s: %s\n", fn, err.c_str());
            ++bad;
        }
    }
    const auto& commit_src = md::gdn_a10_commit_v2_source();
    {
        std::string err;
        auto* pso = g::metal::pipeline("poly_gdn_commit_v2", commit_src.c_str(),
                                       "q4_gdn_commit_all_layers_v2_kernel", err, /*fast_math=*/true);
        if (!pso) {
            std::printf("FAIL compile commit_v2 q4_gdn_commit_all_layers_v2_kernel: %s\n", err.c_str());
            ++bad;
        } else if (g::metal::max_threads(pso) < 128u) {
            std::printf("FAIL max_threads commit_v2 q4_gdn_commit_all_layers_v2_kernel: %u < 128\n",
                        g::metal::max_threads(pso));
            ++bad;
        }
    }
    const auto& adj_src = md::gdn_a10_adjoint_source();
    static constexpr const char* kAdjointPipelines[] = {
        "poly_a10_gdn_conv_l2_gates_ro_tree16_tgsm",
        "poly_a10_gdn_adjoint_s2_v2_p16",
    };
    for (const char* fn : kAdjointPipelines) {
        std::string err;
        auto* pso = g::metal::pipeline("poly_gdn_adjoint", adj_src.c_str(), fn, err, /*fast_math=*/true);
        if (!pso) {
            std::printf("FAIL compile poly_gdn_adjoint %s: %s\n", fn, err.c_str());
            ++bad;
        } else if (g::metal::max_threads(pso) < 128u) {
            std::printf("FAIL max_threads poly_gdn_adjoint %s: %u < 128\n",
                        fn, g::metal::max_threads(pso));
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS compile-check: %zu/%zu gdn_a10.metal + 1/1 poly_gdn_commit_v2 + "
                    "%zu/%zu poly_gdn_adjoint (fast_math=true, max_threads>=128) pipelines compiled\n",
                    std::size(kAllPipelines), std::size(kAllPipelines),
                    std::size(kAdjointPipelines), std::size(kAdjointPipelines));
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

    // Pure mode parser checks.
    expect(md::parse_gdn_a10_mode_str(nullptr) == 1, "null env must parse as Mode 1");
    expect(md::parse_gdn_a10_mode_str("") == 1, "empty env must parse as Mode 1");
    expect(md::parse_gdn_a10_mode_str("1") == 1, "\"1\" must parse as Mode 1");
    expect(md::parse_gdn_a10_mode_str("2") == 2, "\"2\" must parse as Mode 2");
    expect(md::parse_gdn_a10_mode_str("16") == 16, "\"16\" must parse as Mode 16");
    expect(md::parse_gdn_a10_mode_str("0") == 0, "\"0\" must parse as Mode 0");
    expect(md::parse_gdn_a10_mode_str("off") == 0, "\"off\" must parse as Mode 0");
    expect(md::parse_gdn_a10_mode_str("bogus") == 0, "unknown string must parse as Mode 0");

    // Override mode checks (before touching any Apple10 scratch).
    const int init_env_mode = p::metal_gdn_a10_mode();
    p::metal_gdn_a10_set_override(0);
    expect(p::metal_gdn_a10_mode() == 0, "override(0) must return mode 0");
    expect(!p::metal_gdn_a10_enabled(), "override(0) must disable gdn_a10");
    p::warm_gdn_a10_pipelines();
    expect(md::gdn_a10_scratch_allocated_bytes() == 0, "override(0) must allocate 0 scratch bytes");

    p::metal_gdn_a10_set_override(2);
    expect(p::metal_gdn_a10_mode() == 2, "override(2) must return mode 2");
    p::metal_gdn_a10_set_override(16);
    expect(p::metal_gdn_a10_mode() == 16, "override(16) must return mode 16");
    p::metal_gdn_a10_set_override(1);
    expect(p::metal_gdn_a10_mode() == 1, "override(1) must return mode 1");
    p::metal_gdn_a10_set_override(-1);
    expect(p::metal_gdn_a10_mode() == init_env_mode, "override(-1) must restore env mode");

    // GDN_A10_SEQS and GDN_COMMIT_V2 default OFF and override policy checks.
    p::metal_gdn_a10_set_seqs_override(0);
    expect(!p::metal_gdn_a10_seqs_enabled(), "seqs override(0) must disable gdn_a10_seqs");
    p::metal_gdn_a10_set_seqs_override(-1);

    const char* raw_commit_v2_env = std::getenv("STRATA_METAL_GDN_COMMIT_V2");
    if (!raw_commit_v2_env || !*raw_commit_v2_env) {
        expect(!p::metal_gdn_commit_v2_enabled(), "commit_v2 default (unset env) must be disabled");
    }
    p::metal_gdn_commit_v2_set_override(0);
    expect(!p::metal_gdn_commit_v2_enabled(), "commit_v2 override(0) must disable gdn_commit_v2");
    p::metal_gdn_commit_v2_set_override(-1);

    // STRATA_METAL_GDN_A10_PAD_HEAD_DONE default OFF & override policy checks.
    const char* raw_pad_env = std::getenv("STRATA_METAL_GDN_A10_PAD_HEAD_DONE");
    const bool init_pad_flag = md::gdn_a10_pad_head_done_flag_on();
    if (!raw_pad_env || !*raw_pad_env) {
        expect(!init_pad_flag, "PAD_HEAD_DONE default (unset env) flag must be false");
        expect(!p::metal_gdn_a10_pad_head_done_enabled(), "PAD_HEAD_DONE default (unset env) must be disabled");
    }
    p::metal_gdn_a10_set_pad_head_done_override_for_test(0);
    expect(!md::gdn_a10_pad_head_done_flag_on(), "PAD_HEAD_DONE override(0) flag must be false");
    expect(!p::metal_gdn_a10_pad_head_done_enabled(), "PAD_HEAD_DONE override(0) must disable pad_head_done");
    p::metal_gdn_a10_set_pad_head_done_override_for_test(1);
    expect(md::gdn_a10_pad_head_done_flag_on(), "PAD_HEAD_DONE override(1) flag must be true");
    p::metal_gdn_a10_set_pad_head_done_override_for_test(-1);
    expect(md::gdn_a10_pad_head_done_flag_on() == init_pad_flag,
           "PAD_HEAD_DONE override(-1) must restore env flag");

    // STRATA_METAL_GDN_A10_TREE_ADJOINT default OFF & override policy checks.
    const char* raw_adj_env = std::getenv("STRATA_METAL_GDN_A10_TREE_ADJOINT");
    const bool init_adj_flag = md::gdn_a10_tree_adjoint_flag_on();
    if (!raw_adj_env || !*raw_adj_env) {
        expect(!init_adj_flag, "TREE_ADJOINT default (unset env) flag must be false");
        expect(!p::metal_gdn_a10_tree_adjoint_enabled(), "TREE_ADJOINT default (unset env) must be disabled");
    }
    p::metal_gdn_a10_set_tree_adjoint_override(0);
    expect(!md::gdn_a10_tree_adjoint_flag_on(), "TREE_ADJOINT override(0) flag must be false");
    expect(!p::metal_gdn_a10_tree_adjoint_enabled(), "TREE_ADJOINT override(0) must disable tree_adjoint");
    p::metal_gdn_a10_set_tree_adjoint_override(1);
    expect(md::gdn_a10_tree_adjoint_flag_on(), "TREE_ADJOINT override(1) flag must be true");
    p::metal_gdn_a10_set_tree_adjoint_override(-1);
    expect(md::gdn_a10_tree_adjoint_flag_on() == init_adj_flag,
           "TREE_ADJOINT override(-1) must restore env flag");

    if (!is_a10) {
        // Non-Apple10: must stay disabled with 0 GPU bytes allocated even with overrides forced ON.
        expect(!p::metal_gdn_a10_enabled(), "non-Apple10: metal_gdn_a10_enabled() must be false");
        p::metal_gdn_a10_set_seqs_override(1);
        expect(!p::metal_gdn_a10_seqs_enabled(), "non-Apple10: metal_gdn_a10_seqs_enabled() must stay false");
        p::metal_gdn_a10_set_seqs_override(-1);
        p::metal_gdn_commit_v2_set_override(1);
        expect(!p::metal_gdn_commit_v2_enabled(), "non-Apple10: metal_gdn_commit_v2_enabled() must stay false");
        p::metal_gdn_a10_set_pad_head_done_override_for_test(1);
        expect(!p::metal_gdn_a10_pad_head_done_enabled(),
               "non-Apple10: metal_gdn_a10_pad_head_done_enabled() must stay false");
        p::metal_gdn_a10_set_tree_adjoint_override(1);
        expect(!p::metal_gdn_a10_tree_adjoint_enabled(),
               "non-Apple10: metal_gdn_a10_tree_adjoint_enabled() must stay false");
        p::warm_gdn_a10_pipelines();
        p::metal_gdn_a10_set_tree_adjoint_override(-1);
        p::metal_gdn_a10_set_pad_head_done_override_for_test(-1);
        p::metal_gdn_commit_v2_set_override(-1);
        expect(md::gdn_a10_scratch_allocated_bytes() == 0,
               "non-Apple10: warm_gdn_a10_pipelines must allocate 0 bytes");
        expect(md::dense_a10_scratch_allocated_bytes() == 0,
               "non-Apple10: dense_a10 scratch must stay 0 bytes");
        expect(p::metal_dense_a10_xh_buf(4096, 16, false) == nullptr,
               "non-Apple10: metal_dense_a10_xh_buf must return nullptr");
        expect(p::metal_gdn_a10_decode_ro(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                          128, 32, 16, 8, 1e-6f, s) == nullptr,
               "non-Apple10: metal_gdn_a10_decode_ro must return nullptr");
        p::Q4GdnRoSeqs empty_segs{};
        expect(p::metal_gdn_a10_decode_ro_seqs(nullptr, nullptr, nullptr, empty_segs, nullptr, nullptr,
                                               nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                               128, 32, 16, 8, 1e-6f, s) == nullptr,
               "non-Apple10: metal_gdn_a10_decode_ro_seqs must return nullptr");
        expect(p::metal_gdn_a10_decode_mutable(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                               nullptr, nullptr, nullptr, nullptr, nullptr,
                                               128, 32, 16, 8, 1e-6f, s) == nullptr,
               "non-Apple10: metal_gdn_a10_decode_mutable must return nullptr");
        expect(md::gdn_a10_scratch_allocated_bytes() == 0,
               "non-Apple10: scratch must remain 0 bytes after policy checks");
    } else {
        // Apple10 policy matrix.
        p::metal_dense_a10_set_override(0);
        p::metal_gdn_a10_set_override(1);
        p::metal_gdn_a10_set_seqs_override(1);
        p::metal_gdn_commit_v2_set_override(1);
        p::metal_gdn_a10_set_pad_head_done_override_for_test(1);
        p::metal_gdn_a10_set_tree_adjoint_override(1);
        expect(!p::metal_gdn_a10_enabled(), "Apple10: dense_a10=0 must disable gdn_a10");
        expect(!p::metal_gdn_a10_seqs_enabled(), "Apple10: dense_a10=0 must disable gdn_a10_seqs");
        expect(!p::metal_gdn_commit_v2_enabled(), "Apple10: dense_a10=0 must disable gdn_commit_v2");
        expect(!p::metal_gdn_a10_pad_head_done_enabled(), "Apple10: dense_a10=0 must disable pad_head_done");
        expect(!p::metal_gdn_a10_tree_adjoint_enabled(), "Apple10: dense_a10=0 must disable tree_adjoint");
        p::metal_dense_a10_set_override(1);
        p::metal_gdn_a10_set_override(0);
        expect(!p::metal_gdn_a10_enabled(), "Apple10: gdn_a10=0 must disable gdn_a10");
        expect(!p::metal_gdn_a10_seqs_enabled(), "Apple10: gdn_a10=0 must disable gdn_a10_seqs");
        expect(!p::metal_gdn_a10_pad_head_done_enabled(), "Apple10: gdn_a10=0 must disable pad_head_done");
        expect(!p::metal_gdn_a10_tree_adjoint_enabled(), "Apple10: gdn_a10=0 must disable tree_adjoint");
        expect(p::metal_gdn_commit_v2_enabled(),
               "Apple10: dense_a10=1 + commit_v2=1 must enable gdn_commit_v2 even when gdn_a10=0");
        p::warm_gdn_a10_pipelines();
        expect(md::gdn_a10_scratch_allocated_bytes() == 0,
               "Apple10: commit_v2=1 + pad_head_done=1 with gdn_a10=0 must allocate 0 scratch bytes");
        p::metal_gdn_commit_v2_set_override(0);
        expect(!p::metal_gdn_commit_v2_enabled(), "Apple10: commit_v2=0 must disable gdn_commit_v2");
        p::metal_gdn_commit_v2_set_override(1);
        p::metal_gdn_a10_set_override(1);
        expect(p::metal_gdn_a10_enabled(), "Apple10: dense_a10=1 + gdn_a10=1 must enable gdn_a10");
        expect(p::metal_gdn_a10_seqs_enabled(), "Apple10: dense_a10=1 + gdn_a10=1 + seqs=1 must enable gdn_a10_seqs");
        expect(p::metal_gdn_a10_pad_head_done_enabled(),
               "Apple10: dense_a10=1 + gdn_a10=1 + pad_head_done=1 must enable pad_head_done");
        expect(p::metal_gdn_a10_tree_adjoint_enabled(),
               "Apple10: dense_a10=1 + gdn_a10=1 + tree_adjoint=1 must enable tree_adjoint");
        p::metal_gdn_a10_set_tree_adjoint_override(0);
        expect(!p::metal_gdn_a10_tree_adjoint_enabled(),
               "Apple10: tree_adjoint=0 must disable tree_adjoint");
        p::metal_gdn_a10_set_tree_adjoint_override(1);
        p::metal_gdn_a10_set_pad_head_done_override_for_test(0);
        expect(!p::metal_gdn_a10_pad_head_done_enabled(),
               "Apple10: pad_head_done=0 must disable pad_head_done");
        p::metal_gdn_a10_set_pad_head_done_override_for_test(-1);
        p::metal_gdn_a10_set_seqs_override(0);
        expect(!p::metal_gdn_a10_seqs_enabled(), "Apple10: seqs=0 must disable gdn_a10_seqs");
        p::metal_gdn_a10_set_seqs_override(1);
        g::metal::set_optimize(false);
        expect(!p::metal_gdn_a10_enabled(), "Apple10: optimize=false must disable gdn_a10");
        expect(!p::metal_gdn_a10_seqs_enabled(), "Apple10: optimize=false must disable gdn_a10_seqs");
        expect(!p::metal_gdn_commit_v2_enabled(), "Apple10: optimize=false must disable gdn_commit_v2");
        expect(!p::metal_gdn_a10_tree_adjoint_enabled(), "Apple10: optimize=false must disable tree_adjoint");
        g::metal::set_optimize(true);
        expect(p::metal_gdn_a10_enabled(), "Apple10: optimize=true must re-enable gdn_a10");
        expect(p::metal_gdn_a10_seqs_enabled(), "Apple10: optimize=true must re-enable gdn_a10_seqs");
        expect(p::metal_gdn_commit_v2_enabled(), "Apple10: optimize=true must re-enable gdn_commit_v2");
        expect(p::metal_gdn_a10_tree_adjoint_enabled(), "Apple10: optimize=true must re-enable tree_adjoint");
        expect(p::metal_dense_a10_xh_buf(4096, 32, false) != nullptr,
               "Apple10: metal_dense_a10_xh_buf(4096, 32) must fit in 256 KiB xh_main");
        expect(p::metal_dense_a10_xh_buf(4096, 33, false) == nullptr,
               "Apple10: metal_dense_a10_xh_buf(4096, 33) must be rejected");
        p::metal_gdn_a10_set_tree_adjoint_override(-1);
        p::metal_dense_a10_set_override(-1);
        p::metal_gdn_a10_set_override(-1);
        p::metal_gdn_a10_set_seqs_override(-1);
        p::metal_gdn_commit_v2_set_override(-1);
    }

    if (bad == 0) {
        std::printf("PASS policy & zero-VRAM checks (is_apple10=%d, env_mode=%d, scratch=%zu B)\n",
                    int(is_a10), init_env_mode, md::gdn_a10_scratch_allocated_bytes());
    }
    return bad;
}

struct ParitySummary {
    float max_ro_rel = 0.0f;
    float max_xh_rel = 0.0f;
    float max_mut_rel = 0.0f;
    int max_xh_ulp = 0;
    size_t xh_bit_diffs = 0;
    size_t ro_bit_diffs = 0;
};

int test_live_parity_case(g::Stream s, int v_heads, int k_heads, int rows, std::mt19937& rng,
                          ParitySummary& sum) {
    GdnTestCase tc(v_heads, k_heads, rows, rng);
    const size_t qkv_elems = size_t(rows) * size_t(tc.conv_dim);
    const size_t ab_elems = size_t(rows) * size_t(v_heads);
    const size_t out_elems = size_t(rows) * size_t(tc.d_inner);
    const size_t state_elems = size_t(v_heads) * 128ULL * 128ULL;
    const size_t past_elems = size_t(tc.conv_dim) * 3ULL;

    Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w), d_past_ro(tc.past);
    Buffer d_dt(tc.dt), d_a(tc.a_vec), d_state_ro(tc.state), d_onorm(tc.o_norm);

    // Reference RO baseline: q4_gdn_decode_fused_ro + dense_a10_f32_to_half_raw.
    Buffer d_ref_raw(qkv_elems * 4ULL), d_ref_qkv(qkv_elems * 4ULL);
    Buffer d_ref_al(ab_elems * 4ULL), d_ref_be(ab_elems * 4ULL);
    Buffer d_ref_out(out_elems * 4ULL), d_ref_xh(out_elems * 2ULL);
    ck(g::memset_async(d_ref_raw.ptr, 0xFF, qkv_elems * 4ULL, s));
    ck(g::memset_async(d_ref_qkv.ptr, 0xFF, qkv_elems * 4ULL, s));
    ck(g::memset_async(d_ref_al.ptr, 0xFF, ab_elems * 4ULL, s));
    ck(g::memset_async(d_ref_be.ptr, 0xFF, ab_elems * 4ULL, s));
    ck(g::memset_async(d_ref_out.ptr, 0xFF, out_elems * 4ULL, s));
    ck(g::memset_async(d_ref_xh.ptr, 0xFF, out_elems * 2ULL, s));

    p::q4_gdn_decode_fused_ro(d_qg.as(), d_ba.as(), d_cw.as(), d_past_ro.as(),
                              d_ref_raw.as(), d_ref_qkv.as(), d_ref_al.as(), d_ref_be.as(),
                              d_dt.as(), d_a.as(), d_state_ro.as(), d_onorm.as(),
                              d_ref_out.as(), nullptr, tc.s_dim, v_heads, k_heads, rows, tc.eps, s);
    md::dense_a10_f32_to_half_raw(d_ref_out.as(), d_ref_xh.ptr, int(out_elems), s);
    ck(g::stream_synchronize(s));

    const auto ref_raw = d_ref_raw.read(qkv_elems);
    const auto ref_qkv = d_ref_qkv.read(qkv_elems);
    const auto ref_al  = d_ref_al.read(ab_elems);
    const auto ref_be  = d_ref_be.read(ab_elems);
    const auto ref_xh  = d_ref_xh.read<uint16_t>(out_elems);

    // Candidate buffers (poisoned with 0xFF before every variant).
    Buffer d_raw(qkv_elems * 4ULL), d_qkv(qkv_elems * 4ULL);
    Buffer d_al(ab_elems * 4ULL), d_be(ab_elems * 4ULL);
    Buffer d_gated(out_elems * 4ULL), d_xh(out_elems * 2ULL);
    Buffer d_hd(size_t(v_heads) * sizeof(uint32_t));
    ck(g::memset_async(d_hd.ptr, 0, size_t(v_heads) * sizeof(uint32_t), s));

    int bad = 0;
    auto check_ro_variant = [&](const char* tag, auto&& launch_fn) {
        ck(g::memset_async(d_raw.ptr, 0xFF, qkv_elems * 4ULL, s));
        ck(g::memset_async(d_qkv.ptr, 0xFF, qkv_elems * 4ULL, s));
        ck(g::memset_async(d_al.ptr, 0xFF, ab_elems * 4ULL, s));
        ck(g::memset_async(d_be.ptr, 0xFF, ab_elems * 4ULL, s));
        ck(g::memset_async(d_gated.ptr, 0xFF, out_elems * 4ULL, s));
        ck(g::memset_async(d_xh.ptr, 0xFF, out_elems * 2ULL, s));
        const bool ok = launch_fn();
        ck(g::stream_synchronize(s));
        if (!ok) {
            std::printf("FAIL %s(vh=%d,kh=%d,r=%d): launcher returned false\n", tag, v_heads, k_heads, rows);
            ++bad;
            return;
        }
        const auto s_raw = check_f32(d_raw.read(qkv_elems), ref_raw);
        const auto s_qkv = check_f32(d_qkv.read(qkv_elems), ref_qkv);
        const auto s_al  = check_f32(d_al.read(ab_elems), ref_al);
        const auto s_be  = check_f32(d_be.read(ab_elems), ref_be);
        const auto s_xh  = check_f16(d_xh.read<uint16_t>(out_elems), ref_xh);
        const bool hd_ok = check_head_done_zero(d_hd, v_heads, tag);

        sum.max_ro_rel = std::max(sum.max_ro_rel, std::max(std::max(s_raw.rel_err, s_qkv.rel_err),
                                                           std::max(s_al.rel_err, s_be.rel_err)));
        sum.ro_bit_diffs += s_raw.bit_diffs + s_qkv.bit_diffs + s_al.bit_diffs + s_be.bit_diffs;
        sum.max_xh_rel = std::max(sum.max_xh_rel, s_xh.rel_err);
        sum.max_xh_ulp = std::max(sum.max_xh_ulp, s_xh.max_ulp);
        sum.xh_bit_diffs += s_xh.bit_diffs;

        // Verify RO past and state were never mutated.
        const auto past_after = d_past_ro.read(past_elems);
        const auto state_after = d_state_ro.read(state_elems);
        const bool ro_intact = (std::memcmp(past_after.data(), tc.past.data(), past_elems * 4ULL) == 0) &&
                               (std::memcmp(state_after.data(), tc.state.data(), state_elems * 4ULL) == 0);

        if (!s_raw.ok || !s_qkv.ok || !s_al.ok || !s_be.ok || !s_xh.ok || !hd_ok || !ro_intact) {
            std::printf("FAIL %s(vh=%d,kh=%d,r=%d): raw=%g qkv=%g al=%g be=%g xh_rel=%g xh_ulp=%d hd=%d ro=%d\n",
                        tag, v_heads, k_heads, rows, s_raw.rel_err, s_qkv.rel_err, s_al.rel_err, s_be.rel_err,
                        s_xh.rel_err, s_xh.max_ulp, int(hd_ok), int(ro_intact));
            ++bad;
        }
    };

    check_ro_variant("fused_ro_p8", [&] {
        return md::gdn_a10_fused_ro_raw(8, d_qg.as(), d_ba.as(), d_cw.as(), d_past_ro.as(),
                                        d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                        d_dt.as(), d_a.as(), d_state_ro.as(), d_onorm.as(),
                                        d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(),
                                        tc.s_dim, v_heads, k_heads, rows, tc.eps, s);
    });

    check_ro_variant("fused_ro_p16", [&] {
        return md::gdn_a10_fused_ro_raw(16, d_qg.as(), d_ba.as(), d_cw.as(), d_past_ro.as(),
                                        d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                        d_dt.as(), d_a.as(), d_state_ro.as(), d_onorm.as(),
                                        d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(),
                                        tc.s_dim, v_heads, k_heads, rows, tc.eps, s);
    });

    check_ro_variant("state_out_h_ro_p16", [&] {
        md::q4_gdn_conv_l2_gates_ro_launch(d_qg.as(), d_ba.as(), d_cw.as(), d_past_ro.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), tc.s_dim, v_heads, k_heads, rows, tc.eps, s);
        return md::gdn_a10_state_out_h_raw(true, d_qg.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_state_ro.as(), d_onorm.as(), d_gated.as(), d_xh.ptr,
                                           d_hd.as<uint32_t>(), tc.s_dim, v_heads, k_heads, rows, tc.eps, s);
    });

    // Mutable parity: compare q4_gdn_decode_fused + f32_to_half vs conv_l2_gates_launch + state_out_h_mut_p16.
    Buffer d_ref_past(tc.past), d_ref_state(tc.state);
    ck(g::memset_async(d_ref_qkv.ptr, 0xFF, qkv_elems * 4ULL, s));
    ck(g::memset_async(d_ref_al.ptr, 0xFF, ab_elems * 4ULL, s));
    ck(g::memset_async(d_ref_be.ptr, 0xFF, ab_elems * 4ULL, s));
    ck(g::memset_async(d_ref_out.ptr, 0xFF, out_elems * 4ULL, s));
    ck(g::memset_async(d_ref_xh.ptr, 0xFF, out_elems * 2ULL, s));
    p::q4_gdn_decode_fused(d_qg.as(), d_ba.as(), d_cw.as(), d_ref_past.as(),
                           d_ref_qkv.as(), d_ref_al.as(), d_ref_be.as(),
                           d_dt.as(), d_a.as(), d_ref_state.as(), d_onorm.as(),
                           d_ref_out.as(), nullptr, tc.s_dim, v_heads, k_heads, rows, tc.eps, s);
    md::dense_a10_f32_to_half_raw(d_ref_out.as(), d_ref_xh.ptr, int(out_elems), s);
    ck(g::stream_synchronize(s));
    const auto ref_mut_past = d_ref_past.read(past_elems);
    const auto ref_mut_state = d_ref_state.read(state_elems);
    const auto ref_mut_xh = d_ref_xh.read<uint16_t>(out_elems);

    Buffer d_mut_past(tc.past), d_mut_state(tc.state);
    ck(g::memset_async(d_qkv.ptr, 0xFF, qkv_elems * 4ULL, s));
    ck(g::memset_async(d_al.ptr, 0xFF, ab_elems * 4ULL, s));
    ck(g::memset_async(d_be.ptr, 0xFF, ab_elems * 4ULL, s));
    ck(g::memset_async(d_gated.ptr, 0xFF, out_elems * 4ULL, s));
    ck(g::memset_async(d_xh.ptr, 0xFF, out_elems * 2ULL, s));
    md::q4_gdn_conv_l2_gates_launch(d_qg.as(), d_ba.as(), d_cw.as(), d_mut_past.as(),
                                    d_qkv.as(), d_al.as(), d_be.as(),
                                    d_dt.as(), d_a.as(), tc.s_dim, v_heads, k_heads, rows, tc.eps, s);
    const bool mut_ok = md::gdn_a10_state_out_h_raw(false, d_qg.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                                    d_mut_state.as(), d_onorm.as(), d_gated.as(), d_xh.ptr,
                                                    d_hd.as<uint32_t>(), tc.s_dim, v_heads, k_heads, rows, tc.eps, s);
    ck(g::stream_synchronize(s));
    const auto s_mp = check_f32(d_mut_past.read(past_elems), ref_mut_past);
    const auto s_ms = check_f32(d_mut_state.read(state_elems), ref_mut_state);
    const auto s_mx = check_f16(d_xh.read<uint16_t>(out_elems), ref_mut_xh);
    const bool mhd_ok = check_head_done_zero(d_hd, v_heads, "state_out_h_mut_p16");
    sum.max_mut_rel = std::max(sum.max_mut_rel, std::max(s_mp.rel_err, s_ms.rel_err));
    sum.max_xh_rel = std::max(sum.max_xh_rel, s_mx.rel_err);
    sum.max_xh_ulp = std::max(sum.max_xh_ulp, s_mx.max_ulp);
    sum.xh_bit_diffs += s_mx.bit_diffs;
    if (!mut_ok || !s_mp.ok || !s_ms.ok || !s_mx.ok || !mhd_ok) {
        std::printf("FAIL state_out_h_mut_p16(vh=%d,kh=%d,r=%d): ok=%d past=%g state=%g xh_rel=%g xh_ulp=%d hd=%d\n",
                    v_heads, k_heads, rows, int(mut_ok), s_mp.rel_err, s_ms.rel_err, s_mx.rel_err,
                    s_mx.max_ulp, int(mhd_ok));
        ++bad;
    }

    return bad;
}

int test_live_parity_suite(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ParitySummary sum;
    for (int rows : {1, 4, 7, 8, 12, 15, 16, 24, 32}) {
        bad += test_live_parity_case(s, 32, 16, rows, rng, sum);
    }
    // Additional head ratios (4:1 and 1:1) to verify hk = h % k_heads and designated Q/K RO writer.
    bad += test_live_parity_case(s, 32, 8, 8, rng, sum);
    bad += test_live_parity_case(s, 16, 16, 8, rng, sum);
    if (bad == 0) {
        std::printf("PASS live GPU parity: all 4 kernels x rows={1,4,7,8,12,15,16,24,32} + ratios={2:1,4:1,1:1} "
                    "(max_ro_rel=%g, ro_bit_diffs=%zu, max_mut_rel=%g, max_xh_rel=%g, max_xh_ulp=%d, "
                    "xh_bit_diffs=%zu, head_done==0)\n",
                    sum.max_ro_rel, sum.ro_bit_diffs, sum.max_mut_rel,
                    sum.max_xh_rel, sum.max_xh_ulp, sum.xh_bit_diffs);
    }
    return bad;
}

// Live GPU parity for vectorized P=8 float4 q4_gdn_commit_all_layers_v2_kernel (n_keep=1..16,
// linear nullptr + tree paths incl. 128-bit path_lo/path_hi, past=0-bit, state_rel <= 1e-5,
// alignment/shape fallback guards, and 3x ICB Graph replay). Runs on BOTH M4 and Apple10 with 0 B scratch.
int test_commit_v2_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    constexpr int s_dim = 128;
    constexpr int v_heads = 32;
    constexpr int k_heads = 16;
    constexpr int max_rows = 16;
    constexpr int n_layers = 4;
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const size_t past_elems = size_t(conv_dim) * 3ULL;
    const size_t state_elems = size_t(v_heads) * 128ULL * 128ULL;
    const size_t qkv_elems = size_t(max_rows) * size_t(conv_dim);
    const size_t ab_elems = size_t(max_rows) * size_t(v_heads);

    auto ref_commit_cpu = [&](std::vector<float>& past, std::vector<float>& state,
                              const std::vector<float>& raw_qkv, const std::vector<float>& qkv,
                              const std::vector<float>& al, const std::vector<float>& be,
                              int vh, int kh, int n_keep, const p::Q4CommitPath* path) {
        const int cdim = (2 * kh + vh) * 128;
        const size_t keys = size_t(kh) * 128ULL;
        const size_t row_n = 2ULL * keys + size_t(vh) * 128ULL;
        for (int step = 0; step < n_keep; ++step) {
            const int row = path ? int(uint8_t(path->idx[step])) : step;
            for (int c = 0; c < cdim; ++c) {
                float* st = past.data() + size_t(c) * 3ULL;
                st[0] = st[1];
                st[1] = st[2];
                st[2] = raw_qkv[size_t(row) * size_t(cdim) + size_t(c)];
            }
            const float* xr = qkv.data() + size_t(row) * row_n;
            for (int h = 0; h < vh; ++h) {
                const int hk = h % kh;
                const float* kr = xr + keys + size_t(hk) * 128ULL;
                const float* vr = xr + 2ULL * keys + size_t(h) * 128ULL;
                const double da = double(al[size_t(row) * size_t(vh) + size_t(h)]);
                const double sa = double(be[size_t(row) * size_t(vh) + size_t(h)]);
                for (int j = 0; j < 128; ++j) {
                    float* col = state.data() + (size_t(h) * 128ULL + size_t(j)) * 128ULL;
                    double sk = 0.0;
                    for (int d = 0; d < 128; ++d) sk += (da * double(col[d])) * double(kr[d]);
                    const double delta = (double(vr[j]) - sk) * sa;
                    for (int d = 0; d < 128; ++d) {
                        col[d] = float(da * double(col[d]) + double(kr[d]) * delta);
                    }
                }
            }
        }
    };

    struct CommitCase {
        int n_keep;
        bool use_path;
        bool compare_v1;  // v1 qwen4.metal supports path==nullptr for any n_keep, and path!=nullptr for n_keep<=8
        p::Q4CommitPath path;
        const char* name;
    };
    const CommitCase ccases[] = {
        {1,  false, true,  {{0}}, "k1_linear"},
        {4,  false, true,  {{0}}, "k4_linear"},
        {8,  false, true,  {{0}}, "k8_linear"},
        {12, false, true,  {{0}}, "k12_linear"},
        {16, false, true,  {{0}}, "k16_linear"},
        {1,  true,  true,  {{0}}, "k1_root"},
        {4,  true,  true,  {{0, 2, 5, 7}}, "k4_nonspine"},
        {8,  true,  true,  {{0, 2, 4, 6, 8, 10, 12, 15}}, "k8_nonspine"},
        {12, true,  false, {{0, 1, 2, 3, 5, 6, 7, 8, 9, 11, 13, 15}}, "k12_nonspine_128b"},
        {16, true,  false, {{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}}, "k16_full_128b"},
    };

    std::vector<std::vector<float>> L_past(n_layers), L_state(n_layers), L_raw(n_layers), L_qkv(n_layers), L_al(n_layers), L_be(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        L_past[size_t(l)] = rand_vec(past_elems, rng, -1.0f, 1.0f);
        L_state[size_t(l)] = rand_vec(state_elems, rng, -0.4f, 0.4f);
        L_raw[size_t(l)] = rand_vec(qkv_elems, rng, -1.2f, 1.2f);
        L_qkv[size_t(l)] = rand_vec(qkv_elems, rng, -0.2f, 0.2f);
        L_al[size_t(l)] = rand_vec(ab_elems, rng, 0.4f, 0.95f);
        L_be[size_t(l)] = rand_vec(ab_elems, rng, 0.05f, 0.6f);
    }

    float worst_commit_state_rel = 0.0f;
    for (const auto& cc : ccases) {
        std::vector<std::unique_ptr<Buffer>> rp, rs, vp, vs, braw, bqkv, bal, bbe;
        std::vector<p::Q4GdnRoLayer> h_ref_tbl(n_layers), h_v2_tbl(n_layers);
        for (int l = 0; l < n_layers; ++l) {
            rp.push_back(std::make_unique<Buffer>(L_past[size_t(l)]));
            rs.push_back(std::make_unique<Buffer>(L_state[size_t(l)]));
            vp.push_back(std::make_unique<Buffer>(L_past[size_t(l)]));
            vs.push_back(std::make_unique<Buffer>(L_state[size_t(l)]));
            braw.push_back(std::make_unique<Buffer>(L_raw[size_t(l)]));
            bqkv.push_back(std::make_unique<Buffer>(L_qkv[size_t(l)]));
            bal.push_back(std::make_unique<Buffer>(L_al[size_t(l)]));
            bbe.push_back(std::make_unique<Buffer>(L_be[size_t(l)]));
            h_ref_tbl[size_t(l)] = {rp.back()->as(), rs.back()->as(), braw.back()->as(),
                                    bqkv.back()->as(), bal.back()->as(), bbe.back()->as()};
            h_v2_tbl[size_t(l)] = {vp.back()->as(), vs.back()->as(), braw.back()->as(),
                                   bqkv.back()->as(), bal.back()->as(), bbe.back()->as()};
        }
        Buffer d_ref_tbl(size_t(n_layers) * sizeof(p::Q4GdnRoLayer));
        Buffer d_v2_tbl(size_t(n_layers) * sizeof(p::Q4GdnRoLayer));
        d_ref_tbl.put(h_ref_tbl.data(), size_t(n_layers) * sizeof(p::Q4GdnRoLayer));
        d_v2_tbl.put(h_v2_tbl.data(), size_t(n_layers) * sizeof(p::Q4GdnRoLayer));

        const p::Q4CommitPath* path_p = cc.use_path ? &cc.path : nullptr;
        p::metal_gdn_commit_v2_set_override(0);
        if (cc.compare_v1) {
            p::q4_gdn_commit_all_layers(d_ref_tbl.as<p::Q4GdnRoLayer>(), n_layers, s_dim, v_heads, k_heads,
                                        cc.n_keep, path_p, s);
        }
        md::q4_gdn_commit_all_layers_v2_raw(d_v2_tbl.as<p::Q4GdnRoLayer>(), n_layers, s_dim, v_heads, k_heads,
                                            cc.n_keep, path_p, s);
        ck(g::stream_synchronize(s));
        p::metal_gdn_commit_v2_set_override(-1);

        for (int l = 0; l < n_layers; ++l) {
            const auto gp = vp[size_t(l)]->read(past_elems);
            const auto gs = vs[size_t(l)]->read(state_elems);
            std::vector<float> ep, es;
            if (cc.compare_v1) {
                ep = rp[size_t(l)]->read(past_elems);
                es = rs[size_t(l)]->read(state_elems);
            } else {
                ep = L_past[size_t(l)];
                es = L_state[size_t(l)];
                ref_commit_cpu(ep, es, L_raw[size_t(l)], L_qkv[size_t(l)],
                               L_al[size_t(l)], L_be[size_t(l)], v_heads, k_heads, cc.n_keep, path_p);
            }
            const bool past_eq = (std::memcmp(gp.data(), ep.data(), past_elems * 4ULL) == 0);
            const auto st_stat = check_f32(gs, es, 1e-5f);
            worst_commit_state_rel = std::max(worst_commit_state_rel, st_stat.rel_err);
            if (!past_eq || !st_stat.ok) {
                std::printf("FAIL commit_v2(%s layer=%d): past_eq=%d state_rel=%g\n",
                            cc.name, l, int(past_eq), st_stat.rel_err);
                ++bad;
            }
        }
    }

    // Eligibility guard checks & safe misaligned/odd-head fallback to v1.
    {
        uint64_t dummy = 0;
        if (md::gdn_a10_commit_all_layers_v2_dispatch(&dummy, 0, 0, 1, 64, 32, 16, 4, false, nullptr, nullptr, 0, s) ||
            md::gdn_a10_commit_all_layers_v2_dispatch(&dummy, 0, 0, 1, 128, 32, 2, 4, false, nullptr, nullptr, 0, s) ||
            md::gdn_a10_commit_all_layers_v2_dispatch(&dummy, 0, 0, 1, 128, 6, 4, 4, false, nullptr, nullptr, 0, s) ||
            md::gdn_a10_commit_all_layers_v2_dispatch(&dummy, 0, 0, 1, 128, 32, 16, 17, true, nullptr, nullptr, 0, s)) {
            std::printf("FAIL commit_v2 eligibility guard: invalid shape unexpectedly accepted\n");
            ++bad;
        }

        // +4 B offset on past must safely fall back to v1 and match v1 bit-for-bit.
        Buffer bp_ref((past_elems + 1ULL) * 4ULL), bp_v2((past_elems + 1ULL) * 4ULL);
        bp_ref.put(L_past[0].data(), past_elems * 4ULL);
        std::vector<float> shifted_past(past_elems + 1ULL, 0.0f);
        std::memcpy(shifted_past.data() + 1, L_past[0].data(), past_elems * 4ULL);
        bp_v2.put(shifted_past.data(), (past_elems + 1ULL) * 4ULL);
        Buffer bs_ref(L_state[0]), bs_v2(L_state[0]);
        Buffer braw(L_raw[0]), bqkv(L_qkv[0]), bal(L_al[0]), bbe(L_be[0]);

        p::Q4GdnRoLayer hr{bp_ref.as(), bs_ref.as(), braw.as(), bqkv.as(), bal.as(), bbe.as()};
        p::Q4GdnRoLayer hv{bp_v2.as() + 1, bs_v2.as(), braw.as(), bqkv.as(), bal.as(), bbe.as()};
        Buffer d_hr(sizeof(p::Q4GdnRoLayer)), d_hv(sizeof(p::Q4GdnRoLayer));
        d_hr.put(&hr, sizeof(hr));
        d_hv.put(&hv, sizeof(hv));

        p::metal_gdn_commit_v2_set_override(0);
        p::q4_gdn_commit_all_layers(d_hr.as<p::Q4GdnRoLayer>(), 1, s_dim, v_heads, k_heads, 4, nullptr, s);
        md::q4_gdn_commit_all_layers_v2_raw(d_hv.as<p::Q4GdnRoLayer>(), 1, s_dim, v_heads, k_heads, 4, nullptr, s);
        ck(g::stream_synchronize(s));
        p::metal_gdn_commit_v2_set_override(-1);

        const auto ep = bp_ref.read(past_elems);
        const auto gp_all = bp_v2.read(past_elems + 1ULL);
        const auto es = bs_ref.read(state_elems);
        const auto gs = bs_v2.read(state_elems);
        const bool fb_past = (std::memcmp(gp_all.data() + 1, ep.data(), past_elems * 4ULL) == 0);
        const bool fb_state = (std::memcmp(gs.data(), es.data(), state_elems * 4ULL) == 0);
        if (!fb_past || !fb_state) {
            std::printf("FAIL commit_v2 misaligned fallback: past_eq=%d state_eq=%d\n", int(fb_past), int(fb_state));
            ++bad;
        }
    }

    // 3x Metal ICB Graph capture & bitwise-identical replay for commit_v2.
    {
        Buffer bp(L_past[0]), bs(L_state[0]), braw(L_raw[0]), bqkv(L_qkv[0]), bal(L_al[0]), bbe(L_be[0]);
        p::Q4GdnRoLayer hl{bp.as(), bs.as(), braw.as(), bqkv.as(), bal.as(), bbe.as()};
        Buffer d_tbl(sizeof(p::Q4GdnRoLayer));
        d_tbl.put(&hl, sizeof(hl));

        md::q4_gdn_commit_all_layers_v2_raw(d_tbl.as<p::Q4GdnRoLayer>(), 1, s_dim, v_heads, k_heads, 8, nullptr, s);
        ck(g::stream_synchronize(s));
        const auto e_past = bp.read(past_elems);
        const auto e_state = bs.read(state_elems);

        bp.put(L_past[0].data(), past_elems * 4ULL);
        bs.put(L_state[0].data(), state_elems * 4ULL);
        ck(g::begin_capture(s));
        md::q4_gdn_commit_all_layers_v2_raw(d_tbl.as<p::Q4GdnRoLayer>(), 1, s_dim, v_heads, k_heads, 8, nullptr, s);
        g::Graph gr{};
        ck(g::end_capture(s, &gr));
        g::GraphExec ex{};
        ck(g::graph_instantiate(&ex, gr));

        for (int rep = 0; rep < 3; ++rep) {
            bp.put(L_past[0].data(), past_elems * 4ULL);
            bs.put(L_state[0].data(), state_elems * 4ULL);
            ck(g::graph_launch(ex, s));
            ck(g::stream_synchronize(s));
            const auto gp = bp.read(past_elems);
            const auto gs = bs.read(state_elems);
            if (std::memcmp(gp.data(), e_past.data(), past_elems * 4ULL) != 0 ||
                std::memcmp(gs.data(), e_state.data(), state_elems * 4ULL) != 0) {
                std::printf("FAIL commit_v2 ICB replay rep=%d: diverged from eager\n", rep);
                ++bad;
            }
        }
        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
    }

    if (bad == 0) {
        std::printf("PASS Commit v2 parity (n_keep=1..16 linear + 64b/128b tree paths, past=0-bit, "
                    "state_rel=%g <= 1e-5, fallback guards & 3x ICB replay)\n",
                    worst_commit_state_rel);
    }
    return bad;
}

// Live GPU parity for exact 64-TG folded alpha/beta gates in q4_gdn_conv_l2_gates{,_ro,_ro_tree}_kernel
// against exact CPU reference (including rows > 128 strided loop and 0xFF NaN poisoning).
int test_conv_l2_gates_64tg_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    float worst_gate_rel = 0.0f;
    float worst_qkv_rel = 0.0f;

    auto ref_gates_cpu = [](const GdnTestCase& tc, std::vector<float>& al_ref, std::vector<float>& be_ref) {
        al_ref.resize(size_t(tc.rows) * size_t(tc.v_heads));
        be_ref.resize(size_t(tc.rows) * size_t(tc.v_heads));
        for (int t = 0; t < tc.rows; ++t) {
            const float* ba = tc.beta_alpha.data() + size_t(t) * size_t(2 * tc.v_heads);
            for (int h = 0; h < tc.v_heads; ++h) {
                const float raw_b = ba[h];
                const float raw_a = ba[tc.v_heads + h];
                const float g = raw_a + tc.dt[size_t(h)];
                const float sp = (g > 20.0f) ? g : std::log(1.0f + std::exp(g));
                al_ref[size_t(t) * size_t(tc.v_heads) + size_t(h)] = std::exp(sp * tc.a_vec[size_t(h)]);
                be_ref[size_t(t) * size_t(tc.v_heads) + size_t(h)] = 1.0f / (1.0f + std::exp(-raw_b));
            }
        }
    };

    // 1) Normal + RO kernels across rows={1, 4, 8, 12, 16, 32, 135} (135 > s_dim=128 exercises strided loop!)
    for (int rows : {1, 4, 8, 12, 16, 32, 135}) {
        const int v_heads = 32, k_heads = 16;
        GdnTestCase tc(v_heads, k_heads, rows, rng);
        std::vector<float> al_ref, be_ref;
        ref_gates_cpu(tc, al_ref, be_ref);

        const size_t qkv_elems = size_t(rows) * size_t(tc.conv_dim);
        const size_t ab_elems = size_t(rows) * size_t(v_heads);
        Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w), d_dt(tc.dt), d_a(tc.a_vec);
        Buffer d_past_mut(tc.past), d_past_ro(tc.past);
        Buffer d_qkv_mut(qkv_elems * 4ULL), d_al_mut(ab_elems * 4ULL), d_be_mut(ab_elems * 4ULL);
        Buffer d_raw_ro(qkv_elems * 4ULL), d_qkv_ro(qkv_elems * 4ULL);
        Buffer d_al_ro(ab_elems * 4ULL), d_be_ro(ab_elems * 4ULL);

        ck(g::memset_async(d_qkv_mut.ptr, 0xFF, qkv_elems * 4ULL, s));
        ck(g::memset_async(d_al_mut.ptr, 0xFF, ab_elems * 4ULL, s));
        ck(g::memset_async(d_be_mut.ptr, 0xFF, ab_elems * 4ULL, s));
        ck(g::memset_async(d_raw_ro.ptr, 0xFF, qkv_elems * 4ULL, s));
        ck(g::memset_async(d_qkv_ro.ptr, 0xFF, qkv_elems * 4ULL, s));
        ck(g::memset_async(d_al_ro.ptr, 0xFF, ab_elems * 4ULL, s));
        ck(g::memset_async(d_be_ro.ptr, 0xFF, ab_elems * 4ULL, s));

        md::q4_gdn_conv_l2_gates_launch(d_qg.as(), d_ba.as(), d_cw.as(), d_past_mut.as(),
                                        d_qkv_mut.as(), d_al_mut.as(), d_be_mut.as(),
                                        d_dt.as(), d_a.as(), tc.s_dim, v_heads, k_heads, rows, tc.eps, s);
        md::q4_gdn_conv_l2_gates_ro_launch(d_qg.as(), d_ba.as(), d_cw.as(), d_past_ro.as(),
                                           d_raw_ro.as(), d_qkv_ro.as(), d_al_ro.as(), d_be_ro.as(),
                                           d_dt.as(), d_a.as(), tc.s_dim, v_heads, k_heads, rows, tc.eps, s);
        ck(g::stream_synchronize(s));

        const auto sa_m = check_f32(d_al_mut.read(ab_elems), al_ref, 1e-5f);
        const auto sb_m = check_f32(d_be_mut.read(ab_elems), be_ref, 1e-5f);
        const auto sa_r = check_f32(d_al_ro.read(ab_elems), al_ref, 1e-5f);
        const auto sb_r = check_f32(d_be_ro.read(ab_elems), be_ref, 1e-5f);
        const auto sq   = check_f32(d_qkv_mut.read(qkv_elems), d_qkv_ro.read(qkv_elems), 1e-6f);
        worst_gate_rel = std::max(worst_gate_rel, std::max(std::max(sa_m.rel_err, sb_m.rel_err),
                                                           std::max(sa_r.rel_err, sb_r.rel_err)));
        worst_qkv_rel = std::max(worst_qkv_rel, sq.rel_err);
        if (!sa_m.ok || !sb_m.ok || !sa_r.ok || !sb_r.ok || !sq.ok) {
            std::printf("FAIL conv_l2_gates_64tg(rows=%d): mut=(%g,%g) ro=(%g,%g) qkv=%g\n",
                        rows, sa_m.rel_err, sb_m.rel_err, sa_r.rel_err, sb_r.rel_err, sq.rel_err);
            ++bad;
        }
    }

    // 2) Tree verify RO kernel (q4_gdn_conv_l2_gates_ro_tree_kernel via q4_gdn_decode_fused_ro_tree):
    //    both linear chain (must match q4_gdn_decode_fused_ro) and branching 8-node tree (exact gates vs CPU ref).
    for (int mode = 0; mode < 2; ++mode) {
        const int v_heads = 32, k_heads = 16, rows = 8;
        GdnTestCase tc(v_heads, k_heads, rows, rng);
        std::vector<float> al_ref, be_ref;
        ref_gates_cpu(tc, al_ref, be_ref);

        p::PolyTreeSpec h_tree{};
        if (mode == 0) {
            p::fill_linear_poly_tree(h_tree, rows);
        } else {
            const int8_t raw_par[8] = {-1, 0, 1, 2, 0, 4, 1, 6};
            const int32_t raw_tok[7] = {10, 11, 12, 13, 14, 15, 16};
            const float raw_prob[7] = {0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f};
            int32_t out_tok[7]{};
            p::rebuild_poly_tree_dfs(rows, raw_par, raw_tok, raw_prob, h_tree, out_tok);
        }
        Buffer d_tree(sizeof(p::PolyTreeSpec));
        d_tree.put(&h_tree, sizeof(p::PolyTreeSpec));

        const size_t qkv_elems = size_t(rows) * size_t(tc.conv_dim);
        const size_t ab_elems = size_t(rows) * size_t(v_heads);
        const size_t out_elems = size_t(rows) * size_t(tc.d_inner);
        Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w), d_past(tc.past);
        Buffer d_dt(tc.dt), d_a(tc.a_vec), d_state(tc.state), d_onorm(tc.o_norm);
        Buffer d_raw(qkv_elems * 4ULL), d_qkv(qkv_elems * 4ULL);
        Buffer d_al(ab_elems * 4ULL), d_be(ab_elems * 4ULL), d_out(out_elems * 4ULL);
        ck(g::memset_async(d_raw.ptr, 0xFF, qkv_elems * 4ULL, s));
        ck(g::memset_async(d_qkv.ptr, 0xFF, qkv_elems * 4ULL, s));
        ck(g::memset_async(d_al.ptr, 0xFF, ab_elems * 4ULL, s));
        ck(g::memset_async(d_be.ptr, 0xFF, ab_elems * 4ULL, s));
        ck(g::memset_async(d_out.ptr, 0xFF, out_elems * 4ULL, s));

        p::q4_gdn_decode_fused_ro_tree(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                       d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                       d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                       d_out.as(), nullptr, d_tree.as<p::PolyTreeSpec>(),
                                       tc.s_dim, v_heads, k_heads, rows, tc.eps, s);
        ck(g::stream_synchronize(s));

        const auto sa = check_f32(d_al.read(ab_elems), al_ref, 1e-5f);
        const auto sb = check_f32(d_be.read(ab_elems), be_ref, 1e-5f);
        worst_gate_rel = std::max(worst_gate_rel, std::max(sa.rel_err, sb.rel_err));
        if (!sa.ok || !sb.ok) {
            std::printf("FAIL conv_l2_gates_ro_tree(mode=%d): al=%g be=%g\n", mode, sa.rel_err, sb.rel_err);
            ++bad;
        }
        if (mode == 0) {
            Buffer d_ref_raw(qkv_elems * 4ULL), d_ref_qkv(qkv_elems * 4ULL);
            Buffer d_ref_al(ab_elems * 4ULL), d_ref_be(ab_elems * 4ULL), d_ref_out(out_elems * 4ULL);
            p::q4_gdn_decode_fused_ro(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                      d_ref_raw.as(), d_ref_qkv.as(), d_ref_al.as(), d_ref_be.as(),
                                      d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                      d_ref_out.as(), nullptr, tc.s_dim, v_heads, k_heads, rows, tc.eps, s);
            ck(g::stream_synchronize(s));
            const auto so = check_f32(d_out.read(out_elems), d_ref_out.read(out_elems), 1e-4f);
            if (!so.ok) {
                std::printf("FAIL conv_l2_gates_ro_tree(linear) out vs fused_ro: rel=%g\n", so.rel_err);
                ++bad;
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS q4_gdn_conv_l2_gates{,_ro,_ro_tree} 64-TG folded-gate parity "
                    "(rows=1..135 + linear/branch tree, worst_gate_rel=%g, worst_qkv_rel=%g)\n",
                    worst_gate_rel, worst_qkv_rel);
    }
    return bad;
}

int test_apple10_high_level(g::Stream s, std::mt19937& rng) {
    // High-level API parity exercising GdnA10Scratch + DenseA10Scratch::xh_main across modes 1, 16, 2 and mutable.
    GdnTestCase tc(32, 16, 16, rng);
    const size_t qkv_elems = size_t(tc.rows) * size_t(tc.conv_dim);
    const size_t ab_elems = size_t(tc.rows) * size_t(tc.v_heads);
    const size_t out_elems = size_t(tc.rows) * size_t(tc.d_inner);

    Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w), d_past(tc.past);
    Buffer d_dt(tc.dt), d_a(tc.a_vec), d_state(tc.state), d_onorm(tc.o_norm);
    Buffer d_ref_raw(qkv_elems * 4ULL), d_ref_qkv(qkv_elems * 4ULL);
    Buffer d_ref_al(ab_elems * 4ULL), d_ref_be(ab_elems * 4ULL);
    Buffer d_ref_out(out_elems * 4ULL), d_ref_xh(out_elems * 2ULL);

    p::q4_gdn_decode_fused_ro(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                              d_ref_raw.as(), d_ref_qkv.as(), d_ref_al.as(), d_ref_be.as(),
                              d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                              d_ref_out.as(), nullptr, tc.s_dim, tc.v_heads, tc.k_heads, tc.rows, tc.eps, s);
    md::dense_a10_f32_to_half_raw(d_ref_out.as(), d_ref_xh.ptr, int(out_elems), s);
    ck(g::stream_synchronize(s));
    const auto ref_xh = d_ref_xh.read<uint16_t>(out_elems);

    Buffer d_raw(qkv_elems * 4ULL), d_qkv(qkv_elems * 4ULL);
    Buffer d_al(ab_elems * 4ULL), d_be(ab_elems * 4ULL), d_gated(out_elems * 4ULL);

    int bad = 0;
    for (int mode : {1, 16, 2}) {
        p::metal_gdn_a10_set_override(mode);
        void* wo_xh = p::metal_gdn_a10_decode_ro(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                                 d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                                 d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                                 d_gated.as(), tc.s_dim, tc.v_heads, tc.k_heads,
                                                 tc.rows, tc.eps, s);
        ck(g::stream_synchronize(s));
        if (!wo_xh) {
            std::printf("FAIL high-level decode_ro mode=%d: returned nullptr\n", mode);
            ++bad;
            continue;
        }
        std::vector<uint16_t> got(out_elems);
        ck(g::memcpy_sync(got.data(), wo_xh, out_elems * 2ULL, g::kDeviceToHost));
        const auto st = check_f16(got, ref_xh);
        if (!st.ok) {
            std::printf("FAIL high-level decode_ro mode=%d: rel=%g ulp=%d\n", mode, st.rel_err, st.max_ulp);
            ++bad;
        }
    }

    // High-level mutable check.
    p::metal_gdn_a10_set_override(1);
    Buffer d_mpast(tc.past), d_mstate(tc.state);
    void* mut_xh = p::metal_gdn_a10_decode_mutable(d_qg.as(), d_ba.as(), d_cw.as(), d_mpast.as(),
                                                   d_qkv.as(), d_al.as(), d_be.as(),
                                                   d_dt.as(), d_a.as(), d_mstate.as(), d_onorm.as(),
                                                   d_gated.as(), tc.s_dim, tc.v_heads, tc.k_heads,
                                                   tc.rows, tc.eps, s);
    ck(g::stream_synchronize(s));
    if (!mut_xh) {
        std::printf("FAIL high-level decode_mutable: returned nullptr\n");
        ++bad;
    } else {
        std::vector<uint16_t> got(out_elems);
        ck(g::memcpy_sync(got.data(), mut_xh, out_elems * 2ULL, g::kDeviceToHost));
        const auto st = check_f16(got, ref_xh);
        if (!st.ok) {
            std::printf("FAIL high-level decode_mutable: rel=%g ulp=%d\n", st.rel_err, st.max_ulp);
            ++bad;
        }
    }
    // High-level Tree16 compact_override=1 vs 0 check (Apple10).
    {
        p::PolyTreeSpec16 ht{};
        p::rebuild_poly_tree16_dfs(std::vector<int8_t>{-1, 0, 1, 2, 0, 4, 5, 1, 7, 2, 9, 4, 11, 5, 13, 14}.data(),
                                   16, &ht);
        Buffer d_ht(sizeof(p::PolyTreeSpec16));
        d_ht.put(&ht, sizeof(p::PolyTreeSpec16));
        p::metal_gdn_a10_set_tree16_compact_override(0);
        void* ref_t16_xh = p::metal_gdn_a10_decode_ro_tree16(
            d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
            d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(), d_gated.as(), d_ht.as<p::PolyTreeSpec16>(),
            tc.s_dim, tc.v_heads, tc.k_heads, 16, tc.eps, s);
        ck(g::stream_synchronize(s));
        std::vector<uint16_t> ref_t16(out_elems);
        if (ref_t16_xh) ck(g::memcpy_sync(ref_t16.data(), ref_t16_xh, out_elems * 2ULL, g::kDeviceToHost));
        p::metal_gdn_a10_set_tree16_compact_override(1);
        void* cmp_t16_xh = p::metal_gdn_a10_decode_ro_tree16(
            d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
            d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(), d_gated.as(), d_ht.as<p::PolyTreeSpec16>(),
            tc.s_dim, tc.v_heads, tc.k_heads, 16, tc.eps, s);
        ck(g::stream_synchronize(s));
        p::metal_gdn_a10_set_tree16_compact_override(-1);
        if (!ref_t16_xh || !cmp_t16_xh) {
            std::printf("FAIL high-level decode_ro_tree16 compact_override=1: null\n");
            ++bad;
        } else {
            std::vector<uint16_t> got_t16(out_elems);
            ck(g::memcpy_sync(got_t16.data(), cmp_t16_xh, out_elems * 2ULL, g::kDeviceToHost));
            const auto st = check_f16(got_t16, ref_t16);
            if (!st.ok || st.bit_diffs != 0) {
                std::printf("FAIL high-level decode_ro_tree16 compact_override=1: rel=%g diffs=%zu\n",
                            st.rel_err, st.bit_diffs);
                ++bad;
            }
        }
    }
    // High-level multi-seq RO check across modes 1 (p8), 16 (p16), and 2 (must return nullptr).
    p::metal_gdn_a10_set_seqs_override(1);
    p::warm_gdn_a10_pipelines();
    {
        GdnTestCase tc2(32, 16, 16, rng);
        Buffer d_past2(tc2.past), d_state2(tc2.state);
        p::Q4GdnRoSeqs segs{};
        segs.n = 2;
        segs.first[0] = 0;  segs.rows[0] = 7;  segs.past[0] = d_past.as();  segs.state[0] = d_state.as();
        segs.first[1] = 7;  segs.rows[1] = 9;  segs.past[1] = d_past2.as(); segs.state[1] = d_state2.as();
        p::SeqStates conv_ref{}, delta_ref{};
        conv_ref.n = delta_ref.n = segs.n;
        for (int si = 0; si < segs.n; ++si) {
            conv_ref.first[si] = delta_ref.first[si] = segs.first[si];
            conv_ref.rows[si]  = delta_ref.rows[si]  = segs.rows[si];
            conv_ref.state[si] = segs.past[si];
            delta_ref.state[si] = segs.state[si];
        }

        p::q4_gdn_decode_fused_seqs_ro(d_qg.as(), d_ba.as(), d_cw.as(), conv_ref,
                                       d_ref_raw.as(), d_ref_qkv.as(), d_ref_al.as(), d_ref_be.as(),
                                       d_dt.as(), d_a.as(), delta_ref, d_onorm.as(), d_ref_out.as(), nullptr,
                                       tc.s_dim, tc.v_heads, tc.k_heads, tc.rows, tc.eps, s);
        md::dense_a10_f32_to_half_raw(d_ref_out.as(), d_ref_xh.ptr, int(out_elems), s);
        ck(g::stream_synchronize(s));
        const auto ref_seq_xh = d_ref_xh.read<uint16_t>(out_elems);

        for (int mode : {1, 16}) {
            p::metal_gdn_a10_set_override(mode);
            void* wo_xh = p::metal_gdn_a10_decode_ro_seqs(d_qg.as(), d_ba.as(), d_cw.as(), segs,
                                                          d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                                          d_dt.as(), d_a.as(), d_onorm.as(), d_gated.as(),
                                                          tc.s_dim, tc.v_heads, tc.k_heads, tc.rows, tc.eps, s);
            ck(g::stream_synchronize(s));
            if (!wo_xh) {
                std::printf("FAIL high-level decode_ro_seqs mode=%d: returned nullptr\n", mode);
                ++bad;
                continue;
            }
            std::vector<uint16_t> got(out_elems);
            ck(g::memcpy_sync(got.data(), wo_xh, out_elems * 2ULL, g::kDeviceToHost));
            const auto st = check_f16(got, ref_seq_xh);
            if (!st.ok) {
                std::printf("FAIL high-level decode_ro_seqs mode=%d: rel=%g ulp=%d\n", mode, st.rel_err, st.max_ulp);
                ++bad;
            }
        }
        p::metal_gdn_a10_set_override(2);
        void* mode2_xh = p::metal_gdn_a10_decode_ro_seqs(d_qg.as(), d_ba.as(), d_cw.as(), segs,
                                                         d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                                         d_dt.as(), d_a.as(), d_onorm.as(), d_gated.as(),
                                                         tc.s_dim, tc.v_heads, tc.k_heads, tc.rows, tc.eps, s);
        if (mode2_xh != nullptr) {
            std::printf("FAIL high-level decode_ro_seqs mode=2: expected nullptr fallback\n");
            ++bad;
        }
    }
    // High-level q4_gdn_commit_all_layers production gate check (STRATA_METAL_GDN_COMMIT_V2=1 vs =0).
    {
        const size_t past_elems = size_t(tc.conv_dim) * 3ULL;
        const size_t state_elems = size_t(tc.v_heads) * 128ULL * 128ULL;
        Buffer p0(tc.past), s0(tc.state), p1(tc.past), s1(tc.state);
        p::Q4GdnRoLayer l0{p0.as(), s0.as(), d_ref_raw.as(), d_ref_qkv.as(), d_ref_al.as(), d_ref_be.as()};
        p::Q4GdnRoLayer l1{p1.as(), s1.as(), d_ref_raw.as(), d_ref_qkv.as(), d_ref_al.as(), d_ref_be.as()};
        Buffer t0(sizeof(l0)), t1(sizeof(l1));
        t0.put(&l0, sizeof(l0));
        t1.put(&l1, sizeof(l1));
        p::metal_gdn_commit_v2_set_override(0);
        p::q4_gdn_commit_all_layers(t0.as<p::Q4GdnRoLayer>(), 1, tc.s_dim, tc.v_heads, tc.k_heads, 12, nullptr, s);
        p::metal_gdn_commit_v2_set_override(1);
        p::warm_gdn_a10_pipelines();
        p::q4_gdn_commit_all_layers(t1.as<p::Q4GdnRoLayer>(), 1, tc.s_dim, tc.v_heads, tc.k_heads, 12, nullptr, s);
        ck(g::stream_synchronize(s));
        p::metal_gdn_commit_v2_set_override(-1);
        const auto gp0 = p0.read(past_elems), gp1 = p1.read(past_elems);
        const auto gs0 = s0.read(state_elems), gs1 = s1.read(state_elems);
        const bool peq = (std::memcmp(gp0.data(), gp1.data(), past_elems * 4ULL) == 0);
        const auto st = check_f32(gs1, gs0, 1e-5f);
        if (!peq || !st.ok) {
            std::printf("FAIL high-level commit_v2: past_eq=%d state_rel=%g\n", int(peq), st.rel_err);
            ++bad;
        }
    }
    // High-level PAD_HEAD_DONE=1 check across RO (modes 1/16/2), RO tree16, and mutable.
    {
        p::metal_gdn_a10_set_pad_head_done_override_for_test(1);
        p::warm_gdn_a10_pipelines();
        for (int mode : {1, 16, 2}) {
            p::metal_gdn_a10_set_override(mode);
            void* wo_xh = p::metal_gdn_a10_decode_ro(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                                     d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                                     d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                                     d_gated.as(), tc.s_dim, tc.v_heads, tc.k_heads,
                                                     tc.rows, tc.eps, s);
            ck(g::stream_synchronize(s));
            if (!wo_xh) {
                std::printf("FAIL high-level decode_ro (PAD_HEAD_DONE=1) mode=%d: returned nullptr\n", mode);
                ++bad;
                continue;
            }
            std::vector<uint16_t> got(out_elems);
            ck(g::memcpy_sync(got.data(), wo_xh, out_elems * 2ULL, g::kDeviceToHost));
            const auto st = check_f16(got, ref_xh);
            if (!st.ok) {
                std::printf("FAIL high-level decode_ro (PAD_HEAD_DONE=1) mode=%d: rel=%g ulp=%d\n",
                            mode, st.rel_err, st.max_ulp);
                ++bad;
            }
        }
        p::metal_gdn_a10_set_override(1);
        p::PolyTreeSpec16 lt{};
        p::fill_linear_poly_tree16(&lt, tc.rows);
        Buffer d_lt(sizeof(lt));
        d_lt.put(&lt, sizeof(lt));
        void* t16_xh = p::metal_gdn_a10_decode_ro_tree16(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                                         d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                                         d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                                         d_gated.as(), d_lt.as<p::PolyTreeSpec16>(),
                                                         tc.s_dim, tc.v_heads, tc.k_heads, tc.rows, tc.eps, s);
        ck(g::stream_synchronize(s));
        if (!t16_xh) {
            std::printf("FAIL high-level decode_ro_tree16 (PAD_HEAD_DONE=1): returned nullptr\n");
            ++bad;
        } else {
            std::vector<uint16_t> got(out_elems);
            ck(g::memcpy_sync(got.data(), t16_xh, out_elems * 2ULL, g::kDeviceToHost));
            const auto st = check_f16(got, ref_xh);
            if (!st.ok) {
                std::printf("FAIL high-level decode_ro_tree16 (PAD_HEAD_DONE=1): rel=%g ulp=%d\n",
                            st.rel_err, st.max_ulp);
                ++bad;
            }
        }
        p::metal_gdn_a10_set_pad_head_done_override_for_test(-1);
    }
    // High-level TREE_ADJOINT=1 check (decode_ro rows=6 & decode_ro_tree16 rows=12, 0 B extra VRAM).
    {
        auto check_f16_sig = [](const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref,
                                float& out_rel, int& out_ulp_sig) -> bool {
            const auto st = check_f16(got, ref, 1e-3f, 2);
            out_rel = st.rel_err;
            out_ulp_sig = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (std::fabs(ggml_fp16_to_fp32(ref[i])) >= 1e-3f) {
                    out_ulp_sig = std::max(out_ulp_sig, std::abs(fp16_ordered(got[i]) - fp16_ordered(ref[i])));
                }
            }
            return std::isfinite(st.max_abs) && st.rel_err <= 1e-3f && out_ulp_sig <= 2;
        };

        const uint64_t cnt_off0 = md::gdn_a10_adjoint_dispatch_count_for_test();
        p::metal_gdn_a10_set_override(1);
        p::metal_gdn_a10_set_tree_adjoint_override(0);
        p::metal_gdn_a10_set_tree16_compact_override(0);
        const size_t lin6_elems = 6ULL * size_t(tc.d_inner);
        void* ref_lin6_p = p::metal_gdn_a10_decode_ro(
            d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
            d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(), d_gated.as(),
            tc.s_dim, tc.v_heads, tc.k_heads, 6, tc.eps, s);
        ck(g::stream_synchronize(s));
        std::vector<uint16_t> ref_lin6(lin6_elems);
        if (ref_lin6_p) ck(g::memcpy_sync(ref_lin6.data(), ref_lin6_p, lin6_elems * 2ULL, g::kDeviceToHost));

        p::PolyTreeSpec16 t12{};
        p::rebuild_poly_tree16_dfs(std::vector<int8_t>{-1, 0, 1, 2, 3, 0, 5, 1, 7, 2, 5, 6}.data(), 12, &t12);
        Buffer d_t12(sizeof(p::PolyTreeSpec16));
        d_t12.put(&t12, sizeof(p::PolyTreeSpec16));
        const size_t t12_elems = 12ULL * size_t(tc.d_inner);
        void* ref_t12_p = p::metal_gdn_a10_decode_ro_tree16(
            d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
            d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(), d_gated.as(), d_t12.as<p::PolyTreeSpec16>(),
            tc.s_dim, tc.v_heads, tc.k_heads, 12, tc.eps, s);
        ck(g::stream_synchronize(s));
        std::vector<uint16_t> ref_t12(t12_elems);
        if (ref_t12_p) ck(g::memcpy_sync(ref_t12.data(), ref_t12_p, t12_elems * 2ULL, g::kDeviceToHost));
        const uint64_t cnt_off1 = md::gdn_a10_adjoint_dispatch_count_for_test();

        const size_t scratch_before = md::gdn_a10_scratch_allocated_bytes();
        p::metal_gdn_a10_set_tree_adjoint_override(1);
        p::warm_gdn_a10_pipelines();
        const uint64_t cnt_on0 = md::gdn_a10_adjoint_dispatch_count_for_test();
        void* adj_lin6_p = p::metal_gdn_a10_decode_ro(
            d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
            d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(), d_gated.as(),
            tc.s_dim, tc.v_heads, tc.k_heads, 6, tc.eps, s);
        ck(g::stream_synchronize(s));
        const uint64_t cnt_on1 = md::gdn_a10_adjoint_dispatch_count_for_test();
        std::vector<uint16_t> got_lin6(lin6_elems);
        if (adj_lin6_p) ck(g::memcpy_sync(got_lin6.data(), adj_lin6_p, lin6_elems * 2ULL, g::kDeviceToHost));

        void* adj_t12_p = p::metal_gdn_a10_decode_ro_tree16(
            d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
            d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(), d_gated.as(), d_t12.as<p::PolyTreeSpec16>(),
            tc.s_dim, tc.v_heads, tc.k_heads, 12, tc.eps, s);
        ck(g::stream_synchronize(s));
        const uint64_t cnt_on2 = md::gdn_a10_adjoint_dispatch_count_for_test();
        std::vector<uint16_t> got_t12(t12_elems);
        if (adj_t12_p) ck(g::memcpy_sync(got_t12.data(), adj_t12_p, t12_elems * 2ULL, g::kDeviceToHost));

        const size_t scratch_after = md::gdn_a10_scratch_allocated_bytes();
        p::metal_gdn_a10_set_tree_adjoint_override(-1);
        p::metal_gdn_a10_set_tree16_compact_override(-1);

        float rel6 = 0.0f, rel12 = 0.0f;
        int ulp6 = 0, ulp12 = 0;
        const bool ok6 = ref_lin6_p && adj_lin6_p && check_f16_sig(got_lin6, ref_lin6, rel6, ulp6);
        const bool ok12 = ref_t12_p && adj_t12_p && check_f16_sig(got_t12, ref_t12, rel12, ulp12);
        const bool cnt_ok = (cnt_off1 == cnt_off0) && (cnt_on1 == cnt_on0 + 1ULL) && (cnt_on2 == cnt_on1 + 1ULL);
        if (!ok6 || !ok12 || !cnt_ok || scratch_after != scratch_before) {
            std::printf("FAIL high-level TREE_ADJOINT=1: lin6=(ok=%d rel=%g ulp=%d) tree12=(ok=%d rel=%g ulp=%d) "
                        "cnt=(off:%llu->%llu on:%llu->%llu->%llu) scratch=%zu->%zu\n",
                        int(ok6), rel6, ulp6, int(ok12), rel12, ulp12,
                        (unsigned long long) cnt_off0, (unsigned long long) cnt_off1,
                        (unsigned long long) cnt_on0, (unsigned long long) cnt_on1, (unsigned long long) cnt_on2,
                        scratch_before, scratch_after);
            ++bad;
        }
    }
    p::metal_gdn_a10_set_seqs_override(-1);
    p::metal_gdn_a10_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 high-level API (modes 1/16/2 RO + tree16 + TREE_ADJOINT + RO_SEQS + mutable + commit_v2 + PAD_HEAD_DONE, scratch=%zu B)\n",
                    md::gdn_a10_scratch_allocated_bytes());
    }
    return bad;
}

int test_coherence_stress_1000(g::Stream s, std::mt19937& rng) {
    constexpr int kSlots = 8;
    constexpr int kIters = 1000;
    constexpr int v_heads = 32;
    constexpr int k_heads = 16;
    constexpr int rows = 16;
    constexpr int s_dim = 128;
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qkv_elems = size_t(rows) * size_t(conv_dim);
    const size_t ab_elems = size_t(rows) * size_t(v_heads);
    const size_t out_elems = size_t(rows) * size_t(d_inner);

    struct Slot {
        std::unique_ptr<Buffer> qg, ba, cw, past, dt, a, state, onorm;
        std::unique_ptr<Buffer> raw, qkv, al, be, xh;
        std::vector<uint16_t> ref_xh;
    };
    std::vector<Slot> slots(kSlots);
    Buffer d_shared_gated(out_elems * 4ULL);
    Buffer d_shared_hd(size_t(v_heads) * sizeof(uint32_t));
    ck(g::memset_async(d_shared_hd.ptr, 0, size_t(v_heads) * sizeof(uint32_t), s));

    for (int i = 0; i < kSlots; ++i) {
        GdnTestCase tc(v_heads, k_heads, rows, rng);
        auto& sl = slots[size_t(i)];
        sl.qg = std::make_unique<Buffer>(tc.qkv_gate);
        sl.ba = std::make_unique<Buffer>(tc.beta_alpha);
        sl.cw = std::make_unique<Buffer>(tc.conv_w);
        sl.past = std::make_unique<Buffer>(tc.past);
        sl.dt = std::make_unique<Buffer>(tc.dt);
        sl.a = std::make_unique<Buffer>(tc.a_vec);
        sl.state = std::make_unique<Buffer>(tc.state);
        sl.onorm = std::make_unique<Buffer>(tc.o_norm);
        sl.raw = std::make_unique<Buffer>(qkv_elems * 4ULL);
        sl.qkv = std::make_unique<Buffer>(qkv_elems * 4ULL);
        sl.al = std::make_unique<Buffer>(ab_elems * 4ULL);
        sl.be = std::make_unique<Buffer>(ab_elems * 4ULL);
        sl.xh = std::make_unique<Buffer>(out_elems * 2ULL);

        p::q4_gdn_decode_fused_ro(sl.qg->as(), sl.ba->as(), sl.cw->as(), sl.past->as(),
                                  sl.raw->as(), sl.qkv->as(), sl.al->as(), sl.be->as(),
                                  sl.dt->as(), sl.a->as(), sl.state->as(), sl.onorm->as(),
                                  d_shared_gated.as(), nullptr, s_dim, v_heads, k_heads, rows, tc.eps, s);
        md::dense_a10_f32_to_half_raw(d_shared_gated.as(), sl.xh->ptr, int(out_elems), s);
        ck(g::stream_synchronize(s));
        sl.ref_xh = sl.xh->read<uint16_t>(out_elems);
    }

    int bad = 0;
    for (int p_tiles : {8, 16}) {
        for (int i = 0; i < kSlots; ++i) {
            ck(g::memset_async(slots[size_t(i)].xh->ptr, 0xFF, out_elems * 2ULL, s));
        }
        ck(g::stream_synchronize(s));

        // 1,000 back-to-back dispatches with ZERO host syncs between iterations!
        for (int it = 0; it < kIters; ++it) {
            auto& sl = slots[size_t(it % kSlots)];
            if (!md::gdn_a10_fused_ro_raw(p_tiles, sl.qg->as(), sl.ba->as(), sl.cw->as(), sl.past->as(),
                                          sl.raw->as(), sl.qkv->as(), sl.al->as(), sl.be->as(),
                                          sl.dt->as(), sl.a->as(), sl.state->as(), sl.onorm->as(),
                                          d_shared_gated.as(), sl.xh->ptr, d_shared_hd.as<uint32_t>(),
                                          s_dim, v_heads, k_heads, rows, 1e-6f, s)) {
                std::printf("FAIL stress1000 P=%d iter=%d: launch failed\n", p_tiles, it);
                ++bad;
                break;
            }
        }
        ck(g::stream_synchronize(s));

        if (!check_head_done_zero(d_shared_hd, v_heads, p_tiles == 8 ? "stress_p8" : "stress_p16")) {
            ++bad;
        }
        for (int i = 0; i < kSlots; ++i) {
            const auto got = slots[size_t(i)].xh->read<uint16_t>(out_elems);
            const auto st = check_f16(got, slots[size_t(i)].ref_xh);
            if (!st.ok) {
                std::printf("FAIL stress1000 P=%d slot=%d: rel=%g ulp=%d\n",
                            p_tiles, i, st.rel_err, st.max_ulp);
                ++bad;
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS 1,000-iter zero-host-sync coherence stress (P=8 & P=16, 8 rotating slots, head_done==0)\n");
    }
    return bad;
}

int test_graph_replay(g::Stream s, std::mt19937& rng) {
    GdnTestCase tc(32, 16, 16, rng);
    const size_t qkv_elems = size_t(tc.rows) * size_t(tc.conv_dim);
    const size_t ab_elems = size_t(tc.rows) * size_t(tc.v_heads);
    const size_t out_elems = size_t(tc.rows) * size_t(tc.d_inner);

    Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w), d_past(tc.past);
    Buffer d_dt(tc.dt), d_a(tc.a_vec), d_state(tc.state), d_onorm(tc.o_norm);
    Buffer d_raw(qkv_elems * 4ULL), d_qkv(qkv_elems * 4ULL);
    Buffer d_al(ab_elems * 4ULL), d_be(ab_elems * 4ULL);
    Buffer d_gated(out_elems * 4ULL), d_xh(out_elems * 2ULL);
    Buffer d_hd(size_t(tc.v_heads) * sizeof(uint32_t));
    ck(g::memset_async(d_hd.ptr, 0, size_t(tc.v_heads) * sizeof(uint32_t), s));
    ck(g::stream_synchronize(s));

    int bad = 0;
    auto run_one = [&](const char* label, auto&& seq_fn) {
        auto poison = [&] {
            ck(g::memset_async(d_raw.ptr, 0xFF, qkv_elems * 4ULL, s));
            ck(g::memset_async(d_qkv.ptr, 0xFF, qkv_elems * 4ULL, s));
            ck(g::memset_async(d_al.ptr, 0xFF, ab_elems * 4ULL, s));
            ck(g::memset_async(d_be.ptr, 0xFF, ab_elems * 4ULL, s));
            ck(g::memset_async(d_gated.ptr, 0xFF, out_elems * 4ULL, s));
            ck(g::memset_async(d_xh.ptr, 0xFF, out_elems * 2ULL, s));
        };

        // Eager execution.
        poison();
        const bool eager_ok = seq_fn();
        ck(g::stream_synchronize(s));
        if (!eager_ok) {
            std::printf("FAIL graph_replay(%s): eager launch failed\n", label);
            ++bad;
            return;
        }
        const auto e_raw = d_raw.read(qkv_elems);
        const auto e_qkv = d_qkv.read(qkv_elems);
        const auto e_al  = d_al.read(ab_elems);
        const auto e_be  = d_be.read(ab_elems);
        const auto e_xh  = d_xh.read<uint16_t>(out_elems);

        // Capture into Metal ICB Graph.
        ck(g::begin_capture(s));
        const bool cap_ok = seq_fn();
        g::Graph gr{};
        ck(g::end_capture(s, &gr));
        if (!cap_ok) {
            g::graph_destroy(gr);
            std::printf("FAIL graph_replay(%s): capture failed\n", label);
            ++bad;
            return;
        }
        g::GraphExec ex{};
        ck(g::graph_instantiate(&ex, gr));

        for (int rep = 0; rep < 3; ++rep) {
            poison();
            ck(g::graph_launch(ex, s));
            ck(g::stream_synchronize(s));
            const auto g_raw = d_raw.read(qkv_elems);
            const auto g_qkv = d_qkv.read(qkv_elems);
            const auto g_al  = d_al.read(ab_elems);
            const auto g_be  = d_be.read(ab_elems);
            const auto g_xh  = d_xh.read<uint16_t>(out_elems);
            const bool bit_eq =
                std::memcmp(g_raw.data(), e_raw.data(), qkv_elems * 4ULL) == 0 &&
                std::memcmp(g_qkv.data(), e_qkv.data(), qkv_elems * 4ULL) == 0 &&
                std::memcmp(g_al.data(),  e_al.data(),  ab_elems * 4ULL) == 0 &&
                std::memcmp(g_be.data(),  e_be.data(),  ab_elems * 4ULL) == 0 &&
                std::memcmp(g_xh.data(),  e_xh.data(),  out_elems * 2ULL) == 0;
            const bool hd_ok = check_head_done_zero(d_hd, tc.v_heads, label);
            if (!bit_eq || !hd_ok) {
                std::printf("FAIL graph_replay(%s) rep=%d: bit_eq=%d hd_ok=%d\n",
                            label, rep, int(bit_eq), int(hd_ok));
                ++bad;
            }
        }
        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
    };

    run_one("fused_ro_p8", [&] {
        return md::gdn_a10_fused_ro_raw(8, d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                        d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                        d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                        d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(),
                                        tc.s_dim, tc.v_heads, tc.k_heads, tc.rows, tc.eps, s);
    });
    run_one("fused_ro_p16", [&] {
        return md::gdn_a10_fused_ro_raw(16, d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                        d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                        d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                        d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(),
                                        tc.s_dim, tc.v_heads, tc.k_heads, tc.rows, tc.eps, s);
    });
    run_one("state_out_h_ro_p16", [&] {
        md::q4_gdn_conv_l2_gates_ro_launch(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), tc.s_dim, tc.v_heads, tc.k_heads,
                                           tc.rows, tc.eps, s);
        return md::gdn_a10_state_out_h_raw(true, d_qg.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_state.as(), d_onorm.as(), d_gated.as(), d_xh.ptr,
                                           d_hd.as<uint32_t>(), tc.s_dim, tc.v_heads, tc.k_heads,
                                           tc.rows, tc.eps, s);
    });

    if (bad == 0) {
        std::printf("PASS Metal ICB Graph capture & 3x bitwise-identical replay "
                    "(fused_ro_p8, fused_ro_p16, state_out_h_ro_p16, head_done==0)\n");
    }
    return bad;
}

// Live GPU parity, overlap-validation rejection, head_done==0, and 10x Metal ICB Graph replay for
// 1-dispatch multi-seq RO-GDN (poly_a10_gdn_fused_ro_seqs_p{8,16}) on BOTH M4 and Apple10.
int test_live_ro_seqs_parity_and_graph(g::Stream s, std::mt19937& rng) {
    struct SeqCase {
        const char* name;
        int v_heads;
        int k_heads;
        std::vector<int> seg_rows;
    };
    const SeqCase cases[] = {
        {"s1_r1",          32, 16, {1}},
        {"s1_r8",          32, 16, {8}},
        {"s1_r32",         32, 16, {32}},
        {"s2_uneven_3_5",  32, 16, {3, 5}},
        {"s2_uneven_11_21",32, 16, {11, 21}},
        {"s4_uneven_17",   32, 16, {1, 5, 8, 3}},
        {"s4_full_32",     32, 16, {8, 8, 8, 8}},
        {"s8_uneven_24",   32, 16, {1, 2, 3, 4, 5, 4, 3, 2}},
        {"s8_full_32",     32, 16, {4, 4, 4, 4, 4, 4, 4, 4}},
        {"s16_r16",        32, 16, {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}},
        {"s16_full_32",    32, 16, {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}},
        {"s4_ratio4_1",    32,  8, {3, 7, 2, 4}},
        {"s4_ratio1_1",    16, 16, {5, 1, 6, 3}},
    };

    constexpr size_t kHdCount = 1024ULL;
    Buffer d_hd(kHdCount * sizeof(uint32_t));
    ck(g::memset_async(d_hd.ptr, 0, kHdCount * sizeof(uint32_t), s));
    ck(g::stream_synchronize(s));

    int bad = 0;
    ParitySummary sum;

    for (const auto& sc : cases) {
        int total_rows = 0;
        for (int r : sc.seg_rows) total_rows += r;
        const int n_seqs = int(sc.seg_rows.size());
        GdnTestCase tc(sc.v_heads, sc.k_heads, total_rows, rng);

        const size_t qkv_elems = size_t(total_rows) * size_t(tc.conv_dim);
        const size_t ab_elems = size_t(total_rows) * size_t(sc.v_heads);
        const size_t out_elems = size_t(total_rows) * size_t(tc.d_inner);
        const size_t past_elems = size_t(tc.conv_dim) * 3ULL;
        const size_t state_elems = size_t(sc.v_heads) * 128ULL * 128ULL;

        Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w);
        Buffer d_dt(tc.dt), d_a(tc.a_vec), d_onorm(tc.o_norm);

        std::vector<std::vector<float>> h_pasts(static_cast<size_t>(n_seqs));
        std::vector<std::vector<float>> h_states(static_cast<size_t>(n_seqs));
        std::vector<std::unique_ptr<Buffer>> d_pasts(static_cast<size_t>(n_seqs));
        std::vector<std::unique_ptr<Buffer>> d_states(static_cast<size_t>(n_seqs));
        p::Q4GdnRoSeqs segs{};
        segs.n = n_seqs;
        int off = 0;
        for (int si = 0; si < n_seqs; ++si) {
            h_pasts[size_t(si)] = rand_vec(past_elems, rng, -1.2f, 1.2f);
            h_states[size_t(si)] = rand_vec(state_elems, rng, -0.5f, 0.5f);
            d_pasts[size_t(si)] = std::make_unique<Buffer>(h_pasts[size_t(si)]);
            d_states[size_t(si)] = std::make_unique<Buffer>(h_states[size_t(si)]);
            segs.first[si] = off;
            segs.rows[si] = sc.seg_rows[size_t(si)];
            segs.past[si] = d_pasts[size_t(si)]->as();
            segs.state[si] = d_states[size_t(si)]->as();
            off += sc.seg_rows[size_t(si)];
        }

        // Reference: q4_gdn_decode_fused_seqs_ro + dense_a10_f32_to_half_raw.
        Buffer d_ref_raw(qkv_elems * 4ULL), d_ref_qkv(qkv_elems * 4ULL);
        Buffer d_ref_al(ab_elems * 4ULL), d_ref_be(ab_elems * 4ULL);
        Buffer d_ref_out(out_elems * 4ULL), d_ref_xh(out_elems * 2ULL);
        ck(g::memset_async(d_ref_raw.ptr, 0xFF, qkv_elems * 4ULL, s));
        ck(g::memset_async(d_ref_qkv.ptr, 0xFF, qkv_elems * 4ULL, s));
        ck(g::memset_async(d_ref_al.ptr, 0xFF, ab_elems * 4ULL, s));
        ck(g::memset_async(d_ref_be.ptr, 0xFF, ab_elems * 4ULL, s));
        ck(g::memset_async(d_ref_out.ptr, 0xFF, out_elems * 4ULL, s));
        ck(g::memset_async(d_ref_xh.ptr, 0xFF, out_elems * 2ULL, s));

        p::SeqStates conv_ref{}, delta_ref{};
        conv_ref.n = delta_ref.n = segs.n;
        for (int si = 0; si < segs.n; ++si) {
            conv_ref.first[si] = delta_ref.first[si] = segs.first[si];
            conv_ref.rows[si]  = delta_ref.rows[si]  = segs.rows[si];
            conv_ref.state[si] = segs.past[si];
            delta_ref.state[si] = segs.state[si];
        }
        p::q4_gdn_decode_fused_seqs_ro(d_qg.as(), d_ba.as(), d_cw.as(), conv_ref,
                                       d_ref_raw.as(), d_ref_qkv.as(), d_ref_al.as(), d_ref_be.as(),
                                       d_dt.as(), d_a.as(), delta_ref, d_onorm.as(), d_ref_out.as(), nullptr,
                                       tc.s_dim, sc.v_heads, sc.k_heads, total_rows, tc.eps, s);
        md::dense_a10_f32_to_half_raw(d_ref_out.as(), d_ref_xh.ptr, int(out_elems), s);
        ck(g::stream_synchronize(s));

        const auto ref_raw = d_ref_raw.read(qkv_elems);
        const auto ref_qkv = d_ref_qkv.read(qkv_elems);
        const auto ref_al  = d_ref_al.read(ab_elems);
        const auto ref_be  = d_ref_be.read(ab_elems);
        const auto ref_xh  = d_ref_xh.read<uint16_t>(out_elems);

        Buffer d_raw(qkv_elems * 4ULL), d_qkv(qkv_elems * 4ULL);
        Buffer d_al(ab_elems * 4ULL), d_be(ab_elems * 4ULL);
        Buffer d_gated(out_elems * 4ULL), d_xh(out_elems * 2ULL);

        for (int p_tiles : {8, 16}) {
            ck(g::memset_async(d_raw.ptr, 0xFF, qkv_elems * 4ULL, s));
            ck(g::memset_async(d_qkv.ptr, 0xFF, qkv_elems * 4ULL, s));
            ck(g::memset_async(d_al.ptr, 0xFF, ab_elems * 4ULL, s));
            ck(g::memset_async(d_be.ptr, 0xFF, ab_elems * 4ULL, s));
            ck(g::memset_async(d_gated.ptr, 0xFF, out_elems * 4ULL, s));
            ck(g::memset_async(d_xh.ptr, 0xFF, out_elems * 2ULL, s));

            const bool ok = md::gdn_a10_fused_ro_seqs_raw(
                p_tiles, d_qg.as(), d_ba.as(), d_cw.as(), segs,
                d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                d_dt.as(), d_a.as(), d_onorm.as(), d_gated.as(),
                d_xh.ptr, d_hd.as<uint32_t>(),
                tc.s_dim, sc.v_heads, sc.k_heads, total_rows, tc.eps, s);
            ck(g::stream_synchronize(s));
            if (!ok) {
                std::printf("FAIL ro_seqs(%s, P=%d): launch returned false\n", sc.name, p_tiles);
                ++bad;
                continue;
            }
            const auto s_raw = check_f32(d_raw.read(qkv_elems), ref_raw);
            const auto s_qkv = check_f32(d_qkv.read(qkv_elems), ref_qkv);
            const auto s_al  = check_f32(d_al.read(ab_elems), ref_al);
            const auto s_be  = check_f32(d_be.read(ab_elems), ref_be);
            const auto s_xh  = check_f16(d_xh.read<uint16_t>(out_elems), ref_xh);
            const bool hd_ok = check_head_done_zero(d_hd, int(kHdCount), sc.name);

            bool ro_intact = true;
            for (int si = 0; si < n_seqs && ro_intact; ++si) {
                const auto pa = d_pasts[size_t(si)]->read(past_elems);
                const auto sa = d_states[size_t(si)]->read(state_elems);
                if (std::memcmp(pa.data(), h_pasts[size_t(si)].data(), past_elems * 4ULL) != 0 ||
                    std::memcmp(sa.data(), h_states[size_t(si)].data(), state_elems * 4ULL) != 0) {
                    ro_intact = false;
                }
            }

            sum.max_ro_rel = std::max(sum.max_ro_rel, std::max(std::max(s_raw.rel_err, s_qkv.rel_err),
                                                               std::max(s_al.rel_err, s_be.rel_err)));
            sum.ro_bit_diffs += s_raw.bit_diffs + s_qkv.bit_diffs + s_al.bit_diffs + s_be.bit_diffs;
            sum.max_xh_rel = std::max(sum.max_xh_rel, s_xh.rel_err);
            sum.max_xh_ulp = std::max(sum.max_xh_ulp, s_xh.max_ulp);
            sum.xh_bit_diffs += s_xh.bit_diffs;

            if (!s_raw.ok || !s_qkv.ok || !s_al.ok || !s_be.ok || !s_xh.ok || !hd_ok || !ro_intact) {
                std::printf("FAIL ro_seqs(%s, P=%d): raw=%g qkv=%g al=%g be=%g xh_rel=%g xh_ulp=%d hd=%d ro=%d\n",
                            sc.name, p_tiles, s_raw.rel_err, s_qkv.rel_err, s_al.rel_err, s_be.rel_err,
                            s_xh.rel_err, s_xh.max_ulp, int(hd_ok), int(ro_intact));
                ++bad;
            }
        }
    }

    // Validation rejection tests (overlap, OOB, empty, >16 seqs, null per-seq state/past, bad P).
    {
        GdnTestCase tc(32, 16, 8, rng);
        const size_t qkv_elems = size_t(tc.rows) * size_t(tc.conv_dim);
        const size_t ab_elems = size_t(tc.rows) * size_t(tc.v_heads);
        const size_t out_elems = size_t(tc.rows) * size_t(tc.d_inner);
        Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w), d_past(tc.past);
        Buffer d_dt(tc.dt), d_a(tc.a_vec), d_state(tc.state), d_onorm(tc.o_norm);
        Buffer d_raw(qkv_elems * 4ULL), d_qkv(qkv_elems * 4ULL);
        Buffer d_al(ab_elems * 4ULL), d_be(ab_elems * 4ULL);
        Buffer d_gated(out_elems * 4ULL), d_xh(out_elems * 2ULL);

        auto try_bad = [&](const p::Q4GdnRoSeqs& bad_segs, int p_tiles, int rows_arg, const char* msg) {
            if (md::gdn_a10_fused_ro_seqs_raw(p_tiles, d_qg.as(), d_ba.as(), d_cw.as(), bad_segs,
                                              d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                              d_dt.as(), d_a.as(), d_onorm.as(), d_gated.as(),
                                              d_xh.ptr, d_hd.as<uint32_t>(),
                                              tc.s_dim, tc.v_heads, tc.k_heads, rows_arg, tc.eps, s)) {
                std::printf("FAIL ro_seqs validation: %s unexpectedly succeeded\n", msg);
                ++bad;
            }
        };

        p::Q4GdnRoSeqs ov{};
        ov.n = 2;
        ov.first[0] = 0; ov.rows[0] = 5; ov.past[0] = d_past.as(); ov.state[0] = d_state.as();
        ov.first[1] = 4; ov.rows[1] = 4; ov.past[1] = d_past.as(); ov.state[1] = d_state.as();
        try_bad(ov, 8, 8, "overlapping segments [0..5) and [4..8)");

        p::Q4GdnRoSeqs dup = ov;
        dup.first[1] = 0; dup.rows[1] = 2;
        try_bad(dup, 16, 8, "duplicate segment start [0..2)");

        p::Q4GdnRoSeqs oob{};
        oob.n = 1; oob.first[0] = 5; oob.rows[0] = 4; oob.past[0] = d_past.as(); oob.state[0] = d_state.as();
        try_bad(oob, 8, 8, "OOB segment [5..9) > total_rows=8");

        p::Q4GdnRoSeqs z{}; z.n = 0;
        try_bad(z, 8, 8, "segs.n == 0");

        p::Q4GdnRoSeqs too_many{}; too_many.n = p::Q4GdnRoSeqs::kMaxSeqs + 1;
        try_bad(too_many, 8, 64, "segs.n == kMaxSeqs + 1");

        p::Q4GdnRoSeqs null_st{};
        null_st.n = 1; null_st.first[0] = 0; null_st.rows[0] = 4; null_st.past[0] = d_past.as(); null_st.state[0] = nullptr;
        try_bad(null_st, 8, 8, "null state[0]");

        p::Q4GdnRoSeqs ok_seg{};
        ok_seg.n = 1; ok_seg.first[0] = 0; ok_seg.rows[0] = 4; ok_seg.past[0] = d_past.as(); ok_seg.state[0] = d_state.as();
        try_bad(ok_seg, 4, 4, "unsupported p_tiles=4");
    }

    // 10x Metal ICB Graph capture & bitwise-identical replay (4 seqs uneven 24 rows + 16 seqs 32 rows, P=8 & P=16).
    const std::vector<std::vector<int>> graph_shapes = {
        {5, 7, 3, 9},
        {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2},
    };
    for (const auto& shape : graph_shapes) {
        int total_rows = 0;
        for (int r : shape) total_rows += r;
        const int n_seqs = int(shape.size());
        GdnTestCase tc(32, 16, total_rows, rng);
        const size_t qkv_elems = size_t(total_rows) * size_t(tc.conv_dim);
        const size_t ab_elems = size_t(total_rows) * size_t(tc.v_heads);
        const size_t out_elems = size_t(total_rows) * size_t(tc.d_inner);
        const size_t past_elems = size_t(tc.conv_dim) * 3ULL;
        const size_t state_elems = size_t(tc.v_heads) * 128ULL * 128ULL;

        Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w);
        Buffer d_dt(tc.dt), d_a(tc.a_vec), d_onorm(tc.o_norm);
        Buffer d_raw(qkv_elems * 4ULL), d_qkv(qkv_elems * 4ULL);
        Buffer d_al(ab_elems * 4ULL), d_be(ab_elems * 4ULL);
        Buffer d_gated(out_elems * 4ULL), d_xh(out_elems * 2ULL);

        std::vector<std::unique_ptr<Buffer>> d_pasts(static_cast<size_t>(n_seqs));
        std::vector<std::unique_ptr<Buffer>> d_states(static_cast<size_t>(n_seqs));
        p::Q4GdnRoSeqs segs{};
        segs.n = n_seqs;
        int off = 0;
        for (int si = 0; si < n_seqs; ++si) {
            d_pasts[size_t(si)] = std::make_unique<Buffer>(rand_vec(past_elems, rng, -1.2f, 1.2f));
            d_states[size_t(si)] = std::make_unique<Buffer>(rand_vec(state_elems, rng, -0.5f, 0.5f));
            segs.first[si] = off;
            segs.rows[si] = shape[size_t(si)];
            segs.past[si] = d_pasts[size_t(si)]->as();
            segs.state[si] = d_states[size_t(si)]->as();
            off += shape[size_t(si)];
        }

        for (int p_tiles : {8, 16}) {
            auto poison = [&] {
                ck(g::memset_async(d_raw.ptr, 0xFF, qkv_elems * 4ULL, s));
                ck(g::memset_async(d_qkv.ptr, 0xFF, qkv_elems * 4ULL, s));
                ck(g::memset_async(d_al.ptr, 0xFF, ab_elems * 4ULL, s));
                ck(g::memset_async(d_be.ptr, 0xFF, ab_elems * 4ULL, s));
                ck(g::memset_async(d_gated.ptr, 0xFF, out_elems * 4ULL, s));
                ck(g::memset_async(d_xh.ptr, 0xFF, out_elems * 2ULL, s));
            };
            auto run_one = [&] {
                return md::gdn_a10_fused_ro_seqs_raw(
                    p_tiles, d_qg.as(), d_ba.as(), d_cw.as(), segs,
                    d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                    d_dt.as(), d_a.as(), d_onorm.as(), d_gated.as(),
                    d_xh.ptr, d_hd.as<uint32_t>(),
                    tc.s_dim, tc.v_heads, tc.k_heads, total_rows, tc.eps, s);
            };
            poison();
            const bool eager_ok = run_one();
            ck(g::stream_synchronize(s));
            if (!eager_ok) {
                std::printf("FAIL ro_seqs ICB(n=%d,P=%d): eager failed\n", n_seqs, p_tiles);
                ++bad;
                continue;
            }
            const auto e_raw = d_raw.read(qkv_elems);
            const auto e_qkv = d_qkv.read(qkv_elems);
            const auto e_al  = d_al.read(ab_elems);
            const auto e_be  = d_be.read(ab_elems);
            const auto e_xh  = d_xh.read<uint16_t>(out_elems);

            ck(g::begin_capture(s));
            const bool cap_ok = run_one();
            g::Graph gr{};
            ck(g::end_capture(s, &gr));
            if (!cap_ok) {
                g::graph_destroy(gr);
                std::printf("FAIL ro_seqs ICB(n=%d,P=%d): capture failed\n", n_seqs, p_tiles);
                ++bad;
                continue;
            }
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));

            for (int rep = 0; rep < 10; ++rep) {
                poison();
                ck(g::graph_launch(ex, s));
                ck(g::stream_synchronize(s));
                const auto g_raw = d_raw.read(qkv_elems);
                const auto g_qkv = d_qkv.read(qkv_elems);
                const auto g_al  = d_al.read(ab_elems);
                const auto g_be  = d_be.read(ab_elems);
                const auto g_xh  = d_xh.read<uint16_t>(out_elems);
                const bool bit_eq =
                    std::memcmp(g_raw.data(), e_raw.data(), qkv_elems * 4ULL) == 0 &&
                    std::memcmp(g_qkv.data(), e_qkv.data(), qkv_elems * 4ULL) == 0 &&
                    std::memcmp(g_al.data(),  e_al.data(),  ab_elems * 4ULL) == 0 &&
                    std::memcmp(g_be.data(),  e_be.data(),  ab_elems * 4ULL) == 0 &&
                    std::memcmp(g_xh.data(),  e_xh.data(),  out_elems * 2ULL) == 0;
                const bool hd_ok = check_head_done_zero(d_hd, int(kHdCount), "ro_seqs_icb");
                if (!bit_eq || !hd_ok) {
                    std::printf("FAIL ro_seqs ICB(n=%d,P=%d) rep=%d: bit_eq=%d hd_ok=%d\n",
                                n_seqs, p_tiles, rep, int(bit_eq), int(hd_ok));
                    ++bad;
                }
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }
    }

    if (bad == 0) {
        std::printf("PASS live multi-seq RO-GDN parity (P=8 & P=16, n_seqs=1..16 uneven rows=1..32, "
                    "overlap rejections, 10x ICB Graph replay, head_done[0..1023]==0; "
                    "max_ro_rel=%g, ro_bit_diffs=%zu, max_xh_rel=%g, max_xh_ulp=%d, xh_bit_diffs=%zu)\n",
                    sum.max_ro_rel, sum.ro_bit_diffs, sum.max_xh_rel, sum.max_xh_ulp, sum.xh_bit_diffs);
    }
    return bad;
}

// ---- Tree16 (poly_a10_gdn_state_out_h_ro_tree16_p32) + 128B-Padded head_done Parity, Stress & ICB Replay ----

p::PolyTreeSpec16 make_test_tree16(const std::vector<int8_t>& raw_par) {
    p::PolyTreeSpec16 ts{};
    p::rebuild_poly_tree16_dfs(raw_par.data(), int(raw_par.size()), &ts);
    return ts;
}

bool check_head_done_padded_canary(const Buffer& d_hd_pad, int v_heads, uint32_t stride,
                                   uint32_t canary, const char* label) {
    const auto hd = d_hd_pad.read<uint32_t>(size_t(v_heads) * size_t(stride));
    for (int h = 0; h < v_heads; ++h) {
        const size_t base = size_t(h) * size_t(stride);
        if (hd[base] != 0u) {
            std::printf("FAIL %s: head_done[%d * %u] = %u (expected 0)\n", label, h, stride, hd[base]);
            return false;
        }
        for (uint32_t k = 1u; k < stride; ++k) {
            if (hd[base + size_t(k)] != canary) {
                std::printf("FAIL %s: head_done padding[%d * %u + %u] = 0x%08X (expected 0x%08X)\n",
                            label, h, stride, k, hd[base + size_t(k)], canary);
                return false;
            }
        }
    }
    return true;
}

int test_tree16_and_pad_head_done_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    constexpr int s_dim = 128;
    constexpr int v_heads = 32;
    constexpr int k_heads = 16;
    constexpr uint32_t kPadStride = 32u;
    constexpr uint32_t kCanary = 0xA5A55A5Au;

    std::vector<int8_t> bin_par(16, -1);
    for (int i = 1; i < 15; ++i) bin_par[size_t(i)] = int8_t((i - 1) / 2);
    bin_par[15] = 7;
    const p::PolyTreeSpec16 bin_tree = make_test_tree16(bin_par);
    const p::PolyTreeSpec16 div_tree = make_test_tree16({-1, 0, 1, 2, 3, 4, 5, 0, 7, 8, 9, 10, 11, 2, 13, 8});
    std::vector<int8_t> rand_par(16, -1);
    for (int i = 1; i < 16; ++i) {
        std::uniform_int_distribution<int> pd(0, i - 1);
        rand_par[size_t(i)] = int8_t(pd(rng));
    }
    const p::PolyTreeSpec16 rand_tree = make_test_tree16(rand_par);

    struct TreeCase {
        const char* name;
        int rows;
        p::PolyTreeSpec16 tree;
    };
    std::vector<TreeCase> tcases;
    tcases.push_back({"tree16_full_bin_7branch", 16, bin_tree});
    tcases.push_back({"tree16_diverging_sibs", 16, div_tree});
    tcases.push_back({"tree16_random", 16, rand_tree});
    for (int r : {4, 6, 8, 12, 16}) {
        p::PolyTreeSpec16 lt{};
        p::fill_linear_poly_tree16(&lt, r);
        tcases.push_back({r == 4 ? "linear_4" : (r == 6 ? "linear_6" : (r == 8 ? "linear_8" :
                          (r == 12 ? "linear_12" : "linear_16"))), r, lt});
    }

    Buffer d_hd_s1(size_t(v_heads) * sizeof(uint32_t));
    Buffer d_hd_s32(size_t(v_heads) * size_t(kPadStride) * sizeof(uint32_t));
    ck(g::memset_async(d_hd_s1.ptr, 0, size_t(v_heads) * sizeof(uint32_t), s));
    ck(g::memset_async(d_hd_s32.ptr, 0, size_t(v_heads) * size_t(kPadStride) * sizeof(uint32_t), s));

    // 1. tree16_a10_p32 parity vs baseline q4_gdn_decode_fused_ro_tree16 for BOTH stride=1 and stride=32.
    size_t max_t16_xh_diffs = 0;
    for (const TreeCase& wc : tcases) {
        GdnTestCase tc(v_heads, k_heads, wc.rows, rng);
        const size_t qkv_elems = size_t(wc.rows) * size_t(tc.conv_dim);
        const size_t ab_elems = size_t(wc.rows) * size_t(v_heads);
        const size_t out_elems = size_t(wc.rows) * size_t(tc.d_inner);

        Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w), d_past(tc.past);
        Buffer d_dt(tc.dt), d_a(tc.a_vec), d_state(tc.state), d_onorm(tc.o_norm);
        Buffer d_ref_raw(qkv_elems * 4ULL), d_ref_qkv(qkv_elems * 4ULL);
        Buffer d_ref_al(ab_elems * 4ULL), d_ref_be(ab_elems * 4ULL);
        Buffer d_ref_out(out_elems * 4ULL), d_ref_xh(out_elems * 2ULL);
        Buffer d_tree(sizeof(p::PolyTreeSpec16));
        d_tree.put(&wc.tree, sizeof(p::PolyTreeSpec16));

        p::q4_gdn_decode_fused_ro_tree16(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                         d_ref_raw.as(), d_ref_qkv.as(), d_ref_al.as(), d_ref_be.as(),
                                         d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                         d_ref_out.as(), nullptr, d_tree.as<p::PolyTreeSpec16>(),
                                         s_dim, v_heads, k_heads, wc.rows, tc.eps, s);
        md::dense_a10_f32_to_half_raw(d_ref_out.as(), d_ref_xh.ptr, int(out_elems), s);
        ck(g::stream_synchronize(s));
        const auto ref_xh = d_ref_xh.read<uint16_t>(out_elems);

        Buffer d_raw(qkv_elems * 4ULL), d_qkv(qkv_elems * 4ULL);
        Buffer d_al(ab_elems * 4ULL), d_be(ab_elems * 4ULL);
        Buffer d_gated(out_elems * 4ULL), d_xh_s1(out_elems * 2ULL), d_xh_s32(out_elems * 2ULL);

        for (uint32_t stride : {1u, kPadStride}) {
            Buffer& d_xh = (stride == 1u) ? d_xh_s1 : d_xh_s32;
            Buffer& d_hd = (stride == 1u) ? d_hd_s1 : d_hd_s32;
            ck(g::memset_async(d_gated.ptr, 0x7F, out_elems * 4ULL, s));
            ck(g::memset_async(d_xh.ptr, 0x7F, out_elems * 2ULL, s));
            md::q4_gdn_conv_l2_gates_ro_tree16_launch(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                                      d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                                      d_dt.as(), d_a.as(), d_tree.as<p::PolyTreeSpec16>(),
                                                      s_dim, v_heads, k_heads, wc.rows, tc.eps, s);
            if (!md::gdn_a10_state_out_h_ro_tree16_raw(d_qg.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                                       d_state.as(), d_onorm.as(), d_gated.as(), d_xh.ptr,
                                                       d_hd.as<uint32_t>(), d_tree.as<p::PolyTreeSpec16>(),
                                                       s_dim, v_heads, k_heads, wc.rows, tc.eps, s, stride)) {
                std::printf("FAIL tree16_a10_p32 %s stride=%u returned false\n", wc.name, stride);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            if (!check_head_done_zero(d_hd, v_heads * int(stride), wc.name)) ++bad;
            const auto got_xh = d_xh.read<uint16_t>(out_elems);
            const auto st = check_f16(got_xh, ref_xh);
            max_t16_xh_diffs = std::max(max_t16_xh_diffs, st.bit_diffs);
            if (!st.ok) {
                std::printf("FAIL tree16_a10_p32 %s stride=%u: rel=%g ulp=%d\n",
                            wc.name, stride, st.rel_err, st.max_ulp);
                ++bad;
            }
        }
        const auto x1 = d_xh_s1.read<uint16_t>(out_elems);
        const auto x32 = d_xh_s32.read<uint16_t>(out_elems);
        if (x1 != x32) {
            std::printf("FAIL tree16_a10_p32 %s: stride=32 output differs from stride=1\n", wc.name);
            ++bad;
        }
    }

    // 2. Live parity + padding-canary check for head_done_stride=32 across ALL solo kernels.
    {
        GdnTestCase tc(v_heads, k_heads, 16, rng);
        const size_t qkv_elems = size_t(tc.rows) * size_t(tc.conv_dim);
        const size_t ab_elems = size_t(tc.rows) * size_t(v_heads);
        const size_t out_elems = size_t(tc.rows) * size_t(tc.d_inner);

        Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w), d_past(tc.past);
        Buffer d_dt(tc.dt), d_a(tc.a_vec), d_state(tc.state), d_onorm(tc.o_norm);
        Buffer d_raw(qkv_elems * 4ULL), d_qkv(qkv_elems * 4ULL);
        Buffer d_al(ab_elems * 4ULL), d_be(ab_elems * 4ULL);
        Buffer d_gated(out_elems * 4ULL), d_xh_s1(out_elems * 2ULL), d_xh_s32(out_elems * 2ULL);
        Buffer d_tree(sizeof(p::PolyTreeSpec16));
        d_tree.put(&bin_tree, sizeof(p::PolyTreeSpec16));

        std::vector<uint32_t> canary_hd(size_t(v_heads) * size_t(kPadStride), kCanary);
        for (int h = 0; h < v_heads; ++h) canary_hd[size_t(h) * size_t(kPadStride)] = 0u;
        Buffer d_hd_canary(size_t(v_heads) * size_t(kPadStride) * sizeof(uint32_t));

        auto check_solo = [&](const char* name, auto&& fn) {
            ck(g::memset_async(d_hd_s1.ptr, 0, size_t(v_heads) * sizeof(uint32_t), s));
            d_hd_canary.put(canary_hd.data(), canary_hd.size() * sizeof(uint32_t));
            ck(g::memset_async(d_xh_s1.ptr, 0xFF, out_elems * 2ULL, s));
            ck(g::memset_async(d_xh_s32.ptr, 0xFF, out_elems * 2ULL, s));
            const bool ok1 = fn(1u, d_hd_s1.as<uint32_t>(), d_xh_s1.ptr);
            const bool ok32 = fn(kPadStride, d_hd_canary.as<uint32_t>(), d_xh_s32.ptr);
            ck(g::stream_synchronize(s));
            if (!ok1 || !ok32) {
                std::printf("FAIL pad_head_done solo %s: ok1=%d ok32=%d\n", name, int(ok1), int(ok32));
                ++bad;
                return;
            }
            if (!check_head_done_zero(d_hd_s1, v_heads, name)) ++bad;
            if (!check_head_done_padded_canary(d_hd_canary, v_heads, kPadStride, kCanary, name)) ++bad;
            if (d_xh_s1.read<uint16_t>(out_elems) != d_xh_s32.read<uint16_t>(out_elems)) {
                std::printf("FAIL pad_head_done solo %s: stride=32 vs stride=1 bit mismatch\n", name);
                ++bad;
            }
        };

        check_solo("fused_ro_p8", [&](uint32_t st, uint32_t* hd, void* xh) {
            return md::gdn_a10_fused_ro_raw(8, d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                            d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                            d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                            d_gated.as(), xh, hd, s_dim, v_heads, k_heads, tc.rows, tc.eps, s, st);
        });
        check_solo("fused_ro_p16", [&](uint32_t st, uint32_t* hd, void* xh) {
            return md::gdn_a10_fused_ro_raw(16, d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                            d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                            d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                            d_gated.as(), xh, hd, s_dim, v_heads, k_heads, tc.rows, tc.eps, s, st);
        });
        check_solo("state_out_h_ro_p16", [&](uint32_t st, uint32_t* hd, void* xh) {
            md::q4_gdn_conv_l2_gates_ro_launch(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                               d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                               d_dt.as(), d_a.as(), s_dim, v_heads, k_heads, tc.rows, tc.eps, s);
            return md::gdn_a10_state_out_h_raw(true, d_qg.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                               d_state.as(), d_onorm.as(), d_gated.as(), xh, hd,
                                               s_dim, v_heads, k_heads, tc.rows, tc.eps, s, st);
        });
        check_solo("state_out_h_mut_p16", [&](uint32_t st, uint32_t* hd, void* xh) {
            Buffer d_mpast(tc.past), d_mstate(tc.state);
            md::q4_gdn_conv_l2_gates_launch(d_qg.as(), d_ba.as(), d_cw.as(), d_mpast.as(),
                                            d_qkv.as(), d_al.as(), d_be.as(),
                                            d_dt.as(), d_a.as(), s_dim, v_heads, k_heads, tc.rows, tc.eps, s);
            return md::gdn_a10_state_out_h_raw(false, d_qg.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                               d_mstate.as(), d_onorm.as(), d_gated.as(), xh, hd,
                                               s_dim, v_heads, k_heads, tc.rows, tc.eps, s, st);
        });
        check_solo("state_out_h_ro_tree16_p32", [&](uint32_t st, uint32_t* hd, void* xh) {
            md::q4_gdn_conv_l2_gates_ro_tree16_launch(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                                      d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                                      d_dt.as(), d_a.as(), d_tree.as<p::PolyTreeSpec16>(),
                                                      s_dim, v_heads, k_heads, tc.rows, tc.eps, s);
            return md::gdn_a10_state_out_h_ro_tree16_raw(d_qg.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                                         d_state.as(), d_onorm.as(), d_gated.as(), xh, hd,
                                                         d_tree.as<p::PolyTreeSpec16>(),
                                                         s_dim, v_heads, k_heads, tc.rows, tc.eps, s, st);
        });
    }

    // 3. 1,000-iter zero-host-sync coherence stress with head_done_stride=32 (all v_heads*32 entries == 0).
    {
        GdnTestCase tc(v_heads, k_heads, 16, rng);
        const size_t qkv_elems = 16ULL * size_t(tc.conv_dim);
        const size_t ab_elems = 16ULL * size_t(v_heads);
        const size_t out_elems = 16ULL * size_t(tc.d_inner);
        Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w), d_past(tc.past);
        Buffer d_dt(tc.dt), d_a(tc.a_vec), d_state(tc.state), d_onorm(tc.o_norm);
        Buffer d_raw(qkv_elems * 4ULL), d_qkv(qkv_elems * 4ULL);
        Buffer d_al(ab_elems * 4ULL), d_be(ab_elems * 4ULL);
        Buffer d_gated(out_elems * 4ULL), d_xh(out_elems * 2ULL), d_ref_xh(out_elems * 2ULL);
        Buffer d_tree(sizeof(p::PolyTreeSpec16));
        d_tree.put(&bin_tree, sizeof(p::PolyTreeSpec16));

        ck(g::memset_async(d_hd_s32.ptr, 0, size_t(v_heads) * size_t(kPadStride) * sizeof(uint32_t), s));
        md::q4_gdn_conv_l2_gates_ro_tree16_launch(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                                  d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                                  d_dt.as(), d_a.as(), d_tree.as<p::PolyTreeSpec16>(),
                                                  s_dim, v_heads, k_heads, 16, tc.eps, s);
        (void) md::gdn_a10_state_out_h_ro_tree16_raw(d_qg.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                                     d_state.as(), d_onorm.as(), d_gated.as(), d_ref_xh.ptr,
                                                     d_hd_s32.as<uint32_t>(), d_tree.as<p::PolyTreeSpec16>(),
                                                     s_dim, v_heads, k_heads, 16, tc.eps, s, kPadStride);
        ck(g::stream_synchronize(s));
        const auto ref_t16 = d_ref_xh.read<uint16_t>(out_elems);

        for (int it = 0; it < 1000; ++it) {
            if (!md::gdn_a10_state_out_h_ro_tree16_raw(d_qg.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                                       d_state.as(), d_onorm.as(), d_gated.as(), d_xh.ptr,
                                                       d_hd_s32.as<uint32_t>(), d_tree.as<p::PolyTreeSpec16>(),
                                                       s_dim, v_heads, k_heads, 16, tc.eps, s, kPadStride)) {
                std::printf("FAIL pad_head_done 1000-iter tree16 iter=%d returned false\n", it);
                ++bad;
                break;
            }
        }
        ck(g::stream_synchronize(s));
        if (!check_head_done_zero(d_hd_s32, v_heads * int(kPadStride), "pad_hd_stress_tree16_1000")) ++bad;
        if (d_xh.read<uint16_t>(out_elems) != ref_t16) {
            std::printf("FAIL pad_head_done 1000-iter tree16: final out_xh mismatch\n");
            ++bad;
        }
    }

    // 4. 3x ICB Graph Replay with head_done_stride=32 (tree16_a10_p32 across 3 trees + state_out_h_ro_p16).
    {
        GdnTestCase tc(v_heads, k_heads, 16, rng);
        const size_t qkv_elems = 16ULL * size_t(tc.conv_dim);
        const size_t ab_elems = 16ULL * size_t(v_heads);
        const size_t out_elems = 16ULL * size_t(tc.d_inner);
        Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w), d_past(tc.past);
        Buffer d_dt(tc.dt), d_a(tc.a_vec), d_state(tc.state), d_onorm(tc.o_norm);
        Buffer d_raw(qkv_elems * 4ULL), d_qkv(qkv_elems * 4ULL);
        Buffer d_al(ab_elems * 4ULL), d_be(ab_elems * 4ULL);
        Buffer d_gated(out_elems * 4ULL), d_xh(out_elems * 2ULL);
        Buffer d_ref_out(out_elems * 4ULL), d_ref_xh(out_elems * 2ULL);
        Buffer d_tree(sizeof(p::PolyTreeSpec16));
        d_tree.put(&bin_tree, sizeof(p::PolyTreeSpec16));
        ck(g::memset_async(d_hd_s32.ptr, 0, size_t(v_heads) * size_t(kPadStride) * sizeof(uint32_t), s));

        // 4a. tree16_a10_p32 3x ICB replay rotating 3 distinct trees
        {
            g::Graph gr{};
            g::GraphExec ex{};
            ck(g::begin_capture(s));
            md::q4_gdn_conv_l2_gates_ro_tree16_launch(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                                      d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                                      d_dt.as(), d_a.as(), d_tree.as<p::PolyTreeSpec16>(),
                                                      s_dim, v_heads, k_heads, 16, tc.eps, s);
            (void) md::gdn_a10_state_out_h_ro_tree16_raw(d_qg.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                                         d_state.as(), d_onorm.as(), d_gated.as(), d_xh.ptr,
                                                         d_hd_s32.as<uint32_t>(), d_tree.as<p::PolyTreeSpec16>(),
                                                         s_dim, v_heads, k_heads, 16, tc.eps, s, kPadStride);
            ck(g::end_capture(s, &gr));
            ck(g::graph_instantiate(&ex, gr));

            const p::PolyTreeSpec16* replay_trees[3] = {&bin_tree, &div_tree, &rand_tree};
            for (int rep = 0; rep < 3; ++rep) {
                d_tree.put(replay_trees[rep], sizeof(p::PolyTreeSpec16));
                ck(g::memset_async(d_xh.ptr, 0x7F, out_elems * 2ULL, s));
                ck(g::graph_launch(ex, s));
                ck(g::stream_synchronize(s));
                if (!check_head_done_zero(d_hd_s32, v_heads * int(kPadStride), "icb_pad_hd_tree16")) ++bad;
                const auto got_xh = d_xh.read<uint16_t>(out_elems);

                p::q4_gdn_decode_fused_ro_tree16(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                                 d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                                 d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                                 d_ref_out.as(), nullptr, d_tree.as<p::PolyTreeSpec16>(),
                                                 s_dim, v_heads, k_heads, 16, tc.eps, s);
                md::dense_a10_f32_to_half_raw(d_ref_out.as(), d_ref_xh.ptr, int(out_elems), s);
                ck(g::stream_synchronize(s));
                const auto st = check_f16(got_xh, d_ref_xh.read<uint16_t>(out_elems));
                if (!st.ok) {
                    std::printf("FAIL icb_pad_hd_tree16 rep=%d: rel=%g ulp=%d\n", rep, st.rel_err, st.max_ulp);
                    ++bad;
                }
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }

        // 4b. state_out_h_ro_p16 3x ICB replay with stride=32
        {
            p::q4_gdn_decode_fused_ro(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                      d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                      d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                      d_ref_out.as(), nullptr, s_dim, v_heads, k_heads, 16, tc.eps, s);
            md::dense_a10_f32_to_half_raw(d_ref_out.as(), d_ref_xh.ptr, int(out_elems), s);
            ck(g::stream_synchronize(s));
            const auto ref_lin_xh = d_ref_xh.read<uint16_t>(out_elems);

            g::Graph gr{};
            g::GraphExec ex{};
            ck(g::begin_capture(s));
            md::q4_gdn_conv_l2_gates_ro_launch(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                               d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                               d_dt.as(), d_a.as(), s_dim, v_heads, k_heads, 16, tc.eps, s);
            (void) md::gdn_a10_state_out_h_raw(true, d_qg.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                               d_state.as(), d_onorm.as(), d_gated.as(), d_xh.ptr,
                                               d_hd_s32.as<uint32_t>(), s_dim, v_heads, k_heads, 16, tc.eps, s,
                                               kPadStride);
            ck(g::end_capture(s, &gr));
            ck(g::graph_instantiate(&ex, gr));

            for (int rep = 0; rep < 3; ++rep) {
                ck(g::memset_async(d_xh.ptr, 0x7F, out_elems * 2ULL, s));
                ck(g::graph_launch(ex, s));
                ck(g::stream_synchronize(s));
                if (!check_head_done_zero(d_hd_s32, v_heads * int(kPadStride), "icb_pad_hd_a2_p16")) ++bad;
                const auto st = check_f16(d_xh.read<uint16_t>(out_elems), ref_lin_xh);
                if (!st.ok) {
                    std::printf("FAIL icb_pad_hd_a2_p16 rep=%d: rel=%g ulp=%d\n", rep, st.rel_err, st.max_ulp);
                    ++bad;
                }
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }
    }

    if (bad == 0) {
        std::printf("PASS tree16_a10_p32 + PAD_HEAD_DONE (stride=32) parity (all solo kernels, canary-clean, "
                    "1000-iter stress, 3x ICB replay, xh_bit_diffs=%zu, head_done[0..1023]==0)\n",
                    max_t16_xh_diffs);
    }
    return bad;
}

int test_adjoint_tree16_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    constexpr int s_dim = 128;
    constexpr uint32_t kPadStride = 32u;
    constexpr uint32_t kCanary = 0xA5A55A5Au;

    enum class Regime { Normal, HighDB1, TinyD };
    struct AdjCase {
        const char* name;
        int vh;
        int kh;
        int rows;
        bool has_tree;
        p::PolyTreeSpec16 tree;
        Regime regime;
    };

    auto make_lin = [](int r) {
        p::PolyTreeSpec16 t{};
        p::fill_linear_poly_tree16(&t, r);
        return t;
    };
    auto make_bin15 = []() {
        std::vector<int8_t> bp(15, -1);
        for (int i = 1; i < 15; ++i) bp[size_t(i)] = int8_t((i - 1) / 2);
        return make_test_tree16(bp);
    };
    auto make_star16 = []() {
        std::vector<int8_t> sp(16, 0);
        sp[0] = -1;
        return make_test_tree16(sp);
    };
    const p::PolyTreeSpec16 single1 = make_test_tree16({-1});
    const p::PolyTreeSpec16 lin6 = make_lin(6);
    const p::PolyTreeSpec16 lin12 = make_lin(12);
    const p::PolyTreeSpec16 lin16 = make_lin(16);
    const p::PolyTreeSpec16 tree10 = make_test_tree16({-1, 0, 1, 2, 3, 4, 0, 1, 2, 3});
    const p::PolyTreeSpec16 bushy12 = make_test_tree16({-1, 0, 1, 2, 3, 0, 5, 1, 7, 2, 5, 6});
    const p::PolyTreeSpec16 bin15 = make_bin15();
    const p::PolyTreeSpec16 star16 = make_star16();
    const p::PolyTreeSpec16 trunc7 = make_test_tree16({-1, 0, 1, 0, 3, 1, 5});

    const std::vector<AdjCase> cases = {
        {"single1",        32, 16,  1, true,  single1,  Regime::Normal},
        {"linear6",        32, 16,  6, true,  lin6,     Regime::Normal},
        {"linear12",       32, 16, 12, true,  lin12,    Regime::Normal},
        {"linear16",       32, 16, 16, true,  lin16,    Regime::Normal},
        {"tree10",         32, 16, 10, true,  tree10,   Regime::Normal},
        {"bushy12",        32, 16, 12, true,  bushy12,  Regime::Normal},
        {"binary15",       32, 16, 15, true,  bin15,    Regime::Normal},
        {"star16",         32, 16, 16, true,  star16,   Regime::Normal},
        {"trunc_n7_r12",   32, 16, 12, true,  trunc7,   Regime::Normal},
        {"null_tree_lin6", 32, 16,  6, false, lin6,     Regime::Normal},
        {"tree10_16x4",    16,  4, 10, true,  tree10,   Regime::Normal},
        {"tree10_64x16",   64, 16, 10, true,  tree10,   Regime::Normal},
        {"bin15_16x4",     16,  4, 15, true,  bin15,    Regime::Normal},
        {"bin15_64x16",    64, 16, 15, true,  bin15,    Regime::Normal},
        {"tree10_high_d",  32, 16, 10, true,  tree10,   Regime::HighDB1},
        {"bin15_high_d",   32, 16, 15, true,  bin15,    Regime::HighDB1},
        {"bushy12_high_d", 32, 16, 12, true,  bushy12,  Regime::HighDB1},
        {"tree10_tiny_d",  32, 16, 10, true,  tree10,   Regime::TinyD},
        {"bin15_tiny_d",   32, 16, 15, true,  bin15,    Regime::TinyD},
        {"bushy12_tiny_d", 32, 16, 12, true,  bushy12,  Regime::TinyD},
    };

    // Launcher guard & alignment validation checks (must return false with ZERO partial Stage-1 dispatch).
    {
        GdnTestCase tc(32, 16, 17, rng);
        const size_t qkv_elems = size_t(tc.rows) * size_t(tc.conv_dim);
        const size_t ab_elems = size_t(tc.rows) * 32ULL;
        const size_t out_elems = size_t(tc.rows) * size_t(tc.d_inner);
        Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w), d_past(tc.past);
        Buffer d_dt(tc.dt), d_a(tc.a_vec), d_state(tc.state), d_onorm(tc.o_norm);
        Buffer d_raw(qkv_elems * 4ULL), d_qkv(qkv_elems * 4ULL);
        Buffer d_al(ab_elems * 4ULL), d_be(ab_elems * 4ULL);
        Buffer d_gated(out_elems * 4ULL), d_xh(out_elems * 2ULL), d_hd(32ULL * 4ULL);
        Buffer d_mis_qg(tc.qkv_gate.size() * 4ULL + 4ULL), d_mis_qkv(qkv_elems * 4ULL + 4ULL);
        Buffer d_mis_st(tc.state.size() * 4ULL + 4ULL), d_mis_on(tc.o_norm.size() * 4ULL + 4ULL);
        Buffer d_mis_g(out_elems * 4ULL + 4ULL), d_mis_xh(out_elems * 2ULL + 4ULL);

        ck(g::memset_async(d_raw.ptr, 0xFF, qkv_elems * 4ULL, s));
        ck(g::stream_synchronize(s));
        const bool rejected =
            md::gdn_a10_adjoint_tree16_raw(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                           d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr,
                                           128, 32, 16, 17, 1e-6f, s, 1u) ||
            md::gdn_a10_adjoint_tree16_raw(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                           d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr,
                                           128, 32, 16, 8, 1e-6f, s, 0u) ||
            md::gdn_a10_adjoint_tree16_raw(d_mis_qg.as() + 1, d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                           d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr,
                                           128, 32, 16, 8, 1e-6f, s, 1u) ||
            md::gdn_a10_adjoint_tree16_raw(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_mis_qkv.as() + 1, d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                           d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr,
                                           128, 32, 16, 8, 1e-6f, s, 1u) ||
            md::gdn_a10_adjoint_tree16_raw(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), d_mis_st.as() + 1, d_onorm.as(),
                                           d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr,
                                           128, 32, 16, 8, 1e-6f, s, 1u) ||
            md::gdn_a10_adjoint_tree16_raw(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), d_state.as(), d_mis_on.as() + 1,
                                           d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr,
                                           128, 32, 16, 8, 1e-6f, s, 1u) ||
            md::gdn_a10_adjoint_tree16_raw(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                           d_mis_g.as() + 1, d_xh.ptr, d_hd.as<uint32_t>(), nullptr,
                                           128, 32, 16, 8, 1e-6f, s, 1u) ||
            md::gdn_a10_adjoint_tree16_raw(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                           d_gated.as(), static_cast<uint8_t*>(d_mis_xh.ptr) + 4,
                                           d_hd.as<uint32_t>(), nullptr,
                                           128, 32, 16, 8, 1e-6f, s, 1u) ||
            md::gdn_a10_adjoint_tree16_raw(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                           d_gated.as(), static_cast<uint8_t*>(d_mis_xh.ptr) + 8,
                                           d_hd.as<uint32_t>(), nullptr,
                                           128, 32, 16, 8, 1e-6f, s, 1u) ||
            md::gdn_a10_adjoint_tree16_raw(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                           d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr,
                                           128, 32, 16, 8, 1e-6f, s, 65u) ||
            md::gdn_a10_adjoint_tree16_raw(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                           d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr,
                                           128, 32, 16, 0, 1e-6f, s, 1u) ||
            md::gdn_a10_adjoint_tree16_raw(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                           d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr,
                                           64, 32, 16, 8, 1e-6f, s, 1u) ||
            md::gdn_a10_adjoint_tree16_raw(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                           d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr,
                                           128, 65, 1, 8, 1e-6f, s, 1u) ||
            md::gdn_a10_adjoint_tree16_raw(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                           d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr,
                                           128, 32, 0, 8, 1e-6f, s, 1u) ||
            md::gdn_a10_adjoint_tree16_raw(nullptr, d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                           d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr,
                                           128, 32, 16, 8, 1e-6f, s, 1u) ||
            md::gdn_a10_adjoint_tree16_raw(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), nullptr, d_onorm.as(),
                                           d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr,
                                           128, 32, 16, 8, 1e-6f, s, 1u) ||
            md::gdn_a10_adjoint_tree16_raw(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                           d_gated.as(), nullptr, d_hd.as<uint32_t>(), nullptr,
                                           128, 32, 16, 8, 1e-6f, s, 1u) ||
            md::gdn_a10_adjoint_tree16_raw(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                           d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                           d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                           d_gated.as(), d_xh.ptr, nullptr, nullptr,
                                           128, 32, 16, 8, 1e-6f, s, 1u);
        const auto raw_after = d_raw.read<uint32_t>(qkv_elems);
        bool untouched = true;
        for (uint32_t w : raw_after) {
            if (w != 0xFFFFFFFFu) { untouched = false; break; }
        }
        if (rejected || !untouched) {
            std::printf("FAIL adjoint_tree16 guard checks: rejected=%d untouched=%d\n", int(rejected), int(untouched));
            ++bad;
        }
    }

    float max_raw = 0.0f, max_qkv = 0.0f, max_ab = 0.0f, max_gated = 0.0f, max_xh_rel = 0.0f;
    int max_ulp_sig = 0, max_ulp_all = 0;
    float worst_ref = 0.0f, worst_got = 0.0f;
    size_t total_checks = 0;

    auto slice_f32 = [](const std::vector<float>& v, size_t n) {
        return std::vector<float>(v.begin(), v.begin() + std::ptrdiff_t(n));
    };

    for (const auto& ac : cases) {
        GdnTestCase tc(ac.vh, ac.kh, ac.rows, rng);
        if (ac.regime == Regime::HighDB1) {
            std::fill(tc.dt.begin(), tc.dt.end(), 0.0f);
            std::fill(tc.a_vec.begin(), tc.a_vec.end(), -1.5e-4f);
            for (int t = 0; t < ac.rows; ++t) {
                float* ba = tc.beta_alpha.data() + size_t(t) * size_t(2 * ac.vh);
                for (int h = 0; h < ac.vh; ++h) {
                    ba[h] = 9.5f;
                    ba[ac.vh + h] = 0.0f;
                }
            }
        } else if (ac.regime == Regime::TinyD) {
            std::fill(tc.a_vec.begin(), tc.a_vec.end(), -12.0f);
            std::uniform_real_distribution<float> gd(0.5f, 2.5f);
            for (int t = 0; t < ac.rows; ++t) {
                float* ba = tc.beta_alpha.data() + size_t(t) * size_t(2 * ac.vh);
                for (int h = 0; h < ac.vh; ++h) ba[ac.vh + h] = gd(rng);
            }
        }

        const int n_valid = ac.has_tree ? std::min(ac.rows, int(ac.tree.n)) : ac.rows;
        const size_t qkv_elems = size_t(ac.rows) * size_t(tc.conv_dim);
        const size_t ab_elems = size_t(ac.rows) * size_t(ac.vh);
        const size_t out_elems = size_t(ac.rows) * size_t(tc.d_inner);
        const size_t qkv_valid = size_t(n_valid) * size_t(tc.conv_dim);
        const size_t ab_valid = size_t(n_valid) * size_t(ac.vh);
        const size_t state_elems = size_t(ac.vh) * 128ULL * 128ULL;
        const size_t past_elems = size_t(tc.conv_dim) * 3ULL;

        Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w), d_past(tc.past);
        Buffer d_dt(tc.dt), d_a(tc.a_vec), d_state(tc.state), d_onorm(tc.o_norm);
        Buffer d_tree(sizeof(p::PolyTreeSpec16));
        if (ac.has_tree) d_tree.put(&ac.tree, sizeof(p::PolyTreeSpec16));
        const p::PolyTreeSpec16* tree_p = ac.has_tree ? d_tree.as<p::PolyTreeSpec16>() : nullptr;

        Buffer d_ref_raw(qkv_elems * 4ULL), d_ref_qkv(qkv_elems * 4ULL);
        Buffer d_ref_al(ab_elems * 4ULL), d_ref_be(ab_elems * 4ULL);
        Buffer d_ref_gated(out_elems * 4ULL), d_ref_xh(out_elems * 2ULL);
        Buffer d_ref_hd(size_t(ac.vh) * sizeof(uint32_t));
        ck(g::memset_async(d_ref_hd.ptr, 0, size_t(ac.vh) * sizeof(uint32_t), s));
        ck(g::memset_async(d_ref_raw.ptr, 0xFF, qkv_elems * 4ULL, s));
        ck(g::memset_async(d_ref_qkv.ptr, 0xFF, qkv_elems * 4ULL, s));
        ck(g::memset_async(d_ref_al.ptr, 0xFF, ab_elems * 4ULL, s));
        ck(g::memset_async(d_ref_be.ptr, 0xFF, ab_elems * 4ULL, s));
        ck(g::memset_async(d_ref_gated.ptr, 0xFF, out_elems * 4ULL, s));
        ck(g::memset_async(d_ref_xh.ptr, 0xFF, out_elems * 2ULL, s));

        if (tree_p) {
            md::q4_gdn_conv_l2_gates_ro_tree16_launch(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                                      d_ref_raw.as(), d_ref_qkv.as(), d_ref_al.as(), d_ref_be.as(),
                                                      d_dt.as(), d_a.as(), tree_p,
                                                      s_dim, ac.vh, ac.kh, ac.rows, tc.eps, s);
            (void) md::gdn_a10_state_out_h_ro_tree16_raw(d_qg.as(), d_ref_qkv.as(), d_ref_al.as(), d_ref_be.as(),
                                                         d_state.as(), d_onorm.as(), d_ref_gated.as(), d_ref_xh.ptr,
                                                         d_ref_hd.as<uint32_t>(), tree_p,
                                                         s_dim, ac.vh, ac.kh, ac.rows, tc.eps, s, 1u);
        } else {
            md::q4_gdn_conv_l2_gates_ro_launch(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                               d_ref_raw.as(), d_ref_qkv.as(), d_ref_al.as(), d_ref_be.as(),
                                               d_dt.as(), d_a.as(), s_dim, ac.vh, ac.kh, ac.rows, tc.eps, s);
            (void) md::gdn_a10_state_out_h_raw(true, d_qg.as(), d_ref_qkv.as(), d_ref_al.as(), d_ref_be.as(),
                                               d_state.as(), d_onorm.as(), d_ref_gated.as(), d_ref_xh.ptr,
                                               d_ref_hd.as<uint32_t>(), s_dim, ac.vh, ac.kh, ac.rows, tc.eps, s, 1u);
        }
        ck(g::stream_synchronize(s));
        const auto ref_raw = slice_f32(d_ref_raw.read(qkv_elems), qkv_valid);
        const auto ref_qkv = slice_f32(d_ref_qkv.read(qkv_elems), qkv_valid);
        const auto ref_al = slice_f32(d_ref_al.read(ab_elems), ab_valid);
        const auto ref_be = slice_f32(d_ref_be.read(ab_elems), ab_valid);
        const auto ref_gated = d_ref_gated.read(out_elems);
        const auto ref_xh = d_ref_xh.read<uint16_t>(out_elems);

        Buffer d_raw(qkv_elems * 4ULL), d_qkv(qkv_elems * 4ULL);
        Buffer d_al(ab_elems * 4ULL), d_be(ab_elems * 4ULL);
        Buffer d_gated(out_elems * 4ULL), d_xh(out_elems * 2ULL);
        Buffer d_hd1(size_t(ac.vh) * sizeof(uint32_t));
        Buffer d_hd32(size_t(ac.vh) * size_t(kPadStride) * sizeof(uint32_t));
        std::vector<uint32_t> hd32_init(size_t(ac.vh) * size_t(kPadStride), kCanary);
        for (int h = 0; h < ac.vh; ++h) hd32_init[size_t(h) * size_t(kPadStride)] = 0u;

        for (uint32_t hd_stride : {1u, kPadStride}) {
            ck(g::memset_async(d_raw.ptr, 0xFF, qkv_elems * 4ULL, s));
            ck(g::memset_async(d_qkv.ptr, 0xFF, qkv_elems * 4ULL, s));
            ck(g::memset_async(d_al.ptr, 0xFF, ab_elems * 4ULL, s));
            ck(g::memset_async(d_be.ptr, 0xFF, ab_elems * 4ULL, s));
            ck(g::memset_async(d_gated.ptr, 0xFF, out_elems * 4ULL, s));
            ck(g::memset_async(d_xh.ptr, 0xFF, out_elems * 2ULL, s));
            uint32_t* hd_ptr = nullptr;
            if (hd_stride == 1u) {
                ck(g::memset_async(d_hd1.ptr, 0, size_t(ac.vh) * sizeof(uint32_t), s));
                hd_ptr = d_hd1.as<uint32_t>();
            } else {
                d_hd32.put(hd32_init.data(), hd32_init.size() * sizeof(uint32_t));
                hd_ptr = d_hd32.as<uint32_t>();
            }
            const bool ok = md::gdn_a10_adjoint_tree16_raw(
                d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                d_gated.as(), d_xh.ptr, hd_ptr, tree_p,
                s_dim, ac.vh, ac.kh, ac.rows, tc.eps, s, hd_stride);
            ck(g::stream_synchronize(s));
            if (!ok) {
                std::printf("FAIL adjoint_tree16(%s, st=%u): returned false\n", ac.name, hd_stride);
                ++bad;
                continue;
            }
            const auto s_raw = check_f32(slice_f32(d_raw.read(qkv_elems), qkv_valid), ref_raw, 1e-6f);
            const auto s_qkv = check_f32(slice_f32(d_qkv.read(qkv_elems), qkv_valid), ref_qkv, 1e-4f);
            const auto s_al = check_f32(slice_f32(d_al.read(ab_elems), ab_valid), ref_al, 1e-4f);
            const auto s_be = check_f32(slice_f32(d_be.read(ab_elems), ab_valid), ref_be, 1e-4f);
            const auto s_g = check_f32(d_gated.read(out_elems), ref_gated, 1e-4f);
            const auto got_xh_v = d_xh.read<uint16_t>(out_elems);
            const auto s_xh = check_f16(got_xh_v, ref_xh, 1e-3f, 2);
            int ulp_sig = 0, wu_all = 0;
            size_t wi_all = 0;
            for (size_t i = 0; i < ref_xh.size(); ++i) {
                const int u = std::abs(fp16_ordered(got_xh_v[i]) - fp16_ordered(ref_xh[i]));
                if (u > wu_all) { wu_all = u; wi_all = i; }
                if (std::fabs(ggml_fp16_to_fp32(ref_xh[i])) >= 1e-3f) ulp_sig = std::max(ulp_sig, u);
            }
            const bool hd_ok = (hd_stride == 1u)
                                   ? check_head_done_zero(d_hd1, ac.vh, ac.name)
                                   : check_head_done_padded_canary(d_hd32, ac.vh, kPadStride, kCanary, ac.name);
            max_raw = std::max(max_raw, s_raw.rel_err);
            max_qkv = std::max(max_qkv, s_qkv.rel_err);
            max_ab = std::max(max_ab, std::max(s_al.rel_err, s_be.rel_err));
            max_gated = std::max(max_gated, s_g.rel_err);
            max_xh_rel = std::max(max_xh_rel, s_xh.rel_err);
            max_ulp_sig = std::max(max_ulp_sig, ulp_sig);
            if (wu_all > max_ulp_all) {
                max_ulp_all = wu_all;
                worst_ref = ggml_fp16_to_fp32(ref_xh[wi_all]);
                worst_got = ggml_fp16_to_fp32(got_xh_v[wi_all]);
            }
            const bool xh_ok = std::isfinite(s_xh.max_abs) && s_xh.rel_err <= 1e-3f && ulp_sig <= 2;
            if (!s_raw.ok || !s_qkv.ok || !s_al.ok || !s_be.ok || !s_g.ok || !xh_ok || !hd_ok) {
                std::printf("FAIL adjoint_tree16(%s, st=%u): raw=%g qkv=%g al=%g be=%g g=%g xh_rel=%g ulp_sig=%d ulp_all=%d hd=%d\n",
                            ac.name, hd_stride, s_raw.rel_err, s_qkv.rel_err, s_al.rel_err, s_be.rel_err,
                            s_g.rel_err, s_xh.rel_err, ulp_sig, wu_all, int(hd_ok));
                ++bad;
            }
            ++total_checks;
        }

        const auto state_after = d_state.read(state_elems);
        const auto past_after = d_past.read(past_elems);
        if (std::memcmp(state_after.data(), tc.state.data(), state_elems * 4ULL) != 0 ||
            std::memcmp(past_after.data(), tc.past.data(), past_elems * 4ULL) != 0) {
            std::printf("FAIL adjoint_tree16(%s): read-only state or past mutated!\n", ac.name);
            ++bad;
        }
    }

    // Extreme-value / d_tree->n == 0 / NaN-in-padding-rows checks under fast_math=true.
    {
        constexpr int vh = 32, kh = 16, rows = 12;
        const float qnan = std::numeric_limits<float>::quiet_NaN();

        // (a) trunc_n0_r12: d_tree->n == 0 with NaN-filled qkv_gate & beta_alpha.
        {
            GdnTestCase tc(vh, kh, rows, rng);
            std::fill(tc.qkv_gate.begin(), tc.qkv_gate.end(), qnan);
            std::fill(tc.beta_alpha.begin(), tc.beta_alpha.end(), qnan);
            p::PolyTreeSpec16 t0{};
            t0.n = 0;
            const size_t qkv_elems = size_t(rows) * size_t(tc.conv_dim);
            const size_t ab_elems = size_t(rows) * size_t(vh);
            const size_t out_elems = size_t(rows) * size_t(tc.d_inner);
            Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w), d_past(tc.past);
            Buffer d_dt(tc.dt), d_a(tc.a_vec), d_state(tc.state), d_onorm(tc.o_norm);
            Buffer d_t0(sizeof(p::PolyTreeSpec16));
            d_t0.put(&t0, sizeof(p::PolyTreeSpec16));
            Buffer d_raw(qkv_elems * 4ULL), d_qkv(qkv_elems * 4ULL);
            Buffer d_al(ab_elems * 4ULL), d_be(ab_elems * 4ULL);
            Buffer d_gated(out_elems * 4ULL), d_xh(out_elems * 2ULL);
            Buffer d_hd(size_t(vh) * sizeof(uint32_t));
            ck(g::memset_async(d_gated.ptr, 0xFF, out_elems * 4ULL, s));
            ck(g::memset_async(d_xh.ptr, 0xFF, out_elems * 2ULL, s));
            ck(g::memset_async(d_hd.ptr, 0, size_t(vh) * sizeof(uint32_t), s));
            const bool ok = md::gdn_a10_adjoint_tree16_raw(
                d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(), d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(),
                d_t0.as<p::PolyTreeSpec16>(), s_dim, vh, kh, rows, tc.eps, s, 1u);
            ck(g::stream_synchronize(s));
            const auto got_g = d_gated.read<uint32_t>(out_elems);
            const auto got_xh = d_xh.read<uint16_t>(out_elems);
            bool z_ok = true;
            for (uint32_t w : got_g) { if (w != 0u) { z_ok = false; break; } }
            for (uint16_t h : got_xh) { if (h != 0u) { z_ok = false; break; } }
            if (!ok || !z_ok || !check_head_done_zero(d_hd, vh, "trunc_n0_r12")) {
                std::printf("FAIL trunc_n0_r12: ok=%d zeros=%d\n", int(ok), int(z_ok));
                ++bad;
            }
            ++total_checks;
        }

        // (b) extreme_pm120_r12: inputs driving sigmoid/softplus into [-120, 120] and [-120, 40],
        //     with NaN in padding rows [8..11] of qkv_gate & beta_alpha.
        {
            constexpr int n_valid = 8;
            GdnTestCase tc(vh, kh, rows, rng);
            const p::PolyTreeSpec16 t8 = make_test_tree16({-1, 0, 1, 2, 3, 0, 5, 1});
            std::uniform_real_distribution<float> d120(-120.0f, 120.0f);
            std::uniform_real_distribution<float> dga(-120.0f, 40.0f);
            for (int t = 0; t < rows; ++t) {
                float* qg_row = tc.qkv_gate.data() + size_t(t) * size_t(tc.conv_dim + tc.d_inner);
                float* ba_row = tc.beta_alpha.data() + size_t(t) * size_t(2 * vh);
                if (t < n_valid) {
                    for (int c = 0; c < tc.conv_dim; ++c) qg_row[c] = (c & 1) ? -120.0f : 120.0f;
                    for (int c = 0; c < tc.d_inner; ++c) qg_row[tc.conv_dim + c] = d120(rng);
                    for (int h = 0; h < vh; ++h) {
                        ba_row[h] = (h & 1) ? -120.0f : 120.0f;
                        ba_row[vh + h] = dga(rng);
                    }
                    if (t == 0 && vh >= 4) {
                        ba_row[vh + 0] = -120.0f;
                        ba_row[vh + 1] = -90.0f;
                        ba_row[vh + 2] = 20.5f;
                        ba_row[vh + 3] = 40.0f;
                    }
                } else {
                    std::fill(qg_row, qg_row + tc.conv_dim + tc.d_inner, qnan);
                    std::fill(ba_row, ba_row + 2 * vh, qnan);
                }
            }
            std::fill(tc.conv_w.begin(), tc.conv_w.end(), 0.25f);
            std::fill(tc.dt.begin(), tc.dt.end(), 0.0f);
            std::fill(tc.a_vec.begin(), tc.a_vec.end(), -0.5f);
            const size_t qkv_elems = size_t(rows) * size_t(tc.conv_dim);
            const size_t ab_elems = size_t(rows) * size_t(vh);
            const size_t out_elems = size_t(rows) * size_t(tc.d_inner);
            const size_t qkv_valid = size_t(n_valid) * size_t(tc.conv_dim);
            const size_t ab_valid = size_t(n_valid) * size_t(vh);
            const size_t out_valid = size_t(n_valid) * size_t(tc.d_inner);

            Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w), d_past(tc.past);
            Buffer d_dt(tc.dt), d_a(tc.a_vec), d_state(tc.state), d_onorm(tc.o_norm);
            Buffer d_t8(sizeof(p::PolyTreeSpec16));
            d_t8.put(&t8, sizeof(p::PolyTreeSpec16));
            Buffer d_ref_raw(qkv_elems * 4ULL), d_ref_qkv(qkv_elems * 4ULL);
            Buffer d_ref_al(ab_elems * 4ULL), d_ref_be(ab_elems * 4ULL);
            Buffer d_ref_g(out_elems * 4ULL), d_ref_xh(out_elems * 2ULL);
            Buffer d_hd(size_t(vh) * sizeof(uint32_t));
            ck(g::memset_async(d_hd.ptr, 0, size_t(vh) * sizeof(uint32_t), s));
            md::q4_gdn_conv_l2_gates_ro_tree16_launch(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                                      d_ref_raw.as(), d_ref_qkv.as(), d_ref_al.as(), d_ref_be.as(),
                                                      d_dt.as(), d_a.as(), d_t8.as<p::PolyTreeSpec16>(),
                                                      s_dim, vh, kh, rows, tc.eps, s);
            (void) md::gdn_a10_state_out_h_ro_tree16_raw(d_qg.as(), d_ref_qkv.as(), d_ref_al.as(), d_ref_be.as(),
                                                         d_state.as(), d_onorm.as(), d_ref_g.as(), d_ref_xh.ptr,
                                                         d_hd.as<uint32_t>(), d_t8.as<p::PolyTreeSpec16>(),
                                                         s_dim, vh, kh, rows, tc.eps, s, 1u);
            ck(g::stream_synchronize(s));

            Buffer d_raw(qkv_elems * 4ULL), d_qkv(qkv_elems * 4ULL);
            Buffer d_al(ab_elems * 4ULL), d_be(ab_elems * 4ULL);
            Buffer d_g(out_elems * 4ULL), d_xh(out_elems * 2ULL);
            ck(g::memset_async(d_g.ptr, 0xFF, out_elems * 4ULL, s));
            ck(g::memset_async(d_xh.ptr, 0xFF, out_elems * 2ULL, s));
            ck(g::memset_async(d_hd.ptr, 0, size_t(vh) * sizeof(uint32_t), s));
            const bool ok = md::gdn_a10_adjoint_tree16_raw(
                d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(), d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(),
                d_t8.as<p::PolyTreeSpec16>(), s_dim, vh, kh, rows, tc.eps, s, 1u);
            ck(g::stream_synchronize(s));

            const auto got_raw = d_raw.read(qkv_valid), ref_raw = d_ref_raw.read(qkv_valid);
            const auto got_qkv = d_qkv.read(qkv_valid), ref_qkv = d_ref_qkv.read(qkv_valid);
            const auto got_al = d_al.read(ab_valid), ref_al = d_ref_al.read(ab_valid);
            const auto got_be = d_be.read(ab_valid), ref_be = d_ref_be.read(ab_valid);
            const auto got_g_all = d_g.read(out_elems), ref_g_all = d_ref_g.read(out_elems);
            const auto got_xh_all = d_xh.read<uint16_t>(out_elems), ref_xh_all = d_ref_xh.read<uint16_t>(out_elems);

            auto count_nonfinite_f32 = [](const std::vector<float>& v, size_t n) {
                size_t nf = 0;
                for (size_t i = 0; i < n; ++i) if (!std::isfinite(v[i])) ++nf;
                return nf;
            };
            auto count_nonfinite_f16 = [](const std::vector<uint16_t>& v, size_t n) {
                size_t nf = 0;
                for (size_t i = 0; i < n; ++i) if (!std::isfinite(ggml_fp16_to_fp32(v[i]))) ++nf;
                return nf;
            };
            const size_t nf_qkv = count_nonfinite_f32(got_qkv, qkv_valid);
            const size_t nf_al = count_nonfinite_f32(got_al, ab_valid);
            const size_t nf_be = count_nonfinite_f32(got_be, ab_valid);
            const size_t nf_g = count_nonfinite_f32(got_g_all, out_valid);
            const size_t nf_xh = count_nonfinite_f16(got_xh_all, out_valid);

            bool pad_zero_ok = true;
            for (size_t i = out_valid; i < out_elems; ++i) {
                uint32_t gw = 0;
                std::memcpy(&gw, &got_g_all[i], 4);
                if (gw != 0u || got_xh_all[i] != 0u) { pad_zero_ok = false; break; }
            }
            const auto s_raw = check_f32(got_raw, ref_raw, 1e-6f);
            const auto s_qkv = check_f32(got_qkv, ref_qkv, 1e-4f);
            const auto s_al = check_f32(got_al, ref_al, 1e-4f);
            const auto s_be = check_f32(got_be, ref_be, 1e-4f);
            const auto s_g = check_f32(slice_f32(got_g_all, out_valid), slice_f32(ref_g_all, out_valid), 1e-4f);
            std::vector<uint16_t> got_xh_v(got_xh_all.begin(), got_xh_all.begin() + std::ptrdiff_t(out_valid));
            std::vector<uint16_t> ref_xh_v(ref_xh_all.begin(), ref_xh_all.begin() + std::ptrdiff_t(out_valid));
            const auto s_xh = check_f16(got_xh_v, ref_xh_v, 1e-3f, 2);
            int ulp_sig = 0;
            for (size_t i = 0; i < out_valid; ++i) {
                if (std::fabs(ggml_fp16_to_fp32(ref_xh_v[i])) >= 1e-3f) {
                    ulp_sig = std::max(ulp_sig, std::abs(fp16_ordered(got_xh_v[i]) - fp16_ordered(ref_xh_v[i])));
                }
            }
            const bool xh_ok = std::isfinite(s_xh.max_abs) && s_xh.rel_err <= 1e-3f && ulp_sig <= 2;
            const bool hd_ok = check_head_done_zero(d_hd, vh, "extreme_pm120_r12");
            if (!ok || nf_qkv || nf_al || nf_be || nf_g || nf_xh || !pad_zero_ok ||
                !s_raw.ok || !s_qkv.ok || !s_al.ok || !s_be.ok || !s_g.ok || !xh_ok || !hd_ok) {
                std::printf("FAIL extreme_pm120_r12: ok=%d nf=(qkv:%zu al:%zu be:%zu g:%zu xh:%zu) "
                            "pad_z=%d raw=%g qkv=%g al=%g be=%g g=%g xh_rel=%g ulp_sig=%d hd=%d\n",
                            int(ok), nf_qkv, nf_al, nf_be, nf_g, nf_xh, int(pad_zero_ok),
                            s_raw.rel_err, s_qkv.rel_err, s_al.rel_err, s_be.rel_err,
                            s_g.rel_err, s_xh.rel_err, ulp_sig, int(hd_ok));
                ++bad;
            } else {
                std::printf("PASS extreme_pm120_r12 + trunc_n0_r12 + NaN-padding "
                            "(nf=0, qkv=%g al=%g be=%g g=%g xh_rel=%g ulp_sig=%d, pad_zeros=ok)\n",
                            s_qkv.rel_err, s_al.rel_err, s_be.rel_err, s_g.rel_err, s_xh.rel_err, ulp_sig);
            }
            ++total_checks;
        }
    }

    // 1,000-iter zero-host-sync coherence stress (8 rotating slots, rows=12, bushy12, stride=32 canary).
    {
        constexpr int vh = 32, kh = 16, rows = 12, kSlots = 8;
        GdnTestCase tc(vh, kh, rows, rng);
        const size_t qkv_elems = size_t(rows) * size_t(tc.conv_dim);
        const size_t ab_elems = size_t(rows) * size_t(vh);
        const size_t out_elems = size_t(rows) * size_t(tc.d_inner);

        Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w), d_past(tc.past);
        Buffer d_dt(tc.dt), d_a(tc.a_vec), d_state(tc.state), d_onorm(tc.o_norm);
        Buffer d_tree(sizeof(p::PolyTreeSpec16));
        d_tree.put(&bushy12, sizeof(p::PolyTreeSpec16));
        Buffer d_raw(qkv_elems * 4ULL), d_qkv(qkv_elems * 4ULL);
        Buffer d_al(ab_elems * 4ULL), d_be(ab_elems * 4ULL);
        Buffer d_hd_pad(size_t(vh) * size_t(kPadStride) * sizeof(uint32_t));
        std::vector<uint32_t> hd_init(size_t(vh) * size_t(kPadStride), kCanary);
        for (int h = 0; h < vh; ++h) hd_init[size_t(h) * size_t(kPadStride)] = 0u;
        d_hd_pad.put(hd_init.data(), hd_init.size() * sizeof(uint32_t));

        std::vector<std::unique_ptr<Buffer>> g_slots, xh_slots;
        for (int i = 0; i < kSlots; ++i) {
            g_slots.push_back(std::make_unique<Buffer>(out_elems * 4ULL));
            xh_slots.push_back(std::make_unique<Buffer>(out_elems * 2ULL));
        }

        (void) md::gdn_a10_adjoint_tree16_raw(
            d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
            d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(), g_slots[0]->as(), xh_slots[0]->ptr,
            d_hd_pad.as<uint32_t>(), d_tree.as<p::PolyTreeSpec16>(), s_dim, vh, kh, rows, tc.eps, s, kPadStride);
        ck(g::stream_synchronize(s));
        const auto ref_xh = xh_slots[0]->read<uint16_t>(out_elems);

        for (int it = 0; it < 1000; ++it) {
            const size_t sl = size_t(it % kSlots);
            if (!md::gdn_a10_adjoint_tree16_raw(
                    d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                    d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(), g_slots[sl]->as(), xh_slots[sl]->ptr,
                    d_hd_pad.as<uint32_t>(), d_tree.as<p::PolyTreeSpec16>(), s_dim, vh, kh, rows, tc.eps, s,
                    kPadStride)) {
                std::printf("FAIL adjoint_tree16 stress iter=%d returned false\n", it);
                ++bad;
                break;
            }
        }
        ck(g::stream_synchronize(s));
        if (!check_head_done_padded_canary(d_hd_pad, vh, kPadStride, kCanary, "adjoint_tree16_stress_1000")) ++bad;
        for (int sl = 0; sl < kSlots; ++sl) {
            if (xh_slots[size_t(sl)]->read<uint16_t>(out_elems) != ref_xh) {
                std::printf("FAIL adjoint_tree16 stress slot=%d: output mismatch\n", sl);
                ++bad;
            }
        }
    }

    // Metal ICB Graph capture & 3x bitwise-identical replay (2 invocations = 4 dispatches >= ICB threshold,
    // both d_tree != nullptr rows=12 & d_tree == nullptr rows=6, poisoning & verifying ALL 6 writable buffers).
    {
        auto test_icb = [&](const char* tag, int rows, bool use_tree, const p::PolyTreeSpec16& t0,
                            const p::PolyTreeSpec16& t1, const p::PolyTreeSpec16& t2) {
            constexpr int vh = 32, kh = 16;
            GdnTestCase tc(vh, kh, rows, rng);
            GdnTestCase tc2(vh, kh, rows, rng);
            const size_t qkv_elems = size_t(rows) * size_t(tc.conv_dim);
            const size_t ab_elems = size_t(rows) * size_t(vh);
            const size_t out_elems = size_t(rows) * size_t(tc.d_inner);
            struct SlotIn { Buffer qg, ba, cw, past, dt, a, state, onorm; };
            struct SlotOut { Buffer raw, qkv, al, be, gated, xh; };
            SlotIn in0{Buffer(tc.qkv_gate), Buffer(tc.beta_alpha), Buffer(tc.conv_w), Buffer(tc.past),
                       Buffer(tc.dt), Buffer(tc.a_vec), Buffer(tc.state), Buffer(tc.o_norm)};
            SlotIn in1{Buffer(tc2.qkv_gate), Buffer(tc2.beta_alpha), Buffer(tc2.conv_w), Buffer(tc2.past),
                       Buffer(tc2.dt), Buffer(tc2.a_vec), Buffer(tc2.state), Buffer(tc2.o_norm)};
            SlotOut out0{Buffer(qkv_elems * 4ULL), Buffer(qkv_elems * 4ULL), Buffer(ab_elems * 4ULL),
                         Buffer(ab_elems * 4ULL), Buffer(out_elems * 4ULL), Buffer(out_elems * 2ULL)};
            SlotOut out1{Buffer(qkv_elems * 4ULL), Buffer(qkv_elems * 4ULL), Buffer(ab_elems * 4ULL),
                         Buffer(ab_elems * 4ULL), Buffer(out_elems * 4ULL), Buffer(out_elems * 2ULL)};
            auto poison_slot = [&](SlotOut& o, uint8_t pat) {
                ck(g::memset_async(o.raw.ptr, pat, qkv_elems * 4ULL, s));
                ck(g::memset_async(o.qkv.ptr, pat, qkv_elems * 4ULL, s));
                ck(g::memset_async(o.al.ptr, pat, ab_elems * 4ULL, s));
                ck(g::memset_async(o.be.ptr, pat, ab_elems * 4ULL, s));
                ck(g::memset_async(o.gated.ptr, pat, out_elems * 4ULL, s));
                ck(g::memset_async(o.xh.ptr, pat, out_elems * 2ULL, s));
            };
            auto snap_slot = [&](SlotOut& o) {
                struct Snap {
                    std::vector<uint32_t> raw, qkv, al, be, gated;
                    std::vector<uint16_t> xh;
                };
                return Snap{o.raw.read<uint32_t>(qkv_elems), o.qkv.read<uint32_t>(qkv_elems),
                            o.al.read<uint32_t>(ab_elems), o.be.read<uint32_t>(ab_elems),
                            o.gated.read<uint32_t>(out_elems), o.xh.read<uint16_t>(out_elems)};
            };
            Buffer d_hd(size_t(vh) * size_t(kPadStride) * sizeof(uint32_t));
            std::vector<uint32_t> hd_init(size_t(vh) * size_t(kPadStride), kCanary);
            for (int h = 0; h < vh; ++h) hd_init[size_t(h) * size_t(kPadStride)] = 0u;
            d_hd.put(hd_init.data(), hd_init.size() * sizeof(uint32_t));
            Buffer d_tree(sizeof(p::PolyTreeSpec16));
            const p::PolyTreeSpec16* tree_p = use_tree ? d_tree.as<p::PolyTreeSpec16>() : nullptr;
            if (use_tree) d_tree.put(&t0, sizeof(p::PolyTreeSpec16));

            auto run_pair = [&]() -> bool {
                const bool ok0 = md::gdn_a10_adjoint_tree16_raw(
                    in0.qg.as(), in0.ba.as(), in0.cw.as(), in0.past.as(),
                    out0.raw.as(), out0.qkv.as(), out0.al.as(), out0.be.as(),
                    in0.dt.as(), in0.a.as(), in0.state.as(), in0.onorm.as(),
                    out0.gated.as(), out0.xh.ptr, d_hd.as<uint32_t>(), tree_p,
                    s_dim, vh, kh, rows, tc.eps, s, kPadStride);
                const bool ok1 = md::gdn_a10_adjoint_tree16_raw(
                    in1.qg.as(), in1.ba.as(), in1.cw.as(), in1.past.as(),
                    out1.raw.as(), out1.qkv.as(), out1.al.as(), out1.be.as(),
                    in1.dt.as(), in1.a.as(), in1.state.as(), in1.onorm.as(),
                    out1.gated.as(), out1.xh.ptr, d_hd.as<uint32_t>(), tree_p,
                    s_dim, vh, kh, rows, tc2.eps, s, kPadStride);
                return ok0 && ok1;
            };

            g::Graph gr{};
            g::GraphExec ex{};
            ck(g::begin_capture(s));
            const bool cap_ok = run_pair();
            ck(g::end_capture(s, &gr));
            if (!cap_ok) {
                std::printf("FAIL %s ICB capture: gdn_a10_adjoint_tree16_raw returned false\n", tag);
                ++bad;
            }
            ck(g::graph_instantiate(&ex, gr));

            const p::PolyTreeSpec16* reps[3] = {&t0, &t1, &t2};
            for (int rep = 0; rep < 3; ++rep) {
                if (use_tree) d_tree.put(reps[rep], sizeof(p::PolyTreeSpec16));
                poison_slot(out0, 0xA5);
                poison_slot(out1, 0xA5);
                ck(g::graph_launch(ex, s));
                ck(g::stream_synchronize(s));
                if (!check_head_done_padded_canary(d_hd, vh, kPadStride, kCanary, tag)) ++bad;
                const auto g0 = snap_slot(out0), g1 = snap_slot(out1);

                poison_slot(out0, 0x7F);
                poison_slot(out1, 0x7F);
                const bool eager_ok = run_pair();
                ck(g::stream_synchronize(s));
                if (!eager_ok) {
                    std::printf("FAIL %s ICB eager rep=%d: returned false\n", tag, rep);
                    ++bad;
                }
                const auto e0 = snap_slot(out0), e1 = snap_slot(out1);
                if (g0.raw != e0.raw || g0.qkv != e0.qkv || g0.al != e0.al ||
                    g0.be != e0.be || g0.gated != e0.gated || g0.xh != e0.xh ||
                    g1.raw != e1.raw || g1.qkv != e1.qkv || g1.al != e1.al ||
                    g1.be != e1.be || g1.gated != e1.gated || g1.xh != e1.xh) {
                    std::printf("FAIL %s ICB replay rep=%d: diverged from eager across writable buffers\n", tag, rep);
                    ++bad;
                }
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        };
        const p::PolyTreeSpec16 t12_a = make_test_tree16({-1, 0, 1, 2, 3, 0, 5, 1, 7, 2, 5, 6});
        const p::PolyTreeSpec16 t12_b = make_test_tree16({-1, 0, 1, 0, 3, 4, 1, 6, 7, 8, 9, 10});
        test_icb("icb_adjoint_tree12", 12, true, t12_a, t12_b, lin12);
        test_icb("icb_adjoint_lin6", 6, false, lin6, lin6, lin6);
    }

    if (bad == 0) {
        std::printf("PASS adjoint tree16 champion parity (%zu checks, 10 topos, 3 head shapes, 3 regimes, "
                    "stride=1/32 canary, 1000-iter stress, 3x ICB replay tree12+lin6, RO intact, guards ok)\n"
                    "     fm: raw=%g qkv=%g ab=%g gated=%g xh_rel=%g max_ulp_ge1e3=%d max_ulp_all=%d (at ref=%g got=%g)\n",
                    total_checks, max_raw, max_qkv, max_ab, max_gated, max_xh_rel,
                    max_ulp_sig, max_ulp_all, worst_ref, worst_got);
    }
    return bad;
}

void run_bench_adjoint(g::Stream s, std::mt19937& rng) {
    constexpr int kLayers = 30;
    constexpr int s_dim = 128;
    constexpr int v_heads = 32;
    constexpr int k_heads = 16;
    constexpr int max_rows = 16;
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qkv_b = 4ULL * size_t(max_rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(max_rows) * size_t(v_heads);

    GdnTestCase proto(v_heads, k_heads, max_rows, rng);
    struct LayerBuf {
        std::unique_ptr<Buffer> qg, ba, cw, past, raw, qkv, al, be, dt, a, state, onorm;
    };
    std::vector<LayerBuf> layers(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        auto& lb = layers[size_t(l)];
        lb.qg = std::make_unique<Buffer>(proto.qkv_gate);
        lb.ba = std::make_unique<Buffer>(proto.beta_alpha);
        lb.cw = std::make_unique<Buffer>(proto.conv_w);
        lb.past = std::make_unique<Buffer>(proto.past);
        lb.raw = std::make_unique<Buffer>(qkv_b);
        lb.qkv = std::make_unique<Buffer>(qkv_b);
        lb.al = std::make_unique<Buffer>(ab_b);
        lb.be = std::make_unique<Buffer>(ab_b);
        lb.dt = std::make_unique<Buffer>(proto.dt);
        lb.a = std::make_unique<Buffer>(proto.a_vec);
        lb.state = std::make_unique<Buffer>(proto.state);
        lb.onorm = std::make_unique<Buffer>(proto.o_norm);
    }

    Buffer d_gated(4ULL * size_t(max_rows) * size_t(d_inner));
    Buffer d_xh(2ULL * size_t(max_rows) * size_t(d_inner));
    Buffer d_hd(size_t(v_heads) * sizeof(uint32_t));
    ck(g::memset_async(d_hd.ptr, 0, size_t(v_heads) * sizeof(uint32_t), s));
    ck(g::stream_synchronize(s));

    auto measure_l = [&](auto&& run_l) -> double {
        for (int l = 0; l < kLayers; ++l) run_l(layers[size_t(l)]);
        ck(g::stream_synchronize(s));
        double best_ms = 1e30;
        constexpr int kRounds = 5;
        for (int rd = 0; rd < 3; ++rd) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < kRounds; ++r) {
                for (int l = 0; l < kLayers; ++l) run_l(layers[size_t(l)]);
            }
            ck(g::stream_synchronize(s));
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count() / kRounds;
            best_ms = std::min(best_ms, ms);
        }
        return best_ms;
    };

    std::printf("\n=== 30-Layer SLC-Cold Adjoint Tree16 Champion Benchmark (vh=%d, kh=%d, dim=%d) ===\n",
                v_heads, k_heads, s_dim);
    std::printf("%4s | %-22s | %9s | %9s | %12s | %12s\n",
                "rows", "variant", "us/layer", "30L ms/rd", "vs_base_tree", "vs_base_lin6");

    const double base_lin6_ms = measure_l([&](LayerBuf& lb) {
        md::q4_gdn_conv_l2_gates_ro_launch(lb.qg->as(), lb.ba->as(), lb.cw->as(), lb.past->as(),
                                           lb.raw->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                                           lb.dt->as(), lb.a->as(), s_dim, v_heads, k_heads, 6, 1e-6f, s);
        (void) md::gdn_a10_state_out_h_raw(true, lb.qg->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                                           lb.state->as(), lb.onorm->as(), d_gated.as(), d_xh.ptr,
                                           d_hd.as<uint32_t>(), s_dim, v_heads, k_heads, 6, 1e-6f, s, 1u);
    });
    auto print_row = [&](int rows, const char* name, double ms, double base_tree_ms) {
        if (base_tree_ms > 0.0) {
            std::printf("%4d | %-22s | %9.1f | %9.3f | %11.2fx | %11.2fx\n",
                        rows, name, (ms * 1000.0) / kLayers, ms, base_tree_ms / ms, base_lin6_ms / ms);
        } else {
            std::printf("%4d | %-22s | %9.1f | %9.3f | %12s | %11.2fx\n",
                        rows, name, (ms * 1000.0) / kLayers, ms, "-", base_lin6_ms / ms);
        }
    };
    print_row(6, "base_linear_p16", base_lin6_ms, 0.0);
    std::printf("-----+------------------------+-----------+-----------+--------------+-------------\n");

    std::vector<int8_t> bin16_par(16, -1);
    for (int i = 1; i < 15; ++i) bin16_par[size_t(i)] = int8_t((i - 1) / 2);
    bin16_par[15] = 7;

    struct BenchTopo { int rows; p::PolyTreeSpec16 tree; };
    const BenchTopo topos[] = {
        { 6, make_test_tree16({-1, 0, 0, 1, 1, 2})},
        { 8, make_test_tree16({-1, 0, 1, 2, 3, 4, 0, 1})},
        {10, make_test_tree16({-1, 0, 1, 2, 3, 4, 0, 1, 2, 3})},
        {12, make_test_tree16({-1, 0, 1, 2, 3, 0, 5, 1, 7, 2, 5, 6})},
        {16, make_test_tree16(bin16_par)},
    };
    Buffer d_tree(sizeof(p::PolyTreeSpec16));

    for (const auto& bt : topos) {
        const int rows = bt.rows;
        d_tree.put(&bt.tree, sizeof(p::PolyTreeSpec16));
        const p::PolyTreeSpec16* tree_p = d_tree.as<p::PolyTreeSpec16>();

        const double base_tree_ms = measure_l([&](LayerBuf& lb) {
            md::q4_gdn_conv_l2_gates_ro_tree16_launch(lb.qg->as(), lb.ba->as(), lb.cw->as(), lb.past->as(),
                                                      lb.raw->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                                                      lb.dt->as(), lb.a->as(), tree_p,
                                                      s_dim, v_heads, k_heads, rows, 1e-6f, s);
            (void) md::gdn_a10_state_out_h_ro_tree16_compact_raw(
                1, lb.qg->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                lb.state->as(), lb.onorm->as(), d_gated.as(), d_xh.ptr,
                d_hd.as<uint32_t>(), tree_p, s_dim, v_heads, k_heads, rows, 1e-6f, s, 1u);
        });
        const double adj_ms = measure_l([&](LayerBuf& lb) {
            (void) md::gdn_a10_adjoint_tree16_raw(
                lb.qg->as(), lb.ba->as(), lb.cw->as(), lb.past->as(),
                lb.raw->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                lb.dt->as(), lb.a->as(), lb.state->as(), lb.onorm->as(),
                d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(), tree_p,
                s_dim, v_heads, k_heads, rows, 1e-6f, s, 1u);
        });
        print_row(rows, "base_tree16_p16_b2", base_tree_ms, base_tree_ms);
        print_row(rows, "adjoint_tree16", adj_ms, base_tree_ms);
        std::printf("-----+------------------------+-----------+-----------+--------------+-------------\n");
    }
}

void run_bench(g::Stream s, std::mt19937& rng) {
    constexpr int kLayers = 30;
    constexpr int s_dim = 128;
    constexpr int v_heads = 32;
    constexpr int k_heads = 16;
    constexpr int max_rows = 32;
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_b = 4ULL * size_t(max_rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(max_rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(max_rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(max_rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = 4ULL * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t on_b = 4ULL * size_t(s_dim);

    // 30 distinct layer slabs (60 MiB of state alone -> SLC-cold rotating 30-layer round).
    GdnTestCase proto(v_heads, k_heads, max_rows, rng);
    struct LayerBuf {
        std::unique_ptr<Buffer> qg, ba, cw, past, raw, qkv, al, be, dt, a, state, onorm;
    };
    std::vector<LayerBuf> layers(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        auto& lb = layers[size_t(l)];
        lb.qg = std::make_unique<Buffer>(proto.qkv_gate);
        lb.ba = std::make_unique<Buffer>(proto.beta_alpha);
        lb.cw = std::make_unique<Buffer>(proto.conv_w);
        lb.past = std::make_unique<Buffer>(proto.past);
        lb.raw = std::make_unique<Buffer>(qkv_b);
        lb.qkv = std::make_unique<Buffer>(qkv_b);
        lb.al = std::make_unique<Buffer>(ab_b);
        lb.be = std::make_unique<Buffer>(ab_b);
        lb.dt = std::make_unique<Buffer>(proto.dt);
        lb.a = std::make_unique<Buffer>(proto.a_vec);
        lb.state = std::make_unique<Buffer>(proto.state);
        lb.onorm = std::make_unique<Buffer>(proto.o_norm);
    }
    (void) qg_b; (void) ba_b; (void) cw_b; (void) past_b; (void) vh_b; (void) st_b; (void) on_b;

    Buffer d_gated(4ULL * size_t(max_rows) * size_t(d_inner));
    Buffer d_xh(2ULL * size_t(max_rows) * size_t(d_inner));
    Buffer d_hd(size_t(v_heads) * sizeof(uint32_t));
    ck(g::memset_async(d_hd.ptr, 0, size_t(v_heads) * sizeof(uint32_t), s));
    ck(g::stream_synchronize(s));

    std::printf("\n=== 30-Layer SLC-Cold Rotating GDN Decode A/B Benchmark (vh=%d, kh=%d, dim=%d) ===\n",
                v_heads, k_heads, s_dim);
    std::printf("%4s | %-10s | %9s | %9s | %7s\n", "rows", "variant", "us/layer", "30L ms/rd", "speedup");

    for (int rows : {4, 8, 12, 15, 16, 32}) {
        auto measure = [&](auto&& run_layer) -> double {
            // Warmup 1 full 30-layer round.
            for (int l = 0; l < kLayers; ++l) run_layer(layers[size_t(l)]);
            ck(g::stream_synchronize(s));

            double best_ms = 1e30;
            constexpr int kRounds = 5;
            for (int rd = 0; rd < 3; ++rd) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < kRounds; ++r) {
                    for (int l = 0; l < kLayers; ++l) run_layer(layers[size_t(l)]);
                }
                ck(g::stream_synchronize(s));
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t0).count() / kRounds;
                best_ms = std::min(best_ms, ms);
            }
            return best_ms;
        };

        const double base_ms = measure([&](LayerBuf& lb) {
            p::q4_gdn_decode_fused_ro(lb.qg->as(), lb.ba->as(), lb.cw->as(), lb.past->as(),
                                      lb.raw->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                                      lb.dt->as(), lb.a->as(), lb.state->as(), lb.onorm->as(),
                                      d_gated.as(), nullptr, s_dim, v_heads, k_heads, rows, 1e-6f, s);
            md::dense_a10_f32_to_half_raw(d_gated.as(), d_xh.ptr, rows * d_inner, s);
        });
        const double a2_ms = measure([&](LayerBuf& lb) {
            md::q4_gdn_conv_l2_gates_ro_launch(lb.qg->as(), lb.ba->as(), lb.cw->as(), lb.past->as(),
                                               lb.raw->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                                               lb.dt->as(), lb.a->as(), s_dim, v_heads, k_heads, rows, 1e-6f, s);
            (void) md::gdn_a10_state_out_h_raw(true, lb.qg->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                                               lb.state->as(), lb.onorm->as(), d_gated.as(), d_xh.ptr,
                                               d_hd.as<uint32_t>(), s_dim, v_heads, k_heads, rows, 1e-6f, s);
        });
        const double b1_p16_ms = measure([&](LayerBuf& lb) {
            (void) md::gdn_a10_fused_ro_raw(16, lb.qg->as(), lb.ba->as(), lb.cw->as(), lb.past->as(),
                                            lb.raw->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                                            lb.dt->as(), lb.a->as(), lb.state->as(), lb.onorm->as(),
                                            d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(),
                                            s_dim, v_heads, k_heads, rows, 1e-6f, s);
        });
        const double b1_p8_ms = measure([&](LayerBuf& lb) {
            (void) md::gdn_a10_fused_ro_raw(8, lb.qg->as(), lb.ba->as(), lb.cw->as(), lb.past->as(),
                                            lb.raw->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                                            lb.dt->as(), lb.a->as(), lb.state->as(), lb.onorm->as(),
                                            d_gated.as(), d_xh.ptr, d_hd.as<uint32_t>(),
                                            s_dim, v_heads, k_heads, rows, 1e-6f, s);
        });

        auto print_row = [&](const char* name, double ms) {
            std::printf("%4d | %-10s | %9.1f | %9.3f | %6.2fx\n",
                        rows, name, (ms * 1000.0) / kLayers, ms, base_ms / ms);
        };
        print_row("baseline", base_ms);
        print_row("A2_p16", a2_ms);
        print_row("B1_p16", b1_p16_ms);
        print_row("B1_p8", b1_p8_ms);
        std::printf("-----+------------+-----------+-----------+--------\n");
    }

    // 30-Layer SLC-Cold PAD_HEAD_DONE=0 (stride=1) vs PAD_HEAD_DONE=1 (stride=32) A/B Benchmark
    {
        constexpr uint32_t kPadStride = 32u;
        Buffer d_hd_pad(size_t(v_heads) * size_t(kPadStride) * sizeof(uint32_t));
        ck(g::memset_async(d_hd_pad.ptr, 0, size_t(v_heads) * size_t(kPadStride) * sizeof(uint32_t), s));
        ck(g::stream_synchronize(s));

        std::vector<int8_t> bin_par(16, -1);
        for (int i = 1; i < 15; ++i) bin_par[size_t(i)] = int8_t((i - 1) / 2);
        bin_par[15] = 7;
        Buffer d_tree16(sizeof(p::PolyTreeSpec16));

        auto measure_l = [&](auto&& run_l) -> double {
            for (int l = 0; l < kLayers; ++l) run_l(l);
            ck(g::stream_synchronize(s));
            double best_ms = 1e30;
            constexpr int kRounds = 5;
            for (int rd = 0; rd < 3; ++rd) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < kRounds; ++r) {
                    for (int l = 0; l < kLayers; ++l) run_l(l);
                }
                ck(g::stream_synchronize(s));
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t0).count() / kRounds;
                best_ms = std::min(best_ms, ms);
            }
            return best_ms;
        };

        std::printf("\n=== 30-Layer SLC-Cold PAD_HEAD_DONE=0 (stride=1) vs =1 (stride=32) A/B Benchmark ===\n");
        std::printf("%4s | %-20s | %9s | %9s | %7s\n", "rows", "variant", "us/layer", "30L ms/rd", "speedup");
        for (int rows : {4, 6, 8, 12, 16}) {
            std::vector<int8_t> sub_par(bin_par.begin(), bin_par.begin() + rows);
            const p::PolyTreeSpec16 ts = make_test_tree16(sub_par);
            d_tree16.put(&ts, sizeof(p::PolyTreeSpec16));

            const double t32_s1 = measure_l([&](int l) {
                auto& lb = layers[size_t(l)];
                md::q4_gdn_conv_l2_gates_ro_tree16_launch(lb.qg->as(), lb.ba->as(), lb.cw->as(), lb.past->as(),
                                                          lb.raw->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                                                          lb.dt->as(), lb.a->as(), d_tree16.as<p::PolyTreeSpec16>(),
                                                          s_dim, v_heads, k_heads, rows, 1e-6f, s);
                (void) md::gdn_a10_state_out_h_ro_tree16_raw(lb.qg->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                                                             lb.state->as(), lb.onorm->as(), d_gated.as(), d_xh.ptr,
                                                             d_hd.as<uint32_t>(), d_tree16.as<p::PolyTreeSpec16>(),
                                                             s_dim, v_heads, k_heads, rows, 1e-6f, s, 1u);
            });
            const double t32_s32 = measure_l([&](int l) {
                auto& lb = layers[size_t(l)];
                md::q4_gdn_conv_l2_gates_ro_tree16_launch(lb.qg->as(), lb.ba->as(), lb.cw->as(), lb.past->as(),
                                                          lb.raw->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                                                          lb.dt->as(), lb.a->as(), d_tree16.as<p::PolyTreeSpec16>(),
                                                          s_dim, v_heads, k_heads, rows, 1e-6f, s);
                (void) md::gdn_a10_state_out_h_ro_tree16_raw(lb.qg->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                                                             lb.state->as(), lb.onorm->as(), d_gated.as(), d_xh.ptr,
                                                             d_hd_pad.as<uint32_t>(), d_tree16.as<p::PolyTreeSpec16>(),
                                                             s_dim, v_heads, k_heads, rows, 1e-6f, s, kPadStride);
            });
            std::printf("%4d | %-20s | %9.1f | %9.3f | %6.2fx\n",
                        rows, "tree16_p32_s1", (t32_s1 * 1000.0) / kLayers, t32_s1, 1.0);
            std::printf("%4d | %-20s | %9.1f | %9.3f | %6.2fx\n",
                        rows, "tree16_p32_s32", (t32_s32 * 1000.0) / kLayers, t32_s32, t32_s1 / t32_s32);
            if (rows == 8 || rows == 12 || rows == 16) {
                const double a2_s1 = measure_l([&](int l) {
                    auto& lb = layers[size_t(l)];
                    md::q4_gdn_conv_l2_gates_ro_launch(lb.qg->as(), lb.ba->as(), lb.cw->as(), lb.past->as(),
                                                       lb.raw->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                                                       lb.dt->as(), lb.a->as(), s_dim, v_heads, k_heads, rows, 1e-6f, s);
                    (void) md::gdn_a10_state_out_h_raw(true, lb.qg->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                                                       lb.state->as(), lb.onorm->as(), d_gated.as(), d_xh.ptr,
                                                       d_hd.as<uint32_t>(), s_dim, v_heads, k_heads, rows, 1e-6f, s, 1u);
                });
                const double a2_s32 = measure_l([&](int l) {
                    auto& lb = layers[size_t(l)];
                    md::q4_gdn_conv_l2_gates_ro_launch(lb.qg->as(), lb.ba->as(), lb.cw->as(), lb.past->as(),
                                                       lb.raw->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                                                       lb.dt->as(), lb.a->as(), s_dim, v_heads, k_heads, rows, 1e-6f, s);
                    (void) md::gdn_a10_state_out_h_raw(true, lb.qg->as(), lb.qkv->as(), lb.al->as(), lb.be->as(),
                                                       lb.state->as(), lb.onorm->as(), d_gated.as(), d_xh.ptr,
                                                       d_hd_pad.as<uint32_t>(), s_dim, v_heads, k_heads, rows, 1e-6f, s, kPadStride);
                });
                std::printf("%4d | %-20s | %9.1f | %9.3f | %6.2fx\n",
                            rows, "state_out_h_ro_p16_s1", (a2_s1 * 1000.0) / kLayers, a2_s1, 1.0);
                std::printf("%4d | %-20s | %9.1f | %9.3f | %6.2fx\n",
                            rows, "state_out_h_ro_p16_s32", (a2_s32 * 1000.0) / kLayers, a2_s32, a2_s1 / a2_s32);
            }
            std::printf("-----+----------------------+-----------+-----------+--------\n");
        }

        // 30-Layer GDN Commit A/B: v1 vs v2
        std::vector<p::Q4GdnRoLayer> h_tbl(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            auto& lb = layers[size_t(l)];
            h_tbl[size_t(l)] = {lb.past->as(), lb.state->as(), lb.raw->as(),
                                lb.qkv->as(), lb.al->as(), lb.be->as()};
        }
        Buffer d_tbl(size_t(kLayers) * sizeof(p::Q4GdnRoLayer));
        d_tbl.put(h_tbl.data(), size_t(kLayers) * sizeof(p::Q4GdnRoLayer));
        std::printf("\n=== 30-Layer GDN Commit A/B Benchmark (v1 vs v2, vh=%d, kh=%d, dim=%d) ===\n",
                    v_heads, k_heads, s_dim);
        std::printf("%6s | %-10s | %9s | %7s\n", "n_keep", "variant", "30L ms", "vs_v1");
        for (int nk : {1, 2, 4, 7, 8, 12, 16}) {
            auto measure_c = [&](auto&& fn) -> double {
                fn();
                ck(g::stream_synchronize(s));
                double best_ms = 1e30;
                constexpr int kR = 5;
                for (int rd = 0; rd < 3; ++rd) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < kR; ++r) fn();
                    ck(g::stream_synchronize(s));
                    const double ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - t0).count() / kR;
                    best_ms = std::min(best_ms, ms);
                }
                return best_ms;
            };
            p::metal_gdn_commit_v2_set_override(0);
            const double c1 = measure_c([&] {
                p::q4_gdn_commit_all_layers(d_tbl.as<p::Q4GdnRoLayer>(), kLayers, s_dim, v_heads, k_heads, nk, nullptr, s);
            });
            const double c2 = measure_c([&] {
                md::q4_gdn_commit_all_layers_v2_raw(d_tbl.as<p::Q4GdnRoLayer>(), kLayers, s_dim, v_heads, k_heads, nk, nullptr, s);
            });
            p::metal_gdn_commit_v2_set_override(-1);
            std::printf("%6d | %-10s | %9.3f | %6.2fx\n", nk, "commit_v1", c1, 1.0);
            std::printf("%6d | %-10s | %9.3f | %6.2fx\n", nk, "commit_v2", c2, c1 / c2);
            std::printf("-------+------------+-----------+--------\n");
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool do_bench_adjoint = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") do_bench = true;
        if (std::string_view(argv[i]) == "--bench-adjoint") do_bench_adjoint = true;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    const bool is_a10 = md::hw_topo().is_apple10;
    std::printf("gdn_a10_parity: is_apple10=%d, optimize=%d, dense_a10=%d, gdn_mode=%d, gdn_enabled=%d, commit_v2=%d, pad_hd=%d\n",
                int(is_a10), int(g::metal::optimize()), int(p::metal_dense_a10_enabled()),
                p::metal_gdn_a10_mode(), int(p::metal_gdn_a10_enabled()), int(p::metal_gdn_commit_v2_enabled()),
                int(p::metal_gdn_a10_pad_head_done_enabled()));

    int bad = 0;
    bad += test_policy_and_zero_vram(s, is_a10);
    bad += check_compile_all_pipelines();

    std::mt19937 rng(2026);
    bad += test_conv_l2_gates_64tg_parity(s, rng);
    bad += test_live_parity_suite(s, rng);
    bad += test_commit_v2_parity(s, rng);
    bad += test_coherence_stress_1000(s, rng);
    bad += test_graph_replay(s, rng);
    bad += test_live_ro_seqs_parity_and_graph(s, rng);
    bad += test_tree16_and_pad_head_done_parity(s, rng);
    bad += test_adjoint_tree16_parity(s, rng);
    // 2-dispatch compact-TGSM Tree16 Stage 2 parity (mode=1/2/3 vs mode=0, incl. B=7 overflow replay!)
    {
        int cbad = 0;
        if (md::parse_gdn_a10_tree16_compact_str(nullptr) != 0 || md::parse_gdn_a10_tree16_compact_str("") != 0 ||
            md::parse_gdn_a10_tree16_compact_str("0") != 0 || md::parse_gdn_a10_tree16_compact_str("1") != 1 ||
            md::parse_gdn_a10_tree16_compact_str("2") != 2 || md::parse_gdn_a10_tree16_compact_str("3") != 3 ||
            md::parse_gdn_a10_tree16_compact_str("4") != 0 || md::parse_gdn_a10_tree16_compact_str("on") != 0) {
            std::printf("FAIL parse_gdn_a10_tree16_compact_str\n");
            ++cbad;
        }
        p::metal_gdn_a10_set_tree16_compact_override(1);
        if (p::metal_gdn_a10_tree16_compact_mode() != 1) ++cbad;
        p::metal_gdn_a10_set_tree16_compact_override(4);
        if (p::metal_gdn_a10_tree16_compact_mode() != 0) ++cbad;
        p::metal_gdn_a10_set_tree16_compact_override(-1);

        constexpr int s_dim = 128, v_heads = 32, k_heads = 16;
        std::vector<int8_t> bin_p(16, -1);
        for (int i = 1; i < 15; ++i) bin_p[size_t(i)] = int8_t((i - 1) / 2);
        bin_p[15] = 7;
        const p::PolyTreeSpec16 b7 = make_test_tree16(bin_p);
        const p::PolyTreeSpec16 b5 = make_test_tree16({-1, 0, 1, 2, 0, 4, 5, 1, 7, 2, 9, 4, 11, 5, 13, 14});
        const p::PolyTreeSpec16 b4 = make_test_tree16({-1, 0, 1, 2, 0, 4, 5, 1, 7, 2, 9, 4, 11, 12, 13, 14});
        const p::PolyTreeSpec16 b3 = make_test_tree16({-1, 0, 1, 2, 3, 4, 5, 0, 7, 8, 9, 10, 11, 2, 13, 8});
        const p::PolyTreeSpec16 trunc7 = make_test_tree16({-1, 0, 1, 0, 3, 1, 5});
        p::PolyTreeSpec16 lin16{};
        p::fill_linear_poly_tree16(&lin16, 16);

        struct CmpCase { const char* name; int rows; p::PolyTreeSpec16 tree; uint32_t hd_stride; };
        const CmpCase cases[] = {
            {"linear_16",        16, lin16,  1u},
            {"tree16_b3",        16, b3,     1u},
            {"tree16_b4",        16, b4,     1u},
            {"asymmetric_b5",    16, b5,     1u},
            {"full_binary_b7",   16, b7,     1u},
            {"trunc_n7_r16",     16, trunc7, 1u},
            {"rows12_b7_s32",    12, b7,    32u},
        };
        Buffer d_hd(size_t(v_heads) * 32ULL * sizeof(uint32_t));
        size_t max_xh_diffs = 0;
        float max_g_diff = 0.0f;
        for (const auto& cc : cases) {
            constexpr uint32_t kCanary = 0xA5A55A5Au;
            std::vector<uint32_t> hd_init(size_t(v_heads) * size_t(cc.hd_stride), kCanary);
            for (int h = 0; h < v_heads; ++h) hd_init[size_t(h) * size_t(cc.hd_stride)] = 0u;
            d_hd.put(hd_init.data(), hd_init.size() * sizeof(uint32_t));

            GdnTestCase tc(v_heads, k_heads, cc.rows, rng);
            const size_t qkv_elems = size_t(cc.rows) * size_t(tc.conv_dim);
            const size_t ab_elems = size_t(cc.rows) * size_t(v_heads);
            const size_t out_elems = size_t(cc.rows) * size_t(tc.d_inner);

            Buffer d_qg(tc.qkv_gate), d_ba(tc.beta_alpha), d_cw(tc.conv_w), d_past(tc.past);
            Buffer d_dt(tc.dt), d_a(tc.a_vec), d_state(tc.state), d_onorm(tc.o_norm);
            Buffer d_tree(sizeof(p::PolyTreeSpec16));
            d_tree.put(&cc.tree, sizeof(p::PolyTreeSpec16));
            Buffer d_raw(qkv_elems * 4ULL), d_qkv(qkv_elems * 4ULL), d_al(ab_elems * 4ULL), d_be(ab_elems * 4ULL);
            md::q4_gdn_conv_l2_gates_ro_tree16_launch(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                                                      d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                                      d_dt.as(), d_a.as(), d_tree.as<p::PolyTreeSpec16>(),
                                                      s_dim, v_heads, k_heads, cc.rows, tc.eps, s);

            Buffer d_rg(out_elems * 4ULL), d_rxh(out_elems * 2ULL);
            const bool r_ok = md::gdn_a10_state_out_h_ro_tree16_raw(
                d_qg.as(), d_qkv.as(), d_al.as(), d_be.as(), d_state.as(), d_onorm.as(),
                d_rg.as(), d_rxh.ptr, d_hd.as<uint32_t>(), d_tree.as<p::PolyTreeSpec16>(),
                s_dim, v_heads, k_heads, cc.rows, tc.eps, s, cc.hd_stride);
            ck(g::stream_synchronize(s));
            const bool ref_hd_ok = (cc.hd_stride == 1u)
                                       ? check_head_done_zero(d_hd, v_heads, cc.name)
                                       : check_head_done_padded_canary(d_hd, v_heads, cc.hd_stride, kCanary, cc.name);
            if (!r_ok || !ref_hd_ok) { ++cbad; continue; }
            const auto ref_g = d_rg.read(out_elems);
            const auto ref_xh = d_rxh.read<uint16_t>(out_elems);

            Buffer d_cg(out_elems * 4ULL), d_cxh(out_elems * 2ULL);
            for (int mode : {1, 2, 3}) {
                ck(g::memset_async(d_cg.ptr, 0x7F, out_elems * 4ULL, s));
                ck(g::memset_async(d_cxh.ptr, 0x7F, out_elems * 2ULL, s));
                const bool ok = md::gdn_a10_state_out_h_ro_tree16_compact_raw(
                    mode, d_qg.as(), d_qkv.as(), d_al.as(), d_be.as(), d_state.as(), d_onorm.as(),
                    d_cg.as(), d_cxh.ptr, d_hd.as<uint32_t>(), d_tree.as<p::PolyTreeSpec16>(),
                    s_dim, v_heads, k_heads, cc.rows, tc.eps, s, cc.hd_stride);
                ck(g::stream_synchronize(s));
                const bool hd_ok = (cc.hd_stride == 1u)
                                       ? check_head_done_zero(d_hd, v_heads, cc.name)
                                       : check_head_done_padded_canary(d_hd, v_heads, cc.hd_stride, kCanary, cc.name);
                if (!ok || !hd_ok) { ++cbad; continue; }
                const auto sg = check_f32(d_cg.read(out_elems), ref_g, 1e-6f);
                const auto sx = check_f16(d_cxh.read<uint16_t>(out_elems), ref_xh);
                max_g_diff = std::max(max_g_diff, sg.max_abs);
                max_xh_diffs = std::max(max_xh_diffs, sx.bit_diffs);
                if (!sg.ok || !sx.ok) {
                    std::printf("FAIL tree16_compact(%s, mode=%d, b=%u): g_abs=%g xh_rel=%g xh_ulp=%d diffs=%zu\n",
                                cc.name, mode, unsigned(cc.tree.max_branch_slot),
                                sg.max_abs, sx.rel_err, sx.max_ulp, sx.bit_diffs);
                    ++cbad;
                }
            }
        }
        if (cbad == 0) {
            std::printf("PASS poly_a10_gdn_state_out_h_ro_tree16_compact live parity (mode=1/2/3, B=0/3/4/5/7 overflow replay, trunc_n7_r16, rows12_s32 canary, linear, max_g_abs=%g, max_xh_diffs=%zu, head_done==0)\n",
                        max_g_diff, max_xh_diffs);
        }
        bad += cbad;
    }

    if (is_a10) {
        p::metal_dense_a10_set_override(1);
        p::metal_gdn_a10_set_override(1);
        p::warm_dense_a10_pipelines();
        p::warm_gdn_a10_pipelines();
        bad += test_apple10_high_level(s, rng);
        p::metal_dense_a10_set_override(-1);
        p::metal_gdn_a10_set_override(-1);
    } else {
        // Confirm non-Apple10 still has 0 bytes allocated in all scratches after full live parity & graph suite.
        if (md::gdn_a10_scratch_allocated_bytes() != 0 || md::dense_a10_scratch_allocated_bytes() != 0) {
            std::printf("FAIL non-Apple10 final scratch check: gdn=%zu B, dense=%zu B (expected 0, 0)\n",
                        md::gdn_a10_scratch_allocated_bytes(), md::dense_a10_scratch_allocated_bytes());
            ++bad;
        }
    }

    if (do_bench) {
        run_bench(s, rng);
    }
    if (do_bench_adjoint) {
        run_bench_adjoint(s, rng);
    }

    g::metal::set_optimize(false);
    ck(g::stream_destroy(s));
    std::printf("gdn_a10_parity: %s\n", bad == 0 ? "ALL PASS" : "FAILED");
    return bad == 0 ? 0 : 1;
}
