// metal/poly_tests/gr_mpp_i8_parity.cpp - Unit parity, policy/zero-VRAM checks,
// and A/B microbenchmarks for Apple10 Metal 4 prefill Gated Residual acceleration
// (STRATA_METAL_PREFILL_A10_GR, STRATA_METAL_GR_PREFILL_I8, STRATA_METAL_GR_PREFILL_I8_V2):
//  1) Policy & zero-VRAM gates (PREFILL_A10=0, PREFILL_A10_GR=0/1, GR_PREFILL_I8=0/1, V2=0/1, non-Apple10, optimize=false).
//  2) Compile-check & occupancy check all 18 gr_mpp_i8.metal pipelines (works on Apple9 & Apple10).
//  3) Live GPU parity for 1-TG-per-row 4-stream norm_half_4s & write_norm_half_4s vs legacy q4_gr_*norm_half.
//  4) Dual-output norm_half_4s_i8 bit-exactness + DenseI8XCache hit/miss/one-shot/invalidation/DqStore release & capture pin.
//  5) Live GPU parity for Step A (split_silu_h, silu_h), Step B (dequant_q8_0_to_half), and full
//     metal_gr_mpp_up_gate_mean (FP16, INT8 V1, INT8 V2) vs FP64 CPU reference & legacy GPU path.
#include "test_utils.hpp"
#include "../src/poly/gr_mpp_i8.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "mmq.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/types.hpp"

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
namespace q = strata::quant;

namespace {

constexpr const char* kSafePipelines[] = {
    "poly_a10_gr_norm_half_4s",
    "poly_a10_gr_norm_half_4s_xn",
    "poly_a10_gr_write_norm_half_4s",
    "poly_a10_gr_write_norm_half_4s_xn",
    "poly_a10_gr_split_silu_h",
    "poly_a10_gr_silu_h",
    "poly_a10_dequant_q8_0_to_half",
};

constexpr const char* kI8SafePipelines[] = {
    "poly_a10_gr_norm_half_4s_i8",
    "poly_a10_gr_norm_half_4s_i8_xn",
    "poly_a10_gr_write_norm_half_4s_i8",
    "poly_a10_gr_write_norm_half_4s_i8_xn",
    "poly_a10_gr_split_silu_i8_k256",
    "poly_a10_gr_silu_i8_k256",
    "poly_a10_dequant_q8_0_to_i8_k256",
    "poly_a10_dequant_q8_0_k8_to_i8_k256",
};

struct HalfToI8ArgsHost {
    const void* p[3]{};
    int32_t rows = 0;
    int32_t cols = 0;
};
static_assert(sizeof(HalfToI8ArgsHost) == 32);

void dispatch_poly_half_to_i8_row(const void* src_h, void* dst_i8, void* dst_s, int rows, int cols, g::Stream s) {
    std::string err;
    auto* pipe = g::metal::pipeline("poly_mm", md::mm_source().c_str(), "poly_half_to_i8_row", err, /*fast_math=*/false);
    if (!pipe) {
        std::fprintf(stderr, "FATAL: poly_half_to_i8_row compile failed: %s\n", err.c_str());
        std::exit(1);
    }
    HalfToI8ArgsHost a{};
    a.p[0] = src_h;
    a.p[1] = dst_i8;
    a.p[2] = dst_s;
    a.rows = rows;
    a.cols = cols;
    const g::metal::Access modes[3] = {g::metal::Access::R, g::metal::Access::W, g::metal::Access::W};
    const size_t sizes[3] = {2ULL * size_t(rows) * size_t(cols), size_t(rows) * size_t(cols), 4ULL * size_t(rows)};
    ck(g::metal::dispatch(s, pipe, &a, sizeof(a), {uint32_t(rows), 1u, 1u}, {256u, 1u, 1u}, 0u,
                          {a.p, 3u, true, nullptr, modes, sizes}));
}

inline double sig64(double x) { return 1.0 / (1.0 + std::exp(-x)); }

struct ErrStats {
    float max_abs = 0.0f;
    float rel_err = 0.0f;
    double cos = 1.0;
    size_t non_finite = 0;
    bool finite = true;
};

ErrStats eval_err(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats r;
    if (got.size() != ref.size()) {
        r.finite = false;
        r.non_finite = 1;
        r.cos = 0.0;
        r.max_abs = std::numeric_limits<float>::infinity();
        r.rel_err = std::numeric_limits<float>::infinity();
        return r;
    }
    double sq_diff = 0.0, sq_ref = 0.0, sq_got = 0.0, dot = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++r.non_finite;
            r.finite = false;
            continue;
        }
        const double g_v = double(got[i]);
        const double r_v = double(ref[i]);
        const double d = g_v - r_v;
        sq_diff += d * d;
        sq_ref += r_v * r_v;
        sq_got += g_v * g_v;
        dot += g_v * r_v;
        r.max_abs = std::max(r.max_abs, std::fabs(float(d)));
    }
    if (!r.finite) {
        r.cos = 0.0;
        r.max_abs = std::numeric_limits<float>::infinity();
        r.rel_err = std::numeric_limits<float>::infinity();
        return r;
    }
    r.rel_err = float(std::sqrt(sq_diff) / (1e-12 + std::sqrt(sq_ref)));
    const double denom = std::sqrt(sq_got) * std::sqrt(sq_ref);
    r.cos = (denom > 1e-24) ? (dot / denom) : ((sq_diff == 0.0) ? 1.0 : 0.0);
    return r;
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

struct WeightQ8 {
    std::vector<uint8_t> raw;
    std::vector<float> fp32;
};

WeightQ8 make_q8_weight(int n_in, int n_out, std::mt19937& rng, float scale = 0.12f) {
    WeightQ8 w;
    const size_t total = size_t(n_out) * size_t(n_in);
    auto src = rand_vec(total, rng, scale);
    ggml_quantize_init(GGML_TYPE_Q8_0);
    const size_t rb = q::row_bytes(8, n_in);
    w.raw.resize(size_t(n_out) * rb);
    w.fp32.resize(total);
    std::vector<float> imp(size_t(n_in), 1.0f);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, src.data(), w.raw.data(), 0, n_out, n_in, imp.data());
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(w.raw.data(), w.fp32.data(), total);
    return w;
}

std::vector<float> fp16_to_f32_vec(const std::vector<uint16_t>& h) {
    std::vector<float> out(h.size());
    for (size_t i = 0; i < h.size(); ++i) out[i] = ggml_fp16_to_fp32(h[i]);
    return out;
}

// 1) Startup policy & zero-VRAM checks (runs BEFORE any overrides or pipeline compile checks).
int test_policy_and_zero_vram(g::Stream s, bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    const int env_master = md::parse_optional_bool_env("STRATA_METAL_PREFILL_A10");
    const int env_gr = md::parse_optional_bool_env("STRATA_METAL_PREFILL_A10_GR");
    const int env_gr_i8 = md::parse_optional_bool_env("STRATA_METAL_GR_PREFILL_I8");
    const int env_gr_i8_v2 = md::parse_optional_bool_env("STRATA_METAL_GR_PREFILL_I8_V2");
    const bool expect_master = is_a10 && (env_master == 1);
    const bool expect_gr = has_m4 && expect_master && (env_gr < 0 ? true : (env_gr != 0));
    const bool expect_gr_i8 = expect_gr && (env_gr_i8 == 1);
    const bool expect_gr_i8_v2 = expect_gr_i8 && (env_gr_i8_v2 == 1);

    const size_t alloc_before = g::metal::current_allocated_bytes();
    expect(p::metal_prefill_a10_gr_enabled() == expect_gr, "startup metal_prefill_a10_gr_enabled() mismatch");
    expect(p::metal_gr_prefill_i8_enabled() == expect_gr_i8, "startup metal_gr_prefill_i8_enabled() mismatch");
    expect(p::metal_gr_prefill_i8_v2_enabled() == expect_gr_i8_v2, "startup metal_gr_prefill_i8_v2_enabled() mismatch");
    if (env_gr_i8 < 0) {
        expect(!md::gr_prefill_i8_flag_on(), "STRATA_METAL_GR_PREFILL_I8 must default OFF");
    }
    if (env_gr_i8_v2 < 0) {
        expect(!md::gr_prefill_i8_v2_flag_on(), "STRATA_METAL_GR_PREFILL_I8_V2 must default OFF");
    }
    p::warm_gr_mpp_i8_pipelines();
    const size_t alloc_after_warm = g::metal::current_allocated_bytes();
    expect(alloc_after_warm == alloc_before, "warm_gr_mpp_i8_pipelines() must allocate 0 persistent GPU bytes");

    // PREFILL_A10=0 must disable GR, GR_PREFILL_I8, and GR_PREFILL_I8_V2 even if overrides are 1.
    md::set_prefill_a10_for_test(0, 0, false);
    p::metal_prefill_a10_gr_set_override(1);
    p::metal_gr_prefill_i8_set_override(1);
    p::metal_gr_prefill_i8_v2_set_override(1);
    expect(!p::metal_prefill_a10_gr_enabled(), "PREFILL_A10=0 must disable metal_prefill_a10_gr_enabled()");
    expect(!p::metal_gr_prefill_i8_enabled(), "PREFILL_A10=0 must disable metal_gr_prefill_i8_enabled()");
    expect(!p::metal_gr_prefill_i8_v2_enabled(), "PREFILL_A10=0 must disable metal_gr_prefill_i8_v2_enabled()");

    // PREFILL_A10=1 + PREFILL_A10_GR=0 must fall back cleanly & disable GR_PREFILL_I8 and GR_PREFILL_I8_V2.
    md::set_prefill_a10_for_test(1, 1, /*force_non_a10=*/true);
    p::metal_prefill_a10_gr_set_override(0);
    p::metal_gr_prefill_i8_set_override(1);
    p::metal_gr_prefill_i8_v2_set_override(1);
    expect(!p::metal_prefill_a10_gr_enabled(), "PREFILL_A10_GR=0 must disable independently");
    expect(!p::metal_gr_prefill_i8_enabled(), "PREFILL_A10_GR=0 must disable metal_gr_prefill_i8_enabled()");
    expect(!p::metal_gr_prefill_i8_v2_enabled(), "PREFILL_A10_GR=0 must disable metal_gr_prefill_i8_v2_enabled()");

    // Non-Apple10 without force_non_a10 must stay disabled even when master=1 & GR=1 & GR_PREFILL_I8=1 & V2=1.
    md::set_prefill_a10_for_test(1, 1, /*force_non_a10=*/false);
    p::metal_prefill_a10_gr_set_override(1);
    p::metal_gr_prefill_i8_set_override(1);
    p::metal_gr_prefill_i8_v2_set_override(1);
    expect(p::metal_prefill_a10_gr_enabled() == (is_a10 && has_m4),
           "non-Apple10 or non-Metal4 must gate metal_prefill_a10_gr_enabled()");
    expect(p::metal_gr_prefill_i8_enabled() == (is_a10 && has_m4),
           "non-Apple10 or non-Metal4 must gate metal_gr_prefill_i8_enabled()");
    expect(p::metal_gr_prefill_i8_v2_enabled() == (is_a10 && has_m4),
           "non-Apple10 or non-Metal4 must gate metal_gr_prefill_i8_v2_enabled()");

    // Forced on (for live Apple9 parity) must enable iff Metal 4 MPP is active, warm allocates 0 bytes, and optimize=false overrides to off.
    md::set_prefill_a10_for_test(1, 0, /*force_non_a10=*/true);
    p::metal_prefill_a10_gr_set_override(1);
    p::metal_gr_prefill_i8_set_override(0);
    p::metal_gr_prefill_i8_v2_set_override(1);
    expect(p::metal_prefill_a10_gr_enabled() == has_m4,
           has_m4 ? "forced PREFILL_A10=1 + GR=1 must enable" : "GR must stay disabled without Metal 4 MPP");
    expect(!p::metal_gr_prefill_i8_enabled(), "GR_PREFILL_I8=0 must disable independently");
    expect(!p::metal_gr_prefill_i8_v2_enabled(), "GR_PREFILL_I8=0 must disable GR_PREFILL_I8_V2");
    p::metal_gr_prefill_i8_set_override(1);
    p::metal_gr_prefill_i8_v2_set_override(0);
    expect(p::metal_gr_prefill_i8_enabled() == has_m4,
           has_m4 ? "forced PREFILL_A10=1 + GR=1 + GR_PREFILL_I8=1 must enable"
                  : "GR_PREFILL_I8 must stay disabled without Metal 4 MPP");
    expect(!p::metal_gr_prefill_i8_v2_enabled(), "GR_PREFILL_I8_V2=0 must disable independently");
    p::metal_gr_prefill_i8_v2_set_override(1);
    expect(p::metal_gr_prefill_i8_v2_enabled() == has_m4,
           has_m4 ? "forced PREFILL_A10=1 + GR=1 + GR_PREFILL_I8=1 + V2=1 must enable"
                  : "GR_PREFILL_I8_V2 must stay disabled without Metal 4 MPP");
    const size_t alloc_before_forced_warm = g::metal::current_allocated_bytes();
    p::warm_gr_mpp_i8_pipelines();
    expect(g::metal::current_allocated_bytes() == alloc_before_forced_warm,
           "enabled warm_gr_mpp_i8_pipelines() (including i8 & i8_v2) must allocate 0 persistent GPU bytes");

    g::metal::set_optimize(false);
    expect(!p::metal_prefill_a10_gr_enabled(), "optimize=false must disable metal_prefill_a10_gr_enabled()");
    expect(!p::metal_gr_prefill_i8_enabled(), "optimize=false must disable metal_gr_prefill_i8_enabled()");
    expect(!p::metal_gr_prefill_i8_v2_enabled(), "optimize=false must disable metal_gr_prefill_i8_v2_enabled()");
    g::metal::set_optimize(true);

    // Precondition rejection guards in metal_gr_mpp_up_gate_mean (must return false cleanly).
    Buffer dummy_a(4096), dummy_b(4096), dummy_c(4096), dummy_d(4096), dummy_e(4096);
    expect(!p::metal_gr_mpp_up_gate_mean(true, dummy_a.as(), dummy_a.ptr, nullptr, dummy_b.ptr, dummy_c.ptr,
                                         dummy_d.ptr, dummy_e.as(), 256, 4, 256, 128, s),
           "aliasing lo_in == lo_h_scratch must return false");
    expect(!p::metal_gr_mpp_up_gate_mean(true, dummy_a.as(), dummy_b.ptr, nullptr, dummy_c.ptr, dummy_d.ptr,
                                         dummy_e.ptr, dummy_e.as(), 256, 4, 256, 64, s),
           "2*rows < hc_lr must return false");
    expect(!p::metal_gr_mpp_up_gate_mean(true, dummy_a.as(), dummy_b.ptr, nullptr, dummy_c.ptr, dummy_d.ptr,
                                         dummy_e.ptr, dummy_a.as(), 256, 3, 256, 128, s),
           "hc != 4 must return false");

    // Restore env defaults.
    p::metal_gr_prefill_i8_v2_set_override(-1);
    p::metal_gr_prefill_i8_set_override(-1);
    p::metal_prefill_a10_gr_set_override(-1);
    md::set_prefill_a10_for_test(-1);
    expect(p::metal_gr_prefill_i8_v2_enabled() == expect_gr_i8_v2, "override(-1) must restore GR_PREFILL_I8_V2 default");

    if (bad == 0) {
        std::printf("PASS policy & zero-VRAM gates (is_a10=%d, env_master=%d, env_gr=%d, env_gr_i8=%d, env_gr_i8_v2=%d, extra_vram=0 B)\n",
                    is_a10 ? 1 : 0, env_master, env_gr, env_gr_i8, env_gr_i8_v2);
    }
    return bad;
}

// 2) Compile-check & occupancy check all 18 gr_mpp_i8.metal pipelines (8 FP16 + 10 INT8; works on Apple9 & Apple10).
int test_compile_all_pipelines() {
    const auto& src = md::gr_mpp_i8_source();
    int bad = 0;
    size_t ok_cnt = 0;
    for (const char* fn : kSafePipelines) {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_gr_mpp_i8", src.c_str(), fn, err, /*fast_math=*/false);
        if (!pipe) {
            std::printf("FAIL compile %s: %s\n", fn, err.c_str());
            ++bad;
        } else {
            ++ok_cnt;
        }
    }
    {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_gr_mpp_i8", src.c_str(), "poly_a10_gr_up_gate_mean_mpp_f16", err,
                                        /*fast_math=*/true);
        if (!pipe) {
            std::printf("FAIL compile poly_a10_gr_up_gate_mean_mpp_f16 (fast_math=true): %s\n", err.c_str());
            ++bad;
        } else {
            ++ok_cnt;
        }
    }
    std::printf("GR INT8 pipelines compile & occupancy (max_threads >= 256):\n");
    for (const char* fn : kI8SafePipelines) {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_gr_mpp_i8", src.c_str(), fn, err, /*fast_math=*/false);
        if (!pipe) {
            std::printf("FAIL compile %s: %s\n", fn, err.c_str());
            ++bad;
        } else {
            const uint32_t mt = g::metal::max_threads(pipe);
            std::printf("  %-42s: max_threads=%u\n", fn, mt);
            if (mt < 256u) {
                std::printf("FAIL occupancy %s: max_threads=%u < 256\n", fn, mt);
                ++bad;
            } else {
                ++ok_cnt;
            }
        }
    }
    {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_gr_mpp_i8", src.c_str(), "poly_a10_gr_up_gate_mean_mpp_i8", err,
                                        /*fast_math=*/true);
        if (!pipe) {
            std::printf("FAIL compile poly_a10_gr_up_gate_mean_mpp_i8 (fast_math=true): %s\n", err.c_str());
            ++bad;
        } else {
            const uint32_t mt = g::metal::max_threads(pipe);
            std::printf("  %-42s: max_threads=%u\n", "poly_a10_gr_up_gate_mean_mpp_i8", mt);
            if (mt < 256u) {
                std::printf("FAIL occupancy poly_a10_gr_up_gate_mean_mpp_i8: max_threads=%u < 256\n", mt);
                ++bad;
            } else {
                ++ok_cnt;
            }
        }
    }
    {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_gr_mpp_i8", src.c_str(), "poly_a10_gr_up_gate_mean_mpp_i8_v2", err,
                                        /*fast_math=*/true);
        if (!pipe) {
            std::printf("FAIL compile poly_a10_gr_up_gate_mean_mpp_i8_v2 (fast_math=true): %s\n", err.c_str());
            ++bad;
        } else {
            const uint32_t mt = g::metal::max_threads(pipe);
            std::printf("  %-42s: max_threads=%u\n", "poly_a10_gr_up_gate_mean_mpp_i8_v2", mt);
            if (mt < 128u) {
                std::printf("FAIL occupancy poly_a10_gr_up_gate_mean_mpp_i8_v2: max_threads=%u < 128\n", mt);
                ++bad;
            } else {
                ++ok_cnt;
            }
        }
    }
    const size_t total = std::size(kSafePipelines) + 1u + std::size(kI8SafePipelines) + 2u;
    if (bad == 0) {
        std::printf("PASS compile-check: %zu/%zu gr_mpp_i8.metal pipelines compiled\n", ok_cnt, total);
    }
    return bad;
}

// 3) Live GPU parity for 1-TG-per-row 4-stream norm_half_4s & write_norm_half_4s vs legacy q4_gr_*norm_half.
int test_norm_half_4s_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    int checks = 0;
    const float eps = 1e-6f;
    std::mt19937 rng(424242u);

    for (int n_embd : {256, 2048}) {
        const int hc = 4;
        const int hc_dim = hc * n_embd;
        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;
        Buffer d_wn(wn);

        for (int rows : {1, 16, 128, 513, 4096}) {
            auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.5f);
            auto bo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.7f);
            auto pinj = rand_vec(size_t(rows) * size_t(hc), rng, 1.5f);

            Buffer d_bo(bo);
            Buffer d_pinj(pinj);

            const size_t r_bytes = size_t(rows) * size_t(hc_dim) * sizeof(float);
            const size_t mq_bytes = size_t(rows) * size_t(hc_dim) * sizeof(uint16_t);
            const size_t inv_bytes = size_t(rows) * size_t(hc) * sizeof(float);

            for (bool write_prev : {false, true}) {
                for (bool with_inv : {true, false}) {
                    if (rows == 4096 && n_embd == 2048 && !with_inv) continue;

                    Buffer d_r_ref(r0);
                    Buffer d_r_got(r0);
                    Buffer d_mq_ref(mq_bytes);
                    Buffer d_mq_got(mq_bytes);
                    Buffer d_inv_ref(with_inv ? inv_bytes : 16u);
                    Buffer d_inv_got(with_inv ? inv_bytes : 16u);
                    Buffer d_xn_ref(with_inv ? 16u : r_bytes);
                    Buffer d_xn_got(with_inv ? 16u : r_bytes);

                    ck(g::memset_async(d_mq_ref.ptr, 0xFF, mq_bytes, s));
                    ck(g::memset_async(d_mq_got.ptr, 0xFF, mq_bytes, s));
                    if (with_inv) {
                        ck(g::memset_async(d_inv_ref.ptr, 0xFF, inv_bytes, s));
                        ck(g::memset_async(d_inv_got.ptr, 0xFF, inv_bytes, s));
                    } else {
                        ck(g::memset_async(d_xn_ref.ptr, 0xFF, r_bytes, s));
                        ck(g::memset_async(d_xn_got.ptr, 0xFF, r_bytes, s));
                    }

                    // Reference: legacy path (PREFILL_A10_GR=0)
                    md::set_prefill_a10_for_test(0, 0, false);
                    p::metal_prefill_a10_gr_set_override(0);
                    p::metal_gr_prefill_i8_set_override(0);
                    if (write_prev) {
                        p::q4_gr_write_norm_half(d_r_ref.as(), d_bo.as(), d_pinj.as(), d_wn.as(),
                                                 with_inv ? nullptr : d_xn_ref.as(), d_mq_ref.ptr,
                                                 n_embd, hc, rows, eps, s, with_inv ? d_inv_ref.as() : nullptr);
                    } else {
                        p::q4_gr_norm_half(d_r_ref.as(), d_wn.as(),
                                           with_inv ? nullptr : d_xn_ref.as(), d_mq_ref.ptr,
                                           n_embd, hc, rows, eps, s, with_inv ? d_inv_ref.as() : nullptr);
                    }

                    // Candidate: 1-TG-per-row 4-stream FP16 path (PREFILL_A10=1, PREFILL_A10_GR=1, GR_PREFILL_I8=0)
                    md::set_prefill_a10_for_test(1, 0, /*force_non_a10=*/!is_a10);
                    p::metal_prefill_a10_gr_set_override(1);
                    p::metal_gr_prefill_i8_set_override(0);
                    if (write_prev) {
                        p::q4_gr_write_norm_half(d_r_got.as(), d_bo.as(), d_pinj.as(), d_wn.as(),
                                                 with_inv ? nullptr : d_xn_got.as(), d_mq_got.ptr,
                                                 n_embd, hc, rows, eps, s, with_inv ? d_inv_got.as() : nullptr);
                    } else {
                        p::q4_gr_norm_half(d_r_got.as(), d_wn.as(),
                                           with_inv ? nullptr : d_xn_got.as(), d_mq_got.ptr,
                                           n_embd, hc, rows, eps, s, with_inv ? d_inv_got.as() : nullptr);
                    }
                    ck(g::stream_synchronize(s));

                    auto got_r = d_r_got.read(r0.size());
                    auto ref_r = d_r_ref.read(r0.size());
                    if (!write_prev) {
                        if (std::memcmp(got_r.data(), r0.data(), r_bytes) != 0) {
                            std::printf("FAIL norm_half_4s ne=%d r=%d inv=%d: r_in modified\n",
                                        n_embd, rows, int(with_inv));
                            ++bad;
                        }
                    } else {
                        auto er = eval_err(got_r, ref_r);
                        if (!er.finite || er.max_abs > 1e-5f) {
                            std::printf("FAIL write_norm_half_4s r_io ne=%d r=%d inv=%d: finite=%d max_abs=%g\n",
                                        n_embd, rows, int(with_inv), int(er.finite), er.max_abs);
                            ++bad;
                        }
                    }

                    auto got_mq = fp16_to_f32_vec(d_mq_got.read<uint16_t>(size_t(rows) * size_t(hc_dim)));
                    auto ref_mq = fp16_to_f32_vec(d_mq_ref.read<uint16_t>(size_t(rows) * size_t(hc_dim)));
                    auto em = eval_err(got_mq, ref_mq);
                    if (!em.finite || em.rel_err > 1e-4f || em.max_abs > 5e-3f) {
                        std::printf("FAIL %s mq ne=%d r=%d inv=%d: finite=%d max_abs=%g rel=%g\n",
                                    write_prev ? "write_norm_half_4s" : "norm_half_4s",
                                    n_embd, rows, int(with_inv), int(em.finite), em.max_abs, em.rel_err);
                        ++bad;
                    }

                    if (with_inv) {
                        auto ei = eval_err(d_inv_got.read(size_t(rows) * 4u), d_inv_ref.read(size_t(rows) * 4u));
                        if (!ei.finite || ei.max_abs > 1e-5f) {
                            std::printf("FAIL %s inv ne=%d r=%d: finite=%d max_abs=%g\n",
                                        write_prev ? "write_norm_half_4s" : "norm_half_4s",
                                        n_embd, rows, int(ei.finite), ei.max_abs);
                            ++bad;
                        }
                    } else {
                        auto ex = eval_err(d_xn_got.read(r0.size()), d_xn_ref.read(r0.size()));
                        if (!ex.finite || ex.max_abs > 1e-5f) {
                            std::printf("FAIL %s xn ne=%d r=%d: finite=%d max_abs=%g\n",
                                        write_prev ? "write_norm_half_4s" : "norm_half_4s",
                                        n_embd, rows, int(ex.finite), ex.max_abs);
                            ++bad;
                        }
                    }
                    ++checks;
                }
            }
        }
    }

    // Verify n_embd > 2048 cleanly falls back to legacy without error.
    {
        const int n_embd = 2560, hc = 4, rows = 8;
        const int hc_dim = hc * n_embd;
        auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.0f);
        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;
        Buffer d_r(r0), d_wn(wn), d_mq(size_t(rows) * size_t(hc_dim) * 2u), d_inv(size_t(rows) * 4u * 4u);
        md::set_prefill_a10_for_test(1, 0, !is_a10);
        p::metal_prefill_a10_gr_set_override(1);
        if (p::metal_gr_mpp_norm_half_4s(d_r.as(), d_wn.as(), nullptr, d_mq.ptr, n_embd, hc, rows, eps, s, d_inv.as())) {
            std::printf("FAIL norm_half_4s: n_embd=2560 must return false and fall back\n");
            ++bad;
        }
        ++checks;
    }

    p::metal_gr_prefill_i8_set_override(-1);
    p::metal_prefill_a10_gr_set_override(-1);
    md::set_prefill_a10_for_test(-1);

    if (bad == 0) {
        std::printf("PASS norm_half_4s & write_norm_half_4s parity: %d/%d cases passed\n", checks, checks);
    }
    return bad;
}

// 3b) Dual-output write_norm_half_4s_i8 bit-exactness vs write_norm_half_4s + poly_half_to_i8_row,
// plus DenseI8XCache hit/miss/one-shot/invalidation/DqStore-growth & capture-pin verification.
int test_norm_half_4s_i8_and_xcache(g::Stream s, bool is_a10) {
    int bad = 0;
    int bit_checks = 0;
    const float eps = 1e-6f;
    std::mt19937 rng(280028u);

    // Part 1: Bit-exact comparison of dual-output poly_a10_gr_{write_}norm_half_4s_i8{_xn}
    // vs poly_a10_gr_{write_}norm_half_4s{_xn} + poly_half_to_i8_row (MUST be 0 bit diffs!).
    md::set_prefill_a10_for_test(1, 0, /*force_non_a10=*/!is_a10);
    p::metal_prefill_a10_gr_set_override(1);
    p::metal_gr_prefill_i8_set_override(0);
    for (int n_embd : {256, 2048}) {
        const int hc = 4;
        const int hc_dim = hc * n_embd;
        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;
        Buffer d_wn(wn);

        for (int rows : {128, 257}) {
            auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.5f);
            auto bo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.7f);
            auto pinj = rand_vec(size_t(rows) * size_t(hc), rng, 1.5f);
            Buffer d_bo(bo), d_pinj(pinj);

            const size_t r_bytes = size_t(rows) * size_t(hc_dim) * sizeof(float);
            const size_t mq_bytes = size_t(rows) * size_t(hc_dim) * sizeof(uint16_t);
            const size_t inv_bytes = size_t(rows) * size_t(hc) * sizeof(float);
            const size_t i8_bytes = size_t(rows) * size_t(hc_dim);
            const size_t xs_bytes = size_t(rows) * sizeof(float);

            for (bool write_prev : {false, true}) {
                for (bool with_inv : {true, false}) {
                    Buffer d_r_ref(r0), d_r_got(r0);
                    Buffer d_mq_ref(mq_bytes), d_mq_got(mq_bytes);
                    Buffer d_inv_ref(with_inv ? inv_bytes : 16u), d_inv_got(with_inv ? inv_bytes : 16u);
                    Buffer d_xn_ref(with_inv ? 16u : r_bytes), d_xn_got(with_inv ? 16u : r_bytes);
                    Buffer d_i8_ref(i8_bytes), d_i8_got(i8_bytes);
                    Buffer d_xs_ref(xs_bytes), d_xs_got(xs_bytes);

                    ck(g::memset_async(d_mq_ref.ptr, 0xFF, mq_bytes, s));
                    ck(g::memset_async(d_mq_got.ptr, 0xFF, mq_bytes, s));
                    ck(g::memset_async(d_i8_ref.ptr, 0xA5, i8_bytes, s));
                    ck(g::memset_async(d_i8_got.ptr, 0x5A, i8_bytes, s));
                    ck(g::memset_async(d_xs_ref.ptr, 0xFF, xs_bytes, s));
                    ck(g::memset_async(d_xs_got.ptr, 0xFF, xs_bytes, s));
                    if (with_inv) {
                        ck(g::memset_async(d_inv_ref.ptr, 0xFF, inv_bytes, s));
                        ck(g::memset_async(d_inv_got.ptr, 0xFF, inv_bytes, s));
                    } else {
                        ck(g::memset_async(d_xn_ref.ptr, 0xFF, r_bytes, s));
                        ck(g::memset_async(d_xn_got.ptr, 0xFF, r_bytes, s));
                    }

                    // Reference: FP16 4s norm + poly_half_to_i8_row
                    if (write_prev) {
                        md::gr_mpp_write_norm_half_4s_raw(
                            d_r_ref.as(), d_bo.as(), d_pinj.as(), d_wn.as(),
                            with_inv ? nullptr : d_xn_ref.as(), d_mq_ref.ptr,
                            n_embd, rows, eps, s, with_inv ? d_inv_ref.as() : nullptr);
                    } else {
                        md::gr_mpp_norm_half_4s_raw(
                            d_r_ref.as(), d_wn.as(),
                            with_inv ? nullptr : d_xn_ref.as(), d_mq_ref.ptr,
                            n_embd, rows, eps, s, with_inv ? d_inv_ref.as() : nullptr);
                    }
                    dispatch_poly_half_to_i8_row(d_mq_ref.ptr, d_i8_ref.ptr, d_xs_ref.ptr, rows, hc_dim, s);

                    // Candidate: dual-output poly_a10_gr_{write_}norm_half_4s_i8{_xn}
                    if (write_prev) {
                        md::gr_mpp_write_norm_half_4s_i8_raw(
                            d_r_got.as(), d_bo.as(), d_pinj.as(), d_wn.as(),
                            with_inv ? nullptr : d_xn_got.as(), d_mq_got.ptr, d_i8_got.ptr, d_xs_got.ptr,
                            n_embd, rows, eps, s, with_inv ? d_inv_got.as() : nullptr);
                    } else {
                        md::gr_mpp_norm_half_4s_i8_raw(
                            d_r_got.as(), d_wn.as(),
                            with_inv ? nullptr : d_xn_got.as(), d_mq_got.ptr, d_i8_got.ptr, d_xs_got.ptr,
                            n_embd, rows, eps, s, with_inv ? d_inv_got.as() : nullptr);
                    }
                    ck(g::stream_synchronize(s));

                    auto mq_r = d_mq_ref.read<uint16_t>(size_t(rows) * size_t(hc_dim));
                    auto mq_g = d_mq_got.read<uint16_t>(size_t(rows) * size_t(hc_dim));
                    auto i8_r = d_i8_ref.read<int8_t>(i8_bytes);
                    auto i8_g = d_i8_got.read<int8_t>(i8_bytes);
                    auto xs_r = d_xs_ref.read<uint32_t>(size_t(rows));
                    auto xs_g = d_xs_got.read<uint32_t>(size_t(rows));

                    size_t mq_diffs = 0, i8_diffs = 0, xs_diffs = 0;
                    for (size_t i = 0; i < mq_r.size(); ++i) if (mq_r[i] != mq_g[i]) ++mq_diffs;
                    for (size_t i = 0; i < i8_r.size(); ++i) if (i8_r[i] != i8_g[i]) ++i8_diffs;
                    for (size_t i = 0; i < xs_r.size(); ++i) if (xs_r[i] != xs_g[i]) ++xs_diffs;

                    if (mq_diffs != 0 || i8_diffs != 0 || xs_diffs != 0) {
                        std::printf("FAIL norm_half_4s_i8 bit-exact ne=%d r=%d wp=%d inv=%d: mq_diffs=%zu i8_diffs=%zu xs_diffs=%zu\n",
                                    n_embd, rows, int(write_prev), int(with_inv), mq_diffs, i8_diffs, xs_diffs);
                        ++bad;
                    }
                    if (write_prev) {
                        auto r_r = d_r_ref.read<uint32_t>(r0.size());
                        auto r_g = d_r_got.read<uint32_t>(r0.size());
                        if (r_r != r_g) {
                            std::printf("FAIL norm_half_4s_i8 r_io bit-exact ne=%d r=%d inv=%d\n",
                                        n_embd, rows, int(with_inv));
                            ++bad;
                        }
                    }
                    if (with_inv) {
                        if (d_inv_ref.read<uint32_t>(size_t(rows) * 4u) != d_inv_got.read<uint32_t>(size_t(rows) * 4u)) {
                            std::printf("FAIL norm_half_4s_i8 inv bit-exact ne=%d r=%d wp=%d\n",
                                        n_embd, rows, int(write_prev));
                            ++bad;
                        }
                    } else {
                        if (d_xn_ref.read<uint32_t>(r0.size()) != d_xn_got.read<uint32_t>(r0.size())) {
                            std::printf("FAIL norm_half_4s_i8 xn bit-exact ne=%d r=%d wp=%d\n",
                                        n_embd, rows, int(write_prev));
                            ++bad;
                        }
                    }
                    ++bit_checks;
                }
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS norm_half_4s_i8 bit-exact vs norm_half_4s + poly_half_to_i8_row: %d/%d cases (0 bit diffs)\n",
                    bit_checks, bit_checks);
    }

    // Helper: CPU FP32 reference for y = mq_f16 @ w_fp32^T on sampled rows.
    auto check_mmq_vs_cpu = [&](const std::vector<float>& y_got, const std::vector<uint16_t>& mq_h,
                                const std::vector<float>& w_fp32, int rows, int nc, int nr,
                                const char* label) -> int {
        std::vector<int> srows;
        for (int t : {0, 1, 17, rows / 2, rows - 2, rows - 1}) {
            if (t >= 0 && t < rows) srows.push_back(t);
        }
        std::vector<float> sub_got(srows.size() * size_t(nr));
        std::vector<float> sub_ref(srows.size() * size_t(nr));
        std::vector<float> x_row(static_cast<size_t>(nc));
        for (size_t ri = 0; ri < srows.size(); ++ri) {
            const int t = srows[ri];
            for (int k = 0; k < nc; ++k) x_row[size_t(k)] = ggml_fp16_to_fp32(mq_h[size_t(t) * size_t(nc) + size_t(k)]);
            for (int j = 0; j < nr; ++j) {
                double acc = 0.0;
                const float* wj = w_fp32.data() + size_t(j) * size_t(nc);
                for (int k = 0; k < nc; ++k) acc += double(x_row[size_t(k)]) * double(wj[k]);
                sub_ref[ri * size_t(nr) + size_t(j)] = float(acc);
                sub_got[ri * size_t(nr) + size_t(j)] = y_got[size_t(t) * size_t(nr) + size_t(j)];
            }
        }
        const auto e = eval_err(sub_got, sub_ref);
        if (!e.finite || e.cos < 0.999 || e.rel_err > 0.025f) {
            std::printf("FAIL %s: finite=%d cos=%.6f rel=%.4e max=%.4e\n",
                        label, int(e.finite), e.cos, e.rel_err, e.max_abs);
            return 1;
        }
        std::printf("PASS %s: cos=%.6f rel=%.4e\n", label, e.cos, e.rel_err);
        return 0;
    };

    // Part 2: DenseI8XCache pre-quant integration tests (d), (a), (b), (c), (e).
    p::Mmq mmq;
    md::set_prefill_a10_for_test(1, 1, /*force_non_a10=*/!is_a10);
    p::metal_prefill_a10_gr_set_override(1);
    p::metal_gr_prefill_i8_set_override(1);
    md::set_dense_i8_mode(2, /*force_non_a10=*/true, 256, 512, 0);
    p::set_dense_i8_x_cache_enabled(true);
    p::set_dense_i8_x_epoch(0);
    p::dq_cache_end_read(s);
    p::dq_cache_free(s);

    // (d) First-call DqStore reallocation safety (run while DqStore cap starts at 0).
    {
        const int rows = 128, n_embd = 2048, hc = 4, nc = hc * n_embd, nr = 512;
        auto r0 = rand_vec(size_t(rows) * size_t(nc), rng, 1.2f);
        auto bo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.5f);
        auto pinj = rand_vec(size_t(rows) * size_t(hc), rng, 1.0f);
        auto wn = rand_vec(size_t(nc), rng, 0.25f);
        for (float& v : wn) v += 1.0f;
        auto w1 = make_q8_weight(nc, nr, rng, 0.10f);

        Buffer d_r(r0), d_bo(bo), d_pinj(pinj), d_wn(wn);
        Buffer d_mq(size_t(rows) * size_t(nc) * sizeof(uint16_t));
        Buffer d_inv(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_w1(w1.raw.size());
        d_w1.put(w1.raw.data(), w1.raw.size());
        Buffer d_y(size_t(rows) * size_t(nr) * sizeof(float));

        const size_t cap0 = md::dq_store_cap_bytes();
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        const size_t cap1 = md::dq_store_cap_bytes();
        const uint64_t h0 = md::dense_i8_x_cache_hits();
        const uint64_t m0 = md::dense_i8_x_cache_misses();
        {
            p::DenseI8EpochScope ep(0x28C00001ULL);
            mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y.as(), nr, s);
        }
        ck(g::stream_synchronize(s));
        const size_t cap2 = md::dq_store_cap_bytes();
        const uint64_t h1 = md::dense_i8_x_cache_hits();
        const uint64_t m1 = md::dense_i8_x_cache_misses();
        if (cap0 == 0 && !(cap2 > cap1)) {
            std::printf("FAIL xcache(d) DqStore growth expected cap2(%zu) > cap1(%zu)\n", cap2, cap1);
            ++bad;
        }
        if (cap2 > cap1) {
            if (h1 != h0 || m1 != m0 + 1) {
                std::printf("FAIL xcache(d) growth miss counts: d_hits=%llu d_misses=%llu (want 0, 1)\n",
                            (unsigned long long)(h1 - h0), (unsigned long long)(m1 - m0));
                ++bad;
            }
        }
        bad += check_mmq_vs_cpu(d_y.read(size_t(rows) * size_t(nr)),
                                d_mq.read<uint16_t>(size_t(rows) * size_t(nc)),
                                w1.fp32, rows, nc, nr, "xcache(d) DqStore-growth first-call");

        // Second cycle at steady-state cap2 must HIT!
        d_r.put(r0.data(), r0.size() * sizeof(float));
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        const uint64_t h2_before = md::dense_i8_x_cache_hits();
        const uint64_t m2_before = md::dense_i8_x_cache_misses();
        {
            p::DenseI8EpochScope ep(0x28C00002ULL);
            mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y.as(), nr, s);
        }
        ck(g::stream_synchronize(s));
        const uint64_t h2_after = md::dense_i8_x_cache_hits();
        const uint64_t m2_after = md::dense_i8_x_cache_misses();
        if (h2_after != h2_before + 1 || m2_after != m2_before) {
            std::printf("FAIL xcache(d) steady-state hit: d_hits=%llu d_misses=%llu (want 1, 0)\n",
                        (unsigned long long)(h2_after - h2_before), (unsigned long long)(m2_after - m2_before));
            ++bad;
        } else {
            std::printf("PASS xcache(d) DqStore growth (%zu -> %zu -> %zu B) miss then steady-state HIT (+1/+0)\n",
                        cap0, cap1, cap2);
        }
    }

    // Shared buffers for (a), (b), (c), (e): real Qwen4 down_inject shape (rows=256, nc=8192, nr=260).
    {
        const int rows = 256, n_embd = 2048, hc = 4, nc = hc * n_embd, nr = 260;
        auto r1 = rand_vec(size_t(rows) * size_t(nc), rng, 1.2f);
        auto r2 = rand_vec(size_t(rows) * size_t(nc), rng, 1.2f);
        for (float& v : r2) v = -v * 1.3f + 0.25f;
        auto bo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.5f);
        auto pinj = rand_vec(size_t(rows) * size_t(hc), rng, 1.0f);
        auto wn = rand_vec(size_t(nc), rng, 0.25f);
        for (float& v : wn) v += 1.0f;
        auto w1 = make_q8_weight(nc, nr, rng, 0.10f);
        auto w2 = make_q8_weight(nc, nr, rng, 0.10f);

        Buffer d_r(r1), d_r2(r2), d_bo(bo), d_pinj(pinj), d_wn(wn);
        Buffer d_mq(size_t(rows) * size_t(nc) * sizeof(uint16_t));
        Buffer d_inv(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_w1(w1.raw.size()), d_w2(w2.raw.size());
        d_w1.put(w1.raw.data(), w1.raw.size());
        d_w2.put(w2.raw.data(), w2.raw.size());
        Buffer d_y1(size_t(rows) * size_t(nr) * sizeof(float));
        Buffer d_y2(size_t(rows) * size_t(nr) * sizeof(float));

        // Prime DqStore to cover rows=256 x_part + w_part + part_b cleanly.
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
        ck(g::stream_synchronize(s));

        // (a) Real Qwen4 flow: epoch==0 during write_norm_half_4s -> DenseI8EpochScope(ep) -> Mmq::mul #1 & #2.
        const char* prev_dq_cache = std::getenv("STRATA_METAL_DQ_CACHE");
        const std::string saved_dq_cache = prev_dq_cache ? std::string(prev_dq_cache) : std::string();
        const bool had_dq_cache = (prev_dq_cache != nullptr);
        for (bool use_layer_cache : {false, true}) {
            if (use_layer_cache) {
                setenv("STRATA_METAL_DQ_CACHE", "1", 1);
                md::dq_cache_reset_stats();
                p::dq_cache_begin_layer(s);
                if (!md::dq_cache_stats().active) {
                    std::printf("FAIL xcache(a) LayerDqCache failed to activate\n");
                    ++bad;
                }
            } else {
                p::dq_cache_end_read(s);
            }
            d_r.put(r1.data(), r1.size() * sizeof(float));
            p::set_dense_i8_x_epoch(0);
            p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                               n_embd, hc, rows, eps, s, d_inv.as());
            const uint64_t h0 = md::dense_i8_x_cache_hits();
            const uint64_t m0 = md::dense_i8_x_cache_misses();
            {
                p::DenseI8EpochScope ep(use_layer_cache ? 0x28C10002ULL : 0x28C10001ULL);
                mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
                const uint64_t h1 = md::dense_i8_x_cache_hits();
                const uint64_t m1 = md::dense_i8_x_cache_misses();
                if (h1 != h0 + 1 || m1 != m0) {
                    std::printf("FAIL xcache(a) [layer_cache=%d] 1st mul: d_hits=%llu d_misses=%llu (want +1, +0)\n",
                                int(use_layer_cache), (unsigned long long)(h1 - h0), (unsigned long long)(m1 - m0));
                    ++bad;
                }
                mmq.mul(d_w2.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y2.as(), nr, s);
            }
            ck(g::stream_synchronize(s));
            const uint64_t h2 = md::dense_i8_x_cache_hits();
            const uint64_t m2 = md::dense_i8_x_cache_misses();
            if (h2 != h0 + 2 || m2 != m0) {
                std::printf("FAIL xcache(a) [layer_cache=%d] 2nd SameX mul: d_hits=%llu d_misses=%llu (want +2, +0)\n",
                            int(use_layer_cache), (unsigned long long)(h2 - h0), (unsigned long long)(m2 - m0));
                ++bad;
            }
            auto mq_host = d_mq.read<uint16_t>(size_t(rows) * size_t(nc));
            bad += check_mmq_vs_cpu(d_y1.read(size_t(rows) * size_t(nr)), mq_host, w1.fp32, rows, nc, nr,
                                    use_layer_cache ? "xcache(a) Qwen4-flow [LayerDqCache=ON] mul#1"
                                                    : "xcache(a) Qwen4-flow [LayerDqCache=OFF] mul#1");
            bad += check_mmq_vs_cpu(d_y2.read(size_t(rows) * size_t(nr)), mq_host, w2.fp32, rows, nc, nr,
                                    use_layer_cache ? "xcache(a) Qwen4-flow [LayerDqCache=ON] mul#2"
                                                    : "xcache(a) Qwen4-flow [LayerDqCache=OFF] mul#2");
        }
        p::dq_cache_end_read(s);
        p::dq_cache_free(s);
        if (had_dq_cache) setenv("STRATA_METAL_DQ_CACHE", saved_dq_cache.c_str(), 1);
        else unsetenv("STRATA_METAL_DQ_CACHE");

        // Re-prime DqStore after dq_cache_free(s) for steady-state (b)/(c).
        d_r.put(r1.data(), r1.size() * sizeof(float));
        p::set_dense_i8_x_epoch(0);
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
        ck(g::stream_synchronize(s));

        // (b) One-shot epoch == 0 flow: 1st Mmq::mul hits (+1/+0), 2nd Mmq::mul with epoch == 0 misses (+0/+1).
        d_r.put(r1.data(), r1.size() * sizeof(float));
        p::set_dense_i8_x_epoch(0);
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        const uint64_t hb0 = md::dense_i8_x_cache_hits();
        const uint64_t mb0 = md::dense_i8_x_cache_misses();
        mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
        const uint64_t hb1 = md::dense_i8_x_cache_hits();
        const uint64_t mb1 = md::dense_i8_x_cache_misses();
        mmq.mul(d_w2.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y2.as(), nr, s);
        ck(g::stream_synchronize(s));
        const uint64_t hb2 = md::dense_i8_x_cache_hits();
        const uint64_t mb2 = md::dense_i8_x_cache_misses();
        if (hb1 != hb0 + 1 || mb1 != mb0 || hb2 != hb1 || mb2 != mb1 + 1) {
            std::printf("FAIL xcache(b) one-shot epoch==0: 1st=(+%llu,+%llu) 2nd=(+%llu,+%llu) want (+1,+0) then (+0,+1)\n",
                        (unsigned long long)(hb1 - hb0), (unsigned long long)(mb1 - mb0),
                        (unsigned long long)(hb2 - hb1), (unsigned long long)(mb2 - mb1));
            ++bad;
        } else {
            std::printf("PASS xcache(b) one-shot epoch==0: 1st HIT (+1/+0), 2nd MISS (+0/+1)\n");
        }

        // (c1) Invalidation via invalidate_dense_i8_x_cache()
        d_r.put(r1.data(), r1.size() * sizeof(float));
        p::set_dense_i8_x_epoch(0);
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        p::invalidate_dense_i8_x_cache();
        const uint64_t hc1_h = md::dense_i8_x_cache_hits();
        const uint64_t hc1_m = md::dense_i8_x_cache_misses();
        {
            p::DenseI8EpochScope ep(0x28C20001ULL);
            mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
        }
        ck(g::stream_synchronize(s));
        if (md::dense_i8_x_cache_hits() != hc1_h || md::dense_i8_x_cache_misses() != hc1_m + 1) {
            std::printf("FAIL xcache(c1) invalidate_dense_i8_x_cache did not prevent hit\n");
            ++bad;
        }

        // (c2) Invalidation via Mmq::quantize overwriting d_mq
        d_r.put(r1.data(), r1.size() * sizeof(float));
        p::set_dense_i8_x_epoch(0);
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        p::Mmq::quantize(d_r2.as(), nullptr, d_mq.ptr, 8, nc, nc, rows, s);
        const uint64_t hc2_h = md::dense_i8_x_cache_hits();
        const uint64_t hc2_m = md::dense_i8_x_cache_misses();
        {
            p::DenseI8EpochScope ep(0x28C20002ULL);
            mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
        }
        ck(g::stream_synchronize(s));
        if (md::dense_i8_x_cache_hits() != hc2_h || md::dense_i8_x_cache_misses() != hc2_m + 1) {
            std::printf("FAIL xcache(c2) Mmq::quantize did not invalidate pending prequant\n");
            ++bad;
        }
        bad += check_mmq_vs_cpu(d_y1.read(size_t(rows) * size_t(nr)),
                                d_mq.read<uint16_t>(size_t(rows) * size_t(nc)),
                                w1.fp32, rows, nc, nr, "xcache(c2) post-Mmq::quantize fresh-X");

        // (c3) Invalidation via FP16 launch_norm_half_4s (gr_prefill_i8=0) overwriting d_mq
        d_r.put(r1.data(), r1.size() * sizeof(float));
        p::set_dense_i8_x_epoch(0);
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        p::metal_gr_prefill_i8_set_override(0);
        p::metal_gr_mpp_norm_half_4s(d_r2.as(), d_wn.as(), nullptr, d_mq.ptr, n_embd, hc, rows, eps, s, d_inv.as());
        p::metal_gr_prefill_i8_set_override(1);
        const uint64_t hc3_h = md::dense_i8_x_cache_hits();
        const uint64_t hc3_m = md::dense_i8_x_cache_misses();
        {
            p::DenseI8EpochScope ep(0x28C20003ULL);
            mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
        }
        ck(g::stream_synchronize(s));
        if (md::dense_i8_x_cache_hits() != hc3_h || md::dense_i8_x_cache_misses() != hc3_m + 1) {
            std::printf("FAIL xcache(c3) FP16 norm_half_4s overwrite did not invalidate pending prequant\n");
            ++bad;
        }
        bad += check_mmq_vs_cpu(d_y1.read(size_t(rows) * size_t(nr)),
                                d_mq.read<uint16_t>(size_t(rows) * size_t(nc)),
                                w1.fp32, rows, nc, nr, "xcache(c3) post-FP16-norm overwrite fresh-X");

        // (e) Resident VRAM release contract for DqStore:
        d_r.put(r1.data(), r1.size() * sizeof(float));
        p::set_dense_i8_x_epoch(0);
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        if (md::dq_store_cap_bytes() == 0) {
            std::printf("FAIL xcache(e1) expected non-zero DqStore cap before dq_cache_free\n");
            ++bad;
        }
        p::dq_cache_free(s);
        if (md::dq_store_cap_bytes() != 0 || md::dq_store_retired_bytes() != 0) {
            std::printf("FAIL xcache(e1) dq_cache_free did not release DqStore: cap=%zu retired=%zu\n",
                        md::dq_store_cap_bytes(), md::dq_store_retired_bytes());
            ++bad;
        }
        const uint64_t he1_h = md::dense_i8_x_cache_hits();
        const uint64_t he1_m = md::dense_i8_x_cache_misses();
        mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
        ck(g::stream_synchronize(s));
        if (md::dense_i8_x_cache_hits() != he1_h || md::dense_i8_x_cache_misses() != he1_m + 1 ||
            md::dq_store_cap_bytes() == 0) {
            std::printf("FAIL xcache(e1) post-free rebuild: d_hits=%llu d_misses=%llu cap=%zu\n",
                        (unsigned long long)(md::dense_i8_x_cache_hits() - he1_h),
                        (unsigned long long)(md::dense_i8_x_cache_misses() - he1_m),
                        md::dq_store_cap_bytes());
            ++bad;
        }
        bad += check_mmq_vs_cpu(d_y1.read(size_t(rows) * size_t(nr)),
                                d_mq.read<uint16_t>(size_t(rows) * size_t(nc)),
                                w1.fp32, rows, nc, nr, "xcache(e1) post-dq_cache_free rebuild");
        p::dq_cache_free(s);
        if (md::dq_store_cap_bytes() != 0 || md::dq_store_retired_bytes() != 0) {
            std::printf("FAIL xcache(e1) second dq_cache_free did not release DqStore: cap=%zu retired=%zu\n",
                        md::dq_store_cap_bytes(), md::dq_store_retired_bytes());
            ++bad;
        } else {
            std::printf("PASS xcache(e1) gr_prefill_i8=1 dq_cache_free releases DqStore (0 B) + clean rebuild\n");
        }

        // (e2) Default OFF: dq_cache_free(s) MUST NOT release DqStore.
        p::metal_gr_prefill_i8_set_override(0);
        md::set_dense_i8_splitk_small_n_for_test(0);
        mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
        ck(g::stream_synchronize(s));
        const size_t cap_off_before = md::dq_store_cap_bytes();
        p::dq_cache_free(s);
        const size_t cap_off_after = md::dq_store_cap_bytes();
        if (cap_off_before == 0 || cap_off_after != cap_off_before) {
            std::printf("FAIL xcache(e2) default-OFF dq_cache_free modified DqStore: %zu -> %zu\n",
                        cap_off_before, cap_off_after);
            ++bad;
        } else {
            std::printf("PASS xcache(e2) default-OFF dq_cache_free preserves DqStore (%zu B)\n", cap_off_after);
        }

        // (e3) Default-stream (nullptr) capture + streamless dq_store_ensure(size_t) MUST pin DqStore against release.
        p::metal_gr_prefill_i8_set_override(1);
        p::dq_cache_free(s);
        ck(g::begin_capture(nullptr));
        void* p_cap = md::dq_store_ensure(size_t(2) << 20, nullptr);
        const size_t cap_during = md::dq_store_cap_bytes();
        p::dq_cache_free(nullptr);
        const size_t cap_during_after = md::dq_store_cap_bytes();
        g::Graph gr_cap = nullptr;
        ck(g::end_capture(nullptr, &gr_cap));
        if (gr_cap) g::graph_destroy(gr_cap);
        p::dq_cache_free(nullptr);
        const size_t cap_post_cap = md::dq_store_cap_bytes();
        if (!p_cap || cap_during == 0 || cap_during_after != cap_during || cap_post_cap != cap_during) {
            std::printf("FAIL xcache(e3) nullptr-stream capture pin failed: during=%zu->%zu post=%zu\n",
                        cap_during, cap_during_after, cap_post_cap);
            ++bad;
        } else {
            std::printf("PASS xcache(e3) default-stream(nullptr) capture pins DqStore (%zu B preserved)\n",
                        cap_post_cap);
        }
        md::dq_store_reset_capture_pin_for_test();
        p::dq_cache_free(nullptr);
        if (md::dq_store_cap_bytes() != 0) {
            std::printf("FAIL xcache(e3) post-reset dq_cache_free(nullptr) left %zu B\n", md::dq_store_cap_bytes());
            ++bad;
        }
        void* p_unstr = md::dq_store_ensure(size_t(2) << 20);
        const size_t cap_unstr = md::dq_store_cap_bytes();
        p::dq_cache_free(s);
        if (!p_unstr || cap_unstr == 0 || md::dq_store_cap_bytes() != cap_unstr) {
            std::printf("FAIL xcache(e3) streamless dq_store_ensure pin failed: %zu -> %zu\n",
                        cap_unstr, md::dq_store_cap_bytes());
            ++bad;
        } else {
            std::printf("PASS xcache(e3) streamless dq_store_ensure(size_t) conservatively pins DqStore (%zu B)\n",
                        cap_unstr);
        }
        md::dq_store_reset_capture_pin_for_test();
        p::dq_cache_free(s);
        if (md::dq_store_cap_bytes() != 0) {
            std::printf("FAIL xcache(e3) post-streamless reset release left %zu B\n", md::dq_store_cap_bytes());
            ++bad;
        }

        // (e4) Raw FP16 launcher gr_mpp_write_norm_half_4s_raw MUST stay FP16 (no DqStore alloc / no prequant).
        d_r.put(r1.data(), r1.size() * sizeof(float));
        md::gr_mpp_write_norm_half_4s_raw(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                          n_embd, rows, eps, s, d_inv.as());
        ck(g::stream_synchronize(s));
        if (md::dq_store_cap_bytes() != 0) {
            std::printf("FAIL xcache(e4) raw FP16 launcher unexpectedly allocated DqStore (%zu B)\n",
                        md::dq_store_cap_bytes());
            ++bad;
        } else {
            std::printf("PASS xcache(e4) gr_mpp_write_norm_half_4s_raw stays pure FP16 under gr_prefill_i8=1 (0 B DqStore)\n");
        }
    }

    p::set_dense_i8_x_epoch(0);
    md::set_dense_i8_mode(-1);
    md::set_dense_i8_splitk_small_n_for_test(-1);
    p::metal_gr_prefill_i8_set_override(-1);
    p::metal_prefill_a10_gr_set_override(-1);
    md::set_prefill_a10_for_test(-1);

    if (bad == 0) {
        std::printf("PASS dual-output norm_half_4s_i8 & DenseI8XCache suite\n");
    }
    return bad;
}

// 4a) Unit parity for Step A (split_silu_h, silu_h) and Step B (dequant_q8_0_to_half).
int test_step_a_b_parity(g::Stream s) {
    int bad = 0;
    std::mt19937 rng(77777u);

    for (int hc_lr : {128, 256}) {
        for (int rows : {128, 257}) {
            const int hc = 4;
            auto lo_inj = rand_vec(size_t(rows) * size_t(hc_lr + hc), rng, 3.0f);
            auto lo_only = rand_vec(size_t(rows) * size_t(hc_lr), rng, 3.0f);
            Buffer d_li(lo_inj), d_lo(lo_only);
            Buffer d_loh_a(size_t(rows) * size_t(hc_lr) * 2u);
            Buffer d_loh_b(size_t(rows) * size_t(hc_lr) * 2u);
            Buffer d_inj(size_t(rows) * size_t(hc) * 4u);

            ck(g::memset_async(d_loh_a.ptr, 0xFF, size_t(rows) * size_t(hc_lr) * 2u, s));
            ck(g::memset_async(d_loh_b.ptr, 0xFF, size_t(rows) * size_t(hc_lr) * 2u, s));
            ck(g::memset_async(d_inj.ptr, 0xFF, size_t(rows) * size_t(hc) * 4u, s));

            md::gr_mpp_split_silu_h_raw(d_li.as(), d_loh_a.ptr, d_inj.as(), hc_lr, hc, rows, s);
            md::gr_mpp_silu_h_raw(d_lo.as(), d_loh_b.ptr, hc_lr, hc, rows, s);
            ck(g::stream_synchronize(s));

            std::vector<float> ref_a(size_t(rows) * size_t(hc_lr));
            std::vector<float> ref_b(size_t(rows) * size_t(hc_lr));
            std::vector<float> ref_inj(size_t(rows) * size_t(hc));
            for (int t = 0; t < rows; ++t) {
                for (int k = 0; k < hc_lr; ++k) {
                    const double va = double(lo_inj[size_t(t) * size_t(hc_lr + hc) + size_t(k)]) * 0.25;
                    const float ya = float(va * sig64(va));
                    ref_a[size_t(t) * size_t(hc_lr) + size_t(k)] =
                        ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::clamp(ya, -65504.0f, 65504.0f)));
                    const double vb = double(lo_only[size_t(t) * size_t(hc_lr) + size_t(k)]) * 0.25;
                    const float yb = float(vb * sig64(vb));
                    ref_b[size_t(t) * size_t(hc_lr) + size_t(k)] =
                        ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::clamp(yb, -65504.0f, 65504.0f)));
                }
                for (int c = 0; c < hc; ++c) {
                    ref_inj[size_t(t) * size_t(hc) + size_t(c)] = lo_inj[size_t(t) * size_t(hc_lr + hc) + size_t(hc_lr + c)];
                }
            }

            auto ea = eval_err(fp16_to_f32_vec(d_loh_a.read<uint16_t>(ref_a.size())), ref_a);
            auto eb = eval_err(fp16_to_f32_vec(d_loh_b.read<uint16_t>(ref_b.size())), ref_b);
            auto ei = eval_err(d_inj.read(ref_inj.size()), ref_inj);
            if (!ea.finite || ea.max_abs > 2e-3f || !eb.finite || eb.max_abs > 2e-3f || !ei.finite || ei.max_abs > 0.0f) {
                std::printf("FAIL Step A silu_h hc_lr=%d r=%d: ea=%g eb=%g ei=%g\n",
                            hc_lr, rows, ea.max_abs, eb.max_abs, ei.max_abs);
                ++bad;
            }

            ck(g::memset_async(d_loh_a.ptr, 0xFF, size_t(rows) * size_t(hc_lr) * 2u, s));
            md::gr_mpp_split_silu_h_raw(d_li.as(), d_loh_a.ptr, nullptr, hc_lr, hc, rows, s);
            ck(g::stream_synchronize(s));
            auto ea_null = eval_err(fp16_to_f32_vec(d_loh_a.read<uint16_t>(ref_a.size())), ref_a);
            if (!ea_null.finite || ea_null.max_abs > 2e-3f) {
                std::printf("FAIL Step A split_silu_h(null inj) hc_lr=%d r=%d: max_abs=%g\n",
                            hc_lr, rows, ea_null.max_abs);
                ++bad;
            }
        }
    }

    for (int no : {1024, 8192}) {
        for (int ni : {128, 256}) {
            auto w = make_q8_weight(ni, no, rng, 0.2f);
            Buffer d_w(w.raw.size());
            d_w.put(w.raw.data(), w.raw.size());
            const size_t dst_b = size_t(no) * size_t(ni) * 2u;
            Buffer d_h(dst_b);
            ck(g::memset_async(d_h.ptr, 0xFF, dst_b, s));
            md::gr_mpp_dequant_q8_0_to_half_raw(d_w.ptr, d_h.ptr, no, ni, s);
            ck(g::stream_synchronize(s));

            auto got = fp16_to_f32_vec(d_h.read<uint16_t>(size_t(no) * size_t(ni)));
            std::vector<float> ref(w.fp32.size());
            for (size_t i = 0; i < w.fp32.size(); ++i) ref[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(w.fp32[i]));
            auto ed = eval_err(got, ref);
            if (!ed.finite || ed.max_abs > 2e-4f) {
                std::printf("FAIL Step B dequant_q8_0_to_half no=%d ni=%d: finite=%d max_abs=%g rel=%g\n",
                            no, ni, int(ed.finite), ed.max_abs, ed.rel_err);
                ++bad;
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS Step A (split_silu_h, silu_h) & Step B (dequant_q8_0_to_half) parity\n");
    }
    return bad;
}

// 4b) Live Metal 4 MPP end-to-end parity for FP16 metal_gr_mpp_up_gate_mean vs FP64 CPU ref & legacy GPU path.
int test_up_gate_mean_mpp_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    int checks = 0;
    const float eps = 1e-6f;
    std::mt19937 rng(987654u);
    p::Mmq mmq;

    struct Case {
        int rows;
        int n_embd;
        int hc_lr;
        bool has_split;
        bool null_inj;
    };
    const Case cases[] = {
        {128,  256, 128, true,  false},
        {128,  256, 256, true,  false},
        {128,  256, 256, false, true},
        {257,  132, 128, true,  false},
        {257,  256, 256, true,  true},
        {257, 2048, 256, true,  false},
        {1024, 256, 128, false, true},
        {1024,2048, 256, true,  false},
        {4096,2048, 256, true,  false},
    };

    for (const auto& tc : cases) {
        const int hc = 4;
        const int hc_dim = hc * tc.n_embd;
        const int rows = tc.rows;
        const int hc_lr = tc.hc_lr;

        auto r_h = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.2f);
        auto wn_h = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn_h) v += 1.0f;
        auto lo_in_h = rand_vec(size_t(rows) * size_t(tc.has_split ? (hc_lr + hc) : hc_lr), rng, 2.0f);
        auto w_up = make_q8_weight(hc_lr, hc_dim, rng, 0.10f);

        Buffer d_r(r_h);
        Buffer d_wn(wn_h);
        Buffer d_mq(size_t(rows) * size_t(hc_dim) * sizeof(uint16_t));
        Buffer d_inv(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_lo_in(lo_in_h);
        Buffer d_lo_leg(size_t(rows) * size_t(hc_lr) * sizeof(float));
        Buffer d_lo_q_leg(p::Mmq::q8_bytes(rows, hc_lr));
        Buffer d_lo_h_sc(size_t(rows) * size_t(hc_lr + hc) * sizeof(float));
        Buffer d_wup(w_up.raw.size());
        d_wup.put(w_up.raw.data(), w_up.raw.size());
        Buffer d_gate(size_t(rows) * size_t(hc_dim) * sizeof(float));
        Buffer d_mix_leg(size_t(rows) * size_t(tc.n_embd) * sizeof(float));
        Buffer d_mix_mpp(size_t(rows) * size_t(tc.n_embd) * sizeof(float));
        Buffer d_inj_leg(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_inj_mpp(size_t(rows) * size_t(hc) * sizeof(float));

        md::set_prefill_a10_for_test(0, 0, false);
        p::metal_prefill_a10_gr_set_override(0);
        p::metal_gr_prefill_i8_set_override(0);
        p::q4_gr_norm_half(d_r.as(), d_wn.as(), nullptr, d_mq.ptr, tc.n_embd, hc, rows, eps, s, d_inv.as());
        ck(g::stream_synchronize(s));
        auto mq_before = d_mq.read<uint16_t>(size_t(rows) * size_t(hc_dim));
        auto inv_host = d_inv.read(size_t(rows) * size_t(hc));

        ck(g::memset_async(d_gate.ptr, 0xFF, size_t(rows) * size_t(hc_dim) * sizeof(float), s));
        ck(g::memset_async(d_mix_leg.ptr, 0xFF, size_t(rows) * size_t(tc.n_embd) * sizeof(float), s));
        ck(g::memset_async(d_inj_leg.ptr, 0xFF, size_t(rows) * size_t(hc) * sizeof(float), s));
        if (tc.has_split) {
            p::q4_gr_split_silu_quant(d_lo_in.as(), d_lo_leg.as(), nullptr,
                                      tc.null_inj ? nullptr : d_inj_leg.as(), hc_lr, hc, rows, s);
        } else {
            ck(g::memcpy_async(d_lo_leg.ptr, d_lo_in.ptr, size_t(rows) * size_t(hc_lr) * sizeof(float),
                               g::kDeviceToDevice, s));
            p::q4_gr_silu_quant(d_lo_leg.as(), nullptr, hc_lr, hc, rows, s);
        }
        p::Mmq::quantize(d_lo_leg.as(), nullptr, d_lo_q_leg.ptr, 8, hc_lr, hc_lr, rows, s);
        mmq.mul(d_wup.ptr, 8, hc_dim, hc_lr, 0, 1, d_lo_q_leg.ptr, nullptr, nullptr, rows, rows,
                d_gate.as(), hc_dim, s);
        p::q4_gr_gate_mean_r(d_r.as(), d_inv.as(), d_wn.as(), d_gate.as(), d_mix_leg.as(), nullptr,
                             tc.n_embd, hc, rows, s);
        ck(g::stream_synchronize(s));

        ck(g::memset_async(d_lo_h_sc.ptr, 0xFF, size_t(rows) * size_t(hc_lr + hc) * sizeof(float), s));
        ck(g::memset_async(d_gate.ptr, 0xFF, size_t(rows) * size_t(hc_dim) * sizeof(float), s));
        ck(g::memset_async(d_mix_mpp.ptr, 0xFF, size_t(rows) * size_t(tc.n_embd) * sizeof(float), s));
        ck(g::memset_async(d_inj_mpp.ptr, 0xFF, size_t(rows) * size_t(hc) * sizeof(float), s));

        md::set_prefill_a10_for_test(1, 0, /*force_non_a10=*/!is_a10);
        p::metal_prefill_a10_gr_set_override(1);
        p::metal_gr_prefill_i8_set_override(0);
        const bool ran = p::metal_gr_mpp_up_gate_mean(
            tc.has_split, d_lo_in.as(), d_lo_h_sc.ptr,
            (tc.has_split && !tc.null_inj) ? d_inj_mpp.as() : nullptr,
            d_wup.ptr, d_gate.ptr, d_mq.ptr, d_mix_mpp.as(),
            tc.n_embd, hc, hc_lr, rows, s);
        ck(g::stream_synchronize(s));
        if (!ran) {
            std::printf("FAIL gr_mpp_up_gate_mean r=%d ne=%d lr=%d split=%d: returned false\n",
                        rows, tc.n_embd, hc_lr, int(tc.has_split));
            ++bad;
            continue;
        }

        if (d_mq.read<uint16_t>(size_t(rows) * size_t(hc_dim)) != mq_before) {
            std::printf("FAIL gr_mpp_up_gate_mean r=%d ne=%d lr=%d: mqx_ modified\n", rows, tc.n_embd, hc_lr);
            ++bad;
        }

        auto mix_leg = d_mix_leg.read(size_t(rows) * size_t(tc.n_embd));
        auto mix_mpp = d_mix_mpp.read(size_t(rows) * size_t(tc.n_embd));
        auto e_gpu = eval_err(mix_mpp, mix_leg);

        std::vector<int> sample_rows;
        if (rows <= 257 && tc.n_embd <= 256) {
            sample_rows.resize(size_t(rows));
            for (int t = 0; t < rows; ++t) sample_rows[size_t(t)] = t;
        } else {
            for (int t : {0, 1, 31, 32, rows / 2, rows - 2, rows - 1}) {
                if (t >= 0 && t < rows) sample_rows.push_back(t);
            }
        }
        std::vector<float> cpu_ref(sample_rows.size() * size_t(tc.n_embd));
        std::vector<float> mpp_sub(sample_rows.size() * size_t(tc.n_embd));
        std::vector<double> lo_row(static_cast<size_t>(hc_lr));
        for (size_t ri = 0; ri < sample_rows.size(); ++ri) {
            const int t = sample_rows[ri];
            const size_t lo_stride = size_t(tc.has_split ? (hc_lr + hc) : hc_lr);
            for (int k = 0; k < hc_lr; ++k) {
                const double v = double(lo_in_h[size_t(t) * lo_stride + size_t(k)]) * 0.25;
                lo_row[size_t(k)] = v * sig64(v);
            }
            for (int d = 0; d < tc.n_embd; ++d) {
                double acc = 0.0;
                for (int c = 0; c < hc; ++c) {
                    const size_t x_off = (size_t(t) * 4u + size_t(c)) * size_t(tc.n_embd) + size_t(d);
                    const double xn_v = double(r_h[x_off]) * double(inv_host[size_t(t) * 4u + size_t(c)]) *
                                        double(wn_h[size_t(c) * size_t(tc.n_embd) + size_t(d)]);
                    const float* wu = w_up.fp32.data() + (size_t(c) * size_t(tc.n_embd) + size_t(d)) * size_t(hc_lr);
                    double g_val = 0.0;
                    for (int k = 0; k < hc_lr; ++k) g_val += double(wu[k]) * lo_row[size_t(k)];
                    acc += xn_v * sig64(g_val);
                }
                cpu_ref[ri * size_t(tc.n_embd) + size_t(d)] = float(0.25 * acc);
                mpp_sub[ri * size_t(tc.n_embd) + size_t(d)] = mix_mpp[size_t(t) * size_t(tc.n_embd) + size_t(d)];
            }
        }
        auto e_cpu = eval_err(mpp_sub, cpu_ref);

        bool inj_ok = true;
        if (tc.has_split && !tc.null_inj) {
            auto ei = eval_err(d_inj_mpp.read(size_t(rows) * 4u), d_inj_leg.read(size_t(rows) * 4u));
            inj_ok = ei.finite && ei.max_abs == 0.0f;
            if (!inj_ok) {
                std::printf("FAIL gr_mpp out_inj r=%d ne=%d lr=%d: max_abs=%g\n", rows, tc.n_embd, hc_lr, ei.max_abs);
                ++bad;
            }
        }

        const bool ok = e_gpu.finite && e_gpu.rel_err < 2e-3f && e_cpu.finite && e_cpu.rel_err < 2e-3f && inj_ok;
        std::printf("%s gr_mpp r=%4d ne=%4d lr=%3d split=%d null_inj=%d | vs_legacy max=%.3e rel=%.3e | vs_cpu max=%.3e rel=%.3e\n",
                    ok ? "PASS" : "FAIL", rows, tc.n_embd, hc_lr, int(tc.has_split), int(tc.null_inj),
                    e_gpu.max_abs, e_gpu.rel_err, e_cpu.max_abs, e_cpu.rel_err);
        if (!ok) ++bad;
        ++checks;
    }

    p::metal_gr_prefill_i8_set_override(-1);
    p::metal_prefill_a10_gr_set_override(-1);
    md::set_prefill_a10_for_test(-1);

    if (bad == 0) {
        std::printf("PASS gr_mpp_up_gate_mean FP16 parity: %d/%d cases passed\n", checks, checks);
    }
    return bad;
}

// 4c) Live GPU parity for INT8 GR up+gate-mean V1 (native Q8_0) vs FP64 CPU reference.
int test_up_gate_mean_i8_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    int checks = 0;
    const float eps = 1e-6f;
    std::mt19937 rng(282828u);

    struct Case {
        int rows;
        int n_embd;
        int hc_lr;
        bool has_split;
        bool null_inj;
    };
    const Case cases[] = {
        {128,  256, 256, true,  false},
        {128,  256, 256, false, true},
        {256,  256, 512, true,  false},
        {257,  256, 256, true,  true},
        {257,  256, 512, false, true},
        {257, 2048, 256, true,  false},
        {1024, 256, 512, true,  false},
        {1024,2048, 256, true,  false},
        {1024,2048, 256, false, true},
        {4096,2048, 256, true,  false},
        {4096,2048, 512, true,  false},
    };

    for (const auto& tc : cases) {
        const int hc = 4;
        const int hc_dim = hc * tc.n_embd;
        const int rows = tc.rows;
        const int hc_lr = tc.hc_lr;

        auto r_h = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.2f);
        auto wn_h = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn_h) v += 1.0f;
        auto lo_in_h = rand_vec(size_t(rows) * size_t(tc.has_split ? (hc_lr + hc) : hc_lr), rng, 2.0f);
        auto w_up = make_q8_weight(hc_lr, hc_dim, rng, 0.10f);

        Buffer d_r(r_h), d_wn(wn_h), d_lo_in(lo_in_h);
        Buffer d_mq(size_t(rows) * size_t(hc_dim) * sizeof(uint16_t));
        Buffer d_inv(size_t(rows) * size_t(hc) * sizeof(float));
        const size_t lo_sc_bytes = (rows <= 257)
            ? (size_t(rows) * size_t(hc_lr) * sizeof(uint16_t))
            : (size_t(rows) * size_t(hc_lr + hc) * sizeof(float));
        Buffer d_lo_sc(lo_sc_bytes);
        Buffer d_gate(size_t(rows) * size_t(hc_dim) * sizeof(float));
        Buffer d_mix(size_t(rows) * size_t(tc.n_embd) * sizeof(float));
        Buffer d_inj(size_t(rows) * size_t(hc) * sizeof(float));

        Buffer d_wup(w_up.raw.size());
        d_wup.put(w_up.raw.data(), w_up.raw.size());

        md::set_prefill_a10_for_test(1, 0, /*force_non_a10=*/!is_a10);
        p::metal_prefill_a10_gr_set_override(1);
        p::metal_gr_prefill_i8_set_override(0);
        p::metal_gr_prefill_i8_v2_set_override(0);
        p::q4_gr_norm_half(d_r.as(), d_wn.as(), nullptr, d_mq.ptr, tc.n_embd, hc, rows, eps, s, d_inv.as());
        ck(g::stream_synchronize(s));
        auto mq_before = d_mq.read<uint16_t>(size_t(rows) * size_t(hc_dim));
        auto inv_host = d_inv.read(size_t(rows) * size_t(hc));

        ck(g::memset_async(d_lo_sc.ptr, 0xFF, lo_sc_bytes, s));
        ck(g::memset_async(d_gate.ptr, 0xFF, size_t(rows) * size_t(hc_dim) * sizeof(float), s));
        ck(g::memset_async(d_mix.ptr, 0xFF, size_t(rows) * size_t(tc.n_embd) * sizeof(float), s));
        ck(g::memset_async(d_inj.ptr, 0xFF, size_t(rows) * size_t(hc) * sizeof(float), s));

        p::metal_gr_prefill_i8_set_override(1);
        const bool ran = p::metal_gr_mpp_up_gate_mean(
            tc.has_split, d_lo_in.as(), d_lo_sc.ptr,
            (tc.has_split && !tc.null_inj) ? d_inj.as() : nullptr,
            d_wup.ptr, d_gate.ptr, d_mq.ptr, d_mix.as(),
            tc.n_embd, hc, hc_lr, rows, s);
        ck(g::stream_synchronize(s));
        if (!ran) {
            std::printf("FAIL gr_mpp_i8 r=%d ne=%d lr=%d split=%d: returned false\n",
                        rows, tc.n_embd, hc_lr, int(tc.has_split));
            ++bad;
            continue;
        }

        if (d_mq.read<uint16_t>(size_t(rows) * size_t(hc_dim)) != mq_before) {
            std::printf("FAIL gr_mpp_i8 r=%d ne=%d lr=%d: mqx_ modified\n", rows, tc.n_embd, hc_lr);
            ++bad;
        }

        auto mix_got = d_mix.read(size_t(rows) * size_t(tc.n_embd));
        std::vector<int> sample_rows;
        if (rows <= 257 && tc.n_embd <= 256) {
            sample_rows.resize(size_t(rows));
            for (int t = 0; t < rows; ++t) sample_rows[size_t(t)] = t;
        } else {
            for (int t : {0, 1, 31, 32, 63, 64, rows / 2, rows - 2, rows - 1}) {
                if (t >= 0 && t < rows) sample_rows.push_back(t);
            }
        }
        std::vector<float> cpu_ref(sample_rows.size() * size_t(tc.n_embd));
        std::vector<float> got_sub(sample_rows.size() * size_t(tc.n_embd));
        std::vector<double> lo_row(static_cast<size_t>(hc_lr));
        for (size_t ri = 0; ri < sample_rows.size(); ++ri) {
            const int t = sample_rows[ri];
            const size_t lo_stride = size_t(tc.has_split ? (hc_lr + hc) : hc_lr);
            for (int k = 0; k < hc_lr; ++k) {
                const double v = double(lo_in_h[size_t(t) * lo_stride + size_t(k)]) * 0.25;
                lo_row[size_t(k)] = v * sig64(v);
            }
            for (int d = 0; d < tc.n_embd; ++d) {
                double acc = 0.0;
                for (int c = 0; c < hc; ++c) {
                    const size_t x_off = (size_t(t) * 4u + size_t(c)) * size_t(tc.n_embd) + size_t(d);
                    const double xn_v = double(r_h[x_off]) * double(inv_host[size_t(t) * 4u + size_t(c)]) *
                                        double(wn_h[size_t(c) * size_t(tc.n_embd) + size_t(d)]);
                    const float* wu = w_up.fp32.data() + (size_t(c) * size_t(tc.n_embd) + size_t(d)) * size_t(hc_lr);
                    double g_val = 0.0;
                    for (int k = 0; k < hc_lr; ++k) g_val += double(wu[k]) * lo_row[size_t(k)];
                    acc += xn_v * sig64(g_val);
                }
                cpu_ref[ri * size_t(tc.n_embd) + size_t(d)] = float(0.25 * acc);
                got_sub[ri * size_t(tc.n_embd) + size_t(d)] = mix_got[size_t(t) * size_t(tc.n_embd) + size_t(d)];
            }
        }
        auto e_cpu = eval_err(got_sub, cpu_ref);

        size_t full_non_finite = 0;
        for (float v : mix_got) if (!std::isfinite(v)) ++full_non_finite;

        bool inj_ok = true;
        if (tc.has_split && !tc.null_inj) {
            auto inj_got = d_inj.read(size_t(rows) * 4u);
            std::vector<float> inj_ref(size_t(rows) * 4u);
            for (int t = 0; t < rows; ++t) {
                for (int c = 0; c < hc; ++c) {
                    inj_ref[size_t(t) * 4u + size_t(c)] = lo_in_h[size_t(t) * size_t(hc_lr + hc) + size_t(hc_lr + c)];
                }
            }
            auto ei = eval_err(inj_got, inj_ref);
            inj_ok = ei.finite && ei.max_abs == 0.0f &&
                     (std::memcmp(inj_got.data(), inj_ref.data(), inj_ref.size() * sizeof(float)) == 0);
            if (!inj_ok) {
                std::printf("FAIL gr_mpp_i8 out_inj r=%d ne=%d lr=%d: max_abs=%g\n",
                            rows, tc.n_embd, hc_lr, ei.max_abs);
                ++bad;
            }
        }

        const bool ok = e_cpu.finite && full_non_finite == 0 && e_cpu.cos >= 0.999 && e_cpu.rel_err <= 0.025f && inj_ok;
        std::printf("%s gr_mpp_i8 r=%4d ne=%4d lr=%3d split=%d | cos=%.6f rel=%.3e max=%.3e nonfin=%zu\n",
                    ok ? "PASS" : "FAIL", rows, tc.n_embd, hc_lr, int(tc.has_split),
                    e_cpu.cos, e_cpu.rel_err, e_cpu.max_abs, full_non_finite);
        if (!ok) ++bad;
        ++checks;
    }

    p::metal_gr_prefill_i8_v2_set_override(-1);
    p::metal_gr_prefill_i8_set_override(-1);
    p::metal_prefill_a10_gr_set_override(-1);
    md::set_prefill_a10_for_test(-1);

    if (bad == 0) {
        std::printf("PASS gr_mpp_up_gate_mean INT8 V1 parity: %d/%d cases passed\n", checks, checks);
    }
    return bad;
}

// 4c-2) Live GPU parity for INT8 GR Up-Gate-Mean V2 (STRATA_METAL_GR_PREFILL_I8_V2=1).
int test_up_gate_mean_i8_v2_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    int checks = 0;
    const float eps = 1e-6f;
    std::mt19937 rng(303030u);

    struct RestoreV2 {
        ~RestoreV2() {
            p::metal_gr_prefill_i8_v2_set_override(-1);
            p::metal_gr_prefill_i8_set_override(-1);
            p::metal_prefill_a10_gr_set_override(-1);
            md::set_prefill_a10_for_test(-1);
        }
    } restore;

    // Part A: Raw gr_mpp_up_gate_mean_i8_v2_raw vs V1 & exact FP64 CPU reference on INT8 inputs.
    {
        constexpr int kHcLr = 256;
        std::uniform_int_distribution<int> idist(-127, 127);
        std::uniform_real_distribution<float> sdist(0.002f, 0.015f);
        std::uniform_real_distribution<float> xdist(-2.0f, 2.0f);

        auto run_raw_case = [&](int rows, int n_embd, bool extreme_gate, const char* tag) {
            const size_t lo_n = size_t(rows) * kHcLr;
            const size_t w_n = 4ULL * size_t(n_embd) * kHcLr;
            const size_t xn_n = size_t(rows) * 4ULL * size_t(n_embd);
            const size_t out_n = size_t(rows) * size_t(n_embd);

            std::vector<int8_t> lo_i8(lo_n);
            std::vector<float> lo_s(static_cast<size_t>(rows));
            std::vector<int8_t> w_i8(w_n);
            std::vector<float> w_s(4ULL * size_t(n_embd));
            std::vector<uint16_t> xn_h(xn_n);

            for (int8_t& v : lo_i8) v = int8_t(idist(rng));
            for (int8_t& v : w_i8) v = int8_t(idist(rng));
            for (size_t i = 0; i < lo_s.size(); ++i) lo_s[i] = extreme_gate ? (0.40f + 0.05f * float(i % 7)) : sdist(rng);
            for (size_t i = 0; i < w_s.size(); ++i) w_s[i] = extreme_gate ? (0.40f + 0.05f * float(i % 5)) : sdist(rng);
            for (size_t i = 0; i < xn_n; ++i) xn_h[i] = ggml_fp32_to_fp16(xdist(rng));

            if (extreme_gate) {
                for (int t = 0; t < rows; ++t) {
                    for (int k = 0; k < kHcLr; ++k) lo_i8[size_t(t) * kHcLr + size_t(k)] = 100;
                }
                for (int c = 0; c < 4; ++c) {
                    for (int d = 0; d < n_embd; ++d) {
                        const int8_t val = (((c + d) & 1) == 0) ? int8_t(100) : int8_t(-100);
                        for (int k = 0; k < kHcLr; ++k) {
                            w_i8[(size_t(c) * size_t(n_embd) + size_t(d)) * kHcLr + size_t(k)] = val;
                        }
                    }
                }
            }

            Buffer d_lo_i8(lo_n), d_lo_s(lo_s), d_w_i8(w_n), d_w_s(w_s);
            Buffer d_xn_h(xn_n * sizeof(uint16_t));
            Buffer d_out_v1(out_n * sizeof(float)), d_out_v2(out_n * sizeof(float));
            d_lo_i8.put(lo_i8.data(), lo_n);
            d_w_i8.put(w_i8.data(), w_n);
            d_xn_h.put(xn_h.data(), xn_n * sizeof(uint16_t));
            ck(g::memset_async(d_out_v1.ptr, 0xFF, out_n * sizeof(float), s));
            ck(g::memset_async(d_out_v2.ptr, 0xFF, out_n * sizeof(float), s));

            md::gr_mpp_up_gate_mean_i8_raw(d_lo_i8.ptr, d_lo_s.ptr, d_w_i8.ptr, d_w_s.ptr,
                                           d_xn_h.ptr, d_out_v1.as(), n_embd, kHcLr, rows, s);
            md::gr_mpp_up_gate_mean_i8_v2_raw(d_lo_i8.ptr, d_lo_s.ptr, d_w_i8.ptr, d_w_s.ptr,
                                              d_xn_h.ptr, d_out_v2.as(), n_embd, kHcLr, rows, s);
            ck(g::stream_synchronize(s));

            const auto got_v1 = d_out_v1.read(out_n);
            const auto got_v2 = d_out_v2.read(out_n);

            size_t nonfin_v2 = 0;
            for (float v : got_v2) {
                if (!std::isfinite(v)) ++nonfin_v2;
            }

            std::vector<int> srows;
            if (rows <= 65 && n_embd <= 136) {
                srows.resize(size_t(rows));
                for (int t = 0; t < rows; ++t) srows[size_t(t)] = t;
            } else {
                for (int t : {0, 1, 15, 16, 31, 63, 64, rows / 2, rows - 2, rows - 1}) {
                    if (t >= 0 && t < rows && std::find(srows.begin(), srows.end(), t) == srows.end()) {
                        srows.push_back(t);
                    }
                }
            }
            std::vector<float> cpu_ref(srows.size() * size_t(n_embd));
            std::vector<float> v2_sub(srows.size() * size_t(n_embd));
            for (size_t ri = 0; ri < srows.size(); ++ri) {
                const int t = srows[ri];
                const int8_t* lo_r = lo_i8.data() + size_t(t) * kHcLr;
                const double sa = double(lo_s[size_t(t)]);
                for (int d = 0; d < n_embd; ++d) {
                    double acc = 0.0;
                    for (int c = 0; c < 4; ++c) {
                        const int8_t* w_r = w_i8.data() + (size_t(c) * size_t(n_embd) + size_t(d)) * kHcLr;
                        int32_t dot_i = 0;
                        for (int k = 0; k < kHcLr; ++k) dot_i += int32_t(lo_r[k]) * int32_t(w_r[k]);
                        const double g_val = double(dot_i) * (sa * double(w_s[size_t(c) * size_t(n_embd) + size_t(d)]));
                        const double xv = double(ggml_fp16_to_fp32(
                            xn_h[(size_t(t) * 4u + size_t(c)) * size_t(n_embd) + size_t(d)]));
                        acc += xv * sig64(g_val);
                    }
                    cpu_ref[ri * size_t(n_embd) + size_t(d)] = float(0.25 * acc);
                    v2_sub[ri * size_t(n_embd) + size_t(d)] = got_v2[size_t(t) * size_t(n_embd) + size_t(d)];
                }
            }

            const auto e_cpu = eval_err(v2_sub, cpu_ref);
            const auto e_v1 = eval_err(got_v2, got_v1);
            const bool v1_ok = extreme_gate ? (!e_v1.finite || e_v1.rel_err < 1e-5f) : (e_v1.finite && e_v1.rel_err < 1e-5f);
            const bool ok = (nonfin_v2 == 0) && e_cpu.finite && e_cpu.rel_err < 1e-5f && v1_ok;
            if (!ok) {
                std::printf("FAIL gr_i8_v2_raw [%s] r=%d ne=%d ext=%d | nonfin=%zu | vs_v1 rel=%.3e | vs_cpu rel=%.3e max=%.3e\n",
                            tag, rows, n_embd, int(extreme_gate), nonfin_v2, e_v1.rel_err, e_cpu.rel_err, e_cpu.max_abs);
                ++bad;
            }
            ++checks;
        };

        for (int n_embd : {64, 136, 2048}) {
            for (int rows : {1, 17, 63, 64, 65, 256}) {
                run_raw_case(rows, n_embd, false, "rand");
            }
        }
        for (int n_embd : {64, 136}) {
            for (int rows : {1, 65}) {
                run_raw_case(rows, n_embd, true, "extreme_gate_gt200");
            }
        }
    }

    // Part B: Full metal_gr_mpp_up_gate_mean with V2 override=1 vs V1 (V2 override=0) & CPU FP64 ref + zero extra VRAM.
    {
        struct FullCase {
            int rows;
            int n_embd;
            bool has_split;
        };
        const FullCase cases[] = {
            {128,   64, true},
            {128,   64, false},
            {129,  136, true},
            {256, 2048, true},
            {256, 2048, false},
        };

        for (const auto& tc : cases) {
            const int hc = 4, hc_lr = 256;
            const int hc_dim = hc * tc.n_embd;
            const int rows = tc.rows;
            auto r_h = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.2f);
            auto wn_h = rand_vec(size_t(hc_dim), rng, 0.25f);
            for (float& v : wn_h) v += 1.0f;
            auto lo_in_h = rand_vec(size_t(rows) * size_t(tc.has_split ? (hc_lr + hc) : hc_lr), rng, 2.0f);
            auto w_up = make_q8_weight(hc_lr, hc_dim, rng, 0.10f);

            Buffer d_r(r_h), d_wn(wn_h), d_lo_in(lo_in_h);
            Buffer d_mq(size_t(rows) * size_t(hc_dim) * sizeof(uint16_t));
            Buffer d_inv(size_t(rows) * size_t(hc) * sizeof(float));
            Buffer d_lo_sc(size_t(rows) * size_t(hc_lr + hc) * sizeof(float));
            Buffer d_gate(size_t(rows) * size_t(hc_dim) * sizeof(float));
            Buffer d_mix_v1(size_t(rows) * size_t(tc.n_embd) * sizeof(float));
            Buffer d_mix_v2(size_t(rows) * size_t(tc.n_embd) * sizeof(float));
            Buffer d_inj_v1(size_t(rows) * size_t(hc) * sizeof(float));
            Buffer d_inj_v2(size_t(rows) * size_t(hc) * sizeof(float));
            Buffer d_wup(w_up.raw.size());
            d_wup.put(w_up.raw.data(), w_up.raw.size());

            md::set_prefill_a10_for_test(1, 0, /*force_non_a10=*/!is_a10);
            p::metal_prefill_a10_gr_set_override(1);
            p::metal_gr_prefill_i8_set_override(0);
            p::metal_gr_prefill_i8_v2_set_override(0);
            p::q4_gr_norm_half(d_r.as(), d_wn.as(), nullptr, d_mq.ptr, tc.n_embd, hc, rows, eps, s, d_inv.as());
            ck(g::stream_synchronize(s));
            const auto mq_before = d_mq.read<uint16_t>(size_t(rows) * size_t(hc_dim));
            const auto inv_host = d_inv.read(size_t(rows) * size_t(hc));

            p::metal_gr_prefill_i8_set_override(1);
            p::metal_gr_prefill_i8_v2_set_override(0);
            ck(g::memset_async(d_mix_v1.ptr, 0xFF, size_t(rows) * size_t(tc.n_embd) * sizeof(float), s));
            const bool ok1 = p::metal_gr_mpp_up_gate_mean(
                tc.has_split, d_lo_in.as(), d_lo_sc.ptr, tc.has_split ? d_inj_v1.as() : nullptr,
                d_wup.ptr, d_gate.ptr, d_mq.ptr, d_mix_v1.as(), tc.n_embd, hc, hc_lr, rows, s);

            p::metal_gr_prefill_i8_v2_set_override(1);
            ck(g::memset_async(d_mix_v2.ptr, 0xFF, size_t(rows) * size_t(tc.n_embd) * sizeof(float), s));
            const size_t alloc_before = g::metal::current_allocated_bytes();
            const bool ok2 = p::metal_gr_mpp_up_gate_mean(
                tc.has_split, d_lo_in.as(), d_lo_sc.ptr, tc.has_split ? d_inj_v2.as() : nullptr,
                d_wup.ptr, d_gate.ptr, d_mq.ptr, d_mix_v2.as(), tc.n_embd, hc, hc_lr, rows, s);
            const size_t alloc_after = g::metal::current_allocated_bytes();
            ck(g::stream_synchronize(s));

            if (!ok1 || !ok2 || alloc_after != alloc_before) {
                std::printf("FAIL gr_i8_v2 full r=%d ne=%d split=%d: ok=%d/%d alloc_delta=%zd\n",
                            rows, tc.n_embd, int(tc.has_split), int(ok1), int(ok2),
                            static_cast<ptrdiff_t>(alloc_after) - static_cast<ptrdiff_t>(alloc_before));
                ++bad;
                ++checks;
                continue;
            }
            if (d_mq.read<uint16_t>(size_t(rows) * size_t(hc_dim)) != mq_before) {
                std::printf("FAIL gr_i8_v2 full r=%d ne=%d: mqx_ mutated\n", rows, tc.n_embd);
                ++bad;
            }
            const auto mix_v1 = d_mix_v1.read(size_t(rows) * size_t(tc.n_embd));
            const auto mix_v2 = d_mix_v2.read(size_t(rows) * size_t(tc.n_embd));
            const auto e_v1 = eval_err(mix_v2, mix_v1);

            std::vector<int> srows;
            for (int t : {0, 1, 63, 64, rows / 2, rows - 2, rows - 1}) {
                if (t >= 0 && t < rows && std::find(srows.begin(), srows.end(), t) == srows.end()) {
                    srows.push_back(t);
                }
            }
            std::vector<float> cpu_ref(srows.size() * size_t(tc.n_embd));
            std::vector<float> v2_sub(srows.size() * size_t(tc.n_embd));
            std::vector<double> lo_row(static_cast<size_t>(hc_lr));
            for (size_t ri = 0; ri < srows.size(); ++ri) {
                const int t = srows[ri];
                const size_t lo_stride = size_t(tc.has_split ? (hc_lr + hc) : hc_lr);
                for (int k = 0; k < hc_lr; ++k) {
                    const double v = double(lo_in_h[size_t(t) * lo_stride + size_t(k)]) * 0.25;
                    lo_row[size_t(k)] = v * sig64(v);
                }
                for (int d = 0; d < tc.n_embd; ++d) {
                    double acc = 0.0;
                    for (int c = 0; c < hc; ++c) {
                        const size_t x_off = (size_t(t) * 4u + size_t(c)) * size_t(tc.n_embd) + size_t(d);
                        const double xn_v = double(r_h[x_off]) * double(inv_host[size_t(t) * 4u + size_t(c)]) *
                                            double(wn_h[size_t(c) * size_t(tc.n_embd) + size_t(d)]);
                        const float* wu = w_up.fp32.data() + (size_t(c) * size_t(tc.n_embd) + size_t(d)) * size_t(hc_lr);
                        double g_val = 0.0;
                        for (int k = 0; k < hc_lr; ++k) g_val += double(wu[k]) * lo_row[size_t(k)];
                        acc += xn_v * sig64(g_val);
                    }
                    cpu_ref[ri * size_t(tc.n_embd) + size_t(d)] = float(0.25 * acc);
                    v2_sub[ri * size_t(tc.n_embd) + size_t(d)] = mix_v2[size_t(t) * size_t(tc.n_embd) + size_t(d)];
                }
            }
            const auto e_cpu = eval_err(v2_sub, cpu_ref);
            bool inj_ok = true;
            if (tc.has_split) {
                inj_ok = (d_inj_v1.read<uint32_t>(size_t(rows) * 4u) == d_inj_v2.read<uint32_t>(size_t(rows) * 4u));
            }
            const bool ok = e_v1.finite && e_v1.rel_err < 1e-5f && e_cpu.finite && e_cpu.cos >= 0.999 &&
                            e_cpu.rel_err <= 0.025f && inj_ok;
            std::printf("%s gr_i8_v2 full r=%3d ne=%4d split=%d | vs_v1 rel=%.3e | vs_cpu cos=%.6f rel=%.3e\n",
                        ok ? "PASS" : "FAIL", rows, tc.n_embd, int(tc.has_split),
                        e_v1.rel_err, e_cpu.cos, e_cpu.rel_err);
            if (!ok) ++bad;
            ++checks;
        }
    }

    // Part C: Clean fallback to V1 when V2 preconditions aren't met (hc_lr=512, n_embd%8!=0, 8B-aligned xn_h).
    {
        md::set_prefill_a10_for_test(1, 0, /*force_non_a10=*/!is_a10);
        p::metal_prefill_a10_gr_set_override(1);
        p::metal_gr_prefill_i8_set_override(1);
        struct FallbackCase {
            int rows;
            int n_embd;
            int hc_lr;
            size_t xn_pad_halfs;
            const char* tag;
        };
        const FallbackCase fcs[] = {
            {256,  64, 512, 0u, "hc_lr_512"},
            {128, 132, 256, 0u, "n_embd_nonmul8"},
            {128,  64, 256, 4u, "xn_8b_align"},
        };
        for (const auto& fc : fcs) {
            const int hc = 4, hc_dim = hc * fc.n_embd;
            auto lo_in = rand_vec(size_t(fc.rows) * size_t(fc.hc_lr + hc), rng, 1.5f);
            auto w_up = make_q8_weight(fc.hc_lr, hc_dim, rng, 0.10f);
            auto xn_f = rand_vec(size_t(fc.rows) * size_t(hc_dim), rng, 1.0f);
            std::vector<uint16_t> xn_h(fc.xn_pad_halfs + xn_f.size(), 0u);
            for (size_t i = 0; i < xn_f.size(); ++i) xn_h[fc.xn_pad_halfs + i] = ggml_fp32_to_fp16(xn_f[i]);

            Buffer d_lo_in(lo_in), d_lo_sc(size_t(fc.rows) * size_t(fc.hc_lr + hc) * sizeof(float));
            Buffer d_wup(w_up.raw.size()), d_gate(size_t(fc.rows) * size_t(hc_dim) * sizeof(float));
            Buffer d_xn(xn_h.size() * sizeof(uint16_t));
            Buffer d_m1(size_t(fc.rows) * size_t(fc.n_embd) * sizeof(float));
            Buffer d_m2(size_t(fc.rows) * size_t(fc.n_embd) * sizeof(float));
            d_wup.put(w_up.raw.data(), w_up.raw.size());
            d_xn.put(xn_h.data(), xn_h.size() * sizeof(uint16_t));
            const void* xn_ptr = d_xn.as<uint16_t>() + fc.xn_pad_halfs;

            p::metal_gr_prefill_i8_v2_set_override(0);
            const bool ok1 = p::metal_gr_mpp_up_gate_mean(
                true, d_lo_in.as(), d_lo_sc.ptr, nullptr, d_wup.ptr, d_gate.ptr, xn_ptr,
                d_m1.as(), fc.n_embd, hc, fc.hc_lr, fc.rows, s);
            p::metal_gr_prefill_i8_v2_set_override(1);
            const bool ok2 = p::metal_gr_mpp_up_gate_mean(
                true, d_lo_in.as(), d_lo_sc.ptr, nullptr, d_wup.ptr, d_gate.ptr, xn_ptr,
                d_m2.as(), fc.n_embd, hc, fc.hc_lr, fc.rows, s);
            ck(g::stream_synchronize(s));
            const bool eq = ok1 && ok2 &&
                (d_m1.read<uint32_t>(size_t(fc.rows) * size_t(fc.n_embd)) ==
                 d_m2.read<uint32_t>(size_t(fc.rows) * size_t(fc.n_embd)));
            if (!eq) {
                std::printf("FAIL gr_i8_v2 fallback [%s]: ok=%d/%d or output mismatch\n", fc.tag, int(ok1), int(ok2));
                ++bad;
            }
            ++checks;
        }
    }

    if (bad == 0) {
        std::printf("PASS gr_mpp_up_gate_mean INT8 V2 parity: %d/%d cases passed\n", checks, checks);
    }
    return bad;
}

// 5) Optional --bench A/B comparing legacy vs GR MPP FP16 / INT8 V1 / V2 at rows=4096, n_embd=2048, hc_lr=256.
void run_bench(g::Stream s, bool is_a10) {
    const int rows = 4096, n_embd = 2048, hc = 4, hc_dim = hc * n_embd, hc_lr = 256;
    const float eps = 1e-6f;
    const int warmup = 3;
    const int iters = 10;
    const double calls_16k = 80.0 * 4.0;

    std::mt19937 rng(20261217u);
    auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.0f);
    auto bo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.5f);
    auto pinj = rand_vec(size_t(rows) * size_t(hc), rng, 1.0f);
    auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
    for (float& v : wn) v += 1.0f;
    auto lo_inj = rand_vec(size_t(rows) * size_t(hc_lr + hc), rng, 1.5f);
    auto w_up = make_q8_weight(hc_lr, hc_dim, rng, 0.10f);

    Buffer d_r(r0), d_bo(bo), d_pinj(pinj), d_wn(wn);
    Buffer d_mq(size_t(rows) * size_t(hc_dim) * 2u);
    Buffer d_inv(size_t(rows) * size_t(hc) * 4u);
    Buffer d_lo_inj(lo_inj);
    Buffer d_lo(size_t(rows) * size_t(hc_lr) * 4u);
    Buffer d_lo_q(p::Mmq::q8_bytes(rows, hc_lr));
    Buffer d_wup(w_up.raw.size());
    d_wup.put(w_up.raw.data(), w_up.raw.size());
    Buffer d_gate(size_t(rows) * size_t(hc_dim) * 4u);
    Buffer d_mix(size_t(rows) * size_t(n_embd) * 4u);
    Buffer d_inj(size_t(rows) * size_t(hc) * 4u);

    auto measure_ms = [&](auto&& fn) -> double {
        for (int i = 0; i < warmup; ++i) fn();
        ck(g::stream_synchronize(s));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        ck(g::stream_synchronize(s));
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
    };

    std::printf("\n=== GR Prefill A/B Bench (rows=%d, n_embd=%d, hc_lr=%d, 16K=%.0f calls) ===\n",
                rows, n_embd, hc_lr, calls_16k);

    md::set_prefill_a10_for_test(0, 0, false);
    p::metal_prefill_a10_gr_set_override(0);
    p::metal_gr_prefill_i8_set_override(0);
    const double ms_wn_leg = measure_ms([&] {
        p::q4_gr_write_norm_half(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                 n_embd, hc, rows, eps, s, d_inv.as());
    });
    md::set_prefill_a10_for_test(1, 0, !is_a10);
    p::metal_prefill_a10_gr_set_override(1);
    p::metal_gr_prefill_i8_set_override(0);
    const double ms_wn_4s = measure_ms([&] {
        p::q4_gr_write_norm_half(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                 n_embd, hc, rows, eps, s, d_inv.as());
    });
    std::printf("  write_norm_half legacy : %.3f ms/call (16K est: %6.1f ms)\n", ms_wn_leg, ms_wn_leg * calls_16k);
    std::printf("  write_norm_half 4s     : %.3f ms/call (16K est: %6.1f ms) | speedup %.2fx\n",
                ms_wn_4s, ms_wn_4s * calls_16k, ms_wn_leg / ms_wn_4s);

    d_r.put(r0.data(), r0.size() * sizeof(float));
    p::q4_gr_norm_half(d_r.as(), d_wn.as(), nullptr, d_mq.ptr, n_embd, hc, rows, eps, s, d_inv.as());
    ck(g::stream_synchronize(s));

    p::Mmq mmq;
    md::set_prefill_a10_for_test(0, 0, false);
    p::metal_prefill_a10_gr_set_override(0);
    p::metal_gr_prefill_i8_set_override(0);
    const double ms_up_leg_full = measure_ms([&] {
        p::q4_gr_split_silu_quant(d_lo_inj.as(), d_lo.as(), nullptr, d_inj.as(), hc_lr, hc, rows, s);
        p::Mmq::quantize(d_lo.as(), nullptr, d_lo_q.ptr, 8, hc_lr, hc_lr, rows, s);
        mmq.mul(d_wup.ptr, 8, hc_dim, hc_lr, 0, 1, d_lo_q.ptr, nullptr, nullptr, rows, rows,
                d_gate.as(), hc_dim, s);
        p::q4_gr_gate_mean_r(d_r.as(), d_inv.as(), d_wn.as(), d_gate.as(), d_mix.as(), nullptr,
                             n_embd, hc, rows, s);
    });

    md::set_prefill_a10_for_test(1, 0, !is_a10);
    p::metal_prefill_a10_gr_set_override(1);
    p::metal_gr_prefill_i8_set_override(0);
    const double ms_up_mpp_full = measure_ms([&] {
        p::metal_gr_mpp_up_gate_mean(true, d_lo_inj.as(), d_lo.ptr, d_inj.as(),
                                     d_wup.ptr, d_gate.ptr, d_mq.ptr, d_mix.as(),
                                     n_embd, hc, hc_lr, rows, s);
    });

    p::metal_gr_prefill_i8_set_override(1);
    p::metal_gr_prefill_i8_v2_set_override(0);
    const double ms_up_i8_full = measure_ms([&] {
        p::metal_gr_mpp_up_gate_mean(true, d_lo_inj.as(), d_lo.ptr, d_inj.as(),
                                     d_wup.ptr, d_gate.ptr, d_mq.ptr, d_mix.as(),
                                     n_embd, hc, hc_lr, rows, s);
    });

    p::metal_gr_prefill_i8_v2_set_override(1);
    const double ms_up_i8_v2 = measure_ms([&] {
        p::metal_gr_mpp_up_gate_mean(true, d_lo_inj.as(), d_lo.ptr, d_inj.as(),
                                     d_wup.ptr, d_gate.ptr, d_mq.ptr, d_mix.as(),
                                     n_embd, hc, hc_lr, rows, s);
    });

    std::printf("  full legacy (silu+up)  : %.3f ms/call (16K est: %6.1f ms)\n", ms_up_leg_full, ms_up_leg_full * calls_16k);
    std::printf("  full GR-FP16           : %.3f ms/call (16K est: %6.1f ms) | speedup %.2fx\n",
                ms_up_mpp_full, ms_up_mpp_full * calls_16k, ms_up_leg_full / ms_up_mpp_full);
    std::printf("  full GR-I8 V1          : %.3f ms/call (16K est: %6.1f ms) | vs FP16 %.2fx\n",
                ms_up_i8_full, ms_up_i8_full * calls_16k, ms_up_mpp_full / ms_up_i8_full);
    std::printf("  full GR-I8 V2          : %.3f ms/call (16K est: %6.1f ms) | vs V1 %.2fx\n",
                ms_up_i8_v2, ms_up_i8_v2 * calls_16k, ms_up_i8_full / ms_up_i8_v2);

    p::metal_gr_prefill_i8_v2_set_override(-1);
    p::metal_gr_prefill_i8_set_override(-1);
    p::metal_prefill_a10_gr_set_override(-1);
    md::set_prefill_a10_for_test(-1);
}

// 4d) TileQ8_0_K8 parity for gr_mpp_dequant_q8_0_to_i8_k256_raw(is_k8=true), planar_q8_k8_dq_to_f16,
//     format/alignment rejection guards, and end-to-end metal_gr_mpp_up_gate_mean across FP16, INT8 V1, and INT8 V2.
int test_q8_k8_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    const float eps = 1e-6f;
    std::mt19937 rng(25282026u);

    md::set_prefill_a10_for_test(1, 0, /*force_non_a10=*/!is_a10);
    p::metal_prefill_a10_gr_set_override(1);

    // 1) Raw kernel parity: poly_a10_dequant_q8_0_k8_to_i8_k256 must be bit-exact with poly_a10_dequant_q8_0_to_i8_k256,
    //    and planar_q8_k8_dq_to_f16 must match CPU FP32 reference.
    {
        const int no = 1024, ni = 256;
        auto w_up = make_q8_weight(ni, no, rng, 0.12f);
        Buffer d_raw(w_up.raw.size()), d_k8(w_up.raw.size());
        d_raw.put(w_up.raw.data(), w_up.raw.size());
        d_k8.put(w_up.raw.data(), w_up.raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_k8.ptr, ni, no, s);

        Buffer i8_raw(size_t(no) * size_t(ni)), i8_k8(size_t(no) * size_t(ni));
        Buffer s_raw(size_t(no) * sizeof(float)), s_k8(size_t(no) * sizeof(float));
        Buffer f16_k8(size_t(no) * size_t(ni) * sizeof(uint16_t));
        md::gr_mpp_dequant_q8_0_to_i8_k256_raw(d_raw.ptr, i8_raw.ptr, s_raw.ptr, no, ni, s, /*is_k8=*/false);
        md::gr_mpp_dequant_q8_0_to_i8_k256_raw(d_k8.ptr, i8_k8.ptr, s_k8.ptr, no, ni, s, /*is_k8=*/true);
        p::planar_q8_k8_dq_to_f16(d_k8.ptr, f16_k8.ptr, no, ni, s);
        ck(g::stream_synchronize(s));

        if (i8_raw.read<int8_t>(size_t(no) * size_t(ni)) != i8_k8.read<int8_t>(size_t(no) * size_t(ni)) ||
            s_raw.read<uint32_t>(size_t(no)) != s_k8.read<uint32_t>(size_t(no))) {
            std::printf("FAIL q8_k8 raw gr_mpp_dequant_q8_0_k8_to_i8_k256 mismatch vs raw Q8_0\n");
            ++bad;
        }
        auto got_f32 = fp16_to_f32_vec(f16_k8.read<uint16_t>(size_t(no) * size_t(ni)));
        auto e = eval_err(got_f32, w_up.fp32);
        if (!e.finite || e.max_abs > 5e-3f) {
            std::printf("FAIL q8_k8 raw planar_q8_k8_dq_to_f16: finite=%d max=%.4e\n", int(e.finite), e.max_abs);
            ++bad;
        }
        if (bad == 0) {
            std::printf("PASS q8_k8 raw dequant (i8_k256 bit-exact vs Q8_0, dq_to_f16 max=%.3e)\n", e.max_abs);
        }
    }

    // 2) End-to-end metal_gr_mpp_up_gate_mean on GPU-repacked TileQ8_0_K8 weights across FP16, INT8 V1, and INT8 V2,
    //    plus fail-closed rejection on non-k8 planar format (Q8_0_Legacy) and misaligned Q8_0_K8 pointer.
    {
        const int rows = 256, n_embd = 2048, hc = 4, hc_dim = hc * n_embd, hc_lr = 256;
        auto r_h = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.2f);
        auto wn_h = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn_h) v += 1.0f;
        auto lo_in_h = rand_vec(size_t(rows) * size_t(hc_lr + hc), rng, 2.0f);
        auto w_up = make_q8_weight(hc_lr, hc_dim, rng, 0.10f);

        Buffer d_r(r_h), d_wn(wn_h), d_lo_in(lo_in_h);
        Buffer d_mq(size_t(rows) * size_t(hc_dim) * sizeof(uint16_t));
        Buffer d_inv(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_lo_sc(size_t(rows) * size_t(hc_lr + hc) * sizeof(float));
        Buffer d_gate(size_t(rows) * size_t(hc_dim) * sizeof(float));
        Buffer d_mix(size_t(rows) * size_t(n_embd) * sizeof(float));
        Buffer d_inj(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_wup(w_up.raw.size() + 16u);
        d_wup.put(w_up.raw.data(), w_up.raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_wup.ptr, hc_lr, hc_dim, s);
        ck(g::stream_synchronize(s));

        // Fail-closed guard: Q8_0_Legacy registration must be rejected.
        p::metal_planar_pack_register(d_wup.ptr, w_up.raw.size(), p::PlanarPackFormat::Q8_0_Legacy, hc_lr, hc_dim);
        if (p::metal_gr_mpp_up_gate_mean(true, d_lo_in.as(), d_lo_sc.ptr, d_inj.as(),
                                         d_wup.ptr, d_gate.ptr, d_mq.ptr, d_mix.as(),
                                         n_embd, hc, hc_lr, rows, s)) {
            std::printf("FAIL q8_k8: Q8_0_Legacy must fail closed\n");
            ++bad;
        }
        p::metal_planar_pack_unregister_range(d_wup.ptr, w_up.raw.size());

        // Fail-closed guard: misaligned Q8_0_K8 pointer must be rejected.
        void* mis_wup = static_cast<uint8_t*>(d_wup.ptr) + 8u;
        p::metal_planar_pack_register(mis_wup, w_up.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);
        if (p::metal_gr_mpp_up_gate_mean(true, d_lo_in.as(), d_lo_sc.ptr, d_inj.as(),
                                         mis_wup, d_gate.ptr, d_mq.ptr, d_mix.as(),
                                         n_embd, hc, hc_lr, rows, s)) {
            std::printf("FAIL q8_k8: misaligned Q8_0_K8 pointer must fail closed\n");
            ++bad;
        }
        p::metal_planar_pack_unregister_range(mis_wup, w_up.raw.size());

        p::metal_planar_pack_register(d_wup.ptr, w_up.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);

        p::metal_gr_prefill_i8_set_override(0);
        p::metal_gr_prefill_i8_v2_set_override(0);
        p::q4_gr_norm_half(d_r.as(), d_wn.as(), nullptr, d_mq.ptr, n_embd, hc, rows, eps, s, d_inv.as());
        ck(g::stream_synchronize(s));
        auto inv_host = d_inv.read(size_t(rows) * size_t(hc));

        std::vector<int> srows = {0, 1, 31, 64, rows / 2, rows - 2, rows - 1};
        std::vector<float> cpu_ref(srows.size() * size_t(n_embd));
        std::vector<double> lo_row(static_cast<size_t>(hc_lr));
        for (size_t ri = 0; ri < srows.size(); ++ri) {
            const int t = srows[ri];
            for (int k = 0; k < hc_lr; ++k) {
                const double v = double(lo_in_h[size_t(t) * size_t(hc_lr + hc) + size_t(k)]) * 0.25;
                lo_row[size_t(k)] = v * sig64(v);
            }
            for (int d = 0; d < n_embd; ++d) {
                double acc = 0.0;
                for (int c = 0; c < hc; ++c) {
                    const size_t x_off = (size_t(t) * 4u + size_t(c)) * size_t(n_embd) + size_t(d);
                    const double xn_v = double(r_h[x_off]) * double(inv_host[size_t(t) * 4u + size_t(c)]) *
                                        double(wn_h[size_t(c) * size_t(n_embd) + size_t(d)]);
                    const float* wu = w_up.fp32.data() + (size_t(c) * size_t(n_embd) + size_t(d)) * size_t(hc_lr);
                    double g_val = 0.0;
                    for (int k = 0; k < hc_lr; ++k) g_val += double(wu[k]) * lo_row[size_t(k)];
                    acc += xn_v * sig64(g_val);
                }
                cpu_ref[ri * size_t(n_embd) + size_t(d)] = float(0.25 * acc);
            }
        }

        const struct { int i8; int v2; const char* tag; float rel_lim; } modes[] = {
            {0, 0, "FP16",    2e-3f},
            {1, 0, "INT8_V1", 0.025f},
            {1, 1, "INT8_V2", 0.025f},
        };
        for (const auto& m : modes) {
            p::metal_gr_prefill_i8_set_override(m.i8);
            p::metal_gr_prefill_i8_v2_set_override(m.v2);
            ck(g::memset_async(d_mix.ptr, 0xFF, size_t(rows) * size_t(n_embd) * sizeof(float), s));
            const bool ran = p::metal_gr_mpp_up_gate_mean(
                true, d_lo_in.as(), d_lo_sc.ptr, d_inj.as(),
                d_wup.ptr, d_gate.ptr, d_mq.ptr, d_mix.as(),
                n_embd, hc, hc_lr, rows, s);
            ck(g::stream_synchronize(s));
            if (!ran) {
                std::printf("FAIL q8_k8 gr_mpp_up_gate_mean(%s) returned false\n", m.tag);
                ++bad;
                continue;
            }
            auto mix_got = d_mix.read(size_t(rows) * size_t(n_embd));
            std::vector<float> got_sub(srows.size() * size_t(n_embd));
            for (size_t ri = 0; ri < srows.size(); ++ri) {
                std::memcpy(got_sub.data() + ri * size_t(n_embd),
                            mix_got.data() + size_t(srows[ri]) * size_t(n_embd),
                            size_t(n_embd) * sizeof(float));
            }
            auto e = eval_err(got_sub, cpu_ref);
            const bool ok = e.finite && e.cos >= 0.999 && e.rel_err <= m.rel_lim;
            std::printf("%s q8_k8 gr_mpp_up_gate_mean (%s): cos=%.6f rel=%.3e max=%.3e\n",
                        ok ? "PASS" : "FAIL", m.tag, e.cos, e.rel_err, e.max_abs);
            if (!ok) ++bad;
        }
        p::metal_planar_pack_unregister_range(d_wup.ptr, w_up.raw.size());
    }

    p::metal_gr_prefill_i8_v2_set_override(-1);
    p::metal_gr_prefill_i8_set_override(-1);
    p::metal_prefill_a10_gr_set_override(-1);
    md::set_prefill_a10_for_test(-1);
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") bench = true;
    }

    g::metal::set_optimize(true);
    g::Stream s = nullptr;
    ck(g::stream_create(&s));

    const bool is_a10 = md::hw_topo().is_apple10;
    std::printf("poly_gr_mpp_i8_parity: gpu_cores=%d is_apple10=%d\n",
                md::hw_topo().gpu_cores, is_a10 ? 1 : 0);

    int bad = 0;
    bad += test_policy_and_zero_vram(s, is_a10);
    if (md::mm_backend() != md::MmBackend::Metal4Mpp) {
        std::printf("[SKIP] Metal 4 MPP backend unavailable (mm_backend=%s)\n", md::mm_backend_name());
        ck(g::stream_destroy(s));
        return bad ? 1 : 0;
    }
    bad += test_compile_all_pipelines();
    bad += test_norm_half_4s_parity(s, is_a10);
    bad += test_norm_half_4s_i8_and_xcache(s, is_a10);
    bad += test_step_a_b_parity(s);
    bad += test_up_gate_mean_mpp_parity(s, is_a10);
    bad += test_up_gate_mean_i8_parity(s, is_a10);
    bad += test_up_gate_mean_i8_v2_parity(s, is_a10);
    bad += test_q8_k8_parity(s, is_a10);

    if (bench && bad == 0) {
        run_bench(s, is_a10);
    }

    ck(g::stream_destroy(s));
    std::printf("\npoly_gr_mpp_i8_parity: %s (%d failures)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}
