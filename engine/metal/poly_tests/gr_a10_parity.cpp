// metal/poly_tests/gr_a10_parity.cpp - Unit parity, Split-K coherence stress, Metal ICB Graph
// capture/replay, and A/B micro-benchmark for Apple10 Metal 4 Gated Residual (gr_a10 v1 & v3, Q8_0).
//
// Runs on all Macs:
//  - On non-Apple10 (e.g. M4): verifies metal_gr_a10_enabled()/v3/v3_norm == false, 0 GPU bytes allocated,
//    live GPU parity for poly_a10_gr_norm_write_h_{a0,a1} AND poly_a10_moe_combine_gr_write_ss_{0,1} +
//    poly_a10_gr_apply_norm_h vs reference (q4_moe_combine_gr_write + norm_write_h_a0),
//    and compile-checks all v1 (fast_math=false) + v3 (fast_math=true) gr_a10.metal pipelines.
//  - On Apple10: runs disabled zero-VRAM check, v1 & v3 policy/override/geometry guards, live norm &
//    moe_combine_ss+apply_norm parity, full v1 parity/stress/ICB replay, full v3 parity
//    (down_v3_fast + up_v3a + V3_NORM=1 across rows=1..32, SK=1/4/8, fused+sep w_inj, apply=0/1,
//    out_xh, use_cached_part_ss=0/1, 0xFF poison), v3 Split-K stress (m16 & m32),
//    v3 & moe_combine_ss->gr_v3 ICB Graph capture & 3x bitwise-identical replay, and --bench A/B.
#include "test_utils.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/gr_a10.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/launch.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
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
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace k = strata::kernels;
namespace q = strata::quant;

namespace {

struct PipelineCheck {
    const char* name;
    bool fast_math;
};

constexpr PipelineCheck kAllPipelines[] = {
    {"poly_a10_gr_norm_write_h_a0", false},
    {"poly_a10_gr_norm_write_h_a1", false},
    {"poly_a10_gr_down_q8_0", false},
    {"poly_a10_gr_up_q8_0", false},
    {"poly_a10_gr_down_v3_fast_q8_0_m16", true},
    {"poly_a10_gr_down_v3_fast_q8_0_m32", true},
    {"poly_a10_gr_up_v3a_q8_0", true},
    {"poly_a10_moe_combine_gr_write_ss_0", true},
    {"poly_a10_moe_combine_gr_write_ss_1", true},
    {"poly_a10_gr_apply_norm_h", true},
    {"poly_a10_gr_inj_v5_q8_0", true},
    {"poly_a10_gr_inj_v5_q8_k8", true},
    {"poly_a10_gr_down_v5_q8_0_m16", true},
    {"poly_a10_gr_down_v5_q8_0_m32", true},
    {"poly_a10_gr_down_v5_q8_k8_m16", true},
    {"poly_a10_gr_down_v5_q8_k8_m32", true},
    {"poly_a10_gr_up_v5_q8_0", true},
    {"poly_a10_gr_up_v5_q8_k8", true},
    {"poly_a10_gr_inj_v5_q8_0_r4", true},
    {"poly_a10_gr_inj_v5_q8_k8_r4", true},
    {"poly_a10_gr_down_v5_q8_0_gz2", true},
    {"poly_a10_gr_down_v5_q8_k8_gz2", true},
    {"poly_a10_gr_up_v5_q8_0_gz2", true},
    {"poly_a10_gr_up_v5_q8_k8_gz2", true},
    {"poly_a10_gr_down_inj_simt_k8_ksg4_r1", true},
    {"poly_a10_gr_down_inj_simt_k8_ksg4_r2", true},
    {"poly_a10_gr_down_inj_simt_k8_ksg4_r3", true},
    {"poly_a10_gr_down_inj_simt_k8_ksg4_r4", true},
    {"poly_a10_gr_down_inj_simt_k8_ksg4_r5", true},
    {"poly_a10_gr_down_inj_simt_k8_ksg4_r6", true},
    {"poly_a10_gr_down_inj_simt_k8_ksg8_r7", true},
    {"poly_a10_gr_down_inj_simt_k8_ksg8_r8", true},
    {"poly_a10_gr_down_inj_simt_k8_ksg4_m8", true},
    {"poly_a10_gr_down_inj_simt_k8_ksg2_m4", true},
    {"poly_a10_gr_up_simt_k8_r1", true},
    {"poly_a10_gr_up_simt_k8_r2", true},
    {"poly_a10_gr_up_simt_k8_r3", true},
    {"poly_a10_gr_up_simt_k8_r4", true},
    {"poly_a10_gr_up_simt_k8_r5", true},
    {"poly_a10_gr_up_simt_k8_r6", true},
    {"poly_a10_gr_up_simt_k8_r7", true},
    {"poly_a10_gr_up_simt_k8_r8", true},
};

struct ScopedPlanarPackReg {
    const void* ptr = nullptr;
    size_t bytes = 0;
    ScopedPlanarPackReg() = default;
    ScopedPlanarPackReg(const void* p_dev, size_t b, p::PlanarPackFormat fmt, int64_t n_in, int64_t n_out) {
        attach(p_dev, b, fmt, n_in, n_out);
    }
    void attach(const void* p_dev, size_t b, p::PlanarPackFormat fmt, int64_t n_in, int64_t n_out) {
        release();
        if (p_dev && b) {
            p::metal_planar_pack_register(p_dev, b, fmt, n_in, n_out);
            ptr = p_dev;
            bytes = b;
        }
    }
    void release() {
        if (ptr && bytes) {
            p::metal_planar_pack_unregister_range(ptr, bytes);
            ptr = nullptr;
            bytes = 0;
        }
    }
    ~ScopedPlanarPackReg() { release(); }
    ScopedPlanarPackReg(const ScopedPlanarPackReg&) = delete;
    ScopedPlanarPackReg& operator=(const ScopedPlanarPackReg&) = delete;
};

inline double sig64(double x) { return 1.0 / (1.0 + std::exp(-x)); }

struct L2Err {
    float max_abs = 0.0f;
    float rel_err = 0.0f;
    bool finite = true;
};

L2Err eval_l2_err(const std::vector<float>& got, const std::vector<float>& ref) {
    L2Err r;
    double sq_diff = 0.0, sq_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            r.finite = false;
            r.max_abs = std::numeric_limits<float>::infinity();
            r.rel_err = std::numeric_limits<float>::infinity();
            return r;
        }
        const double d = double(got[i]) - double(ref[i]);
        sq_diff += d * d;
        sq_ref += double(ref[i]) * double(ref[i]);
        r.max_abs = std::max(r.max_abs, std::fabs(float(d)));
    }
    r.rel_err = float(std::sqrt(sq_diff) / (1e-12 + std::sqrt(sq_ref)));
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

WeightQ8 make_q8_weight(int n_in, int n_out, std::mt19937& rng, float scale = 0.08f) {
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

void run_fp64_gr_ref(const std::vector<float>& r0, const std::vector<float>& bo, const std::vector<float>& prev_inj,
                     const std::vector<float>& wnorm, const std::vector<float>& w_down, const std::vector<float>& w_inj,
                     const std::vector<float>& w_up, bool apply, bool has_inject, bool separate_inj,
                     int n_embd, int hc, int hc_lr, int rows, float eps,
                     std::vector<float>& r_ref, std::vector<float>& inj_ref, std::vector<float>& mix_ref) {
    const int hc_dim = hc * n_embd;
    r_ref = r0;
    inj_ref.assign(size_t(rows) * size_t(hc), 0.0f);
    mix_ref.assign(size_t(rows) * size_t(n_embd), 0.0f);

    std::vector<double> xn(static_cast<size_t>(hc_dim));
    std::vector<double> lo(static_cast<size_t>(hc_lr));

    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < hc; ++c) {
            const double gw = apply ? (2.0 * sig64(double(prev_inj[size_t(t) * size_t(hc) + size_t(c)]) / double(hc))) : 0.0;
            const size_t off = (size_t(t) * size_t(hc) + size_t(c)) * size_t(n_embd);
            double ss = 0.0;
            for (int d = 0; d < n_embd; ++d) {
                double rv = double(r0[off + size_t(d)]);
                if (apply) {
                    rv = std::fma(double(bo[size_t(t) * size_t(n_embd) + size_t(d)]), gw, rv);
                    r_ref[off + size_t(d)] = float(rv);
                }
                ss += rv * rv;
            }
            const double rs = 1.0 / std::sqrt(ss / double(n_embd) + double(eps));
            for (int d = 0; d < n_embd; ++d) {
                const double rv = apply ? double(r_ref[off + size_t(d)]) : double(r0[off + size_t(d)]);
                xn[size_t(c) * size_t(n_embd) + size_t(d)] = rv * rs * double(wnorm[size_t(c) * size_t(n_embd) + size_t(d)]);
            }
        }

        for (int r = 0; r < hc_lr; ++r) {
            double dot = 0.0;
            const float* wr = w_down.data() + size_t(r) * size_t(hc_dim);
            for (int i = 0; i < hc_dim; ++i) dot += double(wr[i]) * xn[size_t(i)];
            const double v = dot / double(hc);
            lo[size_t(r)] = v * sig64(v);
        }

        if (has_inject) {
            for (int j = 0; j < hc; ++j) {
                double dot = 0.0;
                const float* wr = separate_inj
                                      ? (w_inj.data() + size_t(j) * size_t(hc_dim))
                                      : (w_down.data() + size_t(hc_lr + j) * size_t(hc_dim));
                for (int i = 0; i < hc_dim; ++i) dot += double(wr[i]) * xn[size_t(i)];
                inj_ref[size_t(t) * size_t(hc) + size_t(j)] = float(dot);
            }
        }

        for (int d = 0; d < n_embd; ++d) {
            double acc = 0.0;
            for (int c = 0; c < hc; ++c) {
                const float* wu = w_up.data() + (size_t(c) * size_t(n_embd) + size_t(d)) * size_t(hc_lr);
                double g_val = 0.0;
                for (int r = 0; r < hc_lr; ++r) g_val += double(wu[r]) * lo[size_t(r)];
                acc += xn[size_t(c) * size_t(n_embd) + size_t(d)] * sig64(g_val);
            }
            mix_ref[size_t(t) * size_t(n_embd) + size_t(d)] = float(acc / double(hc));
        }
    }
}

int check_compile_all_pipelines() {
    const auto& simt_src = md::gr_a10_simt_source();
    const auto& src = md::gr_a10_source();
    auto is_simt_kernel = [](const char* fn) {
        return std::strncmp(fn, "poly_a10_gr_norm_write_h_", 25) == 0 ||
               std::strncmp(fn, "poly_a10_moe_combine_gr_write_ss_", 33) == 0 ||
               std::strcmp(fn, "poly_a10_gr_apply_norm_h") == 0 ||
               std::strncmp(fn, "poly_a10_gr_inj_v5_", 19) == 0 ||
               std::strncmp(fn, "poly_a10_gr_down_inj_simt_k8_", 29) == 0 ||
               std::strncmp(fn, "poly_a10_gr_up_simt_k8_", 23) == 0;
    };
    int bad = 0;
    for (const auto& pc : kAllPipelines) {
        std::string err;
        const bool simt = is_simt_kernel(pc.name);
        const char* lib = simt ? "poly_gr_a10_simt" : "poly_gr_a10";
        const std::string& use_src = simt ? simt_src : src;
        if (!g::metal::pipeline(lib, use_src.c_str(), pc.name, err, pc.fast_math)) {
            std::printf("FAIL compile %s (%s, fast_math=%d): %s\n", pc.name, lib, int(pc.fast_math), err.c_str());
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS compile-check: %zu/%zu gr_a10.metal pipelines compiled (poly_gr_a10_simt + poly_gr_a10 MPP)\n",
                    std::size(kAllPipelines), std::size(kAllPipelines));
    }
    return bad;
}

// Live GPU parity for pure-SIMT poly_a10_gr_inj_v5_{q8_0,q8_k8} (runs on both M4 & Apple10).
int test_inj_v5_parity(g::Stream s) {
    int bad = 0;
    int checks = 0;
    const int hc = 4;
    std::mt19937 rng(654321u);

    for (int hc_dim : {256, 1024, 8192}) {
        const int hc_lr = 256;
        // Test merged w_down_inject (offset hc_lr * row_bytes) AND separate w_inj.
        auto wd = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
        const size_t rb = q::row_bytes(8, hc_dim);
        const size_t merged_off = size_t(hc_lr) * rb;

        Buffer d_wd_raw(wd.raw.size()), d_wd_k8(wd.raw.size());
        d_wd_raw.put(wd.raw.data(), wd.raw.size());
        d_wd_k8.put(wd.raw.data(), wd.raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_wd_k8.ptr, hc_dim, hc_lr + hc, s);
        ck(g::stream_synchronize(s));

        const void* w_inj_raw = static_cast<const uint8_t*>(d_wd_raw.ptr) + merged_off;
        const void* w_inj_k8 = static_cast<const uint8_t*>(d_wd_k8.ptr) + merged_off;

        for (int rows : {1, 4, 5, 8, 12, 16, 24, 31, 32}) {
            if (hc_dim == 256 && rows != 1 && rows != 16 && rows != 31) continue;
            auto xn_f = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.0f);
            std::vector<uint16_t> xn_u16(xn_f.size());
            std::vector<float> xn_q(xn_f.size());
            for (size_t i = 0; i < xn_f.size(); ++i) {
                xn_u16[i] = ggml_fp32_to_fp16(xn_f[i]);
                xn_q[i] = ggml_fp16_to_fp32(xn_u16[i]);
            }
            Buffer d_xnh(xn_u16.size() * sizeof(uint16_t));
            d_xnh.put(xn_u16.data(), xn_u16.size() * sizeof(uint16_t));

            std::vector<float> ref(size_t(rows) * size_t(hc), 0.0f);
            for (int r = 0; r < rows; ++r) {
                for (int j = 0; j < hc; ++j) {
                    double acc = 0.0;
                    const float* wr = wd.fp32.data() + size_t(hc_lr + j) * size_t(hc_dim);
                    const float* xr = xn_q.data() + size_t(r) * size_t(hc_dim);
                    for (int k_i = 0; k_i < hc_dim; ++k_i) acc += double(wr[k_i]) * double(xr[k_i]);
                    ref[size_t(r) * size_t(hc) + size_t(j)] = float(acc);
                }
            }

            Buffer d_out_raw(ref.size() * sizeof(float));
            Buffer d_out_k8(ref.size() * sizeof(float));
            ck(g::memset_async(d_out_raw.ptr, 0xFF, ref.size() * sizeof(float), s));
            ck(g::memset_async(d_out_k8.ptr, 0xFF, ref.size() * sizeof(float), s));

            md::gr_a10_inj_v5_raw(false, w_inj_raw, d_xnh.ptr, d_out_raw.as(), hc_dim, hc, rows, s);
            md::gr_a10_inj_v5_raw(true, w_inj_k8, d_xnh.ptr, d_out_k8.as(), hc_dim, hc, rows, s);
            ck(g::stream_synchronize(s));

            auto got_raw = d_out_raw.read(ref.size());
            auto got_k8 = d_out_k8.read(ref.size());
            auto e_raw = eval_l2_err(got_raw, ref);
            auto e_k8 = eval_l2_err(got_k8, ref);
            auto e_diff = eval_l2_err(got_k8, got_raw);
            if (!e_raw.finite || e_raw.max_abs > 1e-4f || !e_k8.finite || e_k8.max_abs > 1e-4f ||
                !e_diff.finite || e_diff.max_abs > 1e-6f) {
                std::printf("FAIL inj_v5 hc_dim=%d rows=%d: raw_max=%g k8_max=%g k8_vs_raw=%g\n",
                            hc_dim, rows, e_raw.max_abs, e_k8.max_abs, e_diff.max_abs);
                ++bad;
            }
            if (rows > 16) {
                ck(g::memset_async(d_out_raw.ptr, 0xFF, ref.size() * sizeof(float), s));
                ck(g::memset_async(d_out_k8.ptr, 0xFF, ref.size() * sizeof(float), s));
                md::gr_a10_inj_v5_raw(false, w_inj_raw, d_xnh.ptr, d_out_raw.as(), hc_dim, hc, rows, s, /*use_r4=*/true);
                md::gr_a10_inj_v5_raw(true, w_inj_k8, d_xnh.ptr, d_out_k8.as(), hc_dim, hc, rows, s, /*use_r4=*/true);
                ck(g::stream_synchronize(s));
                auto r4_raw = d_out_raw.read(ref.size());
                auto r4_k8 = d_out_k8.read(ref.size());
                auto e4_raw = eval_l2_err(r4_raw, ref);
                auto e4_k8 = eval_l2_err(r4_k8, ref);
                auto e4_diff = eval_l2_err(r4_k8, r4_raw);
                if (!e4_raw.finite || e4_raw.max_abs > 1e-4f || !e4_k8.finite || e4_k8.max_abs > 1e-4f ||
                    !e4_diff.finite || e4_diff.max_abs > 1e-6f) {
                    std::printf("FAIL inj_v5_r4 hc_dim=%d rows=%d: raw_max=%g k8_max=%g k8_vs_raw=%g\n",
                                hc_dim, rows, e4_raw.max_abs, e4_k8.max_abs, e4_diff.max_abs);
                    ++bad;
                }
            }
            ++checks;
        }
    }
    if (bad == 0) {
        std::printf("PASS poly_a10_gr_inj_v5_{q8_0,q8_k8}[_r4] live parity (%d cases, hc_dim=256/1024/8192, rows=1..32)\n",
                    checks);
    }
    return bad;
}

// Verify q4_gr_fused_read, q4_gr_down_silu_quant, and q4_gr_up_gate_mean_quant safely reject TileQ8_0_K8.
int test_q4_gr_q8_k8_safe_reject(g::Stream s) {
    int bad = 0;
    constexpr int n_embd = 256;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr int rows = 4;

    const size_t down_b = size_t(hc_lr + hc) * q::row_bytes(8, hc_dim);
    const size_t inj_b = size_t(hc) * q::row_bytes(8, hc_dim);
    const size_t up_b = size_t(hc_dim) * q::row_bytes(8, hc_lr);
    Buffer d_wd(down_b), d_wi(inj_b), d_wu(up_b);
    Buffer d_r(size_t(rows) * size_t(hc_dim) * sizeof(float));
    Buffer d_wn(size_t(hc_dim) * sizeof(float));
    Buffer d_mix(size_t(rows) * size_t(n_embd) * sizeof(float));
    Buffer d_inj(size_t(rows) * size_t(hc) * sizeof(float));
    Buffer d_lo(size_t(rows) * size_t(hc_lr) * sizeof(float));
    Buffer d_xnq(size_t(rows) * k::native_q8_1_bytes(hc_dim));
    const auto fsc = p::q4_gr_fused_scratch_size(n_embd, hc, hc_lr, rows);
    Buffer d_part(fsc.part_floats * sizeof(float)), d_ssg(fsc.ssg_floats * sizeof(float));

    {
        ScopedPlanarPackReg reg_d(d_wd.ptr, down_b, p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
        if (p::q4_gr_fused_read(8, d_wd.ptr, 0, nullptr, true, 8, d_wu.ptr,
                                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), nullptr, d_inj.as(),
                                d_part.as(), d_ssg.as(), n_embd, hc, hc_lr, rows, 1e-6f, s)) {
            std::printf("FAIL safe_reject: q4_gr_fused_read accepted Q8_0_K8 w_down\n");
            ++bad;
        }
        if (p::q4_gr_down_silu_quant(8, d_wd.ptr, d_xnq.ptr, nullptr, d_lo.as(), nullptr, d_inj.as(), nullptr,
                                     hc_dim, hc_lr, hc, true, rows, s)) {
            std::printf("FAIL safe_reject: q4_gr_down_silu_quant accepted Q8_0_K8 w\n");
            ++bad;
        }
    }
    {
        ScopedPlanarPackReg reg_u(d_wu.ptr, up_b, p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);
        if (p::q4_gr_fused_read(8, d_wd.ptr, 0, nullptr, true, 8, d_wu.ptr,
                                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), nullptr, d_inj.as(),
                                d_part.as(), d_ssg.as(), n_embd, hc, hc_lr, rows, 1e-6f, s)) {
            std::printf("FAIL safe_reject: q4_gr_fused_read accepted Q8_0_K8 w_up\n");
            ++bad;
        }
        if (p::q4_gr_up_gate_mean_quant(8, d_wu.ptr, nullptr, d_lo.as(), d_r.as(), d_mix.as(), nullptr, nullptr,
                                        n_embd, hc, hc_lr, rows, s)) {
            std::printf("FAIL safe_reject: q4_gr_up_gate_mean_quant accepted Q8_0_K8 w_up\n");
            ++bad;
        }
    }
    {
        ScopedPlanarPackReg reg_i(d_wi.ptr, inj_b, p::PlanarPackFormat::Q8_0_K8, hc_dim, hc);
        if (p::q4_gr_fused_read(8, d_wd.ptr, 8, d_wi.ptr, true, 8, d_wu.ptr,
                                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), nullptr, d_inj.as(),
                                d_part.as(), d_ssg.as(), n_embd, hc, hc_lr, rows, 1e-6f, s)) {
            std::printf("FAIL safe_reject: q4_gr_fused_read accepted Q8_0_K8 w_inj\n");
            ++bad;
        }
    }

    if (bad == 0) {
        std::printf("PASS q4_gr_{fused_read,down_silu_quant,up_gate_mean_quant} safe TileQ8_0_K8 fallback rejection\n");
    }
    return bad;
}

// Live GPU parity for pure-Metal poly_a10_moe_combine_gr_write_ss_{0,1} + poly_a10_gr_apply_norm_h
// vs reference (q4_moe_combine_gr_write + poly_a10_gr_norm_write_h_a0). Runs on both M4 & Apple10.
int test_moe_combine_ss_and_apply_norm_parity(g::Stream s) {
    int bad = 0;
    int checks = 0;
    const float eps = 1e-6f;
    const int hc = 4;
    std::mt19937 rng(54321u);

    for (int n_embd : {2048, 4096}) {
        const int hc_dim = hc * n_embd;
        const int n_tiles = n_embd / 128;
        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;
        Buffer d_wn(wn);

        for (int n_used : {4, 8}) {
            for (int rows : {1, 4, 8, 12, 16, 24, 32}) {
                // Keep runtime crisp on 4096 while still testing full matrix on 2048 + key shapes on 4096
                if (n_embd == 4096 && n_used == 4 && rows != 1 && rows != 16 && rows != 32) continue;

                auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.2f);
                auto sh_fo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.7f);
                auto sg = rand_vec(size_t(rows), rng, 1.5f);
                auto moe_d = rand_vec(size_t(rows) * size_t(n_used) * size_t(n_embd), rng, 0.5f);
                auto moe_w = rand_vec(size_t(rows) * size_t(n_used), rng, 0.4f);
                auto pinj = rand_vec(size_t(rows) * size_t(hc), rng, 1.5f);

                Buffer d_sh(sh_fo), d_sg(sg), d_md(moe_d), d_mw(moe_w), d_pinj(pinj);
                const size_t xnh_bytes = size_t(rows) * size_t(hc_dim) * sizeof(uint16_t);
                const size_t ss_bytes = size_t(rows) * size_t(hc) * size_t(n_tiles) * sizeof(float);
                Buffer d_xnh_ref(xnh_bytes), d_xnh_got(xnh_bytes), d_pss(ss_bytes);

                for (bool with_tap : {false, true}) {
                    const int64_t tap_stride = (rows % 2 == 0) ? (n_embd + 64) : n_embd;
                    const size_t tap_elems = size_t(rows) * size_t(tap_stride);
                    Buffer d_tap_ref(tap_elems * sizeof(float)), d_tap_got(tap_elems * sizeof(float));
                    ck(g::memset_async(d_tap_ref.ptr, 0, tap_elems * sizeof(float), s));
                    ck(g::memset_async(d_tap_got.ptr, 0xFF, tap_elems * sizeof(float), s));
                    // Zero the stride padding gaps in got so we only compare active columns
                    if (with_tap && tap_stride > n_embd) {
                        ck(g::memset_async(d_tap_got.ptr, 0, tap_elems * sizeof(float), s));
                    }
                    ck(g::memset_async(d_pss.ptr, 0xFF, ss_bytes, s));
                    ck(g::memset_async(d_xnh_ref.ptr, 0xFF, xnh_bytes, s));
                    ck(g::memset_async(d_xnh_got.ptr, 0xFF, xnh_bytes, s));

                    // Reference path: q4_moe_combine_gr_write + poly_a10_gr_norm_write_h_a0
                    Buffer d_r_ref(r0);
                    p::q4_moe_combine_gr_write(
                        d_r_ref.as(), d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(),
                        nullptr, nullptr, d_pinj.as(),
                        with_tap ? d_tap_ref.as() : nullptr,
                        with_tap ? tap_stride : 0,
                        n_embd, n_used, hc, rows, s);
                    md::gr_a10_norm_write_h_raw(
                        d_r_ref.as(), nullptr, nullptr, d_wn.as(), d_xnh_ref.ptr, n_embd, rows, eps, s);

                    // New v3 path: poly_a10_moe_combine_gr_write_ss + poly_a10_gr_apply_norm_h
                    Buffer d_r_got(r0);
                    md::gr_a10_moe_combine_gr_write_ss_raw(
                        d_r_got.as(), d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(), d_pinj.as(),
                        with_tap ? d_tap_got.as() : nullptr,
                        with_tap ? tap_stride : 0,
                        d_pss.as(), n_embd, n_used, rows, s);
                    md::gr_a10_apply_norm_h_raw(
                        d_r_got.as(), d_wn.as(), d_pss.as(), d_xnh_got.ptr, n_embd, rows, eps, s);
                    ck(g::stream_synchronize(s));

                    auto r_ref_v = d_r_ref.read(r0.size());
                    auto r_got_v = d_r_got.read(r0.size());
                    auto er = eval_l2_err(r_got_v, r_ref_v);
                    if (!er.finite || er.max_abs > 1e-4f || er.rel_err > 1e-5f) {
                        std::printf("FAIL moe_combine_ss r_io ne=%d nu=%d r=%d tap=%d: finite=%d max_abs=%g rel=%.3e\n",
                                    n_embd, n_used, rows, int(with_tap), int(er.finite), er.max_abs, er.rel_err);
                        ++bad;
                    }
                    if (with_tap) {
                        auto tap_ref_v = d_tap_ref.read(tap_elems);
                        auto tap_got_v = d_tap_got.read(tap_elems);
                        auto et = eval_l2_err(tap_got_v, tap_ref_v);
                        if (!et.finite || et.max_abs > 1e-4f || et.rel_err > 1e-5f) {
                            std::printf("FAIL moe_combine_ss tap ne=%d nu=%d r=%d: finite=%d max_abs=%g rel=%.3e\n",
                                        n_embd, n_used, rows, int(et.finite), et.max_abs, et.rel_err);
                            ++bad;
                        }
                    }

                    auto xh_ref_u16 = d_xnh_ref.read<uint16_t>(r0.size());
                    auto xh_got_u16 = d_xnh_got.read<uint16_t>(r0.size());
                    std::vector<float> xh_ref_f(r0.size()), xh_got_f(r0.size());
                    for (size_t i = 0; i < r0.size(); ++i) {
                        xh_ref_f[i] = ggml_fp16_to_fp32(xh_ref_u16[i]);
                        xh_got_f[i] = ggml_fp16_to_fp32(xh_got_u16[i]);
                    }
                    auto ex = eval_l2_err(xh_got_f, xh_ref_f);
                    if (!ex.finite || ex.rel_err > 1e-3f) {
                        std::printf("FAIL apply_norm_h xn_h ne=%d nu=%d r=%d tap=%d: finite=%d max_abs=%g rel=%.3e\n",
                                    n_embd, n_used, rows, int(with_tap), int(ex.finite), ex.max_abs, ex.rel_err);
                        ++bad;
                    }
                    ++checks;
                }
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS poly_a10_moe_combine_gr_write_ss + poly_a10_gr_apply_norm_h parity "
                    "(%d cases, ne=2048/4096, nu=4/8, rows=1..32, tap=0/1)\n", checks);
    }
    return bad;
}

int test_norm_write_h_parity(g::Stream s) {
    int bad = 0;
    int checks = 0;
    const float eps = 1e-6f;
    std::mt19937 rng(12345u);

    for (int n_embd : {2048, 4096, 4352}) {
        const int hc = 4;
        const int hc_dim = hc * n_embd;
        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;
        Buffer d_wn(wn);

        for (int rows : {4, 8, 15, 16}) {
            if (n_embd == 4352 && rows != 4) continue;  // verify fallback loop once
            auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.5f);
            auto bo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.7f);
            auto pinj = rand_vec(size_t(rows) * size_t(hc), rng, 1.5f);

            Buffer d_bo(bo);
            Buffer d_pinj(pinj);
            Buffer d_xnh(size_t(rows) * size_t(hc_dim) * sizeof(uint16_t));

            for (bool apply : {false, true}) {
                std::vector<float> r_ref = r0;
                std::vector<float> xn_ref(size_t(rows) * size_t(hc_dim));
                for (int t = 0; t < rows; ++t) {
                    for (int c = 0; c < hc; ++c) {
                        const double gw = apply ? (2.0 * sig64(double(pinj[size_t(t) * 4 + size_t(c)]) * 0.25)) : 0.0;
                        const size_t off = (size_t(t) * 4 + size_t(c)) * size_t(n_embd);
                        double ss = 0.0;
                        for (int d = 0; d < n_embd; ++d) {
                            double rv = double(r0[off + size_t(d)]);
                            if (apply) {
                                rv = std::fma(double(bo[size_t(t) * size_t(n_embd) + size_t(d)]), gw, rv);
                                r_ref[off + size_t(d)] = float(rv);
                            }
                            ss += rv * rv;
                        }
                        const double rs = 1.0 / std::sqrt(ss / double(n_embd) + double(eps));
                        for (int d = 0; d < n_embd; ++d) {
                            const double rv = apply ? double(r_ref[off + size_t(d)]) : double(r0[off + size_t(d)]);
                            const float v = float(rv * rs * double(wn[size_t(c) * size_t(n_embd) + size_t(d)]));
                            xn_ref[off + size_t(d)] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::clamp(v, -65504.0f, 65504.0f)));
                        }
                    }
                }

                Buffer d_r(r0);
                ck(g::memset_async(d_xnh.ptr, 0xFF, size_t(rows) * size_t(hc_dim) * sizeof(uint16_t), s));
                md::gr_a10_norm_write_h_raw(d_r.as(), apply ? d_bo.as() : nullptr,
                                            apply ? d_pinj.as() : nullptr, d_wn.as(), d_xnh.ptr,
                                            n_embd, rows, eps, s);
                ck(g::stream_synchronize(s));

                auto got_r = d_r.read(r_ref.size());
                auto got_xnh_u16 = d_xnh.read<uint16_t>(xn_ref.size());
                std::vector<float> got_xn(xn_ref.size());
                for (size_t i = 0; i < xn_ref.size(); ++i) got_xn[i] = ggml_fp16_to_fp32(got_xnh_u16[i]);

                if (!apply) {
                    if (std::memcmp(got_r.data(), r0.data(), r0.size() * sizeof(float)) != 0) {
                        std::printf("FAIL norm_write_h_a0 ne=%d r=%d: r_io modified\n", n_embd, rows);
                        ++bad;
                    }
                } else {
                    auto er = eval_l2_err(got_r, r_ref);
                    if (!er.finite || er.max_abs > 1e-5f) {
                        std::printf("FAIL norm_write_h_a1 ne=%d r=%d r_io: finite=%d max_abs=%g\n",
                                    n_embd, rows, int(er.finite), er.max_abs);
                        ++bad;
                    }
                }
                auto ex = eval_l2_err(got_xn, xn_ref);
                if (!ex.finite || ex.rel_err > 1e-3f) {
                    std::printf("FAIL norm_write_h_a%d ne=%d r=%d xn_h: finite=%d max_abs=%g rel_err=%.3e\n",
                                int(apply), n_embd, rows, int(ex.finite), ex.max_abs, ex.rel_err);
                    ++bad;
                }
                ++checks;
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS poly_a10_gr_norm_write_h_{a0,a1} parity (%d cases, n_embd=2048/4096/4352, rows=4..16)\n", checks);
    }
    return bad;
}

int test_apple10_policy(g::Stream s) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    // Must allocate 0 scratch bytes when disabled (before enabling override).
    p::metal_dense_a10_set_override(0);
    p::metal_gr_a10_set_override(-1);
    p::metal_gr_a10_v3_set_override(-1);
    p::metal_gr_a10_v3_norm_set_override(-1);
    expect(!p::metal_gr_a10_enabled(), "dense_a10 override(0) must disable gr_a10");
    expect(!p::metal_gr_a10_v3_enabled(), "dense_a10 override(0) must disable gr_a10_v3");
    expect(!p::metal_gr_a10_v3_norm_enabled(), "dense_a10 override(0) must disable gr_a10_v3_norm");
    expect(!p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 2048, 4, 256, 8), "fits must be false when disabled");
    p::warm_gr_a10_pipelines();
    expect(md::gr_a10_scratch_allocated_bytes() == 0, "disabled warm_gr_a10_pipelines must allocate 0 bytes");

    // Independent STRATA_METAL_GR_A10=0 ablation: disables gr_a10/v3/v3_norm with 0 scratch while dense_a10 stays enabled.
    p::metal_dense_a10_set_override(1);
    p::metal_gr_a10_set_override(0);
    expect(p::metal_dense_a10_enabled(), "dense_a10 must stay enabled when gr_a10 is disabled");
    expect(!p::metal_gr_a10_enabled(), "STRATA_METAL_GR_A10=0 override must disable gr_a10");
    expect(!p::metal_gr_a10_v3_enabled(), "STRATA_METAL_GR_A10=0 override must disable gr_a10_v3");
    expect(!p::metal_gr_a10_v3_norm_enabled(), "STRATA_METAL_GR_A10=0 override must disable gr_a10_v3_norm");
    expect(!p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 2048, 4, 256, 8), "fits must be false when gr_a10=0");
    p::warm_gr_a10_pipelines();
    expect(md::gr_a10_scratch_allocated_bytes() == 0, "gr_a10=0 warm_gr_a10_pipelines must allocate 0 bytes");

    // Independent v3 & v3_norm switches
    p::metal_gr_a10_set_override(1);
    p::metal_gr_a10_v3_set_override(0);
    expect(p::metal_gr_a10_enabled(), "override(1) must enable gr_a10 on Apple10");
    expect(!p::metal_gr_a10_v3_enabled(), "GR_A10_V3=0 must disable v3");
    expect(!p::metal_gr_a10_v3_norm_enabled(), "GR_A10_V3=0 must disable v3_norm");
    g::metal::set_optimize(false);
    expect(!p::metal_gr_a10_enabled(), "optimize=false must disable gr_a10");
    expect(!p::metal_gr_a10_v3_enabled(), "optimize=false must disable gr_a10_v3");
    g::metal::set_optimize(true);
    expect(p::metal_gr_a10_enabled(), "optimize=true must re-enable gr_a10");

    // v1 valid & rejected shapes (GR_A10_V3=0)
    expect(p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 2048, 4, 256, 4), "v1 ne=2048 r=4 must fit");
    expect(p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 2048, 4, 256, 16), "v1 ne=2048 r=16 must fit");
    expect(p::metal_gr_a10_fits(8, 0, nullptr, false, 8, 4096, 4, 256, 15), "v1 ne=4096 r=15 no_inj must fit");
    expect(p::metal_gr_a10_fits(8, 8, reinterpret_cast<const void*>(0x100), true, 8, 384, 4, 256, 8),
           "v1 sep Q8_0 inj ne=384 must fit");
    expect(!p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 2048, 4, 256, 3), "v1 rows=3 must be rejected");
    expect(!p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 2048, 4, 256, 17), "v1 rows=17 must be rejected");
    expect(!p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 2048, 2, 256, 8), "hc=2 must be rejected");
    expect(!p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 2048, 4, 320, 8), "hc_lr=320 must be rejected");
    expect(!p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 4128, 4, 256, 8), "n_embd=4128 must be rejected");
    expect(!p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 2064, 4, 256, 8), "n_embd%32!=0 must be rejected");
    expect(!p::metal_gr_a10_fits(12, 0, nullptr, true, 8, 2048, 4, 256, 8), "down Q4_K must be rejected");
    expect(!p::metal_gr_a10_fits(8, 0, nullptr, true, 14, 2048, 4, 256, 8), "up Q6_K must be rejected");
    expect(!p::metal_gr_a10_fits(8, 12, reinterpret_cast<const void*>(0x100), true, 8, 2048, 4, 256, 8),
           "sep Q4_K inj must be rejected");

    // v3 valid & rejected shapes + V3_NORM switch
    p::metal_gr_a10_v3_set_override(1);
    p::metal_gr_a10_v3_norm_set_override(1);
    expect(p::metal_gr_a10_v3_enabled(), "GR_A10_V3=1 must enable v3");
    expect(p::metal_gr_a10_v3_norm_enabled(), "GR_A10_V3_NORM=1 must enable v3_norm");
    p::metal_gr_a10_v3_norm_set_override(0);
    expect(!p::metal_gr_a10_v3_norm_enabled(), "GR_A10_V3_NORM=0 must disable v3_norm");
    p::metal_gr_a10_v3_norm_set_override(1);

    expect(p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 2048, 4, 256, 1), "v3 ne=2048 r=1 must fit");
    expect(p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 2048, 4, 256, 32), "v3 ne=2048 r=32 must fit");
    expect(p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 2048, 4, 32, 24), "v3 hc_lr=32 w/ inj r=24 must fit");
    expect(!p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 2048, 4, 256, 0), "v3 rows=0 must be rejected");
    expect(!p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 2048, 4, 256, 33), "v3 rows=33 must be rejected");

    // Partial apply & aliasing guards
    Buffer dummy(4096);
    void* xh_out = reinterpret_cast<void*>(0x1);
    expect(!p::metal_gr_a10_read(8, dummy.ptr, 0, nullptr, true, 8, dummy.ptr,
                                 dummy.as(), dummy.as(), nullptr, dummy.as(), dummy.as(), dummy.as(), &xh_out,
                                 256, 4, 256, 4, 1e-6f, s) && xh_out == nullptr,
           "partial apply (bo!=null, pinj==null) must fail and clear out_xh_ptr");

    // v5 policy checks (default OFF unless STRATA_METAL_GR_A10_V5=1; V5_SK defaults to 8, overrides 4/8)
    p::metal_gr_a10_set_v5_override(-1);
    p::metal_gr_a10_set_v5_sk_override(-1);
    const int env_v5 = md::parse_optional_bool_env("STRATA_METAL_GR_A10_V5");
    expect(p::gr_a10_v5_enabled() == (env_v5 > 0), "gr_a10_v5_enabled() default must follow STRATA_METAL_GR_A10_V5 (default 0)");
    p::metal_gr_a10_set_v5_override(0);
    expect(!p::gr_a10_v5_enabled(), "v5 override(0) must disable v5");
    p::metal_gr_a10_set_v5_override(1);
    expect(p::gr_a10_v5_enabled(), "v5 override(1) must enable v5 on Apple10");
    p::metal_gr_a10_set_v5_sk_override(4);
    expect(p::metal_gr_a10_v5_sk() == 4, "v5_sk override(4) must return 4");
    p::metal_gr_a10_set_v5_sk_override(8);
    expect(p::metal_gr_a10_v5_sk() == 8, "v5_sk override(8) must return 8");
    p::metal_gr_a10_set_override(0);
    expect(!p::gr_a10_v5_enabled(), "GR_A10=0 must disable v5");
    p::metal_gr_a10_set_override(1);
    g::metal::set_optimize(false);
    expect(!p::gr_a10_v5_enabled(), "optimize=false must disable v5");
    g::metal::set_optimize(true);

    // PAD_ARRIVE policy checks (opt-in, default OFF unless STRATA_METAL_GR_A10_PAD_ARRIVE=1)
    p::metal_gr_a10_set_pad_arrive_override_for_test(0);
    expect(!md::gr_a10_pad_arrive_flag_on(), "pad_arrive override(0) must set flag OFF");
    expect(!p::metal_gr_a10_pad_arrive_enabled(), "pad_arrive override(0) must disable pad_arrive");
    p::metal_gr_a10_set_pad_arrive_override_for_test(1);
    expect(md::gr_a10_pad_arrive_flag_on(), "pad_arrive override(1) must set flag ON");
    expect(p::metal_gr_a10_pad_arrive_enabled(), "pad_arrive override(1) must enable pad_arrive on Apple10");
    p::metal_gr_a10_set_override(0);
    expect(!p::metal_gr_a10_pad_arrive_enabled(), "GR_A10=0 must disable pad_arrive");
    p::metal_gr_a10_set_override(1);
    g::metal::set_optimize(false);
    expect(!p::metal_gr_a10_pad_arrive_enabled(), "optimize=false must disable pad_arrive");
    g::metal::set_optimize(true);
    // V5_GZ2 policy checks (opt-in, default OFF unless STRATA_METAL_GR_A10_V5_GZ2=1)
    p::metal_gr_a10_set_v5_gz2_override(-1);
    const int env_gz2 = md::parse_optional_bool_env("STRATA_METAL_GR_A10_V5_GZ2");
    expect(md::gr_a10_v5_gz2_flag_on() == (env_gz2 == 1), "v5_gz2 flag default must follow env == 1");
    p::metal_gr_a10_set_v5_gz2_override(0);
    expect(!md::gr_a10_v5_gz2_flag_on(), "v5_gz2 override(0) must set flag OFF");
    expect(!p::metal_gr_a10_v5_gz2_enabled(), "v5_gz2 override(0) must disable v5_gz2");
    p::metal_gr_a10_set_v5_gz2_override(1);
    expect(md::gr_a10_v5_gz2_flag_on(), "v5_gz2 override(1) must set flag ON");
    p::metal_gr_a10_set_v5_override(0);
    expect(!p::metal_gr_a10_v5_gz2_enabled(), "V5=0 must disable v5_gz2");
    p::metal_gr_a10_set_v5_override(1);
    expect(p::metal_gr_a10_v5_gz2_enabled(), "V5=1 + V5_GZ2=1 must enable v5_gz2 on Apple10");
    p::metal_gr_a10_set_override(0);
    expect(!p::metal_gr_a10_v5_gz2_enabled(), "GR_A10=0 must disable v5_gz2");
    p::metal_gr_a10_set_override(1);
    g::metal::set_optimize(false);
    expect(!p::metal_gr_a10_v5_gz2_enabled(), "optimize=false must disable v5_gz2");
    g::metal::set_optimize(true);
    p::metal_gr_a10_set_v5_gz2_override(-1);

    g::metal::set_optimize(true);
    p::metal_gr_a10_set_pad_arrive_override_for_test(-1);

    // V3=0, V5=1 with hc_dim % 256 != 0 (n_embd=96 -> hc_dim=384) must reject rows=1 and rows=24 (no v1 OOB)
    p::metal_gr_a10_v3_set_override(0);
    p::metal_gr_a10_set_v5_override(1);
    expect(!p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 96, 4, 256, 24),
           "V3=0 V5=1 ne=96 (hc_dim=384) r=24 must not fit");
    expect(!p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 96, 4, 256, 1),
           "V3=0 V5=1 ne=96 (hc_dim=384) r=1 must not fit");
    expect(p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 256, 4, 256, 24),
           "V3=0 V5=1 ne=256 (hc_dim=1024) r=24 must fit");
    {
        Buffer b_r(24 * 384 * sizeof(float)), b_wn(384 * sizeof(float));
        Buffer b_mix(24 * 96 * sizeof(float)), b_inj(24 * 4 * sizeof(float));
        expect(!p::metal_gr_a10_read(8, dummy.ptr, 0, nullptr, true, 8, dummy.ptr,
                                     b_r.as(), nullptr, nullptr, b_wn.as(), b_mix.as(), b_inj.as(), nullptr,
                                     96, 4, 256, 24, 1e-6f, s),
               "V3=0 V5=1 ne=96 r=24 must return false (no v1 OOB)");
        expect(!p::metal_gr_a10_read(8, dummy.ptr, 0, nullptr, true, 8, dummy.ptr,
                                     b_r.as(), nullptr, nullptr, b_wn.as(), b_mix.as(), b_inj.as(), nullptr,
                                     96, 4, 256, 1, 1e-6f, s),
               "V3=0 V5=1 ne=96 r=1 must return false (no v1 fallback)");
    }
    p::metal_gr_a10_v3_set_override(1);

    // Misaligned Q8_0_K8 weight pointer must be rejected cleanly (never read unaligned uint4)
    {
        const uint8_t* unaligned_w = static_cast<const uint8_t*>(dummy.ptr) + 2;
        ScopedPlanarPackReg reg_unaligned(unaligned_w, 2048, p::PlanarPackFormat::Q8_0_K8, 1024, 260);
        Buffer b_r(4 * 1024 * sizeof(float)), b_wn(1024 * sizeof(float));
        Buffer b_mix(4 * 256 * sizeof(float)), b_inj(4 * 4 * sizeof(float));
        expect(!p::metal_gr_a10_read(8, unaligned_w, 0, nullptr, true, 8, dummy.ptr,
                                     b_r.as(), nullptr, nullptr, b_wn.as(), b_mix.as(), b_inj.as(), nullptr,
                                     256, 4, 256, 4, 1e-6f, s),
               "misaligned Q8_0_K8 w_down must be rejected cleanly");
    }

    p::metal_gr_a10_set_pad_arrive_override_for_test(-1);
    p::metal_gr_a10_set_v5_sk_override(-1);
    p::metal_gr_a10_set_v5_override(-1);
    p::metal_gr_a10_v3_norm_set_override(-1);
    p::metal_gr_a10_v3_set_override(-1);
    p::metal_gr_a10_set_override(-1);
    p::metal_dense_a10_set_override(-1);
    if (bad == 0) std::printf("PASS Apple10 gr_a10 v1, v3, v5 & PAD_ARRIVE policy, disabled zero-VRAM, & eligibility checks\n");
    return bad;
}

int test_apple10_full_parity(g::Stream s) {
    struct Spec {
        const char* tag;
        int n_embd;
        int hc_lr;
        int rows;
        bool apply;
        bool has_inject;
        bool separate_inj;
        bool out_inj_nonnull;
        bool want_xh;
    };

    std::vector<Spec> specs;
    // Main Qwen4 geometry (n_embd=2048, SK=8) across rows={4,5,8,12,15,16}, apply={0,1}, fused & separate w_inj, out_inj & out_xh
    for (int r : {4, 5, 8, 12, 15, 16}) {
        specs.push_back({"ne2048_fused_a0_xh", 2048, 256, r, false, true, false, true, true});
        specs.push_back({"ne2048_fused_a1_xh", 2048, 256, r, true,  true, false, true, true});
    }
    specs.push_back({"ne2048_sep_a0_r8",    2048, 256, 8,  false, true,  true,  true,  true});
    specs.push_back({"ne2048_sep_a1_r15",   2048, 256, 15, true,  true,  true,  true,  true});
    specs.push_back({"ne2048_noinj_a0_r12", 2048, 256, 12, false, false, false, false, false});
    specs.push_back({"ne2048_nullinj_r8",   2048, 256, 8,  true,  true,  false, false, true});
    // Exercise SK=4 (n_embd=384 -> hc_dim=1536 % 512 == 0, % 1024 != 0) and SK=1 (n_embd=96 -> hc_dim=384)
    specs.push_back({"ne384_sk4_a1_r8",     384,  256, 8,  true,  true,  false, true,  true});
    specs.push_back({"ne384_sk4_sep_r16",   384,  256, 16, false, true,  true,  true,  true});
    specs.push_back({"ne96_sk1_a1_r5",      96,   256, 5,  true,  true,  false, true,  true});
    specs.push_back({"ne96_sk1_sep_r12",    96,   256, 12, false, true,  true,  true,  true});

    constexpr float kRelTol = 3e-3f;
    const float eps = 1e-6f;
    const int hc = 4;
    int bad = 0;
    float worst_mix_rel = 0.0f;
    float worst_inj_rel = 0.0f;
    float worst_xh_rel = 0.0f;

    std::mt19937 rng(2026u);
    for (size_t si = 0; si < specs.size(); ++si) {
        const auto& sp = specs[si];
        const int hc_dim = hc * sp.n_embd;
        const int down_rows = (sp.has_inject && !sp.separate_inj) ? (sp.hc_lr + hc) : sp.hc_lr;

        auto wd = make_q8_weight(hc_dim, down_rows, rng);
        WeightQ8 wi;
        if (sp.has_inject && sp.separate_inj) wi = make_q8_weight(hc_dim, hc, rng);
        auto wu = make_q8_weight(sp.hc_lr, hc_dim, rng);

        auto r0 = rand_vec(size_t(sp.rows) * size_t(hc_dim), rng, 0.8f);
        auto bo = rand_vec(size_t(sp.rows) * size_t(sp.n_embd), rng, 0.5f);
        auto pinj = rand_vec(size_t(sp.rows) * size_t(hc), rng, 1.2f);
        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;

        std::vector<float> r_ref, inj_ref, mix_ref;
        run_fp64_gr_ref(r0, bo, pinj, wn, wd.fp32, wi.fp32, wu.fp32,
                        sp.apply, sp.has_inject, sp.separate_inj,
                        sp.n_embd, hc, sp.hc_lr, sp.rows, eps, r_ref, inj_ref, mix_ref);

        Buffer d_wd(wd.raw.size()), d_wu(wu.raw.size());
        d_wd.put(wd.raw.data(), wd.raw.size());
        d_wu.put(wu.raw.data(), wu.raw.size());
        Buffer d_wi(std::max<size_t>(wi.raw.size(), 64));
        if (!wi.raw.empty()) d_wi.put(wi.raw.data(), wi.raw.size());

        Buffer d_r(r0), d_bo(bo), d_pinj(pinj), d_wn(wn);
        Buffer d_mix(size_t(sp.rows) * size_t(sp.n_embd) * sizeof(float));
        Buffer d_inj(size_t(sp.rows) * size_t(hc) * sizeof(float));

        // 0xFF NaN poisoning
        ck(g::memset_async(d_mix.ptr, 0xFF, size_t(sp.rows) * size_t(sp.n_embd) * sizeof(float), s));
        ck(g::memset_async(d_inj.ptr, 0xFF, size_t(sp.rows) * size_t(hc) * sizeof(float), s));

        void* out_xh = nullptr;
        const bool ok = p::metal_gr_a10_read(
            8, d_wd.ptr,
            (sp.has_inject && sp.separate_inj) ? 8 : 0,
            (sp.has_inject && sp.separate_inj) ? d_wi.ptr : nullptr,
            sp.has_inject,
            8, d_wu.ptr,
            d_r.as(),
            sp.apply ? d_bo.as() : nullptr,
            sp.apply ? d_pinj.as() : nullptr,
            d_wn.as(),
            d_mix.as(),
            (sp.has_inject && sp.out_inj_nonnull) ? d_inj.as() : nullptr,
            sp.want_xh ? &out_xh : nullptr,
            sp.n_embd, hc, sp.hc_lr, sp.rows, eps, s);
        if (!ok) {
            std::printf("FAIL %s r=%d: metal_gr_a10_read returned false\n", sp.tag, sp.rows);
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));

        auto got_r = d_r.read(r_ref.size());
        auto got_mix = d_mix.read(mix_ref.size());
        auto er = eval_l2_err(got_r, r_ref);
        auto em = eval_l2_err(got_mix, mix_ref);
        worst_mix_rel = std::max(worst_mix_rel, em.rel_err);
        if (!er.finite || er.max_abs > 1e-5f) {
            std::printf("FAIL %s r=%d r_io vs fp64: finite=%d max_abs=%g\n", sp.tag, sp.rows, int(er.finite), er.max_abs);
            ++bad;
        }
        if (!em.finite || em.rel_err >= kRelTol) {
            std::printf("FAIL %s r=%d mixed vs fp64: finite=%d max_abs=%g rel_err=%.3e\n",
                        sp.tag, sp.rows, int(em.finite), em.max_abs, em.rel_err);
            ++bad;
        }
        if (sp.has_inject && sp.out_inj_nonnull) {
            auto got_inj = d_inj.read(inj_ref.size());
            auto ei = eval_l2_err(got_inj, inj_ref);
            worst_inj_rel = std::max(worst_inj_rel, ei.rel_err);
            if (!ei.finite || ei.rel_err >= kRelTol) {
                std::printf("FAIL %s r=%d inj vs fp64: finite=%d max_abs=%g rel_err=%.3e\n",
                            sp.tag, sp.rows, int(ei.finite), ei.max_abs, ei.rel_err);
                ++bad;
            }
        }
        if (sp.want_xh) {
            if (!out_xh) {
                std::printf("FAIL %s r=%d: out_xh is nullptr\n", sp.tag, sp.rows);
                ++bad;
            } else {
                std::vector<uint16_t> got_xh_u16(mix_ref.size());
                ck(g::memcpy_sync(got_xh_u16.data(), out_xh, got_xh_u16.size() * sizeof(uint16_t), g::kDeviceToHost));
                std::vector<float> got_xh_f(mix_ref.size());
                int xh_exact_bad = 0;
                for (size_t i = 0; i < mix_ref.size(); ++i) {
                    got_xh_f[i] = ggml_fp16_to_fp32(got_xh_u16[i]);
                    const uint16_t exp_u16 = ggml_fp32_to_fp16(std::clamp(got_mix[i], -65504.0f, 65504.0f));
                    if (got_xh_u16[i] != exp_u16) ++xh_exact_bad;
                }
                auto ex = eval_l2_err(got_xh_f, mix_ref);
                worst_xh_rel = std::max(worst_xh_rel, ex.rel_err);
                if (!ex.finite || ex.rel_err >= kRelTol || xh_exact_bad > 0) {
                    std::printf("FAIL %s r=%d out_xh: finite=%d rel_err=%.3e round_mis=%d\n",
                                sp.tag, sp.rows, int(ex.finite), ex.rel_err, xh_exact_bad);
                    ++bad;
                }
            }
        }

        // Cross-check against existing q4_gr_fused_read when rows <= 8
        if (sp.rows <= 8) {
            const auto fsc = p::q4_gr_fused_scratch_size(sp.n_embd, hc, sp.hc_lr, sp.rows);
            Buffer dr_f(r0), dmix_f(mix_ref.size() * sizeof(float)), dinj_f(inj_ref.size() * sizeof(float));
            Buffer dpart(fsc.part_floats * sizeof(float)), dssg(fsc.ssg_floats * sizeof(float));
            ck(g::memset_async(dmix_f.ptr, 0xFF, mix_ref.size() * sizeof(float), s));
            ck(g::memset_async(dinj_f.ptr, 0xFF, inj_ref.size() * sizeof(float), s));
            const bool ok_f = p::q4_gr_fused_read(
                8, d_wd.ptr,
                (sp.has_inject && sp.separate_inj) ? 8 : 0,
                (sp.has_inject && sp.separate_inj) ? d_wi.ptr : nullptr,
                sp.has_inject,
                8, d_wu.ptr,
                dr_f.as(),
                sp.apply ? d_bo.as() : nullptr,
                sp.apply ? d_pinj.as() : nullptr,
                d_wn.as(),
                dmix_f.as(),
                nullptr,
                (sp.has_inject && sp.out_inj_nonnull) ? dinj_f.as() : nullptr,
                dpart.as(), dssg.as(),
                sp.n_embd, hc, sp.hc_lr, sp.rows, eps, s);
            ck(g::stream_synchronize(s));
            if (!ok_f) {
                std::printf("FAIL %s r=%d: q4_gr_fused_read reference returned false\n", sp.tag, sp.rows);
                ++bad;
            } else {
                auto em_f = eval_l2_err(got_mix, dmix_f.read(mix_ref.size()));
                if (!em_f.finite || em_f.rel_err >= kRelTol) {
                    std::printf("FAIL %s r=%d vs q4_gr_fused: finite=%d rel_err=%.3e\n",
                                sp.tag, sp.rows, int(em_f.finite), em_f.rel_err);
                    ++bad;
                }
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 gr_a10 full parity: %zu/%zu cases (rows=4..16, SK=1/4/8, fused+sep, out_xh), "
                    "worst rel_err mix=%.3e inj=%.3e xh=%.3e\n",
                    specs.size(), specs.size(), worst_mix_rel, worst_inj_rel, worst_xh_rel);
    }
    return bad;
}

// 1000-iteration back-to-back Split-K (SK=8) coherence stress test without host sync between iterations.
int test_apple10_splitk_stress(g::Stream s, bool use_v3, int rows) {
    constexpr int kIters = 1000;
    constexpr int kSeeds = 32;
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr float eps = 1e-6f;
    const char* tag = use_v3 ? "v3" : "v1";

    p::metal_gr_a10_v3_set_override(use_v3 ? 1 : 0);

    std::mt19937 rng(use_v3 ? (9002u + uint32_t(rows)) : 9001u);
    auto wd = make_q8_weight(hc_dim, hc_lr + hc, rng);
    auto wu = make_q8_weight(hc_lr, hc_dim, rng);
    auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
    for (float& v : wn) v += 1.0f;

    Buffer d_wd(wd.raw.size()), d_wu(wu.raw.size()), d_wn(wn);
    d_wd.put(wd.raw.data(), wd.raw.size());
    d_wu.put(wu.raw.data(), wu.raw.size());

    const size_t r_elems = size_t(rows) * size_t(hc_dim);
    const size_t m_elems = size_t(rows) * size_t(n_embd);
    const size_t i_elems = size_t(rows) * size_t(hc);

    std::vector<std::vector<float>> ref_mix(kSeeds);
    std::vector<std::vector<float>> ref_inj(kSeeds);
    Buffer d_r_pool(size_t(kSeeds) * r_elems * sizeof(float));
    for (int k_idx = 0; k_idx < kSeeds; ++k_idx) {
        auto r0 = rand_vec(r_elems, rng, 0.8f);
        ck(g::memcpy_sync(d_r_pool.as() + size_t(k_idx) * r_elems, r0.data(), r_elems * sizeof(float), g::kHostToDevice));
        std::vector<float> r_unused;
        run_fp64_gr_ref(r0, {}, {}, wn, wd.fp32, {}, wu.fp32,
                        false, true, false, n_embd, hc, hc_lr, rows, eps,
                        r_unused, ref_inj[size_t(k_idx)], ref_mix[size_t(k_idx)]);
    }

    Buffer d_mix_all(size_t(kIters) * m_elems * sizeof(float));
    Buffer d_inj_all(size_t(kIters) * i_elems * sizeof(float));
    ck(g::memset_async(d_mix_all.ptr, 0xFF, size_t(kIters) * m_elems * sizeof(float), s));
    ck(g::memset_async(d_inj_all.ptr, 0xFF, size_t(kIters) * i_elems * sizeof(float), s));

    // Enqueue 1000 consecutive SK=8 gr_a10 chains with ZERO host sync between iterations.
    for (int it = 0; it < kIters; ++it) {
        float* r_in = d_r_pool.as() + size_t(it % kSeeds) * r_elems;
        float* m_out = d_mix_all.as() + size_t(it) * m_elems;
        float* i_out = d_inj_all.as() + size_t(it) * i_elems;
        void* xh = nullptr;
        if (!p::metal_gr_a10_read(8, d_wd.ptr, 0, nullptr, true, 8, d_wu.ptr,
                                  r_in, nullptr, nullptr, d_wn.as(), m_out, i_out, &xh,
                                  n_embd, hc, hc_lr, rows, eps, s)) {
            std::printf("FAIL splitk_stress iter=%d: dispatch returned false\n", it);
            return 1;
        }
    }
    ck(g::stream_synchronize(s));

    auto got_mix_all = d_mix_all.read(size_t(kIters) * m_elems);
    auto got_inj_all = d_inj_all.read(size_t(kIters) * i_elems);

    int bad = 0;
    float worst_mix = 0.0f, worst_inj = 0.0f;
    for (int it = 0; it < kIters; ++it) {
        const int seed_id = it % kSeeds;
        const float* gm = got_mix_all.data() + size_t(it) * m_elems;
        const float* gi = got_inj_all.data() + size_t(it) * i_elems;
        if (it < kSeeds) {
            std::vector<float> vm(gm, gm + m_elems);
            std::vector<float> vi(gi, gi + i_elems);
            auto em = eval_l2_err(vm, ref_mix[size_t(seed_id)]);
            auto ei = eval_l2_err(vi, ref_inj[size_t(seed_id)]);
            worst_mix = std::max(worst_mix, em.rel_err);
            worst_inj = std::max(worst_inj, ei.rel_err);
            if (!em.finite || em.rel_err >= 3e-3f || !ei.finite || ei.rel_err >= 3e-3f) {
                std::printf("FAIL splitk_stress seed=%d: mix_rel=%.3e inj_rel=%.3e\n", seed_id, em.rel_err, ei.rel_err);
                ++bad;
            }
        } else {
            // Every repeat of the same input must be bitwise identical (proves deterministic split sum & zero race).
            const float* bm = got_mix_all.data() + size_t(seed_id) * m_elems;
            const float* bi = got_inj_all.data() + size_t(seed_id) * i_elems;
            if (std::memcmp(gm, bm, m_elems * sizeof(float)) != 0 ||
                std::memcmp(gi, bi, i_elems * sizeof(float)) != 0) {
                std::printf("FAIL splitk_stress iter=%d: output differs from seed=%d baseline\n", it, seed_id);
                ++bad;
                if (bad >= 5) break;
            }
        }
    }

    // Verify all 32 down_arrive counters were reset to 0u.
    const uint32_t* d_arr = md::gr_a10_down_arrive_ptr();
    if (!d_arr) {
        std::printf("FAIL splitk_stress: down_arrive ptr is null\n");
        ++bad;
    } else {
        uint32_t h_arr[32]{};
        ck(g::memcpy_sync(h_arr, d_arr, sizeof(h_arr), g::kDeviceToHost));
        for (int t = 0; t < 32; ++t) {
            if (h_arr[t] != 0u) {
                std::printf("FAIL splitk_stress: down_arrive[%d] == %u (expected 0)\n", t, h_arr[t]);
                ++bad;
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 1000-iter back-to-back Split-K (SK=8, %s, rows=%d) coherence stress "
                    "(worst rel_err mix=%.3e inj=%.3e, all 32 counters == 0)\n", tag, rows, worst_mix, worst_inj);
    }
    return bad;
}

// Metal ICB gpu::Graph capture & 3x bitwise-identical replay of a 3-step alternating Qwen4 GR chain.
int test_apple10_graph_replay(g::Stream s) {
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr int rows = 12;
    constexpr float eps = 1e-6f;

    std::mt19937 rng(7777u);
    auto wd0 = make_q8_weight(hc_dim, hc_lr + hc, rng);
    auto wu0 = make_q8_weight(hc_lr, hc_dim, rng);
    auto wd1 = make_q8_weight(hc_dim, hc_lr + hc, rng);
    auto wu1 = make_q8_weight(hc_lr, hc_dim, rng);
    auto wn0 = rand_vec(size_t(hc_dim), rng, 0.2f);
    auto wn1 = rand_vec(size_t(hc_dim), rng, 0.2f);
    for (float& v : wn0) v += 1.0f;
    for (float& v : wn1) v += 1.0f;

    auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 0.7f);
    auto ao = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.4f);
    auto fo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.4f);

    Buffer d_wd0(wd0.raw.size()), d_wu0(wu0.raw.size());
    Buffer d_wd1(wd1.raw.size()), d_wu1(wu1.raw.size());
    d_wd0.put(wd0.raw.data(), wd0.raw.size());
    d_wu0.put(wu0.raw.data(), wu0.raw.size());
    d_wd1.put(wd1.raw.data(), wd1.raw.size());
    d_wu1.put(wu1.raw.data(), wu1.raw.size());
    Buffer d_wn0(wn0), d_wn1(wn1), d_ao(ao), d_fo(fo);

    const size_t r_elems = size_t(rows) * size_t(hc_dim);
    const size_t m_elems = size_t(rows) * size_t(n_embd);
    const size_t i_elems = size_t(rows) * size_t(hc);

    Buffer d_r_dir(r0), d_r_grp(r0);
    Buffer d_mix_dir(m_elems * sizeof(float)), d_mix_grp(m_elems * sizeof(float));
    Buffer d_inja_dir(i_elems * sizeof(float)), d_injf_dir(i_elems * sizeof(float));
    Buffer d_inja_grp(i_elems * sizeof(float)), d_injf_grp(i_elems * sizeof(float));

    void* xh_dir = nullptr;
    void* xh_grp = nullptr;
    auto run_chain = [&](Buffer& dr, Buffer& dmix, Buffer& dinja, Buffer& dinjf, void** xh_out) -> bool {
        void* x0 = nullptr;
        void* x1 = nullptr;
        bool ok1 = p::metal_gr_a10_read(8, d_wd0.ptr, 0, nullptr, true, 8, d_wu0.ptr,
                                        dr.as(), nullptr, nullptr, d_wn0.as(),
                                        dmix.as(), dinja.as(), &x0,
                                        n_embd, hc, hc_lr, rows, eps, s);
        bool ok2 = p::metal_gr_a10_read(8, d_wd1.ptr, 0, nullptr, true, 8, d_wu1.ptr,
                                        dr.as(), d_ao.as(), dinja.as(), d_wn1.as(),
                                        dmix.as(), dinjf.as(), &x1,
                                        n_embd, hc, hc_lr, rows, eps, s);
        bool ok3 = p::metal_gr_a10_read(8, d_wd0.ptr, 0, nullptr, true, 8, d_wu0.ptr,
                                        dr.as(), d_fo.as(), dinjf.as(), d_wn0.as(),
                                        dmix.as(), dinja.as(), xh_out,
                                        n_embd, hc, hc_lr, rows, eps, s);
        return ok1 && ok2 && ok3 && x0 != nullptr && x1 != nullptr && *xh_out != nullptr;
    };

    // Eager baseline
    ck(g::memset_async(d_mix_dir.ptr, 0xFF, m_elems * sizeof(float), s));
    if (!run_chain(d_r_dir, d_mix_dir, d_inja_dir, d_injf_dir, &xh_dir)) {
        std::printf("FAIL graph_replay: eager chain failed\n");
        return 1;
    }
    ck(g::stream_synchronize(s));
    auto eager_r = d_r_dir.read(r_elems);
    auto eager_mix = d_mix_dir.read(m_elems);
    auto eager_inja = d_inja_dir.read(i_elems);
    auto eager_injf = d_injf_dir.read(i_elems);
    std::vector<uint16_t> eager_xh(m_elems);
    ck(g::memcpy_sync(eager_xh.data(), xh_dir, m_elems * sizeof(uint16_t), g::kDeviceToHost));

    // Capture into Metal ICB Graph
    g::Graph gr{};
    ck(g::begin_capture(s));
    const bool cap_ok = run_chain(d_r_grp, d_mix_grp, d_inja_grp, d_injf_grp, &xh_grp);
    ck(g::end_capture(s, &gr));
    if (!cap_ok) {
        g::graph_destroy(gr);
        std::printf("FAIL graph_replay: capture chain failed\n");
        return 1;
    }
    g::GraphExec ex{};
    ck(g::graph_instantiate(&ex, gr));

    int bad = 0;
    for (int rep = 0; rep < 3; ++rep) {
        d_r_grp.put(r0.data(), r_elems * sizeof(float));
        ck(g::memset_async(d_mix_grp.ptr, 0xFF, m_elems * sizeof(float), s));
        ck(g::memset_async(d_inja_grp.ptr, 0xFF, i_elems * sizeof(float), s));
        ck(g::memset_async(d_injf_grp.ptr, 0xFF, i_elems * sizeof(float), s));
        ck(g::memset_async(xh_grp, 0xFF, m_elems * sizeof(uint16_t), s));
        ck(g::graph_launch(ex, s));
        ck(g::stream_synchronize(s));

        auto got_r = d_r_grp.read(r_elems);
        auto got_mix = d_mix_grp.read(m_elems);
        auto got_inja = d_inja_grp.read(i_elems);
        auto got_injf = d_injf_grp.read(i_elems);
        std::vector<uint16_t> got_xh(m_elems);
        ck(g::memcpy_sync(got_xh.data(), xh_grp, m_elems * sizeof(uint16_t), g::kDeviceToHost));

        if (std::memcmp(got_r.data(), eager_r.data(), r_elems * sizeof(float)) != 0 ||
            std::memcmp(got_mix.data(), eager_mix.data(), m_elems * sizeof(float)) != 0 ||
            std::memcmp(got_inja.data(), eager_inja.data(), i_elems * sizeof(float)) != 0 ||
            std::memcmp(got_injf.data(), eager_injf.data(), i_elems * sizeof(float)) != 0 ||
            std::memcmp(got_xh.data(), eager_xh.data(), m_elems * sizeof(uint16_t)) != 0) {
            std::printf("FAIL graph_replay rep=%d: output not bitwise identical to eager\n", rep);
            ++bad;
        }
    }

    const uint32_t* d_arr = md::gr_a10_down_arrive_ptr();
    if (d_arr) {
        uint32_t h_arr[32]{};
        ck(g::memcpy_sync(h_arr, d_arr, sizeof(h_arr), g::kDeviceToHost));
        for (int t = 0; t < 32; ++t) {
            if (h_arr[t] != 0u) {
                std::printf("FAIL graph_replay: down_arrive[%d] == %u\n", t, h_arr[t]);
                ++bad;
            }
        }
    }

    g::graph_exec_destroy(ex);
    g::graph_destroy(gr);
    if (bad == 0) {
        std::printf("PASS Apple10 ICB Graph capture & 3x replay (v1 3-step chain, bitwise identical to eager)\n");
    }
    return bad;
}

// Apple10 full parity for v3 (poly_a10_gr_down_v3_fast_q8_0_{m16,m32} + poly_a10_gr_up_v3a_q8_0 + V3_NORM=1):
// rows={1,4,8,12,15,16,24,32}, SK={1,4,8}, merged & separate w_inj, apply=0/1, out_xh, use_cached_part_ss=0/1, 0xFF poison.
int test_apple10_v3_parity(g::Stream s) {
    struct Spec {
        const char* tag;
        int n_embd;
        int hc_lr;
        int rows;
        bool apply;
        bool has_inject;
        bool separate_inj;
        bool out_inj_nonnull;
        bool want_xh;
        bool use_cached_ss;
    };

    std::vector<Spec> specs;
    for (int r : {1, 4, 8, 12, 15, 16, 24, 32}) {
        specs.push_back({"ne2048_fused_a0_xh", 2048, 256, r, false, true, false, true, true, false});
        specs.push_back({"ne2048_fused_a1_xh", 2048, 256, r, true,  true, false, true, true, false});
        specs.push_back({"ne2048_ss_fused_xh", 2048, 256, r, false, true, false, true, true, true});
    }
    specs.push_back({"ne2048_sep_a0_r8",    2048, 256, 8,  false, true,  true,  true,  true,  false});
    specs.push_back({"ne2048_sep_a1_r24",   2048, 256, 24, true,  true,  true,  true,  true,  false});
    specs.push_back({"ne2048_sep_ss_r32",   2048, 256, 32, false, true,  true,  true,  true,  true});
    specs.push_back({"ne2048_noinj_a0_r12", 2048, 256, 12, false, false, false, false, false, false});
    specs.push_back({"ne2048_nullinj_r24",  2048, 256, 24, true,  true,  false, false, true,  false});
    specs.push_back({"ne4096_ss_r16",       4096, 256, 16, false, true,  false, true,  true,  true});
    // Exercise SK=4 (n_embd=384 -> hc_dim=1536 % 512 == 0, % 1024 != 0) and SK=1 (n_embd=96 -> hc_dim=384)
    specs.push_back({"ne384_sk4_a1_r8",     384,  256, 8,  true,  true,  false, true,  true,  false});
    specs.push_back({"ne384_sk4_sep_r24",   384,  256, 24, false, true,  true,  true,  true,  false});
    specs.push_back({"ne96_sk1_a1_r5",      96,   256, 5,  true,  true,  false, true,  true,  false});
    specs.push_back({"ne96_sk1_sep_r20",    96,   256, 20, false, true,  true,  true,  true,  false});
    // Exercise hc_lr=32 (1 Q8_0 block -> up_v3a ks=0 empty / ks=1 active) with and without inject across m16 & m32
    specs.push_back({"ne2048_lr32_inj_r8",  2048, 32,  8,  false, true,  false, true,  true,  false});
    specs.push_back({"ne2048_lr32_inj_r24", 2048, 32,  24, true,  true,  true,  true,  true,  false});

    p::metal_gr_a10_v3_set_override(1);
    p::metal_gr_a10_v3_norm_set_override(1);

    constexpr float kRelTol = 3e-3f;
    const float eps = 1e-6f;
    const int hc = 4;
    const int n_used = 8;
    int bad = 0;
    float worst_mix_rel = 0.0f;
    float worst_inj_rel = 0.0f;
    float worst_xh_rel = 0.0f;
    const char* mode_lbl = "v3";

    std::mt19937 rng(30301u);
    for (size_t si = 0; si < specs.size(); ++si) {
        const auto& sp = specs[si];
        const int hc_dim = hc * sp.n_embd;
        const int down_rows = (sp.has_inject && !sp.separate_inj) ? (sp.hc_lr + hc) : sp.hc_lr;

        auto wd = make_q8_weight(hc_dim, down_rows, rng);
        WeightQ8 wi;
        if (sp.has_inject && sp.separate_inj) wi = make_q8_weight(hc_dim, hc, rng);
        auto wu = make_q8_weight(sp.hc_lr, hc_dim, rng);

        auto r0 = rand_vec(size_t(sp.rows) * size_t(hc_dim), rng, 0.8f);
        auto bo = rand_vec(size_t(sp.rows) * size_t(sp.n_embd), rng, 0.5f);
        auto pinj = rand_vec(size_t(sp.rows) * size_t(hc), rng, 1.2f);
        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;

        Buffer d_wd(wd.raw.size()), d_wu(wu.raw.size());
        d_wd.put(wd.raw.data(), wd.raw.size());
        d_wu.put(wu.raw.data(), wu.raw.size());
        Buffer d_wi(std::max<size_t>(wi.raw.size(), 64));
        if (!wi.raw.empty()) d_wi.put(wi.raw.data(), wi.raw.size());

        Buffer d_r(r0), d_bo(bo), d_pinj(pinj), d_wn(wn);
        Buffer d_mix(size_t(sp.rows) * size_t(sp.n_embd) * sizeof(float));
        Buffer d_inj(size_t(sp.rows) * size_t(hc) * sizeof(float));
        ck(g::memset_async(d_mix.ptr, 0xFF, size_t(sp.rows) * size_t(sp.n_embd) * sizeof(float), s));
        ck(g::memset_async(d_inj.ptr, 0xFF, size_t(sp.rows) * size_t(hc) * sizeof(float), s));

        std::vector<float> r_for_ref = r0;
        if (sp.use_cached_ss) {
            auto sh_fo = rand_vec(size_t(sp.rows) * size_t(sp.n_embd), rng, 0.5f);
            auto sg = rand_vec(size_t(sp.rows), rng, 1.2f);
            auto moe_d = rand_vec(size_t(sp.rows) * size_t(n_used) * size_t(sp.n_embd), rng, 0.4f);
            auto moe_w = rand_vec(size_t(sp.rows) * size_t(n_used), rng, 0.4f);
            Buffer d_sh(sh_fo), d_sg(sg), d_md(moe_d), d_mw(moe_w);
            const bool ok_ss = p::metal_gr_a10_moe_combine_gr_write_ss(
                d_r.as(), d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(), d_pinj.as(),
                nullptr, 0, sp.n_embd, n_used, hc, sp.rows, s);
            if (!ok_ss) {
                std::printf("FAIL %s %s r=%d: moe_combine_gr_write_ss returned false\n", mode_lbl, sp.tag, sp.rows);
                ++bad;
                continue;
            }
            for (int t = 0; t < sp.rows; ++t) {
                const double sh_s = sig64(double(sg[size_t(t)]));
                for (int i = 0; i < sp.n_embd; ++i) {
                    double comb = double(sh_fo[size_t(t) * size_t(sp.n_embd) + size_t(i)]) * sh_s;
                    for (int ek = 0; ek < n_used; ++ek) {
                        comb += double(moe_w[size_t(t) * size_t(n_used) + size_t(ek)]) *
                                double(moe_d[(size_t(t) * size_t(n_used) + size_t(ek)) * size_t(sp.n_embd) + size_t(i)]);
                    }
                    for (int c = 0; c < hc; ++c) {
                        const double gw = 2.0 * sig64(double(pinj[size_t(t) * size_t(hc) + size_t(c)]) * 0.25);
                        const size_t idx = (size_t(t) * size_t(hc) + size_t(c)) * size_t(sp.n_embd) + size_t(i);
                        r_for_ref[idx] = float(std::fma(comb, gw, double(r0[idx])));
                    }
                }
            }
        }

        std::vector<float> r_ref, inj_ref, mix_ref;
        run_fp64_gr_ref(r_for_ref, bo, pinj, wn, wd.fp32, wi.fp32, wu.fp32,
                        sp.apply, sp.has_inject, sp.separate_inj,
                        sp.n_embd, hc, sp.hc_lr, sp.rows, eps, r_ref, inj_ref, mix_ref);

        void* out_xh = nullptr;
        const bool ok = p::metal_gr_a10_read(
            8, d_wd.ptr,
            (sp.has_inject && sp.separate_inj) ? 8 : 0,
            (sp.has_inject && sp.separate_inj) ? d_wi.ptr : nullptr,
            sp.has_inject,
            8, d_wu.ptr,
            d_r.as(),
            sp.apply ? d_bo.as() : nullptr,
            sp.apply ? d_pinj.as() : nullptr,
            d_wn.as(),
            d_mix.as(),
            (sp.has_inject && sp.out_inj_nonnull) ? d_inj.as() : nullptr,
            sp.want_xh ? &out_xh : nullptr,
            sp.n_embd, hc, sp.hc_lr, sp.rows, eps, s,
            sp.use_cached_ss);
        if (!ok) {
            std::printf("FAIL %s %s r=%d: metal_gr_a10_read returned false\n", mode_lbl, sp.tag, sp.rows);
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));

        auto got_r = d_r.read(r_ref.size());
        auto got_mix = d_mix.read(mix_ref.size());
        auto er = eval_l2_err(got_r, r_ref);
        auto em = eval_l2_err(got_mix, mix_ref);
        worst_mix_rel = std::max(worst_mix_rel, em.rel_err);
        if (!er.finite || er.max_abs > 1e-4f) {
            std::printf("FAIL %s %s r=%d r_io vs fp64: finite=%d max_abs=%g\n",
                        mode_lbl, sp.tag, sp.rows, int(er.finite), er.max_abs);
            ++bad;
        }
        if (!em.finite || em.rel_err >= kRelTol) {
            std::printf("FAIL %s %s r=%d mixed vs fp64: finite=%d max_abs=%g rel_err=%.3e\n",
                        mode_lbl, sp.tag, sp.rows, int(em.finite), em.max_abs, em.rel_err);
            ++bad;
        }
        if (sp.has_inject && sp.out_inj_nonnull) {
            auto got_inj = d_inj.read(inj_ref.size());
            auto ei = eval_l2_err(got_inj, inj_ref);
            worst_inj_rel = std::max(worst_inj_rel, ei.rel_err);
            if (!ei.finite || ei.rel_err >= kRelTol) {
                std::printf("FAIL %s %s r=%d inj vs fp64: finite=%d max_abs=%g rel_err=%.3e\n",
                            mode_lbl, sp.tag, sp.rows, int(ei.finite), ei.max_abs, ei.rel_err);
                ++bad;
            }
        }
        if (sp.want_xh) {
            if (!out_xh) {
                std::printf("FAIL %s %s r=%d: out_xh is nullptr\n", mode_lbl, sp.tag, sp.rows);
                ++bad;
            } else {
                std::vector<uint16_t> got_xh_u16(mix_ref.size());
                ck(g::memcpy_sync(got_xh_u16.data(), out_xh, got_xh_u16.size() * sizeof(uint16_t), g::kDeviceToHost));
                std::vector<float> got_xh_f(mix_ref.size());
                int xh_exact_bad = 0;
                for (size_t i = 0; i < mix_ref.size(); ++i) {
                    got_xh_f[i] = ggml_fp16_to_fp32(got_xh_u16[i]);
                    const uint16_t exp_u16 = ggml_fp32_to_fp16(std::clamp(got_mix[i], -65504.0f, 65504.0f));
                    if (got_xh_u16[i] != exp_u16) ++xh_exact_bad;
                }
                auto ex = eval_l2_err(got_xh_f, mix_ref);
                worst_xh_rel = std::max(worst_xh_rel, ex.rel_err);
                if (!ex.finite || ex.rel_err >= kRelTol || xh_exact_bad > 0) {
                    std::printf("FAIL %s %s r=%d out_xh: finite=%d rel_err=%.3e round_mis=%d\n",
                                mode_lbl, sp.tag, sp.rows, int(ex.finite), ex.rel_err, xh_exact_bad);
                    ++bad;
                }
            }
        }
    }

    p::metal_gr_a10_v3_norm_set_override(-1);
    p::metal_gr_a10_v3_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 gr_a10 %s full parity: %zu/%zu cases (rows=1..32, SK=1/4/8, fused+sep, part_ss, out_xh), "
                    "worst rel_err mix=%.3e inj=%.3e xh=%.3e\n",
                    mode_lbl, specs.size(), specs.size(), worst_mix_rel, worst_inj_rel, worst_xh_rel);
    }
    return bad;
}

// Apple10 ICB Graph capture & 3x bitwise-identical replay for v3 and moe_combine_ss -> gr_v3.
int test_apple10_v3_graph_replay(g::Stream s, bool with_moe_ss) {
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr int n_used = 8;
    constexpr int rows = 24;  // exercises TWO_TILES=true (m32) + atomic Split-K + ICB hazard tracking
    constexpr float eps = 1e-6f;

    p::metal_gr_a10_v3_set_override(1);
    p::metal_gr_a10_v3_norm_set_override(1);

    std::mt19937 rng(with_moe_ss ? 8889u : 8881u);
    auto wd0 = make_q8_weight(hc_dim, hc_lr + hc, rng);
    auto wu0 = make_q8_weight(hc_lr, hc_dim, rng);
    auto wd1 = make_q8_weight(hc_dim, hc_lr + hc, rng);
    auto wu1 = make_q8_weight(hc_lr, hc_dim, rng);
    auto wn0 = rand_vec(size_t(hc_dim), rng, 0.2f);
    auto wn1 = rand_vec(size_t(hc_dim), rng, 0.2f);
    for (float& v : wn0) v += 1.0f;
    for (float& v : wn1) v += 1.0f;

    auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 0.7f);
    auto ao = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.4f);
    auto sh_fo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.4f);
    auto sg = rand_vec(size_t(rows), rng, 1.1f);
    auto moe_d = rand_vec(size_t(rows) * size_t(n_used) * size_t(n_embd), rng, 0.35f);
    auto moe_w = rand_vec(size_t(rows) * size_t(n_used), rng, 0.35f);

    Buffer d_wd0(wd0.raw.size()), d_wu0(wu0.raw.size());
    Buffer d_wd1(wd1.raw.size()), d_wu1(wu1.raw.size());
    d_wd0.put(wd0.raw.data(), wd0.raw.size());
    d_wu0.put(wu0.raw.data(), wu0.raw.size());
    d_wd1.put(wd1.raw.data(), wd1.raw.size());
    d_wu1.put(wu1.raw.data(), wu1.raw.size());
    Buffer d_wn0(wn0), d_wn1(wn1), d_ao(ao), d_sh(sh_fo), d_sg(sg), d_md(moe_d), d_mw(moe_w);

    const size_t r_elems = size_t(rows) * size_t(hc_dim);
    const size_t m_elems = size_t(rows) * size_t(n_embd);
    const size_t i_elems = size_t(rows) * size_t(hc);

    Buffer d_r_dir(r0), d_r_grp(r0);
    Buffer d_mix_dir(m_elems * sizeof(float)), d_mix_grp(m_elems * sizeof(float));
    Buffer d_inja_dir(i_elems * sizeof(float)), d_injf_dir(i_elems * sizeof(float));
    Buffer d_inja_grp(i_elems * sizeof(float)), d_injf_grp(i_elems * sizeof(float));

    void* xh_dir = nullptr;
    void* xh_grp = nullptr;
    auto run_chain = [&](Buffer& dr, Buffer& dmix, Buffer& dinja, Buffer& dinjf, void** xh_out) -> bool {
        void* x0 = nullptr;
        void* x1 = nullptr;
        bool ok1 = p::metal_gr_a10_read(8, d_wd0.ptr, 0, nullptr, true, 8, d_wu0.ptr,
                                        dr.as(), nullptr, nullptr, d_wn0.as(),
                                        dmix.as(), dinja.as(), &x0,
                                        n_embd, hc, hc_lr, rows, eps, s, false);
        bool ok2 = p::metal_gr_a10_read(8, d_wd1.ptr, 0, nullptr, true, 8, d_wu1.ptr,
                                        dr.as(), d_ao.as(), dinja.as(), d_wn1.as(),
                                        dmix.as(), dinjf.as(), &x1,
                                        n_embd, hc, hc_lr, rows, eps, s, false);
        bool ok3 = false;
        if (with_moe_ss) {
            bool ok_ss = p::metal_gr_a10_moe_combine_gr_write_ss(
                dr.as(), d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(), dinjf.as(),
                nullptr, 0, n_embd, n_used, hc, rows, s);
            ok3 = ok_ss && p::metal_gr_a10_read(8, d_wd0.ptr, 0, nullptr, true, 8, d_wu0.ptr,
                                                dr.as(), nullptr, nullptr, d_wn0.as(),
                                                dmix.as(), dinja.as(), xh_out,
                                                n_embd, hc, hc_lr, rows, eps, s, true);
        } else {
            ok3 = p::metal_gr_a10_read(8, d_wd0.ptr, 0, nullptr, true, 8, d_wu0.ptr,
                                       dr.as(), d_sh.as(), dinjf.as(), d_wn0.as(),
                                       dmix.as(), dinja.as(), xh_out,
                                       n_embd, hc, hc_lr, rows, eps, s, false);
        }
        return ok1 && ok2 && ok3 && x0 != nullptr && x1 != nullptr && *xh_out != nullptr;
    };

    const char* tag = with_moe_ss ? "moe_combine_ss->gr_v3" : "v3";
    ck(g::memset_async(d_mix_dir.ptr, 0xFF, m_elems * sizeof(float), s));
    if (!run_chain(d_r_dir, d_mix_dir, d_inja_dir, d_injf_dir, &xh_dir)) {
        std::printf("FAIL graph_replay (%s): eager chain failed\n", tag);
        p::metal_gr_a10_v3_norm_set_override(-1);
        p::metal_gr_a10_v3_set_override(-1);
        return 1;
    }
    ck(g::stream_synchronize(s));
    auto eager_r = d_r_dir.read(r_elems);
    auto eager_mix = d_mix_dir.read(m_elems);
    auto eager_inja = d_inja_dir.read(i_elems);
    auto eager_injf = d_injf_dir.read(i_elems);
    std::vector<uint16_t> eager_xh(m_elems);
    ck(g::memcpy_sync(eager_xh.data(), xh_dir, m_elems * sizeof(uint16_t), g::kDeviceToHost));

    g::Graph gr{};
    ck(g::begin_capture(s));
    const bool cap_ok = run_chain(d_r_grp, d_mix_grp, d_inja_grp, d_injf_grp, &xh_grp);
    ck(g::end_capture(s, &gr));
    if (!cap_ok) {
        g::graph_destroy(gr);
        std::printf("FAIL graph_replay (%s): capture chain failed\n", tag);
        p::metal_gr_a10_v3_norm_set_override(-1);
        p::metal_gr_a10_v3_set_override(-1);
        return 1;
    }
    g::GraphExec ex{};
    ck(g::graph_instantiate(&ex, gr));

    int bad = 0;
    for (int rep = 0; rep < 3; ++rep) {
        d_r_grp.put(r0.data(), r_elems * sizeof(float));
        ck(g::memset_async(d_mix_grp.ptr, 0xFF, m_elems * sizeof(float), s));
        ck(g::memset_async(d_inja_grp.ptr, 0xFF, i_elems * sizeof(float), s));
        ck(g::memset_async(d_injf_grp.ptr, 0xFF, i_elems * sizeof(float), s));
        ck(g::memset_async(xh_grp, 0xFF, m_elems * sizeof(uint16_t), s));
        ck(g::graph_launch(ex, s));
        ck(g::stream_synchronize(s));

        auto got_r = d_r_grp.read(r_elems);
        auto got_mix = d_mix_grp.read(m_elems);
        auto got_inja = d_inja_grp.read(i_elems);
        auto got_injf = d_injf_grp.read(i_elems);
        std::vector<uint16_t> got_xh(m_elems);
        ck(g::memcpy_sync(got_xh.data(), xh_grp, m_elems * sizeof(uint16_t), g::kDeviceToHost));

        if (std::memcmp(got_r.data(), eager_r.data(), r_elems * sizeof(float)) != 0 ||
            std::memcmp(got_mix.data(), eager_mix.data(), m_elems * sizeof(float)) != 0 ||
            std::memcmp(got_inja.data(), eager_inja.data(), i_elems * sizeof(float)) != 0 ||
            std::memcmp(got_injf.data(), eager_injf.data(), i_elems * sizeof(float)) != 0 ||
            std::memcmp(got_xh.data(), eager_xh.data(), m_elems * sizeof(uint16_t)) != 0) {
            std::printf("FAIL graph_replay (%s) rep=%d: output not bitwise identical to eager\n", tag, rep);
            ++bad;
        }
    }

    const uint32_t* d_arr = md::gr_a10_down_arrive_ptr();
    if (d_arr) {
        uint32_t h_arr[32]{};
        ck(g::memcpy_sync(h_arr, d_arr, sizeof(h_arr), g::kDeviceToHost));
        for (int t = 0; t < 32; ++t) {
            if (h_arr[t] != 0u) {
                std::printf("FAIL graph_replay (%s): down_arrive[%d] == %u\n", tag, t, h_arr[t]);
                ++bad;
            }
        }
    }

    g::graph_exec_destroy(ex);
    g::graph_destroy(gr);
    p::metal_gr_a10_v3_norm_set_override(-1);
    p::metal_gr_a10_v3_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 ICB Graph capture & 3x replay (%s, rows=%d, bitwise identical to eager, all 32 counters == 0)\n",
                    tag, rows);
    }
    return bad;
}

void run_apple10_bench(g::Stream s) {
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr int n_out = hc_lr + hc;
    constexpr int n_used = 8;
    constexpr int kCopies = 16;  // ~70 MiB total weights to keep DRAM cold across iterations
    constexpr int kMaxBenchRows = 32;
    constexpr float eps = 1e-6f;

    std::mt19937 rng(4242u);
    auto wd_one = make_q8_weight(hc_dim, n_out, rng);
    auto wu_one = make_q8_weight(hc_lr, hc_dim, rng);
    auto wn_one = rand_vec(size_t(hc_dim), rng, 0.25f);
    for (float& v : wn_one) v += 1.0f;

    std::vector<std::unique_ptr<Buffer>> d_wds, d_wus, d_wns;
    for (int i = 0; i < kCopies; ++i) {
        auto bd = std::make_unique<Buffer>(wd_one.raw.size());
        bd->put(wd_one.raw.data(), wd_one.raw.size());
        d_wds.push_back(std::move(bd));
        auto bu = std::make_unique<Buffer>(wu_one.raw.size());
        bu->put(wu_one.raw.data(), wu_one.raw.size());
        d_wus.push_back(std::move(bu));
        d_wns.push_back(std::make_unique<Buffer>(wn_one));
    }

    auto r0 = rand_vec(size_t(kMaxBenchRows) * size_t(hc_dim), rng, 0.8f);
    auto bo = rand_vec(size_t(kMaxBenchRows) * size_t(n_embd), rng, 0.5f);
    auto pinj = rand_vec(size_t(kMaxBenchRows) * size_t(hc), rng, 1.2f);
    auto sh_fo = rand_vec(size_t(kMaxBenchRows) * size_t(n_embd), rng, 0.5f);
    auto sg = rand_vec(size_t(kMaxBenchRows), rng, 1.2f);
    auto moe_d = rand_vec(size_t(kMaxBenchRows) * size_t(n_used) * size_t(n_embd), rng, 0.4f);
    auto moe_w = rand_vec(size_t(kMaxBenchRows) * size_t(n_used), rng, 0.4f);

    Buffer d_r(r0), d_bo(bo), d_pinj(pinj), d_sh(sh_fo), d_sg(sg), d_md(moe_d), d_mw(moe_w);
    Buffer d_mix(size_t(kMaxBenchRows) * size_t(n_embd) * sizeof(float));
    Buffer d_inj(size_t(kMaxBenchRows) * size_t(hc) * sizeof(float));
    Buffer d_xnh(size_t(kMaxBenchRows) * size_t(hc_dim) * sizeof(uint16_t));
    Buffer d_pss(size_t(kMaxBenchRows) * size_t(hc) * size_t(n_embd / 128) * sizeof(float));

    const double w_bytes = double(wd_one.raw.size() + wu_one.raw.size());
    auto measure_us = [&](auto&& fn) {
        for (int w = 0; w < 8; ++w) fn(w);
        ck(g::stream_synchronize(s));
        double best = 1e30;
        constexpr int reps = 64;
        for (int rd = 0; rd < 3; ++rd) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) fn(i);
            ck(g::stream_synchronize(s));
            const double us = std::chrono::duration<double, std::micro>(
                                  std::chrono::steady_clock::now() - t0).count() / reps;
            best = std::min(best, us);
        }
        return best;
    };

    std::printf("\n=== Apple10 GR v1 vs v3 (down_v3_fast + up_v3a) standalone A/B (n_embd=%d, hc=%d, hc_lr=%d, weights=%.2f MiB) ===\n",
                n_embd, hc, hc_lr, w_bytes / (1024.0 * 1024.0));
    std::printf("%4s | %5s | %8s | %8s | %7s | %9s | %9s\n",
                "rows", "apply", "v1_us", "v3_us", "v1/v3", "v1_GB/s", "v3_GB/s");

    for (bool apply : {false, true}) {
        for (int rows : {4, 8, 12, 15, 16, 24, 32}) {
            auto run_gr = [&](int iter) {
                const int idx = iter % kCopies;
                void* xh = nullptr;
                p::metal_gr_a10_read(
                    8, d_wds[size_t(idx)]->ptr, 0, nullptr, true, 8, d_wus[size_t(idx)]->ptr,
                    d_r.as(),
                    apply ? d_bo.as() : nullptr,
                    apply ? d_pinj.as() : nullptr,
                    d_wns[size_t(idx)]->as(),
                    d_mix.as(), d_inj.as(), &xh,
                    n_embd, hc, hc_lr, rows, eps, s, false);
            };

            double v1_us = 0.0;
            if (rows <= 16) {
                p::metal_gr_a10_v3_set_override(0);
                v1_us = measure_us(run_gr);
            }
            p::metal_gr_a10_v3_set_override(1);
            const double v3_us = measure_us(run_gr);

            if (rows <= 16) {
                std::printf("%4d | %5d | %8.1f | %8.1f | %6.2fx | %9.1f | %9.1f\n",
                            rows, int(apply), v1_us, v3_us, v1_us / v3_us,
                            w_bytes / v1_us / 1e3, w_bytes / v3_us / 1e3);
            } else {
                std::printf("%4d | %5d | %8s | %8.1f | %7s | %9s | %9.1f\n",
                            rows, int(apply), "n/a", v3_us, "n/a", "n/a", w_bytes / v3_us / 1e3);
            }
        }
    }

    std::printf("\n=== Apple10 Norm+Combine Stage A/B (q4_moe_combine+norm_write_h_a0 vs moe_combine_ss+apply_norm_h) ===\n");
    std::printf("%4s | %11s | %11s | %7s\n", "rows", "leg_norm_us", "v3_norm_us", "speedup");
    for (int rows : {4, 8, 12, 15, 16, 24, 32}) {
        const double leg_us = measure_us([&](int iter) {
            const int idx = iter % kCopies;
            p::q4_moe_combine_gr_write(
                d_r.as(), d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(),
                nullptr, nullptr, d_pinj.as(), nullptr, 0, n_embd, n_used, hc, rows, s);
            md::gr_a10_norm_write_h_raw(
                d_r.as(), nullptr, nullptr, d_wns[size_t(idx)]->as(), d_xnh.ptr, n_embd, rows, eps, s);
        });
        const double v3n_us = measure_us([&](int iter) {
            const int idx = iter % kCopies;
            md::gr_a10_moe_combine_gr_write_ss_raw(
                d_r.as(), d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(), d_pinj.as(),
                nullptr, 0, d_pss.as(), n_embd, n_used, rows, s);
            md::gr_a10_apply_norm_h_raw(
                d_r.as(), d_wns[size_t(idx)]->as(), d_pss.as(), d_xnh.ptr, n_embd, rows, eps, s);
        });
        std::printf("%4d | %11.1f | %11.1f | %6.2fx\n", rows, leg_us, v3n_us, leg_us / v3n_us);
    }

    std::printf("\n=== Apple10 End-to-End (moe_combine_gr_write + next-layer gr_read): legacy+v1 vs v3+norm ===\n");
    std::printf("%4s | %11s | %11s | %11s | %7s | %10s\n",
                "rows", "leg_v1_us", "v3_leg_us", "v3_norm_us", "speedup", "norm_GB/s");
    for (int rows : {4, 8, 12, 15, 16, 24, 32}) {
        const double io_bytes =
            w_bytes + double(rows) * double(n_embd) * 4.0 * double(n_used + 1 + 4 * 3);
        double leg_v1_us = 0.0;
        if (rows <= 16) {
            p::metal_gr_a10_v3_set_override(0);
            leg_v1_us = measure_us([&](int iter) {
                const int idx = iter % kCopies;
                void* xh = nullptr;
                p::q4_moe_combine_gr_write(
                    d_r.as(), d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(),
                    nullptr, nullptr, d_pinj.as(), nullptr, 0, n_embd, n_used, hc, rows, s);
                p::metal_gr_a10_read(
                    8, d_wds[size_t(idx)]->ptr, 0, nullptr, true, 8, d_wus[size_t(idx)]->ptr,
                    d_r.as(), nullptr, nullptr, d_wns[size_t(idx)]->as(),
                    d_mix.as(), d_inj.as(), &xh, n_embd, hc, hc_lr, rows, eps, s, false);
            });
        }
        p::metal_gr_a10_v3_set_override(1);
        p::metal_gr_a10_v3_norm_set_override(1);
        const double v3_leg_us = measure_us([&](int iter) {
            const int idx = iter % kCopies;
            void* xh = nullptr;
            p::q4_moe_combine_gr_write(
                d_r.as(), d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(),
                nullptr, nullptr, d_pinj.as(), nullptr, 0, n_embd, n_used, hc, rows, s);
            p::metal_gr_a10_read(
                8, d_wds[size_t(idx)]->ptr, 0, nullptr, true, 8, d_wus[size_t(idx)]->ptr,
                d_r.as(), nullptr, nullptr, d_wns[size_t(idx)]->as(),
                d_mix.as(), d_inj.as(), &xh, n_embd, hc, hc_lr, rows, eps, s, false);
        });
        const double v3_norm_us = measure_us([&](int iter) {
            const int idx = iter % kCopies;
            void* xh = nullptr;
            p::metal_gr_a10_moe_combine_gr_write_ss(
                d_r.as(), d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(), d_pinj.as(),
                nullptr, 0, n_embd, n_used, hc, rows, s);
            p::metal_gr_a10_read(
                8, d_wds[size_t(idx)]->ptr, 0, nullptr, true, 8, d_wus[size_t(idx)]->ptr,
                d_r.as(), nullptr, nullptr, d_wns[size_t(idx)]->as(),
                d_mix.as(), d_inj.as(), &xh, n_embd, hc, hc_lr, rows, eps, s, true);
        });
        if (rows <= 16) {
            std::printf("%4d | %11.1f | %11.1f | %11.1f | %6.2fx | %10.1f\n",
                        rows, leg_v1_us, v3_leg_us, v3_norm_us,
                        leg_v1_us / v3_norm_us, io_bytes / v3_norm_us / 1e3);
        } else {
            std::printf("%4d | %11s | %11.1f | %11.1f | %6.2fx | %10.1f\n",
                        rows, "n/a", v3_leg_us, v3_norm_us,
                        v3_leg_us / v3_norm_us, io_bytes / v3_norm_us / 1e3);
        }
    }
    p::metal_gr_a10_v3_norm_set_override(-1);
    p::metal_gr_a10_v3_set_override(-1);
}

// Apple10 comprehensive parity for gr_a10 v5 (raw Q8_0 & in-place repacked TileQ8_0_K8) vs v3 & FP64 ref.
// Covers rows={1,4,5,8,12,16,24,31,32}, sk={4,8}, need_inj={false,true}, merged & separate w_inj,
// has_prev_ss={false,true}, apply={false,true}, out_xh nonnull/null, hc_dim=8192/1024/512,
// plus auto-detect TileQ8_0_K8 when GR_A10_V5=0 (both all-K8 and mixed raw/K8).
int test_apple10_v5_parity(g::Stream s, int pad_arrive) {
    p::metal_gr_a10_set_v5_gz2_override(0);
    p::metal_gr_a10_set_pad_arrive_override_for_test(pad_arrive);
    p::warm_gr_a10_pipelines();
    struct Spec {
        const char* tag;
        int n_embd;
        int hc_lr;
        int rows;
        int sk;
        bool apply;
        bool has_inject;
        bool separate_inj;
        bool out_inj_nonnull;
        bool want_xh;
        bool use_cached_ss;
        bool force_v5_off_for_k8;
        bool mixed_k8;
        bool force_v3_off_for_k8;
    };

    std::vector<Spec> specs;
    // Full Qwen4 geometry (hc_dim=8192, hc_lr=256) across rows={1,4,5,8,12,16,24,31,32} & sk={8,4}
    for (int r : {1, 4, 5, 8, 12, 16, 24, 31, 32}) {
        specs.push_back({"ne2048_sk8_a0_xh", 2048, 256, r, 8, false, true, false, true, true,  false, false, false, false});
        specs.push_back({"ne2048_sk4_a1_xh", 2048, 256, r, 4, true,  true, false, true, true,  false, false, false, false});
        specs.push_back({"ne2048_sk8_ss_xh", 2048, 256, r, 8, false, true, false, true, true,  true,  false, false, false});
    }
    // Separate w_inj, no inject, null out_inj, null out_xh, sk=4 with part_ss
    specs.push_back({"ne2048_sep_sk8_r8",    2048, 256, 8,  8, false, true,  true,  true,  true,  false, false, false, false});
    specs.push_back({"ne2048_sep_sk4_r24",   2048, 256, 24, 4, true,  true,  true,  true,  true,  false, false, false, false});
    specs.push_back({"ne2048_sep_ss_r31",    2048, 256, 31, 8, false, true,  true,  true,  true,  true,  false, false, false});
    specs.push_back({"ne2048_noinj_sk8_r12", 2048, 256, 12, 8, false, false, false, false, false, false, false, false, false});
    specs.push_back({"ne2048_noinj_sk4_r32", 2048, 256, 32, 4, true,  false, false, false, true,  false, false, false, false});
    specs.push_back({"ne2048_nullinj_r16",   2048, 256, 16, 8, true,  true,  false, false, false, false, false, false, false});
    specs.push_back({"ne2048_sk4_ss_r5",     2048, 256, 5,  4, false, true,  false, true,  true,  true,  false, false, false});
    // Smaller shape (hc_dim=1024, hc_lr=256) and sk=1 shape (hc_dim=512, hc_lr=256)
    specs.push_back({"ne256_sk8_a0_r8",      256,  256, 8,  8, false, true,  false, true,  true,  false, false, false, false});
    specs.push_back({"ne256_sk4_a1_r24",     256,  256, 24, 4, true,  true,  true,  true,  true,  false, false, false, false});
    specs.push_back({"ne256_sk4_noinj_r31",  256,  256, 31, 4, false, false, false, false, false, true,  false, false, false});
    specs.push_back({"ne128_sk1_a1_r16",     128,  256, 16, 8, true,  true,  false, true,  true,  false, false, false, false});
    specs.push_back({"ne128_sk1_sep_r32",    128,  256, 32, 4, false, true,  true,  true,  true,  false, false, false, false});
    // Auto-detect TileQ8_0_K8 when STRATA_METAL_GR_A10_V5=0 (all-K8, mixed raw/K8, AND V3=0 && V5=0 at rows=1 & 24!)
    specs.push_back({"ne2048_autok8_v5off_r8",        2048, 256, 8,  8, false, true, false, true, true, false, true, false, false});
    specs.push_back({"ne2048_autok8_v5off_r24",       2048, 256, 24, 4, true,  true, true,  true, true, false, true, false, false});
    specs.push_back({"ne2048_mixedk8_v5off_r16",      2048, 256, 16, 8, false, true, true,  true, true, false, true, true,  false});
    specs.push_back({"ne2048_autok8_v3off_v5off_r1",  2048, 256, 1,  8, false, true, false, true, true, false, true, false, true});
    specs.push_back({"ne2048_autok8_v3off_v5off_r24", 2048, 256, 24, 4, true,  true, true,  true, true, false, true, false, true});

    constexpr float kRelTol = 3e-3f;
    constexpr float kV3MaxAbsTol = 1e-3f;
    constexpr float kK8VsRawTol = 1e-4f;
    const float eps = 1e-6f;
    const int hc = 4;
    const int n_used = 8;
    int bad = 0;
    int cases_checked = 0;
    float worst_mix_vs_v3 = 0.0f;
    float worst_k8_vs_raw = 0.0f;
    float worst_mix_rel = 0.0f;
    float worst_inj_rel = 0.0f;

    p::metal_gr_a10_v3_set_override(1);
    p::metal_gr_a10_v3_norm_set_override(1);

    std::mt19937 rng(50505u);
    for (const auto& sp : specs) {
        const int hc_dim = hc * sp.n_embd;
        const int down_rows = (sp.has_inject && !sp.separate_inj) ? (sp.hc_lr + hc) : sp.hc_lr;

        auto wd = make_q8_weight(hc_dim, down_rows, rng, 0.08f);
        WeightQ8 wi;
        if (sp.has_inject && sp.separate_inj) wi = make_q8_weight(hc_dim, hc, rng, 0.08f);
        auto wu = make_q8_weight(sp.hc_lr, hc_dim, rng, 0.08f);

        auto r0 = rand_vec(size_t(sp.rows) * size_t(hc_dim), rng, 0.8f);
        auto bo = rand_vec(size_t(sp.rows) * size_t(sp.n_embd), rng, 0.5f);
        auto pinj = rand_vec(size_t(sp.rows) * size_t(hc), rng, 1.2f);
        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;

        auto sh_fo = sp.use_cached_ss ? rand_vec(size_t(sp.rows) * size_t(sp.n_embd), rng, 0.5f) : std::vector<float>{};
        auto sg    = sp.use_cached_ss ? rand_vec(size_t(sp.rows), rng, 1.2f) : std::vector<float>{};
        auto moe_d = sp.use_cached_ss ? rand_vec(size_t(sp.rows) * size_t(n_used) * size_t(sp.n_embd), rng, 0.4f) : std::vector<float>{};
        auto moe_w = sp.use_cached_ss ? rand_vec(size_t(sp.rows) * size_t(n_used), rng, 0.4f) : std::vector<float>{};

        std::vector<float> r_for_ref = r0;
        if (sp.use_cached_ss) {
            for (int t = 0; t < sp.rows; ++t) {
                const double sh_s = sig64(double(sg[size_t(t)]));
                for (int i = 0; i < sp.n_embd; ++i) {
                    double comb = double(sh_fo[size_t(t) * size_t(sp.n_embd) + size_t(i)]) * sh_s;
                    for (int ek = 0; ek < n_used; ++ek) {
                        comb += double(moe_w[size_t(t) * size_t(n_used) + size_t(ek)]) *
                                double(moe_d[(size_t(t) * size_t(n_used) + size_t(ek)) * size_t(sp.n_embd) + size_t(i)]);
                    }
                    for (int c = 0; c < hc; ++c) {
                        const double gw = 2.0 * sig64(double(pinj[size_t(t) * size_t(hc) + size_t(c)]) * 0.25);
                        const size_t idx = (size_t(t) * size_t(hc) + size_t(c)) * size_t(sp.n_embd) + size_t(i);
                        r_for_ref[idx] = float(std::fma(comb, gw, double(r0[idx])));
                    }
                }
            }
        }
        std::vector<float> r_ref, inj_ref, mix_ref;
        run_fp64_gr_ref(r_for_ref, bo, pinj, wn, wd.fp32, wi.fp32, wu.fp32,
                        sp.apply, sp.has_inject, sp.separate_inj,
                        sp.n_embd, hc, sp.hc_lr, sp.rows, eps, r_ref, inj_ref, mix_ref);

        Buffer d_wd_raw(wd.raw.size()), d_wu_raw(wu.raw.size());
        d_wd_raw.put(wd.raw.data(), wd.raw.size());
        d_wu_raw.put(wu.raw.data(), wu.raw.size());
        Buffer d_wi_raw(std::max<size_t>(wi.raw.size(), 64));
        if (!wi.raw.empty()) d_wi_raw.put(wi.raw.data(), wi.raw.size());

        Buffer d_wd_k8(wd.raw.size()), d_wu_k8(wu.raw.size());
        d_wd_k8.put(wd.raw.data(), wd.raw.size());
        d_wu_k8.put(wu.raw.data(), wu.raw.size());
        Buffer d_wi_k8(std::max<size_t>(wi.raw.size(), 64));
        if (!wi.raw.empty()) d_wi_k8.put(wi.raw.data(), wi.raw.size());

        p::repack_q8_0_to_k8_inplace_gpu(d_wd_k8.ptr, hc_dim, down_rows, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wu_k8.ptr, sp.hc_lr, hc_dim, s);
        if (!wi.raw.empty() && !sp.mixed_k8) {
            p::repack_q8_0_to_k8_inplace_gpu(d_wi_k8.ptr, hc_dim, hc, s);
        }
        ck(g::stream_synchronize(s));

        Buffer d_bo(bo), d_pinj(pinj), d_wn(wn);
        Buffer d_sh(std::max<size_t>(sh_fo.size(), 1) * sizeof(float));
        Buffer d_sg(std::max<size_t>(sg.size(), 1) * sizeof(float));
        Buffer d_md(std::max<size_t>(moe_d.size(), 1) * sizeof(float));
        Buffer d_mw(std::max<size_t>(moe_w.size(), 1) * sizeof(float));
        if (sp.use_cached_ss) {
            d_sh.put(sh_fo.data(), sh_fo.size() * sizeof(float));
            d_sg.put(sg.data(), sg.size() * sizeof(float));
            d_md.put(moe_d.data(), moe_d.size() * sizeof(float));
            d_mw.put(moe_w.data(), moe_w.size() * sizeof(float));
        }

        auto run_one = [&](bool use_v3, bool use_v5, bool use_k8,
                           std::vector<float>& out_r, std::vector<float>& out_mix,
                           std::vector<float>& out_inj, std::vector<uint16_t>& out_xh_u16) -> bool {
            p::metal_gr_a10_v3_set_override(use_v3 ? 1 : 0);
            p::metal_gr_a10_set_v5_override(use_v5 ? 1 : 0);
            p::metal_gr_a10_set_v5_sk_override(sp.sk);

            ScopedPlanarPackReg reg_d, reg_u, reg_i;
            const void* wdp = d_wd_raw.ptr;
            const void* wup = d_wu_raw.ptr;
            const void* wip = (sp.has_inject && sp.separate_inj) ? d_wi_raw.ptr : nullptr;
            if (use_k8) {
                wdp = d_wd_k8.ptr;
                reg_d.attach(d_wd_k8.ptr, wd.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, down_rows);
                if (!sp.mixed_k8) {
                    wup = d_wu_k8.ptr;
                    reg_u.attach(d_wu_k8.ptr, wu.raw.size(), p::PlanarPackFormat::Q8_0_K8, sp.hc_lr, hc_dim);
                    if (sp.has_inject && sp.separate_inj) {
                        wip = d_wi_k8.ptr;
                        reg_i.attach(d_wi_k8.ptr, wi.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc);
                    }
                }
            }

            Buffer d_r(r0);
            Buffer d_mix(size_t(sp.rows) * size_t(sp.n_embd) * sizeof(float));
            Buffer d_inj(size_t(sp.rows) * size_t(hc) * sizeof(float));
            ck(g::memset_async(d_mix.ptr, 0xFF, size_t(sp.rows) * size_t(sp.n_embd) * sizeof(float), s));
            ck(g::memset_async(d_inj.ptr, 0xFF, size_t(sp.rows) * size_t(hc) * sizeof(float), s));

            if (sp.use_cached_ss) {
                if (!p::metal_gr_a10_moe_combine_gr_write_ss(
                        d_r.as(), d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(), d_pinj.as(),
                        nullptr, 0, sp.n_embd, n_used, hc, sp.rows, s)) {
                    return false;
                }
            }

            void* xh_ptr = nullptr;
            const bool ok = p::metal_gr_a10_read(
                8, wdp,
                (sp.has_inject && sp.separate_inj) ? 8 : 0,
                wip,
                sp.has_inject,
                8, wup,
                d_r.as(),
                sp.apply ? d_bo.as() : nullptr,
                sp.apply ? d_pinj.as() : nullptr,
                d_wn.as(),
                d_mix.as(),
                (sp.has_inject && sp.out_inj_nonnull) ? d_inj.as() : nullptr,
                sp.want_xh ? &xh_ptr : nullptr,
                sp.n_embd, hc, sp.hc_lr, sp.rows, eps, s,
                sp.use_cached_ss);
            if (!ok) return false;
            ck(g::stream_synchronize(s));

            out_r = d_r.read(r_ref.size());
            out_mix = d_mix.read(mix_ref.size());
            if (sp.has_inject && sp.out_inj_nonnull) out_inj = d_inj.read(inj_ref.size());
            if (sp.want_xh) {
                if (!xh_ptr) return false;
                out_xh_u16.resize(mix_ref.size());
                ck(g::memcpy_sync(out_xh_u16.data(), xh_ptr, out_xh_u16.size() * sizeof(uint16_t), g::kDeviceToHost));
            }
            return true;
        };

        std::vector<float> r_v3, mix_v3, inj_v3;
        std::vector<uint16_t> xh_v3;
        if (!run_one(/*use_v3=*/true, /*use_v5=*/false, /*use_k8=*/false, r_v3, mix_v3, inj_v3, xh_v3)) {
            std::printf("FAIL v5_parity %s r=%d: v3 baseline returned false\n", sp.tag, sp.rows);
            ++bad;
            continue;
        }

        std::vector<float> r_v5r, mix_v5r, inj_v5r;
        std::vector<uint16_t> xh_v5r;
        if (!run_one(/*use_v3=*/true, /*use_v5=*/true, /*use_k8=*/false, r_v5r, mix_v5r, inj_v5r, xh_v5r)) {
            std::printf("FAIL v5_parity %s r=%d: v5 raw returned false\n", sp.tag, sp.rows);
            ++bad;
            continue;
        }

        std::vector<float> r_v5k, mix_v5k, inj_v5k;
        std::vector<uint16_t> xh_v5k;
        if (!run_one(/*use_v3=*/!sp.force_v3_off_for_k8, /*use_v5=*/!sp.force_v5_off_for_k8, /*use_k8=*/true,
                     r_v5k, mix_v5k, inj_v5k, xh_v5k)) {
            std::printf("FAIL v5_parity %s r=%d: v5 K8 (v3_off=%d v5_off=%d) returned false\n",
                        sp.tag, sp.rows, int(sp.force_v3_off_for_k8), int(sp.force_v5_off_for_k8));
            ++bad;
            continue;
        }

        auto check_mode = [&](const char* lbl, const std::vector<float>& got_r,
                              const std::vector<float>& got_mix, const std::vector<float>& got_inj,
                              const std::vector<uint16_t>& got_xh) {
            auto er = eval_l2_err(got_r, r_ref);
            auto em_fp64 = eval_l2_err(got_mix, mix_ref);
            auto em_v3 = eval_l2_err(got_mix, mix_v3);
            worst_mix_rel = std::max(worst_mix_rel, em_fp64.rel_err);
            worst_mix_vs_v3 = std::max(worst_mix_vs_v3, em_v3.max_abs);
            if (!er.finite || er.max_abs > 1e-4f) {
                std::printf("FAIL %s %s r=%d sk=%d r_io: max_abs=%g\n", lbl, sp.tag, sp.rows, sp.sk, er.max_abs);
                ++bad;
            }
            if (!em_fp64.finite || em_fp64.rel_err >= kRelTol || !em_v3.finite || em_v3.max_abs > kV3MaxAbsTol) {
                std::printf("FAIL %s %s r=%d sk=%d mix: vs_fp64 rel=%.3e max=%g | vs_v3 max=%g\n",
                            lbl, sp.tag, sp.rows, sp.sk, em_fp64.rel_err, em_fp64.max_abs, em_v3.max_abs);
                ++bad;
            }
            if (sp.has_inject && sp.out_inj_nonnull) {
                auto ei_fp64 = eval_l2_err(got_inj, inj_ref);
                auto ei_v3 = eval_l2_err(got_inj, inj_v3);
                worst_inj_rel = std::max(worst_inj_rel, ei_fp64.rel_err);
                if (!ei_fp64.finite || ei_fp64.rel_err >= kRelTol || !ei_v3.finite || ei_v3.rel_err >= kRelTol) {
                    std::printf("FAIL %s %s r=%d sk=%d inj: vs_fp64 rel=%.3e | vs_v3 rel=%.3e max=%g\n",
                                lbl, sp.tag, sp.rows, sp.sk, ei_fp64.rel_err, ei_v3.rel_err, ei_v3.max_abs);
                    ++bad;
                }
            }
            if (sp.want_xh) {
                int xh_bad = 0;
                for (size_t i = 0; i < mix_ref.size(); ++i) {
                    const uint16_t exp_u16 = ggml_fp32_to_fp16(std::clamp(got_mix[i], -65504.0f, 65504.0f));
                    if (got_xh[i] != exp_u16) ++xh_bad;
                }
                if (xh_bad > 0) {
                    std::printf("FAIL %s %s r=%d sk=%d out_xh: round_mis=%d\n", lbl, sp.tag, sp.rows, sp.sk, xh_bad);
                    ++bad;
                }
            }
        };

        check_mode("v5_raw", r_v5r, mix_v5r, inj_v5r, xh_v5r);
        check_mode("v5_k8",  r_v5k, mix_v5k, inj_v5k, xh_v5k);

        // Cross-check K8 vs raw directly (must agree within 1e-4!).
        auto em_kr = eval_l2_err(mix_v5k, mix_v5r);
        worst_k8_vs_raw = std::max(worst_k8_vs_raw, em_kr.max_abs);
        if (!em_kr.finite || em_kr.max_abs > kK8VsRawTol) {
            std::printf("FAIL v5_k8_vs_raw %s r=%d sk=%d mix: max_abs=%g\n", sp.tag, sp.rows, sp.sk, em_kr.max_abs);
            ++bad;
        }
        if (sp.has_inject && sp.out_inj_nonnull) {
            auto ei_kr = eval_l2_err(inj_v5k, inj_v5r);
            worst_k8_vs_raw = std::max(worst_k8_vs_raw, ei_kr.max_abs);
            if (!ei_kr.finite || ei_kr.max_abs > kK8VsRawTol) {
                std::printf("FAIL v5_k8_vs_raw %s r=%d sk=%d inj: max_abs=%g\n", sp.tag, sp.rows, sp.sk, ei_kr.max_abs);
                ++bad;
            }
        }
        ++cases_checked;
    }

    p::metal_gr_a10_set_pad_arrive_override_for_test(-1);
    p::metal_gr_a10_set_v5_sk_override(-1);
    p::metal_gr_a10_set_v5_override(-1);
    p::metal_gr_a10_v3_norm_set_override(-1);
    p::metal_gr_a10_v3_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 gr_a10 v5 full parity (pad_arrive=%d, %d x2 raw+K8 cases, rows=1..32, sk=4/8, auto-K8, part_ss, out_xh): "
                    "worst mix_vs_v3=%.3e k8_vs_raw=%.3e mix_rel=%.3e inj_rel=%.3e\n",
                    pad_arrive, cases_checked, worst_mix_vs_v3, worst_k8_vs_raw, worst_mix_rel, worst_inj_rel);
    }
    return bad;
}

// 1000-iteration Split-K stress test for gr_a10 v5 (raw Q8_0 & TileQ8_0_K8, sk=4 & sk=8, m16 & m32, pad_arrive=0/1).
int test_apple10_v5_splitk_stress(g::Stream s, bool use_k8, int sk, int rows, int pad_arrive) {
    constexpr int kIters = 1000;
    constexpr int kSeeds = 32;
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr float eps = 1e-6f;
    const char* fmt_lbl = use_k8 ? "Q8_0_K8" : "raw_Q8_0";

    p::metal_gr_a10_v3_set_override(1);
    p::metal_gr_a10_set_v5_override(1);
    p::metal_gr_a10_set_v5_sk_override(sk);
    p::metal_gr_a10_set_v5_gz2_override(0);
    p::metal_gr_a10_set_pad_arrive_override_for_test(pad_arrive);
    p::warm_gr_a10_pipelines();

    std::mt19937 rng(9500u + uint32_t(rows) * 17u + uint32_t(sk) * 3u + (use_k8 ? 1u : 0u));
    auto wd = make_q8_weight(hc_dim, hc_lr + hc, rng);
    auto wu = make_q8_weight(hc_lr, hc_dim, rng);
    auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
    for (float& v : wn) v += 1.0f;

    Buffer d_wd(wd.raw.size()), d_wu(wu.raw.size()), d_wn(wn);
    d_wd.put(wd.raw.data(), wd.raw.size());
    d_wu.put(wu.raw.data(), wu.raw.size());
    ScopedPlanarPackReg reg_d, reg_u;
    if (use_k8) {
        p::repack_q8_0_to_k8_inplace_gpu(d_wd.ptr, hc_dim, hc_lr + hc, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wu.ptr, hc_lr, hc_dim, s);
        ck(g::stream_synchronize(s));
        reg_d.attach(d_wd.ptr, wd.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
        reg_u.attach(d_wu.ptr, wu.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);
    }

    const size_t r_elems = size_t(rows) * size_t(hc_dim);
    const size_t m_elems = size_t(rows) * size_t(n_embd);
    const size_t i_elems = size_t(rows) * size_t(hc);

    std::vector<std::vector<float>> ref_mix(kSeeds), ref_inj(kSeeds);
    Buffer d_r_pool(size_t(kSeeds) * r_elems * sizeof(float));
    for (int k_idx = 0; k_idx < kSeeds; ++k_idx) {
        auto r0 = rand_vec(r_elems, rng, 0.8f);
        ck(g::memcpy_sync(d_r_pool.as() + size_t(k_idx) * r_elems, r0.data(), r_elems * sizeof(float), g::kHostToDevice));
        std::vector<float> r_unused;
        run_fp64_gr_ref(r0, {}, {}, wn, wd.fp32, {}, wu.fp32,
                        false, true, false, n_embd, hc, hc_lr, rows, eps,
                        r_unused, ref_inj[size_t(k_idx)], ref_mix[size_t(k_idx)]);
    }

    Buffer d_mix_all(size_t(kIters) * m_elems * sizeof(float));
    Buffer d_inj_all(size_t(kIters) * i_elems * sizeof(float));
    ck(g::memset_async(d_mix_all.ptr, 0xFF, size_t(kIters) * m_elems * sizeof(float), s));
    ck(g::memset_async(d_inj_all.ptr, 0xFF, size_t(kIters) * i_elems * sizeof(float), s));

    int bad = 0;
    for (int it = 0; it < kIters; ++it) {
        float* r_in = d_r_pool.as() + size_t(it % kSeeds) * r_elems;
        float* m_out = d_mix_all.as() + size_t(it) * m_elems;
        float* i_out = d_inj_all.as() + size_t(it) * i_elems;
        void* xh = nullptr;
        if (!p::metal_gr_a10_read(8, d_wd.ptr, 0, nullptr, true, 8, d_wu.ptr,
                                  r_in, nullptr, nullptr, d_wn.as(), m_out, i_out, &xh,
                                  n_embd, hc, hc_lr, rows, eps, s)) {
            std::printf("FAIL v5 splitk_stress (%s sk=%d rows=%d) iter=%d: returned false\n",
                        fmt_lbl, sk, rows, it);
            ++bad;
            break;
        }
    }
    ck(g::stream_synchronize(s));

    if (bad == 0) {
        auto got_mix_all = d_mix_all.read(size_t(kIters) * m_elems);
        auto got_inj_all = d_inj_all.read(size_t(kIters) * i_elems);
        float worst_mix = 0.0f, worst_inj = 0.0f;
        for (int it = 0; it < kIters; ++it) {
            const int seed_id = it % kSeeds;
            const float* gm = got_mix_all.data() + size_t(it) * m_elems;
            const float* gi = got_inj_all.data() + size_t(it) * i_elems;
            if (it < kSeeds) {
                std::vector<float> vm(gm, gm + m_elems), vi(gi, gi + i_elems);
                auto em = eval_l2_err(vm, ref_mix[size_t(seed_id)]);
                auto ei = eval_l2_err(vi, ref_inj[size_t(seed_id)]);
                worst_mix = std::max(worst_mix, em.rel_err);
                worst_inj = std::max(worst_inj, ei.rel_err);
                if (!em.finite || em.rel_err >= 3e-3f || !ei.finite || ei.rel_err >= 3e-3f) {
                    std::printf("FAIL v5 splitk_stress (%s sk=%d rows=%d) seed=%d: mix=%.3e inj=%.3e\n",
                                fmt_lbl, sk, rows, seed_id, em.rel_err, ei.rel_err);
                    ++bad;
                }
            } else {
                const float* bm = got_mix_all.data() + size_t(seed_id) * m_elems;
                const float* bi = got_inj_all.data() + size_t(seed_id) * i_elems;
                if (std::memcmp(gm, bm, m_elems * sizeof(float)) != 0 ||
                    std::memcmp(gi, bi, i_elems * sizeof(float)) != 0) {
                    std::printf("FAIL v5 splitk_stress (%s sk=%d rows=%d) iter=%d: nondeterministic output\n",
                                fmt_lbl, sk, rows, it);
                    ++bad;
                    if (bad >= 5) break;
                }
            }
        }
        if (pad_arrive != 0 && md::gr_a10_down_arrive_stride() != 32u) {
            std::printf("FAIL v5 splitk_stress (%s sk=%d rows=%d pad=%d): arrive_stride=%u (expected 32)\n",
                        fmt_lbl, sk, rows, pad_arrive, md::gr_a10_down_arrive_stride());
            ++bad;
        }
        if (!md::gr_a10_down_arrive_ptr() || !md::gr_a10_down_arrive_all_zero()) {
            std::printf("FAIL v5 splitk_stress (%s sk=%d rows=%d pad=%d): down_arrive counter non-zero or null\n",
                        fmt_lbl, sk, rows, pad_arrive);
            ++bad;
        }
        if (bad == 0) {
            std::printf("PASS Apple10 1000-iter v5 Split-K stress (%s, sk=%d, rows=%d, pad=%d, stride=%u, worst mix=%.3e inj=%.3e, all counters == 0)\n",
                        fmt_lbl, sk, rows, pad_arrive, md::gr_a10_down_arrive_stride(), worst_mix, worst_inj);
        }
    }

    p::metal_gr_a10_set_pad_arrive_override_for_test(-1);
    p::metal_gr_a10_set_v5_sk_override(-1);
    p::metal_gr_a10_set_v5_override(-1);
    p::metal_gr_a10_v3_set_override(-1);
    return bad;
}

// Apple10 ICB Graph capture (>= 12 dispatches: 3-step chain with ParallelScope) & 3x bitwise-identical replay for v5.
int test_apple10_v5_graph_replay(g::Stream s, bool use_k8, int sk, bool with_moe_ss, int pad_arrive) {
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr int n_used = 8;
    constexpr int rows = 24;
    constexpr float eps = 1e-6f;
    const char* fmt_lbl = use_k8 ? "Q8_0_K8" : "raw_Q8_0";

    p::metal_gr_a10_v3_set_override(1);
    p::metal_gr_a10_v3_norm_set_override(1);
    p::metal_gr_a10_set_v5_override(1);
    p::metal_gr_a10_set_v5_sk_override(sk);
    p::metal_gr_a10_set_v5_gz2_override(0);
    p::metal_gr_a10_set_pad_arrive_override_for_test(pad_arrive);
    p::warm_gr_a10_pipelines();

    std::mt19937 rng(8900u + uint32_t(sk) * 11u + (use_k8 ? 1u : 0u) + (with_moe_ss ? 2u : 0u));
    auto wd0 = make_q8_weight(hc_dim, hc_lr + hc, rng);
    auto wu0 = make_q8_weight(hc_lr, hc_dim, rng);
    auto wd1 = make_q8_weight(hc_dim, hc_lr + hc, rng);
    auto wu1 = make_q8_weight(hc_lr, hc_dim, rng);
    auto wn0 = rand_vec(size_t(hc_dim), rng, 0.2f);
    auto wn1 = rand_vec(size_t(hc_dim), rng, 0.2f);
    for (float& v : wn0) v += 1.0f;
    for (float& v : wn1) v += 1.0f;

    auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 0.7f);
    auto ao = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.4f);
    auto sh_fo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.4f);
    auto sg = rand_vec(size_t(rows), rng, 1.1f);
    auto moe_d = rand_vec(size_t(rows) * size_t(n_used) * size_t(n_embd), rng, 0.35f);
    auto moe_w = rand_vec(size_t(rows) * size_t(n_used), rng, 0.35f);

    Buffer d_wd0(wd0.raw.size()), d_wu0(wu0.raw.size());
    Buffer d_wd1(wd1.raw.size()), d_wu1(wu1.raw.size());
    d_wd0.put(wd0.raw.data(), wd0.raw.size());
    d_wu0.put(wu0.raw.data(), wu0.raw.size());
    d_wd1.put(wd1.raw.data(), wd1.raw.size());
    d_wu1.put(wu1.raw.data(), wu1.raw.size());
    ScopedPlanarPackReg reg_d0, reg_u0, reg_d1, reg_u1;
    if (use_k8) {
        p::repack_q8_0_to_k8_inplace_gpu(d_wd0.ptr, hc_dim, hc_lr + hc, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wu0.ptr, hc_lr, hc_dim, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wd1.ptr, hc_dim, hc_lr + hc, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wu1.ptr, hc_lr, hc_dim, s);
        ck(g::stream_synchronize(s));
        reg_d0.attach(d_wd0.ptr, wd0.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
        reg_u0.attach(d_wu0.ptr, wu0.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);
        reg_d1.attach(d_wd1.ptr, wd1.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
        reg_u1.attach(d_wu1.ptr, wu1.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);
    }

    Buffer d_wn0(wn0), d_wn1(wn1), d_ao(ao), d_sh(sh_fo), d_sg(sg), d_md(moe_d), d_mw(moe_w);
    const size_t r_elems = size_t(rows) * size_t(hc_dim);
    const size_t m_elems = size_t(rows) * size_t(n_embd);
    const size_t i_elems = size_t(rows) * size_t(hc);

    Buffer d_r_dir(r0), d_r_grp(r0);
    Buffer d_mix_dir(m_elems * sizeof(float)), d_mix_grp(m_elems * sizeof(float));
    Buffer d_inja_dir(i_elems * sizeof(float)), d_injf_dir(i_elems * sizeof(float));
    Buffer d_inja_grp(i_elems * sizeof(float)), d_injf_grp(i_elems * sizeof(float));

    void* xh_dir = nullptr;
    void* xh_grp = nullptr;
    auto run_chain = [&](Buffer& dr, Buffer& dmix, Buffer& dinja, Buffer& dinjf, void** xh_out) -> bool {
        void* x0 = nullptr;
        void* x1 = nullptr;
        bool ok1 = p::metal_gr_a10_read(8, d_wd0.ptr, 0, nullptr, true, 8, d_wu0.ptr,
                                        dr.as(), nullptr, nullptr, d_wn0.as(),
                                        dmix.as(), dinja.as(), &x0,
                                        n_embd, hc, hc_lr, rows, eps, s, false);
        bool ok2 = p::metal_gr_a10_read(8, d_wd1.ptr, 0, nullptr, true, 8, d_wu1.ptr,
                                        dr.as(), d_ao.as(), dinja.as(), d_wn1.as(),
                                        dmix.as(), dinjf.as(), &x1,
                                        n_embd, hc, hc_lr, rows, eps, s, false);
        bool ok3 = false;
        if (with_moe_ss) {
            bool ok_ss = p::metal_gr_a10_moe_combine_gr_write_ss(
                dr.as(), d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(), dinjf.as(),
                nullptr, 0, n_embd, n_used, hc, rows, s);
            ok3 = ok_ss && p::metal_gr_a10_read(8, d_wd0.ptr, 0, nullptr, true, 8, d_wu0.ptr,
                                                dr.as(), nullptr, nullptr, d_wn0.as(),
                                                dmix.as(), dinja.as(), xh_out,
                                                n_embd, hc, hc_lr, rows, eps, s, true);
        } else {
            ok3 = p::metal_gr_a10_read(8, d_wd0.ptr, 0, nullptr, true, 8, d_wu0.ptr,
                                       dr.as(), d_sh.as(), dinjf.as(), d_wn0.as(),
                                       dmix.as(), dinja.as(), xh_out,
                                       n_embd, hc, hc_lr, rows, eps, s, false);
        }
        return ok1 && ok2 && ok3 && x0 != nullptr && x1 != nullptr && *xh_out != nullptr;
    };

    int bad = 0;
    ck(g::memset_async(d_mix_dir.ptr, 0xFF, m_elems * sizeof(float), s));
    if (!run_chain(d_r_dir, d_mix_dir, d_inja_dir, d_injf_dir, &xh_dir)) {
        std::printf("FAIL v5 graph_replay (%s sk=%d ss=%d): eager failed\n", fmt_lbl, sk, int(with_moe_ss));
        bad = 1;
    } else {
        ck(g::stream_synchronize(s));
        auto eager_r = d_r_dir.read(r_elems);
        auto eager_mix = d_mix_dir.read(m_elems);
        auto eager_inja = d_inja_dir.read(i_elems);
        auto eager_injf = d_injf_dir.read(i_elems);
        std::vector<uint16_t> eager_xh(m_elems);
        ck(g::memcpy_sync(eager_xh.data(), xh_dir, m_elems * sizeof(uint16_t), g::kDeviceToHost));

        g::Graph gr{};
        ck(g::begin_capture(s));
        const bool cap_ok = run_chain(d_r_grp, d_mix_grp, d_inja_grp, d_injf_grp, &xh_grp);
        ck(g::end_capture(s, &gr));
        if (!cap_ok) {
            g::graph_destroy(gr);
            std::printf("FAIL v5 graph_replay (%s sk=%d ss=%d): capture failed\n", fmt_lbl, sk, int(with_moe_ss));
            bad = 1;
        } else {
            // Zeroed scratch inputs for clobbering GrA10Scratch::part_ss before each with_moe_ss replay.
            Buffer d_r_zero(with_moe_ss ? r_elems * sizeof(float) : 64);
            Buffer d_sh_zero(with_moe_ss ? m_elems * sizeof(float) : 64);
            Buffer d_sg_zero(with_moe_ss ? size_t(rows) * sizeof(float) : 64);
            Buffer d_md_zero(with_moe_ss ? size_t(rows) * size_t(n_used) * size_t(n_embd) * sizeof(float) : 64);
            Buffer d_mw_zero(with_moe_ss ? size_t(rows) * size_t(n_used) * sizeof(float) : 64);
            Buffer d_pinj_zero(with_moe_ss ? i_elems * sizeof(float) : 64);
            if (with_moe_ss) {
                ck(g::memset_async(d_sh_zero.ptr, 0, m_elems * sizeof(float), s));
                ck(g::memset_async(d_sg_zero.ptr, 0, size_t(rows) * sizeof(float), s));
                ck(g::memset_async(d_md_zero.ptr, 0, size_t(rows) * size_t(n_used) * size_t(n_embd) * sizeof(float), s));
                ck(g::memset_async(d_mw_zero.ptr, 0, size_t(rows) * size_t(n_used) * sizeof(float), s));
                ck(g::memset_async(d_pinj_zero.ptr, 0, i_elems * sizeof(float), s));
            }
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));
            for (int rep = 0; rep < 3; ++rep) {
                if (with_moe_ss) {
                    // Overwrite GrA10Scratch::part_ss with zeros before each ICB replay so replay
                    // cannot silently reuse stale part_ss left by eager execution or a prior replay.
                    ck(g::memset_async(d_r_zero.ptr, 0, r_elems * sizeof(float), s));
                    if (!p::metal_gr_a10_moe_combine_gr_write_ss(
                            d_r_zero.as(), d_sh_zero.as(), d_sg_zero.as(), d_md_zero.as(), d_mw_zero.as(), d_pinj_zero.as(),
                            nullptr, 0, n_embd, n_used, hc, rows, s)) {
                        std::printf("FAIL v5 graph_replay (%s sk=%d ss=1) rep=%d: part_ss clobber failed\n",
                                    fmt_lbl, sk, rep);
                        ++bad;
                    }
                }
                d_r_grp.put(r0.data(), r_elems * sizeof(float));
                ck(g::memset_async(d_mix_grp.ptr, 0xFF, m_elems * sizeof(float), s));
                ck(g::memset_async(d_inja_grp.ptr, 0xFF, i_elems * sizeof(float), s));
                ck(g::memset_async(d_injf_grp.ptr, 0xFF, i_elems * sizeof(float), s));
                ck(g::memset_async(xh_grp, 0xFF, m_elems * sizeof(uint16_t), s));
                ck(g::graph_launch(ex, s));
                ck(g::stream_synchronize(s));

                auto got_r = d_r_grp.read(r_elems);
                auto got_mix = d_mix_grp.read(m_elems);
                auto got_inja = d_inja_grp.read(i_elems);
                auto got_injf = d_injf_grp.read(i_elems);
                std::vector<uint16_t> got_xh(m_elems);
                ck(g::memcpy_sync(got_xh.data(), xh_grp, m_elems * sizeof(uint16_t), g::kDeviceToHost));

                if (std::memcmp(got_r.data(), eager_r.data(), r_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_mix.data(), eager_mix.data(), m_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_inja.data(), eager_inja.data(), i_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_injf.data(), eager_injf.data(), i_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_xh.data(), eager_xh.data(), m_elems * sizeof(uint16_t)) != 0) {
                    std::printf("FAIL v5 graph_replay (%s sk=%d ss=%d) rep=%d: not bitwise identical to eager\n",
                                fmt_lbl, sk, int(with_moe_ss), rep);
                    ++bad;
                }
            }
            if (!md::gr_a10_down_arrive_all_zero()) {
                std::printf("FAIL v5 graph_replay (%s sk=%d pad=%d): down_arrive counter non-zero\n",
                            fmt_lbl, sk, pad_arrive);
                ++bad;
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }
    }

    p::metal_gr_a10_set_pad_arrive_override_for_test(-1);
    p::metal_gr_a10_set_v5_sk_override(-1);
    p::metal_gr_a10_set_v5_override(-1);
    p::metal_gr_a10_v3_norm_set_override(-1);
    p::metal_gr_a10_v3_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 ICB Graph capture & 3x replay (v5 %s, sk=%d, ss=%d, pad=%d, rows=%d, bitwise identical, counters==0)\n",
                    fmt_lbl, sk, int(with_moe_ss), pad_arrive, rows);
    }
    return bad;
}

// SLC-cold (>= 160 MiB rotating GR weights) A/B bench: v3 raw vs v5 raw (sk=8,4) vs v5 Q8_0_K8 (sk=8,4).
int run_apple10_v5_cold_bench(g::Stream s) {
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr int n_out = hc_lr + hc;
    constexpr int kCopies = 40;  // 40 * 4.283 MiB = 171.3 MiB >= 160 MiB SLC-cold rotation
    constexpr int kMaxBenchRows = 32;
    constexpr float eps = 1e-6f;

    std::mt19937 rng(51515u);
    auto wd_one = make_q8_weight(hc_dim, n_out, rng);
    auto wu_one = make_q8_weight(hc_lr, hc_dim, rng);
    auto wn_one = rand_vec(size_t(hc_dim), rng, 0.25f);
    for (float& v : wn_one) v += 1.0f;

    std::vector<std::unique_ptr<Buffer>> d_wds, d_wus, d_wns;
    d_wds.reserve(kCopies);
    d_wus.reserve(kCopies);
    d_wns.reserve(kCopies);
    for (int i = 0; i < kCopies; ++i) {
        auto bd = std::make_unique<Buffer>(wd_one.raw.size());
        bd->put(wd_one.raw.data(), wd_one.raw.size());
        d_wds.push_back(std::move(bd));
        auto bu = std::make_unique<Buffer>(wu_one.raw.size());
        bu->put(wu_one.raw.data(), wu_one.raw.size());
        d_wus.push_back(std::move(bu));
        d_wns.push_back(std::make_unique<Buffer>(wn_one));
    }

    auto r0 = rand_vec(size_t(kMaxBenchRows) * size_t(hc_dim), rng, 0.8f);
    auto bo = rand_vec(size_t(kMaxBenchRows) * size_t(n_embd), rng, 0.5f);
    auto pinj = rand_vec(size_t(kMaxBenchRows) * size_t(hc), rng, 1.2f);
    Buffer d_r(r0), d_bo(bo), d_pinj(pinj);
    Buffer d_mix(size_t(kMaxBenchRows) * size_t(n_embd) * sizeof(float));
    Buffer d_inj(size_t(kMaxBenchRows) * size_t(hc) * sizeof(float));

    const double w_bytes = double(wd_one.raw.size() + wu_one.raw.size());
    const double total_mib = (w_bytes * double(kCopies)) / (1024.0 * 1024.0);
    int bad = 0;
    auto measure_us = [&](const char* lbl, int rows, auto&& fn) {
        for (int w = 0; w < kCopies; ++w) {
            if (!fn(w)) {
                std::printf("FAIL v5_cold_bench (%s M=%d): metal_gr_a10_read returned false during warmup iter=%d\n",
                            lbl, rows, w);
                ++bad;
                return 0.0;
            }
        }
        ck(g::stream_synchronize(s));
        double best = 1e30;
        constexpr int reps = kCopies * 2;
        for (int rd = 0; rd < 3; ++rd) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) {
                if (!fn(i)) {
                    std::printf("FAIL v5_cold_bench (%s M=%d): metal_gr_a10_read returned false during timed rd=%d iter=%d\n",
                                lbl, rows, rd, i);
                    ++bad;
                    return 0.0;
                }
            }
            ck(g::stream_synchronize(s));
            const double us = std::chrono::duration<double, std::micro>(
                                  std::chrono::steady_clock::now() - t0).count() / reps;
            best = std::min(best, us);
        }
        return best;
    };

    const int bench_rows[] = {4, 8, 12, 16, 28, 32};
    constexpr size_t kN = std::size(bench_rows);
    double v3_us[kN]{};
    double v5r8_p0[kN]{}, v5r8_p1[kN]{}, v5r4_p0[kN]{}, v5r4_p1[kN]{};
    double v5k8_p0[kN]{}, v5k8_p1[kN]{}, v5k4_p0[kN]{}, v5k4_p1[kN]{};

    p::metal_gr_a10_v3_set_override(1);
    p::metal_gr_a10_v3_norm_set_override(1);

    for (size_t ri = 0; ri < kN && bad == 0; ++ri) {
        const int rows = bench_rows[ri];
        auto run_gr = [&](int iter) -> bool {
            const int idx = iter % kCopies;
            void* xh = nullptr;
            return p::metal_gr_a10_read(
                8, d_wds[size_t(idx)]->ptr, 0, nullptr, true, 8, d_wus[size_t(idx)]->ptr,
                d_r.as(), d_bo.as(), d_pinj.as(), d_wns[size_t(idx)]->as(),
                d_mix.as(), d_inj.as(), &xh, n_embd, hc, hc_lr, rows, eps, s, false);
        };
        p::metal_gr_a10_set_v5_override(0);
        p::metal_gr_a10_set_pad_arrive_override_for_test(0);
        v3_us[ri] = measure_us("v3_raw", rows, run_gr);
        if (bad) break;
        p::metal_gr_a10_set_v5_override(1);
        p::metal_gr_a10_set_v5_sk_override(8);
        p::metal_gr_a10_set_pad_arrive_override_for_test(0);
        v5r8_p0[ri] = measure_us("v5_raw_sk8_p0", rows, run_gr);
        if (bad) break;
        p::metal_gr_a10_set_pad_arrive_override_for_test(1);
        v5r8_p1[ri] = measure_us("v5_raw_sk8_p1", rows, run_gr);
        if (bad) break;
        p::metal_gr_a10_set_v5_sk_override(4);
        p::metal_gr_a10_set_pad_arrive_override_for_test(0);
        v5r4_p0[ri] = measure_us("v5_raw_sk4_p0", rows, run_gr);
        if (bad) break;
        p::metal_gr_a10_set_pad_arrive_override_for_test(1);
        v5r4_p1[ri] = measure_us("v5_raw_sk4_p1", rows, run_gr);
    }

    // Repack all 40 weight copies in-place on GPU to TileQ8_0_K8 (0 extra VRAM) and register.
    std::vector<std::unique_ptr<ScopedPlanarPackReg>> regs;
    if (bad == 0) {
        regs.reserve(kCopies * 2);
        for (int i = 0; i < kCopies; ++i) {
            p::repack_q8_0_to_k8_inplace_gpu(d_wds[size_t(i)]->ptr, hc_dim, n_out, s);
            p::repack_q8_0_to_k8_inplace_gpu(d_wus[size_t(i)]->ptr, hc_lr, hc_dim, s);
            regs.push_back(std::make_unique<ScopedPlanarPackReg>(
                d_wds[size_t(i)]->ptr, wd_one.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, n_out));
            regs.push_back(std::make_unique<ScopedPlanarPackReg>(
                d_wus[size_t(i)]->ptr, wu_one.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim));
        }
        ck(g::stream_synchronize(s));

        p::metal_gr_a10_set_v5_override(1);
        for (size_t ri = 0; ri < kN && bad == 0; ++ri) {
            const int rows = bench_rows[ri];
            auto run_gr = [&](int iter) -> bool {
                const int idx = iter % kCopies;
                void* xh = nullptr;
                return p::metal_gr_a10_read(
                    8, d_wds[size_t(idx)]->ptr, 0, nullptr, true, 8, d_wus[size_t(idx)]->ptr,
                    d_r.as(), d_bo.as(), d_pinj.as(), d_wns[size_t(idx)]->as(),
                    d_mix.as(), d_inj.as(), &xh, n_embd, hc, hc_lr, rows, eps, s, false);
            };
            p::metal_gr_a10_set_v5_sk_override(8);
            p::metal_gr_a10_set_pad_arrive_override_for_test(0);
            v5k8_p0[ri] = measure_us("v5_k8_sk8_p0", rows, run_gr);
            if (bad) break;
            p::metal_gr_a10_set_pad_arrive_override_for_test(1);
            v5k8_p1[ri] = measure_us("v5_k8_sk8_p1", rows, run_gr);
            if (bad) break;
            p::metal_gr_a10_set_v5_sk_override(4);
            p::metal_gr_a10_set_pad_arrive_override_for_test(0);
            v5k4_p0[ri] = measure_us("v5_k8_sk4_p0", rows, run_gr);
            if (bad) break;
            p::metal_gr_a10_set_pad_arrive_override_for_test(1);
            v5k4_p1[ri] = measure_us("v5_k8_sk4_p1", rows, run_gr);
        }
    }

    if (bad == 0) {
        std::printf("\n=== Apple10 SLC-Cold GR v5 PAD_ARRIVE=0 vs 1 A/B (%.1f MiB rotating, n_embd=%d, hc=%d, hc_lr=%d, apply=1) ===\n",
                    total_mib, n_embd, hc, hc_lr);
        std::printf("%4s | %8s | %9s | %9s | %9s | %9s | %9s | %9s | %9s | %9s\n",
                    "M", "v3_raw", "r_sk8_p0", "r_sk8_p1", "r_sk4_p0", "r_sk4_p1",
                    "k8_sk8p0", "k8_sk8p1", "k8_sk4p0", "k8_sk4p1");
        for (size_t ri = 0; ri < kN; ++ri) {
            std::printf("%4d | %7.1fus | %8.1fus | %8.1fus | %8.1fus | %8.1fus | %8.1fus | %8.1fus | %8.1fus | %8.1fus\n",
                        bench_rows[ri], v3_us[ri],
                        v5r8_p0[ri], v5r8_p1[ri], v5r4_p0[ri], v5r4_p1[ri],
                        v5k8_p0[ri], v5k8_p1[ri], v5k4_p0[ri], v5k4_p1[ri]);
        }
    }

    p::metal_gr_a10_set_v5_gz2_override(-1);
    p::metal_gr_a10_set_pad_arrive_override_for_test(-1);
    p::metal_gr_a10_set_v5_sk_override(-1);
    p::metal_gr_a10_set_v5_override(-1);
    p::metal_gr_a10_v3_norm_set_override(-1);
    p::metal_gr_a10_v3_set_override(-1);
    return bad;
}

int test_apple10_v5_gz2_parity(g::Stream s, int pad_arrive) {
    p::metal_gr_a10_v3_set_override(1);
    p::metal_gr_a10_v3_norm_set_override(1);
    p::metal_gr_a10_set_v5_override(1);
    p::metal_gr_a10_set_v5_gz2_override(1);
    p::metal_gr_a10_set_pad_arrive_override_for_test(pad_arrive);
    p::warm_gr_a10_pipelines();

    int bad = 0;
    int checks = 0;
    const size_t scratch_bytes_before = md::gr_a10_scratch_allocated_bytes();
    if (pad_arrive != 0) {
        if (md::gr_a10_down_arrive_tiles() != 32u || md::gr_a10_down_arrive_stride() != 32u) {
            std::printf("FAIL v5_gz2 pad=1: arrive_tiles=%u (want 32) stride=%u (want 32)\n",
                        md::gr_a10_down_arrive_tiles(), md::gr_a10_down_arrive_stride());
            ++bad;
        }
    } else if (md::gr_a10_down_arrive_stride() < 1u || md::gr_a10_down_arrive_tiles() < 16u) {
        std::printf("FAIL v5_gz2 pad=0: arrive_tiles=%u stride=%u\n",
                    md::gr_a10_down_arrive_tiles(), md::gr_a10_down_arrive_stride());
        ++bad;
    }

    constexpr float kRelTol = 3e-3f;
    constexpr float kK8VsRawTol = 1e-4f;
    constexpr float eps = 1e-6f;
    constexpr int hc = 4;
    std::mt19937 rng(91919u + uint32_t(pad_arrive));

    struct Spec {
        int n_embd;
        int hc_lr;
        int sk;
        int rows;
        bool has_inject;
        bool separate_inj;
    };
    std::vector<Spec> specs;
    for (int r : {16, 17, 20, 24, 32}) {
        specs.push_back({2048, 256, 8, r, true,  false});
        specs.push_back({2048, 256, 4, r, false, false});
        specs.push_back({128,  256, 4, r, true,  false});  // hc_dim=512 -> sk=1
    }
    specs.push_back({256,   32, 4, 20, true, false});  // hc_lr=32 -> n_blks=1 in up_v5_gz2
    specs.push_back({2048, 256, 8, 20, true, true});   // separate w_inj != nullptr

    for (const auto& sp : specs) {
        const int hc_dim = hc * sp.n_embd;
        const int down_rows = (sp.has_inject && !sp.separate_inj) ? (sp.hc_lr + hc) : sp.hc_lr;
        auto wd = make_q8_weight(hc_dim, down_rows, rng, 0.08f);
        WeightQ8 wi;
        if (sp.has_inject && sp.separate_inj) wi = make_q8_weight(hc_dim, hc, rng, 0.08f);
        auto wu = make_q8_weight(sp.hc_lr, hc_dim, rng, 0.08f);
        auto r0 = rand_vec(size_t(sp.rows) * size_t(hc_dim), rng, 0.8f);
        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;

        std::vector<float> r_ref, inj_ref, mix_ref;
        run_fp64_gr_ref(r0, {}, {}, wn, wd.fp32, wi.fp32, wu.fp32,
                        /*apply=*/false, sp.has_inject, sp.separate_inj,
                        sp.n_embd, hc, sp.hc_lr, sp.rows, eps, r_ref, inj_ref, mix_ref);
        std::vector<float> xh_ref(mix_ref.size());
        for (size_t i = 0; i < mix_ref.size(); ++i) {
            xh_ref[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::clamp(mix_ref[i], -65504.0f, 65504.0f)));
        }

        Buffer d_wd_raw(wd.raw.size()), d_wu_raw(wu.raw.size());
        d_wd_raw.put(wd.raw.data(), wd.raw.size());
        d_wu_raw.put(wu.raw.data(), wu.raw.size());
        Buffer d_wi_raw(std::max<size_t>(wi.raw.size(), 64));
        if (!wi.raw.empty()) d_wi_raw.put(wi.raw.data(), wi.raw.size());
        Buffer d_wd_k8(wd.raw.size()), d_wu_k8(wu.raw.size());
        d_wd_k8.put(wd.raw.data(), wd.raw.size());
        d_wu_k8.put(wu.raw.data(), wu.raw.size());
        Buffer d_wi_k8(std::max<size_t>(wi.raw.size(), 64));
        if (!wi.raw.empty()) d_wi_k8.put(wi.raw.data(), wi.raw.size());
        const bool can_k8 = (sp.hc_lr >= 256 && (sp.hc_lr % 256) == 0);
        if (can_k8) {
            p::repack_q8_0_to_k8_inplace_gpu(d_wd_k8.ptr, hc_dim, down_rows, s);
            p::repack_q8_0_to_k8_inplace_gpu(d_wu_k8.ptr, sp.hc_lr, hc_dim, s);
            if (!wi.raw.empty()) p::repack_q8_0_to_k8_inplace_gpu(d_wi_k8.ptr, hc_dim, hc, s);
            ck(g::stream_synchronize(s));
        }
        Buffer d_wn(wn);

        auto run_case = [&](bool use_gz2, bool use_k8,
                            std::vector<float>& out_mix, std::vector<float>& out_inj,
                            std::vector<uint16_t>& out_xh_u16) -> bool {
            p::metal_gr_a10_set_v5_gz2_override(use_gz2 ? 1 : 0);
            p::metal_gr_a10_set_v5_sk_override(sp.sk);
            ScopedPlanarPackReg reg_d, reg_u, reg_i;
            const void* wdp = d_wd_raw.ptr;
            const void* wup = d_wu_raw.ptr;
            const void* wip = (sp.has_inject && sp.separate_inj) ? d_wi_raw.ptr : nullptr;
            if (use_k8) {
                wdp = d_wd_k8.ptr;
                wup = d_wu_k8.ptr;
                reg_d.attach(d_wd_k8.ptr, wd.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, down_rows);
                reg_u.attach(d_wu_k8.ptr, wu.raw.size(), p::PlanarPackFormat::Q8_0_K8, sp.hc_lr, hc_dim);
                if (sp.has_inject && sp.separate_inj) {
                    wip = d_wi_k8.ptr;
                    reg_i.attach(d_wi_k8.ptr, wi.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc);
                }
            }
            Buffer d_r(r0);
            Buffer d_mix(size_t(sp.rows) * size_t(sp.n_embd) * sizeof(float));
            Buffer d_inj(size_t(sp.rows) * size_t(hc) * sizeof(float));
            ck(g::memset_async(d_mix.ptr, 0xFF, size_t(sp.rows) * size_t(sp.n_embd) * sizeof(float), s));
            ck(g::memset_async(d_inj.ptr, 0xFF, size_t(sp.rows) * size_t(hc) * sizeof(float), s));
            void* xh_ptr = nullptr;
            const bool ok = p::metal_gr_a10_read(
                8, wdp,
                (sp.has_inject && sp.separate_inj) ? 8 : 0,
                wip,
                sp.has_inject, 8, wup,
                d_r.as(), nullptr, nullptr, d_wn.as(),
                d_mix.as(), sp.has_inject ? d_inj.as() : nullptr, &xh_ptr,
                sp.n_embd, hc, sp.hc_lr, sp.rows, eps, s, false);
            if (!ok || !xh_ptr) return false;
            ck(g::stream_synchronize(s));
            out_mix = d_mix.read(mix_ref.size());
            if (sp.has_inject) out_inj = d_inj.read(inj_ref.size());
            out_xh_u16.resize(mix_ref.size());
            ck(g::memcpy_sync(out_xh_u16.data(), xh_ptr, out_xh_u16.size() * sizeof(uint16_t), g::kDeviceToHost));
            return md::gr_a10_down_arrive_all_zero();
        };

        std::vector<float> mix_base_r, inj_base_r, mix_gz2_r, inj_gz2_r;
        std::vector<float> mix_base_k, inj_base_k, mix_gz2_k, inj_gz2_k;
        std::vector<uint16_t> xh_base_r, xh_gz2_r, xh_base_k, xh_gz2_k;
        const bool ok0 = run_case(false, false, mix_base_r, inj_base_r, xh_base_r);
        const bool ok1 = run_case(true,  false, mix_gz2_r,  inj_gz2_r,  xh_gz2_r);
        const bool ok2 = can_k8 ? run_case(false, true, mix_base_k, inj_base_k, xh_base_k) : true;
        const bool ok3 = can_k8 ? run_case(true,  true, mix_gz2_k,  inj_gz2_k,  xh_gz2_k)  : true;
        if (!ok0 || !ok1 || !ok2 || !ok3) {
            std::printf("FAIL v5_gz2 pad=%d ne=%d lr=%d sk=%d r=%d inj=%d sep=%d: ok=(%d,%d,%d,%d)\n",
                        pad_arrive, sp.n_embd, sp.hc_lr, sp.sk, sp.rows, int(sp.has_inject),
                        int(sp.separate_inj), int(ok0), int(ok1), int(ok2), int(ok3));
            ++bad;
            continue;
        }
        if (sp.rows == 16) {
            if (std::memcmp(mix_base_r.data(), mix_gz2_r.data(), mix_ref.size() * sizeof(float)) != 0 ||
                std::memcmp(xh_base_r.data(), xh_gz2_r.data(), mix_ref.size() * sizeof(uint16_t)) != 0 ||
                (can_k8 && (std::memcmp(mix_base_k.data(), mix_gz2_k.data(), mix_ref.size() * sizeof(float)) != 0 ||
                            std::memcmp(xh_base_k.data(), xh_gz2_k.data(), mix_ref.size() * sizeof(uint16_t)) != 0))) {
                std::printf("FAIL v5_gz2 pad=%d rows=16: output changed vs GZ2=0\n", pad_arrive);
                ++bad;
            }
        }
        std::vector<float> xh_r_f(mix_ref.size()), xh_k_f(can_k8 ? mix_ref.size() : 0);
        for (size_t i = 0; i < mix_ref.size(); ++i) xh_r_f[i] = ggml_fp16_to_fp32(xh_gz2_r[i]);
        auto emr = eval_l2_err(mix_gz2_r, mix_ref);
        auto exr = eval_l2_err(xh_r_f, xh_ref);
        if (!emr.finite || emr.rel_err >= kRelTol || !exr.finite || exr.rel_err >= kRelTol) {
            std::printf("FAIL v5_gz2 pad=%d ne=%d lr=%d sk=%d r=%d sep=%d raw: mix_rel=%.3e xh_rel=%.3e\n",
                        pad_arrive, sp.n_embd, sp.hc_lr, sp.sk, sp.rows, int(sp.separate_inj),
                        emr.rel_err, exr.rel_err);
            ++bad;
        }
        if (can_k8) {
            for (size_t i = 0; i < mix_ref.size(); ++i) xh_k_f[i] = ggml_fp16_to_fp32(xh_gz2_k[i]);
            auto emk = eval_l2_err(mix_gz2_k, mix_ref);
            auto exk = eval_l2_err(xh_k_f, xh_ref);
            auto emd = eval_l2_err(mix_gz2_k, mix_gz2_r);
            if (!emk.finite || emk.rel_err >= kRelTol || !exk.finite || exk.rel_err >= kRelTol ||
                !emd.finite || emd.max_abs > kK8VsRawTol) {
                std::printf("FAIL v5_gz2 pad=%d ne=%d lr=%d sk=%d r=%d sep=%d k8: mix_rel=%.3e xh_rel=%.3e k_vs_r=%g\n",
                            pad_arrive, sp.n_embd, sp.hc_lr, sp.sk, sp.rows, int(sp.separate_inj),
                            emk.rel_err, exk.rel_err, emd.max_abs);
                ++bad;
            }
        }
        if (sp.has_inject) {
            auto eir = eval_l2_err(inj_gz2_r, inj_ref);
            if (!eir.finite || eir.rel_err >= kRelTol) {
                std::printf("FAIL v5_gz2 pad=%d ne=%d lr=%d sk=%d r=%d sep=%d inj_raw: rel=%.3e\n",
                            pad_arrive, sp.n_embd, sp.hc_lr, sp.sk, sp.rows, int(sp.separate_inj), eir.rel_err);
                ++bad;
            }
            if (can_k8) {
                auto eik = eval_l2_err(inj_gz2_k, inj_ref);
                auto eid = eval_l2_err(inj_gz2_k, inj_gz2_r);
                if (!eik.finite || eik.rel_err >= kRelTol || !eid.finite || eid.max_abs > kK8VsRawTol) {
                    std::printf("FAIL v5_gz2 pad=%d ne=%d lr=%d sk=%d r=%d sep=%d inj_k8: rel=%.3e k_vs_r=%g\n",
                                pad_arrive, sp.n_embd, sp.hc_lr, sp.sk, sp.rows, int(sp.separate_inj),
                                eik.rel_err, eid.max_abs);
                    ++bad;
                }
            }
        }
        ++checks;
    }

    // 16-iter Split-K stress + Metal ICB graph capture & 3x replay for v5_gz2 (rows=20, sk=8, raw & K8)
    {
        constexpr int n_embd = 2048, hc_lr = 256, hc_dim = hc * n_embd, rows = 20, sk = 8, kIters = 16;
        p::metal_gr_a10_set_v5_gz2_override(1);
        p::metal_gr_a10_set_v5_sk_override(sk);
        auto wd = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
        auto wu = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);
        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;
        Buffer d_wn(wn);
        auto r_a = rand_vec(size_t(rows) * size_t(hc_dim), rng, 0.8f);
        auto r_b = rand_vec(size_t(rows) * size_t(hc_dim), rng, 0.8f);
        Buffer d_ra(r_a), d_rb(r_b);
        Buffer d_wd_raw(wd.raw.size()), d_wu_raw(wu.raw.size());
        d_wd_raw.put(wd.raw.data(), wd.raw.size());
        d_wu_raw.put(wu.raw.data(), wu.raw.size());
        Buffer d_wd_k8(wd.raw.size()), d_wu_k8(wu.raw.size());
        d_wd_k8.put(wd.raw.data(), wd.raw.size());
        d_wu_k8.put(wu.raw.data(), wu.raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_wd_k8.ptr, hc_dim, hc_lr + hc, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wu_k8.ptr, hc_lr, hc_dim, s);
        ck(g::stream_synchronize(s));

        const size_t m_el = size_t(rows) * size_t(n_embd);
        const size_t i_el = size_t(rows) * size_t(hc);
        Buffer d_mix_all(size_t(kIters) * m_el * sizeof(float));
        Buffer d_inj_all(size_t(kIters) * i_el * sizeof(float));

        for (bool use_k8 : {false, true}) {
            ScopedPlanarPackReg reg_d, reg_u;
            const void* wdp = use_k8 ? d_wd_k8.ptr : d_wd_raw.ptr;
            const void* wup = use_k8 ? d_wu_k8.ptr : d_wu_raw.ptr;
            if (use_k8) {
                reg_d.attach(d_wd_k8.ptr, wd.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
                reg_u.attach(d_wu_k8.ptr, wu.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);
            }
            ck(g::memset_async(d_mix_all.ptr, 0xFF, size_t(kIters) * m_el * sizeof(float), s));
            ck(g::memset_async(d_inj_all.ptr, 0xFF, size_t(kIters) * i_el * sizeof(float), s));
            bool stress_ok = true;
            for (int it = 0; it < kIters; ++it) {
                float* r_in = (it & 1) ? d_rb.as() : d_ra.as();
                void* xh = nullptr;
                if (!p::metal_gr_a10_read(8, wdp, 0, nullptr, true, 8, wup,
                                          r_in, nullptr, nullptr, d_wn.as(),
                                          d_mix_all.as() + size_t(it) * m_el,
                                          d_inj_all.as() + size_t(it) * i_el, &xh,
                                          n_embd, hc, hc_lr, rows, eps, s, false) || !xh) {
                    stress_ok = false;
                    break;
                }
            }
            ck(g::stream_synchronize(s));
            auto mix_all = d_mix_all.read(size_t(kIters) * m_el);
            auto inj_all = d_inj_all.read(size_t(kIters) * i_el);
            for (int it = 2; it < kIters && stress_ok; ++it) {
                const int b = it & 1;
                if (std::memcmp(mix_all.data() + size_t(it) * m_el,
                                mix_all.data() + size_t(b) * m_el, m_el * sizeof(float)) != 0 ||
                    std::memcmp(inj_all.data() + size_t(it) * i_el,
                                inj_all.data() + size_t(b) * i_el, i_el * sizeof(float)) != 0) {
                    stress_ok = false;
                }
            }
            if (!stress_ok || !md::gr_a10_down_arrive_all_zero()) {
                std::printf("FAIL v5_gz2 stress pad=%d k8=%d: ok=%d arr0=%d\n",
                            pad_arrive, int(use_k8), int(stress_ok), int(md::gr_a10_down_arrive_all_zero()));
                ++bad;
            }

            // Metal ICB graph capture + 3x bitwise replay
            Buffer d_mix(m_el * sizeof(float)), d_inj(i_el * sizeof(float));
            void* xh_eager = nullptr;
            ck(g::memset_async(d_mix.ptr, 0xFF, m_el * sizeof(float), s));
            ck(g::memset_async(d_inj.ptr, 0xFF, i_el * sizeof(float), s));
            const bool e_ok = p::metal_gr_a10_read(8, wdp, 0, nullptr, true, 8, wup,
                                                   d_ra.as(), nullptr, nullptr, d_wn.as(),
                                                   d_mix.as(), d_inj.as(), &xh_eager,
                                                   n_embd, hc, hc_lr, rows, eps, s, false);
            ck(g::stream_synchronize(s));
            auto e_mix = d_mix.read(m_el);
            auto e_inj = d_inj.read(i_el);
            std::vector<uint16_t> e_xh(m_el);
            if (e_ok && xh_eager) {
                ck(g::memcpy_sync(e_xh.data(), xh_eager, m_el * sizeof(uint16_t), g::kDeviceToHost));
            }
            void* xh_cap = nullptr;
            ck(g::begin_capture(s));
            const bool c_ok = p::metal_gr_a10_read(8, wdp, 0, nullptr, true, 8, wup,
                                                   d_ra.as(), nullptr, nullptr, d_wn.as(),
                                                   d_mix.as(), d_inj.as(), &xh_cap,
                                                   n_embd, hc, hc_lr, rows, eps, s, false);
            g::Graph gr{};
            ck(g::end_capture(s, &gr));
            if (!e_ok || !xh_eager || !c_ok || !xh_cap) {
                g::graph_destroy(gr);
                std::printf("FAIL v5_gz2 ICB pad=%d k8=%d: e_ok=%d c_ok=%d\n",
                            pad_arrive, int(use_k8), int(e_ok), int(c_ok));
                ++bad;
            } else {
                g::GraphExec ex{};
                ck(g::graph_instantiate(&ex, gr));
                for (int rep = 0; rep < 3; ++rep) {
                    ck(g::memset_async(d_mix.ptr, 0xFF, m_el * sizeof(float), s));
                    ck(g::memset_async(d_inj.ptr, 0xFF, i_el * sizeof(float), s));
                    ck(g::graph_launch(ex, s));
                    ck(g::stream_synchronize(s));
                    auto g_mix = d_mix.read(m_el);
                    auto g_inj = d_inj.read(i_el);
                    std::vector<uint16_t> g_xh(m_el);
                    ck(g::memcpy_sync(g_xh.data(), xh_cap, m_el * sizeof(uint16_t), g::kDeviceToHost));
                    if (std::memcmp(g_mix.data(), e_mix.data(), m_el * sizeof(float)) != 0 ||
                        std::memcmp(g_inj.data(), e_inj.data(), i_el * sizeof(float)) != 0 ||
                        std::memcmp(g_xh.data(), e_xh.data(), m_el * sizeof(uint16_t)) != 0 ||
                        !md::gr_a10_down_arrive_all_zero()) {
                        std::printf("FAIL v5_gz2 ICB pad=%d k8=%d rep=%d: mismatch or non-zero arrive\n",
                                    pad_arrive, int(use_k8), rep);
                        ++bad;
                    }
                }
                g::graph_exec_destroy(ex);
                g::graph_destroy(gr);
            }
        }
    }

    if (pad_arrive == 0 && md::gr_a10_scratch_allocated_bytes() != scratch_bytes_before) {
        std::printf("FAIL v5_gz2 pad=0: unexpected scratch realloc (%zu -> %zu)\n",
                    scratch_bytes_before, md::gr_a10_scratch_allocated_bytes());
        ++bad;
    }

    p::metal_gr_a10_set_pad_arrive_override_for_test(-1);
    p::metal_gr_a10_set_v5_gz2_override(-1);
    p::metal_gr_a10_set_v5_sk_override(-1);
    p::metal_gr_a10_set_v5_override(-1);
    p::metal_gr_a10_v3_norm_set_override(-1);
    p::metal_gr_a10_v3_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 gr_a10 v5_gz2 parity (pad_arrive=%d, %d cases, raw+K8, out_xh, hc_lr=32, sep_inj, 16-iter stress, ICB 3x, down_arrive all 0)\n",
                    pad_arrive, checks);
    }
    return bad;
}

// =================================================================================================
// Line 32B: Pure-SIMT TileQ8_0_K8 GR Down+Inject & 0-TGSM GR Up parity + --bench-l32 microbench
// =================================================================================================

struct L32DownRawArgs {
    const void* w_down = nullptr;
    const void* w_inj = nullptr;
    void* xn_h = nullptr;
    void* lo_h = nullptr;
    float* out_inj = nullptr;
    void* down_part = nullptr;
    void* down_arrive = nullptr;
    uint64_t row_bytes = 0;
    int32_t hc_dim = 0;
    int32_t hc_lr = 0;
    int32_t n_out = 0;
    int32_t rows = 0;
    int32_t sk = 1;
    uint32_t arrive_stride = 1u;
};
static_assert(sizeof(L32DownRawArgs) == 88);

struct L32UpRawArgs {
    const void* w_up = nullptr;
    void* lo_h = nullptr;
    const void* xn_h = nullptr;
    float* out_mixed = nullptr;
    void* out_xh = nullptr;
    uint64_t row_bytes = 0;
    int32_t n_embd = 0;
    int32_t hc_lr = 0;
    int32_t rows = 0;
    int32_t pad = 0;
};
static_assert(sizeof(L32UpRawArgs) == 64);

int test_down_inj_simt_k8_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    int down_checks = 0;
    int up_checks = 0;
    constexpr int hc = 4;
    std::mt19937 rng(323232u);

    // 1. Policy / default-OFF / repack env helper checks (runs on M4 & Apple10).
    {
        const char* raw_env = std::getenv("STRATA_METAL_GR_A10_DOWN_INJ_SIMT_K8");
        p::metal_gr_a10_set_down_inj_simt_k8_override(-1);
        if (!raw_env || !*raw_env) {
            if (md::gr_a10_down_inj_simt_k8_flag_on() || p::metal_gr_a10_down_inj_simt_k8_enabled()) {
                std::printf("FAIL 32B policy: STRATA_METAL_GR_A10_DOWN_INJ_SIMT_K8 must default OFF\n");
                ++bad;
            }
        }
        p::metal_gr_a10_set_down_inj_simt_k8_override(0);
        if (md::gr_a10_down_inj_simt_k8_flag_on() || p::metal_gr_a10_down_inj_simt_k8_enabled()) {
            std::printf("FAIL 32B policy: override(0) must disable down_inj_simt_k8\n");
            ++bad;
        }
        p::metal_gr_a10_set_down_inj_simt_k8_override(1);
        if (!md::gr_a10_down_inj_simt_k8_flag_on()) {
            std::printf("FAIL 32B policy: override(1) flag_on must be true\n");
            ++bad;
        }
        if (!is_a10 && p::metal_gr_a10_down_inj_simt_k8_enabled()) {
            std::printf("FAIL 32B policy: non-Apple10 must stay OFF even with override(1)\n");
            ++bad;
        }
        if (p::metal_planar_q8_k8_env_allowed(false, false, false) ||
            p::metal_planar_q8_k8_env_allowed(true, true, false) ||
            (p::metal_planar_q8_k8_env_allowed(true, false, false) != !p::metal_planar_q8_enabled())) {
            std::printf("FAIL 32B policy: metal_planar_q8_k8_env_allowed mismatch\n");
            ++bad;
        }
        p::metal_gr_a10_set_down_inj_simt_k8_override(-1);
    }

    // 2. Live GPU parity for gr_a10_down_inj_simt_k8_raw (M4 & Apple10):
    //    rows = {1,2,4,6,8,9,15,16,17,20,24,32}, hc_dim = {256, 1024, 8192}, hc_lr = {32, 256},
    //    merged + separate w_inj, has_inject = {false, true}, k_sg = {4, 8}, use_m8 = {false, true}.
    struct DownShape {
        int hc_dim;
        int hc_lr;
    };
    const DownShape down_shapes[] = {
        {256,  32},
        {256,  256},
        {1024, 32},
        {1024, 256},
        {8192, 256},
    };
    const int down_rows_list[] = {1, 2, 4, 6, 8, 9, 15, 16, 17, 20, 24, 32};

    for (const auto& sh : down_shapes) {
        const int hc_dim = sh.hc_dim;
        const int hc_lr = sh.hc_lr;
        auto wd_merged = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
        auto wi_sep = make_q8_weight(hc_dim, hc, rng, 0.08f);

        Buffer d_wd_k8(wd_merged.raw.size());
        d_wd_k8.put(wd_merged.raw.data(), wd_merged.raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_wd_k8.ptr, hc_dim, hc_lr + hc, s);

        Buffer d_wi_k8(wi_sep.raw.size());
        d_wi_k8.put(wi_sep.raw.data(), wi_sep.raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_wi_k8.ptr, hc_dim, hc, s);
        ck(g::stream_synchronize(s));

        for (int rows : down_rows_list) {
            if (hc_dim == 1024 && hc_lr == 32 && rows != 1 && rows != 8 && rows != 17 && rows != 32) continue;
            if (hc_dim == 256 && hc_lr == 32 && rows != 4 && rows != 9 && rows != 20) continue;

            auto xn_f = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.0f);
            std::vector<uint16_t> xn_u16(xn_f.size());
            std::vector<float> xn_q(xn_f.size());
            for (size_t i = 0; i < xn_f.size(); ++i) {
                xn_u16[i] = ggml_fp32_to_fp16(xn_f[i]);
                xn_q[i] = ggml_fp16_to_fp32(xn_u16[i]);
            }
            Buffer d_xnh(xn_u16.size() * sizeof(uint16_t));
            d_xnh.put(xn_u16.data(), xn_u16.size() * sizeof(uint16_t));

            // FP64 CPU reference for lo_h, merged inj, and separate inj.
            std::vector<float> ref_lo(size_t(rows) * size_t(hc_lr), 0.0f);
            std::vector<float> ref_inj_merged(size_t(rows) * size_t(hc), 0.0f);
            std::vector<float> ref_inj_sep(size_t(rows) * size_t(hc), 0.0f);
            for (int r = 0; r < rows; ++r) {
                const float* xr = xn_q.data() + size_t(r) * size_t(hc_dim);
                for (int c = 0; c < hc_lr; ++c) {
                    double acc = 0.0;
                    const float* wr = wd_merged.fp32.data() + size_t(c) * size_t(hc_dim);
                    for (int k_i = 0; k_i < hc_dim; ++k_i) acc += double(wr[k_i]) * double(xr[k_i]);
                    const double v = acc * 0.25;
                    const float silu = std::clamp(float(v * sig64(v)), -65504.0f, 65504.0f);
                    ref_lo[size_t(r) * size_t(hc_lr) + size_t(c)] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(silu));
                }
                for (int j = 0; j < hc; ++j) {
                    double acc_m = 0.0, acc_s = 0.0;
                    const float* wrm = wd_merged.fp32.data() + size_t(hc_lr + j) * size_t(hc_dim);
                    const float* wrs = wi_sep.fp32.data() + size_t(j) * size_t(hc_dim);
                    for (int k_i = 0; k_i < hc_dim; ++k_i) {
                        acc_m += double(wrm[k_i]) * double(xr[k_i]);
                        acc_s += double(wrs[k_i]) * double(xr[k_i]);
                    }
                    ref_inj_merged[size_t(r) * size_t(hc) + size_t(j)] = float(acc_m);
                    ref_inj_sep[size_t(r) * size_t(hc) + size_t(j)] = float(acc_s);
                }
            }

            Buffer d_lo(size_t(rows) * size_t(hc_lr) * sizeof(uint16_t));
            Buffer d_inj(size_t(rows) * size_t(hc) * sizeof(float));

            // Test all 3 production inject modes: merged w_down_inject, separate w_inj, and no inject.
            // rows covers every production tier: 1..6 (ksg4_r1..6), 7..8 (ksg8_r7..8), 9..16 (ksg4_m8), 17..32 (ksg2_m4).
            struct Cfg { bool has_inj; bool sep; };
            const Cfg cfgs[] = {
                {true,  false},
                {true,  true},
                {false, false},
            };
            for (const auto& c : cfgs) {
                ck(g::memset_async(d_lo.ptr, 0xFF, size_t(rows) * size_t(hc_lr) * sizeof(uint16_t), s));
                ck(g::memset_async(d_inj.ptr, 0xFF, size_t(rows) * size_t(hc) * sizeof(float), s));
                md::gr_a10_down_inj_simt_k8_raw(
                    d_wd_k8.ptr, c.sep ? d_wi_k8.ptr : nullptr, c.has_inj,
                    d_xnh.ptr, d_lo.ptr, c.has_inj ? d_inj.as() : nullptr,
                    hc_dim, hc, hc_lr, rows, s);
                ck(g::stream_synchronize(s));

                auto got_lo_u16 = d_lo.read<uint16_t>(ref_lo.size());
                std::vector<float> got_lo(ref_lo.size());
                for (size_t i = 0; i < ref_lo.size(); ++i) got_lo[i] = ggml_fp16_to_fp32(got_lo_u16[i]);
                auto el = eval_l2_err(got_lo, ref_lo);
                if (!el.finite || el.rel_err > 2.5e-3f) {
                    std::printf("FAIL down_inj_simt_k8 lo hc_dim=%d lr=%d r=%d inj=%d sep=%d: max=%g rel=%.3e\n",
                                hc_dim, hc_lr, rows, int(c.has_inj), int(c.sep),
                                el.max_abs, el.rel_err);
                    ++bad;
                }
                if (c.has_inj) {
                    auto got_inj = d_inj.read(size_t(rows) * size_t(hc));
                    auto ei = eval_l2_err(got_inj, c.sep ? ref_inj_sep : ref_inj_merged);
                    if (!ei.finite || ei.rel_err > 2e-3f) {
                        std::printf("FAIL down_inj_simt_k8 inj hc_dim=%d lr=%d r=%d sep=%d: max=%g rel=%.3e\n",
                                    hc_dim, hc_lr, rows, int(c.sep), ei.max_abs, ei.rel_err);
                        ++bad;
                    }
                }
                ++down_checks;
            }
        }
    }

    // 3. Live GPU parity for 0-TGSM 0-barrier gr_a10_up_simt_k8_raw (M4 & Apple10):
    //    rows = {1..8}, hc_lr = {256 (nsb=1), 512 (nsb=2)}, out_xh null & non-null.
    struct UpShape { int n_embd; int hc_lr; };
    const UpShape up_shapes[] = {
        {256,  256},
        {256,  512},
        {2048, 256},
    };
    const int up_rows_list[] = {1, 2, 3, 4, 5, 6, 7, 8};
    for (const auto& sh : up_shapes) {
        const int n_embd = sh.n_embd;
        const int hc_lr = sh.hc_lr;
        const int hc_dim = hc * n_embd;
        auto wu = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);
        Buffer d_wu_k8(wu.raw.size());
        d_wu_k8.put(wu.raw.data(), wu.raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_wu_k8.ptr, hc_lr, hc_dim, s);
        ck(g::stream_synchronize(s));

        for (int rows : up_rows_list) {
            if (sh.hc_lr == 512 && rows != 1 && rows != 6 && rows != 8) continue;
            if (sh.n_embd == 2048 && rows != 1 && rows != 4 && rows != 6 && rows != 8) continue;

            auto lo_f = rand_vec(size_t(rows) * size_t(hc_lr), rng, 1.2f);
            auto xn_f = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.0f);
            std::vector<uint16_t> lo_u16(lo_f.size()), xn_u16(xn_f.size());
            std::vector<float> lo_q(lo_f.size()), xn_q(xn_f.size());
            for (size_t i = 0; i < lo_f.size(); ++i) {
                lo_u16[i] = ggml_fp32_to_fp16(lo_f[i]);
                lo_q[i] = ggml_fp16_to_fp32(lo_u16[i]);
            }
            for (size_t i = 0; i < xn_f.size(); ++i) {
                xn_u16[i] = ggml_fp32_to_fp16(xn_f[i]);
                xn_q[i] = ggml_fp16_to_fp32(xn_u16[i]);
            }
            Buffer d_loh(lo_u16.size() * sizeof(uint16_t));
            d_loh.put(lo_u16.data(), lo_u16.size() * sizeof(uint16_t));
            Buffer d_xnh(xn_u16.size() * sizeof(uint16_t));
            d_xnh.put(xn_u16.data(), xn_u16.size() * sizeof(uint16_t));

            std::vector<float> ref_mix(size_t(rows) * size_t(n_embd), 0.0f);
            std::vector<float> ref_xh(size_t(rows) * size_t(n_embd), 0.0f);
            for (int r = 0; r < rows; ++r) {
                for (int d = 0; d < n_embd; ++d) {
                    double acc = 0.0;
                    for (int c = 0; c < hc; ++c) {
                        const float* wr = wu.fp32.data() + (size_t(c) * size_t(n_embd) + size_t(d)) * size_t(hc_lr);
                        double gv = 0.0;
                        for (int k_i = 0; k_i < hc_lr; ++k_i) {
                            gv += double(wr[k_i]) * double(lo_q[size_t(r) * size_t(hc_lr) + size_t(k_i)]);
                        }
                        acc += double(xn_q[(size_t(r) * 4 + size_t(c)) * size_t(n_embd) + size_t(d)]) * sig64(gv);
                    }
                    const float mv = float(acc * 0.25);
                    ref_mix[size_t(r) * size_t(n_embd) + size_t(d)] = mv;
                    ref_xh[size_t(r) * size_t(n_embd) + size_t(d)] =
                        ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::clamp(mv, -65504.0f, 65504.0f)));
                }
            }

            Buffer d_mix(ref_mix.size() * sizeof(float));
            Buffer d_xh(ref_xh.size() * sizeof(uint16_t));
            for (bool with_xh : {false, true}) {
                ck(g::memset_async(d_mix.ptr, 0xFF, ref_mix.size() * sizeof(float), s));
                ck(g::memset_async(d_xh.ptr, 0xFF, ref_xh.size() * sizeof(uint16_t), s));
                md::gr_a10_up_simt_k8_raw(d_wu_k8.ptr, d_loh.ptr, d_xnh.ptr,
                                          d_mix.as(), with_xh ? d_xh.ptr : nullptr,
                                          n_embd, hc_lr, rows, s);
                ck(g::stream_synchronize(s));
                auto got_mix = d_mix.read(ref_mix.size());
                auto em = eval_l2_err(got_mix, ref_mix);
                if (!em.finite || em.rel_err > 2e-3f) {
                    std::printf("FAIL up_simt_k8 mix ne=%d lr=%d r=%d xh=%d: max=%g rel=%.3e\n",
                                n_embd, hc_lr, rows, int(with_xh), em.max_abs, em.rel_err);
                    ++bad;
                }
                if (with_xh) {
                    auto got_xh_u16 = d_xh.read<uint16_t>(ref_xh.size());
                    std::vector<float> got_xh(ref_xh.size());
                    for (size_t i = 0; i < ref_xh.size(); ++i) got_xh[i] = ggml_fp16_to_fp32(got_xh_u16[i]);
                    auto ex = eval_l2_err(got_xh, ref_xh);
                    if (!ex.finite || ex.rel_err > 2e-3f) {
                        std::printf("FAIL up_simt_k8 xh ne=%d lr=%d r=%d: max=%g rel=%.3e\n",
                                    n_embd, hc_lr, rows, ex.max_abs, ex.rel_err);
                        ++bad;
                    }
                }
                ++up_checks;
            }
        }
    }

    // 4. Apple10 metal_gr_a10_read integration + 0 extra VRAM + ICB 3x replay.
    if (is_a10) {
        p::metal_dense_a10_set_override(1);
        p::metal_gr_a10_set_override(1);
        p::metal_gr_a10_v3_set_override(1);
        p::metal_gr_a10_set_v5_override(0);
        p::metal_gr_a10_set_down_inj_simt_k8_override(0);
        p::warm_gr_a10_pipelines();
        const size_t scratch_before = md::gr_a10_scratch_allocated_bytes();

        p::metal_gr_a10_set_down_inj_simt_k8_override(1);
        if (!p::metal_gr_a10_down_inj_simt_k8_enabled()) {
            std::printf("FAIL 32B Apple10: override(1) did not enable metal_gr_a10_down_inj_simt_k8_enabled()\n");
            ++bad;
        }
        p::warm_gr_a10_pipelines();
        if (md::gr_a10_scratch_allocated_bytes() != scratch_before) {
            std::printf("FAIL 32B Apple10: warm_gr_a10_pipelines increased scratch %zu -> %zu (want 0 delta)\n",
                        scratch_before, md::gr_a10_scratch_allocated_bytes());
            ++bad;
        }

        constexpr int n_embd = 2048, hc_lr = 256, hc_dim = hc * n_embd;
        constexpr float eps = 1e-6f;
        auto wd = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
        auto wi = make_q8_weight(hc_dim, hc, rng, 0.08f);
        auto wu = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);
        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;

        Buffer d_wd_k8(wd.raw.size()), d_wi_k8(wi.raw.size()), d_wu_k8(wu.raw.size()), d_wn(wn);
        d_wd_k8.put(wd.raw.data(), wd.raw.size());
        d_wi_k8.put(wi.raw.data(), wi.raw.size());
        d_wu_k8.put(wu.raw.data(), wu.raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_wd_k8.ptr, hc_dim, hc_lr + hc, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wi_k8.ptr, hc_dim, hc, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wu_k8.ptr, hc_lr, hc_dim, s);
        ck(g::stream_synchronize(s));

        ScopedPlanarPackReg reg_d(d_wd_k8.ptr, wd.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
        ScopedPlanarPackReg reg_i(d_wi_k8.ptr, wi.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc);
        ScopedPlanarPackReg reg_u(d_wu_k8.ptr, wu.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);

        for (int rows : {1, 4, 6, 7, 8, 12, 16, 20, 24, 32}) {
            for (bool sep : {false, true}) {
                if (sep && rows != 6 && rows != 16 && rows != 20) continue;
                auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 0.8f);
                std::vector<float> r_ref, inj_ref, mix_ref;
                run_fp64_gr_ref(r0, {}, {}, wn, wd.fp32, wi.fp32, wu.fp32,
                                /*apply=*/false, /*has_inject=*/true, sep,
                                n_embd, hc, hc_lr, rows, eps, r_ref, inj_ref, mix_ref);
                Buffer d_r(r0);
                Buffer d_mix(mix_ref.size() * sizeof(float)), d_inj(inj_ref.size() * sizeof(float));
                ck(g::memset_async(d_mix.ptr, 0xFF, mix_ref.size() * sizeof(float), s));
                ck(g::memset_async(d_inj.ptr, 0xFF, inj_ref.size() * sizeof(float), s));
                void* xh_ptr = nullptr;
                const bool ok = p::metal_gr_a10_read(
                    8, d_wd_k8.ptr, sep ? 8 : 0, sep ? d_wi_k8.ptr : nullptr, true, 8, d_wu_k8.ptr,
                    d_r.as(), nullptr, nullptr, d_wn.as(),
                    d_mix.as(), d_inj.as(), &xh_ptr,
                    n_embd, hc, hc_lr, rows, eps, s, false);
                ck(g::stream_synchronize(s));
                if (!ok || !xh_ptr || !md::gr_a10_down_arrive_all_zero()) {
                    std::printf("FAIL 32B Apple10 read r=%d sep=%d: ok=%d xh=%p arr0=%d\n",
                                rows, int(sep), int(ok), xh_ptr, int(md::gr_a10_down_arrive_all_zero()));
                    ++bad;
                    continue;
                }
                auto em = eval_l2_err(d_mix.read(mix_ref.size()), mix_ref);
                auto ei = eval_l2_err(d_inj.read(inj_ref.size()), inj_ref);
                if (!em.finite || em.rel_err >= 3e-3f || !ei.finite || ei.rel_err >= 3e-3f) {
                    std::printf("FAIL 32B Apple10 read parity r=%d sep=%d: mix_rel=%.3e inj_rel=%.3e\n",
                                rows, int(sep), em.rel_err, ei.rel_err);
                    ++bad;
                }
            }
        }

        // ICB capture + 3x bitwise-identical replay across all 4 routing tiers (rows=6, 8, 16, 20, 24).
        for (int rows : {6, 8, 16, 20, 24}) {
            const size_t m_el = size_t(rows) * size_t(n_embd);
            const size_t i_el = size_t(rows) * size_t(hc);
            auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 0.8f);
            Buffer d_r(r0), d_mix(m_el * sizeof(float)), d_inj(i_el * sizeof(float));
            void* xh_e = nullptr;
            ck(g::memset_async(d_mix.ptr, 0xFF, m_el * sizeof(float), s));
            ck(g::memset_async(d_inj.ptr, 0xFF, i_el * sizeof(float), s));
            const bool e_ok = p::metal_gr_a10_read(8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                                                   d_r.as(), nullptr, nullptr, d_wn.as(),
                                                   d_mix.as(), d_inj.as(), &xh_e,
                                                   n_embd, hc, hc_lr, rows, eps, s, false);
            ck(g::stream_synchronize(s));
            auto e_mix = d_mix.read(m_el);
            auto e_inj = d_inj.read(i_el);
            std::vector<uint16_t> e_xh(m_el);
            if (e_ok && xh_e) ck(g::memcpy_sync(e_xh.data(), xh_e, m_el * sizeof(uint16_t), g::kDeviceToHost));

            void* xh_c = nullptr;
            ck(g::begin_capture(s));
            const bool c_ok = p::metal_gr_a10_read(8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                                                   d_r.as(), nullptr, nullptr, d_wn.as(),
                                                   d_mix.as(), d_inj.as(), &xh_c,
                                                   n_embd, hc, hc_lr, rows, eps, s, false);
            g::Graph gr{};
            ck(g::end_capture(s, &gr));
            if (!e_ok || !c_ok || !xh_e || !xh_c) {
                g::graph_destroy(gr);
                std::printf("FAIL 32B Apple10 ICB r=%d: e_ok=%d c_ok=%d\n", rows, int(e_ok), int(c_ok));
                ++bad;
            } else {
                g::GraphExec ex{};
                ck(g::graph_instantiate(&ex, gr));
                for (int rep = 0; rep < 3; ++rep) {
                    ck(g::memset_async(d_mix.ptr, 0xFF, m_el * sizeof(float), s));
                    ck(g::memset_async(d_inj.ptr, 0xFF, i_el * sizeof(float), s));
                    ck(g::graph_launch(ex, s));
                    ck(g::stream_synchronize(s));
                    auto g_mix = d_mix.read(m_el);
                    auto g_inj = d_inj.read(i_el);
                    std::vector<uint16_t> g_xh(m_el);
                    ck(g::memcpy_sync(g_xh.data(), xh_c, m_el * sizeof(uint16_t), g::kDeviceToHost));
                    if (std::memcmp(g_mix.data(), e_mix.data(), m_el * sizeof(float)) != 0 ||
                        std::memcmp(g_inj.data(), e_inj.data(), i_el * sizeof(float)) != 0 ||
                        std::memcmp(g_xh.data(), e_xh.data(), m_el * sizeof(uint16_t)) != 0 ||
                        !md::gr_a10_down_arrive_all_zero()) {
                        std::printf("FAIL 32B Apple10 ICB r=%d rep=%d: mismatch or non-zero arrive\n", rows, rep);
                        ++bad;
                    }
                }
                g::graph_exec_destroy(ex);
                g::graph_destroy(gr);
            }
        }
        if (md::gr_a10_scratch_allocated_bytes() != scratch_before) {
            std::printf("FAIL 32B Apple10: scratch grew %zu -> %zu during read/ICB\n",
                        scratch_before, md::gr_a10_scratch_allocated_bytes());
            ++bad;
        }

        // M2 contract check: V3=0, V5=0, SIMT_K8=1 with RAW Q8_0 weights (unregistered, e.g. --dense-requant)
        // must agree between metal_gr_a10_fits() and metal_gr_a10_read() for rows=2 and rows=24 (v5 fallback).
        {
            p::metal_gr_a10_v3_set_override(0);
            p::metal_gr_a10_set_v5_override(0);
            p::metal_gr_a10_set_down_inj_simt_k8_override(1);
            Buffer d_wd_raw(wd.raw.size()), d_wu_raw(wu.raw.size());
            d_wd_raw.put(wd.raw.data(), wd.raw.size());
            d_wu_raw.put(wu.raw.data(), wu.raw.size());
            for (int rows : {2, 24}) {
                const bool fits = p::metal_gr_a10_fits(8, 0, nullptr, true, 8, n_embd, hc, hc_lr, rows);
                if (!fits) {
                    std::printf("FAIL 32B Apple10 M2 raw Q8_0 r=%d: metal_gr_a10_fits returned false\n", rows);
                    ++bad;
                    continue;
                }
                auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 0.8f);
                std::vector<float> r_ref, inj_ref, mix_ref;
                run_fp64_gr_ref(r0, {}, {}, wn, wd.fp32, wi.fp32, wu.fp32,
                                /*apply=*/false, /*has_inject=*/true, /*sep_inj=*/false,
                                n_embd, hc, hc_lr, rows, eps, r_ref, inj_ref, mix_ref);
                Buffer d_r(r0);
                Buffer d_mix(mix_ref.size() * sizeof(float)), d_inj(inj_ref.size() * sizeof(float));
                ck(g::memset_async(d_mix.ptr, 0xFF, mix_ref.size() * sizeof(float), s));
                ck(g::memset_async(d_inj.ptr, 0xFF, inj_ref.size() * sizeof(float), s));
                void* xh_ptr = nullptr;
                const bool ok = p::metal_gr_a10_read(
                    8, d_wd_raw.ptr, 0, nullptr, true, 8, d_wu_raw.ptr,
                    d_r.as(), nullptr, nullptr, d_wn.as(),
                    d_mix.as(), d_inj.as(), &xh_ptr,
                    n_embd, hc, hc_lr, rows, eps, s, false);
                ck(g::stream_synchronize(s));
                if (!ok || !xh_ptr || !md::gr_a10_down_arrive_all_zero()) {
                    std::printf("FAIL 32B Apple10 M2 raw Q8_0 r=%d: ok=%d xh=%p arr0=%d\n",
                                rows, int(ok), xh_ptr, int(md::gr_a10_down_arrive_all_zero()));
                    ++bad;
                    continue;
                }
                auto em = eval_l2_err(d_mix.read(mix_ref.size()), mix_ref);
                auto ei = eval_l2_err(d_inj.read(inj_ref.size()), inj_ref);
                if (!em.finite || em.rel_err >= 3e-3f || !ei.finite || ei.rel_err >= 3e-3f) {
                    std::printf("FAIL 32B Apple10 M2 raw Q8_0 parity r=%d: mix_rel=%.3e inj_rel=%.3e\n",
                                rows, em.rel_err, ei.rel_err);
                    ++bad;
                }
            }
            if (md::gr_a10_scratch_allocated_bytes() != scratch_before) {
                std::printf("FAIL 32B Apple10 M2 raw Q8_0: scratch grew %zu -> %zu\n",
                            scratch_before, md::gr_a10_scratch_allocated_bytes());
                ++bad;
            }
        }
        p::metal_gr_a10_set_down_inj_simt_k8_override(-1);
        p::metal_gr_a10_set_v5_override(-1);
        p::metal_gr_a10_v3_set_override(-1);
        p::metal_gr_a10_set_override(-1);
        p::metal_dense_a10_set_override(-1);
    }

    if (bad == 0) {
        std::printf("PASS Line 32B gr_down_inj_simt_k8 (%d cases) + gr_up_simt_k8 (%d cases) live parity (is_a10=%d)\n",
                    down_checks, up_checks, int(is_a10));
    }
    return bad;
}

int run_l32_bench(g::Stream s, bool is_a10) {
    constexpr int kLayers = 10;
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;  // 8192
    constexpr int n_out = hc_lr + hc;    // 260
    constexpr int kMaxBenchRows = 32;
    constexpr int kWarm = 5;
    constexpr int kIters = 40;
    std::mt19937 rng(320032u);

    auto wd_one = make_q8_weight(hc_dim, n_out, rng, 0.08f);
    auto wu_one = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);
    const uint64_t down_rb = q::row_bytes(8, hc_dim);
    const uint64_t up_rb = q::row_bytes(8, hc_lr);
    const size_t merged_inj_off = size_t(hc_lr) * size_t(down_rb);

    std::vector<std::unique_ptr<Buffer>> wd_raw(kLayers), wd_k8(kLayers), wu_raw(kLayers), wu_k8(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        wd_raw[size_t(l)] = std::make_unique<Buffer>(wd_one.raw.size());
        wd_raw[size_t(l)]->put(wd_one.raw.data(), wd_one.raw.size());
        wd_k8[size_t(l)] = std::make_unique<Buffer>(wd_one.raw.size());
        wd_k8[size_t(l)]->put(wd_one.raw.data(), wd_one.raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(wd_k8[size_t(l)]->ptr, hc_dim, n_out, s);

        wu_raw[size_t(l)] = std::make_unique<Buffer>(wu_one.raw.size());
        wu_raw[size_t(l)]->put(wu_one.raw.data(), wu_one.raw.size());
        wu_k8[size_t(l)] = std::make_unique<Buffer>(wu_one.raw.size());
        wu_k8[size_t(l)]->put(wu_one.raw.data(), wu_one.raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(wu_k8[size_t(l)]->ptr, hc_lr, hc_dim, s);
    }
    ck(g::stream_synchronize(s));

    auto xn_f = rand_vec(size_t(kMaxBenchRows) * size_t(hc_dim), rng, 1.0f);
    auto lo_f = rand_vec(size_t(kMaxBenchRows) * size_t(hc_lr), rng, 1.0f);
    std::vector<uint16_t> xn_u16(xn_f.size()), lo_u16(lo_f.size());
    for (size_t i = 0; i < xn_f.size(); ++i) xn_u16[i] = ggml_fp32_to_fp16(xn_f[i]);
    for (size_t i = 0; i < lo_f.size(); ++i) lo_u16[i] = ggml_fp32_to_fp16(lo_f[i]);
    Buffer d_xnh(xn_u16.size() * 2ULL), d_loh(lo_u16.size() * 2ULL);
    d_xnh.put(xn_u16.data(), xn_u16.size() * 2ULL);
    d_loh.put(lo_u16.data(), lo_u16.size() * 2ULL);
    Buffer d_inj(size_t(kMaxBenchRows) * size_t(hc) * 4ULL);
    Buffer d_mix(size_t(kMaxBenchRows) * size_t(n_embd) * 4ULL);
    Buffer d_xh(size_t(kMaxBenchRows) * size_t(n_embd) * 2ULL);
    Buffer d_part(size_t(32) * 8ULL * 512ULL * 4ULL);
    Buffer d_arrive(32ULL * 32ULL * 4ULL);
    ck(g::memset_async(d_arrive.ptr, 0, 32ULL * 32ULL * 4ULL, s));
    ck(g::stream_synchronize(s));

    auto bench_us = [&](auto&& fn) {
        for (int w = 0; w < kWarm; ++w) {
            for (int l = 0; l < kLayers; ++l) fn(l);
        }
        ck(g::stream_synchronize(s));
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            for (int l = 0; l < kLayers; ++l) fn(l);
        }
        ck(g::stream_synchronize(s));
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / double(kIters * kLayers);
    };

    const double down_bytes = double(wd_one.raw.size());
    const double up_bytes = double(wu_one.raw.size());

    std::printf("\n=== Line 32B SLC-Cold GR Down+Inject (10 layers, n_embd=%d, hc_dim=%d, n_out=%d, is_a10=%d) ===\n",
                n_embd, hc_dim, n_out, int(is_a10));
    std::printf("%-4s | %-18s | %9s | %8s | %8s\n", "M", "variant", "us/call", "GB/s", "vs_ref");

    for (int rows : {6, 8, 16, 20, 32}) {
        double ref_us = 0.0;
        const size_t xn_b = 2ULL * size_t(rows) * size_t(hc_dim);
        const size_t lo_b = 2ULL * size_t(rows) * size_t(hc_lr);
        const size_t w0_b = size_t(down_rb) * size_t(hc_lr);
        const size_t part_b = 16ULL * 8ULL * (rows > 16 ? 512ULL : 256ULL) * 4ULL;
        const size_t arr_b = 16ULL * 4ULL;

        // Pre-M rotating cold-cache warmup (10x10 layers) to stabilize GPU clocks & SLC before first variant.
        for (int w = 0; w < 10; ++w) {
            for (int l = 0; l < kLayers; ++l) {
                md::gr_a10_down_inj_simt_k8_raw(
                    wd_k8[size_t(l)]->ptr, nullptr, true, d_xnh.ptr, d_loh.ptr, d_inj.as(),
                    hc_dim, hc, hc_lr, rows, s);
            }
        }
        ck(g::stream_synchronize(s));

        if (is_a10) {
            for (bool is_k8 : {false, true}) {
                const char* dk = is_k8
                    ? (rows > 16 ? "poly_a10_gr_down_v5_q8_k8_m32" : "poly_a10_gr_down_v5_q8_k8_m16")
                    : (rows > 16 ? "poly_a10_gr_down_v5_q8_0_m32" : "poly_a10_gr_down_v5_q8_0_m16");
                auto run_v5 = [&](int l) {
                    const void* wd_p = is_k8 ? wd_k8[size_t(l)]->ptr : wd_raw[size_t(l)]->ptr;
                    const void* wi_p = static_cast<const uint8_t*>(wd_p) + merged_inj_off;
                    g::metal::ParallelScope par(s, true);
                    md::gr_a10_inj_v5_raw(is_k8, wi_p, d_xnh.ptr, d_inj.as(), hc_dim, hc, rows, s, false);
                    L32DownRawArgs ad{};
                    ad.w_down = wd_p;
                    ad.xn_h = d_xnh.ptr;
                    ad.lo_h = d_loh.ptr;
                    ad.down_part = d_part.ptr;
                    ad.down_arrive = d_arrive.ptr;
                    ad.row_bytes = down_rb;
                    ad.hc_dim = hc_dim;
                    ad.hc_lr = hc_lr;
                    ad.n_out = hc_lr;
                    ad.rows = rows;
                    ad.sk = 8;
                    ad.arrive_stride = 1u;
                    const void* ptrs[5] = {wd_p, d_xnh.ptr, d_loh.ptr, d_part.ptr, d_arrive.ptr};
                    const g::metal::Access modes[5] = {
                        g::metal::Access::R, g::metal::Access::R, g::metal::Access::W,
                        g::metal::Access::RW, g::metal::Access::RW};
                    const size_t sizes[5] = {w0_b, xn_b, lo_b, part_b, arr_b};
                    md::dispatch("poly_gr_a10", md::gr_a10_source(), dk, ad, s,
                                 {uint32_t(hc_lr / 16), 8u, 1u}, 128u,
                                 {ptrs, 5u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
                };
                const double us = bench_us(run_v5);
                if (!is_k8) ref_us = us;
                const double gbps = (down_bytes + double(xn_b + lo_b)) / (us * 1e3);
                std::printf("%-4d | %-18s | %7.2fus | %6.1fGB | %7.2fx\n",
                            rows, is_k8 ? "v5_k8_sk8" : "v5_raw_sk8", us, gbps, ref_us / us);
            }
        }

        const double prod_us = bench_us([&](int l) {
            md::gr_a10_down_inj_simt_k8_raw(
                wd_k8[size_t(l)]->ptr, nullptr, true, d_xnh.ptr, d_loh.ptr, d_inj.as(),
                hc_dim, hc, hc_lr, rows, s);
        });
        if (ref_us <= 0.0) ref_us = prod_us;
        const double prod_gbps = (down_bytes + double(xn_b + lo_b)) / (prod_us * 1e3);
        std::printf("%-4d | %-18s | %7.2fus | %6.1fGB | %7.2fx\n",
                    rows, "simt_k8(prod)", prod_us, prod_gbps, ref_us / prod_us);
    }

    std::printf("\n=== Line 32B SLC-Cold GR Up + Gate-Mean (10 layers, n_embd=%d, hc_lr=%d, is_a10=%d) ===\n",
                n_embd, hc_lr, int(is_a10));
    std::printf("%-4s | %-18s | %9s | %8s | %8s\n", "M", "variant", "us/call", "GB/s", "vs_ref");

    for (int rows : {6, 8, 16, 20, 32}) {
        double ref_us = 0.0;
        const size_t xn_b = 2ULL * size_t(rows) * size_t(hc_dim);
        const size_t lo_b = 2ULL * size_t(rows) * size_t(hc_lr);
        const size_t out_b = 4ULL * size_t(rows) * size_t(n_embd);
        const size_t xh_b = 2ULL * size_t(rows) * size_t(n_embd);
        const double io_b = up_bytes + double(lo_b + xn_b + out_b + xh_b);

        if (rows <= 8) {
            for (int w = 0; w < 10; ++w) {
                for (int l = 0; l < kLayers; ++l) {
                    md::gr_a10_up_simt_k8_raw(wu_k8[size_t(l)]->ptr, d_loh.ptr, d_xnh.ptr,
                                              d_mix.as(), d_xh.ptr, n_embd, hc_lr, rows, s);
                }
            }
            ck(g::stream_synchronize(s));
        }

        if (is_a10) {
            for (bool is_k8 : {false, true}) {
                const char* uk = is_k8 ? "poly_a10_gr_up_v5_q8_k8" : "poly_a10_gr_up_v5_q8_0";
                const double us = bench_us([&](int l) {
                    const void* wu_p = is_k8 ? wu_k8[size_t(l)]->ptr : wu_raw[size_t(l)]->ptr;
                    L32UpRawArgs au{};
                    au.w_up = wu_p;
                    au.lo_h = d_loh.ptr;
                    au.xn_h = d_xnh.ptr;
                    au.out_mixed = d_mix.as();
                    au.out_xh = d_xh.ptr;
                    au.row_bytes = up_rb;
                    au.n_embd = n_embd;
                    au.hc_lr = hc_lr;
                    au.rows = rows;
                    const void* ptrs[5] = {wu_p, d_loh.ptr, d_xnh.ptr, d_mix.ptr, d_xh.ptr};
                    const g::metal::Access modes[5] = {
                        g::metal::Access::R, g::metal::Access::R, g::metal::Access::R,
                        g::metal::Access::W, g::metal::Access::W};
                    const size_t sizes[5] = {wu_one.raw.size(), lo_b, xn_b, out_b, xh_b};
                    md::dispatch("poly_gr_a10", md::gr_a10_source(), uk, au, s,
                                 {uint32_t((n_embd + 15) / 16), 1u, 1u}, 256u,
                                 {ptrs, 5u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
                });
                if (!is_k8) ref_us = us;
                std::printf("%-4d | %-18s | %7.2fus | %6.1fGB | %7.2fx\n",
                            rows, is_k8 ? "up_v5_k8" : "up_v5_raw", us, io_b / (us * 1e3), ref_us / us);
            }
        }
        if (rows <= 8) {
            const double us = bench_us([&](int l) {
                md::gr_a10_up_simt_k8_raw(wu_k8[size_t(l)]->ptr, d_loh.ptr, d_xnh.ptr,
                                          d_mix.as(), d_xh.ptr, n_embd, hc_lr, rows, s);
            });
            if (ref_us <= 0.0) ref_us = us;
            std::printf("%-4d | %-18s | %7.2fus | %6.1fGB | %7.2fx\n",
                        rows, "up_simt_k8", us, io_b / (us * 1e3), ref_us / us);
        }
    }
    return 0;
}

int test_apple9_gr_simt_k8_standalone(g::Stream s) {
    int bad = 0;
    if (p::metal_gr_simt_k8_standalone_enabled() || md::gr_simt_k8_scratch_allocated_bytes() != 0) {
        std::printf("FAIL apple9_gr_simt_k8: default OFF check failed (enabled=%d scratch=%zu)\n",
                    int(p::metal_gr_simt_k8_standalone_enabled()),
                    md::gr_simt_k8_scratch_allocated_bytes());
        return 1;
    }
    if (md::hw_topo().gpu_gen < 16) {
        p::metal_gr_a10_set_down_inj_simt_k8_override(1);
        if (p::metal_gr_simt_k8_standalone_enabled()) {
            std::printf("FAIL pre-apple9: gr standalone simt_k8 enabled on gpu_gen=%d\n", md::hw_topo().gpu_gen);
            ++bad;
        }
        p::metal_gr_a10_set_down_inj_simt_k8_override(-1);
        return bad;
    }

    p::metal_gr_a10_set_down_inj_simt_k8_override(1);
    if (p::metal_gr_a10_enabled() || p::metal_gr_a10_down_inj_simt_k8_enabled() ||
        !p::metal_gr_simt_k8_standalone_enabled()) {
        std::printf("FAIL apple9_gr_simt_k8: gate mismatch (a10=%d a10_simt=%d standalone=%d)\n",
                    int(p::metal_gr_a10_enabled()), int(p::metal_gr_a10_down_inj_simt_k8_enabled()),
                    int(p::metal_gr_simt_k8_standalone_enabled()));
        p::metal_gr_a10_set_down_inj_simt_k8_override(-1);
        return 1;
    }

    p::warm_gr_a10_pipelines();
    constexpr size_t kWantSimtScratch = (256ULL + 4ULL + 64ULL) * 1024ULL;
    if (md::gr_a10_scratch_allocated_bytes() != 0 ||
        md::gr_simt_k8_scratch_allocated_bytes() != kWantSimtScratch) {
        std::printf("FAIL apple9_gr_simt_k8: scratch mismatch (a10=%zu simt=%zu want=%zu)\n",
                    md::gr_a10_scratch_allocated_bytes(),
                    md::gr_simt_k8_scratch_allocated_bytes(), kWantSimtScratch);
        ++bad;
    }

    constexpr int n_embd = 512;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr float eps = 1e-6f;
    constexpr float kRelTol = 3e-3f;
    std::mt19937 rng(73109u);

    auto wd_merged = make_q8_weight(hc_dim, hc_lr + hc, rng);
    auto wd_only = make_q8_weight(hc_dim, hc_lr, rng);
    auto wi_sep = make_q8_weight(hc_dim, hc, rng);
    auto wu = make_q8_weight(hc_lr, hc_dim, rng);

    Buffer d_wd_raw(wd_merged.raw.size()), d_wd_k8(wd_merged.raw.size());
    Buffer d_wd_only_k8(wd_only.raw.size()), d_wi_k8(wi_sep.raw.size());
    Buffer d_wu_raw(wu.raw.size()), d_wu_k8(wu.raw.size());
    d_wd_raw.put(wd_merged.raw.data(), wd_merged.raw.size());
    d_wd_k8.put(wd_merged.raw.data(), wd_merged.raw.size());
    d_wd_only_k8.put(wd_only.raw.data(), wd_only.raw.size());
    d_wi_k8.put(wi_sep.raw.data(), wi_sep.raw.size());
    d_wu_raw.put(wu.raw.data(), wu.raw.size());
    d_wu_k8.put(wu.raw.data(), wu.raw.size());

    p::repack_q8_0_to_k8_inplace_gpu(d_wd_k8.ptr, hc_dim, hc_lr + hc, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wd_only_k8.ptr, hc_dim, hc_lr, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wi_k8.ptr, hc_dim, hc, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wu_k8.ptr, hc_lr, hc_dim, s);
    ck(g::stream_synchronize(s));

    p::metal_planar_pack_register(d_wd_k8.ptr, wd_merged.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
    p::metal_planar_pack_register(d_wd_only_k8.ptr, wd_only.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr);
    p::metal_planar_pack_register(d_wi_k8.ptr, wi_sep.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc);
    p::metal_planar_pack_register(d_wu_k8.ptr, wu.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);

    auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
    for (float& v : wn) v += 1.0f;
    Buffer d_wn(wn);

    struct Case { int rows; bool apply; bool sep_inj; };
    static constexpr Case kCases[] = {
        {1, false, false},
        {4, true,  false},
        {8, false, true},
        {8, true,  true},
    };
    for (const auto& c : kCases) {
        auto r0 = rand_vec(size_t(c.rows) * size_t(hc_dim), rng, 0.8f);
        auto bo = rand_vec(size_t(c.rows) * size_t(n_embd), rng, 0.5f);
        auto pinj = rand_vec(size_t(c.rows) * size_t(hc), rng, 1.0f);
        Buffer d_r(r0), d_bo(bo), d_pinj(pinj);
        Buffer d_mix(size_t(c.rows) * size_t(n_embd) * sizeof(float));
        Buffer d_inj(size_t(c.rows) * size_t(hc) * sizeof(float));
        ck(g::memset_async(d_mix.ptr, 0xFF, size_t(c.rows) * size_t(n_embd) * sizeof(float), s));
        ck(g::memset_async(d_inj.ptr, 0xFF, size_t(c.rows) * size_t(hc) * sizeof(float), s));

        std::vector<float> r_ref, inj_ref, mix_ref;
        run_fp64_gr_ref(r0, bo, pinj, wn,
                        c.sep_inj ? wd_only.fp32 : wd_merged.fp32,
                        c.sep_inj ? wi_sep.fp32 : std::vector<float>{},
                        wu.fp32,
                        c.apply, /*has_inject=*/true, c.sep_inj,
                        n_embd, hc, hc_lr, c.rows, eps, r_ref, inj_ref, mix_ref);

        void* out_xh = nullptr;
        const bool ok = p::metal_gr_a10_read(
            8, c.sep_inj ? d_wd_only_k8.ptr : d_wd_k8.ptr,
            c.sep_inj ? 8 : 0, c.sep_inj ? d_wi_k8.ptr : nullptr,
            /*has_inject=*/true,
            8, d_wu_k8.ptr,
            d_r.as(),
            c.apply ? d_bo.as() : nullptr,
            c.apply ? d_pinj.as() : nullptr,
            d_wn.as(), d_mix.as(), d_inj.as(), &out_xh,
            n_embd, hc, hc_lr, c.rows, eps, s, /*use_cached_part_ss=*/false);
        if (!ok || !out_xh) {
            std::printf("FAIL apple9_gr_simt_k8: read failed (rows=%d apply=%d sep=%d ok=%d xh=%p)\n",
                        c.rows, int(c.apply), int(c.sep_inj), int(ok), out_xh);
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));

        auto got_r = d_r.read(r_ref.size());
        auto got_mix = d_mix.read(mix_ref.size());
        auto got_inj = d_inj.read(inj_ref.size());
        auto er = eval_l2_err(got_r, r_ref);
        auto em = eval_l2_err(got_mix, mix_ref);
        auto ei = eval_l2_err(got_inj, inj_ref);
        if (!er.finite || er.max_abs > 1e-4f || !em.finite || em.rel_err >= kRelTol ||
            !ei.finite || ei.rel_err >= kRelTol) {
            std::printf("FAIL apple9_gr_simt_k8(rows=%d apply=%d sep=%d): r_max=%g mix_rel=%.3e inj_rel=%.3e\n",
                        c.rows, int(c.apply), int(c.sep_inj), er.max_abs, em.rel_err, ei.rel_err);
            ++bad;
        }
        std::vector<uint16_t> got_xh_u16(mix_ref.size());
        ck(g::memcpy_sync(got_xh_u16.data(), out_xh, got_xh_u16.size() * sizeof(uint16_t), g::kDeviceToHost));
        for (size_t i = 0; i < mix_ref.size(); ++i) {
            const uint16_t exp_u16 = ggml_fp32_to_fp16(std::clamp(got_mix[i], -65504.0f, 65504.0f));
            if (got_xh_u16[i] != exp_u16) {
                std::printf("FAIL apple9_gr_simt_k8(rows=%d): out_xh mismatch at %zu\n", c.rows, i);
                ++bad;
                break;
            }
        }
    }

    // Safe rejections: raw Q8_0 weights, mixed K8/raw, rows=9, use_cached_part_ss=true
    {
        auto r0 = rand_vec(size_t(9) * size_t(hc_dim), rng, 0.5f);
        Buffer d_r(r0);
        Buffer d_mix(size_t(9) * size_t(n_embd) * sizeof(float));
        Buffer d_inj(size_t(9) * size_t(hc) * sizeof(float));
        void* xh = reinterpret_cast<void*>(0x1);
        if (p::metal_gr_a10_read(8, d_wd_raw.ptr, 0, nullptr, true, 8, d_wu_raw.ptr,
                                 d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), &xh,
                                 n_embd, hc, hc_lr, 4, eps, s, false) || xh != nullptr) {
            std::printf("FAIL apple9_gr_simt_k8: raw Q8_0 was not safely rejected\n");
            ++bad;
        }
        xh = reinterpret_cast<void*>(0x1);
        if (p::metal_gr_a10_read(8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_raw.ptr,
                                 d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), &xh,
                                 n_embd, hc, hc_lr, 4, eps, s, false) || xh != nullptr) {
            std::printf("FAIL apple9_gr_simt_k8: mixed K8/raw was not safely rejected\n");
            ++bad;
        }
        xh = reinterpret_cast<void*>(0x1);
        if (p::metal_gr_a10_read(8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                                 d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), &xh,
                                 n_embd, hc, hc_lr, 9, eps, s, false) || xh != nullptr) {
            std::printf("FAIL apple9_gr_simt_k8: rows=9 was not safely rejected\n");
            ++bad;
        }
        xh = reinterpret_cast<void*>(0x1);
        if (p::metal_gr_a10_read(8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                                 d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), &xh,
                                 n_embd, hc, hc_lr, 4, eps, s, true) || xh != nullptr) {
            std::printf("FAIL apple9_gr_simt_k8: use_cached_part_ss=true was not safely rejected\n");
            ++bad;
        }
    }

    p::metal_planar_pack_unregister_range(d_wd_k8.ptr, wd_merged.raw.size());
    p::metal_planar_pack_unregister_range(d_wd_only_k8.ptr, wd_only.raw.size());
    p::metal_planar_pack_unregister_range(d_wi_k8.ptr, wi_sep.raw.size());
    p::metal_planar_pack_unregister_range(d_wu_k8.ptr, wu.raw.size());
    p::metal_gr_a10_set_down_inj_simt_k8_override(-1);

    if (p::metal_gr_simt_k8_standalone_enabled() || md::gr_a10_scratch_allocated_bytes() != 0) {
        std::printf("FAIL apple9_gr_simt_k8: post-reset check failed\n");
        ++bad;
    }
    if (bad == 0) {
        std::printf("PASS Apple9+ standalone gr_simt_k8 end-to-end (rows=1/4/8, fused+sep, out_xh, safe raw reject, 0 A10 scratch)\n");
    }
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool do_bench_l32 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") do_bench = true;
        if (std::string_view(argv[i]) == "--bench-l32") do_bench_l32 = true;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    int bad = 0;
    const bool is_a10 = md::is_apple10();
    std::printf("gr_a10_parity: is_apple10=%d, optimize=%d, dense_a10=%d, gr_a10=%d, v3=%d, v3_norm=%d, v5=%d, v5_sk=%d, simt_k8=%d\n",
                int(is_a10), int(g::metal::optimize()), int(p::metal_dense_a10_enabled()),
                int(p::metal_gr_a10_enabled()), int(p::metal_gr_a10_v3_enabled()),
                int(p::metal_gr_a10_v3_norm_enabled()), int(p::gr_a10_v5_enabled()),
                p::metal_gr_a10_v5_sk(), int(p::metal_gr_a10_down_inj_simt_k8_enabled()));

    if (do_bench_l32) {
        bad += check_compile_all_pipelines();
        if (bad == 0) bad += run_l32_bench(s, is_a10);
        ck(g::stream_destroy(s));
        std::printf("%s: %d failures\n", bad == 0 ? "PASS" : "FAIL", bad);
        return bad == 0 ? 0 : 1;
    }

    if (!is_a10) {
        if (p::metal_gr_a10_enabled() || p::metal_gr_a10_v3_enabled() ||
            p::metal_gr_a10_v3_norm_enabled() || p::gr_a10_v5_enabled()) {
            std::printf("FAIL non-Apple10: gr_a10/v3/v3_norm/v5 enabled returned true\n");
            ++bad;
        }
        p::warm_gr_a10_pipelines();
        if (md::gr_a10_scratch_allocated_bytes() != 0) {
            std::printf("FAIL non-Apple10: warm_gr_a10_pipelines allocated %zu bytes (expected 0)\n",
                        md::gr_a10_scratch_allocated_bytes());
            ++bad;
        }
        if (p::metal_gr_a10_fits(8, 0, nullptr, true, 8, 2048, 4, 256, 8)) {
            std::printf("FAIL non-Apple10: metal_gr_a10_fits returned true\n");
            ++bad;
        }
        void* xh = reinterpret_cast<void*>(0x1);
        if (p::metal_gr_a10_read(8, nullptr, 0, nullptr, true, 8, nullptr,
                                 nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &xh,
                                 2048, 4, 256, 8, 1e-6f, s) || xh != nullptr) {
            std::printf("FAIL non-Apple10: metal_gr_a10_read returned true or left xh non-null\n");
            ++bad;
        }
        if (p::metal_gr_a10_moe_combine_gr_write_ss(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                    nullptr, 0, 2048, 8, 4, 8, s)) {
            std::printf("FAIL non-Apple10: metal_gr_a10_moe_combine_gr_write_ss returned true\n");
            ++bad;
        }
        // Toggle every override (v3, v3_norm, v5, v5_sk, pad_arrive) on non-Apple10 and verify 0 extra VRAM & disabled gates
        for (int v3_ov : {0, 1}) {
            for (int nm_ov : {0, 1}) {
                for (int v5_ov : {0, 1}) {
                    for (int sk_ov : {4, 8}) {
                        for (int pad_ov : {0, 1}) {
                            for (int gz2_ov : {0, 1}) {
                                p::metal_gr_a10_set_override(1);
                                p::metal_gr_a10_v3_set_override(v3_ov);
                                p::metal_gr_a10_v3_norm_set_override(nm_ov);
                                p::metal_gr_a10_set_v5_override(v5_ov);
                                p::metal_gr_a10_set_v5_sk_override(sk_ov);
                                p::metal_gr_a10_set_pad_arrive_override_for_test(pad_ov);
                                p::metal_gr_a10_set_v5_gz2_override(gz2_ov);
                                if (p::metal_gr_a10_enabled() || p::metal_gr_a10_v3_enabled() ||
                                    p::metal_gr_a10_v3_norm_enabled() || p::gr_a10_v5_enabled() ||
                                    p::metal_gr_a10_pad_arrive_enabled() || p::metal_gr_a10_v5_gz2_enabled()) {
                                    std::printf("FAIL non-Apple10: override enabled gr_a10 (v3=%d nm=%d v5=%d sk=%d pad=%d gz2=%d)\n",
                                                v3_ov, nm_ov, v5_ov, sk_ov, pad_ov, gz2_ov);
                                    ++bad;
                                }
                                if (md::gr_a10_pad_arrive_flag_on() != (pad_ov != 0)) {
                                    std::printf("FAIL non-Apple10: pad_arrive flag mismatch (%d != %d)\n",
                                                int(md::gr_a10_pad_arrive_flag_on()), pad_ov);
                                    ++bad;
                                }
                                if (md::gr_a10_v5_gz2_flag_on() != (gz2_ov != 0)) {
                                    std::printf("FAIL non-Apple10: v5_gz2 flag mismatch (%d != %d)\n",
                                                int(md::gr_a10_v5_gz2_flag_on()), gz2_ov);
                                    ++bad;
                                }
                                if (p::metal_gr_a10_v5_sk() != sk_ov) {
                                    std::printf("FAIL non-Apple10: v5_sk override mismatch (%d != %d)\n",
                                                p::metal_gr_a10_v5_sk(), sk_ov);
                                    ++bad;
                                }
                                p::warm_gr_a10_pipelines();
                                if (md::gr_a10_scratch_allocated_bytes() != 0 ||
                                    md::gr_a10_down_arrive_tiles() != 0) {
                                    std::printf("FAIL non-Apple10: allocated %zu bytes (tiles=%u) under overrides\n",
                                                md::gr_a10_scratch_allocated_bytes(),
                                                md::gr_a10_down_arrive_tiles());
                                    ++bad;
                                }
                            }
                        }
                    }
                }
            }
        }
        p::metal_gr_a10_set_v5_gz2_override(-1);
        p::metal_gr_a10_set_pad_arrive_override_for_test(-1);
        p::metal_gr_a10_set_v5_sk_override(-1);
        p::metal_gr_a10_set_v5_override(-1);
        p::metal_gr_a10_v3_norm_set_override(-1);
        p::metal_gr_a10_v3_set_override(-1);
        p::metal_gr_a10_set_override(-1);
        std::printf("PASS non-Apple10 policy & zero-VRAM gates (0 bytes allocated across v1/v3/v5/pad_arrive overrides)\n");

        // Live GPU parity for pure-Metal kernels (norm_write_h + moe_combine_ss + apply_norm_h + inj_v5_{q8_0,q8_k8}),
        // Apple9+ standalone SIMT K8 end-to-end read, q4_gr_* Q8_0_K8 safe rejection, and compile-check all 18 MSL pipelines.
        bad += test_apple9_gr_simt_k8_standalone(s);
        bad += test_norm_write_h_parity(s);
        bad += test_moe_combine_ss_and_apply_norm_parity(s);
        bad += test_inj_v5_parity(s);
        bad += test_down_inj_simt_k8_parity(s, /*is_a10=*/false);
        bad += test_q4_gr_q8_k8_safe_reject(s);
        bad += check_compile_all_pipelines();
        if (do_bench) {
            bad += run_l32_bench(s, /*is_a10=*/false);
        }
    } else {
        bad += test_apple10_policy(s);
        bad += test_norm_write_h_parity(s);
        bad += test_moe_combine_ss_and_apply_norm_parity(s);
        bad += test_inj_v5_parity(s);
        bad += test_down_inj_simt_k8_parity(s, /*is_a10=*/true);
        bad += test_q4_gr_q8_k8_safe_reject(s);
        bad += check_compile_all_pipelines();
        p::metal_dense_a10_set_override(1);
        p::metal_gr_a10_set_override(1);
        p::warm_gr_a10_pipelines();
        const uint32_t want_stride = p::metal_gr_a10_pad_arrive_enabled() ? 32u : 1u;
        const uint32_t want_tiles =
            (want_stride == 32u && md::gr_a10_v5_gz2_flag_on() && p::gr_a10_v5_enabled()) ? 32u : 16u;
        const size_t want_bytes =
            32ULL * 4ULL * 4096ULL * 2ULL +
            32ULL * 256ULL * 2ULL +
            32ULL * 8ULL * 512ULL * 4ULL +
            (want_stride == 32u ? (size_t(want_tiles) * 32ULL * 4ULL) : (32ULL * 4ULL)) +
            32ULL * 4ULL * 32ULL * 4ULL +
            32ULL * 4096ULL * 2ULL;
        if (md::gr_a10_scratch_allocated_bytes() != want_bytes || md::gr_a10_down_arrive_stride() != want_stride ||
            md::gr_a10_down_arrive_tiles() != want_tiles) {
            std::printf("FAIL Apple10: warm_gr_a10_pipelines bytes=%zu (want %zu) stride=%u (want %u) tiles=%u (want %u)\n",
                        md::gr_a10_scratch_allocated_bytes(), want_bytes,
                        md::gr_a10_down_arrive_stride(), want_stride,
                        md::gr_a10_down_arrive_tiles(), want_tiles);
            ++bad;
        }
        // Existing Checkpoint #3 v1 parity, stress & graph replay (intact!)
        p::metal_gr_a10_v3_set_override(0);
        p::metal_gr_a10_set_v5_override(0);
        bad += test_apple10_full_parity(s);
        bad += test_apple10_splitk_stress(s, /*use_v3=*/false, /*rows=*/8);
        bad += test_apple10_graph_replay(s);

        // v3 (down_v3_fast + up_v3a + V3_NORM=1) full parity, Split-K stress (m16 & m32), & ICB 3x replay
        bad += test_apple10_v3_parity(s);
        bad += test_apple10_splitk_stress(s, /*use_v3=*/true, /*rows=*/8);
        bad += test_apple10_splitk_stress(s, /*use_v3=*/true, /*rows=*/24);
        bad += test_apple10_v3_graph_replay(s, /*with_moe_ss=*/false);
        bad += test_apple10_v3_graph_replay(s, /*with_moe_ss=*/true);

        // v5 (raw Q8_0 + TileQ8_0_K8, sk=4/8, ParallelScope(inj, down), direct device-half up) with PAD_ARRIVE=0 & 1
        for (int pad_arrive : {0, 1}) {
            bad += test_apple10_v5_parity(s, pad_arrive);
            for (bool use_k8 : {false, true}) {
                for (int sk : {4, 8}) {
                    bad += test_apple10_v5_splitk_stress(s, use_k8, sk, /*rows=*/8, pad_arrive);
                    bad += test_apple10_v5_splitk_stress(s, use_k8, sk, /*rows=*/24, pad_arrive);
                    bad += test_apple10_v5_graph_replay(s, use_k8, sk, /*with_moe_ss=*/false, pad_arrive);
                    bad += test_apple10_v5_graph_replay(s, use_k8, sk, /*with_moe_ss=*/true, pad_arrive);
                }
            }
        }

        // v5_gz2 (grid.z=2 single-acc down/up + r4 inject, rows=17..32; rows=16 unchanged)
        for (int pad_arrive : {0, 1}) {
            bad += test_apple10_v5_gz2_parity(s, pad_arrive);
        }

        if (do_bench) {
            run_apple10_bench(s);
            bad += run_apple10_v5_cold_bench(s);
            bad += run_l32_bench(s, /*is_a10=*/true);
        }
        p::metal_gr_a10_set_pad_arrive_override_for_test(-1);
        p::metal_gr_a10_set_v5_sk_override(-1);
        p::metal_gr_a10_set_v5_override(-1);
        p::metal_gr_a10_v3_norm_set_override(-1);
        p::metal_gr_a10_v3_set_override(-1);
        p::metal_gr_a10_set_override(-1);
        p::metal_dense_a10_set_override(-1);
    }

    ck(g::stream_destroy(s));
    std::printf("%s: %d failures\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}
