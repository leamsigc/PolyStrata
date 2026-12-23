// metal/poly_tests/gdn_l24_parta_parity.cpp - Unit parity, HW/env gates, RTNE bit-exactness,
// 1000-step BF16 drift, 24B multi-seq adjoint parity (+ --bench), and checkpoint pack/unpack aliasing tests
// for PolyStrata Line 24 Part A (STRATA_METAL_GDN_STATE_BF16 + STRATA_METAL_GDN_A10_SEQS_ADJOINT).
#include "test_utils.hpp"
#include "../src/poly/gdn_a10.hpp"
#include "../src/poly/hw_topo.hpp"
#include "gdn_state_bf16.hpp"
#include "poly_tree.hpp"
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
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

constexpr int kDim = 128;

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

std::vector<uint16_t> pack_bf16_vec(const std::vector<float>& f) {
    std::vector<uint16_t> b(f.size());
    for (size_t i = 0; i < f.size(); ++i) b[i] = p::gdn_f32_to_bf16_rtne(f[i]);
    return b;
}

std::vector<float> unpack_bf16_vec(const std::vector<uint16_t>& b) {
    std::vector<float> f(b.size());
    for (size_t i = 0; i < b.size(); ++i) {
        const uint32_t u = p::gdn_bf16_to_f32_bits(b[i]);
        std::memcpy(&f[i], &u, 4);
    }
    return f;
}

std::vector<float> fp16_to_f32(const std::vector<uint16_t>& h) {
    std::vector<float> f(h.size());
    for (size_t i = 0; i < h.size(); ++i) f[i] = ggml_fp16_to_fp32(h[i]);
    return f;
}

struct ErrStat {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double rel_max = 0.0;
    bool ok = true;
};

ErrStat cmp_f32(const std::vector<float>& got, const std::vector<float>& ref, double rel_l2_tol, double rel_max_tol = 0.05) {
    ErrStat st;
    if (got.size() != ref.size()) {
        st.ok = false;
        return st;
    }
    double diff2 = 0.0, ref2 = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            st.max_abs = std::numeric_limits<double>::infinity();
            st.rel_l2 = std::numeric_limits<double>::infinity();
            st.rel_max = std::numeric_limits<double>::infinity();
            st.ok = false;
            return st;
        }
        const double d = double(got[i]) - double(ref[i]);
        const double r = double(ref[i]);
        st.max_abs = std::max(st.max_abs, std::fabs(d));
        max_ref = std::max(max_ref, std::fabs(r));
        diff2 += d * d;
        ref2 += r * r;
    }
    st.rel_l2 = std::sqrt(diff2) / (1e-8 + std::sqrt(ref2));
    st.rel_max = st.max_abs / (1e-6 + max_ref);
    st.ok = (st.rel_l2 <= rel_l2_tol && st.rel_max <= rel_max_tol);
    return st;
}

inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : std::log(1.0f + std::exp(x));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

// Reference CPU FP32 calculation matching Qwen4 RO GDN (tree or linear, arbitrary branching, truncated dt_spec->n).
void cpu_gdn_ro_seqs_ref(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                         const std::vector<std::vector<float>>& pasts,
                         const std::vector<std::vector<float>>& states,
                         const std::vector<int>& firsts, const std::vector<int>& srows_vec,
                         const float* dt, const float* a_vec, const float* o_norm,
                         const p::PolyTreeSpec* trees, const int* seq_ids,
                         int vh, int kh, int total_rows, float eps,
                         std::vector<float>& out_raw_qkv, std::vector<float>& out_qkv,
                         std::vector<float>& out_alpha, std::vector<float>& out_beta,
                         std::vector<float>& out_gated) {
    const int ch = 2 * kh + vh;
    const int cdim = ch * kDim;
    const int dinner = vh * kDim;
    out_raw_qkv.assign(size_t(total_rows) * cdim, 0.0f);
    out_qkv.assign(size_t(total_rows) * cdim, 0.0f);
    out_alpha.assign(size_t(total_rows) * vh, 0.0f);
    out_beta.assign(size_t(total_rows) * vh, 0.0f);
    out_gated.assign(size_t(total_rows) * dinner, 0.0f);

    const int n_seqs = (int) firsts.size();
    for (int si = 0; si < n_seqs; ++si) {
        const int f = firsts[si];
        const int sr = srows_vec[si];
        const int ti = seq_ids ? seq_ids[si] : si;
        const p::PolyTreeSpec* tr = trees ? &trees[ti] : nullptr;
        const bool is_tree = (tr != nullptr && tr->is_linear == 0);
        const int n_valid = tr ? std::min(sr, (int) tr->n) : sr;
        const auto& past = pasts[si];
        const auto& st0 = states[si];

        // Stage 1: conv4 + SiLU + L2 norm + alpha/beta
        for (int t = 0; t < n_valid; ++t) {
            const int row = f + t;
            const float* qg = qkv_gate + size_t(row) * (cdim + dinner);
            const float* ba = beta_alpha + size_t(row) * (2 * vh);
            for (int c = 0; c < cdim; ++c) {
                const float* cw = conv_w + size_t(c) * 4;
                auto lag = [&](int k) -> float {
                    if (is_tree) {
                        const int anc = (int) tr->gdn_anc[t][k];
                        if (anc < 0) return past[size_t(c) * 3 + (3 + anc)];
                        return out_raw_qkv[size_t(f + anc) * cdim + c];
                    }
                    const int anc = t - (3 - k);
                    if (anc < 0) return past[size_t(c) * 3 + (3 + anc)];
                    return out_raw_qkv[size_t(f + anc) * cdim + c];
                };
                const float v_raw = qg[c];
                out_raw_qkv[size_t(row) * cdim + c] = v_raw;
                const float sum = lag(0) * cw[0] + lag(1) * cw[1] + lag(2) * cw[2] + v_raw * cw[3];
                out_qkv[size_t(row) * cdim + c] = silu_f32(sum);
            }
            for (int h = 0; h < kh; ++h) {
                float qs = 0.0f, ks = 0.0f;
                float* qp = out_qkv.data() + size_t(row) * cdim + h * kDim;
                float* kp = qp + kh * kDim;
                for (int i = 0; i < kDim; ++i) {
                    qs += qp[i] * qp[i];
                    ks += kp[i] * kp[i];
                }
                const float qi = 1.0f / (std::sqrt(qs + eps) * std::sqrt(float(kDim)));
                const float ki = 1.0f / std::sqrt(ks + eps);
                for (int i = 0; i < kDim; ++i) {
                    qp[i] *= qi;
                    kp[i] *= ki;
                }
            }
            for (int h = 0; h < vh; ++h) {
                out_beta[size_t(row) * vh + h] = sigmoid_f32(ba[h]);
                const float g = ba[vh + h] + dt[h];
                out_alpha[size_t(row) * vh + h] = std::exp(softplus_f32(g) * a_vec[h]);
            }
        }

        // Stage 2: tree/linear recurrence from st0 (never mutating st0)
        std::vector<std::vector<float>> node_states((size_t) n_valid);
        for (int t = 0; t < n_valid; ++t) {
            const int row = f + t;
            const int par = is_tree ? (int) tr->parent[t] : (t - 1);
            std::vector<float> cur = (par < 0) ? st0 : node_states[(size_t) par];
            const float* x = out_qkv.data() + size_t(row) * cdim;
            const float* z = qkv_gate + size_t(row) * (cdim + dinner) + cdim;
            for (int h = 0; h < vh; ++h) {
                const int hk = h % kh;
                const float* q = x + hk * kDim;
                const float* k = x + kh * kDim + hk * kDim;
                const float dc = out_alpha[size_t(row) * vh + h];
                const float sh = out_beta[size_t(row) * vh + h];
                double ss = 0.0;
                float o_h[kDim];
                for (int j = 0; j < kDim; ++j) {
                    float* col = cur.data() + (size_t(h) * kDim + j) * kDim;
                    const float v = x[2 * kh * kDim + h * kDim + j];
                    float sk = 0.0f;
                    for (int i = 0; i < kDim; ++i) sk += dc * col[i] * k[i];
                    const float delta = (v - sk) * sh;
                    float o = 0.0f;
                    for (int i = 0; i < kDim; ++i) {
                        const float nv = dc * col[i] + k[i] * delta;
                        col[i] = nv;
                        o += nv * q[i];
                    }
                    o_h[j] = o;
                    ss += double(o) * double(o);
                }
                const float inv = 1.0f / std::sqrt(float(ss / kDim) + eps);
                for (int j = 0; j < kDim; ++j) {
                    const float zv = z[h * kDim + j];
                    out_gated[size_t(row) * dinner + h * kDim + j] =
                        o_h[j] * inv * o_norm[j] * sigmoid_f32(zv);
                }
            }
            node_states[(size_t) t] = std::move(cur);
        }
    }
}

void fill_dev(void* ptr, int val, size_t bytes) {
    ck(g::memset_async(ptr, val, bytes, nullptr));
    ck(g::device_synchronize());
}

// Suite 1: HW & Env gates (run BEFORE touching any overrides or compiling BF16 libs).
int test_gates() {
    std::printf("\n[Suite 1] Env & HW gates\n");
    int bad = 0;
    const auto check = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("  FAIL: %s\n", msg);
            ++bad;
        }
    };

    md::MetalHwTopo m1{}; m1.gpu_gen = 13; m1.is_apple10 = false;
    md::MetalHwTopo m2{}; m2.gpu_gen = 14; m2.is_apple10 = false;
    md::MetalHwTopo m3{}; m3.gpu_gen = 15; m3.is_apple10 = false;
    md::MetalHwTopo m4{}; m4.gpu_gen = 16; m4.is_apple10 = false;
    md::MetalHwTopo m5{}; m5.gpu_gen = 17; m5.is_apple10 = true;

    check(!p::metal_gdn_state_bf16_hw_supported(m1), "M1 (gen=13) should be false");
    check(!p::metal_gdn_state_bf16_hw_supported(m2), "M2 (gen=14) should be false");
    check(p::metal_gdn_state_bf16_hw_supported(m3), "M3 (gen=15) should be true");
    check(p::metal_gdn_state_bf16_hw_supported(m4), "M4 (gen=16) should be true");
    check(p::metal_gdn_state_bf16_hw_supported(m5), "M5 (apple10) should be true");

    // Default OFF checks (0 extra VRAM, 0 dispatch count).
    check(!p::metal_gdn_state_bf16_enabled(), "STRATA_METAL_GDN_STATE_BF16 default must be OFF");
    check(!p::metal_gdn_a10_seqs_adjoint_enabled(), "STRATA_METAL_GDN_A10_SEQS_ADJOINT default must be OFF");
    check(md::gdn_a10_adjoint_seqs_dispatch_count_for_test() == 0, "default OFF seqs adjoint dispatch count == 0");

    // Override toggle check (enable probe on this M3/M4/M5 Mac).
    const auto& topo = md::hw_topo();
    std::printf("  Host GPU: %s (gpu_gen=%d, is_apple10=%d)\n",
                topo.device_name.c_str(), topo.gpu_gen, int(topo.is_apple10));
    p::metal_gdn_state_bf16_set_override(1);
    const bool expect_on = p::metal_gdn_state_bf16_hw_supported(topo);
    check(p::metal_gdn_state_bf16_enabled() == expect_on, "state_bf16 override=1 matches hw_supported");
    p::metal_gdn_state_bf16_set_override(0);
    check(!p::metal_gdn_state_bf16_enabled(), "state_bf16 override=0 must be OFF");
    p::metal_gdn_state_bf16_set_override(-1);

    p::metal_gdn_a10_set_seqs_adjoint_override(0);
    check(!p::metal_gdn_a10_seqs_adjoint_enabled(), "seqs_adjoint override=0 must be OFF");
    p::metal_gdn_a10_set_seqs_adjoint_override(-1);

    std::printf("  %s (%d failures)\n", bad ? "FAIL" : "PASS", bad);
    return bad;
}

// Suite 2: RTNE bit-exact test (and diagnostic compare against native bfloat4(float4)).
int test_rtne_bit_exact() {
    std::printf("\n[Suite 2] BF16 RTNE bit-exactness\n");
    int bad = 0;

    std::vector<uint32_t> bits = {
        0x00000000u, 0x80000000u, // +0, -0
        0x00000001u, 0x00007FFFu, 0x00008000u, 0x00008001u, 0x00018000u, // subnormals & ties
        0x80000001u, 0x80008000u, 0x80018000u, // negative subnormals
        0x3F800000u, 0x3F807FFFu, 0x3F808000u, 0x3F808001u, // 1.0 even tie
        0x3F810000u, 0x3F817FFFu, 0x3F818000u, 0x3F818001u, // next odd tie
        0xBF808000u, 0xBF818000u, // negative ties
        0x7F7FFFFFu, 0x7F7F8000u, 0xFF7FFFFFu, // max finite (overflow to inf on RTNE!)
        0x7F800000u, 0xFF800000u, // +inf, -inf
        0x7FC00000u, 0x7FC01234u, 0x7F800001u, 0xFFC05678u, // quiet/signaling/neg NaNs
        0x007FFFFFu, 0x00800000u, 0x00808000u, // smallest normal boundary
        0x477FE000u, 0xC77FE000u, 0x6258D727u, 0xE258D727u, // large values
    };
    while ((bits.size() % 4) != 0) bits.push_back(0x3F800000u);
    const size_t n = bits.size();

    static const char* kSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct ProbeArgs {
    device const float4* in;
    device ushort4* out_rtne;
    device bfloat4* out_hw;
    device ushort* out_scalar;
};
inline ushort rtne1(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort(0x7FC0u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return ushort(u >> 16u);
}
inline ushort4 rtne4(float4 v) {
    uint4 u = as_type<uint4>(v);
    const bool4 is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
    const uint4 rounded = (u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u;
    return ushort4(select(rounded, uint4(0x7FC0u), is_nan));
}
kernel void probe_rtne(constant ProbeArgs& a [[buffer(0)]],
                       uint gid [[thread_position_in_grid]]) {
    float4 v = a.in[gid];
    a.out_rtne[gid] = rtne4(v);
    a.out_hw[gid] = bfloat4(v);
    a.out_scalar[gid * 4 + 0] = rtne1(v.x);
    a.out_scalar[gid * 4 + 1] = rtne1(v.y);
    a.out_scalar[gid * 4 + 2] = rtne1(v.z);
    a.out_scalar[gid * 4 + 3] = rtne1(v.w);
}
)MSL";
    std::string err;
    auto* pipe = g::metal::pipeline("poly_l24_rtne_test", kSrc, "probe_rtne", err);
    if (!pipe) {
        std::printf("  FAIL: pipeline compile error: %s\n", err.c_str());
        return 1;
    }

    Buffer d_in(n * 4), d_rtne(n * 2), d_hw(n * 2), d_sc(n * 2);
    d_in.put(bits.data(), n * 4);
    const void* res_p[4] = {d_in.ptr, d_rtne.ptr, d_hw.ptr, d_sc.ptr};
    const g::metal::Access res_m[4] = {g::metal::Access::R, g::metal::Access::W, g::metal::Access::W, g::metal::Access::W};
    const size_t res_s[4] = {n * 4, n * 2, n * 2, n * 2};
    g::metal::Resources res{res_p, 4, true, nullptr, res_m, res_s};
    struct ProbeArgs { const void* p[4]; } args{{d_in.ptr, d_rtne.ptr, d_hw.ptr, d_sc.ptr}};
    ck(g::metal::dispatch(nullptr, pipe, &args, sizeof(args), {uint32_t(n / 4), 1u, 1u}, {1u, 1u, 1u}, 0, res));
    ck(g::device_synchronize());

    const auto got_rtne = d_rtne.read<uint16_t>(n);
    const auto got_hw = d_hw.read<uint16_t>(n);
    const auto got_sc = d_sc.read<uint16_t>(n);
    int hw_diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t ref = p::gdn_f32_bits_to_bf16_rtne(bits[i]);
        if (got_rtne[i] != ref || got_sc[i] != ref) {
            std::printf("  FAIL idx=%zu bits=0x%08x ref=0x%04x vec4=0x%04x scalar=0x%04x\n",
                        i, bits[i], ref, got_rtne[i], got_sc[i]);
            ++bad;
        }
        if (got_hw[i] != ref) {
            ++hw_diffs;
            std::printf("  NOTE hw bfloat4(float4) idx=%zu bits=0x%08x ref=0x%04x hw=0x%04x\n",
                        i, bits[i], ref, got_hw[i]);
        }
    }
    std::printf("  RTNE helper mismatches=%d, native bfloat4(float4) diffs vs RTNE=%d (%s)\n",
                bad, hw_diffs, bad ? "FAIL" : "PASS");
    return bad;
}

// Suite 3: BF16 GDN kernel parity across gdn_mpp v1 (incl. #867 strided/conv4), recurrent.metal, gdn_a10, qwen4.metal + snap check.
int test_bf16_kernels() {
    std::printf("\n[Suite 3] BF16 GDN kernel parity (FP32 compute, BF16 S.s)\n");
    int bad = 0;
    std::mt19937 rng(24012026);
    const float eps = 1e-6f;

    auto report = [&](const char* name, const ErrStat& st) {
        std::printf("  %-44s rel_l2=%.3e rel_max=%.3e max_abs=%.3e %s\n",
                    name, st.rel_l2, st.rel_max, st.max_abs, st.ok ? "PASS" : "FAIL");
        if (!st.ok) ++bad;
    };

    // 3B) gdn_mpp v1 (rows=64) + #867 strided/conv4 + recurrent.metal (poly_gdn_state rows=3, poly_gdn_scan_128_tb8 rows=12 + compact snap!)
    {
        const bool prev_opt = g::metal::optimize();
        g::metal::set_optimize(true);
        const int vh = 4, kh = 2;
        const int ch = 2 * kh + vh, cdim = ch * kDim, dinner = vh * kDim;
        const auto dt = rand_vec(vh, rng, -0.4f, 0.4f);
        const auto a_vec = rand_vec(vh, rng, -1.0f, -0.1f);
        const auto o_norm = rand_vec(kDim, rng, 0.7f, 1.3f);
        const auto st0 = rand_vec(size_t(vh) * kDim * kDim, rng, -0.05f, 0.05f);
        const auto st0_bf16 = pack_bf16_vec(st0);

        auto run_recurrent = [&](const char* label, int rows, bool enable_mpp, unsigned snaps) {
            const char* prev_mpp = std::getenv("STRATA_METAL_GDN_MPP");
            std::string saved_mpp = prev_mpp ? prev_mpp : "";
            bool had_mpp = (prev_mpp != nullptr);
            setenv("STRATA_METAL_GDN_MPP", enable_mpp ? "1" : "0", 1);

            const auto qkv = rand_vec(size_t(rows) * cdim, rng, -0.4f, 0.4f);
            const auto alpha = rand_vec(size_t(rows) * vh, rng, -0.3f, 0.3f);
            const auto beta = rand_vec(size_t(rows) * vh, rng, -0.3f, 0.3f);
            const auto z = rand_vec(size_t(rows) * dinner, rng, -0.5f, 0.5f);
            Buffer d_qf(qkv), d_qb(qkv), d_af(alpha), d_ab(alpha), d_bf(beta), d_bb(beta);
            Buffer d_dt(dt), d_a(a_vec), d_z(z), d_on(o_norm);
            Buffer d_st_f(st0), d_st_b(st0_bf16.size() * 2);
            d_st_b.put(st0_bf16.data(), st0_bf16.size() * 2);
            Buffer d_out_f(size_t(rows) * dinner * 4), d_out_b(size_t(rows) * dinner * 4);

            // Compact snap_dtype_=kF32 layout: stride is in 4-byte float units = (st0.size()/2) + guard floats.
            const size_t stride_f = (st0.size() / 2) + 256;
            const size_t n_snaps = snaps ? size_t(__builtin_popcount(snaps)) : 0;
            std::vector<uint32_t> snap_init(n_snaps * stride_f + 256, 0xDEADBEEFu);
            Buffer d_snap_b(snap_init.size() * 4);
            Buffer d_snap_f((n_snaps ? n_snaps * st0.size() : 4) * 4);
            if (n_snaps) d_snap_b.put(snap_init.data(), snap_init.size() * 4);

            p::gdn_step_sigmoid(d_qf.as(), d_af.as(), d_bf.as(), d_dt.as(), d_a.as(), d_st_f.as(),
                                d_z.as(), d_on.as(), d_out_f.as(), kDim, vh, kh, rows, eps, nullptr,
                                n_snaps ? d_snap_f.ptr : nullptr, st0.size(), snaps, 0, nullptr);
            p::metal_gdn_step_sigmoid_bf16(d_qb.as(), d_ab.as(), d_bb.as(), d_dt.as(), d_a.as(), d_st_b.as(),
                                           d_z.as(), d_on.as(), d_out_b.as(), kDim, vh, kh, rows, eps, nullptr,
                                           n_snaps ? d_snap_b.ptr : nullptr, stride_f, snaps, 0, nullptr);
            ck(g::device_synchronize());
            if (had_mpp) setenv("STRATA_METAL_GDN_MPP", saved_mpp.c_str(), 1);
            else unsetenv("STRATA_METAL_GDN_MPP");

            report((std::string(label) + " out").c_str(),
                   cmp_f32(d_out_b.read(size_t(rows) * dinner), d_out_f.read(size_t(rows) * dinner), 0.02, 0.03));
            report((std::string(label) + " state").c_str(),
                   cmp_f32(unpack_bf16_vec(d_st_b.read<uint16_t>(st0.size())), d_st_f.read(st0.size()), 0.02, 0.03));
            if (n_snaps) {
                const auto sb = d_snap_b.read<uint32_t>(snap_init.size());
                const auto sf = d_snap_f.read(n_snaps * st0.size());
                bool guard_ok = true;
                for (size_t s = 0; s < n_snaps; ++s) {
                    const size_t g0 = s * stride_f + st0.size() / 2;
                    for (size_t k = 0; k < 256; ++k) {
                        if (sb[g0 + k] != 0xDEADBEEFu) guard_ok = false;
                    }
                    std::vector<uint16_t> slice_b(st0.size());
                    std::memcpy(slice_b.data(), sb.data() + s * stride_f, st0.size() * 2);
                    std::vector<float> slice_f(sf.begin() + s * st0.size(), sf.begin() + (s + 1) * st0.size());
                    report((std::string(label) + " snap[" + std::to_string(s) + "]").c_str(),
                           cmp_f32(unpack_bf16_vec(slice_b), slice_f, 0.02, 0.03));
                }
                for (size_t k = 0; k < 256; ++k) {
                    if (sb[n_snaps * stride_f + k] != 0xDEADBEEFu) guard_ok = false;
                }
                if (!guard_ok) {
                    std::printf("  FAIL: %s compact snapshot overflowed into guard sentinel!\n", label);
                    ++bad;
                }
            }
        };

        run_recurrent("gdn_mpp_v1 rows=64", 64, true, 0u);
        run_recurrent("recurrent poly_gdn_state rows=3", 3, false, 0b101u);
        run_recurrent("recurrent poly_gdn_scan_128 rows=12", 12, false, 0b10101u);

        // Also explicitly verify poly_gdn_scan_128_tb8_bf16 compiles and matches FP32.
        {
            const int rows = 12;
            const auto qkv = rand_vec(size_t(rows) * cdim, rng, -0.3f, 0.3f);
            const auto alpha = rand_vec(size_t(rows) * vh, rng, 0.5f, 0.99f);
            const auto beta = rand_vec(size_t(rows) * vh, rng, 0.1f, 0.9f);
            Buffer d_q(qkv), d_al(alpha), d_be(beta), d_sf(st0), d_sb(st0_bf16.size() * 2);
            d_sb.put(st0_bf16.data(), st0_bf16.size() * 2);
            Buffer d_of(size_t(rows) * dinner * 4), d_ob(size_t(rows) * dinner * 4);
            struct RecArgs {
                const void* p[12];
                uint64_t stride;
                int dim, heads, keys, rows;
                float eps;
                unsigned snaps;
                int snap_fmt, z_stride, ab_stride, pad;
            };
            static_assert(sizeof(RecArgs) == 144);
            std::string err;
            const std::string rec_src = [] {
                FILE* f = std::fopen(STRATA_POLY_RECURRENT_SOURCE, "rb");
                if (!f) return std::string();
                std::fseek(f, 0, SEEK_END);
                long sz = std::ftell(f);
                std::fseek(f, 0, SEEK_SET);
                std::string s((size_t) sz, '\0');
                (void) std::fread(s.data(), 1, (size_t) sz, f);
                std::fclose(f);
                return s;
            }();
            const std::string rec_bf16 = "#define STRATA_GDN_BF16 1\n" + rec_src;
            auto* p_f = g::metal::pipeline("poly_recurrent", rec_src.c_str(), "poly_gdn_scan_128_tb8", err);
            auto* p_b = g::metal::pipeline("poly_recurrent_bf16", rec_bf16.c_str(), "poly_gdn_scan_128_tb8_bf16", err);
            if (!p_f || !p_b) {
                std::printf("  FAIL: poly_gdn_scan_128_tb8[_bf16] compile: %s\n", err.c_str());
                ++bad;
            } else {
                RecArgs af{{d_q.ptr, d_al.ptr, d_be.ptr, nullptr, nullptr, d_sf.ptr, nullptr, nullptr, d_of.ptr, nullptr, nullptr, nullptr},
                           0, kDim, vh, kh, rows, eps, 0u, 0, 0, 0, 0};
                RecArgs ab = af;
                ab.p[5] = d_sb.ptr;
                ab.p[8] = d_ob.ptr;
                const void* rf[5] = {d_q.ptr, d_al.ptr, d_be.ptr, d_sf.ptr, d_of.ptr};
                const void* rb[5] = {d_q.ptr, d_al.ptr, d_be.ptr, d_sb.ptr, d_ob.ptr};
                const g::metal::Access ms[5] = {g::metal::Access::R, g::metal::Access::R, g::metal::Access::R,
                                                g::metal::Access::RW, g::metal::Access::W};
                const size_t sf_sz[5] = {qkv.size() * 4, alpha.size() * 4, beta.size() * 4, st0.size() * 4, size_t(rows) * dinner * 4};
                const size_t sb_sz[5] = {qkv.size() * 4, alpha.size() * 4, beta.size() * 4, st0.size() * 2, size_t(rows) * dinner * 4};
                ck(g::metal::dispatch(nullptr, p_f, &af, sizeof(af), {uint32_t(vh * kDim / 32), 1u, 1u}, {128u, 1u, 1u}, 0, {rf, 5, true, nullptr, ms, sf_sz}));
                ck(g::metal::dispatch(nullptr, p_b, &ab, sizeof(ab), {uint32_t(vh * kDim / 32), 1u, 1u}, {128u, 1u, 1u}, 0, {rb, 5, true, nullptr, ms, sb_sz}));
                ck(g::device_synchronize());
                report("recurrent poly_gdn_scan_128_tb8 out", cmp_f32(d_ob.read(size_t(rows) * dinner), d_of.read(size_t(rows) * dinner), 0.02, 0.03));
                report("recurrent poly_gdn_scan_128_tb8 state", cmp_f32(unpack_bf16_vec(d_sb.read<uint16_t>(st0.size())), d_sf.read(st0.size()), 0.02, 0.03));
            }
        }

        // Verify #867 strided BF16 paths: metal_gdn_step_sigmoid_strided_bf16 (MPP & recurrent, f32 & f16 out_h)
        // and metal_gdn_conv4_step_sigmoid_strided_bf16_try (fused conv4 + WY MPP, f32 & f16 out_h).
        {
            const char* prev_mpp = std::getenv("STRATA_METAL_GDN_MPP");
            std::string saved_mpp = prev_mpp ? prev_mpp : "";
            bool had_mpp = (prev_mpp != nullptr);

            const int z_stride = cdim + dinner;
            const int ab_stride = 2 * vh;
            for (int use_mpp : {1, 0}) {
                const int rows = use_mpp ? 64 : 12;
                setenv("STRATA_METAL_GDN_MPP", use_mpp ? "1" : "0", 1);
                const auto qkv = rand_vec(size_t(rows) * cdim, rng, -0.4f, 0.4f);
                const auto qg = rand_vec(size_t(rows) * z_stride, rng, -0.4f, 0.4f);
                const auto ba = rand_vec(size_t(rows) * ab_stride, rng, -0.3f, 0.3f);
                for (int use_h : {0, 1}) {
                    Buffer d_qf(qkv), d_qb(qkv), d_baf(ba), d_bab(ba), d_qg(qg);
                    Buffer d_dt(dt), d_a(a_vec), d_on(o_norm);
                    Buffer d_st_f(st0), d_st_b(st0_bf16.size() * 2);
                    d_st_b.put(st0_bf16.data(), st0_bf16.size() * 2);
                    Buffer d_out_f(size_t(rows) * dinner * 4), d_out_b(size_t(rows) * dinner * 4);
                    Buffer d_outh_f(size_t(rows) * dinner * 2), d_outh_b(size_t(rows) * dinner * 2);

                    p::gdn_step_sigmoid_strided(d_qf.as(), d_baf.as() + vh, d_baf.as(), ab_stride,
                                                d_dt.as(), d_a.as(), d_st_f.as(), d_qg.as() + cdim, z_stride,
                                                d_on.as(), d_out_f.as(), use_h ? d_outh_f.ptr : nullptr,
                                                kDim, vh, kh, rows, eps, nullptr);
                    p::metal_gdn_step_sigmoid_strided_bf16(d_qb.as(), d_bab.as() + vh, d_bab.as(), ab_stride,
                                                           d_dt.as(), d_a.as(), d_st_b.as(), d_qg.as() + cdim, z_stride,
                                                           d_on.as(), d_out_b.as(), use_h ? d_outh_b.ptr : nullptr,
                                                           kDim, vh, kh, rows, eps, nullptr);
                    ck(g::device_synchronize());
                    char lbl[64];
                    std::snprintf(lbl, sizeof(lbl), "gdn_strided %s %s out",
                                  use_mpp ? "mpp64" : "rec12", use_h ? "f16" : "f32");
                    if (use_h) {
                        report(lbl, cmp_f32(fp16_to_f32(d_outh_b.read<uint16_t>(size_t(rows) * dinner)),
                                            fp16_to_f32(d_outh_f.read<uint16_t>(size_t(rows) * dinner)), 0.02, 0.03));
                    } else {
                        report(lbl, cmp_f32(d_out_b.read(size_t(rows) * dinner),
                                            d_out_f.read(size_t(rows) * dinner), 0.02, 0.03));
                    }
                    std::snprintf(lbl, sizeof(lbl), "gdn_strided %s %s state",
                                  use_mpp ? "mpp64" : "rec12", use_h ? "f16" : "f32");
                    report(lbl, cmp_f32(unpack_bf16_vec(d_st_b.read<uint16_t>(st0.size())),
                                        d_st_f.read(st0.size()), 0.02, 0.03));
                }
            }

            // Fused conv4 + WY MPP strided BF16 path (rows=64, x_stride/z_stride/ab_stride).
            setenv("STRATA_METAL_GDN_MPP", "1", 1);
            {
                const int rows = 64;
                const auto qg = rand_vec(size_t(rows) * z_stride, rng, -0.4f, 0.4f);
                const auto ba = rand_vec(size_t(rows) * ab_stride, rng, -0.3f, 0.3f);
                const auto cw = rand_vec(size_t(cdim) * 4, rng, -0.25f, 0.25f);
                const auto past0 = rand_vec(size_t(cdim) * 3, rng, -0.2f, 0.2f);
                for (int use_h : {0, 1}) {
                    Buffer d_qg(qg), d_baf(ba), d_bab(ba), d_cw(cw);
                    Buffer d_past_f(past0), d_past_b(past0);
                    Buffer d_dt(dt), d_a(a_vec), d_on(o_norm);
                    Buffer d_st_f(st0), d_st_b(st0_bf16.size() * 2);
                    d_st_b.put(st0_bf16.data(), st0_bf16.size() * 2);
                    Buffer d_out_f(size_t(rows) * dinner * 4), d_out_b(size_t(rows) * dinner * 4);
                    Buffer d_outh_f(size_t(rows) * dinner * 2), d_outh_b(size_t(rows) * dinner * 2);

                    const bool ok_f = p::gdn_conv4_step_sigmoid_strided_try(
                        d_qg.as(), z_stride, d_past_f.as(), d_cw.as(),
                        d_baf.as() + vh, d_baf.as(), ab_stride, d_dt.as(), d_a.as(),
                        d_st_f.as(), d_qg.as() + cdim, z_stride, d_on.as(),
                        d_out_f.as(), use_h ? d_outh_f.ptr : nullptr,
                        kDim, vh, kh, rows, eps, nullptr);
                    const bool ok_b = p::metal_gdn_conv4_step_sigmoid_strided_bf16_try(
                        d_qg.as(), z_stride, d_past_b.as(), d_cw.as(),
                        d_bab.as() + vh, d_bab.as(), ab_stride, d_dt.as(), d_a.as(),
                        d_st_b.as(), d_qg.as() + cdim, z_stride, d_on.as(),
                        d_out_b.as(), use_h ? d_outh_b.ptr : nullptr,
                        kDim, vh, kh, rows, eps, nullptr);
                    ck(g::device_synchronize());
                    if (!ok_f || !ok_b) {
                        std::printf("  FAIL: gdn_conv4_strided %s ok_f=%d ok_b=%d\n",
                                    use_h ? "f16" : "f32", int(ok_f), int(ok_b));
                        ++bad;
                        continue;
                    }
                    const auto pf = d_past_f.read(past0.size());
                    const auto pb = d_past_b.read(past0.size());
                    if (std::memcmp(pf.data(), pb.data(), past0.size() * 4) != 0) {
                        std::printf("  FAIL: gdn_conv4_strided %s conv_state mismatch\n", use_h ? "f16" : "f32");
                        ++bad;
                    }
                    char lbl[64];
                    std::snprintf(lbl, sizeof(lbl), "gdn_conv4_strided64 %s out", use_h ? "f16" : "f32");
                    if (use_h) {
                        report(lbl, cmp_f32(fp16_to_f32(d_outh_b.read<uint16_t>(size_t(rows) * dinner)),
                                            fp16_to_f32(d_outh_f.read<uint16_t>(size_t(rows) * dinner)), 0.02, 0.03));
                    } else {
                        report(lbl, cmp_f32(d_out_b.read(size_t(rows) * dinner),
                                            d_out_f.read(size_t(rows) * dinner), 0.02, 0.03));
                    }
                    std::snprintf(lbl, sizeof(lbl), "gdn_conv4_strided64 %s state", use_h ? "f16" : "f32");
                    report(lbl, cmp_f32(unpack_bf16_vec(d_st_b.read<uint16_t>(st0.size())),
                                        d_st_f.read(st0.size()), 0.02, 0.03));
                }
            }
            if (had_mpp) setenv("STRATA_METAL_GDN_MPP", saved_mpp.c_str(), 1);
            else unsetenv("STRATA_METAL_GDN_MPP");
        }
        g::metal::set_optimize(prev_opt);
    }

    // 3C) gdn_a10 BF16 kernels
    {
        const int vh = 8, kh = 4, rows = 6;
        const int ch = 2 * kh + vh, cdim = ch * kDim, dinner = vh * kDim;
        const auto qg = rand_vec(size_t(rows) * (cdim + dinner), rng, -0.4f, 0.4f);
        const auto ba = rand_vec(size_t(rows) * 2 * vh, rng, -0.5f, 0.5f);
        const auto cw = rand_vec(size_t(cdim) * 4, rng, -0.25f, 0.25f);
        const auto dt = rand_vec(vh, rng, -0.5f, 0.5f);
        const auto a_vec = rand_vec(vh, rng, -1.2f, -0.1f);
        const auto on = rand_vec(kDim, rng, 0.7f, 1.3f);
        const auto past0 = rand_vec(size_t(cdim) * 3, rng, -0.2f, 0.2f);
        const auto st0 = rand_vec(size_t(vh) * kDim * kDim, rng, -0.05f, 0.05f);
        const auto st0_bf16 = pack_bf16_vec(st0);

        Buffer d_qg(qg), d_ba(ba), d_cw(cw), d_dt(dt), d_a(a_vec), d_on(on);
        Buffer d_past(past0), d_st_f(st0), d_st_b(st0_bf16.size() * 2);
        d_st_b.put(st0_bf16.data(), st0_bf16.size() * 2);
        Buffer d_raw(size_t(rows) * cdim * 4), d_qkv(size_t(rows) * cdim * 4);
        Buffer d_al(size_t(rows) * vh * 4), d_be(size_t(rows) * vh * 4);
        Buffer d_gf(size_t(rows) * dinner * 4), d_gb(size_t(rows) * dinner * 4);
        Buffer d_xf(size_t(rows) * dinner * 2), d_xb(size_t(rows) * dinner * 2);
        Buffer d_hd(size_t(vh) * 4 * 4);
        fill_dev(d_hd.ptr, 0, size_t(vh) * 4 * 4);

        // fused_ro_p8 & p16
        for (int pt : {8, 16}) {
            bool ok_f = md::gdn_a10_fused_ro_raw(
                pt, d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                d_dt.as(), d_a.as(), d_st_f.as(), d_on.as(), d_gf.as(), d_xf.ptr, d_hd.as<uint32_t>(),
                kDim, vh, kh, rows, eps, nullptr, 1u, false);
            bool ok_b = md::gdn_a10_fused_ro_raw(
                pt, d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                d_dt.as(), d_a.as(), d_st_b.as(), d_on.as(), d_gb.as(), d_xb.ptr, d_hd.as<uint32_t>(),
                kDim, vh, kh, rows, eps, nullptr, 1u, true);
            ck(g::device_synchronize());
            if (!ok_f || !ok_b) { std::printf("  FAIL: fused_ro_p%d ok_f=%d ok_b=%d\n", pt, ok_f, ok_b); ++bad; }
            else {
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "gdn_a10 fused_ro_p%d xh", pt);
                report(lbl, cmp_f32(fp16_to_f32(d_xb.read<uint16_t>(size_t(rows) * dinner)),
                                    fp16_to_f32(d_xf.read<uint16_t>(size_t(rows) * dinner)), 0.02, 0.03));
            }
        }

        // state_out_h_ro_p16 & state_out_h_mut_p16
        for (bool ro : {true, false}) {
            Buffer d_sf(st0), d_sb(st0_bf16.size() * 2);
            d_sb.put(st0_bf16.data(), st0_bf16.size() * 2);
            bool ok_f = md::gdn_a10_state_out_h_raw(
                ro, d_qg.as(), d_qkv.as(), d_al.as(), d_be.as(), d_sf.as(), d_on.as(),
                d_gf.as(), d_xf.ptr, d_hd.as<uint32_t>(), kDim, vh, kh, rows, eps, nullptr, 1u, false);
            bool ok_b = md::gdn_a10_state_out_h_raw(
                ro, d_qg.as(), d_qkv.as(), d_al.as(), d_be.as(), d_sb.as(), d_on.as(),
                d_gb.as(), d_xb.ptr, d_hd.as<uint32_t>(), kDim, vh, kh, rows, eps, nullptr, 1u, true);
            ck(g::device_synchronize());
            if (!ok_f || !ok_b) { std::printf("  FAIL: state_out_h ro=%d\n", ro); ++bad; }
            else {
                report(ro ? "gdn_a10 state_out_h_ro_p16 xh" : "gdn_a10 state_out_h_mut_p16 xh",
                       cmp_f32(fp16_to_f32(d_xb.read<uint16_t>(size_t(rows) * dinner)),
                               fp16_to_f32(d_xf.read<uint16_t>(size_t(rows) * dinner)), 0.02, 0.03));
                if (!ro) {
                    report("gdn_a10 state_out_h_mut_p16 state",
                           cmp_f32(unpack_bf16_vec(d_sb.read<uint16_t>(st0.size())), d_sf.read(st0.size()), 0.02, 0.03));
                }
            }
        }

        // fused_ro_seqs_p8 + tree1_ct_p8 + tree2_p8
        {
            p::Q4GdnRoSeqs segs{};
            segs.n = 2;
            segs.first[0] = 0; segs.rows[0] = 3; segs.past[0] = d_past.as(); segs.state[0] = d_st_f.as();
            segs.first[1] = 3; segs.rows[1] = 3; segs.past[1] = d_past.as(); segs.state[1] = d_st_f.as();
            p::Q4GdnRoSeqs segs_b = segs;
            segs_b.state[0] = d_st_b.as(); segs_b.state[1] = d_st_b.as();
            Buffer d_hds(size_t(segs.n * vh) * 4);
            fill_dev(d_hds.ptr, 0, size_t(segs.n * vh) * 4);
            bool ok_f = md::gdn_a10_fused_ro_seqs_raw(
                8, d_qg.as(), d_ba.as(), d_cw.as(), segs, d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                d_dt.as(), d_a.as(), d_on.as(), d_gf.as(), d_xf.ptr, d_hds.as<uint32_t>(),
                kDim, vh, kh, rows, eps, nullptr, false);
            bool ok_b = md::gdn_a10_fused_ro_seqs_raw(
                8, d_qg.as(), d_ba.as(), d_cw.as(), segs_b, d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                d_dt.as(), d_a.as(), d_on.as(), d_gb.as(), d_xb.ptr, d_hds.as<uint32_t>(),
                kDim, vh, kh, rows, eps, nullptr, true);
            ck(g::device_synchronize());
            if (!ok_f || !ok_b) { std::printf("  FAIL: fused_ro_seqs_p8\n"); ++bad; }
            else {
                report("gdn_a10 fused_ro_seqs_p8 xh",
                       cmp_f32(fp16_to_f32(d_xb.read<uint16_t>(size_t(rows) * dinner)),
                               fp16_to_f32(d_xf.read<uint16_t>(size_t(rows) * dinner)), 0.02, 0.03));
            }

            // tree1_ct_p8 (1 branch node, 3 rows/seq) and tree2_p8 (2 branch nodes, 6 rows/seq)
            p::PolyTreeSpec tr1{}, tr2{};
            const int8_t par1[3] = {-1, 0, 0};
            const int32_t tok3[3] = {1, 2, 3};
            p::rebuild_poly_tree_dfs(3, par1, tok3, nullptr, tr1, nullptr);
            const int8_t par2[6] = {-1, 0, 1, 1, 0, 4};
            const int32_t tok6[6] = {1, 2, 3, 4, 5, 6};
            p::rebuild_poly_tree_dfs(6, par2, tok6, nullptr, tr2, nullptr);
            p::PolyTreeSpec htr[2] = {tr1, tr2};
            Buffer d_trs(sizeof(htr));
            d_trs.put(htr, sizeof(htr));
            const int seq_ids1[2] = {0, 0};
            ok_f = md::gdn_a10_fused_ro_seqs_tree_variant_raw(
                md::kTgsm1CtP8, d_qg.as(), d_ba.as(), d_cw.as(), segs,
                d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(), d_dt.as(), d_a.as(), d_on.as(),
                d_gf.as(), d_xf.ptr, d_hds.as<uint32_t>(), d_trs.as<p::PolyTreeSpec>(), seq_ids1,
                kDim, vh, kh, rows, eps, nullptr, false);
            ok_b = md::gdn_a10_fused_ro_seqs_tree_variant_raw(
                md::kTgsm1CtP8, d_qg.as(), d_ba.as(), d_cw.as(), segs_b,
                d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(), d_dt.as(), d_a.as(), d_on.as(),
                d_gb.as(), d_xb.ptr, d_hds.as<uint32_t>(), d_trs.as<p::PolyTreeSpec>(), seq_ids1,
                kDim, vh, kh, rows, eps, nullptr, true);
            ck(g::device_synchronize());
            if (!ok_f || !ok_b) { std::printf("  FAIL: fused_ro_seqs_tree1_ct_p8\n"); ++bad; }
            else {
                report("gdn_a10 fused_ro_seqs_tree1_ct_p8 xh",
                       cmp_f32(fp16_to_f32(d_xb.read<uint16_t>(size_t(rows) * dinner)),
                               fp16_to_f32(d_xf.read<uint16_t>(size_t(rows) * dinner)), 0.02, 0.03));
            }

            p::Q4GdnRoSeqs segs2{};
            segs2.n = 1; segs2.first[0] = 0; segs2.rows[0] = 6;
            segs2.past[0] = d_past.as(); segs2.state[0] = d_st_f.as();
            p::Q4GdnRoSeqs segs2_b = segs2; segs2_b.state[0] = d_st_b.as();
            const int seq_ids2[1] = {1};
            ok_f = md::gdn_a10_fused_ro_seqs_tree_variant_raw(
                md::kTgsm2P8, d_qg.as(), d_ba.as(), d_cw.as(), segs2,
                d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(), d_dt.as(), d_a.as(), d_on.as(),
                d_gf.as(), d_xf.ptr, d_hds.as<uint32_t>(), d_trs.as<p::PolyTreeSpec>(), seq_ids2,
                kDim, vh, kh, rows, eps, nullptr, false);
            ok_b = md::gdn_a10_fused_ro_seqs_tree_variant_raw(
                md::kTgsm2P8, d_qg.as(), d_ba.as(), d_cw.as(), segs2_b,
                d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(), d_dt.as(), d_a.as(), d_on.as(),
                d_gb.as(), d_xb.ptr, d_hds.as<uint32_t>(), d_trs.as<p::PolyTreeSpec>(), seq_ids2,
                kDim, vh, kh, rows, eps, nullptr, true);
            ck(g::device_synchronize());
            if (!ok_f || !ok_b) { std::printf("  FAIL: fused_ro_seqs_tree2_p8\n"); ++bad; }
            else {
                report("gdn_a10 fused_ro_seqs_tree2_p8 xh",
                       cmp_f32(fp16_to_f32(d_xb.read<uint16_t>(size_t(rows) * dinner)),
                               fp16_to_f32(d_xf.read<uint16_t>(size_t(rows) * dinner)), 0.02, 0.03));
            }
        }

        // state_out_h_ro_tree16_p32 & adjoint_s2_v2_p16
        {
            p::PolyTreeSpec16 t16{};
            const int8_t par16[6] = {-1, 0, 1, 1, 0, 4};
            p::rebuild_poly_tree16_dfs(par16, 6, &t16);
            Buffer d_t16(sizeof(t16));
            d_t16.put(&t16, sizeof(t16));

            bool ok_f = md::gdn_a10_state_out_h_ro_tree16_raw(
                d_qg.as(), d_qkv.as(), d_al.as(), d_be.as(), d_st_f.as(), d_on.as(),
                d_gf.as(), d_xf.ptr, d_hd.as<uint32_t>(), d_t16.as<p::PolyTreeSpec16>(),
                kDim, vh, kh, rows, eps, nullptr, 1u, false);
            bool ok_b = md::gdn_a10_state_out_h_ro_tree16_raw(
                d_qg.as(), d_qkv.as(), d_al.as(), d_be.as(), d_st_b.as(), d_on.as(),
                d_gb.as(), d_xb.ptr, d_hd.as<uint32_t>(), d_t16.as<p::PolyTreeSpec16>(),
                kDim, vh, kh, rows, eps, nullptr, 1u, true);
            ck(g::device_synchronize());
            if (!ok_f || !ok_b) { std::printf("  FAIL: state_out_h_ro_tree16_p32\n"); ++bad; }
            else {
                report("gdn_a10 state_out_h_ro_tree16_p32 xh",
                       cmp_f32(fp16_to_f32(d_xb.read<uint16_t>(size_t(rows) * dinner)),
                               fp16_to_f32(d_xf.read<uint16_t>(size_t(rows) * dinner)), 0.02, 0.03));
            }

            ok_f = md::gdn_a10_adjoint_tree16_raw(
                d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                d_dt.as(), d_a.as(), d_st_f.as(), d_on.as(), d_gf.as(), d_xf.ptr, d_hd.as<uint32_t>(),
                d_t16.as<p::PolyTreeSpec16>(), kDim, vh, kh, rows, eps, nullptr, 1u, false);
            ok_b = md::gdn_a10_adjoint_tree16_raw(
                d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                d_dt.as(), d_a.as(), d_st_b.as(), d_on.as(), d_gb.as(), d_xb.ptr, d_hd.as<uint32_t>(),
                d_t16.as<p::PolyTreeSpec16>(), kDim, vh, kh, rows, eps, nullptr, 1u, true);
            ck(g::device_synchronize());
            if (!ok_f || !ok_b) { std::printf("  FAIL: adjoint_s2_v2_p16\n"); ++bad; }
            else {
                report("gdn_a10 adjoint_s2_v2_p16 xh",
                       cmp_f32(fp16_to_f32(d_xb.read<uint16_t>(size_t(rows) * dinner)),
                               fp16_to_f32(d_xf.read<uint16_t>(size_t(rows) * dinner)), 0.02, 0.03));
            }
        }

        // commit_all_layers_v2
        {
            Buffer d_pf(past0), d_pb(past0), d_sf(st0), d_sb(st0_bf16.size() * 2);
            d_sb.put(st0_bf16.data(), st0_bf16.size() * 2);
            p::Q4GdnRoLayer lf{d_pf.as(), d_sf.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as()};
            p::Q4GdnRoLayer lb{d_pb.as(), d_sb.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as()};
            Buffer d_lf(sizeof(lf)), d_lb(sizeof(lb));
            d_lf.put(&lf, sizeof(lf)); d_lb.put(&lb, sizeof(lb));
            p::PolyCommitPath cp{};
            cp.idx[0] = 0; cp.idx[1] = 2; cp.idx[2] = 4; cp.idx[3] = 5;
            md::q4_gdn_commit_all_layers_v2_raw(d_lf.as<p::Q4GdnRoLayer>(), 1, kDim, vh, kh, 4, &cp, nullptr, false);
            md::q4_gdn_commit_all_layers_v2_raw(d_lb.as<p::Q4GdnRoLayer>(), 1, kDim, vh, kh, 4, &cp, nullptr, true);
            ck(g::device_synchronize());
            report("gdn_a10 commit_all_layers_v2 state",
                   cmp_f32(unpack_bf16_vec(d_sb.read<uint16_t>(st0.size())), d_sf.read(st0.size()), 0.02, 0.03));
            report("gdn_a10 commit_all_layers_v2 past",
                   cmp_f32(d_pb.read(past0.size()), d_pf.read(past0.size()), 1e-6, 1e-6));
        }
    }

    // 3D) All 9 qwen4.metal BF16 kernels (+ compact snapshot checks on reg_128 & reg_128_seqs!)
    {
        const int vh = 4, kh = 2, rows = 4; // kh=2 forces q4_gdn_commit_all_layers fallback kernel!
        const int ch = 2 * kh + vh, cdim = ch * kDim, dinner = vh * kDim;
        const auto qg = rand_vec(size_t(rows) * (cdim + dinner), rng, -0.4f, 0.4f);
        const auto ba = rand_vec(size_t(rows) * 2 * vh, rng, -0.5f, 0.5f);
        const auto cw = rand_vec(size_t(cdim) * 4, rng, -0.25f, 0.25f);
        const auto dt = rand_vec(vh, rng, -0.5f, 0.5f);
        const auto a_vec = rand_vec(vh, rng, -1.2f, -0.1f);
        const auto on = rand_vec(kDim, rng, 0.7f, 1.3f);
        const auto past0 = rand_vec(size_t(cdim) * 3, rng, -0.2f, 0.2f);
        const auto st0 = rand_vec(size_t(vh) * kDim * kDim, rng, -0.05f, 0.05f);
        const auto st0_bf16 = pack_bf16_vec(st0);

        Buffer d_qg(qg), d_ba(ba), d_cw(cw), d_dt(dt), d_a(a_vec), d_on(on);
        Buffer d_qtmp(size_t(rows) * cdim * 4), d_atmp(size_t(rows) * vh * 4), d_btmp(size_t(rows) * vh * 4);
        Buffer d_raw(size_t(rows) * cdim * 4);

        // 1. q4_gdn_state_reg_128 (+ compact BF16 snap guard check)
        {
            Buffer d_pf(past0), d_pb(past0), d_sf(st0), d_sb(st0_bf16.size() * 2);
            d_sb.put(st0_bf16.data(), st0_bf16.size() * 2);
            Buffer d_of(size_t(rows) * dinner * 4), d_ob(size_t(rows) * dinner * 4);
            const size_t stride_f = past0.size() + st0.size() / 2 + 256;
            const size_t stride_ref = past0.size() + st0.size();
            std::vector<uint32_t> snap_init(2 * stride_f + 256, 0xCAFEBABEu);
            Buffer d_snap_b(snap_init.size() * 4), d_snap_f(2 * stride_ref * 4);
            d_snap_b.put(snap_init.data(), snap_init.size() * 4);

            p::q4_gdn_decode_fused(d_qg.as(), d_ba.as(), d_cw.as(), d_pf.as(), d_qtmp.as(), d_atmp.as(), d_btmp.as(),
                                   d_dt.as(), d_a.as(), d_sf.as(), d_on.as(), d_of.as(), nullptr,
                                   kDim, vh, kh, rows, eps, nullptr,
                                   d_snap_f.as(), d_snap_f.as() + past0.size(), stride_ref, 0b0101u, 0, nullptr, false);
            p::q4_gdn_decode_fused(d_qg.as(), d_ba.as(), d_cw.as(), d_pb.as(), d_qtmp.as(), d_atmp.as(), d_btmp.as(),
                                   d_dt.as(), d_a.as(), d_sb.as(), d_on.as(), d_ob.as(), nullptr,
                                   kDim, vh, kh, rows, eps, nullptr,
                                   d_snap_b.as(), d_snap_b.as() + past0.size(), stride_f, 0b0101u, 0, nullptr, true);
            ck(g::device_synchronize());
            report("qwen4 state_reg_128 out", cmp_f32(d_ob.read(size_t(rows) * dinner), d_of.read(size_t(rows) * dinner), 0.02, 0.03));
            report("qwen4 state_reg_128 state", cmp_f32(unpack_bf16_vec(d_sb.read<uint16_t>(st0.size())), d_sf.read(st0.size()), 0.02, 0.03));
            const auto sb = d_snap_b.read<uint32_t>(snap_init.size());
            const auto sf = d_snap_f.read(2 * stride_ref);
            bool gok = true;
            for (int s = 0; s < 2; ++s) {
                for (size_t k = 0; k < 256; ++k) if (sb[s * stride_f + past0.size() + st0.size() / 2 + k] != 0xCAFEBABEu) gok = false;
                std::vector<uint16_t> slb(st0.size());
                std::memcpy(slb.data(), sb.data() + s * stride_f + past0.size(), st0.size() * 2);
                std::vector<float> slf(sf.begin() + s * stride_ref + past0.size(), sf.begin() + (s + 1) * stride_ref);
                report(s == 0 ? "qwen4 state_reg_128 snap[0]" : "qwen4 state_reg_128 snap[1]",
                       cmp_f32(unpack_bf16_vec(slb), slf, 0.02, 0.03));
            }
            if (!gok) { std::printf("  FAIL: qwen4 state_reg_128 compact snap guard corrupted!\n"); ++bad; }
        }

        // 2. q4_gdn_state_reg_128_seqs (+ compact snap)
        {
            Buffer d_p0f(past0), d_p1f(past0), d_p0b(past0), d_p1b(past0);
            Buffer d_s0f(st0), d_s1f(st0), d_s0b(st0_bf16.size() * 2), d_s1b(st0_bf16.size() * 2);
            d_s0b.put(st0_bf16.data(), st0_bf16.size() * 2); d_s1b.put(st0_bf16.data(), st0_bf16.size() * 2);
            Buffer d_of(size_t(rows) * dinner * 4), d_ob(size_t(rows) * dinner * 4);
            std::vector<uint32_t> snap_init(past0.size() + st0.size() / 2 + 256, 0xA5A55A5Au);
            Buffer d_snap_b(snap_init.size() * 4), d_snap_f((past0.size() + st0.size()) * 4);
            d_snap_b.put(snap_init.data(), snap_init.size() * 4);
            p::SeqStates cf{}, df{}, cb{}, db{};
            cf.n = df.n = cb.n = db.n = 2;
            cf.first[0] = df.first[0] = cb.first[0] = db.first[0] = 0;
            cf.rows[0] = df.rows[0] = cb.rows[0] = db.rows[0] = 2;
            cf.first[1] = df.first[1] = cb.first[1] = db.first[1] = 2;
            cf.rows[1] = df.rows[1] = cb.rows[1] = db.rows[1] = 2;
            cf.state[0] = d_p0f.as(); cf.state[1] = d_p1f.as();
            df.state[0] = d_s0f.as(); df.state[1] = d_s1f.as();
            cf.snap[0] = d_snap_f.as(); df.snap[0] = d_snap_f.as() + past0.size();
            cb.state[0] = d_p0b.as(); cb.state[1] = d_p1b.as();
            db.state[0] = d_s0b.as(); db.state[1] = d_s1b.as();
            cb.snap[0] = d_snap_b.as(); db.snap[0] = d_snap_b.as() + past0.size();
            p::q4_gdn_decode_fused_seqs(d_qg.as(), d_ba.as(), d_cw.as(), cf, d_qtmp.as(), d_atmp.as(), d_btmp.as(),
                                        d_dt.as(), d_a.as(), df, d_on.as(), d_of.as(), nullptr,
                                        kDim, vh, kh, rows, eps, nullptr, past0.size() + st0.size(), false);
            p::q4_gdn_decode_fused_seqs(d_qg.as(), d_ba.as(), d_cw.as(), cb, d_qtmp.as(), d_atmp.as(), d_btmp.as(),
                                        d_dt.as(), d_a.as(), db, d_on.as(), d_ob.as(), nullptr,
                                        kDim, vh, kh, rows, eps, nullptr, past0.size() + st0.size() / 2 + 256, true);
            ck(g::device_synchronize());
            report("qwen4 state_reg_128_seqs out", cmp_f32(d_ob.read(size_t(rows) * dinner), d_of.read(size_t(rows) * dinner), 0.02, 0.03));
            const auto sb = d_snap_b.read<uint32_t>(snap_init.size());
            bool gok = true;
            for (size_t k = 0; k < 256; ++k) if (sb[past0.size() + st0.size() / 2 + k] != 0xA5A55A5Au) gok = false;
            if (!gok) { std::printf("  FAIL: qwen4 state_reg_128_seqs snap guard corrupted!\n"); ++bad; }
            std::vector<uint16_t> slb(st0.size());
            std::memcpy(slb.data(), sb.data() + past0.size(), st0.size() * 2);
            const auto sf = d_snap_f.read(past0.size() + st0.size());
            std::vector<float> slf(sf.begin() + past0.size(), sf.end());
            report("qwen4 state_reg_128_seqs snap[0]", cmp_f32(unpack_bf16_vec(slb), slf, 0.02, 0.03));
        }

        // 3..6. ro_128, ro_tree_128, ro_tree16_128, ro_seqs_128
        {
            Buffer d_past(past0), d_sf(st0), d_sb(st0_bf16.size() * 2);
            d_sb.put(st0_bf16.data(), st0_bf16.size() * 2);
            Buffer d_of(size_t(rows) * dinner * 4), d_ob(size_t(rows) * dinner * 4);
            p::q4_gdn_decode_fused_ro(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qtmp.as(),
                                      d_atmp.as(), d_btmp.as(), d_dt.as(), d_a.as(), d_sf.as(), d_on.as(),
                                      d_of.as(), nullptr, kDim, vh, kh, rows, eps, nullptr, false);
            p::q4_gdn_decode_fused_ro(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qtmp.as(),
                                      d_atmp.as(), d_btmp.as(), d_dt.as(), d_a.as(), d_sb.as(), d_on.as(),
                                      d_ob.as(), nullptr, kDim, vh, kh, rows, eps, nullptr, true);
            ck(g::device_synchronize());
            report("qwen4 state_reg_ro_128 out", cmp_f32(d_ob.read(size_t(rows) * dinner), d_of.read(size_t(rows) * dinner), 0.02, 0.03));

            p::PolyTreeSpec tr{};
            const int8_t par[4] = {-1, 0, 1, 0};
            const int32_t tok[4] = {1, 2, 3, 4};
            p::rebuild_poly_tree_dfs(4, par, tok, nullptr, tr, nullptr);
            Buffer d_tr(sizeof(tr)); d_tr.put(&tr, sizeof(tr));
            p::q4_gdn_decode_fused_ro_tree(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qtmp.as(),
                                           d_atmp.as(), d_btmp.as(), d_dt.as(), d_a.as(), d_sf.as(), d_on.as(),
                                           d_of.as(), nullptr, d_tr.as<p::PolyTreeSpec>(), kDim, vh, kh, rows, eps, nullptr, false);
            p::q4_gdn_decode_fused_ro_tree(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qtmp.as(),
                                           d_atmp.as(), d_btmp.as(), d_dt.as(), d_a.as(), d_sb.as(), d_on.as(),
                                           d_ob.as(), nullptr, d_tr.as<p::PolyTreeSpec>(), kDim, vh, kh, rows, eps, nullptr, true);
            ck(g::device_synchronize());
            report("qwen4 state_reg_ro_tree_128 out", cmp_f32(d_ob.read(size_t(rows) * dinner), d_of.read(size_t(rows) * dinner), 0.02, 0.03));

            p::PolyTreeSpec16 t16{};
            p::rebuild_poly_tree16_dfs(par, 4, &t16);
            Buffer d_t16(sizeof(t16)); d_t16.put(&t16, sizeof(t16));
            p::q4_gdn_decode_fused_ro_tree16(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qtmp.as(),
                                             d_atmp.as(), d_btmp.as(), d_dt.as(), d_a.as(), d_sf.as(), d_on.as(),
                                             d_of.as(), nullptr, d_t16.as<p::PolyTreeSpec16>(), kDim, vh, kh, rows, eps, nullptr, false);
            p::q4_gdn_decode_fused_ro_tree16(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qtmp.as(),
                                             d_atmp.as(), d_btmp.as(), d_dt.as(), d_a.as(), d_sb.as(), d_on.as(),
                                             d_ob.as(), nullptr, d_t16.as<p::PolyTreeSpec16>(), kDim, vh, kh, rows, eps, nullptr, true);
            ck(g::device_synchronize());
            report("qwen4 state_reg_ro_tree16_128 out", cmp_f32(d_ob.read(size_t(rows) * dinner), d_of.read(size_t(rows) * dinner), 0.02, 0.03));

            // 6. q4_gdn_decode_fused_seqs_ro (origin/main SeqStates API)
            p::SeqStates conv_ro{}, delta_rof{}, delta_rob{};
            conv_ro.n = delta_rof.n = delta_rob.n = 2;
            conv_ro.first[0] = delta_rof.first[0] = delta_rob.first[0] = 0;
            conv_ro.rows[0]  = delta_rof.rows[0]  = delta_rob.rows[0]  = 2;
            conv_ro.first[1] = delta_rof.first[1] = delta_rob.first[1] = 2;
            conv_ro.rows[1]  = delta_rof.rows[1]  = delta_rob.rows[1]  = 2;
            conv_ro.state[0] = conv_ro.state[1] = d_past.as();
            delta_rof.state[0] = delta_rof.state[1] = d_sf.as();
            delta_rob.state[0] = delta_rob.state[1] = d_sb.as();
            p::q4_gdn_decode_fused_seqs_ro(d_qg.as(), d_ba.as(), d_cw.as(), conv_ro, d_raw.as(), d_qtmp.as(),
                                           d_atmp.as(), d_btmp.as(), d_dt.as(), d_a.as(), delta_rof, d_on.as(),
                                           d_of.as(), nullptr, kDim, vh, kh, rows, eps, nullptr, false);
            p::q4_gdn_decode_fused_seqs_ro(d_qg.as(), d_ba.as(), d_cw.as(), conv_ro, d_raw.as(), d_qtmp.as(),
                                           d_atmp.as(), d_btmp.as(), d_dt.as(), d_a.as(), delta_rob, d_on.as(),
                                           d_ob.as(), nullptr, kDim, vh, kh, rows, eps, nullptr, true);
            ck(g::device_synchronize());
            report("qwen4 state_reg_ro_128_seqs out", cmp_f32(d_ob.read(size_t(rows) * dinner), d_of.read(size_t(rows) * dinner), 0.02, 0.03));

            // 7. commit_all_layers fallback kernel (kh=2 -> not v2!)
            Buffer d_pf1(past0), d_pb1(past0), d_sf1(st0), d_sb1(st0_bf16.size() * 2);
            d_sb1.put(st0_bf16.data(), st0_bf16.size() * 2);
            p::Q4GdnRoLayer lf{d_pf1.as(), d_sf1.as(), d_raw.as(), d_qtmp.as(), d_atmp.as(), d_btmp.as()};
            p::Q4GdnRoLayer lb{d_pb1.as(), d_sb1.as(), d_raw.as(), d_qtmp.as(), d_atmp.as(), d_btmp.as()};
            Buffer d_lf(sizeof(lf)), d_lb(sizeof(lb));
            d_lf.put(&lf, sizeof(lf)); d_lb.put(&lb, sizeof(lb));
            p::Q4CommitPath cp{}; cp.idx[0] = 0; cp.idx[1] = 2; cp.idx[2] = 3;
            p::q4_gdn_commit_all_layers(d_lf.as<p::Q4GdnRoLayer>(), 1, kDim, vh, kh, 3, &cp, nullptr, false);
            p::q4_gdn_commit_all_layers(d_lb.as<p::Q4GdnRoLayer>(), 1, kDim, vh, kh, 3, &cp, nullptr, true);
            ck(g::device_synchronize());
            report("qwen4 commit_all_layers state", cmp_f32(unpack_bf16_vec(d_sb1.read<uint16_t>(st0.size())), d_sf1.read(st0.size()), 0.02, 0.03));

            // 8. q4_gdn_commit_seqs_all_layers (origin/main Q4GdnRoSeqLayer API)
            const size_t seq_f_bytes = (past0.size() + st0.size()) * 4ULL;
            const size_t seq_b_bytes = past0.size() * 4ULL + st0_bf16.size() * 2ULL;
            Buffer d_seq_f(seq_f_bytes), d_seq_b(seq_b_bytes);
            ck(g::memcpy_sync(d_seq_f.ptr, past0.data(), past0.size() * 4ULL, g::kHostToDevice));
            ck(g::memcpy_sync(d_seq_f.as() + past0.size(), st0.data(), st0.size() * 4ULL, g::kHostToDevice));
            ck(g::memcpy_sync(d_seq_b.ptr, past0.data(), past0.size() * 4ULL, g::kHostToDevice));
            ck(g::memcpy_sync(d_seq_b.as() + past0.size(), st0_bf16.data(), st0_bf16.size() * 2ULL, g::kHostToDevice));
            p::Q4GdnRoSeqLayer sl{0ULL, uint64_t(past0.size()), d_raw.as(), d_qtmp.as(), d_atmp.as(), d_btmp.as()};
            float* sf_ptrs[1] = {d_seq_f.as()};
            float* sb_ptrs[1] = {d_seq_b.as()};
            const int first_arr[1] = {0};
            const int keep_arr[1] = {3};
            p::q4_gdn_commit_seqs_all_layers(&sl, 1, sf_ptrs, first_arr, keep_arr, 1, kDim, vh, kh, nullptr, false);
            p::q4_gdn_commit_seqs_all_layers(&sl, 1, sb_ptrs, first_arr, keep_arr, 1, kDim, vh, kh, nullptr, true);
            ck(g::device_synchronize());
            std::vector<float> got_sf2(st0.size());
            std::vector<uint16_t> got_sb2(st0.size());
            ck(g::memcpy_sync(got_sf2.data(), d_seq_f.as() + past0.size(), st0.size() * 4ULL, g::kDeviceToHost));
            ck(g::memcpy_sync(got_sb2.data(), d_seq_b.as() + past0.size(), st0.size() * 2ULL, g::kDeviceToHost));
            report("qwen4 commit_seqs_all_layers state", cmp_f32(unpack_bf16_vec(got_sb2), got_sf2, 0.02, 0.03));
        }
    }
    return bad;
}

// Suite 4: 1000-step drift test across slow (0.999), medium (0.95), fast (0.5) decay heads.
int test_1000_step_drift() {
    std::printf("\n[Suite 4] 1000-step BF16 GDN state drift test\n");
    int bad = 0;
    const int vh = 4, kh = 4, ch = 2 * kh + vh, cdim = ch * kDim, dinner = vh * kDim;
    std::mt19937 rng(991000);
    const auto past0 = rand_vec(size_t(cdim) * 3, rng, -0.1f, 0.1f);
    const auto st0 = rand_vec(size_t(vh) * kDim * kDim, rng, -0.05f, 0.05f);
    const auto st0_bf16 = pack_bf16_vec(st0);

    Buffer d_pf(past0), d_pb(past0), d_sf(st0), d_sb(st0_bf16.size() * 2);
    d_sb.put(st0_bf16.data(), st0_bf16.size() * 2);
    Buffer d_raw(size_t(cdim) * 4), d_qkv(size_t(cdim) * 4), d_al(size_t(vh) * 4), d_be(size_t(vh) * 4);
    p::Q4GdnRoLayer lf{d_pf.as(), d_sf.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as()};
    p::Q4GdnRoLayer lb{d_pb.as(), d_sb.as(), d_raw.as(), d_qkv.as(), d_al.as(), d_be.as()};
    Buffer d_lf(sizeof(lf)), d_lb(sizeof(lb));
    d_lf.put(&lf, sizeof(lf)); d_lb.put(&lb, sizeof(lb));

    const float decays[4] = {0.999f, 0.95f, 0.5f, 0.95f};
    std::vector<float> h_al(vh), h_be(vh), h_qkv(cdim), h_raw(cdim, 0.0f);
    for (int step = 0; step < 1000; ++step) {
        h_qkv = rand_vec(cdim, rng, -0.5f, 0.5f);
        // Unit-normalize K rows per key head (realistic GDN input).
        for (int h = 0; h < kh; ++h) {
            float* kp = h_qkv.data() + kh * kDim + h * kDim;
            float s2 = 0.0f;
            for (int i = 0; i < kDim; ++i) s2 += kp[i] * kp[i];
            const float inv = 1.0f / std::sqrt(s2 + 1e-6f);
            for (int i = 0; i < kDim; ++i) kp[i] *= inv;
        }
        for (int h = 0; h < vh; ++h) {
            h_al[h] = decays[h];
            h_be[h] = 0.15f;
        }
        d_raw.put(h_raw.data(), h_raw.size() * 4);
        d_qkv.put(h_qkv.data(), h_qkv.size() * 4);
        d_al.put(h_al.data(), h_al.size() * 4);
        d_be.put(h_be.data(), h_be.size() * 4);
        md::q4_gdn_commit_all_layers_v2_raw(d_lf.as<p::Q4GdnRoLayer>(), 1, kDim, vh, kh, 1, nullptr, nullptr, false);
        md::q4_gdn_commit_all_layers_v2_raw(d_lb.as<p::Q4GdnRoLayer>(), 1, kDim, vh, kh, 1, nullptr, nullptr, true);
    }
    ck(g::device_synchronize());
    const auto sf = d_sf.read(st0.size());
    const auto sb = unpack_bf16_vec(d_sb.read<uint16_t>(st0.size()));
    const size_t head_n = size_t(kDim) * kDim;
    for (int h = 0; h < 3; ++h) {
        double diff2 = 0.0, ref2 = 0.0, mean_diff = 0.0, mean_abs_ref = 0.0;
        bool finite = true;
        for (size_t i = 0; i < head_n; ++i) {
            const float g = sb[size_t(h) * head_n + i];
            const float r = sf[size_t(h) * head_n + i];
            if (!std::isfinite(g) || !std::isfinite(r)) finite = false;
            const double d = double(g) - double(r);
            diff2 += d * d;
            ref2 += double(r) * double(r);
            mean_diff += d;
            mean_abs_ref += std::fabs(double(r));
        }
        const double rel_l2 = std::sqrt(diff2) / (1e-8 + std::sqrt(ref2));
        const double bias = std::fabs(mean_diff / head_n) / (1e-8 + mean_abs_ref / head_n);
        const bool ok = finite && rel_l2 < 0.20 && bias < 0.05;
        std::printf("  head %d (decay=%.3f): finite=%d rel_l2=%.4f norm_bias=%.4f %s\n",
                    h, decays[h], int(finite), rel_l2, bias, ok ? "PASS" : "FAIL");
        if (!ok) ++bad;
    }
    return bad;
}

// Suite 5: Multi-seq adjoint parity (24B): 4 seqs x M=4,5,6,8 covering linear, 1-br, 2-br, 3-br, truncated.
int test_seqs_adjoint(bool do_bench) {
    std::printf("\n[Suite 5] Multi-seq adjoint parity (24B)\n");
    int bad = 0;
    const int vh = 8, kh = 4, ch = 2 * kh + vh, cdim = ch * kDim, dinner = vh * kDim;
    const float eps = 1e-6f;
    std::mt19937 rng(24022026);

    const std::vector<int> srows_vec = {4, 5, 6, 8};
    std::vector<int> firsts(4, 0);
    int total_rows = 0;
    for (int i = 0; i < 4; ++i) { firsts[i] = total_rows; total_rows += srows_vec[i]; }

    p::PolyTreeSpec htr[4]{};
    // seq 0 (M=4): linear
    p::fill_linear_poly_tree(htr[0], 4);
    // seq 1 (M=5): 1-branch at node 1
    { const int8_t par[5] = {-1, 0, 1, 2, 1}; p::rebuild_poly_tree_dfs(5, par, nullptr, nullptr, htr[1], nullptr); }
    // seq 2 (M=6): 2-branch (root & node 1)
    { const int8_t par[6] = {-1, 0, 1, 1, 0, 4}; p::rebuild_poly_tree_dfs(6, par, nullptr, nullptr, htr[2], nullptr); }
    // seq 3 (M=8): 3-branch + truncated (n=6 < srows=8)!
    { const int8_t par[6] = {-1, 0, 1, 0, 3, 0}; p::rebuild_poly_tree_dfs(6, par, nullptr, nullptr, htr[3], nullptr); }

    const auto qg = rand_vec(size_t(total_rows) * (cdim + dinner), rng, -0.4f, 0.4f);
    const auto ba = rand_vec(size_t(total_rows) * 2 * vh, rng, -0.5f, 0.5f);
    const auto cw = rand_vec(size_t(cdim) * 4, rng, -0.25f, 0.25f);
    const auto dt = rand_vec(vh, rng, -0.5f, 0.5f);
    const auto a_vec = rand_vec(vh, rng, -1.2f, -0.1f);
    const auto on = rand_vec(kDim, rng, 0.7f, 1.3f);

    std::vector<std::vector<float>> pasts(4), states(4);
    std::vector<std::unique_ptr<Buffer>> d_pasts, d_sts_f, d_sts_b;
    p::Q4GdnRoSeqs segs_f{}, segs_b{};
    segs_f.n = segs_b.n = 4;
    for (int si = 0; si < 4; ++si) {
        pasts[si] = rand_vec(size_t(cdim) * 3, rng, -0.2f, 0.2f);
        states[si] = rand_vec(size_t(vh) * kDim * kDim, rng, -0.05f, 0.05f);
        const auto stb = pack_bf16_vec(states[si]);
        d_pasts.push_back(std::make_unique<Buffer>(pasts[si]));
        d_sts_f.push_back(std::make_unique<Buffer>(states[si]));
        d_sts_b.push_back(std::make_unique<Buffer>(stb.size() * 2));
        d_sts_b.back()->put(stb.data(), stb.size() * 2);
        segs_f.first[si] = segs_b.first[si] = firsts[si];
        segs_f.rows[si] = segs_b.rows[si] = srows_vec[si];
        segs_f.past[si] = segs_b.past[si] = d_pasts.back()->as();
        segs_f.state[si] = d_sts_f.back()->as();
        segs_b.state[si] = d_sts_b.back()->as();
    }

    Buffer d_qg(qg), d_ba(ba), d_cw(cw), d_dt(dt), d_a(a_vec), d_on(on);
    Buffer d_trs(sizeof(htr)); d_trs.put(htr, sizeof(htr));
    Buffer d_raw(size_t(total_rows) * cdim * 4), d_qkv(size_t(total_rows) * cdim * 4);
    Buffer d_al(size_t(total_rows) * vh * 4), d_be(size_t(total_rows) * vh * 4);
    Buffer d_g(size_t(total_rows) * dinner * 4), d_xh(size_t(total_rows) * dinner * 2);
    Buffer d_hd(size_t(4 * vh) * 4);
    fill_dev(d_hd.ptr, 0, size_t(4 * vh) * 4);
    const int seq_ids[4] = {0, 1, 2, 3};

    for (int is_lin = 0; is_lin < 2; ++is_lin) {
        std::vector<float> r_raw, r_qkv, r_al, r_be, r_g;
        cpu_gdn_ro_seqs_ref(qg.data(), ba.data(), cw.data(), pasts, states, firsts, srows_vec,
                            dt.data(), a_vec.data(), on.data(), is_lin ? nullptr : htr, is_lin ? nullptr : seq_ids,
                            vh, kh, total_rows, eps, r_raw, r_qkv, r_al, r_be, r_g);
        for (int pt : {8, 16}) {
            for (int bf16 = 0; bf16 < 2; ++bf16) {
                fill_dev(d_raw.ptr, 0xFF, size_t(total_rows) * cdim * 4);
                fill_dev(d_qkv.ptr, 0xFF, size_t(total_rows) * cdim * 4);
                fill_dev(d_al.ptr, 0xFF, size_t(total_rows) * vh * 4);
                fill_dev(d_be.ptr, 0xFF, size_t(total_rows) * vh * 4);
                fill_dev(d_g.ptr, 0xFF, size_t(total_rows) * dinner * 4);
                fill_dev(d_xh.ptr, 0xFF, size_t(total_rows) * dinner * 2);
                const uint64_t before_cnt = md::gdn_a10_adjoint_seqs_dispatch_count_for_test();
                const bool ok = md::gdn_a10_adjoint_seqs_raw(
                    pt, bf16 != 0, d_qg.as(), d_ba.as(), d_cw.as(), bf16 ? segs_b : segs_f,
                    d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(), d_dt.as(), d_a.as(), d_on.as(),
                    d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(),
                    is_lin ? nullptr : d_trs.as<p::PolyTreeSpec>(), is_lin ? nullptr : seq_ids,
                    kDim, vh, kh, total_rows, eps, nullptr);
                ck(g::device_synchronize());
                const bool cnt_ok = (md::gdn_a10_adjoint_seqs_dispatch_count_for_test() == before_cnt + 1);
                if (!ok || !cnt_ok) {
                    std::printf("  FAIL: adjoint_seqs is_lin=%d p=%d bf16=%d ok=%d cnt_ok=%d\n",
                                is_lin, pt, bf16, int(ok), int(cnt_ok));
                    ++bad;
                    continue;
                }
                const auto got_raw = d_raw.read(size_t(total_rows) * cdim);
                const auto got_qkv = d_qkv.read(size_t(total_rows) * cdim);
                const auto got_al = d_al.read(size_t(total_rows) * vh);
                const auto got_be = d_be.read(size_t(total_rows) * vh);
                const auto got_g = d_g.read(size_t(total_rows) * dinner);
                const auto got_xh = fp16_to_f32(d_xh.read<uint16_t>(size_t(total_rows) * dinner));
                const double tol = bf16 ? 0.025 : 2e-3;
                const double mtol = bf16 ? 0.04 : 5e-3;
                const auto st_s1 = cmp_f32(got_raw, r_raw, 1e-5, 1e-5);
                const auto st_qk = cmp_f32(got_qkv, r_qkv, 1e-4, 2e-4);
                const auto st_al = cmp_f32(got_al, r_al, 1e-4, 2e-4);
                const auto st_be = cmp_f32(got_be, r_be, 1e-4, 2e-4);
                const auto st_x = cmp_f32(got_xh, r_g, tol + 2e-3, mtol + 5e-3);
                // Verify truncated tail rows (seq 3, t_loc in [6,8)) are strictly zeroed in gated_io as well.
                bool tail_zero = true;
                if (!is_lin) {
                    const int t0 = firsts[3] + 6;
                    const int t1 = firsts[3] + 8;
                    for (int r = t0; r < t1; ++r) {
                        for (int c = 0; c < dinner; ++c) {
                            if (got_g[size_t(r) * dinner + c] != 0.0f) tail_zero = false;
                        }
                    }
                }
                const bool all_ok = st_s1.ok && st_qk.ok && st_al.ok && st_be.ok && st_x.ok && tail_zero;
                char lbl[80];
                std::snprintf(lbl, sizeof(lbl), "adjoint_seqs %s P=%2d %s",
                              is_lin ? "lin " : "tree", pt, bf16 ? "BF16" : "FP32");
                std::printf("  %-30s qkv=%.2e ab=%.2e xh_l2=%.3e tail0=%d %s\n",
                            lbl, st_qk.rel_l2, std::max(st_al.rel_l2, st_be.rel_l2),
                            st_x.rel_l2, int(tail_zero), all_ok ? "PASS" : "FAIL");
                if (!all_ok) ++bad;
            }
        }
    }

    // Cross-check FP32 adjoint_seqs vs tree2_p8 on <=2-branch trees (seqs 0..2).
    {
        p::Q4GdnRoSeqs segs3 = segs_f; segs3.n = 3;
        const int r3 = firsts[3];
        Buffer d_g_t2(size_t(r3) * dinner * 4), d_x_t2(size_t(r3) * dinner * 2);
        Buffer d_g_ad(size_t(r3) * dinner * 4), d_x_ad(size_t(r3) * dinner * 2);
        const bool ok1 = md::gdn_a10_fused_ro_seqs_tree_variant_raw(
            md::kTgsm2P8, d_qg.as(), d_ba.as(), d_cw.as(), segs3,
            d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(), d_dt.as(), d_a.as(), d_on.as(),
            d_g_t2.as(), d_x_t2.ptr, d_hd.as<uint32_t>(), d_trs.as<p::PolyTreeSpec>(), seq_ids,
            kDim, vh, kh, r3, eps, nullptr, false);
        const bool ok2 = md::gdn_a10_adjoint_seqs_raw(
            16, false, d_qg.as(), d_ba.as(), d_cw.as(), segs3,
            d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(), d_dt.as(), d_a.as(), d_on.as(),
            d_g_ad.as(), d_x_ad.ptr, d_hd.as<uint32_t>(), d_trs.as<p::PolyTreeSpec>(), seq_ids,
            kDim, vh, kh, r3, eps, nullptr);
        ck(g::device_synchronize());
        if (!ok1 || !ok2) { std::printf("  FAIL: tree2_p8 vs adjoint_seqs launch failed\n"); ++bad; }
        else {
            const auto st = cmp_f32(d_g_ad.read(size_t(r3) * dinner), d_g_t2.read(size_t(r3) * dinner), 2e-3, 5e-3);
            std::printf("  %-30s rel_l2=%.3e rel_max=%.3e %s\n",
                        "adjoint_seqs_p16 vs tree2_p8", st.rel_l2, st.rel_max, st.ok ? "PASS" : "FAIL");
            if (!st.ok) ++bad;
        }
    }

    if (do_bench) {
        std::printf("\n[Bench] 30-layer multi-seq (3 seqs x M=4,5,6 <=2 branch) latency\n");
        p::Q4GdnRoSeqs bf3 = segs_f; bf3.n = 3;
        p::Q4GdnRoSeqs bb3 = segs_b; bb3.n = 3;
        const int r3 = firsts[3];
        auto bench_one = [&](const char* name, auto&& fn) {
            for (int w = 0; w < 5; ++w) fn();
            ck(g::device_synchronize());
            const auto t0 = std::chrono::steady_clock::now();
            constexpr int kIters = 20;
            for (int it = 0; it < kIters; ++it) {
                for (int ly = 0; ly < 30; ++ly) fn();
            }
            ck(g::device_synchronize());
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kIters;
            std::printf("  %-30s %.3f ms / 30 layers\n", name, ms);
        };
        bench_one("tree2_p8 FP32", [&] {
            md::gdn_a10_fused_ro_seqs_tree_variant_raw(
                md::kTgsm2P8, d_qg.as(), d_ba.as(), d_cw.as(), bf3,
                d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(), d_dt.as(), d_a.as(), d_on.as(),
                d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), d_trs.as<p::PolyTreeSpec>(), seq_ids,
                kDim, vh, kh, r3, eps, nullptr, false);
        });
        bench_one("adjoint_seqs_p16 FP32", [&] {
            md::gdn_a10_adjoint_seqs_raw(
                16, false, d_qg.as(), d_ba.as(), d_cw.as(), bf3,
                d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(), d_dt.as(), d_a.as(), d_on.as(),
                d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), d_trs.as<p::PolyTreeSpec>(), seq_ids,
                kDim, vh, kh, r3, eps, nullptr);
        });
        bench_one("adjoint_seqs_p8 FP32", [&] {
            md::gdn_a10_adjoint_seqs_raw(
                8, false, d_qg.as(), d_ba.as(), d_cw.as(), bf3,
                d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(), d_dt.as(), d_a.as(), d_on.as(),
                d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), d_trs.as<p::PolyTreeSpec>(), seq_ids,
                kDim, vh, kh, r3, eps, nullptr);
        });
        bench_one("tree2_p8 BF16", [&] {
            md::gdn_a10_fused_ro_seqs_tree_variant_raw(
                md::kTgsm2P8, d_qg.as(), d_ba.as(), d_cw.as(), bb3,
                d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(), d_dt.as(), d_a.as(), d_on.as(),
                d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), d_trs.as<p::PolyTreeSpec>(), seq_ids,
                kDim, vh, kh, r3, eps, nullptr, true);
        });
        bench_one("adjoint_seqs_p16 BF16", [&] {
            md::gdn_a10_adjoint_seqs_raw(
                16, true, d_qg.as(), d_ba.as(), d_cw.as(), bb3,
                d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(), d_dt.as(), d_a.as(), d_on.as(),
                d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), d_trs.as<p::PolyTreeSpec>(), seq_ids,
                kDim, vh, kh, r3, eps, nullptr);
        });
        bench_one("adjoint_seqs_p8 BF16", [&] {
            md::gdn_a10_adjoint_seqs_raw(
                8, true, d_qg.as(), d_ba.as(), d_cw.as(), bb3,
                d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(), d_dt.as(), d_a.as(), d_on.as(),
                d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), d_trs.as<p::PolyTreeSpec>(), seq_ids,
                kDim, vh, kh, r3, eps, nullptr);
        });
    }
    return bad;
}

// Suite 6: Checkpoint pack/unpack in-place aliasing test (ple_hist + 3 GDN slots + hn_).
int test_checkpoint_pack_unpack() {
    std::printf("\n[Suite 6] Checkpoint pack/unpack & in-place aliasing\n");
    int bad = 0;
    std::mt19937 rng(6666);
    const size_t past_n = 384, s_n = 2048, ple_n = 256, dh = 128;
    // Layout: slot0(past, s), ple_hist, slot1(past, s), slot2(past, s), hn_
    const size_t p0_log = 0, s0_log = past_n;
    const size_t ple_log = s0_log + s_n;
    const size_t p1_log = ple_log + ple_n, s1_log = p1_log + past_n;
    const size_t p2_log = s1_log + s_n, s2_log = p2_log + past_n;
    const size_t rec_n = s2_log + s_n;
    const size_t total_log = rec_n + dh;

    const size_t p0_dev = 0, s0_dev = past_n;
    const size_t ple_dev = s0_dev + s_n / 2;
    const size_t p1_dev = ple_dev + ple_n, s1_dev = p1_dev + past_n;
    const size_t p2_dev = s1_dev + s_n / 2, s2_dev = p2_dev + past_n;
    const size_t rec_dev_n = s2_dev + s_n / 2;
    const size_t total_dev = rec_dev_n + dh;

    auto orig = rand_vec(total_log, rng, -5.0f, 5.0f);
    // Inject special values into S.s regions.
    orig[s0_log + 0] = -0.0f;
    orig[s0_log + 1] = std::numeric_limits<float>::infinity();
    orig[s0_log + 2] = std::numeric_limits<float>::quiet_NaN();
    orig[s2_log + s_n - 1] = 1.0f + std::ldexp(1.0f, -8);

    std::vector<uint8_t> raw_src(total_log * 4);
    std::memcpy(raw_src.data(), orig.data(), raw_src.size());

    auto pack_all = [&](const uint8_t* src, uint8_t* dst) {
        std::memmove(dst + p0_dev * 4, src + p0_log * 4, past_n * 4);
        p::pack_gdn_s_f32_to_bf16(src + s0_log * 4, dst + s0_dev * 4, s_n);
        std::memmove(dst + ple_dev * 4, src + ple_log * 4, ple_n * 4);
        std::memmove(dst + p1_dev * 4, src + p1_log * 4, past_n * 4);
        p::pack_gdn_s_f32_to_bf16(src + s1_log * 4, dst + s1_dev * 4, s_n);
        std::memmove(dst + p2_dev * 4, src + p2_log * 4, past_n * 4);
        p::pack_gdn_s_f32_to_bf16(src + s2_log * 4, dst + s2_dev * 4, s_n);
        std::memmove(dst + rec_dev_n * 4, src + rec_n * 4, dh * 4);
    };

    // Out-of-place pack
    std::vector<uint8_t> dev_oop(total_dev * 4, 0xCC);
    pack_all(raw_src.data(), dev_oop.data());

    // In-place aliased pack (raw_src == dev_dst)
    std::vector<uint8_t> dev_inp = raw_src;
    pack_all(dev_inp.data(), dev_inp.data());

    if (std::memcmp(dev_oop.data(), dev_inp.data(), total_dev * 4) != 0) {
        std::printf("  FAIL: in-place pack != out-of-place pack!\n");
        ++bad;
    }

    // Verify save_slots -> unpack_saved_state round-trip (backward in-place)
    std::vector<uint8_t> saved(total_log * 4, 0xEE);
    std::memcpy(saved.data() + p0_log * 4, dev_oop.data() + p0_dev * 4, past_n * 4);
    std::memcpy(saved.data() + s0_log * 4, dev_oop.data() + s0_dev * 4, s_n * 2);
    std::memcpy(saved.data() + ple_log * 4, dev_oop.data() + ple_dev * 4, ple_n * 4);
    std::memcpy(saved.data() + p1_log * 4, dev_oop.data() + p1_dev * 4, past_n * 4);
    std::memcpy(saved.data() + s1_log * 4, dev_oop.data() + s1_dev * 4, s_n * 2);
    std::memcpy(saved.data() + p2_log * 4, dev_oop.data() + p2_dev * 4, past_n * 4);
    std::memcpy(saved.data() + s2_log * 4, dev_oop.data() + s2_dev * 4, s_n * 2);
    std::memcpy(saved.data() + rec_n * 4, dev_oop.data() + rec_dev_n * 4, dh * 4);

    p::unpack_gdn_s_bf16_to_f32_inplace(saved.data() + s0_log * 4, s_n);
    p::unpack_gdn_s_bf16_to_f32_inplace(saved.data() + s1_log * 4, s_n);
    p::unpack_gdn_s_bf16_to_f32_inplace(saved.data() + s2_log * 4, s_n);

    // Check FP32 regions bit-exact and S.s regions bit-exact vs RTNE->FP32!
    auto eq_bits = [&](size_t off, size_t n, bool is_s) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t got = 0, ref = 0;
            std::memcpy(&got, saved.data() + (off + i) * 4, 4);
            std::memcpy(&ref, orig.data() + (off + i), 4);
            if (is_s) ref = p::gdn_bf16_to_f32_bits(p::gdn_f32_bits_to_bf16_rtne(ref));
            if (got != ref) {
                std::printf("  FAIL: round-trip mismatch off=%zu i=%zu got=0x%08x ref=0x%08x\n", off, i, got, ref);
                ++bad;
                return;
            }
        }
    };
    eq_bits(p0_log, past_n, false); eq_bits(s0_log, s_n, true);
    eq_bits(ple_log, ple_n, false);
    eq_bits(p1_log, past_n, false); eq_bits(s1_log, s_n, true);
    eq_bits(p2_log, past_n, false); eq_bits(s2_log, s_n, true);
    eq_bits(rec_n, dh, false);

    std::printf("  %s (%d failures)\n", bad ? "FAIL" : "PASS", bad);
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") do_bench = true;
    }
    int bad = 0;
    bad += test_gates();
    bad += test_rtne_bit_exact();
    bad += test_bf16_kernels();
    bad += test_1000_step_drift();
    bad += test_seqs_adjoint(do_bench);
    bad += test_checkpoint_pack_unpack();
    std::printf("\nSUMMARY: %s (%d total failures)\n", bad ? "FAIL" : "PASS", bad);
    return bad ? 1 : 0;
}
