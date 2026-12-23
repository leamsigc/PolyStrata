// metal/poly_tests/moe_mpp_a10_parity.cpp - Unit parity, gate/zero-VRAM checks,
// pipeline compile/occupancy checks, and A/B microbenchmarks (--bench) for
// Apple10 Metal 4 Prefill Routed MoE On-the-Fly MPP v2 (STRATA_METAL_PREFILL_A10_MOE).
#include "test_utils.hpp"
#include "../src/poly/gr_mpp_i8.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/launch.hpp"
#include "../src/poly/moe_mpp.hpp"
#include "../src/poly/moe_mpp_a10.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/quant/types.hpp"

#include "ggml.h"

#include <algorithm>
#include <cctype>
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
namespace q = strata::quant;

namespace {

constexpr int kT_Q8_0 = 8;
constexpr int kT_Q4_K = 12;
constexpr int kT_Q5_K = 13;
constexpr int kT_Q6_K = 14;

uint64_t splitmix64(uint64_t& st) {
    uint64_t z = (st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::vector<float> rand_vec(size_t n, float scale, uint64_t seed) {
    std::vector<float> v(n);
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        const float u0 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        const float u1 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        v[i] = scale * (u0 + u1 - 1.0f);
    }
    return v;
}

const char* type_name(int t) {
    switch (t) {
    case kT_Q8_0: return "q8_0";
    case kT_Q4_K: return "q4_K";
    case kT_Q5_K: return "q5_K";
    case kT_Q6_K: return "q6_K";
    default: return "?";
    }
}

struct QuantMat {
    std::vector<uint8_t> raw;
    std::vector<float> fp32;
    size_t row_bytes = 0;
};

QuantMat make_quant_mat(int type, int rows, int cols, uint64_t seed, float scale = 0.30f) {
    QuantMat out;
    out.row_bytes = q::row_bytes(type, cols);
    const auto gt = static_cast<ggml_type>(type);
    ggml_quantize_init(gt);
    auto src = rand_vec(size_t(rows) * size_t(cols), scale, seed);
    std::vector<float> imp(size_t(cols), 1.0f);
    out.raw.resize(size_t(rows) * out.row_bytes);
    ggml_quantize_chunk(gt, src.data(), out.raw.data(), 0, rows, cols, imp.data());
    out.fp32.resize(src.size());
    ggml_get_type_traits(gt)->to_float(out.raw.data(), out.fp32.data(), int64_t(out.fp32.size()));
    return out;
}

struct AccMetrics {
    double cos = 1.0;
    double rel_l2 = 0.0;
    float max_abs = 0.0f;
    int non_finite = 0;
};

AccMetrics measure_accuracy(const std::vector<float>& got, const std::vector<float>& ref) {
    AccMetrics m{};
    double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float a = got[i], b = ref[i];
        if (!std::isfinite(a)) {
            ++m.non_finite;
            continue;
        }
        const double da = double(a), db = double(b);
        dot += da * db;
        ng += da * da;
        nr += db * db;
        const double d = da - db;
        diff2 += d * d;
        m.max_abs = std::max(m.max_abs, std::abs(a - b));
    }
    const double denom = std::sqrt(ng) * std::sqrt(nr);
    m.cos = (denom > 0.0) ? (dot / denom) : (diff2 == 0.0 ? 1.0 : 0.0);
    m.rel_l2 = (nr > 0.0) ? std::sqrt(diff2 / nr) : std::sqrt(diff2);
    return m;
}

int check_metrics(const AccMetrics& m, const char* label, double min_cos, double max_rel_l2) {
    const bool ok = (m.non_finite == 0) && (m.cos >= min_cos) && (m.rel_l2 <= max_rel_l2);
    std::printf("%s %s: cos=%.6f rel_l2=%.5f max_abs=%.5f non_finite=%d\n",
                ok ? "PASS" : "FAIL", label, m.cos, m.rel_l2, m.max_abs, m.non_finite);
    return ok ? 0 : 1;
}

// Zipf-skewed routing covering empty experts (0), tiny (1..15), medium (16..63), 64, dual-acc (65..128), and hot (>128).
void make_zipf_routing(int n, int n_exp, int n_used, uint64_t seed,
                       std::vector<int32_t>& ids, std::vector<float>& wts,
                       bool include_invalid = false) {
    ids.assign(size_t(n) * size_t(n_used), 0);
    wts.assign(size_t(n) * size_t(n_used), 0.0f);
    // Build Zipf CDF over active subset (leaving ~20% experts strictly empty when n_exp >= 16).
    const int n_active = std::max(n_used, n_exp - std::max(1, n_exp / 5));
    std::vector<double> cdf(size_t(n_active), 0.0);
    double sum = 0.0;
    for (int i = 0; i < n_active; ++i) {
        sum += 1.0 / std::pow(double(i + 1), 1.05);
        cdf[size_t(i)] = sum;
    }
    for (double& c : cdf) c /= sum;

    // Permute expert indices so hot experts are scattered across expert IDs (not just 0..7).
    std::vector<int> perm(static_cast<size_t>(n_exp));
    for (int i = 0; i < n_exp; ++i) perm[size_t(i)] = (i * 37 + 5) % n_exp;

    uint64_t st = seed;
    for (int t = 0; t < n; ++t) {
        std::vector<int> picked;
        picked.reserve(size_t(n_used));
        float wsum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            int e = 0;
            // Ensure expert perm[0] gets >128 rows whenever n >= 256 (deterministic hot expert).
            if (k == 0 && n >= 256 && (t % 3 != 0)) {
                e = perm[0];
            } else if (k == 1 && n >= 128 && (t % 2 == 0)) {
                e = perm[1];  // ~64..1024 rows
            } else {
                for (int tries = 0; tries < 16; ++tries) {
                    const double u = double((splitmix64(st) >> 11) & 0x1FFFFFFFFFFFFFULL) * (1.0 / 9007199254740992.0);
                    auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
                    const int rank = std::min(n_active - 1, int(it - cdf.begin()));
                    e = perm[size_t(rank)];
                    if (std::find(picked.begin(), picked.end(), e) == picked.end()) break;
                }
            }
            picked.push_back(e);
            const float w = 0.05f + 0.30f * float((splitmix64(st) >> 40) & 0xFFFFULL) / 65535.0f;
            ids[size_t(t) * size_t(n_used) + size_t(k)] = e;
            wts[size_t(t) * size_t(n_used) + size_t(k)] = w;
            wsum += w;
        }
        for (int k = 0; k < n_used; ++k) wts[size_t(t) * size_t(n_used) + size_t(k)] /= wsum;
        if (include_invalid && (t == n - 1)) {
            ids[size_t(t) * size_t(n_used) + size_t(n_used - 1)] = -1;
        }
    }
}

struct ExpertPool {
    int gu_type = kT_Q4_K;
    int d_type = kT_Q6_K;
    bool planar_q6_n8 = false;
    int n_exp = 256;
    int n_embd = 2048;
    int n_ff = 512;
    size_t gu_bytes = 0;
    size_t d_bytes = 0;
    size_t up_off = 0;
    size_t down_off = 0;
    size_t expert_bytes = 0;
    int n_distinct = 16;
    std::vector<QuantMat> g_mats, u_mats, d_mats;
    std::vector<std::unique_ptr<Buffer>> distinct_bufs;
    std::vector<const void*> h_table;
    std::unique_ptr<Buffer> d_table;

    void init(int gu_t, int d_t, int ne, int embd, int ff, int distinct, uint64_t seed,
              bool use_planar_q6_n8 = false) {
        gu_type = gu_t;
        d_type = d_t;
        planar_q6_n8 = use_planar_q6_n8;
        n_exp = ne;
        n_embd = embd;
        n_ff = ff;
        n_distinct = std::min(distinct, ne);
        gu_bytes = q::row_bytes(gu_type, n_embd) * size_t(n_ff);
        d_bytes = q::row_bytes(d_type, n_ff) * size_t(n_embd);
        up_off = gu_bytes;
        down_off = planar_q6_n8 ? ((2ULL * gu_bytes + 15ULL) & ~15ULL) : (2ULL * gu_bytes);
        expert_bytes = down_off + d_bytes;

        g_mats.resize(size_t(n_distinct));
        u_mats.resize(size_t(n_distinct));
        d_mats.resize(size_t(n_distinct));
        distinct_bufs.clear();
        distinct_bufs.reserve(size_t(n_distinct));
        std::vector<uint8_t> blob(expert_bytes, 0);
        for (int i = 0; i < n_distinct; ++i) {
            g_mats[size_t(i)] = make_quant_mat(gu_type, n_ff, n_embd, seed + uint64_t(i) * 97ULL + 1ULL, 0.25f);
            u_mats[size_t(i)] = make_quant_mat(gu_type, n_ff, n_embd, seed + uint64_t(i) * 97ULL + 2ULL, 0.25f);
            d_mats[size_t(i)] = make_quant_mat(d_type, n_embd, n_ff, seed + uint64_t(i) * 97ULL + 3ULL, 0.25f);
            std::memcpy(blob.data(), g_mats[size_t(i)].raw.data(), gu_bytes);
            std::memcpy(blob.data() + up_off, u_mats[size_t(i)].raw.data(), gu_bytes);
            if (planar_q6_n8) {
                p::repack_q6_k_to_n8_cpu(d_mats[size_t(i)].raw.data(), blob.data() + down_off, n_ff, n_embd);
            } else {
                std::memcpy(blob.data() + down_off, d_mats[size_t(i)].raw.data(), d_bytes);
            }
            distinct_bufs.push_back(std::make_unique<Buffer>(expert_bytes));
            distinct_bufs.back()->put(blob.data(), expert_bytes);
        }

        h_table.resize(size_t(n_exp));
        for (int e = 0; e < n_exp; ++e) {
            h_table[size_t(e)] = distinct_bufs[size_t(e % n_distinct)]->ptr;
        }
        d_table = std::make_unique<Buffer>(size_t(n_exp) * sizeof(void*));
        d_table->put(h_table.data(), size_t(n_exp) * sizeof(void*));
        ck(g::metal::register_indirect(d_table->ptr, h_table.data(), h_table.size()));
    }

    int slot_for(int e) const { return e % n_distinct; }

    // Exact FP32 CPU reference on sampled tokens (exact FP16 rounding on x and hs).
    std::vector<float> cpu_ref_tokens(const std::vector<float>& xn, const std::vector<int32_t>& ids,
                                      const std::vector<float>& wts, const std::vector<float>& fo_init,
                                      int n_used, float clamp_limit, bool add_to_out,
                                      const std::vector<int>& tok_list) const {
        const bool do_clamp = (clamp_limit > 0.0f && std::isfinite(clamp_limit));
        std::vector<float> out(tok_list.size() * size_t(n_embd), 0.0f);
        std::vector<float> xh(static_cast<size_t>(n_embd));
        std::vector<float> hs(static_cast<size_t>(n_ff));
        for (size_t ti = 0; ti < tok_list.size(); ++ti) {
            const int t = tok_list[ti];
            for (int d = 0; d < n_embd; ++d) {
                const float v = std::clamp(xn[size_t(t) * size_t(n_embd) + size_t(d)], -65504.0f, 65504.0f);
                xh[size_t(d)] = float(_Float16(v));
            }
            std::vector<double> acc(size_t(n_embd), 0.0);
            for (int k = 0; k < n_used; ++k) {
                const int e = ids[size_t(t) * size_t(n_used) + size_t(k)];
                const float w = wts[size_t(t) * size_t(n_used) + size_t(k)];
                if (e < 0 || e >= n_exp || w == 0.0f || !std::isfinite(w)) continue;
                const int s = slot_for(e);
                const auto& wg = g_mats[size_t(s)].fp32;
                const auto& wu = u_mats[size_t(s)].fp32;
                const auto& wd = d_mats[size_t(s)].fp32;
                for (int f = 0; f < n_ff; ++f) {
                    double dg = 0.0, du = 0.0;
                    const float* rg = wg.data() + size_t(f) * size_t(n_embd);
                    const float* ru = wu.data() + size_t(f) * size_t(n_embd);
                    for (int d = 0; d < n_embd; ++d) {
                        const double xd = double(xh[size_t(d)]);
                        dg += double(rg[d]) * xd;
                        du += double(ru[d]) * xd;
                    }
                    float g_v = float(dg), u_v = float(du);
                    if (do_clamp) {
                        g_v = std::min(g_v, clamp_limit);
                        u_v = std::clamp(u_v, -clamp_limit, clamp_limit);
                    }
                    const float sw = (g_v / (1.0f + std::exp(-g_v))) * u_v;
                    hs[size_t(f)] = float(_Float16(std::clamp(sw, -65504.0f, 65504.0f)));
                }
                for (int d = 0; d < n_embd; ++d) {
                    double dd = 0.0;
                    const float* rd = wd.data() + size_t(d) * size_t(n_ff);
                    for (int f = 0; f < n_ff; ++f) dd += double(rd[f]) * double(hs[size_t(f)]);
                    const float y_h = float(_Float16(std::clamp(float(dd), -65504.0f, 65504.0f)));
                    acc[size_t(d)] += double(w) * double(y_h);
                }
            }
            for (int d = 0; d < n_embd; ++d) {
                const float base = add_to_out ? fo_init[size_t(t) * size_t(n_embd) + size_t(d)] : 0.0f;
                out[ti * size_t(n_embd) + size_t(d)] = base + float(acc[size_t(d)]);
            }
        }
        return out;
    }
};

int test_policy_and_zero_vram(g::Stream s) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    // Must start with 0 scratch bytes allocated.
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "initial scratch must be 0 bytes");

    // 1. Non-Apple10 must always disable even with overrides set.
    md::MetalHwTopo non_a10 = md::hw_topo();
    non_a10.is_apple10 = false;
    md::set_hw_topo_override_for_test(&non_a10);
    md::set_prefill_a10_for_test(1, -1, /*force_non_a10=*/false);
    p::metal_moe_mpp_a10_set_override(1);
    expect(p::metal_moe_mpp_a10_mode() == 0, "non-Apple10 must disable mode=1");
    expect(!p::metal_moe_mpp_a10_enabled(), "non-Apple10 enabled() must be false");
    p::metal_moe_mpp_a10_set_override(2);
    expect(p::metal_moe_mpp_a10_mode() == 0, "non-Apple10 must disable mode=2");
    p::metal_moe_mpp_a10_set_override(3);
    expect(p::metal_moe_mpp_a10_mode() == 0, "non-Apple10 must disable mode=3");
    p::metal_moe_mpp_a10_set_override(4);
    expect(p::metal_moe_mpp_a10_mode() == 0, "non-Apple10 must disable mode=4");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "non-Apple10 warm must allocate 0 bytes");

    // Dummy buffers to ensure run() returns false without mutating fo or allocating scratch.
    Buffer dummy_table(16 * sizeof(void*)), dummy_x(16 * 256 * 4), dummy_ids(16 * 8 * 4),
        dummy_wts(16 * 8 * 4), dummy_fo(16 * 256 * 4);
    ck(g::memset_async(dummy_fo.ptr, 0xA5, 16 * 256 * 4, s));
    ck(g::stream_synchronize(s));
    const bool ran_non_a10 = p::metal_moe_mpp_a10_run(
        dummy_table.as<const void*>(), kT_Q4_K, kT_Q6_K, 0, 0, 16, 8, 256, 256, 16, 0.0f,
        dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s);
    expect(!ran_non_a10, "non-Apple10 run() must return false");
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "non-Apple10 run() must allocate 0 bytes");
    auto fo_bytes = dummy_fo.read<uint8_t>(16 * 256 * 4);
    for (uint8_t b : fo_bytes) {
        if (b != 0xA5) {
            expect(false, "non-Apple10 run() must not touch fo");
            break;
        }
    }

    // 2. Master PREFILL_A10=0 must disable even on Apple10.
    md::set_prefill_a10_for_test(0, -1, /*force_non_a10=*/true);
    p::metal_moe_mpp_a10_set_override(1);
    expect(p::metal_moe_mpp_a10_mode() == 0, "PREFILL_A10=0 must disable moe_mpp_a10");
    p::metal_moe_mpp_a10_set_override(3);
    expect(p::metal_moe_mpp_a10_mode() == 0, "PREFILL_A10=0 must disable moe_mpp_a10 mode=3");
    p::metal_moe_mpp_a10_set_override(4);
    expect(p::metal_moe_mpp_a10_mode() == 0, "PREFILL_A10=0 must disable moe_mpp_a10 mode=4");
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "PREFILL_A10=0 must allocate 0 bytes");

    // 3. Explicit STRATA_METAL_PREFILL_A10_MOE=0 (override=0) must disable even when PREFILL_A10=1.
    md::set_prefill_a10_for_test(1, -1, /*force_non_a10=*/true);
    p::metal_moe_mpp_a10_set_override(0);
    expect(p::metal_moe_mpp_a10_mode() == 0, "MOE=0 rollback must disable moe_mpp_a10");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 256, 2048, 512), "MOE=0 ready_for must be false");
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "MOE=0 must allocate 0 bytes");

    // 4. optimize=false must disable.
    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(false);
    p::metal_moe_mpp_a10_set_override(1);
    expect(p::metal_moe_mpp_a10_mode() == 0, "optimize=false must disable moe_mpp_a10");
    p::metal_moe_mpp_a10_set_override(3);
    expect(p::metal_moe_mpp_a10_mode() == 0, "optimize=false must disable moe_mpp_a10 mode=3");
    p::metal_moe_mpp_a10_set_override(4);
    expect(p::metal_moe_mpp_a10_mode() == 0, "optimize=false must disable moe_mpp_a10 mode=4");
    g::metal::set_optimize(prev_opt);

    // 5. Enabled (force_non_a10=true) + warm_moe_mpp_a10_pipelines() must allocate 0 scratch bytes (strictly lazy),
    //    must stay disabled (mode=0, ready_for=false) when Metal 4 MPP is unavailable,
    //    and planar_q6_n8=true must be supported on Q6_K and fail closed on non-Q6_K.
    const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    md::set_prefill_a10_for_test(1, -1, /*force_non_a10=*/true);
    p::metal_moe_mpp_a10_set_override(1);
    expect(p::metal_moe_mpp_a10_mode() == (has_m4 ? 1 : 0),
           has_m4 ? "override=1 must select mode 1" : "override=1 must stay 0 without Metal 4 MPP");
    expect(p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*planar_q6_n8=*/true) == has_m4,
           "mode=1 ready_for(planar_q6_n8=true, Q6_K) must match has_m4");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q4_K, 256, 2048, 512, /*planar_q6_n8=*/true),
           "mode=1 ready_for(planar_q6_n8=true, non-Q6_K) must fail closed");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "warm_moe_mpp_a10_pipelines(mode=1) must allocate 0 scratch");
    p::metal_moe_mpp_a10_set_override(2);
    expect(p::metal_moe_mpp_a10_mode() == (has_m4 ? 2 : 0),
           has_m4 ? "override=2 must select mode 2" : "override=2 must stay 0 without Metal 4 MPP");
    expect(p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*planar_q6_n8=*/true) == has_m4,
           "mode=2 ready_for(planar_q6_n8=true, Q6_K) must match has_m4");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q4_K, 256, 2048, 512, /*planar_q6_n8=*/true),
           "mode=2 ready_for(planar_q6_n8=true, non-Q6_K) must fail closed");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "warm_moe_mpp_a10_pipelines(mode=2) must allocate 0 scratch");
    p::metal_moe_mpp_a10_set_override(3);
    expect(p::metal_moe_mpp_a10_mode() == (has_m4 ? 3 : 0),
           has_m4 ? "override=3 must select mode 3" : "override=3 must stay 0 without Metal 4 MPP");
    expect(p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*planar_q6_n8=*/true) == has_m4,
           "mode=3 ready_for(planar_q6_n8=true, Q6_K) must match has_m4");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q4_K, 256, 2048, 512, /*planar_q6_n8=*/true),
           "mode=3 ready_for(planar_q6_n8=true, non-Q6_K) must fail closed");
    expect(!md::moe_mpp_a10_run_mode(3, dummy_table.as<const void*>(), kT_Q4_K, kT_Q4_K, 0, 0, 16, 8, 256, 256, 16,
                                     0.0f, dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s,
                                     nullptr, true, false, /*planar_q6_n8=*/true),
           "mode=3 run_mode(planar_q6_n8=true, non-Q6_K) must fail closed");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "warm_moe_mpp_a10_pipelines(mode=3) must allocate 0 scratch");
    p::metal_moe_mpp_a10_set_override(4);
    expect(p::metal_moe_mpp_a10_mode() == (has_m4 ? 4 : 0),
           has_m4 ? "override=4 must select mode 4" : "override=4 must stay 0 without Metal 4 MPP");
    expect(p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*planar_q6_n8=*/true) == has_m4,
           "mode=4 ready_for(planar_q6_n8=true, Q6_K) must match has_m4");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q4_K, 256, 2048, 512, /*planar_q6_n8=*/true),
           "mode=4 ready_for(planar_q6_n8=true, non-Q6_K) must fail closed");
    expect(!p::metal_moe_mpp_a10_run(dummy_table.as<const void*>(), kT_Q4_K, kT_Q6_K, 0, 8, 16, 8, 256, 256, 16, 0.0f,
                                     dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s,
                                     nullptr, true, /*planar_q6_n8=*/true),
           "mode=4 public run(planar_q6_n8=true, unaligned down_off) must fail closed");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "warm_moe_mpp_a10_pipelines(mode=4) must allocate 0 scratch");
    if (!std::getenv("STRATA_METAL_PREFILL_A10_MOE")) {
        p::metal_moe_mpp_a10_set_override(-1);
        expect(p::metal_moe_mpp_a10_mode() == (has_m4 ? 2 : 0),
               has_m4 ? "default active mode must remain 2 (unpadded-gather dev x tg FP16)"
                      : "default active mode must stay 0 without Metal 4 MPP");
    } else {
        std::string ev(std::getenv("STRATA_METAL_PREFILL_A10_MOE"));
        for (char& ch : ev) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (ev == "3" || ev == "i8" || ev == "int8") {
            p::metal_moe_mpp_a10_set_override(-1);
            expect(p::metal_moe_mpp_a10_mode() == (has_m4 ? 3 : 0),
                   "env STRATA_METAL_PREFILL_A10_MOE={3,i8,int8} must match has_m4 ? 3 : 0");
        } else if (ev == "4" || ev == "i8v4" || ev == "slc4") {
            p::metal_moe_mpp_a10_set_override(-1);
            expect(p::metal_moe_mpp_a10_mode() == (has_m4 ? 4 : 0),
                   "env STRATA_METAL_PREFILL_A10_MOE={4,i8v4,slc4} must match has_m4 ? 4 : 0");
        }
    }

    // 6. Shape/type/alignment rejections must return false without allocating scratch.
    expect(!p::metal_moe_mpp_a10_ready_for(2, kT_Q6_K, 256, 2048, 512), "Q4_0 must be rejected");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, 21, 256, 2048, 512), "IQ3_S must be rejected");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 256, 384, 512), "n_embd%256!=0 must be rejected");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 256, 2048, 128), "n_ff%256!=0 must be rejected");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 0, 2048, 512), "n_expert=0 must be rejected");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 1025, 2048, 512), "n_expert=1025 must be rejected");
    expect(!p::metal_moe_mpp_a10_run(dummy_table.as<const void*>(), kT_Q4_K, kT_Q6_K, 0, 0, 16, 8, 256, 256, 15, 0.0f,
                                     dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s),
           "n=15 (<16) must return false");
    expect(!p::metal_moe_mpp_a10_run(dummy_table.as<const void*>(), kT_Q4_K, kT_Q6_K, 8, 0, 16, 8, 256, 256, 16, 0.0f,
                                     dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s),
           "misaligned Q4_K up_off=8 (<16B aligned) must return false");
    expect(!p::metal_moe_mpp_a10_run(dummy_table.as<const void*>(), kT_Q4_K, kT_Q6_K, 0, 1, 16, 8, 256, 256, 16, 0.0f,
                                     dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s),
           "misaligned Q6_K down_off=1 (<2B aligned) must return false");
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "rejected calls must allocate 0 scratch");

    // Restore overrides.
    p::metal_moe_mpp_a10_set_override(-1);
    md::set_prefill_a10_for_test(-1, -1, false);
    md::set_hw_topo_override_for_test(nullptr);

    if (bad == 0) std::printf("PASS policy_and_zero_vram (0 bytes allocated when disabled/non-A10/rejected)\n");
    return bad;
}

int test_compile_all_pipelines() {
    int bad = 0;
    const auto& src = md::moe_mpp_a10_source();
    std::string err;

    const char* safe_kernels[] = {
        "poly_a10_moe_plan_hist_v2",
        "poly_a10_moe_plan_scan_v2",
        "poly_a10_moe_plan_scan_slc",
        "poly_a10_moe_plan_scan_slc4",
        "poly_a10_moe_plan_place_v2",
        "poly_a10_moe_f32_to_f16",
        "poly_a10_moe_gather_unpadded_f16",
        "poly_a10_moe_gather_unpadded_h16",
        "poly_a10_moe_gather_unpadded_i8_row_f32",
        "poly_a10_moe_gather_unpadded_i8_row_h16",
        "poly_a10_moe_swiglu_i8_row",
        "poly_a10_moe_swiglu_i8_row_v4",
        "poly_a10_moe_combine_f16",
    };
    std::printf("Safe kernels compile & max_threads:\n");
    for (const char* k : safe_kernels) {
        auto* pipe = g::metal::pipeline("poly_moe_mpp_a10", src.c_str(), k, err, false);
        if (!pipe) {
            std::printf("  FAIL compile [%s]: %s\n", k, err.c_str());
            ++bad;
        } else {
            const uint32_t mt = g::metal::max_threads(pipe);
            const std::string_view sv(k);
            const uint32_t need = (sv == "poly_a10_moe_plan_scan_slc" || sv == "poly_a10_moe_plan_scan_slc4")
                ? 1024u
                : ((sv == "poly_a10_moe_plan_hist_v2" || sv == "poly_a10_moe_plan_place_v2") ? 512u : 256u);
            std::printf("  %-42s: max_threads=%u\n", k, mt);
            if (mt < need) {
                std::printf("FAIL occupancy [%s]: max_threads=%u < %u\n", k, mt, need);
                ++bad;
            }
        }
    }

    const char* fmts[] = {"q4_K", "q5_K", "q6_K", "q8_0"};
    const char* dq_pfx[] = {"poly_a10_moe_dq_i8_row_gu_", "poly_a10_moe_dq_i8_row_dn_"};
    std::printf("SLC INT8 DQ kernels compile & max_threads (fast_math=false):\n");
    for (const char* pfx_name : dq_pfx) {
        std::printf("  %-26s:", pfx_name);
        for (const char* f : fmts) {
            const std::string kn = std::string(pfx_name) + f;
            auto* pipe = g::metal::pipeline("poly_moe_mpp_a10", src.c_str(), kn.c_str(), err, false);
            if (!pipe) {
                std::printf(" %s=FAIL(%s)", f, err.c_str());
                ++bad;
            } else {
                const uint32_t mt = g::metal::max_threads(pipe);
                std::printf(" %s=%u", f, mt);
                if (mt < 256u) ++bad;
            }
        }
        std::printf("\n");
    }
    for (const char* kn : {"poly_a10_moe_dq_i8_row_dn_q6_K_n8",
                           "poly_a10_moe_dq_i8_row_dn_q6_K_n8_v4",
                           "poly_a10_moe_dq_i8_row_gu_q5_K_v4",
                           "poly_a10_moe_dq_i8_row_dn_q5_K_v4"}) {
        auto* pipe = g::metal::pipeline("poly_moe_mpp_a10", src.c_str(), kn, err, false);
        if (!pipe) {
            std::printf("  FAIL compile [%s]: %s\n", kn, err.c_str());
            ++bad;
        } else {
            const uint32_t mt = g::metal::max_threads(pipe);
            std::printf("  %-42s: max_threads=%u\n", kn, mt);
            if (mt < 256u) ++bad;
        }
    }

    const char* pfx[] = {
        "poly_a10_moe_gu_f16_tg_",
        "poly_a10_moe_gu_f16_dev_",
        "poly_a10_moe_down_f16_",
    };
    std::printf("Pipeline compile & max_threads (fast_math=true):\n");
    for (const char* pfx_name : pfx) {
        std::printf("  %-26s:", pfx_name);
        for (const char* f : fmts) {
            const std::string kn = std::string(pfx_name) + f;
            auto* pipe = g::metal::pipeline("poly_moe_mpp_a10", src.c_str(), kn.c_str(), err, true);
            if (!pipe) {
                std::printf(" %s=FAIL(%s)", f, err.c_str());
                ++bad;
            } else {
                const uint32_t mt = g::metal::max_threads(pipe);
                std::printf(" %s=%u", f, mt);
                if (mt < 256u) ++bad;
            }
        }
        std::printf("\n");
    }
    for (const char* kn : {"poly_a10_moe_down_f16_q6_K_n8",
                           "poly_a10_moe_gemm_i8_slc_gu",
                           "poly_a10_moe_gemm_i8_slc_dn",
                           "poly_a10_moe_gemm_i8_slc4_k512",
                           "poly_a10_moe_gemm_i8_slc4_k2048",
                           "poly_a10_moe_gemm_i8_slc4_dyn"}) {
        auto* pipe = g::metal::pipeline("poly_moe_mpp_a10", src.c_str(), kn, err, true);
        if (!pipe) {
            std::printf("  FAIL compile [%s]: %s\n", kn, err.c_str());
            ++bad;
        } else {
            const uint32_t mt = g::metal::max_threads(pipe);
            const std::string_view sv(kn);
            const uint32_t need = (sv == "poly_a10_moe_down_f16_q6_K_n8") ? 256u
                : ((sv == "poly_a10_moe_gemm_i8_slc_gu" || sv == "poly_a10_moe_gemm_i8_slc_dn") ? 512u : 128u);
            std::printf("  %-42s: max_threads=%u\n", kn, mt);
            if (mt < need) {
                std::printf("FAIL occupancy [%s]: max_threads=%u < %u\n", kn, mt, need);
                ++bad;
            }
        }
    }
    if (bad == 0) std::printf("PASS compile_all_pipelines (43 kernels, all >= required th/TG)\n");
    return bad;
}

int run_parity_case_routing(g::Stream s, const ExpertPool& pool, int n, int n_used,
                            const std::vector<int32_t>& ids, const std::vector<float>& wts,
                            float clamp_limit, bool add_to_out, bool use_xn_h_pre,
                            uint64_t seed, const char* tag, bool unchunked = false) {
    int bad = 0;
    const int n_embd = pool.n_embd;
    auto xn = rand_vec(size_t(n) * size_t(n_embd), 0.75f, seed + 11ULL);
    auto fo_init = rand_vec(size_t(n) * size_t(n_embd), 0.50f, seed + 29ULL);

    // Sample tokens spread across the batch (including first, middle, and last/invalid token).
    // For unchunked exact-boundary tests, also include the first and last token of every active expert
    // so every single bucket/partial-SG/M_CAP split tile is verified against the CPU reference.
    std::vector<int> sample_toks;
    std::vector<uint8_t> seen_tok(size_t(n), 0);
    auto add_tok = [&](int t) {
        if (t >= 0 && t < n && !seen_tok[size_t(t)]) {
            seen_tok[size_t(t)] = 1;
            sample_toks.push_back(t);
        }
    };
    const int stride = std::max(1, n / 12);
    for (int t = 0; t < n; t += stride) add_tok(t);
    add_tok(n - 1);
    if (unchunked) {
        std::vector<int> first_t(size_t(pool.n_exp), -1);
        std::vector<int> last_t(size_t(pool.n_exp), -1);
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < n_used; ++k) {
                const int e = ids[size_t(t) * size_t(n_used) + size_t(k)];
                if (e >= 0 && e < pool.n_exp) {
                    if (first_t[size_t(e)] < 0) first_t[size_t(e)] = t;
                    last_t[size_t(e)] = t;
                }
            }
        }
        for (int e = 0; e < pool.n_exp; ++e) {
            if (first_t[size_t(e)] >= 0) {
                add_tok(first_t[size_t(e)]);
                add_tok(last_t[size_t(e)]);
            }
        }
        std::sort(sample_toks.begin(), sample_toks.end());
    }

    auto ref = pool.cpu_ref_tokens(xn, ids, wts, fo_init, n_used, clamp_limit, add_to_out, sample_toks);

    // Guard-poisoned buffers (0xFF before and after fo).
    constexpr size_t kGuardFloats = 1024;
    const size_t fo_elems = size_t(n) * size_t(n_embd);
    Buffer d_xn(xn);
    Buffer d_ids(ids.size() * sizeof(int32_t));
    d_ids.put(ids.data(), ids.size() * sizeof(int32_t));
    Buffer d_wts(wts);
    Buffer d_fo_guarded((fo_elems + 2 * kGuardFloats) * sizeof(float));

    std::unique_ptr<Buffer> d_xnh;
    if (use_xn_h_pre) {
        std::vector<uint16_t> xnh(xn.size());
        for (size_t i = 0; i < xn.size(); ++i) {
            const _Float16 h = static_cast<_Float16>(std::clamp(xn[i], -65504.0f, 65504.0f));
            std::memcpy(&xnh[i], &h, 2);
        }
        d_xnh = std::make_unique<Buffer>(xnh.size() * 2ULL);
        d_xnh->put(xnh.data(), xnh.size() * 2ULL);
    }

    std::vector<float> got_m1;
    std::vector<float> got_m3;
    bool m3_expect_fp16_fb = false;
    const int modes[4] = {1, 2, 3, 4};
    for (int mode : modes) {
        // Poison entire guarded fo buffer with 0xFF, then write fo_init into interior.
        ck(g::memset_async(d_fo_guarded.ptr, 0xFF, (fo_elems + 2 * kGuardFloats) * sizeof(float), s));
        float* fo_ptr = d_fo_guarded.as<float>() + kGuardFloats;
        ck(g::memcpy_async(fo_ptr, fo_init.data(), fo_elems * sizeof(float), g::kHostToDevice, s));
        ck(g::stream_synchronize(s));

        const size_t scratch_before = md::moe_mpp_a10_scratch_allocated_bytes();
        const uint64_t syncs_before = g::metal::stats().host_syncs;
        const bool ok = md::moe_mpp_a10_run_mode(
            mode, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
            pool.up_off, pool.down_off, pool.n_exp, n_used, pool.n_embd, pool.n_ff,
            n, clamp_limit, use_xn_h_pre ? nullptr : d_xn.as(), d_ids.as<int32_t>(),
            d_wts.as(), fo_ptr, s, use_xn_h_pre ? d_xnh->ptr : nullptr, add_to_out,
            unchunked, pool.planar_q6_n8);
        const uint64_t syncs_after = g::metal::stats().host_syncs;
        const size_t scratch_after = md::moe_mpp_a10_scratch_allocated_bytes();
        if (!ok) {
            std::printf("FAIL %s mode=%d: run returned false\n", tag, mode);
            ++bad;
            continue;
        }
        // Steady-state dispatch (no scratch slab growth) must perform 0 host syncs;
        // growing from an existing smaller slab calls gpu::free_device() once to immediately free
        // the retired slab, which synchronizes active streams.
        if (scratch_after == scratch_before && syncs_after != syncs_before) {
            std::printf("FAIL %s mode=%d: unexpected host syncs (%llu -> %llu, scratch %zu -> %zu)\n",
                        tag, mode, (unsigned long long) syncs_before, (unsigned long long) syncs_after,
                        scratch_before, scratch_after);
            ++bad;
        }
        ck(g::stream_synchronize(s));

        // Check guard zones untouched (still 0xFF).
        auto full_u8 = d_fo_guarded.read<uint8_t>((fo_elems + 2 * kGuardFloats) * sizeof(float));
        bool guard_ok = true;
        for (size_t i = 0; i < kGuardFloats * 4; ++i) {
            if (full_u8[i] != 0xFF) { guard_ok = false; break; }
        }
        const size_t tail_off = (kGuardFloats + fo_elems) * 4;
        for (size_t i = tail_off; i < full_u8.size() && guard_ok; ++i) {
            if (full_u8[i] != 0xFF) { guard_ok = false; break; }
        }
        if (!guard_ok) {
            std::printf("FAIL %s mode=%d: 0xFF guard zone corrupted!\n", tag, mode);
            ++bad;
        }

        // Extract sampled tokens.
        std::vector<float> got(sample_toks.size() * size_t(n_embd));
        const float* full_f = reinterpret_cast<const float*>(full_u8.data()) + kGuardFloats;
        for (size_t ti = 0; ti < sample_toks.size(); ++ti) {
            const int t = sample_toks[ti];
            std::memcpy(got.data() + ti * size_t(n_embd), full_f + size_t(t) * size_t(n_embd),
                        size_t(n_embd) * sizeof(float));
        }
        const char* mtag = (mode == 1) ? "tg" : (mode == 2) ? "dev" : (mode == 3) ? "slc_i8" : "slc4_i8";
        char lbl[160];
        std::snprintf(lbl, sizeof(lbl), "%s mode=%d (%s)", tag, mode, mtag);
        if (mode == 3) {
            // Small batches (n <= 128 for Qwen4 shape) or (2*n_ff >= n_embd) auto-fallback cleanly to mode=2 FP16.
            m3_expect_fp16_fb = ((2 * pool.n_ff) >= pool.n_embd) ||
                                (n <= 128 && pool.n_embd == 2048 && pool.n_ff == 512 && n_used == 8);
            const double min_c = m3_expect_fp16_fb ? 0.9999 : 0.9985;
            const double max_l = m3_expect_fp16_fb ? 5e-3   : 0.055;
            bad += check_metrics(measure_accuracy(got, ref), lbl, min_c, max_l);
            got_m3 = std::move(got);
        } else if (mode == 4) {
            // mode=4 aliases hs+hs_s+(ye_h-gu_h) -> fits ec=1 at n=128 on Qwen4 shape; falls back for n <= 64 or 2*n_ff >= n_embd.
            const bool m4_expect_fp16_fb = ((2 * pool.n_ff) >= pool.n_embd) ||
                                           (n <= 64 && pool.n_embd == 2048 && pool.n_ff == 512 && n_used == 8);
            const double min_c = m4_expect_fp16_fb ? 0.9999 : 0.9985;
            const double max_l = m4_expect_fp16_fb ? 5e-3   : 0.055;
            bad += check_metrics(measure_accuracy(got, ref), lbl, min_c, max_l);
            if (!got_m3.empty() && m4_expect_fp16_fb == m3_expect_fp16_fb) {
                const AccMetrics m34 = measure_accuracy(got, got_m3);
                if (m34.non_finite != 0 || m34.cos < 0.9995 || m34.rel_l2 > 1e-2) {
                    std::printf("FAIL %s mode4-vs-mode3 mismatch: cos=%.6f rel_l2=%.5f max_abs=%.5f non_finite=%d\n",
                                tag, m34.cos, m34.rel_l2, m34.max_abs, m34.non_finite);
                    ++bad;
                }
            }
        } else {
            // Both mode=1 and mode=2 are pure FP16 on-the-fly MPP: strict FP16 tolerance vs CPU ref.
            bad += check_metrics(measure_accuracy(got, ref), lbl, 0.99995, 5e-3);
            if (mode == 1) {
                got_m1 = std::move(got);
            } else if (!got_m1.empty()) {
                const AccMetrics m12 = measure_accuracy(got, got_m1);
                if (m12.non_finite != 0 || m12.cos < 0.99999 || m12.rel_l2 > 1e-3) {
                    std::printf("FAIL %s mode1-vs-mode2 mismatch: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                                tag, m12.cos, m12.rel_l2, m12.max_abs);
                    ++bad;
                }
            }
        }
    }
    return bad;
}

int run_parity_case(g::Stream s, const ExpertPool& pool, int n, int n_used,
                    float clamp_limit, bool add_to_out, bool use_xn_h_pre,
                    bool include_invalid, uint64_t seed, const char* tag, bool unchunked = false) {
    std::vector<int32_t> ids;
    std::vector<float> wts;
    make_zipf_routing(n, pool.n_exp, n_used, seed + 47ULL, ids, wts, include_invalid);
    return run_parity_case_routing(s, pool, n, n_used, ids, wts, clamp_limit, add_to_out, use_xn_h_pre, seed, tag, unchunked);
}

// Deterministic routing hitting every exact M_CAP=128 bucket & partial-SG boundary in a single chunk:
// {0, 1, 15, 16, 17, 32, 33, 48, 49, 64, 65, 96, 97, 127, 128, 129, 193, 256}.
int run_exact_boundary_case(g::Stream s, const ExpertPool& pool, uint64_t seed) {
    const int counts[] = {1, 15, 16, 17, 32, 33, 48, 49, 64, 65, 96, 97, 127, 128, 129, 193, 256, 2};
    std::vector<int32_t> flat;
    int eid = 3;  // leave experts 0..2 strictly empty
    for (int c : counts) {
        for (int i = 0; i < c; ++i) flat.push_back(eid);
        eid += 7;
    }
    // flat.size() == 1368 == 171 * 8 (fits in single chunk <= 256 on all Macs)
    const int n_used = 8;
    const int n = int(flat.size()) / n_used;
    std::vector<int32_t> ids(flat.size());
    std::vector<float> wts(flat.size(), 1.0f / float(n_used));
    uint64_t st = seed;
    for (int t = 0; t < n; ++t) {
        float wsum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            ids[size_t(t) * size_t(n_used) + size_t(k)] = flat[size_t(k) * size_t(n) + size_t(t)];
            const float w = 0.10f + 0.25f * float((splitmix64(st) >> 40) & 0xFFFFULL) / 65535.0f;
            wts[size_t(t) * size_t(n_used) + size_t(k)] = w;
            wsum += w;
        }
        for (int k = 0; k < n_used; ++k) wts[size_t(t) * size_t(n_used) + size_t(k)] /= wsum;
    }
    return run_parity_case_routing(s, pool, n, n_used, ids, wts, 0.0f, true, false, seed + 99ULL,
                                   "Q4K+Q6K exact_buckets(1..256)");
}

// Deterministic routing hitting EVERY SLC-tiled M_CAP=128 / TM=32/64/96/128 boundary & 4-bucket sort in ONE dispatch:
// n=256 (ec=1, n_slots=1): m_rows = {1, 7, 16, 31, 32, 33, 48, 63, 64, 65, 80, 96, 97, 127, 128, 129, 193, 256} + empty + (-1).
// n=512 (ec=1, n_slots=2) / n=2048 (ec=7, n_slots=2, 256%7=4): adds m_rows=300 + multi-expert chunk descending sort.
int run_exact_boundary_slc_case(g::Stream s, const ExpertPool& pool, int n, uint64_t seed, const char* tag) {
    std::vector<int> counts = {1, 7, 16, 31, 32, 33, 48, 63, 64, 65, 80, 96, 97, 127, 128, 129, 193, 256};
    if (n >= 512) counts.push_back(300);
    constexpr int n_used = 8;
    const size_t total_ent = size_t(n) * size_t(n_used);
    std::vector<int32_t> flat;
    flat.reserve(total_ent);
    int eid = 3;  // leave experts 0..2 strictly empty (chunk 0 partial/all-empty test)
    for (int c : counts) {
        for (int i = 0; i < c; ++i) flat.push_back(eid);
        // Place adjacent counts closely when n>=2048 (ec=7) so a single chunk exercises all 4 descending sort buckets.
        eid = (eid + ((n >= 2048) ? 2 : 7)) % pool.n_exp;
        if (eid < 3) eid += 3;
    }
    // Leave at least one full SLC chunk strictly empty (experts 240..254) and put an active expert at 255 (tail chunk!).
    for (int i = 0; i < std::min(73, int(total_ent - flat.size())); ++i) flat.push_back(pool.n_exp - 1);
    int fill_e = 180;
    while (flat.size() + 3 < total_ent) {
        const int take = std::min(110, int(total_ent - 3 - flat.size()));
        for (int i = 0; i < take; ++i) flat.push_back(fill_e);
        ++fill_e;
        if (fill_e >= 238) fill_e = 120;
    }
    while (flat.size() < total_ent) flat.push_back(-1);

    std::vector<int32_t> ids(total_ent);
    std::vector<float> wts(total_ent, 1.0f / float(n_used));
    uint64_t st = seed;
    for (int t = 0; t < n; ++t) {
        float wsum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            ids[size_t(t) * size_t(n_used) + size_t(k)] = flat[size_t(k) * size_t(n) + size_t(t)];
            const float w = 0.10f + 0.25f * float((splitmix64(st) >> 40) & 0xFFFFULL) / 65535.0f;
            wts[size_t(t) * size_t(n_used) + size_t(k)] = w;
            wsum += w;
        }
        for (int k = 0; k < n_used; ++k) wts[size_t(t) * size_t(n_used) + size_t(k)] /= wsum;
    }
    return run_parity_case_routing(s, pool, n, n_used, ids, wts, 0.0f, true, false, seed + 199ULL,
                                   tag, /*unchunked=*/true);
}

int test_tail_fallback_zero_growth(g::Stream s) {
    int bad = 0;
    ExpertPool pool;
    pool.init(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*distinct=*/8, 75001ULL);
    md::set_moe_mpp_a10_i8_min_n_for_test(-1);  // enforce default min_n=2560
    p::metal_moe_mpp_a10_release_scratch(s);

    // 1. Allocate mode=3 slab via n=4096 (unchunked=true, 4096 >= 2560 -> SLC i8 e_chunk=12, n_slots=2 -> ~208.76 MiB).
    {
        const int n = 4096;
        auto xn = rand_vec(size_t(n) * size_t(pool.n_embd), 0.5f, 75100ULL);
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(n, pool.n_exp, 8, 75200ULL, ids, wts, false);
        Buffer d_xn(xn), d_ids(ids.size() * 4ULL), d_wts(wts), d_fo(size_t(n) * size_t(pool.n_embd) * 4ULL);
        d_ids.put(ids.data(), ids.size() * 4ULL);
        const bool ok = md::moe_mpp_a10_run_mode(
            3, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
            pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
            n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
            nullptr, false, /*unchunked=*/true, false);
        ck(g::stream_synchronize(s));
        if (!ok) { std::printf("FAIL tail_fallback: n=4096 run failed\n"); return 1; }
    }
    const size_t slab_4096 = md::moe_mpp_a10_scratch_allocated_bytes();
    if (slab_4096 == 0 || slab_4096 >= (size_t(230) << 20)) {
        std::printf("FAIL tail_fallback: expected mode=3 SLC slab (~208.76 MiB), got %zu B\n", slab_4096);
        ++bad;
    }

    // 2. Under default min_n=2560: n=320 (conc suffix), n=2048, n=270, n=16 MUST auto-fallback to mode=2 FP16
    //    (cos >= 0.9999) AND reuse existing n=4096 mode=3 slab with 0 bytes growth & 0 host syncs!
    for (const auto& tc : {std::pair<int, bool>{320, true}, std::pair<int, bool>{2048, true},
                           std::pair<int, bool>{270, false}, std::pair<int, bool>{16, false}}) {
        const int n = tc.first;
        const bool unchunked = tc.second;
        auto xn = rand_vec(size_t(n) * size_t(pool.n_embd), 0.65f, 75300ULL + uint64_t(n));
        auto fo_init = rand_vec(size_t(n) * size_t(pool.n_embd), 0.25f, 75400ULL + uint64_t(n));
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(n, pool.n_exp, 8, 75500ULL + uint64_t(n), ids, wts, true);
        Buffer d_xn(xn), d_ids(ids.size() * 4ULL), d_wts(wts), d_fo(fo_init);
        d_ids.put(ids.data(), ids.size() * 4ULL);

        const uint64_t syncs_before = g::metal::stats().host_syncs;
        const bool ok = md::moe_mpp_a10_run_mode(
            3, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
            pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
            n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
            nullptr, true, unchunked, false);
        const uint64_t syncs_after = g::metal::stats().host_syncs;
        const size_t slab_after = md::moe_mpp_a10_scratch_allocated_bytes();
        ck(g::stream_synchronize(s));

        std::vector<int> sample_toks = {0, n / 2, n - 1};
        if (n == 270) sample_toks.push_back(256);  // first token of the m=14 fallback tail chunk
        auto ref = pool.cpu_ref_tokens(xn, ids, wts, fo_init, 8, 0.0f, true, sample_toks);
        auto full_got = d_fo.read(size_t(n) * size_t(pool.n_embd));
        std::vector<float> got(sample_toks.size() * size_t(pool.n_embd));
        for (size_t ti = 0; ti < sample_toks.size(); ++ti) {
            std::memcpy(got.data() + ti * size_t(pool.n_embd),
                        full_got.data() + size_t(sample_toks[ti]) * size_t(pool.n_embd),
                        size_t(pool.n_embd) * sizeof(float));
        }
        const AccMetrics acc = measure_accuracy(got, ref);
        const double min_c = 0.9999;  // all < min_n=2560 must auto-fallback to FP16 mode=2
        const bool pass = ok && (slab_after == slab_4096) && (syncs_after == syncs_before) &&
                          (acc.non_finite == 0) && (acc.cos >= min_c);
        std::printf("%s tail_fallback(min_n=2560, n=4096 -> n=%d, unc=%d): slab=%zu==%zu (0 growth), syncs=%llu->%llu, cos=%.6f rel_l2=%.5f\n",
                    pass ? "PASS" : "FAIL", n, int(unchunked), slab_after, slab_4096,
                    (unsigned long long) syncs_before, (unsigned long long) syncs_after, acc.cos, acc.rel_l2);
        if (!pass) ++bad;
    }

    // 3. Verify metal_moe_mpp_a10_release_scratch(s) under mode=3 and mode=4 ALSO releases DqStore (0 B resident),
    //    and under default mode=2 (with opt-in release triggers OFF) leaves DqStore untouched.
    {
        md::set_prefill_a10_for_test(1, -1, /*force_non_a10=*/true);
        md::set_dense_i8_splitk_small_n_for_test(0);
        p::metal_gr_prefill_i8_set_override(0);

        for (int rel_m : {3, 4}) {
            p::metal_moe_mpp_a10_set_override(rel_m);
            const bool mode_ok = (p::metal_moe_mpp_a10_mode() == rel_m);
            void* dq_p = md::dq_store_ensure(size_t(2) << 20, s);
            const size_t dq_before = md::dq_store_cap_bytes();
            p::metal_moe_mpp_a10_release_scratch(s);
            const size_t scratch_after = md::moe_mpp_a10_scratch_allocated_bytes();
            const size_t dq_after = md::dq_store_cap_bytes();
            const size_t dq_ret = md::dq_store_retired_bytes();
            const bool pass_m = mode_ok && dq_p != nullptr && dq_before > 0 &&
                                scratch_after == 0 && dq_after == 0 && dq_ret == 0;
            std::printf("%s release_scratch(mode=%d): scratch=%zu, dq_store=%zu->%zu (retired=%zu)\n",
                        pass_m ? "PASS" : "FAIL", rel_m, scratch_after, dq_before, dq_after, dq_ret);
            if (!pass_m) ++bad;
        }

        p::metal_moe_mpp_a10_set_override(2);
        void* dq_p2 = md::dq_store_ensure(size_t(2) << 20, s);
        const size_t dq_before_m2 = md::dq_store_cap_bytes();
        p::metal_moe_mpp_a10_release_scratch(s);
        const size_t dq_after_m2 = md::dq_store_cap_bytes();
        const bool pass_m2 = (p::metal_moe_mpp_a10_mode() == 2) && dq_p2 != nullptr &&
                             dq_before_m2 > 0 && dq_after_m2 == dq_before_m2;
        std::printf("%s release_scratch(mode=2 default-OFF): dq_store preserved=%zu->%zu\n",
                    pass_m2 ? "PASS" : "FAIL", dq_before_m2, dq_after_m2);
        if (!pass_m2) ++bad;

        // Clean up DqStore before restoring defaults.
        p::metal_moe_mpp_a10_set_override(3);
        p::metal_moe_mpp_a10_release_scratch(s);
        p::metal_moe_mpp_a10_set_override(-1);
        p::metal_gr_prefill_i8_set_override(-1);
        md::set_dense_i8_splitk_small_n_for_test(-1);
        md::set_prefill_a10_for_test(-1);
    }

    // 4. Repeat tail fallback zero-growth + zero-sync lifecycle check for mode=4 (min_n=2560).
    {
        md::set_moe_mpp_a10_i8_min_n_for_test(-1);
        p::metal_moe_mpp_a10_release_scratch(s);
        {
            const int n = 4096;
            auto xn = rand_vec(size_t(n) * size_t(pool.n_embd), 0.5f, 76100ULL);
            std::vector<int32_t> ids;
            std::vector<float> wts;
            make_zipf_routing(n, pool.n_exp, 8, 76200ULL, ids, wts, false);
            Buffer d_xn(xn), d_ids(ids.size() * 4ULL), d_wts(wts), d_fo(size_t(n) * size_t(pool.n_embd) * 4ULL);
            d_ids.put(ids.data(), ids.size() * 4ULL);
            const bool ok = md::moe_mpp_a10_run_mode(
                4, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
                n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
                nullptr, false, /*unchunked=*/true, false);
            ck(g::stream_synchronize(s));
            if (!ok) { std::printf("FAIL tail_fallback(mode=4): n=4096 run failed\n"); return 1; }
        }
        const size_t slab4_4096 = md::moe_mpp_a10_scratch_allocated_bytes();
        if (slab4_4096 == 0 || slab4_4096 > slab_4096) {
            std::printf("FAIL tail_fallback(mode=4): expected slab <= mode=3 (%zu B), got %zu B\n",
                        slab_4096, slab4_4096);
            ++bad;
        }
        for (const auto& tc : {std::pair<int, bool>{320, true}, std::pair<int, bool>{2048, true},
                               std::pair<int, bool>{270, false}, std::pair<int, bool>{16, false}}) {
            const int n = tc.first;
            const bool unchunked = tc.second;
            auto xn = rand_vec(size_t(n) * size_t(pool.n_embd), 0.65f, 76300ULL + uint64_t(n));
            auto fo_init = rand_vec(size_t(n) * size_t(pool.n_embd), 0.25f, 76400ULL + uint64_t(n));
            std::vector<int32_t> ids;
            std::vector<float> wts;
            make_zipf_routing(n, pool.n_exp, 8, 76500ULL + uint64_t(n), ids, wts, true);
            Buffer d_xn(xn), d_ids(ids.size() * 4ULL), d_wts(wts), d_fo(fo_init);
            d_ids.put(ids.data(), ids.size() * 4ULL);

            const uint64_t syncs_before = g::metal::stats().host_syncs;
            const bool ok = md::moe_mpp_a10_run_mode(
                4, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
                n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
                nullptr, true, unchunked, false);
            const uint64_t syncs_after = g::metal::stats().host_syncs;
            const size_t slab_after = md::moe_mpp_a10_scratch_allocated_bytes();
            ck(g::stream_synchronize(s));

            std::vector<int> sample_toks = {0, n / 2, n - 1};
            if (n == 270) sample_toks.push_back(256);
            auto ref = pool.cpu_ref_tokens(xn, ids, wts, fo_init, 8, 0.0f, true, sample_toks);
            auto full_got = d_fo.read(size_t(n) * size_t(pool.n_embd));
            std::vector<float> got(sample_toks.size() * size_t(pool.n_embd));
            for (size_t ti = 0; ti < sample_toks.size(); ++ti) {
                std::memcpy(got.data() + ti * size_t(pool.n_embd),
                            full_got.data() + size_t(sample_toks[ti]) * size_t(pool.n_embd),
                            size_t(pool.n_embd) * sizeof(float));
            }
            const AccMetrics acc = measure_accuracy(got, ref);
            const bool pass = ok && (slab_after == slab4_4096) && (syncs_after == syncs_before) &&
                              (acc.non_finite == 0) && (acc.cos >= 0.9999);
            std::printf("%s tail_fallback_m4(min_n=2560, n=4096 -> n=%d, unc=%d): slab=%zu==%zu (0 growth), syncs=%llu->%llu, cos=%.6f rel_l2=%.5f\n",
                        pass ? "PASS" : "FAIL", n, int(unchunked), slab_after, slab4_4096,
                        (unsigned long long) syncs_before, (unsigned long long) syncs_after, acc.cos, acc.rel_l2);
            if (!pass) ++bad;
        }
        p::metal_moe_mpp_a10_release_scratch(s);
    }
    return bad;
}

int test_mode4_edge_cases(g::Stream s) {
    int bad = 0;
    auto build_skewed_routing = [](int n, int n_exp, int n_used, int hot_rows, uint64_t seed,
                                   std::vector<int32_t>& ids, std::vector<float>& wts) {
        const size_t total_ent = size_t(n) * size_t(n_used);
        std::vector<int32_t> flat;
        flat.reserve(total_ent);
        // Expert 0 strictly empty; experts 1..12 cover all 3 m_rows branches (<=16, 17..32, 33..64) + multi-tile splits.
        const int exact_counts[] = {1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 81, 97};
        for (int i = 0; i < 12; ++i) {
            const int eid = i + 1;
            for (int r = 0; r < exact_counts[i] && flat.size() < total_ent; ++r) flat.push_back(eid);
        }
        // Extreme skew on expert 13: > 64 rows and enough tiles to wrap persistent grid_y!
        for (int r = 0; r < hot_rows && flat.size() + 80 < total_ent; ++r) flat.push_back(13);
        // Leave experts 32..63 strictly empty (full empty chunk when e_chunk <= 32!).
        // Tail expert (n_exp - 1) in non-multiple-of-32 tail chunk gets 77 rows (64 + 13).
        for (int r = 0; r < 77 && flat.size() + 3 < total_ent; ++r) flat.push_back(n_exp - 1);
        int fill_e = 64;
        while (flat.size() + 3 < total_ent) {
            const int take = std::min(53, int(total_ent - 3 - flat.size()));
            for (int r = 0; r < take; ++r) flat.push_back(fill_e);
            ++fill_e;
            if (fill_e >= n_exp - 1) fill_e = 64;
        }
        while (flat.size() < total_ent) flat.push_back(-1);

        ids.resize(total_ent);
        wts.assign(total_ent, 1.0f / float(n_used));
        uint64_t st = seed;
        for (int t = 0; t < n; ++t) {
            float wsum = 0.0f;
            for (int k = 0; k < n_used; ++k) {
                ids[size_t(t) * size_t(n_used) + size_t(k)] = flat[size_t(k) * size_t(n) + size_t(t)];
                const float w = 0.10f + 0.25f * float((splitmix64(st) >> 40) & 0xFFFFULL) / 65535.0f;
                wts[size_t(t) * size_t(n_used) + size_t(k)] = w;
                wsum += w;
            }
            for (int k = 0; k < n_used; ++k) wts[size_t(t) * size_t(n_used) + size_t(k)] /= wsum;
        }
    };

    // A. Extreme skew + non-multiple e_chunk (n_exp=99, not divisible by 32 or 5) + all 3 m_rows branches + empty chunk.
    md::set_moe_mpp_a10_i8_min_n_for_test(1);
    {
        ExpertPool pool_99;
        pool_99.init(kT_Q4_K, kT_Q6_K, /*ne=*/99, 2048, 512, /*distinct=*/12, 81001ULL);
        std::vector<int32_t> ids;
        std::vector<float> wts;
        build_skewed_routing(512, 99, 8, /*hot_rows=*/2400, 81010ULL, ids, wts);
        bad += run_parity_case_routing(s, pool_99, 512, 8, ids, wts, 0.0f, true, false, 81020ULL,
                                       "mode4_skew Q4K+Q6K ne=99 n=512", /*unchunked=*/true);

        // Default min_n=2560 with n=3328 -> e_chunk=32, 99 = 3*32 + 3 tail chunk, hot_rows=13000 (204 tiles > grid_y).
        md::set_moe_mpp_a10_i8_min_n_for_test(-1);
        build_skewed_routing(3328, 99, 8, /*hot_rows=*/13000, 81030ULL, ids, wts);
        bad += run_parity_case_routing(s, pool_99, 3328, 8, ids, wts, 3.5f, false, true, 81040ULL,
                                       "mode4_skew Q4K+Q6K ne=99 n=3328(ec=32,tail=3,h16,clamp)", /*unchunked=*/true);
        md::set_moe_mpp_a10_i8_min_n_for_test(1);
    }

    // B. Q5_K+Q5_K with xn_h_pre, clamp_limit=3.5, add_to_out=false (exercises both q5_K_v4 DQ kernels + swiglu_v4).
    {
        ExpertPool pool_55;
        pool_55.init(kT_Q5_K, kT_Q5_K, /*ne=*/99, 2048, 512, /*distinct=*/8, 82001ULL);
        std::vector<int32_t> ids;
        std::vector<float> wts;
        build_skewed_routing(512, 99, 8, /*hot_rows=*/1500, 82010ULL, ids, wts);
        bad += run_parity_case_routing(s, pool_55, 512, 8, ids, wts, 3.5f, false, true, 82020ULL,
                                       "mode4_skew Q5K+Q5K ne=99 n=512(h16,clamp,add=0)", /*unchunked=*/true);
    }

    // C. Generic K != 512/2048 shapes:
    //    1) (n_embd=512, n_ff=256): verifies (2*n_ff >= n_embd) graceful FP16 fallback.
    //    2) (n_embd=1024, n_ff=256, ne=37): executes real mode=4 SLC4 using poly_a10_moe_gemm_i8_slc4_dyn
    //       for BOTH GU (K=1024) and Down (K=256), generic n_sb!=8/n_sb!=2 v4 DQ paths, and generic swiglu_v4.
    {
        ExpertPool pool_512_256;
        pool_512_256.init(kT_Q5_K, kT_Q6_K, /*ne=*/37, /*embd=*/512, /*ff=*/256, /*distinct=*/8, 83001ULL);
        bad += run_parity_case(s, pool_512_256, 256, 8, 3.5f, true, false, true, 83010ULL,
                               "generic_K(512,256) Q5K+Q6K ne=37 n=256", /*unchunked=*/true);

        ExpertPool pool_1024_256_q6;
        pool_1024_256_q6.init(kT_Q5_K, kT_Q6_K, /*ne=*/37, /*embd=*/1024, /*ff=*/256, /*distinct=*/8, 83101ULL);
        bad += run_parity_case(s, pool_1024_256_q6, 256, 8, 0.0f, true, false, true, 83110ULL,
                               "generic_K(1024,256) slc4_dyn Q5K+Q6K ne=37 f32", /*unchunked=*/true);
        bad += run_parity_case(s, pool_1024_256_q6, 256, 8, 3.5f, false, true, false, 83120ULL,
                               "generic_K(1024,256) slc4_dyn Q5K+Q6K ne=37 h16+clamp+add0", /*unchunked=*/true);

        ExpertPool pool_1024_256_q5;
        pool_1024_256_q5.init(kT_Q4_K, kT_Q5_K, /*ne=*/37, /*embd=*/1024, /*ff=*/256, /*distinct=*/8, 83201ULL);
        bad += run_parity_case(s, pool_1024_256_q5, 256, 8, 0.0f, true, false, false, 83210ULL,
                               "generic_K(1024,256) slc4_dyn Q4K+Q5K ne=37 f32", /*unchunked=*/true);
    }

    md::set_moe_mpp_a10_i8_min_n_for_test(-1);
    p::metal_moe_mpp_a10_release_scratch(s);
    return bad;
}

int test_scratch_savings_mode3_vs_mode2(g::Stream s) {
    int bad = 0;
    ExpertPool pool;
    pool.init(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*distinct=*/4, 70001ULL);
    for (const auto& cfg : {std::pair<int, bool>{256, false}, std::pair<int, bool>{4096, true}}) {
        const int n = cfg.first;
        const bool unchunked = cfg.second;
        // n=4096 tests default min_n=2560; n=256 lowers min_n to 1 to verify single-slot SLC slab savings.
        md::set_moe_mpp_a10_i8_min_n_for_test(n < 2560 ? 1 : -1);
        auto xn = rand_vec(size_t(n) * size_t(pool.n_embd), 0.5f, 70100ULL + uint64_t(n));
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(n, pool.n_exp, 8, 70200ULL + uint64_t(n), ids, wts, false);
        Buffer d_xn(xn), d_ids(ids.size() * 4ULL), d_wts(wts), d_fo(size_t(n) * size_t(pool.n_embd) * 4ULL);
        d_ids.put(ids.data(), ids.size() * 4ULL);

        p::metal_moe_mpp_a10_release_scratch(s);
        const bool ok2 = md::moe_mpp_a10_run_mode(
            2, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
            pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
            n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
            nullptr, false, unchunked, false);
        ck(g::stream_synchronize(s));
        const size_t b2 = md::moe_mpp_a10_scratch_allocated_bytes();

        p::metal_moe_mpp_a10_release_scratch(s);
        const bool ok3 = md::moe_mpp_a10_run_mode(
            3, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
            pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
            n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
            nullptr, false, unchunked, false);
        ck(g::stream_synchronize(s));
        const size_t b3 = md::moe_mpp_a10_scratch_allocated_bytes();

        p::metal_moe_mpp_a10_release_scratch(s);
        const bool ok4 = md::moe_mpp_a10_run_mode(
            4, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
            pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
            n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
            nullptr, false, unchunked, false);
        ck(g::stream_synchronize(s));
        const size_t b4 = md::moe_mpp_a10_scratch_allocated_bytes();

        p::metal_moe_mpp_a10_release_scratch(s);
        md::set_moe_mpp_a10_i8_min_n_for_test(-1);

        const bool ok = ok2 && ok3 && ok4 && (b3 > 0) && (b4 > 0) && (b4 <= b3) && (b3 < b2);
        std::printf("%s scratch_vram(n=%d, unchunked=%d): mode2=%.2f MiB (%zu B) vs mode3=%.2f MiB (%zu B) vs mode4=%.2f MiB (%zu B), m4-m3=%+.1f KiB\n",
                    ok ? "PASS" : "FAIL", n, int(unchunked),
                    double(b2) / (1024.0 * 1024.0), b2,
                    double(b3) / (1024.0 * 1024.0), b3,
                    double(b4) / (1024.0 * 1024.0), b4,
                    (double(b4) - double(b3)) / 1024.0);
        if (!ok) ++bad;
    }
    return bad;
}

// Legacy moe_mpp_tg dispatcher for same-hardware M4/M5 A/B benchmarking without editing moe_mpp.cpp/.metal.
struct LegacyMoeBench {
    std::string src;
    void* scratch = nullptr;
    size_t scratch_bytes = 0;

    ~LegacyMoeBench() {
        if (scratch) {
            g::device_synchronize();
            g::free_device(scratch);
        }
    }

    static size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }

    void init_source() {
        if (!src.empty()) return;
        const std::string p_a10 = __FILE__;
        const size_t pos = p_a10.rfind("/poly_tests/");
        const std::string metal_root = (pos != std::string::npos) ? p_a10.substr(0, pos) : ".";
        const size_t pos_e = metal_root.rfind("/metal");
        const std::string eng_root = (pos_e != std::string::npos) ? metal_root.substr(0, pos_e) : "..";
        src = "#include <metal_stdlib>\nusing namespace metal;\n#define GGML_COMMON_DECL_METAL\n#define GGML_COMMON_IMPL_METAL\n" +
              md::read_source((eng_root + "/include/strata/quant/strata-quant-common.h").c_str()) +
              md::read_source((metal_root + "/src/poly/dequant.metal").c_str()) +
              md::read_source((metal_root + "/src/poly/moe_mpp.metal").c_str());
    }

    void run_chunk(const void* const* table, int gu_type, int d_type,
                   size_t up_off, size_t down_off, int n_expert, int n_used,
                   int n_embd, int n_ff, int n, float clamp_limit,
                   const float* xn, const int32_t* ids, const float* d_wts, float* fo, void* stream) {
        init_source();
        const uint32_t n_ent = uint32_t(n * n_used);
        const uint32_t ms = 4u;
        const uint32_t block_th = 256u;
        const uint32_t n_blocks = (n_ent + block_th - 1u) / block_th;
        const uint32_t act_exp_max = std::min<uint32_t>(uint32_t(n_expert), n_ent);
        const uint32_t max_rows = ((n_ent + 15u * act_exp_max + 15u) / 16u) * 16u;
        const uint32_t max_tiles = act_exp_max + n_ent / (16u * ms) + 1u;

        const size_t bcnt_b = align256(size_t(n_blocks) * size_t(n_expert) * 4ULL);
        const size_t boff_b = bcnt_b;
        const size_t eoff_b = align256(size_t(n_expert) * 4ULL);
        const size_t tiles_b = align256(size_t(max_tiles) * 8ULL);
        const size_t meta_b = 256ULL;
        const size_t stok_b = align256(size_t(max_rows) * 4ULL);
        const size_t sent_b = stok_b;
        const size_t pos_b = align256(size_t(n_ent) * 4ULL);
        const size_t xs_b = align256(size_t(max_rows) * size_t(n_embd) * 2ULL);
        const size_t hs_b = align256(size_t(max_rows) * size_t(n_ff) * 2ULL);
        const size_t ye_b = align256(size_t(max_rows) * size_t(n_embd) * 4ULL);
        const size_t total_b = bcnt_b + boff_b + eoff_b + tiles_b + meta_b + stok_b + sent_b + pos_b + xs_b + hs_b + ye_b;
        if (total_b > scratch_bytes) {
            if (scratch) { g::device_synchronize(); g::free_device(scratch); }
            ck(g::malloc_device_raw(&scratch, total_b));
            scratch_bytes = total_b;
        }
        uint8_t* base = static_cast<uint8_t*>(scratch);
        size_t off = 0;
        auto take = [&](size_t sz) -> void* { void* ptr = base + off; off += sz; return ptr; };
        void* bcnt = take(bcnt_b); void* boff = take(boff_b); void* eoff = take(eoff_b);
        void* tiles = take(tiles_b); void* meta = take(meta_b); void* srt_tok = take(stok_b);
        void* srt_ent = take(sent_b); void* pos = take(pos_b); void* xs = take(xs_b);
        void* hs = take(hs_b); void* ye = take(ye_b);

        struct PlanA { const void* p[11]{}; uint32_t n_ent, topk, n_expert, ms, n_blocks, block_th, n_embd, max_rows; } pa{};
        pa.p[0]=ids; pa.p[1]=bcnt; pa.p[2]=boff; pa.p[3]=eoff; pa.p[4]=tiles; pa.p[5]=meta;
        pa.p[6]=srt_tok; pa.p[7]=srt_ent; pa.p[8]=xn; pa.p[9]=xs; pa.p[10]=pos;
        pa.n_ent=n_ent; pa.topk=uint32_t(n_used); pa.n_expert=uint32_t(n_expert); pa.ms=ms;
        pa.n_blocks=n_blocks; pa.block_th=block_th; pa.n_embd=uint32_t(n_embd); pa.max_rows=max_rows;

        const size_t ids_b = size_t(n_ent) * 4ULL, xn_b = size_t(n) * size_t(n_embd) * 4ULL;
        const char* lib = "poly_moe_mpp_bench";
        {
            const void* r[2] = {ids, bcnt}; const g::metal::Access m[2] = {g::metal::Access::R, g::metal::Access::W};
            const size_t sz[2] = {ids_b, bcnt_b};
            md::dispatch(lib, src, "poly_moe_plan_hist", pa, stream, {n_blocks, 1, 1}, block_th, {r, 2, true, nullptr, m, sz});
        }
        {
            const uint32_t scan_th = std::min<uint32_t>(1024u, std::max<uint32_t>(32u, ((uint32_t(n_expert) + 31u) / 32u) * 32u));
            const void* r[5] = {bcnt, boff, eoff, tiles, meta};
            const g::metal::Access m[5] = {g::metal::Access::R, g::metal::Access::W, g::metal::Access::W, g::metal::Access::W, g::metal::Access::W};
            const size_t sz[5] = {bcnt_b, boff_b, eoff_b, tiles_b, meta_b};
            md::dispatch(lib, src, "poly_moe_plan_scan", pa, stream, {1, 1, 1}, scan_th, {r, 5, true, nullptr, m, sz});
        }
        {
            const void* r[3] = {meta, srt_tok, srt_ent};
            const g::metal::Access m[3] = {g::metal::Access::R, g::metal::Access::W, g::metal::Access::W};
            const size_t sz[3] = {meta_b, stok_b, sent_b};
            md::dispatch(lib, src, "poly_moe_clear_tok", pa, stream, {(max_rows + 255u) / 256u, 1, 1}, 256u, {r, 3, true, nullptr, m, sz});
        }
        {
            const void* r[6] = {ids, boff, eoff, srt_tok, srt_ent, pos};
            const g::metal::Access m[6] = {g::metal::Access::R, g::metal::Access::R, g::metal::Access::R, g::metal::Access::W, g::metal::Access::W, g::metal::Access::W};
            const size_t sz[6] = {ids_b, boff_b, eoff_b, stok_b, sent_b, pos_b};
            md::dispatch(lib, src, "poly_moe_plan_place", pa, stream, {n_blocks, 1, 1}, block_th, {r, 6, true, nullptr, m, sz});
        }
        {
            const void* r[4] = {meta, srt_tok, xn, xs};
            const g::metal::Access m[4] = {g::metal::Access::R, g::metal::Access::R, g::metal::Access::R, g::metal::Access::W};
            const size_t sz[4] = {meta_b, stok_b, xn_b, xs_b};
            md::dispatch(lib, src, "poly_moe_gather_f16", pa, stream, {max_rows, 1, 1}, 256u, {r, 4, true, nullptr, m, sz});
        }
        struct MppA { const void* p[6]{}; uint64_t up_off, down_off; uint32_t gu_row, d_row, n_embd, n_ff; float clamp_limit; uint32_t pad; } ma{};
        ma.p[0]=table; ma.p[1]=xs; ma.p[2]=hs; ma.p[3]=tiles; ma.p[4]=meta; ma.p[5]=srt_ent;
        ma.up_off=up_off; ma.down_off=down_off;
        ma.gu_row=uint32_t(q::row_bytes(gu_type, n_embd)); ma.d_row=uint32_t(q::row_bytes(d_type, n_ff));
        ma.n_embd=uint32_t(n_embd); ma.n_ff=uint32_t(n_ff); ma.clamp_limit=clamp_limit;
        {
            const g::metal::Access m[5] = {g::metal::Access::R, g::metal::Access::R, g::metal::Access::W, g::metal::Access::R, g::metal::Access::R};
            const size_t sz[5] = {size_t(n_expert)*sizeof(void*), xs_b, hs_b, tiles_b, meta_b};
            const std::string kn = std::string("poly_moe_gu_tg_") + type_name(gu_type) + "_64_32_64_4";
            md::dispatch(lib, src, kn.c_str(), ma, stream, {uint32_t(n_ff / 32), max_tiles, 1}, 128u, {ma.p, 5, true, table, m, sz, true});
        }
        {
            ma.p[1]=hs; ma.p[2]=ye; ma.p[5]=nullptr;
            const g::metal::Access m[5] = {g::metal::Access::R, g::metal::Access::R, g::metal::Access::W, g::metal::Access::R, g::metal::Access::R};
            const size_t sz[5] = {size_t(n_expert)*sizeof(void*), hs_b, ye_b, tiles_b, meta_b};
            const std::string kn = std::string("poly_moe_down_tg_ye_") + type_name(d_type) + "_64_64_64_4";
            md::dispatch(lib, src, kn.c_str(), ma, stream, {uint32_t(n_embd / 64), max_tiles, 1}, 128u, {ma.p, 5, true, table, m, sz, true});
        }
        {
            struct CombA { const void* p[4]{}; uint32_t n_tok, n_embd, topk, pad; } ca{};
            ca.p[0]=ye; ca.p[1]=pos; ca.p[2]=d_wts; ca.p[3]=fo;
            ca.n_tok=uint32_t(n); ca.n_embd=uint32_t(n_embd); ca.topk=uint32_t(n_used);
            const g::metal::Access m[4] = {g::metal::Access::R, g::metal::Access::R, g::metal::Access::R, g::metal::Access::RW};
            const size_t sz[4] = {ye_b, pos_b, size_t(n_ent)*4ULL, size_t(n)*size_t(n_embd)*4ULL};
            const uint32_t gx = uint32_t((uint64_t(n) * uint64_t(n_embd) + 255ULL) / 256ULL);
            md::dispatch(lib, src, "poly_moe_combine", ca, stream, {gx, 1, 1}, 256u, {ca.p, 4, true, nullptr, m, sz});
        }
    }

    void run(const void* const* table, int gu_type, int d_type,
             size_t up_off, size_t down_off, int n_expert, int n_used,
             int n_embd, int n_ff, int n, float clamp_limit,
             const float* xn, const int32_t* ids, const float* d_wts, float* fo, void* stream,
             bool unchunked) {
        const int max_n = unchunked ? std::max(1, 65536 / n_used) : 256;
        for (int off = 0; off < n; off += max_n) {
            const int m = std::min(max_n, n - off);
            run_chunk(table, gu_type, d_type, up_off, down_off, n_expert, n_used, n_embd, n_ff, m, clamp_limit,
                      xn + size_t(off) * size_t(n_embd), ids + size_t(off) * size_t(n_used),
                      d_wts + size_t(off) * size_t(n_used), fo + size_t(off) * size_t(n_embd), stream);
        }
    }
};

void run_bench(g::Stream s) {
    constexpr int n_embd = 2048, n_ff = 512, n_exp = 256, n_used = 8;
    ExpertPool pool;
    pool.init(kT_Q4_K, kT_Q6_K, n_exp, n_embd, n_ff, /*distinct=*/32, 20261217ULL);

    LegacyMoeBench legacy;
    struct BenchCase { int n; bool unchunked; const char* label; };
    const BenchCase cases[] = {
        {2048, true,  "Unchunked (n=2048 single call)"},
        {2048, false, "Chunked (n=2048, max_n=256 small-mem Mac shape)"},
        {4096, true,  "Unchunked (n=4096 single call, large-RAM Apple10 shape)"},
    };
    for (const auto& bc : cases) {
        const int n = bc.n;
        const bool unchunked = bc.unchunked;
        std::printf("\n=== Apple10 MoE Prefill Benchmark (n=%d, embd=%d, ff=%d, exp=%d, used=%d, %s) ===\n",
                    n, n_embd, n_ff, n_exp, n_used, bc.label);
        auto xn = rand_vec(size_t(n) * size_t(n_embd), 0.75f, 9001ULL + uint64_t(n));
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(n, n_exp, n_used, 9002ULL + uint64_t(n), ids, wts, false);

        std::vector<int> hist(size_t(n_exp), 0);
        for (int32_t e : ids) if (e >= 0 && e < n_exp) ++hist[size_t(e)];
        int n_empty = 0, n_gt64 = 0, n_gt128 = 0, n_gt256 = 0, max_g = 0;
        for (int c : hist) {
            if (c == 0) ++n_empty;
            if (c > 64) ++n_gt64;
            if (c > 128) ++n_gt128;
            if (c > 256) ++n_gt256;
            max_g = std::max(max_g, c);
        }
        std::printf("Zipf stats: empty=%d/%d, >64=%d, >128=%d, >256=%d, max_gsize=%d\n",
                    n_empty, n_exp, n_gt64, n_gt128, n_gt256, max_g);

        Buffer d_xn(xn), d_ids(ids.size() * 4ULL), d_wts(wts),
            d_fo_ref(size_t(n) * size_t(n_embd) * 4ULL),
            d_fo_m1(size_t(n) * size_t(n_embd) * 4ULL),
            d_fo_m2(size_t(n) * size_t(n_embd) * 4ULL),
            d_fo_m3(size_t(n) * size_t(n_embd) * 4ULL),
            d_fo_m4(size_t(n) * size_t(n_embd) * 4ULL);
        d_ids.put(ids.data(), ids.size() * 4ULL);

        if (unchunked) g::metal::prof_reset();
        auto time_fn = [&](auto&& fn, Buffer& out_buf) -> double {
            ck(g::memset_async(out_buf.ptr, 0, size_t(n) * size_t(n_embd) * 4ULL, s));
            fn();
            ck(g::stream_synchronize(s));
            constexpr int kIters = 5;
            std::vector<double> ms_v;
            ms_v.reserve(kIters);
            for (int it = 0; it < kIters; ++it) {
                ck(g::memset_async(out_buf.ptr, 0, size_t(n) * size_t(n_embd) * 4ULL, s));
                ck(g::stream_synchronize(s));
                auto t0 = std::chrono::steady_clock::now();
                fn();
                ck(g::stream_synchronize(s));
                auto t1 = std::chrono::steady_clock::now();
                ms_v.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(ms_v.begin(), ms_v.end());
            return ms_v[kIters / 2];
        };

        const double ms_leg = time_fn([&] {
            legacy.run(pool.d_table->as<const void*>(), kT_Q4_K, kT_Q6_K,
                       pool.up_off, pool.down_off, n_exp, n_used, n_embd, n_ff, n, 0.0f,
                       d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo_ref.as(), s, unchunked);
        }, d_fo_ref);

        const double ms_m1 = time_fn([&] {
            md::moe_mpp_a10_run_mode(1, pool.d_table->as<const void*>(), kT_Q4_K, kT_Q6_K,
                                     pool.up_off, pool.down_off, n_exp, n_used, n_embd, n_ff, n, 0.0f,
                                     d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo_m1.as(), s,
                                     nullptr, true, unchunked, false);
        }, d_fo_m1);

        const double ms_m2 = time_fn([&] {
            md::moe_mpp_a10_run_mode(2, pool.d_table->as<const void*>(), kT_Q4_K, kT_Q6_K,
                                     pool.up_off, pool.down_off, n_exp, n_used, n_embd, n_ff, n, 0.0f,
                                     d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo_m2.as(), s,
                                     nullptr, true, unchunked, false);
        }, d_fo_m2);

        const double ms_m3 = time_fn([&] {
            md::moe_mpp_a10_run_mode(3, pool.d_table->as<const void*>(), kT_Q4_K, kT_Q6_K,
                                     pool.up_off, pool.down_off, n_exp, n_used, n_embd, n_ff, n, 0.0f,
                                     d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo_m3.as(), s,
                                     nullptr, true, unchunked, false);
        }, d_fo_m3);

        const double ms_m4 = time_fn([&] {
            md::moe_mpp_a10_run_mode(4, pool.d_table->as<const void*>(), kT_Q4_K, kT_Q6_K,
                                     pool.up_off, pool.down_off, n_exp, n_used, n_embd, n_ff, n, 0.0f,
                                     d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo_m4.as(), s,
                                     nullptr, true, unchunked, false);
        }, d_fo_m4);

        auto h_ref = d_fo_ref.read(size_t(n) * size_t(n_embd));
        auto h_m1  = d_fo_m1.read(size_t(n) * size_t(n_embd));
        auto h_m2  = d_fo_m2.read(size_t(n) * size_t(n_embd));
        auto h_m3  = d_fo_m3.read(size_t(n) * size_t(n_embd));
        auto h_m4  = d_fo_m4.read(size_t(n) * size_t(n_embd));
        auto acc1  = measure_accuracy(h_m1, h_ref);
        auto acc2  = measure_accuracy(h_m2, h_ref);
        auto acc3  = measure_accuracy(h_m3, h_ref);
        auto acc4  = measure_accuracy(h_m4, h_ref);
        std::printf("  legacy moe_mpp_tg        : %7.3f ms (1.00x)\n", ms_leg);
        std::printf("  mode=1 8xSG tg x tg      : %7.3f ms (%.2fx vs legacy) | vs legacy: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                    ms_m1, ms_leg / ms_m1, acc1.cos, acc1.rel_l2, acc1.max_abs);
        std::printf("  mode=2 8xSG dev x tg     : %7.3f ms (%.2fx vs legacy, %.2fx vs mode1) | vs legacy: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                    ms_m2, ms_leg / ms_m2, ms_m1 / ms_m2, acc2.cos, acc2.rel_l2, acc2.max_abs);
        std::printf("  mode=3 slc i8 (raw Q6_K) : %7.3f ms (%.2fx vs legacy, %.2fx vs mode2) | vs legacy: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                    ms_m3, ms_leg / ms_m3, ms_m2 / ms_m3, acc3.cos, acc3.rel_l2, acc3.max_abs);
        std::printf("  mode=4 slc4 i8 (raw Q6K) : %7.3f ms (%.2fx vs legacy, %.2fx vs mode3) | vs legacy: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                    ms_m4, ms_leg / ms_m4, ms_m3 / ms_m4, acc4.cos, acc4.rel_l2, acc4.max_abs);
        if (unchunked && g::metal::prof_level() >= 1) {
            g::metal::prof_report(stderr);
            g::metal::prof_reset();
        }
        p::metal_moe_mpp_a10_release_scratch(s);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") do_bench = true;
        if (std::string_view(argv[i]) == "--bench-only") { do_bench = true; bench_only = true; }
    }

    g::metal::set_optimize(true);
    g::Stream s = nullptr;
    ck(g::stream_create(&s));

    int bad = 0;
    if (bench_only) {
        run_bench(s);
        ck(g::stream_destroy(s));
        return 0;
    }
    // 1. Policy & zero-VRAM gates MUST run first before any run() allocates MoeMppA10Scratch.
    bad += test_policy_and_zero_vram(s);
    if (md::mm_backend() != md::MmBackend::Metal4Mpp) {
        std::printf("[SKIP] Metal 4 MPP backend unavailable (mm_backend=%s)\n", md::mm_backend_name());
        ck(g::stream_destroy(s));
        return bad ? 1 : 0;
    }
    // 2. Compile & occupancy check for all 40 native kernels.
    bad += test_compile_all_pipelines();

    // 3. Full GPU parity across Q4_K, Q5_K, Q6_K, Q8_0 on real Qwen4 shape (n_embd=2048, n_ff=512, n_exp=256, n_used=8).
    //    Lower mode=3 min_n to 1 here so n=256 (n_slots=1) and n=512/2048 (n_slots=2) exercise all SLC INT8 kernels;
    //    default min_n=2560 fallback behavior is verified in Sections 4 and 5 below.
    md::set_moe_mpp_a10_i8_min_n_for_test(1);
    {
        ExpertPool pool_46;
        pool_46.init(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*distinct=*/16, 10001ULL);
        // Small batches (auto-fallback to mode=2 on mode=3) + SLC-tiled single-buffered (n=256, ec=1, 1s).
        for (int n : {16, 63, 64, 128, 256, 300}) {
            char tag[96];
            std::snprintf(tag, sizeof(tag), "Q4K+Q6K zipf n=%d", n);
            bad += run_parity_case(s, pool_46, n, 8, /*clamp=*/0.0f, /*add=*/true,
                                   /*xn_h_pre=*/false, /*invalid=*/(n == 63), 20000ULL + uint64_t(n), tag);
        }
        // Ping-pong double-buffered SLC (n_slots=2): n=512 (ec=1), n=2048 (ec=7, 256%7=4), n=4096 (ec=12, 256%12=4).
        bad += run_parity_case(s, pool_46, 512,  8, 0.0f, true, false, false, 20512ULL, "Q4K+Q6K zipf n=512(ec=1,2s)",  /*unchunked=*/true);
        bad += run_parity_case(s, pool_46, 2048, 8, 0.0f, true, false, false, 22048ULL, "Q4K+Q6K zipf n=2048(ec=7,2s)", /*unchunked=*/true);
        bad += run_parity_case(s, pool_46, 4096, 8, 0.0f, true, false, false, 24096ULL, "Q4K+Q6K zipf n=4096(ec=12,2s)",/*unchunked=*/true);
        // Finite clamp, +inf clamp, add_to_out=false, xn_h_pre on BOTH fallback (n<=128) and real SLC INT8 (n=256).
        bad += run_parity_case(s, pool_46, 128, 8, /*clamp=*/3.5f, /*add=*/true, false, false, 30001ULL, "Q4K+Q6K clamp=3.5 n=128");
        bad += run_parity_case(s, pool_46, 256, 8, /*clamp=*/3.5f, /*add=*/true, false, false, 30011ULL, "Q4K+Q6K clamp=3.5 n=256");
        bad += run_parity_case(s, pool_46, 256, 8, std::numeric_limits<float>::infinity(), /*add=*/false, false, false, 30002ULL, "Q4K+Q6K clamp=inf add=0 n=256");
        bad += run_parity_case(s, pool_46, 256, 8, 0.0f, /*add=*/true, /*xn_h_pre=*/true, false, 30003ULL, "Q4K+Q6K xn_h_pre n=256");
        bad += run_exact_boundary_case(s, pool_46, 30004ULL);
        bad += run_exact_boundary_slc_case(s, pool_46, 256,  30005ULL, "Q4K+Q6K exact_slc_buckets(n=256,ec=1,1s)");
        bad += run_exact_boundary_slc_case(s, pool_46, 512,  30006ULL, "Q4K+Q6K exact_slc_buckets(n=512,ec=1,2s)");
        bad += run_exact_boundary_slc_case(s, pool_46, 2048, 30007ULL, "Q4K+Q6K exact_slc_buckets(n=2048,ec=7,2s)");
    }

    // TileQ6K_N8 (planar_q6_n8=true) parity across fallback + SLC single/double-buffered Zipf + exact buckets + xn_h_pre + clamp.
    {
        ExpertPool pool_46_n8;
        pool_46_n8.init(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*distinct=*/16, 15001ULL, /*use_planar_q6_n8=*/true);
        for (int n : {16, 63, 128, 256}) {
            char tag[96];
            std::snprintf(tag, sizeof(tag), "Q4K+Q6K_N8 zipf n=%d", n);
            bad += run_parity_case(s, pool_46_n8, n, 8, 0.0f, true, false, (n == 63), 25000ULL + uint64_t(n), tag);
        }
        bad += run_parity_case(s, pool_46_n8, 512,  8, 0.0f, true, false, false, 25512ULL, "Q4K+Q6K_N8 zipf n=512(ec=1,2s)",  /*unchunked=*/true);
        bad += run_parity_case(s, pool_46_n8, 2048, 8, 0.0f, true, false, false, 27048ULL, "Q4K+Q6K_N8 zipf n=2048(ec=7,2s)", /*unchunked=*/true);
        bad += run_parity_case(s, pool_46_n8, 4096, 8, 0.0f, true, false, false, 29096ULL, "Q4K+Q6K_N8 zipf n=4096(ec=12,2s)",/*unchunked=*/true);
        bad += run_parity_case(s, pool_46_n8, 256, 8, 3.5f, false, true, false, 35001ULL, "Q4K+Q6K_N8 clamp=3.5 add=0 xn_h_pre n=256");
        bad += run_exact_boundary_slc_case(s, pool_46_n8, 256,  35002ULL, "Q4K+Q6K_N8 exact_slc_buckets(n=256,ec=1,1s)");
        bad += run_exact_boundary_slc_case(s, pool_46_n8, 512,  35003ULL, "Q4K+Q6K_N8 exact_slc_buckets(n=512,ec=1,2s)");
        bad += run_exact_boundary_slc_case(s, pool_46_n8, 2048, 35004ULL, "Q4K+Q6K_N8 exact_slc_buckets(n=2048,ec=7,2s)");
    }

    // Remaining format pairs covering all 4 types in BOTH GU and Down roles (including Q5_K+Q5_K).
    const struct { int gu; int dn; const char* name; } pairs[] = {
        {kT_Q5_K, kT_Q5_K, "Q5K+Q5K"},
        {kT_Q5_K, kT_Q8_0, "Q5K+Q8_0"},
        {kT_Q6_K, kT_Q4_K, "Q6K+Q4K"},
        {kT_Q8_0, kT_Q5_K, "Q8_0+Q5K"},
    };
    for (int pi = 0; pi < 4; ++pi) {
        ExpertPool pool;
        pool.init(pairs[pi].gu, pairs[pi].dn, 256, 2048, 512, /*distinct=*/8, 40000ULL + uint64_t(pi) * 1000ULL);
        for (int n : {16, 128, 256, 300}) {
            char tag[96];
            std::snprintf(tag, sizeof(tag), "%s zipf n=%d", pairs[pi].name, n);
            bad += run_parity_case(s, pool, n, 8, 0.0f, true, false, false, 50000ULL + uint64_t(pi) * 500ULL + uint64_t(n), tag);
        }
        char tag512[96], tag2048[96];
        std::snprintf(tag512,  sizeof(tag512),  "%s zipf n=512(ec=1,2s)",  pairs[pi].name);
        std::snprintf(tag2048, sizeof(tag2048), "%s zipf n=2048(ec=7,2s)", pairs[pi].name);
        bad += run_parity_case(s, pool, 512,  8, 0.0f, true, false, false, 50512ULL + uint64_t(pi) * 500ULL, tag512,  /*unchunked=*/true);
        bad += run_parity_case(s, pool, 2048, 8, 0.0f, true, false, false, 52048ULL + uint64_t(pi) * 500ULL, tag2048, /*unchunked=*/true);
    }
    md::set_moe_mpp_a10_i8_min_n_for_test(-1);

    // 3b. Dedicated mode=4 edge cases (extreme skew, non-multiple e_chunk, all 3 m_rows branches, generic K!=512/2048).
    bad += test_mode4_edge_cases(s);

    // 4. Scratch VRAM savings check: mode=4 <= mode=3 < mode=2.
    bad += test_scratch_savings_mode3_vs_mode2(s);

    // 5. Multi-chunk tail fallback lifecycle check (n=4096 -> n=270 (m=14 tail) & n=16 reuse slab with 0 bytes growth).
    bad += test_tail_fallback_zero_growth(s);

    // 6. Scratch release & retired-slab non-leak check.
    {
        ExpertPool pool_rel;
        pool_rel.init(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*distinct=*/4, 60001ULL);
        p::metal_moe_mpp_a10_release_scratch(s);
        if (md::moe_mpp_a10_scratch_allocated_bytes() != 0) {
            std::printf("FAIL release_scratch: expected 0 bytes after release, got %zu\n",
                        md::moe_mpp_a10_scratch_allocated_bytes());
            ++bad;
        }
        bad += run_parity_case(s, pool_rel, 16, 8, 0.0f, true, false, false, 60100ULL, "release_retest n=16");
        const size_t small_b = md::moe_mpp_a10_scratch_allocated_bytes();
        bad += run_parity_case(s, pool_rel, 256, 8, 0.0f, true, false, false, 60200ULL, "release_retest n=256");
        const size_t big_b = md::moe_mpp_a10_scratch_allocated_bytes();
        p::metal_moe_mpp_a10_release_scratch(s);
        const size_t after_rel_b = md::moe_mpp_a10_scratch_allocated_bytes();
        // Run n=256 fresh from 0 bytes to verify growth safely retired small_b (counted in alloc_bytes)
        // and release() freed both active and retired slabs back to 0.
        bad += run_parity_case(s, pool_rel, 256, 8, 0.0f, true, false, false, 60300ULL, "release_fresh n=256");
        const size_t fresh_big_b = md::moe_mpp_a10_scratch_allocated_bytes();
        p::metal_moe_mpp_a10_release_scratch(s);
        const size_t final_b = md::moe_mpp_a10_scratch_allocated_bytes();
        if (small_b == 0 || big_b == 0 || after_rel_b != 0 || final_b != 0 || big_b != small_b + fresh_big_b) {
            std::printf("FAIL scratch_lifecycle: small=%zu grown=%zu fresh=%zu after_rel=%zu final=%zu\n",
                        small_b, big_b, fresh_big_b, after_rel_b, final_b);
            ++bad;
        } else {
            std::printf("PASS scratch_lifecycle (small=%zu + fresh=%zu == grown=%zu [retired accounted], released=0)\n",
                        small_b, fresh_big_b, big_b);
        }
    }

    if (do_bench) {
        run_bench(s);
    }

    ck(g::stream_destroy(s));
    std::printf("\n%s poly_moe_mpp_a10_parity (bad=%d)\n", bad == 0 ? "ALL PASS" : "FAILED", bad);
    return bad ? 1 : 0;
}
