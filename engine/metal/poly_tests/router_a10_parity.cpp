// metal/poly_tests/router_a10_parity.cpp - Unit parity, Split-K coherence stress, Metal ICB Graph
// capture/replay, and A/B micro-benchmark for Apple10 Metal 4 Router + Shared-Gate and Fused Route+Group
// (router_a10: poly_a10_router_shgate_{bf16,f32} + poly_a10_route_group_desc).
//
// Runs on all Macs:
//  - On non-Apple10 (e.g. M4): verifies metal_router_a10_enabled() == false, 0 GPU scratch bytes
//    allocated, live GPU parity for poly_a10_route_group_desc vs route_rows + poly_a10_moe_group_sort_desc,
//    and compile-checks all 3 router_a10.metal pipelines.
//  - On Apple10: runs disabled zero-VRAM gate checks (A10=0 and ROUTER_A10=0), eligibility/SK policy
//    checks, live GPU parity for poly_a10_route_group_desc, full BF16/F32 parity for
//    poly_a10_router_shgate_{bf16,f32} vs exact FP32 CPU reference and q4_router_plus_shgate across
//    rows={4,8,12,15,16}, n_expert={64,70,256}, n_embd={384,768,2048,4096}, SK={1,2,4}, 0xFF NaN
//    poisoning, 1000-iteration back-to-back Split-K coherence stress test + tile_arrive==0 check,
//    ICB Graph capture & 3x bitwise-identical replay, and optional --bench A/B.
#include "test_utils.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/moe_a10.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/router_a10.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace k = strata::kernels;

namespace {

constexpr const char* kAllPipelines[] = {
    "poly_a10_router_shgate_bf16",
    "poly_a10_router_shgate_f32",
    "poly_a10_route_group_desc",
    "poly_a10_route_group_desc_v2",
    "poly_a10_route_group_desc_v3_r16",
    "poly_a10_route_group_desc_v3_r32",
};

constexpr const char* kAllV2Pipelines[] = {
    "poly_a10_router_shgate_v2_bf16_k8_r16",
    "poly_a10_router_shgate_v2_f32_k8_r16",
    "poly_a10_router_shgate_v2_bf16_k8_r32",
    "poly_a10_router_shgate_v2_f32_k8_r32",
    "poly_a10_router_shgate_v2_bf16_k4_r16",
    "poly_a10_router_shgate_v2_f32_k4_r16",
    "poly_a10_router_shgate_v2_bf16_k4_r32",
    "poly_a10_router_shgate_v2_f32_k4_r32",
    "poly_a10_router_shgate_v2_bf16_k4_r16_sk",
    "poly_a10_router_shgate_v2_f32_k4_r16_sk",
    "poly_a10_router_shgate_v2_bf16_k4_r32_sk",
    "poly_a10_router_shgate_v2_f32_k4_r32_sk",
};

constexpr const char* kAllV3Pipelines[] = {
    "poly_a10_router_shgate_v3_bf16_r4",
    "poly_a10_router_shgate_v3_bf16_r8",
    "poly_a10_router_shgate_v3_bf16_r16",
    "poly_a10_router_shgate_v3_f32_r4",
    "poly_a10_router_shgate_v3_f32_r8",
    "poly_a10_router_shgate_v3_f32_r16",
    "poly_a10_router_shgate_v3_bf16_r8_k2",
    "poly_a10_router_shgate_v3_bf16_r16_k2",
    "poly_a10_router_shgate_v3_f32_r8_k2",
    "poly_a10_router_shgate_v3_f32_r16_k2",
    "poly_a10_router_shgate_v3_bf16_r8_n2k4",
    "poly_a10_router_shgate_v3_bf16_r16_n2k4",
    "poly_a10_router_shgate_v3_f32_r8_n2k4",
    "poly_a10_router_shgate_v3_f32_r16_n2k4",
};

inline uint16_t f32_to_f16(float v) {
    _Float16 h = static_cast<_Float16>(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

struct HostMmvqIdsGroup {
    int32_t n_groups = 0;
    int32_t expert_id[256]{};
    int32_t start[257]{};
    int32_t member[256]{};
};
static_assert(sizeof(HostMmvqIdsGroup) == 3080);
static_assert(sizeof(HostMmvqIdsGroup) <= k::kMmvqIdsGroupBytes);

inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t(0x7FC0u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return uint16_t(u >> 16u);
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

int check_compile_all_pipelines() {
    const auto& src = md::router_a10_source();
    int bad = 0;
    for (const char* fn : kAllPipelines) {
        std::string err;
        if (!g::metal::pipeline("poly_router_a10", src.c_str(), fn, err, /*fast_math=*/false)) {
            std::printf("FAIL compile %s (fast_math=false): %s\n", fn, err.c_str());
            ++bad;
        }
    }
    for (const char* fn : kAllV2Pipelines) {
        std::string err;
        if (!g::metal::pipeline("poly_router_a10", src.c_str(), fn, err, /*fast_math=*/true)) {
            std::printf("FAIL compile %s (fast_math=true): %s\n", fn, err.c_str());
            ++bad;
        }
    }
    const auto& src_v3 = md::router_a10_v3_source();
    for (const char* fn : kAllV3Pipelines) {
        std::string err;
        if (!g::metal::pipeline("poly_router_a10_v3", src_v3.c_str(), fn, err, /*fast_math=*/true)) {
            std::printf("FAIL compile %s (poly_router_a10_v3 fast_math=true): %s\n", fn, err.c_str());
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS compile-check: %zu v1/route (fast_math=false) + %zu v2 (fast_math=true) + %zu v3 (poly_router_a10_v3 fast_math=true) pipelines compiled\n",
                    std::size(kAllPipelines), std::size(kAllV2Pipelines), std::size(kAllV3Pipelines));
    }
    return bad;
}

std::string verify_group_invariants(const HostMmvqIdsGroup& got, const std::vector<int32_t>& ids) {
    const int count = int(ids.size());
    std::vector<int32_t> uniq;
    int valid_cnt = 0;
    for (int i = 0; i < count; ++i) {
        if (ids[size_t(i)] >= 0) {
            uniq.push_back(ids[size_t(i)]);
            ++valid_cnt;
        }
    }
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    if (got.n_groups != int(uniq.size())) return "n_groups_mismatch";
    if (got.start[got.n_groups] != valid_cnt) return "total_valid_mismatch";

    std::vector<int> seen(size_t(count), 0);
    for (int grp = 0; grp < got.n_groups; ++grp) {
        const int s0 = got.start[grp];
        const int s1 = got.start[grp + 1];
        const int m = s1 - s0;
        if (m <= 0) return "nonpos_group_size";
        if (grp > 0) {
            const int pm = got.start[grp] - got.start[grp - 1];
            if (m > pm) return "not_descending_m";
            if (m == pm && got.expert_id[grp] <= got.expert_id[grp - 1]) return "bad_tiebreak";
        }
        int prev_slot = -1;
        for (int c = s0; c < s1; ++c) {
            const int slot = got.member[c];
            if (slot < 0 || slot >= count) return "slot_oob";
            if (slot <= prev_slot) return "member_not_ascending";
            prev_slot = slot;
            if (ids[size_t(slot)] != got.expert_id[grp]) return "slot_expert_mismatch";
            if (seen[size_t(slot)]++) return "duplicate_slot";
        }
    }
    for (int i = 0; i < count; ++i) {
        const int want = (ids[size_t(i)] >= 0) ? 1 : 0;
        if (seen[size_t(i)] != want) return "valid_slot_coverage_mismatch";
    }
    return "OK";
}

struct ErrStat {
    float max_abs = 0.0f;
    float rel_err = 0.0f;
    bool finite = true;
};

ErrStat eval_l2_err(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStat r;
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

// Live GPU parity for BOTH poly_a10_route_group_desc (v1) and poly_a10_route_group_desc_v2 (bitmap v2)
// vs route_rows + poly_a10_moe_group_sort_desc, AND strict BIT-FOR-BIT match between v2 and v1!
// Runs on both M4 (non-Apple10) and Apple10.
int test_route_group_desc_parity(g::Stream s) {
    struct Case {
        std::string name;
        int experts;
        int used;
        int rows;
        float in_scale;
        float w_scale;
        std::vector<float> logits;
    };

    std::vector<Case> cases;
    std::mt19937 rng(20261217u);
    std::normal_distribution<float> ndist(0.0f, 1.5f);

    // 1) Full grid sweep: rows in {1, 4, 7, 8, 12, 15, 16, 20, 24, 32}, experts in {16, 64, 128, 256}, used in {2, 4, 8}
    for (int experts : {16, 64, 128, 256}) {
        for (int used : {2, 4, 8}) {
            for (int rows : {1, 4, 7, 8, 12, 15, 16, 20, 24, 32}) {
                if (rows * used > 256) continue;
                std::vector<float> lg(size_t(rows) * size_t(experts));
                for (float& v : lg) v = ndist(rng);
                // Add Zipf-like boost to a few experts so groups have mixed multiplicities m >= 2 and m == 1.
                for (int r = 0; r < rows; ++r) {
                    lg[size_t(r) * size_t(experts) + size_t(((r % 3) * 5) % experts)] += 3.5f;
                    lg[size_t(r) * size_t(experts) + size_t(((r % 5) * 7 + 1) % experts)] += 2.2f;
                }
                cases.push_back({
                    "rand_e" + std::to_string(experts) + "_k" + std::to_string(used) + "_r" + std::to_string(rows),
                    experts, used, rows, 1.0f, 0.0f, std::move(lg)});
            }
        }
    }

    // 2) Non-unit in_scale and non-zero w_scale
    {
        const int experts = 256, used = 8, rows = 12;
        std::vector<float> lg(size_t(rows) * size_t(experts));
        for (float& v : lg) v = ndist(rng);
        cases.push_back({"scaled_e256_k8_r12", experts, used, rows, 0.75f, 1.25f, std::move(lg)});
    }

    // 3) Exact tie-breaks (all identical + multi-way ties at top -> lowest expert ID must win)
    {
        const int experts = 256, used = 8, rows = 16;
        std::vector<float> lg(size_t(rows) * size_t(experts), -5.0f);
        for (int r = 0; r < rows; ++r) {
            if (r == 0) {
                std::fill(lg.begin(), lg.begin() + experts, 1.25f);  // all 256 equal -> 0..7
            } else if (r == 1) {
                for (int e : {255, 200, 150, 100, 50, 40, 30, 20, 10, 5}) lg[size_t(r) * experts + e] = 3.0f;
            } else {
                for (int e = 0; e < experts; ++e) lg[size_t(r) * experts + e] = float((e + r) % 13);
            }
        }
        cases.push_back({"tiebreaks_e256_k8_r16", experts, used, rows, 1.0f, 0.0f, std::move(lg)});
    }

    // 4) Max multiplicity c == 32 boundaries (all-identical, all-NaN, all--Inf, all-+Inf at rows=32, used=8)
    {
        const int experts = 256, used = 8, rows = 32;
        const float inf = std::numeric_limits<float>::infinity();
        const float nan = std::numeric_limits<float>::quiet_NaN();
        cases.push_back({"all_same_c32_e256_k8_r32", experts, used, rows, 1.0f, 0.0f,
                         std::vector<float>(size_t(rows) * size_t(experts), 1.0f)});
        cases.push_back({"all_nan_c32_e256_k8_r32", experts, used, rows, 1.0f, 0.0f,
                         std::vector<float>(size_t(rows) * size_t(experts), nan)});
        cases.push_back({"all_neginf_c32_e256_k8_r32", experts, used, rows, 1.0f, 0.0f,
                         std::vector<float>(size_t(rows) * size_t(experts), -inf)});
        cases.push_back({"all_posinf_c32_e256_k8_r32", experts, used, rows, 1.0f, 0.0f,
                         std::vector<float>(size_t(rows) * size_t(experts), inf)});
    }

    // 5) Extreme logits (huge positive, huge negative, > 105 dynamic range underflow clamp)
    {
        const int experts = 256, used = 8, rows = 12;
        std::vector<float> lg(size_t(rows) * size_t(experts), -1000.0f);
        for (int r = 0; r < rows; ++r) {
            if (r % 3 == 0) {
                lg[size_t(r) * experts + 42] = 1000.0f;
                lg[size_t(r) * experts + 7] = 999.5f;
                lg[size_t(r) * experts + 199] = 998.0f;
            } else if (r % 3 == 1) {
                for (int e = 0; e < experts; ++e) lg[size_t(r) * experts + e] = -1e20f;
                lg[size_t(r) * experts + 250] = -1e19f;
            } else {
                for (int e = 0; e < experts; ++e) lg[size_t(r) * experts + e] = 1e6f - float(e) * 200.0f;
            }
        }
        cases.push_back({"extreme_e256_k8_r12", experts, used, rows, 1.0f, 0.0f, std::move(lg)});
    }

    // 6) Non-finite logits (+Inf, -Inf, NaN, mixed finite + -Inf, all -Inf, mixed finite + NaN)
    {
        const int experts = 256, used = 8, rows = 16;
        const float inf = std::numeric_limits<float>::infinity();
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> lg(size_t(rows) * size_t(experts), 0.0f);
        for (int r = 0; r < rows; ++r) {
            float* row = lg.data() + size_t(r) * size_t(experts);
            for (int e = 0; e < experts; ++e) row[e] = ndist(rng);
            if (r == 0) {
                row[17] = nan;
            } else if (r == 1) {
                row[33] = inf;
            } else if (r == 2) {
                for (int e = 0; e < experts; ++e) row[e] = -inf;
            } else if (r == 3) {
                for (int e = 0; e < experts; ++e) row[e] = (e % 16 == 0) ? float(e) * 0.05f : -inf;
            } else if (r == 4) {
                row[5] = inf;
                row[9] = inf;
            } else if (r == 5) {
                for (int e = 0; e < experts; ++e) row[e] = nan;
            } else if (r == 6) {
                row[128] = -inf;
                row[255] = -inf;
            } else if (r == 7) {
                row[0] = nan;
                row[1] = inf;
                row[2] = -inf;
            }
        }
        cases.push_back({"nonfinite_e256_k8_r16", experts, used, rows, 1.0f, 0.0f, std::move(lg)});
    }

    int bad = 0;
    float worst_w_rel = 0.0f;
    Buffer d_grp_ref(k::kMmvqIdsGroupBytes);
    Buffer d_grp_v1(k::kMmvqIdsGroupBytes);
    Buffer d_grp_v2(k::kMmvqIdsGroupBytes);

    for (const auto& c : cases) {
        const int count = c.rows * c.used;
        Buffer d_logits(c.logits);
        Buffer d_ids_ref(size_t(count) * sizeof(int32_t));
        Buffer d_wts_ref(size_t(count) * sizeof(float));
        Buffer d_ids_v1(size_t(count) * sizeof(int32_t));
        Buffer d_wts_v1(size_t(count) * sizeof(float));
        Buffer d_ids_v2(size_t(count) * sizeof(int32_t));
        Buffer d_wts_v2(size_t(count) * sizeof(float));

        // 0xFF poison all outputs before running reference, v1, and v2 kernels.
        ck(g::memset_async(d_ids_ref.ptr, 0xFF, size_t(count) * sizeof(int32_t), s));
        ck(g::memset_async(d_wts_ref.ptr, 0xFF, size_t(count) * sizeof(float), s));
        ck(g::memset_async(d_grp_ref.ptr, 0xFF, k::kMmvqIdsGroupBytes, s));
        ck(g::memset_async(d_ids_v1.ptr, 0xFF, size_t(count) * sizeof(int32_t), s));
        ck(g::memset_async(d_wts_v1.ptr, 0xFF, size_t(count) * sizeof(float), s));
        ck(g::memset_async(d_grp_v1.ptr, 0xFF, k::kMmvqIdsGroupBytes, s));
        ck(g::memset_async(d_ids_v2.ptr, 0xFF, size_t(count) * sizeof(int32_t), s));
        ck(g::memset_async(d_wts_v2.ptr, 0xFF, size_t(count) * sizeof(float), s));
        ck(g::memset_async(d_grp_v2.ptr, 0xFF, k::kMmvqIdsGroupBytes, s));

        p::route_rows(d_logits.as(), c.experts, c.used, c.rows, /*gate=*/0, c.in_scale,
                      nullptr, nullptr, /*norm=*/true, c.w_scale,
                      d_ids_ref.as<int32_t>(), d_wts_ref.as(), s);
        md::moe_a10_group_sort_desc_raw(d_ids_ref.as<int32_t>(), count, d_grp_ref.ptr, s);

        const bool ok1 = md::router_a10_route_group_desc_raw(
            d_logits.as(), c.experts, c.used, c.rows, c.in_scale, c.w_scale,
            d_ids_v1.as<int32_t>(), d_wts_v1.as(), d_grp_v1.ptr, s);
        const bool ok2 = md::router_a10_route_group_desc_v2_raw(
            d_logits.as(), c.experts, c.used, c.rows, c.in_scale, c.w_scale,
            d_ids_v2.as<int32_t>(), d_wts_v2.as(), d_grp_v2.ptr, s);
        ck(g::stream_synchronize(s));
        if (!ok1 || !ok2) {
            std::printf("FAIL route_group_desc(%s): launcher failed (ok1=%d ok2=%d)\n",
                        c.name.c_str(), int(ok1), int(ok2));
            ++bad;
            continue;
        }

        auto ids_ref = d_ids_ref.read<int32_t>(size_t(count));
        auto ids_v1 = d_ids_v1.read<int32_t>(size_t(count));
        auto ids_v2 = d_ids_v2.read<int32_t>(size_t(count));
        auto wts_ref = d_wts_ref.read<float>(size_t(count));
        auto wts_v1 = d_wts_v1.read<float>(size_t(count));
        auto wts_v2 = d_wts_v2.read<float>(size_t(count));
        HostMmvqIdsGroup grp_ref{}, grp_v1{}, grp_v2{};
        ck(g::memcpy_sync(&grp_ref, d_grp_ref.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
        ck(g::memcpy_sync(&grp_v1, d_grp_v1.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
        ck(g::memcpy_sync(&grp_v2, d_grp_v2.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));

        const bool ids_ref_ok = (ids_ref == ids_v1) && (ids_ref == ids_v2);
        const bool grp_ref_ok = (std::memcmp(&grp_ref, &grp_v1, sizeof(HostMmvqIdsGroup)) == 0);
        const bool v2_bitexact_ids = (ids_v1 == ids_v2);
        const bool v2_bitexact_wts = (std::memcmp(wts_v1.data(), wts_v2.data(), size_t(count) * sizeof(float)) == 0);
        const bool v2_bitexact_grp = (std::memcmp(&grp_v1, &grp_v2, sizeof(HostMmvqIdsGroup)) == 0);
        const std::string inv_v2 = verify_group_invariants(grp_v2, ids_v2);
        const ErrStat ws = eval_l2_err(wts_v2, wts_ref);
        worst_w_rel = std::max(worst_w_rel, ws.rel_err);

        if (!ids_ref_ok || !grp_ref_ok || !v2_bitexact_ids || !v2_bitexact_wts || !v2_bitexact_grp ||
            inv_v2 != "OK" || !ws.finite || ws.rel_err >= 1e-5f) {
            std::printf("FAIL route_group_desc_v2(%s): ref_ids=%d ref_grp=%d bit_ids=%d bit_wts=%d bit_grp=%d inv=%s w_rel=%.3e\n",
                        c.name.c_str(), int(ids_ref_ok), int(grp_ref_ok),
                        int(v2_bitexact_ids), int(v2_bitexact_wts), int(v2_bitexact_grp),
                        inv_v2.c_str(), ws.rel_err);
            ++bad;
        }
    }

    if (bad == 0) {
        std::printf("PASS poly_a10_route_group_desc_v2 BIT-FOR-BIT parity vs v1 & ref "
                    "(%zu cases: rows=1..32, e=16/64/128/256, k=2/4/8, c=32/ties/extreme/NaN/Inf), worst w_rel=%.3e\n",
                    cases.size(), worst_w_rel);
    }
    return bad;
}

int test_route_group_desc_v3_parity(g::Stream s) {
    struct Case {
        std::string name;
        int experts;
        int used;
        int rows;
        float in_scale;
        float w_scale;
        std::vector<float> logits;
    };

    std::vector<Case> cases;
    std::mt19937 rng(20261219u);
    std::normal_distribution<float> ndist(0.0f, 1.5f);
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();

    // 1) Sweep rows = {1, 4, 8, 12, 16, 17, 24, 32}, experts = 256, used = 8
    for (int rows : {1, 4, 8, 12, 16, 17, 24, 32}) {
        std::vector<float> lg(size_t(rows) * 256u);
        for (float& v : lg) v = ndist(rng);
        for (int r = 0; r < rows; ++r) {
            lg[size_t(r) * 256u + size_t((r % 3) * 5)] += 3.5f;
            lg[size_t(r) * 256u + size_t((r % 5) * 7 + 1)] += 2.2f;
        }
        cases.push_back({"rand_e256_k8_r" + std::to_string(rows), 256, 8, rows, 1.0f, 0.0f, std::move(lg)});
    }
    // 2) Tie-breaks & scales
    {
        const int experts = 256, used = 8, rows = 16;
        std::vector<float> lg(size_t(rows) * size_t(experts), -5.0f);
        for (int r = 0; r < rows; ++r) {
            if (r == 0) {
                std::fill(lg.begin(), lg.begin() + experts, 1.25f);
            } else if (r == 1) {
                for (int e : {255, 200, 150, 100, 50, 40, 30, 20, 10, 5}) lg[size_t(r) * experts + e] = 3.0f;
            } else {
                for (int e = 0; e < experts; ++e) lg[size_t(r) * experts + e] = float((e + r) % 13);
            }
        }
        cases.push_back({"tiebreaks_scaled_e256_k8_r16", experts, used, rows, 0.75f, 1.25f, std::move(lg)});
    }
    // 3) All-equal logits concentrating same experts to c=16 (r16 max) and c=32 (r32 max)
    cases.push_back({"all_same_c16_e256_k8_r16", 256, 8, 16, 1.0f, 0.0f,
                     std::vector<float>(16u * 256u, 1.0f)});
    cases.push_back({"all_same_c32_e256_k8_r32", 256, 8, 32, 1.0f, 0.0f,
                     std::vector<float>(32u * 256u, 1.0f)});
    // 4) All-NaN / all--Inf / all-+Inf at rows=16 and rows=32
    for (int rows : {16, 32}) {
        cases.push_back({"all_nan_r" + std::to_string(rows), 256, 8, rows, 1.0f, 0.0f,
                         std::vector<float>(size_t(rows) * 256u, nan)});
        cases.push_back({"all_neginf_r" + std::to_string(rows), 256, 8, rows, 1.0f, 0.0f,
                         std::vector<float>(size_t(rows) * 256u, -inf)});
        cases.push_back({"all_posinf_r" + std::to_string(rows), 256, 8, rows, 1.0f, 0.0f,
                         std::vector<float>(size_t(rows) * 256u, inf)});
    }
    // 5) Mixed finite + NaN/+Inf/-Inf per row
    {
        const int experts = 256, used = 8, rows = 16;
        std::vector<float> lg(size_t(rows) * size_t(experts), 0.0f);
        for (int r = 0; r < rows; ++r) {
            float* row = lg.data() + size_t(r) * size_t(experts);
            for (int e = 0; e < experts; ++e) row[e] = ndist(rng);
            if (r == 0) row[17] = nan;
            else if (r == 1) row[33] = inf;
            else if (r == 2) std::fill(row, row + experts, -inf);
            else if (r == 3) {
                for (int e = 0; e < experts; ++e) row[e] = (e % 16 == 0) ? float(e) * 0.05f : -inf;
            } else if (r == 4) { row[5] = inf; row[9] = inf; }
            else if (r == 5) std::fill(row, row + experts, nan);
            else if (r == 6) { row[128] = -inf; row[255] = -inf; }
            else if (r == 7) { row[0] = nan; row[1] = inf; row[2] = -inf; }
        }
        cases.push_back({"mixed_nonfinite_r16", experts, used, rows, 1.0f, 0.0f, std::move(lg)});
    }
    // 6) Small experts=1, wide used=32, boundary auto-select (r32 when rows*used>128 or rows>16),
    //    non-multiple-of-32 experts=255, and non-positive/negative scales.
    cases.push_back({"e1_k1_r16", 1, 1, 16, 1.0f, 0.0f, std::vector<float>(16u, 0.5f)});
    {
        std::vector<float> lg(8u * 256u);
        for (float& v : lg) v = ndist(rng);
        cases.push_back({"e256_k32_r8", 256, 32, 8, 1.0f, 0.0f, std::move(lg)});
    }
    {
        std::vector<float> lg(16u * 256u);
        for (float& v : lg) v = ndist(rng);
        cases.push_back({"e256_k9_r16_auto_r32", 256, 9, 16, 1.0f, 0.0f, std::move(lg)});
    }
    {
        std::vector<float> lg(17u * 256u);
        for (float& v : lg) v = ndist(rng);
        cases.push_back({"e256_k1_r17_auto_r32", 256, 1, 17, 1.0f, 0.0f, std::move(lg)});
    }
    {
        std::vector<float> lg(16u * 255u);
        for (float& v : lg) v = ndist(rng);
        cases.push_back({"e255_k8_r16", 255, 8, 16, 1.0f, 0.0f, std::move(lg)});
    }
    {
        std::vector<float> lg(8u * 256u);
        for (float& v : lg) v = ndist(rng);
        cases.push_back({"in_scale_zero_r8", 256, 8, 8, 0.0f, 0.0f, lg});
        cases.push_back({"in_scale_neg_r8", 256, 8, 8, -0.5f, 0.0f, lg});
        cases.push_back({"w_scale_neg_r8", 256, 8, 8, 1.0f, -1.25f, std::move(lg)});
    }

    int bad = 0;
    int checked = 0;
    Buffer d_grp_v2(k::kMmvqIdsGroupBytes), d_grp_v3(k::kMmvqIdsGroupBytes);

    for (const auto& c : cases) {
        const int count = c.rows * c.used;
        Buffer d_logits(c.logits);
        Buffer d_ids_v2(size_t(count) * sizeof(int32_t)), d_wts_v2(size_t(count) * sizeof(float));
        Buffer d_ids_v3(size_t(count) * sizeof(int32_t)), d_wts_v3(size_t(count) * sizeof(float));

        ck(g::memset_async(d_ids_v2.ptr, 0xFF, size_t(count) * sizeof(int32_t), s));
        ck(g::memset_async(d_wts_v2.ptr, 0xFF, size_t(count) * sizeof(float), s));
        ck(g::memset_async(d_grp_v2.ptr, 0xFF, k::kMmvqIdsGroupBytes, s));
        if (!md::router_a10_route_group_desc_v2_raw(
                d_logits.as(), c.experts, c.used, c.rows, c.in_scale, c.w_scale,
                d_ids_v2.as<int32_t>(), d_wts_v2.as(), d_grp_v2.ptr, s)) {
            std::printf("FAIL route_group_desc_v3(%s): v2 launch failed\n", c.name.c_str());
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));
        const auto ids_v2 = d_ids_v2.read<int32_t>(size_t(count));
        const auto wts_v2 = d_wts_v2.read<float>(size_t(count));
        HostMmvqIdsGroup grp_v2{};
        ck(g::memcpy_sync(&grp_v2, d_grp_v2.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));

        const int variants[3] = {0, 16, 32};
        for (int fc : variants) {
            if (fc == 16 && !(c.rows <= 16 && count <= 128)) continue;
            ck(g::memset_async(d_ids_v3.ptr, 0xFF, size_t(count) * sizeof(int32_t), s));
            ck(g::memset_async(d_wts_v3.ptr, 0xFF, size_t(count) * sizeof(float), s));
            ck(g::memset_async(d_grp_v3.ptr, 0xFF, k::kMmvqIdsGroupBytes, s));
            if (!md::router_a10_route_group_desc_v3_raw(
                    d_logits.as(), c.experts, c.used, c.rows, c.in_scale, c.w_scale,
                    d_ids_v3.as<int32_t>(), d_wts_v3.as(), d_grp_v3.ptr, s, fc)) {
                std::printf("FAIL route_group_desc_v3_fc%d(%s): v3 launch failed\n", fc, c.name.c_str());
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            const auto ids_v3 = d_ids_v3.read<int32_t>(size_t(count));
            const auto wts_v3 = d_wts_v3.read<float>(size_t(count));
            HostMmvqIdsGroup grp_v3{};
            ck(g::memcpy_sync(&grp_v3, d_grp_v3.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));

            const bool ok_ids = (ids_v2 == ids_v3);
            const bool ok_wts = (std::memcmp(wts_v2.data(), wts_v3.data(), size_t(count) * sizeof(float)) == 0);
            const bool ok_grp = (std::memcmp(&grp_v2, &grp_v3, sizeof(HostMmvqIdsGroup)) == 0);
            if (!ok_ids || !ok_wts || !ok_grp) {
                std::printf("FAIL route_group_desc_v3_fc%d(%s): bit_ids=%d bit_wts=%d bit_grp=%d\n",
                            fc, c.name.c_str(), int(ok_ids), int(ok_wts), int(ok_grp));
                ++bad;
            }
            ++checked;
        }
        // Public entry check when router_a10 is active (Apple10).
        if (p::metal_router_a10_enabled()) {
            ck(g::memset_async(d_ids_v3.ptr, 0xFF, size_t(count) * sizeof(int32_t), s));
            ck(g::memset_async(d_wts_v3.ptr, 0xFF, size_t(count) * sizeof(float), s));
            ck(g::memset_async(d_grp_v3.ptr, 0xFF, k::kMmvqIdsGroupBytes, s));
            p::metal_router_a10_route_desc_v3_set_override(1);
            const bool pub_ok = p::metal_router_a10_route_group_desc(
                d_logits.as(), c.experts, c.used, c.rows, c.in_scale, c.w_scale,
                d_ids_v3.as<int32_t>(), d_wts_v3.as(), d_grp_v3.ptr, s);
            p::metal_router_a10_route_desc_v3_set_override(-1);
            ck(g::stream_synchronize(s));
            const auto ids_p = d_ids_v3.read<int32_t>(size_t(count));
            const auto wts_p = d_wts_v3.read<float>(size_t(count));
            HostMmvqIdsGroup grp_p{};
            ck(g::memcpy_sync(&grp_p, d_grp_v3.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
            if (!pub_ok || ids_p != ids_v2 ||
                std::memcmp(wts_p.data(), wts_v2.data(), size_t(count) * sizeof(float)) != 0 ||
                std::memcmp(&grp_p, &grp_v2, sizeof(HostMmvqIdsGroup)) != 0) {
                std::printf("FAIL public metal_router_a10_route_group_desc(v3=1, %s): pub_ok=%d\n",
                            c.name.c_str(), int(pub_ok));
                ++bad;
            }
            ++checked;
        }
    }

    // ICB Graph capture & 3x bitwise replay for both r16 and r32 v3 kernels.
    for (int fc : {16, 32}) {
        const int rows = (fc == 16) ? 16 : 17;
        const int used = 8, experts = 256, count = rows * used;
        std::vector<float> lg(size_t(rows) * size_t(experts));
        for (float& v : lg) v = ndist(rng);
        Buffer d_logits(lg);
        Buffer d_ids(size_t(count) * sizeof(int32_t)), d_wts(size_t(count) * sizeof(float));
        Buffer d_grp(k::kMmvqIdsGroupBytes);

        ck(g::memset_async(d_ids.ptr, 0xFF, size_t(count) * sizeof(int32_t), s));
        ck(g::memset_async(d_wts.ptr, 0xFF, size_t(count) * sizeof(float), s));
        ck(g::memset_async(d_grp.ptr, 0xFF, k::kMmvqIdsGroupBytes, s));
        const bool e_ok = md::router_a10_route_group_desc_v3_raw(
            d_logits.as(), experts, used, rows, 1.0f, 0.0f,
            d_ids.as<int32_t>(), d_wts.as(), d_grp.ptr, s, 0);
        ck(g::stream_synchronize(s));
        const auto ref_ids = d_ids.read<int32_t>(size_t(count));
        const auto ref_wts = d_wts.read<float>(size_t(count));
        HostMmvqIdsGroup ref_grp{};
        ck(g::memcpy_sync(&ref_grp, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));

        ck(g::begin_capture(s));
        const bool cap_ok = md::router_a10_route_group_desc_v3_raw(
            d_logits.as(), experts, used, rows, 1.0f, 0.0f,
            d_ids.as<int32_t>(), d_wts.as(), d_grp.ptr, s, 0);
        g::Graph gr{};
        ck(g::end_capture(s, &gr));
        if (!e_ok || !cap_ok) {
            g::graph_destroy(gr);
            std::printf("FAIL route_group_desc_v3 ICB r%d: e_ok=%d cap_ok=%d\n", fc, int(e_ok), int(cap_ok));
            ++bad;
            continue;
        }
        g::GraphExec ex{};
        ck(g::graph_instantiate(&ex, gr));
        for (int rep = 0; rep < 3; ++rep) {
            ck(g::memset_async(d_ids.ptr, 0xFF, size_t(count) * sizeof(int32_t), s));
            ck(g::memset_async(d_wts.ptr, 0xFF, size_t(count) * sizeof(float), s));
            ck(g::memset_async(d_grp.ptr, 0xFF, k::kMmvqIdsGroupBytes, s));
            ck(g::graph_launch(ex, s));
            ck(g::stream_synchronize(s));
            const auto g_ids = d_ids.read<int32_t>(size_t(count));
            const auto g_wts = d_wts.read<float>(size_t(count));
            HostMmvqIdsGroup g_grp{};
            ck(g::memcpy_sync(&g_grp, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
            if (g_ids != ref_ids ||
                std::memcmp(g_wts.data(), ref_wts.data(), size_t(count) * sizeof(float)) != 0 ||
                std::memcmp(&g_grp, &ref_grp, sizeof(HostMmvqIdsGroup)) != 0) {
                std::printf("FAIL route_group_desc_v3 ICB r%d rep=%d: mismatch\n", fc, rep);
                ++bad;
            }
        }
        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
    }

    if (bad == 0) {
        std::printf("PASS poly_a10_route_group_desc_v3_{r16,r32} BIT-EXACT parity vs v2 "
                    "(%d runs over %zu cases: auto/r16/r32, public=%d, e255, scales, NaN/Inf, ICB 3x)\n",
                    checked, cases.size(), int(p::metal_router_a10_enabled()));
    }
    return bad;
}

std::vector<float> make_unit_rms_x(int rows, int n_embd, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x(size_t(rows) * size_t(n_embd));
    for (int r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (int c = 0; c < n_embd; ++c) {
            const float v = std::clamp(dist(rng), -3.0f, 3.0f);
            x[size_t(r) * size_t(n_embd) + size_t(c)] = v;
            sq += double(v) * double(v);
        }
        const float inv_rms = float(1.0 / std::sqrt(sq / double(n_embd) + 1e-12));
        for (int c = 0; c < n_embd; ++c) {
            x[size_t(r) * size_t(n_embd) + size_t(c)] *= inv_rms;
        }
    }
    return x;
}

void ref_router_shgate_f32(const std::vector<float>& w_gate_f32, const std::vector<float>& w_sh_gate,
                           const std::vector<float>& x, int n_embd, int n_expert, int rows,
                           std::vector<float>& rl_ref, std::vector<float>& sg_ref) {
    rl_ref.assign(size_t(rows) * size_t(n_expert), 0.0f);
    sg_ref.assign(size_t(rows), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x.data() + size_t(r) * size_t(n_embd);
        for (int e = 0; e < n_expert; ++e) {
            const float* wr = w_gate_f32.data() + size_t(e) * size_t(n_embd);
            double acc = 0.0;
            for (int c = 0; c < n_embd; ++c) acc += double(wr[c]) * double(xr[c]);
            rl_ref[size_t(r) * size_t(n_expert) + size_t(e)] = float(acc);
        }
        double acc_sh = 0.0;
        for (int c = 0; c < n_embd; ++c) acc_sh += double(w_sh_gate[size_t(c)]) * double(xr[c]);
        sg_ref[size_t(r)] = float(acc_sh);
    }
}

std::vector<int> topk_ids_row(const float* row, int n_expert, int k_top) {
    std::vector<int> idx(static_cast<size_t>(n_expert));
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k_top, idx.end(), [&](int a, int b) {
        if (row[a] != row[b]) return row[a] > row[b];
        return a < b;
    });
    idx.resize(static_cast<size_t>(k_top));
    return idx;
}

int test_apple10_policy() {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    // 1) A10=0 disables router_a10 & bitmap_sort with 0 scratch bytes.
    p::metal_dense_a10_set_override(0);
    p::metal_router_a10_set_override(-1);
    p::metal_router_a10_set_bitmap_sort_override(-1);
    expect(!p::metal_router_a10_enabled(), "dense_a10 override(0) must disable router_a10");
    expect(!p::metal_router_a10_bitmap_sort_enabled(), "dense_a10 override(0) must disable bitmap_sort");
    expect(!p::metal_router_a10_fits(30, 2048, 256, 8), "fits must be false when dense_a10 disabled");
    p::warm_router_a10_pipelines();
    expect(md::router_a10_scratch_allocated_bytes() == 0, "A10=0 warm_router_a10_pipelines must allocate 0 bytes");

    // 2) A10=1, ROUTER_A10=0 disables ONLY router_a10 (& bitmap_sort) with 0 scratch bytes.
    p::metal_dense_a10_set_override(1);
    p::metal_router_a10_set_override(0);
    expect(p::metal_dense_a10_enabled(), "dense_a10 override(1) must enable dense_a10");
    expect(!p::metal_router_a10_enabled(), "router_a10 override(0) must disable router_a10");
    expect(!p::metal_router_a10_bitmap_sort_enabled(), "router_a10 override(0) must disable bitmap_sort");
    expect(!p::metal_router_a10_fits(30, 2048, 256, 8), "fits must be false when router_a10 disabled");
    expect(!p::metal_router_a10_route_group_fits(256, 8, 8, 0, true, false, false),
           "route_group_fits must be false when router_a10 disabled");
    p::warm_router_a10_pipelines();
    expect(md::router_a10_scratch_allocated_bytes() == 0,
           "ROUTER_A10=0 warm_router_a10_pipelines must allocate 0 bytes");

    // 3) A10=1, ROUTER_A10=1 enables router_a10; BITMAP_SORT and V3 overrides toggle independently; optimize=false disables all.
    p::metal_router_a10_set_override(1);
    p::metal_router_a10_set_bitmap_sort_override(0);
    p::metal_router_a10_v3_set_override(0);
    expect(p::metal_router_a10_enabled(), "override(1) must enable router_a10 on Apple10");
    expect(!p::metal_router_a10_bitmap_sort_enabled(), "bitmap_sort override(0) must disable bitmap_sort");
    expect(!p::metal_router_a10_v3_enabled(), "v3 override(0) must disable router_a10 v3");
    p::metal_router_a10_v3_set_override(1);
    expect(p::metal_router_a10_v3_enabled(), "v3 override(1) must enable router_a10 v3 on Apple10");
    p::warm_router_a10_pipelines();
    expect(md::router_a10_scratch_allocated_bytes() == 0,
           "v3=1 warm_router_a10_pipelines must allocate 0 scratch bytes");
    p::metal_router_a10_set_bitmap_sort_override(1);
    expect(p::metal_router_a10_bitmap_sort_enabled(), "bitmap_sort override(1) must enable bitmap_sort");
    g::metal::set_optimize(false);
    expect(!p::metal_router_a10_enabled(), "optimize=false must disable router_a10");
    expect(!p::metal_router_a10_bitmap_sort_enabled(), "optimize=false must disable bitmap_sort");
    expect(!p::metal_router_a10_v3_enabled(), "optimize=false must disable router_a10 v3");
    g::metal::set_optimize(true);
    expect(p::metal_router_a10_enabled(), "optimize=true must re-enable router_a10");
    expect(p::metal_router_a10_bitmap_sort_enabled(), "optimize=true must re-enable bitmap_sort");
    expect(p::metal_router_a10_v3_enabled(), "optimize=true must re-enable router_a10 v3");
    p::metal_router_a10_set_bitmap_sort_override(-1);
    p::metal_router_a10_v3_set_override(-1);

    // 4) Split-K selection & eligibility boundaries (v1 default & v2 + SK override)
    p::metal_router_a10_set_v2_override(0);
    p::metal_router_a10_set_sk_override(0);
    expect(!p::metal_router_a10_v2_enabled(), "v2 override(0) must disable v2");
    expect(p::metal_router_a10_sk_setting() == 0, "sk override(0) must return 0");
    expect(p::metal_router_a10_select_sk(2048) == 4, "n_embd=2048 -> SK=4");
    expect(p::metal_router_a10_select_sk(4096) == 4, "n_embd=4096 -> SK=4");
    expect(p::metal_router_a10_select_sk(768) == 2, "n_embd=768 -> SK=2");
    expect(p::metal_router_a10_select_sk(256) == 2, "n_embd=256 -> SK=2");
    expect(p::metal_router_a10_select_sk(384) == 1, "n_embd=384 -> SK=1");
    expect(p::metal_router_a10_select_sk(128) == 1, "n_embd=128 -> SK=1");

    p::metal_router_a10_set_v2_override(1);
    expect(p::metal_router_a10_v2_enabled(), "v2 override(1) must enable v2 on Apple10");
    expect(p::metal_router_a10_select_sk(2048) == 1, "v2 auto SK must select 1");
    p::metal_router_a10_set_sk_override(2);
    expect(p::metal_router_a10_sk_setting() == 2, "sk override(2) must return 2");
    expect(p::metal_router_a10_select_sk(2048) == 2, "v2 SK=2 n_embd=2048 -> SK=2");
    expect(p::metal_router_a10_select_sk(384) == 1, "v2 SK=2 n_embd=384 -> fallback SK=1");
    p::metal_router_a10_set_sk_override(4);
    expect(p::metal_router_a10_select_sk(2048) == 4, "v2 SK=4 n_embd=2048 -> SK=4");
    p::metal_router_a10_set_sk_override(99);
    expect(p::metal_router_a10_sk_setting() == 0, "invalid SK override must clamp to 0");
    p::metal_router_a10_set_v2_override(-1);
    p::metal_router_a10_set_sk_override(-1);

    p::metal_a10_batch_r32_set_override(1);
    expect(p::metal_router_a10_fits(30, 2048, 256, 4), "BF16 2048x256 M=4 must fit");
    expect(p::metal_router_a10_fits(0, 4096, 512, 16), "F32 4096x512 M=16 must fit");
    expect(p::metal_router_a10_fits(30, 2048, 256, 20), "BF16 2048x256 M=20 must fit under A10_BATCH_R32");
    expect(p::metal_router_a10_fits(30, 2048, 256, 24), "BF16 2048x256 M=24 must fit under A10_BATCH_R32");
    expect(p::metal_router_a10_fits(0, 4096, 512, 32), "F32 4096x512 M=32 must fit under A10_BATCH_R32");
    expect(p::metal_router_a10_fits(30, 128, 1, 8), "BF16 128x1 M=8 must fit");
    // Default-OFF (mode 0) + STRATA_METAL_A10_SMALL_N mode 0/1/2/3 eligibility checks.
    p::metal_a10_small_n_set_override(0);
    expect(!p::metal_router_a10_fits(30, 2048, 256, 1), "mode 0: M=1 must be rejected");
    expect(!p::metal_router_a10_fits(30, 2048, 256, 2), "mode 0: M=2 must be rejected");
    expect(!p::metal_router_a10_fits(30, 2048, 256, 3), "mode 0: M=3 must be rejected");
    p::metal_a10_small_n_set_override(1);
    expect(!p::metal_router_a10_fits(30, 2048, 256, 1), "mode 1: M=1 must be rejected");
    expect(!p::metal_router_a10_fits(30, 2048, 256, 2), "mode 1: M=2 must be rejected");
    expect(!p::metal_router_a10_fits(30, 2048, 256, 3), "mode 1: M=3 must be rejected");
    expect(p::metal_router_a10_fits(30, 2048, 256, 4), "mode 1: M=4 must fit");
    p::metal_a10_small_n_set_override(2);
    expect(!p::metal_router_a10_fits(30, 2048, 256, 1), "mode 2: M=1 must be rejected");
    expect(p::metal_router_a10_fits(30, 2048, 256, 2), "mode 2: M=2 must fit");
    expect(p::metal_router_a10_fits(30, 2048, 256, 3), "mode 2: M=3 must fit");
    p::metal_a10_small_n_set_override(3);
    expect(p::metal_router_a10_fits(30, 2048, 256, 1), "mode 3: M=1 must fit");
    expect(p::metal_router_a10_fits(30, 2048, 256, 2), "mode 3: M=2 must fit");
    expect(p::metal_router_a10_fits(30, 2048, 256, 3), "mode 3: M=3 must fit");
    p::metal_a10_small_n_set_override(0);

    expect(!p::metal_router_a10_fits(8, 2048, 256, 8), "Q8_0 router must be rejected");
    expect(!p::metal_router_a10_fits(30, 2048, 256, 3), "M=3 must be rejected");
    expect(!p::metal_router_a10_fits(30, 2048, 256, 33), "M=33 must be rejected");
    expect(!p::metal_router_a10_fits(30, 2048, 513, 8), "n_expert=513 must be rejected");
    expect(!p::metal_router_a10_fits(30, 2048, 0, 8), "n_expert=0 must be rejected");
    expect(!p::metal_router_a10_fits(30, 192, 256, 8), "n_embd%128!=0 must be rejected");

    // A10_BATCH_R32=0 rollback reverts router_shgate cap to M<=16.
    p::metal_a10_batch_r32_set_override(0);
    expect(p::metal_router_a10_fits(30, 2048, 256, 16), "A10_BATCH_R32=0: M=16 must still fit");
    expect(!p::metal_router_a10_fits(30, 2048, 256, 17), "A10_BATCH_R32=0: M=17 must be rejected");
    expect(!p::metal_router_a10_fits(30, 2048, 256, 32), "A10_BATCH_R32=0: M=32 must be rejected");
    p::metal_a10_batch_r32_set_override(-1);

    expect(p::metal_router_a10_route_group_fits(256, 8, 32, 0, true, false, false), "e=256 k=8 r=32 must fit");
    expect(p::metal_router_a10_route_group_fits(64, 4, 1, 0, true, false, false), "e=64 k=4 r=1 must fit");
    expect(!p::metal_router_a10_route_group_fits(256, 8, 32, 1, true, false, false), "gate!=0 rejected");
    expect(!p::metal_router_a10_route_group_fits(256, 8, 32, 0, false, false, false), "norm=false rejected");
    expect(!p::metal_router_a10_route_group_fits(256, 8, 32, 0, true, true, false), "bias rejected");
    expect(!p::metal_router_a10_route_group_fits(256, 8, 32, 0, true, false, true), "escale rejected");
    expect(!p::metal_router_a10_route_group_fits(257, 8, 8, 0, true, false, false), "experts>256 rejected");
    expect(!p::metal_router_a10_route_group_fits(256, 16, 17, 0, true, false, false), "rows*used>256 rejected");
    expect(!p::metal_router_a10_route_group_fits(256, 8, 33, 0, true, false, false), "rows>32 rejected");

    p::metal_a10_small_n_set_override(-1);
    p::metal_dense_a10_set_override(-1);
    p::metal_router_a10_set_override(-1);
    if (bad == 0) std::printf("PASS Apple10 router_a10 policy, A10=0/ROUTER_A10=0 zero-VRAM, & eligibility checks\n");
    return bad;
}

struct ScopedRouterV2Sk {
    ScopedRouterV2Sk(int v2, int sk, int v3 = 0) {
        p::metal_router_a10_set_v2_override(v2);
        p::metal_router_a10_set_sk_override(sk);
        p::metal_router_a10_v3_set_override(v3);
    }
    ~ScopedRouterV2Sk() {
        p::metal_router_a10_set_v2_override(-1);
        p::metal_router_a10_set_sk_override(-1);
        p::metal_router_a10_v3_set_override(-1);
    }
};

// Clean-room 0-atomic, 0-scratch SIMT router_a10 v3 parity suite (runs LIVE on both M4 and Apple10!).
// Must run BEFORE v1 warms RouterA10Scratch on Apple10 to verify router_a10_scratch_allocated_bytes() == 0.
int test_router_shgate_v3_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    int total_checks = 0;
    float worst_rl_rel = 0.0f;
    float worst_sg_rel = 0.0f;

    struct Shape {
        int n_embd;
        int n_expert;
    };
    const Shape shapes[] = {
        {2048, 256},
        {2048, 128},
        {384, 64},
        {768, 64},
    };
    const int all_rows[] = {1, 4, 5, 8, 9, 12, 15, 16, 17, 20, 24, 31, 32};

    for (size_t si = 0; si < std::size(shapes); ++si) {
        const auto& sh = shapes[si];
        std::mt19937 rng(71000u + uint32_t(si * 137));
        std::normal_distribution<float> wdist(0.0f, 0.25f);

        std::vector<float> w_f32(size_t(sh.n_expert) * size_t(sh.n_embd));
        std::vector<uint16_t> w_bf16(w_f32.size());
        std::vector<float> w_bf16_as_f32(w_f32.size());
        for (size_t i = 0; i < w_f32.size(); ++i) {
            w_f32[i] = wdist(rng);
            w_bf16[i] = f32_to_bf16_rne(w_f32[i]);
            w_bf16_as_f32[i] = bf16_to_f32(w_bf16[i]);
        }
        std::vector<float> w_sh(static_cast<size_t>(sh.n_embd));
        for (float& v : w_sh) v = wdist(rng);

        Buffer d_w_f32(w_f32);
        Buffer d_w_bf16(w_bf16.size() * sizeof(uint16_t));
        d_w_bf16.put(w_bf16.data(), w_bf16.size() * sizeof(uint16_t));
        Buffer d_w_sh(w_sh);

        for (bool is_bf16 : {true, false}) {
            const void* wg_ptr = is_bf16 ? d_w_bf16.ptr : d_w_f32.ptr;
            for (int rows : all_rows) {
                auto x_host = make_unit_rms_x(rows, sh.n_embd, uint32_t(72000 + total_checks));
                std::vector<uint16_t> x_h16(x_host.size());
                for (size_t i = 0; i < x_host.size(); ++i) x_h16[i] = f32_to_f16(x_host[i]);

                std::vector<float> rl_ref, sg_ref;
                ref_router_shgate_f32(is_bf16 ? w_bf16_as_f32 : w_f32, w_sh, x_host,
                                      sh.n_embd, sh.n_expert, rows, rl_ref, sg_ref);

                Buffer d_x(x_host);
                Buffer d_xh(x_h16.size() * sizeof(uint16_t));
                d_xh.put(x_h16.data(), x_h16.size() * sizeof(uint16_t));
                Buffer d_rl_cur(size_t(rows) * size_t(sh.n_expert) * sizeof(float));
                Buffer d_sg_cur(size_t(rows) * sizeof(float));
                ck(g::memset_async(d_rl_cur.ptr, 0xFF, size_t(rows) * size_t(sh.n_expert) * sizeof(float), s));
                ck(g::memset_async(d_sg_cur.ptr, 0xFF, size_t(rows) * sizeof(float), s));
                p::q4_router_plus_shgate(wg_ptr, is_bf16, d_w_sh.as(), d_x.as(),
                                         d_rl_cur.as(), d_sg_cur.as(), sh.n_embd, sh.n_expert, rows, s);

                // Variant 0 (R_MAX=4 tiled) on all shapes & rows; variants 1..4 (K2/N1, N2/K4, R_MAX=8 tiled, R_MAX=16 tiled)
                // across representative shapes & multi-grid_y tiling boundaries (5, 9, 12, 16, 17, 24, 31, 32).
                const bool test_all_vars = (si == 0 || si == 2) &&
                                           (rows == 1 || rows == 4 || rows == 5 || rows == 8 || rows == 9 ||
                                            rows == 12 || rows == 16 || rows == 17 || rows == 24 || rows == 31 || rows == 32);
                const int max_var = test_all_vars ? 5 : 1;
                std::vector<float> rl_var0;
                std::vector<float> sg_var0;
                for (int var = 0; var < max_var; ++var) {
                    Buffer d_rl(size_t(rows) * size_t(sh.n_expert) * sizeof(float));
                    Buffer d_sg(size_t(rows) * sizeof(float));
                    ck(g::memset_async(d_rl.ptr, 0xFF, size_t(rows) * size_t(sh.n_expert) * sizeof(float), s));
                    ck(g::memset_async(d_sg.ptr, 0xFF, size_t(rows) * sizeof(float), s));
                    const bool ok = md::router_a10_shgate_v3_raw(
                        wg_ptr, is_bf16, d_w_sh.as(), d_xh.ptr, d_x.as(),
                        d_rl.as(), d_sg.as(), sh.n_embd, sh.n_expert, rows, s, var);
                    ck(g::stream_synchronize(s));
                    ++total_checks;
                    if (!ok) {
                        std::printf("FAIL router_shgate_v3(%s %dx%d M=%d var=%d): launch returned false\n",
                                    is_bf16 ? "bf16" : "f32", sh.n_embd, sh.n_expert, rows, var);
                        ++bad;
                        continue;
                    }
                    const auto rl_got = d_rl.read(size_t(rows) * size_t(sh.n_expert));
                    const auto sg_got = d_sg.read(size_t(rows));
                    const auto rl_cur = d_rl_cur.read(size_t(rows) * size_t(sh.n_expert));
                    const auto sg_cur = d_sg_cur.read(size_t(rows));

                    const auto st_rl = eval_l2_err(rl_got, rl_ref);
                    const auto st_sg = eval_l2_err(sg_got, sg_ref);
                    const auto st_cur_rl = eval_l2_err(rl_got, rl_cur);
                    const auto st_cur_sg = eval_l2_err(sg_got, sg_cur);
                    worst_rl_rel = std::max(worst_rl_rel, std::max(st_rl.rel_err, st_cur_rl.rel_err));
                    worst_sg_rel = std::max(worst_sg_rel, std::max(st_sg.rel_err, st_cur_sg.rel_err));

                    // Variants 0, 2, 3, 4 all use 128-thread sh_gate -> 0-ULP bit-identical sg_out across all grid_y tiles!
                    // Variants 0, 3, 4 all use K_SG=4 N=1 -> 0-ULP bit-identical rl_out across R_MAX=4/8/16 tiling!
                    bool sg_bit_ok = true;
                    bool rl_bit_ok = true;
                    if (var == 0) {
                        rl_var0 = rl_got;
                        sg_var0 = sg_got;
                    } else if (var == 2) {
                        sg_bit_ok = (std::memcmp(sg_got.data(), sg_var0.data(), size_t(rows) * sizeof(float)) == 0);
                    } else if (var == 3 || var == 4) {
                        sg_bit_ok = (std::memcmp(sg_got.data(), sg_var0.data(), size_t(rows) * sizeof(float)) == 0);
                        rl_bit_ok = (std::memcmp(rl_got.data(), rl_var0.data(), rl_var0.size() * sizeof(float)) == 0);
                    }
                    if (!st_rl.finite || st_rl.rel_err >= 2e-3f || st_cur_rl.rel_err >= 2e-3f ||
                        !st_sg.finite || st_sg.rel_err >= 1e-5f || st_cur_sg.rel_err >= 1e-5f ||
                        !sg_bit_ok || !rl_bit_ok) {
                        std::printf("FAIL router_shgate_v3(%s %dx%d M=%d var=%d): rl_rel=%.3e (vs_cur=%.3e) sg_rel=%.3e (vs_cur=%.3e) rl_0ulp=%d sg_0ulp=%d\n",
                                    is_bf16 ? "bf16" : "f32", sh.n_embd, sh.n_expert, rows, var,
                                    st_rl.rel_err, st_cur_rl.rel_err, st_sg.rel_err, st_cur_sg.rel_err,
                                    int(rl_bit_ok), int(sg_bit_ok));
                        ++bad;
                    }
                }
            }
        }
    }

    // Nullable w_sh_gate == nullptr (router-only) and xn == nullptr (FP16 x_h fallback) across rows={8, 24}.
    {
        constexpr int kNi = 2048, kNExp = 256;
        std::mt19937 rng(73101u);
        std::normal_distribution<float> wdist(0.0f, 0.25f);
        std::vector<uint16_t> w_bf16(size_t(kNExp) * size_t(kNi));
        std::vector<float> w_f32(w_bf16.size());
        std::vector<float> w_sh(static_cast<size_t>(kNi));
        for (size_t i = 0; i < w_bf16.size(); ++i) {
            w_bf16[i] = f32_to_bf16_rne(wdist(rng));
            w_f32[i] = bf16_to_f32(w_bf16[i]);
        }
        for (float& v : w_sh) v = wdist(rng);
        Buffer d_w(w_bf16.size() * sizeof(uint16_t));
        d_w.put(w_bf16.data(), w_bf16.size() * sizeof(uint16_t));
        Buffer d_wsh(w_sh);

        for (int rows : {8, 24}) {
            auto x_host = make_unit_rms_x(rows, kNi, uint32_t(73200 + rows));
            std::vector<uint16_t> x_h16(x_host.size());
            for (size_t i = 0; i < x_host.size(); ++i) x_h16[i] = f32_to_f16(x_host[i]);
            std::vector<float> rl_ref, sg_ref;
            ref_router_shgate_f32(w_f32, w_sh, x_host, kNi, kNExp, rows, rl_ref, sg_ref);
            Buffer d_xh(x_h16.size() * sizeof(uint16_t));
            d_xh.put(x_h16.data(), x_h16.size() * sizeof(uint16_t));
            Buffer d_rl(size_t(rows) * size_t(kNExp) * sizeof(float));
            Buffer d_sg(size_t(rows) * sizeof(float));

            // Router-only (w_sh_gate == nullptr, sg_out == nullptr)
            ck(g::memset_async(d_rl.ptr, 0xFF, size_t(rows) * size_t(kNExp) * sizeof(float), s));
            const bool ok_ro = md::router_a10_shgate_v3_raw(
                d_w.ptr, true, nullptr, d_xh.ptr, nullptr, d_rl.as(), nullptr, kNi, kNExp, rows, s, 0);
            ck(g::stream_synchronize(s));
            const auto st_ro = eval_l2_err(d_rl.read(rl_ref.size()), rl_ref);
            if (!ok_ro || !st_ro.finite || st_ro.rel_err >= 2e-3f) {
                std::printf("FAIL v3 router-only (M=%d): ok=%d rel=%.3e\n", rows, int(ok_ro), st_ro.rel_err);
                ++bad;
            }

            // FP16-only sh_gate (xn == nullptr)
            ck(g::memset_async(d_rl.ptr, 0xFF, size_t(rows) * size_t(kNExp) * sizeof(float), s));
            ck(g::memset_async(d_sg.ptr, 0xFF, size_t(rows) * sizeof(float), s));
            const bool ok_fp16 = md::router_a10_shgate_v3_raw(
                d_w.ptr, true, d_wsh.as(), d_xh.ptr, nullptr, d_rl.as(), d_sg.as(), kNi, kNExp, rows, s, 0);
            ck(g::stream_synchronize(s));
            const auto st_rl = eval_l2_err(d_rl.read(rl_ref.size()), rl_ref);
            const auto st_sg = eval_l2_err(d_sg.read(sg_ref.size()), sg_ref);
            if (!ok_fp16 || !st_rl.finite || st_rl.rel_err >= 2e-3f || !st_sg.finite || st_sg.rel_err >= 2e-3f) {
                std::printf("FAIL v3 fp16-only shgate (M=%d): ok=%d rl_rel=%.3e sg_rel=%.3e\n",
                            rows, int(ok_fp16), st_rl.rel_err, st_sg.rel_err);
                ++bad;
            }
            ++total_checks;
        }

        // 16-byte alignment guard: misaligned w_gate, x_h, w_sh_gate, or xn must return false cleanly.
        {
            auto x_host = make_unit_rms_x(8, kNi, 73999u);
            std::vector<uint16_t> x_h16(x_host.size());
            for (size_t i = 0; i < x_host.size(); ++i) x_h16[i] = f32_to_f16(x_host[i]);
            Buffer d_x(x_host);
            Buffer d_xh(x_h16.size() * sizeof(uint16_t));
            d_xh.put(x_h16.data(), x_h16.size() * sizeof(uint16_t));
            Buffer d_rl(size_t(8) * size_t(kNExp) * sizeof(float));
            Buffer d_sg(size_t(8) * sizeof(float));

            const auto* w_mis = static_cast<const uint8_t*>(d_w.ptr) + 2;
            const auto* xh_mis = static_cast<const uint8_t*>(d_xh.ptr) + 2;
            const auto* wsh_mis = reinterpret_cast<const float*>(static_cast<const uint8_t*>(d_wsh.ptr) + 4);
            const auto* xn_mis = reinterpret_cast<const float*>(static_cast<const uint8_t*>(d_x.ptr) + 4);
            const bool ok_w = md::router_a10_shgate_v3_raw(
                w_mis, true, d_wsh.as(), d_xh.ptr, d_x.as(), d_rl.as(), d_sg.as(), kNi, kNExp, 8, s, 0);
            const bool ok_xh = md::router_a10_shgate_v3_raw(
                d_w.ptr, true, d_wsh.as(), xh_mis, d_x.as(), d_rl.as(), d_sg.as(), kNi, kNExp, 8, s, 0);
            const bool ok_wsh = md::router_a10_shgate_v3_raw(
                d_w.ptr, true, wsh_mis, d_xh.ptr, d_x.as(), d_rl.as(), d_sg.as(), kNi, kNExp, 8, s, 0);
            const bool ok_xn = md::router_a10_shgate_v3_raw(
                d_w.ptr, true, d_wsh.as(), d_xh.ptr, xn_mis, d_rl.as(), d_sg.as(), kNi, kNExp, 8, s, 0);
            if (ok_w || ok_xh || ok_wsh || ok_xn) {
                std::printf("FAIL v3 alignment guard: expected all false, got w=%d xh=%d wsh=%d xn=%d\n",
                            int(ok_w), int(ok_xh), int(ok_wsh), int(ok_xn));
                ++bad;
            }
            ++total_checks;
        }
    }

    // 3x Metal ICB Graph replay (bitwise-identical to eager, 0xFF poisoned before every replay) for rows={12, 24}.
    {
        constexpr int kNi = 2048, kNExp = 256, kNUsed = 8;
        std::mt19937 rng(74001u);
        std::normal_distribution<float> wdist(0.0f, 0.25f);
        std::vector<uint16_t> w_bf16(size_t(kNExp) * size_t(kNi));
        for (uint16_t& b : w_bf16) b = f32_to_bf16_rne(wdist(rng));
        std::vector<float> w_sh(static_cast<size_t>(kNi));
        for (float& v : w_sh) v = wdist(rng);
        Buffer d_w(w_bf16.size() * sizeof(uint16_t));
        d_w.put(w_bf16.data(), w_bf16.size() * sizeof(uint16_t));
        Buffer d_wsh(w_sh);

        for (int rows : {12, 24}) {
            const int count = rows * kNUsed;
            auto x_host = make_unit_rms_x(rows, kNi, uint32_t(74100 + rows));
            std::vector<uint16_t> x_h16(x_host.size());
            for (size_t i = 0; i < x_host.size(); ++i) x_h16[i] = f32_to_f16(x_host[i]);
            Buffer d_x(x_host);
            Buffer d_xh(x_h16.size() * sizeof(uint16_t));
            d_xh.put(x_h16.data(), x_h16.size() * sizeof(uint16_t));
            Buffer d_rl(size_t(rows) * size_t(kNExp) * sizeof(float));
            Buffer d_sg(size_t(rows) * sizeof(float));
            Buffer d_ids(size_t(count) * sizeof(int32_t));
            Buffer d_wts(size_t(count) * sizeof(float));
            Buffer d_grp(k::kMmvqIdsGroupBytes);

            auto poison = [&]() {
                ck(g::memset_async(d_rl.ptr, 0xFF, size_t(rows) * size_t(kNExp) * sizeof(float), s));
                ck(g::memset_async(d_sg.ptr, 0xFF, size_t(rows) * sizeof(float), s));
                ck(g::memset_async(d_ids.ptr, 0xFF, size_t(count) * sizeof(int32_t), s));
                ck(g::memset_async(d_wts.ptr, 0xFF, size_t(count) * sizeof(float), s));
                ck(g::memset_async(d_grp.ptr, 0xFF, k::kMmvqIdsGroupBytes, s));
            };
            auto run_chain = [&]() -> bool {
                if (is_a10 && rows <= p::metal_a10_max_decode_rows()) {
                    p::metal_router_a10_v3_set_override(1);
                    const bool ok_sh = p::metal_router_a10_shgate(
                        d_w.ptr, true, d_wsh.as(), d_xh.ptr, d_x.as(),
                        d_rl.as(), d_sg.as(), kNi, kNExp, rows, s);
                    p::metal_router_a10_v3_set_override(-1);
                    if (!ok_sh) return false;
                } else {
                    if (!md::router_a10_shgate_v3_raw(
                            d_w.ptr, true, d_wsh.as(), d_xh.ptr, d_x.as(),
                            d_rl.as(), d_sg.as(), kNi, kNExp, rows, s, 0)) {
                        return false;
                    }
                }
                return md::router_a10_route_group_desc_v2_raw(
                    d_rl.as(), kNExp, kNUsed, rows, 1.0f, 0.0f,
                    d_ids.as<int32_t>(), d_wts.as(), d_grp.ptr, s);
            };

            poison();
            const bool eager_ok = run_chain();
            ck(g::stream_synchronize(s));
            if (!eager_ok) {
                std::printf("FAIL v3 graph_replay(M=%d): eager failed\n", rows);
                ++bad;
                continue;
            }
            const auto eager_rl = d_rl.read(size_t(rows) * size_t(kNExp));
            const auto eager_sg = d_sg.read(size_t(rows));
            const auto eager_ids = d_ids.read<int32_t>(size_t(count));
            const auto eager_wts = d_wts.read(size_t(count));
            HostMmvqIdsGroup eager_grp{};
            ck(g::memcpy_sync(&eager_grp, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));

            ck(g::begin_capture(s));
            const bool cap_ok = run_chain();
            g::Graph gr{};
            ck(g::end_capture(s, &gr));
            if (!cap_ok) {
                g::graph_destroy(gr);
                std::printf("FAIL v3 graph_replay(M=%d): capture failed\n", rows);
                ++bad;
                continue;
            }
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));
            for (int rep = 0; rep < 3; ++rep) {
                poison();
                ck(g::graph_launch(ex, s));
                ck(g::stream_synchronize(s));
                const auto got_rl = d_rl.read(size_t(rows) * size_t(kNExp));
                const auto got_sg = d_sg.read(size_t(rows));
                const auto got_ids = d_ids.read<int32_t>(size_t(count));
                const auto got_wts = d_wts.read(size_t(count));
                HostMmvqIdsGroup got_grp{};
                ck(g::memcpy_sync(&got_grp, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
                if (std::memcmp(got_rl.data(), eager_rl.data(), eager_rl.size() * sizeof(float)) != 0 ||
                    std::memcmp(got_sg.data(), eager_sg.data(), eager_sg.size() * sizeof(float)) != 0 ||
                    got_ids != eager_ids ||
                    std::memcmp(got_wts.data(), eager_wts.data(), eager_wts.size() * sizeof(float)) != 0 ||
                    std::memcmp(&got_grp, &eager_grp, sizeof(HostMmvqIdsGroup)) != 0) {
                    std::printf("FAIL v3 graph_replay(M=%d) rep=%d: diverged from eager\n", rows, rep);
                    ++bad;
                }
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }
    }

    if (md::router_a10_scratch_allocated_bytes() != 0u) {
        std::printf("FAIL router_shgate_v3: scratch_allocated_bytes=%zu (expected 0)\n",
                    md::router_a10_scratch_allocated_bytes());
        ++bad;
    }

    if (bad == 0) {
        std::printf("PASS router_shgate_v3 SIMT parity, nullable/FP16-only shgate, 3x ICB replay & 0 B scratch "
                    "(%d checks, rows=1..32, 4 shapes x BF16/F32, worst rl_rel=%.3e sg_rel=%.3e)\n",
                    total_checks, worst_rl_rel, worst_sg_rel);
    }
    return bad;
}

int test_apple10_router_shgate_parity(g::Stream s) {
    ScopedRouterV2Sk v1_guard(0, 0);
    struct Shape {
        int n_embd;
        int n_expert;
        int sk_explicit;  // 0 = auto via metal_router_a10_shgate
    };
    const Shape shapes[] = {
        {2048, 256, 0},
        {2048, 64, 0},
        {2048, 70, 0},  // non-multiple-of-16 expert count
        {4096, 256, 0},
        {2048, 256, 1},
        {2048, 256, 2},
        {2048, 256, 4},
        {384, 64, 0},   // auto SK=1
        {768, 64, 0},   // auto SK=2
    };

    int bad = 0;
    int total_checks = 0;
    float worst_rl_rel = 0.0f;
    float worst_sg_rel = 0.0f;
    int top8_checked_rows = 0;
    int top8_exact_rows = 0;

    for (size_t si = 0; si < std::size(shapes); ++si) {
        const auto& sh = shapes[si];
        std::mt19937 rng(31000u + uint32_t(si * 131));
        std::normal_distribution<float> wdist(0.0f, 0.25f);

        std::vector<float> w_f32(size_t(sh.n_expert) * size_t(sh.n_embd));
        std::vector<uint16_t> w_bf16(w_f32.size());
        std::vector<float> w_bf16_as_f32(w_f32.size());
        for (size_t i = 0; i < w_f32.size(); ++i) {
            w_f32[i] = wdist(rng);
            w_bf16[i] = f32_to_bf16_rne(w_f32[i]);
            w_bf16_as_f32[i] = bf16_to_f32(w_bf16[i]);
        }
        std::vector<float> w_sh(static_cast<size_t>(sh.n_embd));
        for (float& v : w_sh) v = wdist(rng);

        Buffer d_w_f32(w_f32);
        Buffer d_w_bf16(w_bf16.size() * sizeof(uint16_t));
        d_w_bf16.put(w_bf16.data(), w_bf16.size() * sizeof(uint16_t));
        Buffer d_w_sh(w_sh);

        for (bool is_bf16 : {true, false}) {
            for (int rows : {4, 8, 12, 15, 16, 20, 24, 32}) {
                if (rows > p::metal_a10_max_decode_rows()) continue;
                // Keep shape matrix compact on smaller aux shapes while testing all rows on primary Qwen4 shapes.
                if (si >= 4 && rows != 4 && rows != 12 && rows != 16 && rows != 24 && rows != 32) continue;

                auto x_host = make_unit_rms_x(rows, sh.n_embd, uint32_t(41000 + total_checks));
                std::vector<float> rl_ref, sg_ref;
                ref_router_shgate_f32(is_bf16 ? w_bf16_as_f32 : w_f32, w_sh, x_host,
                                      sh.n_embd, sh.n_expert, rows, rl_ref, sg_ref);

                Buffer d_x(x_host);
                Buffer d_rl_got(size_t(rows) * size_t(sh.n_expert) * sizeof(float));
                Buffer d_sg_got(size_t(rows) * sizeof(float));
                Buffer d_rl_cur(size_t(rows) * size_t(sh.n_expert) * sizeof(float));
                Buffer d_sg_cur(size_t(rows) * sizeof(float));

                // 0xFF NaN poison outputs
                ck(g::memset_async(d_rl_got.ptr, 0xFF, size_t(rows) * size_t(sh.n_expert) * sizeof(float), s));
                ck(g::memset_async(d_sg_got.ptr, 0xFF, size_t(rows) * sizeof(float), s));
                ck(g::memset_async(d_rl_cur.ptr, 0xFF, size_t(rows) * size_t(sh.n_expert) * sizeof(float), s));
                ck(g::memset_async(d_sg_cur.ptr, 0xFF, size_t(rows) * sizeof(float), s));

                void* xh = p::metal_dense_a10_to_half(d_x.as(), sh.n_embd, rows, s, false);
                bool ok = false;
                if (xh) {
                    const void* wg_ptr = is_bf16 ? d_w_bf16.ptr : d_w_f32.ptr;
                    if (sh.sk_explicit > 0) {
                        ok = md::router_a10_shgate_sk_raw(wg_ptr, is_bf16, d_w_sh.as(), xh, d_x.as(),
                                                          d_rl_got.as(), d_sg_got.as(),
                                                          sh.n_embd, sh.n_expert, rows, sh.sk_explicit, s);
                    } else {
                        ok = p::metal_router_a10_shgate(wg_ptr, is_bf16, d_w_sh.as(), xh, d_x.as(),
                                                        d_rl_got.as(), d_sg_got.as(),
                                                        sh.n_embd, sh.n_expert, rows, s);
                    }
                }
                p::q4_router_plus_shgate(is_bf16 ? d_w_bf16.ptr : d_w_f32.ptr, is_bf16,
                                         d_w_sh.as(), d_x.as(), d_rl_cur.as(), d_sg_cur.as(),
                                         sh.n_embd, sh.n_expert, rows, s);
                ck(g::stream_synchronize(s));
                ++total_checks;

                if (!ok) {
                    std::printf("FAIL router_shgate(%s %dx%d M=%d sk=%d): dispatch returned false\n",
                                is_bf16 ? "bf16" : "f32", sh.n_embd, sh.n_expert, rows, sh.sk_explicit);
                    ++bad;
                    continue;
                }

                auto rl_got = d_rl_got.read(size_t(rows) * size_t(sh.n_expert));
                auto sg_got = d_sg_got.read(size_t(rows));
                auto rl_cur = d_rl_cur.read(size_t(rows) * size_t(sh.n_expert));
                auto sg_cur = d_sg_cur.read(size_t(rows));

                const auto st_rl = eval_l2_err(rl_got, rl_ref);
                const auto st_sg = eval_l2_err(sg_got, sg_ref);
                const auto st_cur_rl = eval_l2_err(rl_got, rl_cur);
                const auto st_cur_sg = eval_l2_err(sg_got, sg_cur);
                worst_rl_rel = std::max(worst_rl_rel, std::max(st_rl.rel_err, st_cur_rl.rel_err));
                worst_sg_rel = std::max(worst_sg_rel, std::max(st_sg.rel_err, st_cur_sg.rel_err));

                if (!st_rl.finite || st_rl.rel_err >= 2e-3f || st_cur_rl.rel_err >= 2e-3f ||
                    !st_sg.finite || st_sg.rel_err >= 1e-5f || st_cur_sg.rel_err >= 1e-5f) {
                    std::printf("FAIL router_shgate(%s %dx%d M=%d sk=%d): rl_rel=%.3e (vs_cur=%.3e) sg_rel=%.3e (vs_cur=%.3e)\n",
                                is_bf16 ? "bf16" : "f32", sh.n_embd, sh.n_expert, rows, sh.sk_explicit,
                                st_rl.rel_err, st_cur_rl.rel_err, st_sg.rel_err, st_cur_sg.rel_err);
                    ++bad;
                }

                // Check top-8 overlap on rows where expert logits are well separated.
                if (sh.n_expert >= 64) {
                    for (int r = 0; r < rows; ++r) {
                        auto top_ref = topk_ids_row(rl_ref.data() + size_t(r) * sh.n_expert, sh.n_expert, 8);
                        auto top_got = topk_ids_row(rl_got.data() + size_t(r) * sh.n_expert, sh.n_expert, 8);
                        ++top8_checked_rows;
                        if (top_ref == top_got) ++top8_exact_rows;
                    }
                }
            }
        }
    }

    // Also verify router-only mode (w_sh_gate == nullptr, sg_out == nullptr) and x_h-only shgate (xn == nullptr)
    // across both single-tile (rows=8) and dual-tile (rows=24) geometries.
    for (int rows : {8, 24}) {
        if (rows > p::metal_a10_max_decode_rows()) continue;
        const int n_embd = 2048, n_expert = 256;
        std::mt19937 rng(91234u);
        std::normal_distribution<float> wdist(0.0f, 0.25f);
        std::vector<uint16_t> w_bf16(size_t(n_expert) * size_t(n_embd));
        std::vector<float> w_f32(w_bf16.size());
        std::vector<float> w_sh(static_cast<size_t>(n_embd));
        for (size_t i = 0; i < w_bf16.size(); ++i) {
            w_bf16[i] = f32_to_bf16_rne(wdist(rng));
            w_f32[i] = bf16_to_f32(w_bf16[i]);
        }
        for (float& v : w_sh) v = wdist(rng);
        auto x_host = make_unit_rms_x(rows, n_embd, 91235u);
        std::vector<float> rl_ref, sg_ref;
        ref_router_shgate_f32(w_f32, w_sh, x_host, n_embd, n_expert, rows, rl_ref, sg_ref);

        Buffer d_w(w_bf16.size() * sizeof(uint16_t));
        d_w.put(w_bf16.data(), w_bf16.size() * sizeof(uint16_t));
        Buffer d_wsh(w_sh);
        Buffer d_x(x_host);
        Buffer d_rl(size_t(rows) * size_t(n_expert) * sizeof(float));
        Buffer d_sg(size_t(rows) * sizeof(float));

        // Router-only (nullable w_sh_gate & sg_out)
        ck(g::memset_async(d_rl.ptr, 0xFF, size_t(rows) * size_t(n_expert) * sizeof(float), s));
        void* xh = p::metal_dense_a10_to_half(d_x.as(), n_embd, rows, s, false);
        const bool ok1 = xh && p::metal_router_a10_shgate(d_w.ptr, true, nullptr, xh, nullptr,
                                                          d_rl.as(), nullptr, n_embd, n_expert, rows, s);
        ck(g::stream_synchronize(s));
        auto st1 = eval_l2_err(d_rl.read(rl_ref.size()), rl_ref);
        if (!ok1 || !st1.finite || st1.rel_err >= 2e-3f) {
            std::printf("FAIL router-only mode: ok=%d rel=%.3e\n", int(ok1), st1.rel_err);
            ++bad;
        }

        // x_h-only shgate (xn == nullptr -> FP16 x_h fallback for w_sh_gate)
        ck(g::memset_async(d_rl.ptr, 0xFF, size_t(rows) * size_t(n_expert) * sizeof(float), s));
        ck(g::memset_async(d_sg.ptr, 0xFF, size_t(rows) * sizeof(float), s));
        const bool ok2 = xh && p::metal_router_a10_shgate(d_w.ptr, true, d_wsh.as(), xh, nullptr,
                                                          d_rl.as(), d_sg.as(), n_embd, n_expert, rows, s);
        ck(g::stream_synchronize(s));
        auto st2_rl = eval_l2_err(d_rl.read(rl_ref.size()), rl_ref);
        auto st2_sg = eval_l2_err(d_sg.read(sg_ref.size()), sg_ref);
        if (!ok2 || !st2_rl.finite || st2_rl.rel_err >= 2e-3f || !st2_sg.finite || st2_sg.rel_err >= 2e-3f) {
            std::printf("FAIL x_h-only shgate mode: ok=%d rl_rel=%.3e sg_rel=%.3e\n",
                        int(ok2), st2_rl.rel_err, st2_sg.rel_err);
            ++bad;
        }
        ++total_checks;
    }

    if (top8_checked_rows > 0 && double(top8_exact_rows) / double(top8_checked_rows) < 0.90) {
        std::printf("FAIL router_shgate top-8 match rate too low: %d/%d\n", top8_exact_rows, top8_checked_rows);
        ++bad;
    }
    if (bad == 0) {
        std::printf("PASS Apple10 poly_a10_router_shgate_{bf16,f32} parity (%d cases, SK=1/2/4, 0xFF poison): "
                    "worst rl_rel=%.3e sg_rel=%.3e top8=%d/%d\n",
                    total_checks, worst_rl_rel, worst_sg_rel, top8_exact_rows, top8_checked_rows);
    }
    return bad;
}

int test_apple10_small_n_router_parity(g::Stream s) {
    int bad = 0;
    int total_checks = 0;
    float worst_rl_rel = 0.0f;
    float worst_sg_rel = 0.0f;

    const int n_embd = 2048;
    const int n_expert = 256;
    std::mt19937 rng(61042u);
    std::normal_distribution<float> wdist(0.0f, 0.25f);
    std::vector<float> w_f32(size_t(n_expert) * size_t(n_embd));
    std::vector<uint16_t> w_bf16(w_f32.size());
    std::vector<float> w_bf16_as_f32(w_f32.size());
    for (size_t i = 0; i < w_f32.size(); ++i) {
        w_f32[i] = wdist(rng);
        w_bf16[i] = f32_to_bf16_rne(w_f32[i]);
        w_bf16_as_f32[i] = bf16_to_f32(w_bf16[i]);
    }
    std::vector<float> w_sh(static_cast<size_t>(n_embd));
    for (float& v : w_sh) v = wdist(rng);

    Buffer d_w_f32(w_f32);
    Buffer d_w_bf16(w_bf16.size() * sizeof(uint16_t));
    d_w_bf16.put(w_bf16.data(), w_bf16.size() * sizeof(uint16_t));
    Buffer d_w_sh(w_sh);

    struct PathCfg {
        const char* name;
        int v2;
        int sk;
        int v3;
    };
    const PathCfg cfgs[] = {
        {"v1_auto", 0, 0, 0},
        {"v2_sk1",  1, 1, 0},
        {"v2_sk2",  1, 2, 0},
        {"v3_simt", 0, 0, 1},
    };

    // Verify mode=2 rejects rows=1 while mode=3 accepts rows=1..3 through metal_router_a10_shgate.
    p::metal_a10_small_n_set_override(2);
    {
        auto x1 = make_unit_rms_x(1, n_embd, 61099u);
        Buffer d_x1(x1), d_rl1(size_t(n_expert) * sizeof(float)), d_sg1(sizeof(float));
        void* xh1 = p::metal_dense_a10_to_half(d_x1.as(), n_embd, 1, s, false);
        if (xh1 && p::metal_router_a10_shgate(d_w_bf16.ptr, true, d_w_sh.as(), xh1, d_x1.as(),
                                              d_rl1.as(), d_sg1.as(), n_embd, n_expert, 1, s)) {
            std::printf("FAIL small_n router: mode 2 must reject rows=1 in metal_router_a10_shgate\n");
            ++bad;
        }
        ck(g::stream_synchronize(s));
    }

    p::metal_a10_small_n_set_override(3);
    for (const auto& cfg : cfgs) {
        ScopedRouterV2Sk path_guard(cfg.v2, cfg.sk, cfg.v3);
        for (bool is_bf16 : {true, false}) {
            for (int rows : {1, 2, 3}) {
                auto x_host = make_unit_rms_x(rows, n_embd, uint32_t(62000 + total_checks));
                std::vector<float> rl_ref, sg_ref;
                ref_router_shgate_f32(is_bf16 ? w_bf16_as_f32 : w_f32, w_sh, x_host,
                                      n_embd, n_expert, rows, rl_ref, sg_ref);

                Buffer d_x(x_host);
                Buffer d_rl(size_t(rows) * size_t(n_expert) * sizeof(float));
                Buffer d_sg(size_t(rows) * sizeof(float));
                ck(g::memset_async(d_rl.ptr, 0xFF, size_t(rows) * size_t(n_expert) * sizeof(float), s));
                ck(g::memset_async(d_sg.ptr, 0xFF, size_t(rows) * sizeof(float), s));

                void* xh = p::metal_dense_a10_to_half(d_x.as(), n_embd, rows, s, false);
                const void* wg_ptr = is_bf16 ? d_w_bf16.ptr : d_w_f32.ptr;
                const bool ok = xh && p::metal_router_a10_shgate(wg_ptr, is_bf16, d_w_sh.as(), xh, d_x.as(),
                                                                 d_rl.as(), d_sg.as(), n_embd, n_expert, rows, s);
                ck(g::stream_synchronize(s));
                ++total_checks;
                if (!ok) {
                    std::printf("FAIL small_n router(%s %s M=%d): dispatch returned false\n",
                                cfg.name, is_bf16 ? "bf16" : "f32", rows);
                    ++bad;
                    continue;
                }
                const auto st_rl = eval_l2_err(d_rl.read(rl_ref.size()), rl_ref);
                const auto st_sg = eval_l2_err(d_sg.read(sg_ref.size()), sg_ref);
                worst_rl_rel = std::max(worst_rl_rel, st_rl.rel_err);
                worst_sg_rel = std::max(worst_sg_rel, st_sg.rel_err);
                if (!st_rl.finite || st_rl.rel_err >= 2e-3f || !st_sg.finite || st_sg.rel_err >= 1e-5f) {
                    std::printf("FAIL small_n router(%s %s M=%d): rl_rel=%.3e sg_rel=%.3e\n",
                                cfg.name, is_bf16 ? "bf16" : "f32", rows, st_rl.rel_err, st_sg.rel_err);
                    ++bad;
                }
            }
        }
    }
    p::metal_a10_small_n_set_override(-1);

    if (bad == 0) {
        std::printf("PASS Apple10 router_a10 small_n parity (M=1..3 across v1/v2/v3, bf16/f32): "
                    "%d cases, worst rl_rel=%.3e sg_rel=%.3e\n",
                    total_checks, worst_rl_rel, worst_sg_rel);
    }
    return bad;
}

int test_apple10_splitk_stress_1000(g::Stream s) {
    ScopedRouterV2Sk v1_guard(0, 0);
    constexpr int kNi = 2048, kNExp = 256, kSlots = 4, kIters = 1000;
    std::mt19937 rng(77701u);
    std::normal_distribution<float> wdist(0.0f, 0.25f);

    std::vector<uint16_t> w_bf16(size_t(kNExp) * size_t(kNi));
    for (uint16_t& b : w_bf16) b = f32_to_bf16_rne(wdist(rng));
    std::vector<float> w_sh(static_cast<size_t>(kNi));
    for (float& v : w_sh) v = wdist(rng);

    Buffer d_w(w_bf16.size() * sizeof(uint16_t));
    d_w.put(w_bf16.data(), w_bf16.size() * sizeof(uint16_t));
    Buffer d_wsh(w_sh);

    int bad = 0;
    for (int kRows : {12, 24}) {
        if (kRows > p::metal_a10_max_decode_rows()) continue;
        std::vector<std::unique_ptr<Buffer>> d_x(kSlots), d_xh(kSlots), d_rl(kSlots), d_sg(kSlots);
        std::vector<std::vector<float>> ref_rl(kSlots), ref_sg(kSlots);

        for (int i = 0; i < kSlots; ++i) {
            auto xh_host = make_unit_rms_x(kRows, kNi, uint32_t(88000 + kRows * 16 + i));
            d_x[size_t(i)] = std::make_unique<Buffer>(xh_host);
            d_xh[size_t(i)] = std::make_unique<Buffer>(size_t(kRows) * size_t(kNi) * sizeof(uint16_t));
            d_rl[size_t(i)] = std::make_unique<Buffer>(size_t(kRows) * size_t(kNExp) * sizeof(float));
            d_sg[size_t(i)] = std::make_unique<Buffer>(size_t(kRows) * sizeof(float));
            md::dense_a10_f32_to_half_raw(d_x[size_t(i)]->as(), d_xh[size_t(i)]->ptr, kRows * kNi, s);

            // Capture single-shot golden baseline per slot
            ck(g::memset_async(d_rl[size_t(i)]->ptr, 0xFF, size_t(kRows) * size_t(kNExp) * sizeof(float), s));
            ck(g::memset_async(d_sg[size_t(i)]->ptr, 0xFF, size_t(kRows) * sizeof(float), s));
            if (!p::metal_router_a10_shgate(d_w.ptr, true, d_wsh.as(), d_xh[size_t(i)]->ptr, d_x[size_t(i)]->as(),
                                            d_rl[size_t(i)]->as(), d_sg[size_t(i)]->as(), kNi, kNExp, kRows, s)) {
                std::printf("FAIL splitk_stress_1000(rows=%d): baseline dispatch failed\n", kRows);
                return 1;
            }
            ck(g::stream_synchronize(s));
            ref_rl[size_t(i)] = d_rl[size_t(i)]->read(size_t(kRows) * size_t(kNExp));
            ref_sg[size_t(i)] = d_sg[size_t(i)]->read(size_t(kRows));
        }

        // 1000 back-to-back dispatches WITHOUT ANY host sync!
        for (int i = 0; i < kSlots; ++i) {
            ck(g::memset_async(d_rl[size_t(i)]->ptr, 0xFF, size_t(kRows) * size_t(kNExp) * sizeof(float), s));
            ck(g::memset_async(d_sg[size_t(i)]->ptr, 0xFF, size_t(kRows) * sizeof(float), s));
        }
        for (int it = 0; it < kIters; ++it) {
            const size_t sl = size_t(it % kSlots);
            if (!p::metal_router_a10_shgate(d_w.ptr, true, d_wsh.as(), d_xh[sl]->ptr, d_x[sl]->as(),
                                            d_rl[sl]->as(), d_sg[sl]->as(), kNi, kNExp, kRows, s)) {
                std::printf("FAIL splitk_stress_1000(rows=%d): iter %d dispatch failed\n", kRows, it);
                return 1;
            }
        }
        ck(g::stream_synchronize(s));

        for (int i = 0; i < kSlots; ++i) {
            auto got_rl = d_rl[size_t(i)]->read(size_t(kRows) * size_t(kNExp));
            auto got_sg = d_sg[size_t(i)]->read(size_t(kRows));
            if (std::memcmp(got_rl.data(), ref_rl[size_t(i)].data(), got_rl.size() * sizeof(float)) != 0 ||
                std::memcmp(got_sg.data(), ref_sg[size_t(i)].data(), got_sg.size() * sizeof(float)) != 0) {
                std::printf("FAIL splitk_stress_1000(rows=%d): slot %d output diverged from deterministic baseline\n",
                            kRows, i);
                ++bad;
            }
        }

        const size_t n_cnt = p::metal_a10_batch_r32_enabled() ? 64u : 32u;
        uint32_t counters[64]{};
        if (!md::router_a10_read_tile_arrive(counters, n_cnt)) {
            std::printf("FAIL splitk_stress_1000(rows=%d): unable to read tile_arrive counters\n", kRows);
            ++bad;
        } else {
            for (size_t t = 0; t < n_cnt; ++t) {
                if (counters[t] != 0u) {
                    std::printf("FAIL splitk_stress_1000(rows=%d): tile_arrive[%zu] = %u (expected 0)\n",
                                kRows, t, counters[t]);
                    ++bad;
                }
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS Apple10 1000-iter Split-K coherence stress (rows=12 & 24, 0 host syncs, bitwise deterministic, all 64 tile_arrive == 0)\n");
    }
    return bad;
}

int test_apple10_graph_replay(g::Stream s) {
    ScopedRouterV2Sk v1_guard(0, 0);
    constexpr int kNi = 2048, kNExp = 256, kNUsed = 8, kRows = 12, kCount = kRows * kNUsed;
    std::mt19937 rng(55501u);
    std::normal_distribution<float> wdist(0.0f, 0.25f);

    std::vector<uint16_t> w_bf16(size_t(kNExp) * size_t(kNi));
    for (uint16_t& b : w_bf16) b = f32_to_bf16_rne(wdist(rng));
    std::vector<float> w_sh(static_cast<size_t>(kNi));
    for (float& v : w_sh) v = wdist(rng);
    auto x_host = make_unit_rms_x(kRows, kNi, 55502u);

    Buffer d_w(w_bf16.size() * sizeof(uint16_t));
    d_w.put(w_bf16.data(), w_bf16.size() * sizeof(uint16_t));
    Buffer d_wsh(w_sh);
    Buffer d_x(x_host);
    Buffer d_rl(size_t(kRows) * size_t(kNExp) * sizeof(float));
    Buffer d_sg(size_t(kRows) * sizeof(float));
    Buffer d_ids(size_t(kCount) * sizeof(int32_t));
    Buffer d_wts(size_t(kCount) * sizeof(float));
    Buffer d_grp(k::kMmvqIdsGroupBytes);

    auto poison = [&]() {
        ck(g::memset_async(d_rl.ptr, 0xFF, size_t(kRows) * size_t(kNExp) * sizeof(float), s));
        ck(g::memset_async(d_sg.ptr, 0xFF, size_t(kRows) * sizeof(float), s));
        ck(g::memset_async(d_ids.ptr, 0xFF, size_t(kCount) * sizeof(int32_t), s));
        ck(g::memset_async(d_wts.ptr, 0xFF, size_t(kCount) * sizeof(float), s));
        ck(g::memset_async(d_grp.ptr, 0xFF, k::kMmvqIdsGroupBytes, s));
    };

    auto run_chain = [&]() -> bool {
        void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, kRows, s, false);
        if (!xh) return false;
        if (!p::metal_router_a10_shgate(d_w.ptr, true, d_wsh.as(), xh, d_x.as(),
                                        d_rl.as(), d_sg.as(), kNi, kNExp, kRows, s)) {
            return false;
        }
        return p::metal_router_a10_route_group_desc(d_rl.as(), kNExp, kNUsed, kRows, 1.0f, 0.0f,
                                                    d_ids.as<int32_t>(), d_wts.as(), d_grp.ptr, s);
    };

    // Eager baseline
    poison();
    if (!run_chain()) {
        std::printf("FAIL graph_replay: eager chain failed\n");
        return 1;
    }
    ck(g::stream_synchronize(s));
    auto eager_rl = d_rl.read(size_t(kRows) * size_t(kNExp));
    auto eager_sg = d_sg.read(size_t(kRows));
    auto eager_ids = d_ids.read<int32_t>(size_t(kCount));
    auto eager_wts = d_wts.read(size_t(kCount));
    HostMmvqIdsGroup eager_grp{};
    ck(g::memcpy_sync(&eager_grp, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
    if (verify_group_invariants(eager_grp, eager_ids) != "OK") {
        std::printf("FAIL graph_replay: eager group invariants failed\n");
        return 1;
    }

    // Capture into Metal ICB Graph
    ck(g::begin_capture(s));
    const bool cap_ok = run_chain();
    g::Graph gr{};
    ck(g::end_capture(s, &gr));
    if (!cap_ok) {
        g::graph_destroy(gr);
        std::printf("FAIL graph_replay: capture failed\n");
        return 1;
    }
    g::GraphExec ex{};
    ck(g::graph_instantiate(&ex, gr));

    int bad = 0;
    for (int rep = 0; rep < 3; ++rep) {
        poison();
        ck(g::graph_launch(ex, s));
        ck(g::stream_synchronize(s));
        auto got_rl = d_rl.read(size_t(kRows) * size_t(kNExp));
        auto got_sg = d_sg.read(size_t(kRows));
        auto got_ids = d_ids.read<int32_t>(size_t(kCount));
        auto got_wts = d_wts.read(size_t(kCount));
        HostMmvqIdsGroup got_grp{};
        ck(g::memcpy_sync(&got_grp, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
        if (std::memcmp(got_rl.data(), eager_rl.data(), eager_rl.size() * sizeof(float)) != 0 ||
            std::memcmp(got_sg.data(), eager_sg.data(), eager_sg.size() * sizeof(float)) != 0 ||
            got_ids != eager_ids ||
            std::memcmp(got_wts.data(), eager_wts.data(), eager_wts.size() * sizeof(float)) != 0 ||
            std::memcmp(&got_grp, &eager_grp, sizeof(HostMmvqIdsGroup)) != 0) {
            std::printf("FAIL graph_replay rep=%d: output not bitwise identical to eager\n", rep);
            ++bad;
        }
    }

    uint32_t counters[32]{};
    if (!md::router_a10_read_tile_arrive(counters, 32)) {
        std::printf("FAIL graph_replay: unable to read tile_arrive counters\n");
        ++bad;
    } else {
        for (int t = 0; t < 32; ++t) {
            if (counters[t] != 0u) {
                std::printf("FAIL graph_replay: tile_arrive[%d] = %u (expected 0)\n", t, counters[t]);
                ++bad;
            }
        }
    }

    g::graph_exec_destroy(ex);
    g::graph_destroy(gr);
    if (bad == 0) {
        std::printf("PASS Apple10 ICB Graph capture & 3x replay (router_shgate + route_group_desc bitwise identical, tile_arrive == 0)\n");
    }
    return bad;
}

int test_apple10_router_shgate_v2_parity(g::Stream s) {
    ScopedRouterV2Sk v2_guard(1, 0);
    int bad = 0;
    int total_checks = 0;
    float worst_rl_rel = 0.0f;
    float worst_sg_rel = 0.0f;

    p::warm_router_a10_pipelines();

    struct Shape {
        int n_embd;
        int n_expert;
    };
    const Shape shapes[] = {
        {2048, 256},  // primary Qwen4 shape (K_SG=8 when sk=1, K_SG=4 when sk=2)
        {2048, 70},   // non-multiple-of-16 experts
        {384, 64},    // n_embd % 256 != 0 -> K_SG=4 sk=1 fallback
    };

    for (size_t si = 0; si < std::size(shapes); ++si) {
        const auto& sh = shapes[si];
        std::mt19937 rng(61000u + uint32_t(si * 97));
        std::normal_distribution<float> wdist(0.0f, 0.25f);

        std::vector<float> w_f32(size_t(sh.n_expert) * size_t(sh.n_embd));
        std::vector<uint16_t> w_bf16(w_f32.size());
        std::vector<float> w_bf16_as_f32(w_f32.size());
        for (size_t i = 0; i < w_f32.size(); ++i) {
            w_f32[i] = wdist(rng);
            w_bf16[i] = f32_to_bf16_rne(w_f32[i]);
            w_bf16_as_f32[i] = bf16_to_f32(w_bf16[i]);
        }
        std::vector<float> w_sh(static_cast<size_t>(sh.n_embd));
        for (float& v : w_sh) v = wdist(rng);

        Buffer d_w_f32(w_f32);
        Buffer d_w_bf16(w_bf16.size() * sizeof(uint16_t));
        d_w_bf16.put(w_bf16.data(), w_bf16.size() * sizeof(uint16_t));
        Buffer d_w_sh(w_sh);

        for (bool is_bf16 : {true, false}) {
            for (int rows : {4, 8, 12, 16, 17, 24, 31, 32}) {
                if (rows > p::metal_a10_max_decode_rows()) continue;
                if (si > 0 && rows != 8 && rows != 17 && rows != 24 && rows != 32) continue;

                auto x_host = make_unit_rms_x(rows, sh.n_embd, uint32_t(62000 + total_checks));
                std::vector<float> rl_ref, sg_ref;
                ref_router_shgate_f32(is_bf16 ? w_bf16_as_f32 : w_f32, w_sh, x_host,
                                      sh.n_embd, sh.n_expert, rows, rl_ref, sg_ref);

                Buffer d_x(x_host);
                Buffer d_rl1(size_t(rows) * size_t(sh.n_expert) * sizeof(float));
                Buffer d_sg1(size_t(rows) * sizeof(float));
                Buffer d_rl2(size_t(rows) * size_t(sh.n_expert) * sizeof(float));
                Buffer d_sg2(size_t(rows) * sizeof(float));
                Buffer d_rl4(size_t(rows) * size_t(sh.n_expert) * sizeof(float));
                Buffer d_sg4(size_t(rows) * sizeof(float));
                Buffer d_rl_v1(size_t(rows) * size_t(sh.n_expert) * sizeof(float));
                Buffer d_sg_v1(size_t(rows) * sizeof(float));

                void* xh = p::metal_dense_a10_to_half(d_x.as(), sh.n_embd, rows, s, false);
                const void* wg_ptr = is_bf16 ? d_w_bf16.ptr : d_w_f32.ptr;

                // v1 reference
                ck(g::memset_async(d_rl_v1.ptr, 0xFF, size_t(rows) * size_t(sh.n_expert) * sizeof(float), s));
                ck(g::memset_async(d_sg_v1.ptr, 0xFF, size_t(rows) * sizeof(float), s));
                const bool ok_v1 = xh && md::router_a10_shgate_sk_raw(
                    wg_ptr, is_bf16, d_w_sh.as(), xh, d_x.as(), d_rl_v1.as(), d_sg_v1.as(),
                    sh.n_embd, sh.n_expert, rows, 1, s);

                // v2 sk=1 (primary K_SG=8, or K_SG=4 for n_embd=384)
                ck(g::memset_async(d_rl1.ptr, 0xFF, size_t(rows) * size_t(sh.n_expert) * sizeof(float), s));
                ck(g::memset_async(d_sg1.ptr, 0xFF, size_t(rows) * sizeof(float), s));
                p::metal_router_a10_set_sk_override(1);
                const bool ok1 = xh && p::metal_router_a10_shgate(
                    wg_ptr, is_bf16, d_w_sh.as(), xh, d_x.as(), d_rl1.as(), d_sg1.as(),
                    sh.n_embd, sh.n_expert, rows, s);

                // v2 sk=2 (128B-padded Split-K A/B) when n_embd % 256 == 0
                const bool run_sk2 = (sh.n_embd % 256) == 0;
                bool ok2 = true;
                if (run_sk2) {
                    ck(g::memset_async(d_rl2.ptr, 0xFF, size_t(rows) * size_t(sh.n_expert) * sizeof(float), s));
                    ck(g::memset_async(d_sg2.ptr, 0xFF, size_t(rows) * sizeof(float), s));
                    p::metal_router_a10_set_sk_override(2);
                    ok2 = xh && p::metal_router_a10_shgate(
                        wg_ptr, is_bf16, d_w_sh.as(), xh, d_x.as(), d_rl2.as(), d_sg2.as(),
                        sh.n_embd, sh.n_expert, rows, s);
                }

                // v2 sk=4 (128B-padded Split-K) when n_embd % 512 == 0
                const bool run_sk4 = (sh.n_embd % 512) == 0;
                bool ok4 = true;
                if (run_sk4) {
                    ck(g::memset_async(d_rl4.ptr, 0xFF, size_t(rows) * size_t(sh.n_expert) * sizeof(float), s));
                    ck(g::memset_async(d_sg4.ptr, 0xFF, size_t(rows) * sizeof(float), s));
                    p::metal_router_a10_set_sk_override(4);
                    ok4 = xh && p::metal_router_a10_shgate(
                        wg_ptr, is_bf16, d_w_sh.as(), xh, d_x.as(), d_rl4.as(), d_sg4.as(),
                        sh.n_embd, sh.n_expert, rows, s);
                }
                ck(g::stream_synchronize(s));
                ++total_checks;

                if (!ok_v1 || !ok1 || !ok2 || !ok4) {
                    std::printf("FAIL router_shgate_v2(%s %dx%d M=%d): launch failed (v1=%d sk1=%d sk2=%d sk4=%d)\n",
                                is_bf16 ? "bf16" : "f32", sh.n_embd, sh.n_expert, rows,
                                int(ok_v1), int(ok1), int(ok2), int(ok4));
                    ++bad;
                    continue;
                }

                const auto rl1 = d_rl1.read(size_t(rows) * size_t(sh.n_expert));
                const auto sg1 = d_sg1.read(size_t(rows));
                const auto sg_v1 = d_sg_v1.read(size_t(rows));
                const auto st_rl1 = eval_l2_err(rl1, rl_ref);
                const auto st_sg1 = eval_l2_err(sg1, sg_ref);
                const auto st_sg_v1 = eval_l2_err(sg1, sg_v1);
                worst_rl_rel = std::max(worst_rl_rel, st_rl1.rel_err);
                worst_sg_rel = std::max(worst_sg_rel, std::max(st_sg1.rel_err, st_sg_v1.rel_err));

                // For TM32 (rows > 16), verify 0-ULP identical sg_out[0..15] vs 1-TG rows=16 v2.
                bool tm32_sg_0ulp = true;
                if (rows > 16) {
                    Buffer d_rl16(16ULL * size_t(sh.n_expert) * sizeof(float));
                    Buffer d_sg16(16ULL * sizeof(float));
                    ck(g::memset_async(d_sg16.ptr, 0xFF, 16ULL * sizeof(float), s));
                    p::metal_router_a10_set_sk_override(1);
                    const bool ok16 = xh && p::metal_router_a10_shgate(
                        wg_ptr, is_bf16, d_w_sh.as(), xh, d_x.as(), d_rl16.as(), d_sg16.as(),
                        sh.n_embd, sh.n_expert, 16, s);
                    ck(g::stream_synchronize(s));
                    const auto sg16 = d_sg16.read(16ULL);
                    tm32_sg_0ulp = ok16 && (std::memcmp(sg1.data(), sg16.data(), 16ULL * sizeof(float)) == 0);
                }

                if (!st_rl1.finite || st_rl1.rel_err >= 1e-3f || !st_sg1.finite || st_sg1.rel_err >= 1e-5f ||
                    !st_sg_v1.finite || st_sg_v1.rel_err >= 1e-5f || !tm32_sg_0ulp) {
                    std::printf("FAIL router_shgate_v2 sk=1 (%s %dx%d M=%d): rl_rel=%.3e sg_rel=%.3e sg_vs_v1=%.3e tm32_0ulp=%d\n",
                                is_bf16 ? "bf16" : "f32", sh.n_embd, sh.n_expert, rows,
                                st_rl1.rel_err, st_sg1.rel_err, st_sg_v1.rel_err, int(tm32_sg_0ulp));
                    ++bad;
                }

                if (run_sk2) {
                    const auto rl2 = d_rl2.read(size_t(rows) * size_t(sh.n_expert));
                    const auto sg2 = d_sg2.read(size_t(rows));
                    const auto st_rl2 = eval_l2_err(rl2, rl_ref);
                    const auto st_sg2 = eval_l2_err(sg2, sg_ref);
                    const bool sg2_bitexact = (std::memcmp(sg2.data(), sg1.data(), size_t(rows) * sizeof(float)) == 0);
                    worst_rl_rel = std::max(worst_rl_rel, st_rl2.rel_err);
                    worst_sg_rel = std::max(worst_sg_rel, st_sg2.rel_err);

                    uint32_t counters[32]{};
                    const size_t n_tiles = size_t((sh.n_expert + 15) / 16);
                    bool arrive_ok = md::router_a10_read_tile_arrive(counters, n_tiles, /*stride_u32=*/32);
                    for (size_t t = 0; arrive_ok && t < n_tiles; ++t) {
                        if (counters[t] != 0u) arrive_ok = false;
                    }
                    if (!st_rl2.finite || st_rl2.rel_err >= 1e-3f || !st_sg2.finite || st_sg2.rel_err >= 1e-5f ||
                        !sg2_bitexact || !arrive_ok) {
                        std::printf("FAIL router_shgate_v2 sk=2 (%s %dx%d M=%d): rl_rel=%.3e sg_rel=%.3e sg_0ulp=%d arrive=%d\n",
                                    is_bf16 ? "bf16" : "f32", sh.n_embd, sh.n_expert, rows,
                                    st_rl2.rel_err, st_sg2.rel_err, int(sg2_bitexact), int(arrive_ok));
                        ++bad;
                    }
                }

                if (run_sk4) {
                    const auto rl4 = d_rl4.read(size_t(rows) * size_t(sh.n_expert));
                    const auto sg4 = d_sg4.read(size_t(rows));
                    const auto st_rl4 = eval_l2_err(rl4, rl_ref);
                    const auto st_sg4 = eval_l2_err(sg4, sg_ref);
                    const bool sg4_bitexact = (std::memcmp(sg4.data(), sg1.data(), size_t(rows) * sizeof(float)) == 0);
                    worst_rl_rel = std::max(worst_rl_rel, st_rl4.rel_err);
                    worst_sg_rel = std::max(worst_sg_rel, st_sg4.rel_err);

                    uint32_t counters[32]{};
                    const size_t n_tiles = size_t((sh.n_expert + 15) / 16);
                    bool arrive_ok = md::router_a10_read_tile_arrive(counters, n_tiles, /*stride_u32=*/32);
                    for (size_t t = 0; arrive_ok && t < n_tiles; ++t) {
                        if (counters[t] != 0u) arrive_ok = false;
                    }
                    if (!st_rl4.finite || st_rl4.rel_err >= 1e-3f || !st_sg4.finite || st_sg4.rel_err >= 1e-5f ||
                        !sg4_bitexact || !arrive_ok) {
                        std::printf("FAIL router_shgate_v2 sk=4 (%s %dx%d M=%d): rl_rel=%.3e sg_rel=%.3e sg_0ulp=%d arrive=%d\n",
                                    is_bf16 ? "bf16" : "f32", sh.n_embd, sh.n_expert, rows,
                                    st_rl4.rel_err, st_sg4.rel_err, int(sg4_bitexact), int(arrive_ok));
                        ++bad;
                    }
                }
            }
        }
    }

    // Nullable w_sh_gate == nullptr (router-only) and xn == nullptr (FP16-only sh_gate) across rows={8,24} & sk={1,2}.
    {
        constexpr int kNi = 2048, kNExp = 256;
        std::mt19937 rng(62901u);
        std::normal_distribution<float> wdist(0.0f, 0.25f);
        std::vector<uint16_t> w_bf16(size_t(kNExp) * size_t(kNi));
        std::vector<float> w_f32(w_bf16.size());
        std::vector<float> w_sh(static_cast<size_t>(kNi));
        for (size_t i = 0; i < w_bf16.size(); ++i) {
            w_bf16[i] = f32_to_bf16_rne(wdist(rng));
            w_f32[i] = bf16_to_f32(w_bf16[i]);
        }
        for (float& v : w_sh) v = wdist(rng);
        Buffer d_w(w_bf16.size() * sizeof(uint16_t));
        d_w.put(w_bf16.data(), w_bf16.size() * sizeof(uint16_t));
        Buffer d_wsh(w_sh);

        for (int rows : {8, 24}) {
            if (rows > p::metal_a10_max_decode_rows()) continue;
            auto x_host = make_unit_rms_x(rows, kNi, uint32_t(62950 + rows));
            std::vector<float> rl_ref, sg_ref;
            ref_router_shgate_f32(w_f32, w_sh, x_host, kNi, kNExp, rows, rl_ref, sg_ref);
            Buffer d_x(x_host);
            Buffer d_rl(size_t(rows) * size_t(kNExp) * sizeof(float));
            Buffer d_sg(size_t(rows) * sizeof(float));
            void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, rows, s, false);

            for (int sk : {1, 2}) {
                p::metal_router_a10_set_sk_override(sk);

                // Router-only (w_sh_gate == nullptr, sg_out == nullptr)
                ck(g::memset_async(d_rl.ptr, 0xFF, size_t(rows) * size_t(kNExp) * sizeof(float), s));
                const bool ok_ro = xh && p::metal_router_a10_shgate(
                    d_w.ptr, true, nullptr, xh, nullptr, d_rl.as(), nullptr, kNi, kNExp, rows, s);
                ck(g::stream_synchronize(s));
                const auto st_ro = eval_l2_err(d_rl.read(rl_ref.size()), rl_ref);
                if (!ok_ro || !st_ro.finite || st_ro.rel_err >= 1e-3f) {
                    std::printf("FAIL v2 router-only (M=%d sk=%d): ok=%d rel=%.3e\n", rows, sk, int(ok_ro), st_ro.rel_err);
                    ++bad;
                }

                // FP16-only sh_gate (xn == nullptr)
                ck(g::memset_async(d_rl.ptr, 0xFF, size_t(rows) * size_t(kNExp) * sizeof(float), s));
                ck(g::memset_async(d_sg.ptr, 0xFF, size_t(rows) * sizeof(float), s));
                const bool ok_fp16 = xh && p::metal_router_a10_shgate(
                    d_w.ptr, true, d_wsh.as(), xh, nullptr, d_rl.as(), d_sg.as(), kNi, kNExp, rows, s);
                ck(g::stream_synchronize(s));
                const auto st_rl = eval_l2_err(d_rl.read(rl_ref.size()), rl_ref);
                const auto st_sg = eval_l2_err(d_sg.read(sg_ref.size()), sg_ref);
                if (!ok_fp16 || !st_rl.finite || st_rl.rel_err >= 1e-3f || !st_sg.finite || st_sg.rel_err >= 2e-3f) {
                    std::printf("FAIL v2 fp16-only shgate (M=%d sk=%d): ok=%d rl_rel=%.3e sg_rel=%.3e\n",
                                rows, sk, int(ok_fp16), st_rl.rel_err, st_sg.rel_err);
                    ++bad;
                }

                if (sk > 1) {
                    uint32_t counters[32]{};
                    if (!md::router_a10_read_tile_arrive(counters, 16, /*stride_u32=*/32)) {
                        std::printf("FAIL v2 nullable test (M=%d sk=%d): read_tile_arrive failed\n", rows, sk);
                        ++bad;
                    } else {
                        for (int t = 0; t < 16; ++t) {
                            if (counters[t] != 0u) {
                                std::printf("FAIL v2 nullable test (M=%d sk=%d): tile_arrive[%d*32]=%u\n",
                                            rows, sk, t, counters[t]);
                                ++bad;
                            }
                        }
                    }
                }
                ++total_checks;
            }
        }
    }

    // 1000-iter back-to-back v2 sk=2 Split-K coherence stress (0 host syncs, stride-32 tile_arrive == 0).
    {
        constexpr int kNi = 2048, kNExp = 256, kSlots = 4, kIters = 1000;
        std::mt19937 rng(64001u);
        std::normal_distribution<float> wdist(0.0f, 0.25f);
        std::vector<uint16_t> w_bf16(size_t(kNExp) * size_t(kNi));
        for (uint16_t& b : w_bf16) b = f32_to_bf16_rne(wdist(rng));
        std::vector<float> w_sh(static_cast<size_t>(kNi));
        for (float& v : w_sh) v = wdist(rng);
        Buffer d_w(w_bf16.size() * sizeof(uint16_t));
        d_w.put(w_bf16.data(), w_bf16.size() * sizeof(uint16_t));
        Buffer d_wsh(w_sh);

        p::metal_router_a10_set_sk_override(2);
        for (int kRows : {12, 24}) {
            if (kRows > p::metal_a10_max_decode_rows()) continue;
            std::vector<std::unique_ptr<Buffer>> d_x(kSlots), d_xh(kSlots), d_rl(kSlots), d_sg(kSlots);
            std::vector<std::vector<float>> ref_rl(kSlots), ref_sg(kSlots);
            for (int i = 0; i < kSlots; ++i) {
                auto xh_host = make_unit_rms_x(kRows, kNi, uint32_t(64100 + kRows * 16 + i));
                d_x[size_t(i)] = std::make_unique<Buffer>(xh_host);
                d_xh[size_t(i)] = std::make_unique<Buffer>(size_t(kRows) * size_t(kNi) * sizeof(uint16_t));
                d_rl[size_t(i)] = std::make_unique<Buffer>(size_t(kRows) * size_t(kNExp) * sizeof(float));
                d_sg[size_t(i)] = std::make_unique<Buffer>(size_t(kRows) * sizeof(float));
                md::dense_a10_f32_to_half_raw(d_x[size_t(i)]->as(), d_xh[size_t(i)]->ptr, kRows * kNi, s);

                ck(g::memset_async(d_rl[size_t(i)]->ptr, 0xFF, size_t(kRows) * size_t(kNExp) * sizeof(float), s));
                ck(g::memset_async(d_sg[size_t(i)]->ptr, 0xFF, size_t(kRows) * sizeof(float), s));
                if (!p::metal_router_a10_shgate(d_w.ptr, true, d_wsh.as(), d_xh[size_t(i)]->ptr, d_x[size_t(i)]->as(),
                                                d_rl[size_t(i)]->as(), d_sg[size_t(i)]->as(), kNi, kNExp, kRows, s)) {
                    std::printf("FAIL v2 sk=2 stress_1000(rows=%d): baseline failed\n", kRows);
                    return 1;
                }
                ck(g::stream_synchronize(s));
                ref_rl[size_t(i)] = d_rl[size_t(i)]->read(size_t(kRows) * size_t(kNExp));
                ref_sg[size_t(i)] = d_sg[size_t(i)]->read(size_t(kRows));
            }
            for (int i = 0; i < kSlots; ++i) {
                ck(g::memset_async(d_rl[size_t(i)]->ptr, 0xFF, size_t(kRows) * size_t(kNExp) * sizeof(float), s));
                ck(g::memset_async(d_sg[size_t(i)]->ptr, 0xFF, size_t(kRows) * sizeof(float), s));
            }
            for (int it = 0; it < kIters; ++it) {
                const size_t sl = size_t(it % kSlots);
                if (!p::metal_router_a10_shgate(d_w.ptr, true, d_wsh.as(), d_xh[sl]->ptr, d_x[sl]->as(),
                                                d_rl[sl]->as(), d_sg[sl]->as(), kNi, kNExp, kRows, s)) {
                    std::printf("FAIL v2 sk=2 stress_1000(rows=%d): iter %d failed\n", kRows, it);
                    return 1;
                }
            }
            ck(g::stream_synchronize(s));
            for (int i = 0; i < kSlots; ++i) {
                const auto got_rl = d_rl[size_t(i)]->read(size_t(kRows) * size_t(kNExp));
                const auto got_sg = d_sg[size_t(i)]->read(size_t(kRows));
                if (std::memcmp(got_rl.data(), ref_rl[size_t(i)].data(), got_rl.size() * sizeof(float)) != 0 ||
                    std::memcmp(got_sg.data(), ref_sg[size_t(i)].data(), got_sg.size() * sizeof(float)) != 0) {
                    std::printf("FAIL v2 sk=2 stress_1000(rows=%d): slot %d diverged\n", kRows, i);
                    ++bad;
                }
            }
            uint32_t counters[32]{};
            if (!md::router_a10_read_tile_arrive(counters, 16, /*stride_u32=*/32)) {
                std::printf("FAIL v2 sk=2 stress_1000(rows=%d): read_tile_arrive failed\n", kRows);
                ++bad;
            } else {
                for (int t = 0; t < 16; ++t) {
                    if (counters[t] != 0u) {
                        std::printf("FAIL v2 sk=2 stress_1000(rows=%d): tile_arrive[%d*32]=%u\n",
                                    kRows, t, counters[t]);
                        ++bad;
                    }
                }
            }
        }
    }

    // 3x ICB Graph replay for v2 (sk=1 and sk=2, M=12 and M=24)
    constexpr int kNi = 2048, kNExp = 256, kNUsed = 8;
    std::mt19937 rng(63001u);
    std::normal_distribution<float> wdist(0.0f, 0.25f);
    std::vector<uint16_t> w_bf16(size_t(kNExp) * size_t(kNi));
    for (uint16_t& b : w_bf16) b = f32_to_bf16_rne(wdist(rng));
    std::vector<float> w_sh(static_cast<size_t>(kNi));
    for (float& v : w_sh) v = wdist(rng);
    Buffer d_w(w_bf16.size() * sizeof(uint16_t));
    d_w.put(w_bf16.data(), w_bf16.size() * sizeof(uint16_t));
    Buffer d_wsh(w_sh);

    for (int rows : {12, 24}) {
        if (rows > p::metal_a10_max_decode_rows()) continue;
        const int count = rows * kNUsed;
        auto x_host = make_unit_rms_x(rows, kNi, uint32_t(63100 + rows));
        Buffer d_x(x_host);
        Buffer d_rl(size_t(rows) * size_t(kNExp) * sizeof(float));
        Buffer d_sg(size_t(rows) * sizeof(float));
        Buffer d_ids(size_t(count) * sizeof(int32_t));
        Buffer d_wts(size_t(count) * sizeof(float));
        Buffer d_grp(k::kMmvqIdsGroupBytes);

        for (int sk : {1, 2}) {
            p::metal_router_a10_set_sk_override(sk);
            auto poison = [&]() {
                ck(g::memset_async(d_rl.ptr, 0xFF, size_t(rows) * size_t(kNExp) * sizeof(float), s));
                ck(g::memset_async(d_sg.ptr, 0xFF, size_t(rows) * sizeof(float), s));
                ck(g::memset_async(d_ids.ptr, 0xFF, size_t(count) * sizeof(int32_t), s));
                ck(g::memset_async(d_wts.ptr, 0xFF, size_t(count) * sizeof(float), s));
                ck(g::memset_async(d_grp.ptr, 0xFF, k::kMmvqIdsGroupBytes, s));
            };
            auto run_chain = [&]() -> bool {
                void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, rows, s, false);
                if (!xh) return false;
                if (!p::metal_router_a10_shgate(d_w.ptr, true, d_wsh.as(), xh, d_x.as(),
                                                d_rl.as(), d_sg.as(), kNi, kNExp, rows, s)) {
                    return false;
                }
                return p::metal_router_a10_route_group_desc(d_rl.as(), kNExp, kNUsed, rows, 1.0f, 0.0f,
                                                            d_ids.as<int32_t>(), d_wts.as(), d_grp.ptr, s);
            };
            poison();
            const bool eager_ok = run_chain();
            ck(g::stream_synchronize(s));
            if (!eager_ok) {
                std::printf("FAIL v2 graph_replay(M=%d, sk=%d): eager failed\n", rows, sk);
                ++bad;
                continue;
            }
            const auto eager_rl = d_rl.read(size_t(rows) * size_t(kNExp));
            const auto eager_sg = d_sg.read(size_t(rows));
            const auto eager_ids = d_ids.read<int32_t>(size_t(count));
            const auto eager_wts = d_wts.read(size_t(count));
            HostMmvqIdsGroup eager_grp{};
            ck(g::memcpy_sync(&eager_grp, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));

            ck(g::begin_capture(s));
            const bool cap_ok = run_chain();
            g::Graph gr{};
            ck(g::end_capture(s, &gr));
            if (!cap_ok) {
                g::graph_destroy(gr);
                std::printf("FAIL v2 graph_replay(M=%d, sk=%d): capture failed\n", rows, sk);
                ++bad;
                continue;
            }
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));
            for (int rep = 0; rep < 3; ++rep) {
                poison();
                ck(g::graph_launch(ex, s));
                ck(g::stream_synchronize(s));
                const auto got_rl = d_rl.read(size_t(rows) * size_t(kNExp));
                const auto got_sg = d_sg.read(size_t(rows));
                const auto got_ids = d_ids.read<int32_t>(size_t(count));
                const auto got_wts = d_wts.read(size_t(count));
                HostMmvqIdsGroup got_grp{};
                ck(g::memcpy_sync(&got_grp, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
                if (std::memcmp(got_rl.data(), eager_rl.data(), eager_rl.size() * sizeof(float)) != 0 ||
                    std::memcmp(got_sg.data(), eager_sg.data(), eager_sg.size() * sizeof(float)) != 0 ||
                    got_ids != eager_ids ||
                    std::memcmp(got_wts.data(), eager_wts.data(), eager_wts.size() * sizeof(float)) != 0 ||
                    std::memcmp(&got_grp, &eager_grp, sizeof(HostMmvqIdsGroup)) != 0) {
                    std::printf("FAIL v2 graph_replay(M=%d, sk=%d) rep=%d: diverged from eager\n", rows, sk, rep);
                    ++bad;
                }
            }
            if (sk > 1) {
                uint32_t counters[32]{};
                if (!md::router_a10_read_tile_arrive(counters, 16, /*stride_u32=*/32)) {
                    std::printf("FAIL v2 graph_replay(M=%d, sk=%d): read_tile_arrive failed\n", rows, sk);
                    ++bad;
                } else {
                    for (int t = 0; t < 16; ++t) {
                        if (counters[t] != 0u) {
                            std::printf("FAIL v2 graph_replay(M=%d, sk=%d): tile_arrive[%d*32]=%u\n",
                                        rows, sk, t, counters[t]);
                            ++bad;
                        }
                    }
                }
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 router_shgate_v2 parity, 1000-iter sk=2 stress, nullable/FP16-only shgate & 3x ICB replay (%d cases, M=4..32, sk=1/2/4, 0-ULP sg_out, worst rl_rel=%.3e sg_rel=%.3e, tile_arrive==0)\n",
                    total_checks, worst_rl_rel, worst_sg_rel);
    }
    return bad;
}

void run_apple10_bench(g::Stream s) {
    constexpr int kNi = 2048, kNExp = 256, kNUsed = 8;
    constexpr int kCopies = 64;  // 64 * 1 MiB = 64 MiB rotation to stay cold in L2/SLC

    std::mt19937 rng(2026u);
    std::normal_distribution<float> wdist(0.0f, 0.25f);
    std::vector<uint16_t> w_bf16(size_t(kNExp) * size_t(kNi));
    for (uint16_t& b : w_bf16) b = f32_to_bf16_rne(wdist(rng));
    std::vector<float> w_sh(static_cast<size_t>(kNi));
    for (float& v : w_sh) v = wdist(rng);

    const size_t w_bytes = w_bf16.size() * sizeof(uint16_t);
    const size_t wsh_bytes = w_sh.size() * sizeof(float);
    std::vector<std::unique_ptr<Buffer>> w_rot, wsh_rot;
    for (int i = 0; i < kCopies; ++i) {
        auto bw = std::make_unique<Buffer>(w_bytes);
        bw->put(w_bf16.data(), w_bytes);
        w_rot.push_back(std::move(bw));
        auto bs = std::make_unique<Buffer>(wsh_bytes);
        bs->put(w_sh.data(), wsh_bytes);
        wsh_rot.push_back(std::move(bs));
    }

    auto x_host = make_unit_rms_x(32, kNi, 9001u);
    Buffer d_x(x_host);
    Buffer d_xh(32ULL * size_t(kNi) * sizeof(uint16_t));
    md::dense_a10_f32_to_half_raw(d_x.as(), d_xh.ptr, 32 * kNi, s);
    ck(g::stream_synchronize(s));

    Buffer d_rl(32ULL * size_t(kNExp) * sizeof(float));
    Buffer d_sg(32ULL * sizeof(float));
    Buffer d_ids(256ULL * sizeof(int32_t));
    Buffer d_wts(256ULL * sizeof(float));
    Buffer d_grp(k::kMmvqIdsGroupBytes);

    auto measure_us = [&](auto&& fn) {
        for (int w = 0; w < 8; ++w) fn(w);
        ck(g::stream_synchronize(s));
        double best = 1e30;
        constexpr int kReps = 128;
        for (int rd = 0; rd < 5; ++rd) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kReps; ++i) fn(i);
            ck(g::stream_synchronize(s));
            const double us = std::chrono::duration<double, std::micro>(
                                  std::chrono::steady_clock::now() - t0).count() / kReps;
            best = std::min(best, us);
        }
        return best;
    };

    std::printf("\n=== Apple10 router_a10 isolated shgate_us A/B (n_embd=%d, n_expert=%d, BF16) ===\n",
                kNi, kNExp);
    std::printf("%4s | %9s | %9s | %10s | %10s | %10s | %8s | %10s\n",
                "rows", "q4_us", "v1_sk4", "v3_r4tile", "v3_r8tile", "v3_r16tile", "v3/q4", "40L_v3_ms");

    for (int rows : {4, 8, 12, 16, 24, 32}) {
        if (rows > p::metal_a10_max_decode_rows()) continue;
        const double q4_us = measure_us([&](int it) {
            const size_t c = size_t(it % kCopies);
            p::q4_router_plus_shgate(w_rot[c]->ptr, true, wsh_rot[c]->as(), d_x.as(),
                                     d_rl.as(), d_sg.as(), kNi, kNExp, rows, s);
        });
        p::metal_router_a10_v3_set_override(0);
        p::metal_router_a10_set_v2_override(0);
        p::metal_router_a10_set_sk_override(4);
        const double v1_us = measure_us([&](int it) {
            const size_t c = size_t(it % kCopies);
            p::metal_router_a10_shgate(w_rot[c]->ptr, true, wsh_rot[c]->as(), d_xh.ptr, d_x.as(),
                                       d_rl.as(), d_sg.as(), kNi, kNExp, rows, s);
        });
        p::metal_router_a10_set_v2_override(-1);
        p::metal_router_a10_set_sk_override(-1);
        p::metal_router_a10_v3_set_override(-1);

        const double v3_r4 = measure_us([&](int it) {
            const size_t c = size_t(it % kCopies);
            md::router_a10_shgate_v3_raw(w_rot[c]->ptr, true, wsh_rot[c]->as(), d_xh.ptr, d_x.as(),
                                         d_rl.as(), d_sg.as(), kNi, kNExp, rows, s, 0);
        });
        const double v3_r8 = measure_us([&](int it) {
            const size_t c = size_t(it % kCopies);
            md::router_a10_shgate_v3_raw(w_rot[c]->ptr, true, wsh_rot[c]->as(), d_xh.ptr, d_x.as(),
                                         d_rl.as(), d_sg.as(), kNi, kNExp, rows, s, 3);
        });
        const double v3_r16 = measure_us([&](int it) {
            const size_t c = size_t(it % kCopies);
            md::router_a10_shgate_v3_raw(w_rot[c]->ptr, true, wsh_rot[c]->as(), d_xh.ptr, d_x.as(),
                                         d_rl.as(), d_sg.as(), kNi, kNExp, rows, s, 4);
        });
        std::printf("%4d | %9.2f | %9.2f | %10.2f | %10.2f | %10.2f | %7.2fx | %10.3f\n",
                    rows, q4_us, v1_us, v3_r4, v3_r8, v3_r16, q4_us / v3_r4, v3_r4 * 40.0 / 1000.0);
    }

    std::printf("\n=== Apple10 router_a10 full route+group vs baseline A/B (n_embd=%d, n_expert=%d, n_used=%d, BF16) ===\n",
                kNi, kNExp, kNUsed);
    std::printf("%4s | %10s | %10s | %10s | %8s | %11s | %11s\n",
                "rows", "base_us", "v2_us", "v3_us", "v3_spdup", "40L_base_ms", "40L_v3_ms");

    for (int rows : {4, 8, 12, 16, 24, 32}) {
        if (rows > p::metal_a10_max_decode_rows()) continue;
        const int rr = rows * kNUsed;
        auto run_base = [&](int it) {
            const size_t c = size_t(it % kCopies);
            p::q4_router_plus_shgate(w_rot[c]->ptr, true, wsh_rot[c]->as(), d_x.as(),
                                     d_rl.as(), d_sg.as(), kNi, kNExp, rows, s);
            p::route_rows(d_rl.as(), kNExp, kNUsed, rows, 0, 1.0f, nullptr, nullptr, true, 0.0f,
                          d_ids.as<int32_t>(), d_wts.as(), s);
            md::moe_a10_group_sort_desc_raw(d_ids.as<int32_t>(), rr, d_grp.ptr, s);
        };
        auto run_a10 = [&](int it) {
            const size_t c = size_t(it % kCopies);
            p::metal_router_a10_shgate(w_rot[c]->ptr, true, wsh_rot[c]->as(), d_xh.ptr, d_x.as(),
                                       d_rl.as(), d_sg.as(), kNi, kNExp, rows, s);
            p::metal_router_a10_route_group_desc(d_rl.as(), kNExp, kNUsed, rows, 1.0f, 0.0f,
                                                 d_ids.as<int32_t>(), d_wts.as(), d_grp.ptr, s);
        };

        const double base_us = measure_us(run_base);
        p::metal_router_a10_set_bitmap_sort_override(1);
        p::metal_router_a10_v3_set_override(0);
        p::metal_router_a10_set_v2_override(1);
        const double v2_us = measure_us(run_a10);
        p::metal_router_a10_set_v2_override(-1);
        p::metal_router_a10_v3_set_override(1);
        const double v3_us = measure_us(run_a10);
        p::metal_router_a10_v3_set_override(-1);
        p::metal_router_a10_set_bitmap_sort_override(-1);
        std::printf("%4d | %10.2f | %10.2f | %10.2f | %7.2fx | %11.3f | %11.3f\n",
                    rows, base_us, v2_us, v3_us, base_us / v3_us, base_us * 40.0 / 1000.0, v3_us * 40.0 / 1000.0);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") do_bench = true;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    int bad = 0;
    const bool is_a10 = md::is_apple10();
    const int env_dense = md::parse_optional_bool_env("STRATA_METAL_DENSE_A10");
    const int env_router = md::parse_optional_bool_env("STRATA_METAL_ROUTER_A10");
    const bool env_router_disabled = (env_dense == 0) || (env_router == 0);

    std::printf("router_a10_parity: is_apple10=%d, optimize=%d, dense_a10=%d, router_a10=%d\n",
                int(is_a10), int(g::metal::optimize()), int(p::metal_dense_a10_enabled()),
                int(p::metal_router_a10_enabled()));

    if (!is_a10) {
        if (p::metal_router_a10_enabled()) {
            std::printf("FAIL non-Apple10: metal_router_a10_enabled() returned true\n");
            ++bad;
        }
        p::metal_router_a10_set_bitmap_sort_override(1);
        if (p::metal_router_a10_bitmap_sort_enabled()) {
            std::printf("FAIL non-Apple10: metal_router_a10_bitmap_sort_enabled() returned true under override(1)\n");
            ++bad;
        }
        p::metal_router_a10_set_bitmap_sort_override(0);
        if (p::metal_router_a10_bitmap_sort_enabled()) {
            std::printf("FAIL non-Apple10: metal_router_a10_bitmap_sort_enabled() returned true under override(0)\n");
            ++bad;
        }
        p::metal_router_a10_set_bitmap_sort_override(-1);
        p::metal_router_a10_set_v2_override(1);
        if (p::metal_router_a10_v2_enabled()) {
            std::printf("FAIL non-Apple10: metal_router_a10_v2_enabled() returned true under override(1)\n");
            ++bad;
        }
        p::metal_router_a10_set_v2_override(-1);
        p::metal_router_a10_v3_set_override(1);
        if (p::metal_router_a10_v3_enabled()) {
            std::printf("FAIL non-Apple10: metal_router_a10_v3_enabled() returned true under override(1)\n");
            ++bad;
        }
        p::metal_router_a10_v3_set_override(-1);
        p::metal_router_a10_route_desc_v3_set_override(1);
        if (p::metal_router_a10_route_desc_v3_enabled()) {
            std::printf("FAIL non-Apple10: metal_router_a10_route_desc_v3_enabled() returned true under override(1)\n");
            ++bad;
        }
        p::metal_router_a10_route_desc_v3_set_override(-1);
        p::warm_router_a10_pipelines();
        if (md::router_a10_scratch_allocated_bytes() != 0) {
            std::printf("FAIL non-Apple10: warm_router_a10_pipelines allocated %zu bytes (expected 0)\n",
                        md::router_a10_scratch_allocated_bytes());
            ++bad;
        }
        if (p::metal_router_a10_fits(30, 2048, 256, 8)) {
            std::printf("FAIL non-Apple10: metal_router_a10_fits returned true\n");
            ++bad;
        }
        p::metal_a10_small_n_set_override(3);
        for (int r : {1, 2, 3}) {
            if (p::metal_router_a10_fits(30, 2048, 256, r)) {
                std::printf("FAIL non-Apple10: metal_router_a10_fits returned true at rows=%d with small_n=3\n", r);
                ++bad;
            }
        }
        p::metal_a10_small_n_set_override(-1);
        if (p::metal_router_a10_shgate(nullptr, true, nullptr, nullptr, nullptr, nullptr, nullptr,
                                       2048, 256, 8, s)) {
            std::printf("FAIL non-Apple10: metal_router_a10_shgate returned true\n");
            ++bad;
        }
        if (p::metal_router_a10_route_group_desc(nullptr, 256, 8, 8, 1.0f, 0.0f, nullptr, nullptr, nullptr, s)) {
            std::printf("FAIL non-Apple10: metal_router_a10_route_group_desc returned true\n");
            ++bad;
        }
        // Live GPU parity for fused route+group kernel + clean-room SIMT v3 + compile-check all pipelines on M4 too.
        bad += test_route_group_desc_parity(s);
        bad += test_route_group_desc_v3_parity(s);
        bad += test_router_shgate_v3_parity(s, /*is_a10=*/false);
        bad += check_compile_all_pipelines();
        if (md::router_a10_scratch_allocated_bytes() != 0) {
            std::printf("FAIL non-Apple10: scratch allocated %zu bytes (expected 0)\n",
                        md::router_a10_scratch_allocated_bytes());
            ++bad;
        } else {
            std::printf("PASS non-Apple10 gate: disabled cleanly, 0 scratch bytes allocated\n");
        }
    } else if (env_router_disabled) {
        if (p::metal_router_a10_enabled()) {
            std::printf("FAIL env-disabled: metal_router_a10_enabled() returned true\n");
            ++bad;
        }
        p::warm_router_a10_pipelines();
        if (md::router_a10_scratch_allocated_bytes() != 0) {
            std::printf("FAIL env-disabled: warm_router_a10_pipelines allocated %zu bytes (expected 0)\n",
                        md::router_a10_scratch_allocated_bytes());
            ++bad;
        }
        bad += test_route_group_desc_parity(s);
        bad += test_route_group_desc_v3_parity(s);
        bad += check_compile_all_pipelines();
        if (md::router_a10_scratch_allocated_bytes() != 0) {
            std::printf("FAIL env-disabled: scratch allocated %zu bytes (expected 0)\n",
                        md::router_a10_scratch_allocated_bytes());
            ++bad;
        } else {
            std::printf("PASS Apple10 env-disabled gate: router_a10 disabled cleanly, 0 scratch bytes allocated\n");
        }
    } else {
        bad += test_apple10_policy();
        if (!p::metal_dense_a10_enabled()) {
            std::printf("NOTE: STRATA_METAL_DENSE_A10 not enabled in env; forcing override=1 for Apple10 parity\n");
            p::metal_dense_a10_set_override(1);
        }
        // Run v3 parity BEFORE v1 warms RouterA10Scratch so we assert router_a10_scratch_allocated_bytes() == 0!
        bad += test_router_shgate_v3_parity(s, /*is_a10=*/true);
        p::warm_dense_a10_pipelines();
        p::metal_router_a10_v3_set_override(0);
        p::warm_router_a10_pipelines();
        p::metal_router_a10_v3_set_override(-1);
        const size_t want_router_scratch = p::metal_a10_batch_r32_enabled()
            ? (256ULL * 1024ULL + 8ULL * 1024ULL)
            : (128ULL * 1024ULL + 4ULL * 1024ULL);
        if (md::router_a10_scratch_allocated_bytes() != want_router_scratch) {
            std::printf("FAIL Apple10 router scratch size: got %zu B, expected %zu B (batch_r32=%d)\n",
                        md::router_a10_scratch_allocated_bytes(), want_router_scratch,
                        int(p::metal_a10_batch_r32_enabled()));
            ++bad;
        }
        bad += check_compile_all_pipelines();
        bad += test_route_group_desc_parity(s);
        if (p::metal_router_a10_enabled()) {
            bad += test_route_group_desc_v3_parity(s);
            bad += test_apple10_router_shgate_parity(s);
            bad += test_apple10_small_n_router_parity(s);
            bad += test_apple10_splitk_stress_1000(s);
            bad += test_apple10_graph_replay(s);
            bad += test_apple10_router_shgate_v2_parity(s);
            if (do_bench) run_apple10_bench(s);
        } else {
            bad += test_route_group_desc_v3_parity(s);
            std::printf("FAIL Apple10: metal_router_a10_enabled() remained false\n");
            ++bad;
        }
    }

    g::metal::set_optimize(false);
    ck(g::stream_destroy(s));
    std::printf("router_a10_parity: %s\n", bad == 0 ? "ALL PASS" : "FAILED");
    return bad == 0 ? 0 : 1;
}
