// metal/poly_tests/moe_a10_parity.cpp - Unit parity, Metal ICB Graph capture/replay, and A/B
// micro-benchmark for Apple10 Metal 4 Routed MoE (moe_a10: Q4_K, Q5_K, Q6_K).
//
// Runs on all Macs:
//  - On non-Apple10 (e.g. M4): verifies metal_moe_a10_enabled() == false, 0 GPU bytes allocated,
//    override semantics, live GPU parity for poly_a10_moe_group_sort_desc & poly_a10_moe_gather_x_f16,
//    and compile-checks all 17 moe_a10.metal pipelines.
//  - On Apple10: runs disabled zero-VRAM gate check, -1.0 MiB x_grp_h skip check under NOGATHER=1,
//    policy & geometry guards, isolated direct-gu & wide-dn (16/32/64 + non-multiple-of-64 tails) parity,
//    end-to-end live GPU parity vs exact FP32 CPU reference across Q4_K/Q6_K, Q5_K/Q5_K, Q4_K/Q4_K,
//    Q6_K/Q6_K, and Q6_K/Q4_K over M in {4, 8, 12, 15, 16, 24} (skewed + uniform + n_used=4/8 + m>16
//    multi-tile stress + legacy NOGATHER=0 rollback), 0xFF NaN output poisoning, ICB Graph capture &
//    3x bitwise-identical replay for NOGATHER=1 + DN_WIDE={32,64}, and optional --bench SLC-cold A/B tables.
#include "test_utils.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/moe_a10.hpp"
#include "../src/poly/moe_mpp.hpp"
#include "../src/poly/quantized.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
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
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace k = strata::kernels;
namespace q = strata::quant;

namespace {

constexpr const char* kAllPipelines[] = {
    "poly_a10_moe_group_sort_desc",
    "poly_a10_moe_gather_x_f16",
    "poly_a10_moe_gu_q4_K",
    "poly_a10_moe_gu_q5_K",
    "poly_a10_moe_gu_q6_K",
    "poly_a10_moe_gu_direct_q4_K",
    "poly_a10_moe_gu_direct_q5_K",
    "poly_a10_moe_gu_direct_q6_K",
    "poly_a10_moe_gu_direct_m2r_q4_K",
    "poly_a10_moe_gu_direct_m2r_q5_K",
    "poly_a10_moe_gu_direct_m2r_q6_K",
    "poly_a10_moe_dn_q4_K",
    "poly_a10_moe_dn_q5_K",
    "poly_a10_moe_dn_q6_K",
    "poly_a10_moe_dn_w32_q4_K",
    "poly_a10_moe_dn_w32_q5_K",
    "poly_a10_moe_dn_w32_q6_K",
    "poly_a10_moe_dn_w64_q4_K",
    "poly_a10_moe_dn_w64_q5_K",
    "poly_a10_moe_dn_w64_q6_K",
};

constexpr size_t kExpectedMidBytes  = 128ULL * 2048ULL * 2ULL;  // 512 KiB
constexpr size_t kExpectedXGrpBytes = 128ULL * 4096ULL * 2ULL;  // 1 MiB

struct HostMmvqIdsGroup {
    int32_t n_groups = 0;
    int32_t expert_id[256]{};
    int32_t start[257]{};
    int32_t member[256]{};
};
static_assert(sizeof(HostMmvqIdsGroup) == 3080);
static_assert(sizeof(HostMmvqIdsGroup) <= k::kMmvqIdsGroupBytes);

int check_compile_all_pipelines() {
    const auto& src = md::moe_a10_source();
    int bad = 0;
    for (const char* fn : kAllPipelines) {
        std::string err;
        if (!g::metal::pipeline("poly_moe_a10", src.c_str(), fn, err)) {
            std::printf("FAIL compile %s: %s\n", fn, err.c_str());
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS compile-check: %zu/%zu moe_a10.metal pipelines compiled\n",
                    std::size(kAllPipelines), std::size(kAllPipelines));
    }
    return bad;
}

std::string verify_group_sort_desc(const HostMmvqIdsGroup& got, const std::vector<int32_t>& ids) {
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

std::vector<int32_t> gen_routing(int n_exp, int n_used, int M, double zipf_alpha, uint32_t seed) {
    std::vector<double> cdf(static_cast<size_t>(n_exp));
    double csum = 0.0;
    for (int e = 0; e < n_exp; ++e) {
        csum += (zipf_alpha > 0.0) ? (1.0 / std::pow(double(e + 1), zipf_alpha)) : 1.0;
        cdf[size_t(e)] = csum;
    }
    for (double& v : cdf) v /= csum;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<int32_t> out(size_t(M * n_used));
    for (int t = 0; t < M; ++t) {
        std::vector<int> picked;
        picked.reserve(size_t(n_used));
        for (int slot = 0; slot < n_used; ++slot) {
            int e = -1;
            for (int tries = 0; tries < 256; ++tries) {
                const double u = u01(rng);
                int cand = int(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                if (cand >= n_exp) cand = n_exp - 1;
                if (std::find(picked.begin(), picked.end(), cand) == picked.end()) {
                    e = cand;
                    break;
                }
            }
            if (e < 0) {
                for (int cand = 0; cand < n_exp; ++cand) {
                    if (std::find(picked.begin(), picked.end(), cand) == picked.end()) {
                        e = cand;
                        break;
                    }
                }
            }
            picked.push_back(e);
            out[size_t(t * n_used + slot)] = int32_t(e);
        }
    }
    return out;
}

int test_group_sort_and_gather_parity(g::Stream s) {
    int bad = 0;
    struct Case {
        const char* name;
        int M;
        int n_used;
        int ni;
        std::vector<int32_t> ids;
    };
    std::vector<Case> cases;

    // 1) All unique (all m == 1) in reverse order -> must sort ascending by expert_id
    {
        std::vector<int32_t> ids(32);
        for (int i = 0; i < 32; ++i) ids[size_t(i)] = 100 - i;
        cases.push_back({"all_m1_reverse_tiebreak", 4, 8, 256, ids});
    }
    // 2) Tie-breaks with mixed m in {1, 2, 3, 4} and n_used = 4 (verifies non-8 n_used)
    {
        std::vector<int32_t> ids = {
            9, 2, 5, 1,
            2, 9, 7, 5,
            5, 1, 2, 8,
            7, 5, 9, 3,
            3, 9, 8, 1,
            6, 2, 4, 0,
        };
        cases.push_back({"mixed_ties_nused4", 6, 4, 512, ids});
    }
    // 3) Skewed Zipf M=16, n_used=8 (count=128)
    cases.push_back({"zipf_m16_nused8", 16, 8, 2048, gen_routing(256, 8, 16, 1.2, 101)});
    // 4) Uniform M=15, n_used=8 (count=120)
    cases.push_back({"uniform_m15_nused8", 15, 8, 2048, gen_routing(256, 8, 15, 0.0, 202)});
    // 5) Duplicate-expert stress with m > 16 (m=37, 17, 9, 1)
    {
        std::vector<int32_t> ids(64, 0);
        for (int i = 37; i < 54; ++i) ids[size_t(i)] = 1;
        for (int i = 54; i < 63; ++i) ids[size_t(i)] = 2;
        ids[63] = 3;
        cases.push_back({"dup_m_gt_16", 8, 8, 256, ids});
    }
    // 6) Max count=256 with negative/skipped slots (-1)
    {
        auto ids = gen_routing(64, 16, 16, 1.1, 303);
        for (int i = 0; i < 256; i += 19) ids[size_t(i)] = -1;
        cases.push_back({"max256_with_negatives", 16, 16, 256, ids});
    }

    Buffer d_grp(k::kMmvqIdsGroupBytes);
    for (const auto& c : cases) {
        const int count = int(c.ids.size());
        Buffer d_ids(size_t(count) * sizeof(int32_t));
        d_ids.put(c.ids.data(), size_t(count) * sizeof(int32_t));
        ck(g::memset_async(d_grp.ptr, 0xFF, k::kMmvqIdsGroupBytes, s));
        md::moe_a10_group_sort_desc_raw(d_ids.as<int32_t>(), count, d_grp.ptr, s);
        ck(g::stream_synchronize(s));

        HostMmvqIdsGroup got{};
        ck(g::memcpy_sync(&got, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
        const std::string inv = verify_group_sort_desc(got, c.ids);
        if (inv != "OK") {
            std::printf("FAIL group_sort_desc(%s): %s\n", c.name, inv.c_str());
            ++bad;
            continue;
        }

        // Verify gather_x_f16 bitwise against CPU reference for all valid grouped rows
        std::vector<uint16_t> x_h(size_t(c.M) * size_t(c.ni));
        for (size_t i = 0; i < x_h.size(); ++i) {
            x_h[i] = uint16_t(((i * 257u + 13u) & 0x7BFFu));  // finite non-NaN bit patterns
        }
        Buffer d_xh(x_h.size() * sizeof(uint16_t));
        d_xh.put(x_h.data(), x_h.size() * sizeof(uint16_t));
        Buffer d_xgrp(size_t(count) * size_t(c.ni) * sizeof(uint16_t));
        ck(g::memset_async(d_xgrp.ptr, 0xFF, size_t(count) * size_t(c.ni) * sizeof(uint16_t), s));
        md::moe_a10_gather_x_f16_raw(d_xh.ptr, d_grp.ptr, d_xgrp.ptr, c.M, count, c.ni, c.n_used, s);
        ck(g::stream_synchronize(s));

        const int total_valid = got.start[got.n_groups];
        auto got_x = d_xgrp.read<uint16_t>(size_t(count) * size_t(c.ni));
        int gmis = 0;
        for (int row = 0; row < total_valid; ++row) {
            const int tok = got.member[row] / c.n_used;
            const uint16_t* ref_row = x_h.data() + size_t(tok) * size_t(c.ni);
            const uint16_t* got_row = got_x.data() + size_t(row) * size_t(c.ni);
            if (std::memcmp(got_row, ref_row, size_t(c.ni) * sizeof(uint16_t)) != 0) ++gmis;
        }
        if (gmis > 0) {
            std::printf("FAIL gather_x_f16(%s): %d/%d rows mismatched\n", c.name, gmis, total_valid);
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS poly_a10_moe_group_sort_desc & poly_a10_moe_gather_x_f16 parity (%zu cases)\n", cases.size());
    }
    return bad;
}

std::vector<uint8_t> make_quant_weights(int type, int ni, int no, std::mt19937& rng) {
    const auto gt = static_cast<ggml_type>(type);
    ggml_quantize_init(gt);
    const size_t row_b = q::row_bytes(type, ni);
    std::vector<uint8_t> raw(size_t(no) * row_b);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> chunk(size_t(std::min(no, 256)) * size_t(ni));
    std::vector<float> imp(static_cast<size_t>(ni), 1.0f);
    for (int r0 = 0; r0 < no; r0 += 256) {
        const int rc = std::min(256, no - r0);
        for (size_t i = 0; i < size_t(rc) * size_t(ni); ++i) chunk[i] = dist(rng);
        ggml_quantize_chunk(gt, chunk.data(), raw.data() + size_t(r0) * row_b, 0, rc, ni, imp.data());
    }
    return raw;
}

std::vector<float> make_unit_rms_x(int M, int ni, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x(size_t(M) * size_t(ni));
    for (int r = 0; r < M; ++r) {
        double sq = 0.0;
        for (int c = 0; c < ni; ++c) {
            const float v = std::clamp(dist(rng), -3.0f, 3.0f);
            x[size_t(r) * size_t(ni) + size_t(c)] = v;
            sq += double(v) * double(v);
        }
        const float inv_rms = float(1.0 / std::sqrt(sq / double(ni) + 1e-12));
        for (int c = 0; c < ni; ++c) {
            x[size_t(r) * size_t(ni) + size_t(c)] *= inv_rms;
        }
    }
    return x;
}

// Unified [gate | up | down] expert slots matching Qwen4/Engine's d_slots_ layout.
struct ExpertBank {
    int gu_type = 0;
    int d_type = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_exp = 0;
    int n_tpl = 0;
    size_t gu_bytes = 0;
    size_t down_off = 0;
    size_t d_bytes = 0;
    size_t slot_stride = 0;

    std::vector<std::vector<uint8_t>> host_slots;  // [n_tpl][slot_bytes]
    std::unique_ptr<Buffer> d_slots_blob;
    std::unique_ptr<Buffer> d_table;

    static ExpertBank build(int gu_t, int d_t, int ni, int nf, int n_exp_, int n_tpl_, uint32_t seed) {
        ExpertBank b;
        b.gu_type = gu_t;
        b.d_type = d_t;
        b.n_embd = ni;
        b.n_ff = nf;
        b.n_exp = n_exp_;
        b.n_tpl = n_tpl_;
        b.gu_bytes = q::row_bytes(gu_t, ni) * size_t(nf);
        b.down_off = 2ULL * b.gu_bytes;
        b.d_bytes = q::row_bytes(d_t, nf) * size_t(ni);
        b.slot_stride = (b.down_off + b.d_bytes + 63ULL) & ~63ULL;

        std::mt19937 rng(seed);
        b.host_slots.resize(size_t(n_tpl_));
        b.d_slots_blob = std::make_unique<Buffer>(b.slot_stride * size_t(n_tpl_));
        for (int t = 0; t < n_tpl_; ++t) {
            auto wg = make_quant_weights(gu_t, ni, nf, rng);
            auto wu = make_quant_weights(gu_t, ni, nf, rng);
            auto wd = make_quant_weights(d_t, nf, ni, rng);
            b.host_slots[size_t(t)].assign(b.down_off + b.d_bytes, 0);
            std::memcpy(b.host_slots[size_t(t)].data(), wg.data(), b.gu_bytes);
            std::memcpy(b.host_slots[size_t(t)].data() + b.gu_bytes, wu.data(), b.gu_bytes);
            std::memcpy(b.host_slots[size_t(t)].data() + b.down_off, wd.data(), b.d_bytes);
            ck(g::memcpy_sync(static_cast<uint8_t*>(b.d_slots_blob->ptr) + b.slot_stride * size_t(t),
                              b.host_slots[size_t(t)].data(), b.down_off + b.d_bytes, g::kHostToDevice));
        }

        std::vector<const void*> h_tab(static_cast<size_t>(n_exp_));
        for (int e = 0; e < n_exp_; ++e) {
            h_tab[size_t(e)] = static_cast<const uint8_t*>(b.d_slots_blob->ptr) + b.slot_stride * size_t(e % n_tpl_);
        }
        b.d_table = std::make_unique<Buffer>(size_t(n_exp_) * sizeof(void*));
        b.d_table->put(h_tab.data(), size_t(n_exp_) * sizeof(void*));
        ck(g::metal::register_indirect(b.d_table->ptr, h_tab.data(), size_t(n_exp_)));
        return b;
    }

    const void* const* table_ptr() const { return static_cast<const void* const*>(d_table->ptr); }
};

// Exact FP32 CPU reference for routed MoE: d_out[slot] = W_down[eid] * (silu(W_gate[eid] * x[tok]) * (W_up[eid] * x[tok]))
std::vector<float> ref_moe_f32(const ExpertBank& bank, const std::vector<float>& x_f32,
                               const std::vector<int32_t>& ids, int n_used) {
    const int count = int(ids.size());
    const auto* gu_tr = ggml_get_type_traits(static_cast<ggml_type>(bank.gu_type));
    const auto* d_tr = ggml_get_type_traits(static_cast<ggml_type>(bank.d_type));
    const size_t gu_rb = q::row_bytes(bank.gu_type, bank.n_embd);
    const size_t d_rb = q::row_bytes(bank.d_type, bank.n_ff);

    // Pre-dequantize the small template bank (<= 8 templates) once in FP32 for fast exact reference.
    std::vector<std::vector<float>> wg_f(size_t(bank.n_tpl), std::vector<float>(size_t(bank.n_ff) * size_t(bank.n_embd)));
    std::vector<std::vector<float>> wu_f(size_t(bank.n_tpl), std::vector<float>(size_t(bank.n_ff) * size_t(bank.n_embd)));
    std::vector<std::vector<float>> wd_f(size_t(bank.n_tpl), std::vector<float>(size_t(bank.n_embd) * size_t(bank.n_ff)));
    for (int t = 0; t < bank.n_tpl; ++t) {
        const uint8_t* slot = bank.host_slots[size_t(t)].data();
        for (int o = 0; o < bank.n_ff; ++o) {
            gu_tr->to_float(slot + size_t(o) * gu_rb, wg_f[size_t(t)].data() + size_t(o) * size_t(bank.n_embd), bank.n_embd);
            gu_tr->to_float(slot + bank.gu_bytes + size_t(o) * gu_rb, wu_f[size_t(t)].data() + size_t(o) * size_t(bank.n_embd), bank.n_embd);
        }
        for (int o = 0; o < bank.n_embd; ++o) {
            d_tr->to_float(slot + bank.down_off + size_t(o) * d_rb, wd_f[size_t(t)].data() + size_t(o) * size_t(bank.n_ff), bank.n_ff);
        }
    }

    std::vector<float> out(size_t(count) * size_t(bank.n_embd), 0.0f);
    std::vector<float> mid(size_t(bank.n_ff));
    for (int c = 0; c < count; ++c) {
        const int eid = ids[size_t(c)];
        if (eid < 0) continue;
        const int tpl = eid % bank.n_tpl;
        const int tok = c / n_used;
        const float* xr = x_f32.data() + size_t(tok) * size_t(bank.n_embd);
        for (int f = 0; f < bank.n_ff; ++f) {
            const float* gr = wg_f[size_t(tpl)].data() + size_t(f) * size_t(bank.n_embd);
            const float* ur = wu_f[size_t(tpl)].data() + size_t(f) * size_t(bank.n_embd);
            double ag = 0.0, au = 0.0;
            for (int j = 0; j < bank.n_embd; ++j) {
                ag += double(gr[j]) * double(xr[j]);
                au += double(ur[j]) * double(xr[j]);
            }
            const double gv = ag;
            mid[size_t(f)] = float((gv / (1.0 + std::exp(-gv))) * au);
        }
        float* yr = out.data() + size_t(c) * size_t(bank.n_embd);
        for (int o = 0; o < bank.n_embd; ++o) {
            const float* dr = wd_f[size_t(tpl)].data() + size_t(o) * size_t(bank.n_ff);
            double acc = 0.0;
            for (int f = 0; f < bank.n_ff; ++f) acc += double(dr[f]) * double(mid[size_t(f)]);
            yr[o] = float(acc);
        }
    }
    return out;
}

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

// Exact FP32 CPU reference for grouped gate+up+SwiGLU output matching grp->member order.
std::vector<float> ref_moe_gu_grouped_f32(const ExpertBank& bank, const std::vector<float>& x_f32,
                                          const HostMmvqIdsGroup& grp, int n_used) {
    const int total = grp.start[grp.n_groups];
    const auto* gu_tr = ggml_get_type_traits(static_cast<ggml_type>(bank.gu_type));
    const size_t gu_rb = q::row_bytes(bank.gu_type, bank.n_embd);

    std::vector<std::vector<float>> wg_f(size_t(bank.n_tpl), std::vector<float>(size_t(bank.n_ff) * size_t(bank.n_embd)));
    std::vector<std::vector<float>> wu_f(size_t(bank.n_tpl), std::vector<float>(size_t(bank.n_ff) * size_t(bank.n_embd)));
    for (int t = 0; t < bank.n_tpl; ++t) {
        const uint8_t* slot = bank.host_slots[size_t(t)].data();
        for (int o = 0; o < bank.n_ff; ++o) {
            gu_tr->to_float(slot + size_t(o) * gu_rb, wg_f[size_t(t)].data() + size_t(o) * size_t(bank.n_embd), bank.n_embd);
            gu_tr->to_float(slot + bank.gu_bytes + size_t(o) * gu_rb, wu_f[size_t(t)].data() + size_t(o) * size_t(bank.n_embd), bank.n_embd);
        }
    }

    std::vector<float> mid(size_t(total) * size_t(bank.n_ff), 0.0f);
    for (int grp_i = 0; grp_i < grp.n_groups; ++grp_i) {
        const int eid = grp.expert_id[grp_i];
        const int tpl = eid % bank.n_tpl;
        for (int c = grp.start[grp_i]; c < grp.start[grp_i + 1]; ++c) {
            const int tok = grp.member[c] / n_used;
            const float* xr = x_f32.data() + size_t(tok) * size_t(bank.n_embd);
            float* mr = mid.data() + size_t(c) * size_t(bank.n_ff);
            for (int f = 0; f < bank.n_ff; ++f) {
                const float* gr = wg_f[size_t(tpl)].data() + size_t(f) * size_t(bank.n_embd);
                const float* ur = wu_f[size_t(tpl)].data() + size_t(f) * size_t(bank.n_embd);
                double ag = 0.0, au = 0.0;
                for (int j = 0; j < bank.n_embd; ++j) {
                    ag += double(gr[j]) * double(xr[j]);
                    au += double(ur[j]) * double(xr[j]);
                }
                mr[f] = std::clamp(float((ag / (1.0 + std::exp(-ag))) * au), -65504.0f, 65504.0f);
            }
        }
    }
    return mid;
}

// Standalone W_down bank supporting arbitrary output dimension `no` (including non-multiple-of-64 tails).
struct DownBank {
    int d_type = 0;
    int ni = 0;
    int no = 0;
    int n_exp = 0;
    int n_tpl = 0;
    size_t d_bytes = 0;
    size_t slot_stride = 0;

    std::vector<std::vector<uint8_t>> host_slots;
    std::unique_ptr<Buffer> d_slots_blob;
    std::unique_ptr<Buffer> d_table;

    static DownBank build(int d_t, int ni_, int no_, int n_exp_, int n_tpl_, uint32_t seed) {
        DownBank b;
        b.d_type = d_t;
        b.ni = ni_;
        b.no = no_;
        b.n_exp = n_exp_;
        b.n_tpl = n_tpl_;
        b.d_bytes = q::row_bytes(d_t, ni_) * size_t(no_);
        b.slot_stride = (b.d_bytes + 63ULL) & ~63ULL;

        std::mt19937 rng(seed);
        b.host_slots.resize(size_t(n_tpl_));
        b.d_slots_blob = std::make_unique<Buffer>(b.slot_stride * size_t(n_tpl_));
        for (int t = 0; t < n_tpl_; ++t) {
            b.host_slots[size_t(t)] = make_quant_weights(d_t, ni_, no_, rng);
            ck(g::memcpy_sync(static_cast<uint8_t*>(b.d_slots_blob->ptr) + b.slot_stride * size_t(t),
                              b.host_slots[size_t(t)].data(), b.d_bytes, g::kHostToDevice));
        }
        std::vector<const void*> h_tab(static_cast<size_t>(n_exp_));
        for (int e = 0; e < n_exp_; ++e) {
            h_tab[size_t(e)] = static_cast<const uint8_t*>(b.d_slots_blob->ptr) + b.slot_stride * size_t(e % n_tpl_);
        }
        b.d_table = std::make_unique<Buffer>(size_t(n_exp_) * sizeof(void*));
        b.d_table->put(h_tab.data(), size_t(n_exp_) * sizeof(void*));
        ck(g::metal::register_indirect(b.d_table->ptr, h_tab.data(), size_t(n_exp_)));
        return b;
    }

    const void* const* table_ptr() const { return static_cast<const void* const*>(d_table->ptr); }
};

std::vector<float> ref_moe_dn_f32(const DownBank& bank, const std::vector<float>& mid_f32,
                                  const HostMmvqIdsGroup& grp, int count) {
    const auto* d_tr = ggml_get_type_traits(static_cast<ggml_type>(bank.d_type));
    const size_t d_rb = q::row_bytes(bank.d_type, bank.ni);
    std::vector<std::vector<float>> wd_f(size_t(bank.n_tpl), std::vector<float>(size_t(bank.no) * size_t(bank.ni)));
    for (int t = 0; t < bank.n_tpl; ++t) {
        const uint8_t* slot = bank.host_slots[size_t(t)].data();
        for (int o = 0; o < bank.no; ++o) {
            d_tr->to_float(slot + size_t(o) * d_rb, wd_f[size_t(t)].data() + size_t(o) * size_t(bank.ni), bank.ni);
        }
    }
    std::vector<float> out(size_t(count) * size_t(bank.no), 0.0f);
    for (int grp_i = 0; grp_i < grp.n_groups; ++grp_i) {
        const int tpl = grp.expert_id[grp_i] % bank.n_tpl;
        for (int c = grp.start[grp_i]; c < grp.start[grp_i + 1]; ++c) {
            const int slot = grp.member[c];
            const float* mr = mid_f32.data() + size_t(c) * size_t(bank.ni);
            float* yr = out.data() + size_t(slot) * size_t(bank.no);
            for (int o = 0; o < bank.no; ++o) {
                const float* dr = wd_f[size_t(tpl)].data() + size_t(o) * size_t(bank.ni);
                double acc = 0.0;
                for (int f = 0; f < bank.ni; ++f) acc += double(dr[f]) * double(mr[f]);
                yr[o] = float(acc);
            }
        }
    }
    return out;
}

int test_override_controls() {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL override: %s\n", msg);
            ++bad;
        }
    };

    md::metal_moe_a10_set_nogather_override(0);
    expect(!md::moe_a10_nogather_enabled(), "nogather override(0) must disable direct gather");
    md::metal_moe_a10_set_nogather_override(1);
    expect(md::moe_a10_nogather_enabled(), "nogather override(1) must enable direct gather");
    md::metal_moe_a10_set_nogather_override(-1);

    md::metal_moe_a10_set_dn_wide_override(0);
    expect(md::moe_a10_dn_wide_cols() == 16, "dn_wide override(0) must select 16 cols");
    md::metal_moe_a10_set_dn_wide_override(16);
    expect(md::moe_a10_dn_wide_cols() == 16, "dn_wide override(16) must select 16 cols");
    md::metal_moe_a10_set_dn_wide_override(32);
    expect(md::moe_a10_dn_wide_cols() == 32, "dn_wide override(32) must select 32 cols");
    md::metal_moe_a10_set_dn_wide_override(64);
    expect(md::moe_a10_dn_wide_cols() == 64, "dn_wide override(64) must select 64 cols");
    md::metal_moe_a10_set_dn_wide_override(-1);

    if (bad == 0) {
        std::printf("PASS moe_a10 nogather/dn_wide override controls (resolved nogather=%d, dn_wide=%d)\n",
                    int(md::moe_a10_nogather_enabled()), md::moe_a10_dn_wide_cols());
    }
    return bad;
}

int test_apple10_policy() {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    bad += test_override_controls();

    // Must allocate 0 scratch bytes when disabled (before enabling override).
    p::metal_dense_a10_set_override(0);
    expect(!p::metal_moe_a10_enabled(), "override(0) must disable moe_a10");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 8, 8), "fits must be false when disabled");
    p::warm_moe_a10_pipelines();
    expect(md::moe_a10_scratch_allocated_bytes() == 0, "disabled warm_moe_a10_pipelines must allocate 0 bytes");

    p::metal_dense_a10_set_override(1);
    expect(p::metal_moe_a10_enabled(), "override(1) must enable moe_a10 on Apple10");
    g::metal::set_optimize(false);
    expect(!p::metal_moe_a10_enabled(), "optimize=false must disable moe_a10");
    g::metal::set_optimize(true);
    expect(p::metal_moe_a10_enabled(), "optimize=true must re-enable moe_a10");

    // Valid Q4_K / Q5_K / Q6_K combinations (A10_BATCH_R32=1 allows M=4..32 with rr<=256)
    p::metal_a10_batch_r32_set_override(1);
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 4, 8), "Q4_K/Q6_K M=4 must fit");
    expect(p::metal_moe_a10_fits(13, 13, 2048, 512, 16, 8), "Q5_K/Q5_K M=16 must fit");
    expect(p::metal_moe_a10_fits(14, 12, 4096, 2048, 16, 8), "Q6_K/Q4_K 4096/2048 M=16 must fit");
    expect(p::metal_moe_a10_fits(12, 12, 256, 256, 4, 4), "min 256/256 n_used=4 must fit");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 20, 8), "Q4_K/Q6_K M=20 must fit under A10_BATCH_R32");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 24, 8), "Q4_K/Q6_K M=24 must fit under A10_BATCH_R32");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 32, 8), "Q4_K/Q6_K M=32 (rr=256) must fit under A10_BATCH_R32");

    // Default-OFF (mode 0) + STRATA_METAL_A10_SMALL_N mode 0/1/2/3 eligibility checks.
    p::metal_a10_small_n_set_override(0);
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 1, 8), "mode 0: M=1 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 2, 8), "mode 0: M=2 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 3, 8), "mode 0: M=3 must be rejected");
    p::metal_a10_small_n_set_override(1);
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 1, 8), "mode 1: M=1 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 2, 8), "mode 1: M=2 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 3, 8), "mode 1: M=3 must be rejected");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 4, 8), "mode 1: M=4 must fit");
    p::metal_a10_small_n_set_override(2);
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 1, 8), "mode 2: M=1 must be rejected");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 2, 8), "mode 2: M=2 must fit");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 3, 8), "mode 2: M=3 must fit");
    p::metal_a10_small_n_set_override(3);
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 1, 8), "mode 3: M=1 must fit");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 2, 8), "mode 3: M=2 must fit");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 3, 8), "mode 3: M=3 must fit");
    p::metal_a10_small_n_set_override(0);

    // Rejected cases
    expect(!p::metal_moe_a10_fits(8, 14, 2048, 512, 8, 8), "Q8_0 gu must be rejected");
    expect(!p::metal_moe_a10_fits(12, 8, 2048, 512, 8, 8), "Q8_0 down must be rejected");
    expect(!p::metal_moe_a10_fits(17, 14, 2048, 512, 8, 8), "IQ4_XS must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 3, 8), "M=3 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 33, 8), "M=33 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 32, 9), "M=32 n_used=9 (rr=288 > 256) must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 8, 0), "n_used=0 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 384, 512, 8, 8), "ni%256!=0 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 384, 8, 8), "n_ff%256!=0 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 4096, 16, 8), "mid_h > 512 KiB must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 256, 256, 16, 17), "rr > 256 must be rejected");

    // A10_BATCH_R32=0 rollback must revert max decode rows to Checkpoint #4 (<=16).
    p::metal_a10_batch_r32_set_override(0);
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 16, 8), "A10_BATCH_R32=0: M=16 must still fit");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 17, 8), "A10_BATCH_R32=0: M=17 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 32, 8), "A10_BATCH_R32=0: M=32 must be rejected");
    p::metal_a10_batch_r32_set_override(-1);

    // x_grp_h > 1 MiB must be rejected under legacy NOGATHER=0, but allowed under NOGATHER=1 when mid_h fits.
    md::metal_moe_a10_set_nogather_override(0);
    expect(!p::metal_moe_a10_fits(12, 14, 4096, 512, 16, 16), "x_grp_h > 1 MiB must be rejected when NOGATHER=0");
    md::metal_moe_a10_set_nogather_override(1);
    expect(p::metal_moe_a10_fits(12, 14, 4096, 512, 16, 16), "NOGATHER=1 must not require x_grp_h");
    md::metal_moe_a10_set_nogather_override(-1);

    p::metal_a10_small_n_set_override(-1);
    p::metal_dense_a10_set_override(-1);
    if (bad == 0) std::printf("PASS Apple10 moe_a10 policy, disabled zero-VRAM, & eligibility checks\n");
    return bad;
}

std::vector<int32_t> make_multi_regime_ids(int M, int n_used) {
    // Construct deterministic routing covering m=1, m=2..4, m=8..16, and m>16 (when rr permits).
    const int rr = M * n_used;
    std::vector<int32_t> ids(size_t(rr), 0);
    if (rr >= 256) {
        // M=32, n_used=8 (rr=256): m=48, 33, 24, 17, 16, 12, 8, 4, 3, 2, rest m=1
        const int sizes[] = {48, 33, 24, 17, 16, 12, 8, 4, 3, 2};
        int pos = 0, eid = 0;
        for (int sz : sizes) {
            for (int k = 0; k < sz && pos < rr; ++k) ids[size_t(pos++)] = eid;
            ++eid;
        }
        while (pos < rr) ids[size_t(pos++)] = eid++;
    } else if (rr >= 192) {
        // M=24, n_used=8 (rr=192): m=37, 24, 17, 16, 12, 8, 4, 3, 2, rest m=1
        const int sizes[] = {37, 24, 17, 16, 12, 8, 4, 3, 2};
        int pos = 0, eid = 0;
        for (int sz : sizes) {
            for (int k = 0; k < sz && pos < rr; ++k) ids[size_t(pos++)] = eid;
            ++eid;
        }
        while (pos < rr) ids[size_t(pos++)] = eid++;
    } else if (rr >= 64) {
        // m=21, 16, 11, 8, 4, 2, rest m=1
        const int sizes[] = {21, 16, 11, 8, 4, 2};
        int pos = 0, eid = 0;
        for (int sz : sizes) {
            for (int k = 0; k < sz && pos < rr; ++k) ids[size_t(pos++)] = eid;
            ++eid;
        }
        while (pos < rr) ids[size_t(pos++)] = eid++;
    } else {
        // M=4, n_used=8 (rr=32): m=17, 8, 4, 2, 1
        const int sizes[] = {17, 8, 4, 2, 1};
        int pos = 0, eid = 0;
        for (int sz : sizes) {
            for (int k = 0; k < sz && pos < rr; ++k) ids[size_t(pos++)] = eid;
            ++eid;
        }
    }
    return ids;
}

int test_apple10_gu_direct_parity(g::Stream s) {
    struct GuFmt {
        const char* name;
        int gu_type;
    };
    const GuFmt fmts[] = {
        {"Q4_K", 12},
        {"Q5_K", 13},
        {"Q6_K", 14},
    };
    constexpr int kNi = 1024, kNFf = 512, kNUsed = 8;
    constexpr float kRelTol = 3e-3f;
    int bad = 0;
    int total_checks = 0;
    float worst_rel = 0.0f;

    Buffer d_grp(k::kMmvqIdsGroupBytes);
    for (size_t fi = 0; fi < std::size(fmts); ++fi) {
        const auto& fc = fmts[fi];
        auto bank = ExpertBank::build(fc.gu_type, fc.gu_type, kNi, kNFf, 128, 8, uint32_t(11000 + fi * 97));

        struct RunSpec {
            const char* tag;
            int M;
            std::vector<int32_t> ids;
        };
        std::vector<RunSpec> runs;
        for (int M : {4, 8, 12, 15, 16, 20, 24, 32}) {
            runs.push_back({"zipf", M, gen_routing(64, kNUsed, M, 1.2, uint32_t(12000 + fi * 31 + M))});
            runs.push_back({"unif", M, gen_routing(64, kNUsed, M, 0.0, uint32_t(13000 + fi * 31 + M))});
        }
        runs.push_back({"regime_m4", 4, make_multi_regime_ids(4, kNUsed)});
        runs.push_back({"regime_m12", 12, make_multi_regime_ids(12, kNUsed)});
        runs.push_back({"regime_m24", 24, make_multi_regime_ids(24, kNUsed)});
        runs.push_back({"regime_m32", 32, make_multi_regime_ids(32, kNUsed)});

        for (const auto& rs : runs) {
            const int rr = rs.M * kNUsed;
            auto x_host = make_unit_rms_x(rs.M, kNi, uint32_t(14000 + total_checks));
            Buffer d_x(x_host);
            Buffer d_xh(size_t(rs.M) * size_t(kNi) * sizeof(uint16_t));
            md::dense_a10_f32_to_half_raw(d_x.as(), d_xh.ptr, rs.M * kNi, s);

            Buffer d_ids(size_t(rr) * sizeof(int32_t));
            d_ids.put(rs.ids.data(), size_t(rr) * sizeof(int32_t));
            ck(g::memset_async(d_grp.ptr, 0xFF, k::kMmvqIdsGroupBytes, s));
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);

            Buffer d_mid(size_t(rr) * size_t(kNFf) * sizeof(uint16_t));
            ck(g::memset_async(d_mid.ptr, 0xFF, size_t(rr) * size_t(kNFf) * sizeof(uint16_t), s));
            const bool ok = md::moe_a10_gu_direct_raw(
                fc.gu_type, bank.table_ptr(), 0ULL, bank.gu_bytes, d_grp.ptr, d_xh.ptr, d_mid.ptr,
                kNi, kNFf, rs.M, rr, kNUsed, s);
            if (!ok) {
                std::printf("FAIL gu_direct %s %s M=%d: dispatch returned false\n", fc.name, rs.tag, rs.M);
                ++bad;
                ++total_checks;
                continue;
            }
            ck(g::stream_synchronize(s));

            HostMmvqIdsGroup got_grp{};
            ck(g::memcpy_sync(&got_grp, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
            auto ref = ref_moe_gu_grouped_f32(bank, x_host, got_grp, kNUsed);
            auto got_h = d_mid.read<uint16_t>(size_t(rr) * size_t(kNFf));
            std::vector<float> got_f(got_h.size());
            for (size_t i = 0; i < got_h.size(); ++i) got_f[i] = ggml_fp16_to_fp32(got_h[i]);

            auto st = eval_l2_err(got_f, ref);
            worst_rel = std::max(worst_rel, st.rel_err);
            ++total_checks;
            if (!st.finite || st.rel_err >= kRelTol) {
                std::printf("FAIL gu_direct %s %s M=%d: finite=%d max_abs=%g rel_err=%.3e (tol=%.1e)\n",
                            fc.name, rs.tag, rs.M, int(st.finite), st.max_abs, st.rel_err, kRelTol);
                ++bad;
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS Apple10 NOGATHER=1 gu_direct isolated parity: %d/%d cases (Q4_K/Q5_K/Q6_K, M=4..32, all m regimes), worst rel_err=%.3e\n",
                    total_checks, total_checks, worst_rel);
    }
    return bad;
}

int test_apple10_gu_m2r_parity(g::Stream s) {
    struct GuFmt {
        const char* name;
        const char* tag;
        int gu_type;
    };
    const GuFmt fmts[] = {
        {"Q4_K", "q4_K", 12},
        {"Q5_K", "q5_K", 13},
        {"Q6_K", "q6_K", 14},
    };
    struct HostMoeA10Args {
        const void* p[4]{};
        uint64_t row_bytes = 0;
        uint64_t w_off = 0;
        uint64_t up_off = 0;
        int32_t ni = 0;
        int32_t no = 0;
        int32_t n_groups_cap = 0;
        int32_t n_used = 8;
    };
    static_assert(sizeof(HostMoeA10Args) == 72);

    const auto& src = md::moe_a10_source();
    constexpr int kNi = 1024, kNUsed = 8;
    const int n_ffs[] = {512, 513, 257};
    constexpr float kRelTol = 3e-3f;
    int bad = 0;
    int total_checks = 0;
    float worst_vs_coop = 0.0f;
    float worst_vs_cpu = 0.0f;

    Buffer d_grp(k::kMmvqIdsGroupBytes);
    for (size_t fi = 0; fi < std::size(fmts); ++fi) {
        const auto& fc = fmts[fi];
        std::string err;
        const std::string kn_base = std::string("poly_a10_moe_gu_direct_") + fc.tag;
        const std::string kn_m2r = std::string("poly_a10_moe_gu_direct_m2r_") + fc.tag;
        auto* p_base = g::metal::pipeline("poly_moe_a10", src.c_str(), kn_base.c_str(), err);
        auto* p_m2r = g::metal::pipeline("poly_moe_a10", src.c_str(), kn_m2r.c_str(), err);
        if (!p_base || !p_m2r) {
            std::printf("FAIL gu_m2r compile %s: %s\n", fc.name, err.c_str());
            ++bad;
            continue;
        }
        for (int n_ff : n_ffs) {
            // Standalone [gate | up] bank so non-multiple-of-256 `n_ff` (513, 257) never hits down-weight block rounding.
            const size_t gu_rb = q::row_bytes(fc.gu_type, kNi);
            const size_t gu_bytes = gu_rb * size_t(n_ff);
            const size_t slot_stride = (2ULL * gu_bytes + 63ULL) & ~63ULL;
            constexpr int kNExp = 64, kNTpl = 4;
            std::mt19937 rng(uint32_t(31000 + fi * 1000 + n_ff));
            std::vector<std::vector<uint8_t>> tpls(static_cast<size_t>(kNTpl));
            Buffer d_blob(slot_stride * size_t(kNTpl));
            for (int t = 0; t < kNTpl; ++t) {
                auto wg = make_quant_weights(fc.gu_type, kNi, n_ff, rng);
                auto wu = make_quant_weights(fc.gu_type, kNi, n_ff, rng);
                tpls[size_t(t)].assign(2ULL * gu_bytes, 0);
                std::memcpy(tpls[size_t(t)].data(), wg.data(), gu_bytes);
                std::memcpy(tpls[size_t(t)].data() + gu_bytes, wu.data(), gu_bytes);
                ck(g::memcpy_sync(static_cast<uint8_t*>(d_blob.ptr) + slot_stride * size_t(t),
                                  tpls[size_t(t)].data(), 2ULL * gu_bytes, g::kHostToDevice));
            }
            std::vector<const void*> h_tab(static_cast<size_t>(kNExp));
            for (int e = 0; e < kNExp; ++e) {
                h_tab[size_t(e)] = static_cast<const uint8_t*>(d_blob.ptr) + slot_stride * size_t(e % kNTpl);
            }
            Buffer d_tab(size_t(kNExp) * sizeof(void*));
            d_tab.put(h_tab.data(), size_t(kNExp) * sizeof(void*));
            ck(g::metal::register_indirect(d_tab.ptr, h_tab.data(), size_t(kNExp)));
            const auto* gu_tr = ggml_get_type_traits(static_cast<ggml_type>(fc.gu_type));
            std::vector<std::vector<float>> wg_f(size_t(kNTpl), std::vector<float>(size_t(n_ff) * size_t(kNi)));
            std::vector<std::vector<float>> wu_f(size_t(kNTpl), std::vector<float>(size_t(n_ff) * size_t(kNi)));
            for (int t = 0; t < kNTpl; ++t) {
                const uint8_t* slot = tpls[size_t(t)].data();
                for (int o = 0; o < n_ff; ++o) {
                    gu_tr->to_float(slot + size_t(o) * gu_rb, wg_f[size_t(t)].data() + size_t(o) * size_t(kNi), kNi);
                    gu_tr->to_float(slot + gu_bytes + size_t(o) * gu_rb, wu_f[size_t(t)].data() + size_t(o) * size_t(kNi), kNi);
                }
            }
            struct Case {
                const char* tag;
                int M;
                std::vector<int32_t> ids;
            };
            std::vector<Case> cases;
            // All m==2 (ng=16, count=32)
            {
                std::vector<int32_t> ids(32);
                for (int i = 0; i < 32; ++i) ids[size_t(i)] = (i / 2) * 3;
                cases.push_back({"all_m2", 4, std::move(ids)});
            }
            // Mixed {17, 3, 2, 2, 2, 2, 1, 1, 1, 1} (count=32)
            {
                std::vector<int32_t> ids;
                const int sz[] = {17, 3, 2, 2, 2, 2, 1, 1, 1, 1};
                for (size_t g = 0; g < std::size(sz); ++g) {
                    for (int r = 0; r < sz[g]; ++r) ids.push_back(int32_t(g * 5));
                }
                cases.push_back({"mixed_m1_2_3_17", 4, std::move(ids)});
            }
            for (const auto& c : cases) {
                const int rr = c.M * kNUsed;
                auto x_host = make_unit_rms_x(c.M, kNi, uint32_t(32000 + total_checks));
                Buffer d_x(x_host);
                Buffer d_xh(size_t(c.M) * size_t(kNi) * sizeof(uint16_t));
                md::dense_a10_f32_to_half_raw(d_x.as(), d_xh.ptr, c.M * kNi, s);

                Buffer d_ids(size_t(rr) * sizeof(int32_t));
                d_ids.put(c.ids.data(), size_t(rr) * sizeof(int32_t));
                ck(g::memset_async(d_grp.ptr, 0xFF, k::kMmvqIdsGroupBytes, s));
                p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);
                ck(g::stream_synchronize(s));

                HostMmvqIdsGroup got_grp{};
                ck(g::memcpy_sync(&got_grp, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
                std::vector<float> cpu_ref(size_t(got_grp.start[got_grp.n_groups]) * size_t(n_ff), 0.0f);
                for (int gi = 0; gi < got_grp.n_groups; ++gi) {
                    const int tpl = got_grp.expert_id[gi] % kNTpl;
                    for (int row = got_grp.start[gi]; row < got_grp.start[gi + 1]; ++row) {
                        const int tok = got_grp.member[row] / kNUsed;
                        const float* xr = x_host.data() + size_t(tok) * size_t(kNi);
                        float* mr = cpu_ref.data() + size_t(row) * size_t(n_ff);
                        for (int f = 0; f < n_ff; ++f) {
                            const float* gr = wg_f[size_t(tpl)].data() + size_t(f) * size_t(kNi);
                            const float* ur = wu_f[size_t(tpl)].data() + size_t(f) * size_t(kNi);
                            double ag = 0.0, au = 0.0;
                            for (int j = 0; j < kNi; ++j) {
                                ag += double(gr[j]) * double(xr[j]);
                                au += double(ur[j]) * double(xr[j]);
                            }
                            mr[f] = std::clamp(float((ag / (1.0 + std::exp(-ag))) * au), -65504.0f, 65504.0f);
                        }
                    }
                }

                Buffer d_mid_base(size_t(rr) * size_t(n_ff) * sizeof(uint16_t));
                Buffer d_mid_m2r(size_t(rr) * size_t(n_ff) * sizeof(uint16_t));
                ck(g::memset_async(d_mid_base.ptr, 0xFF, size_t(rr) * size_t(n_ff) * sizeof(uint16_t), s));
                ck(g::memset_async(d_mid_m2r.ptr, 0xFF, size_t(rr) * size_t(n_ff) * sizeof(uint16_t), s));

                HostMoeA10Args a{};
                a.p[0] = d_tab.ptr;
                a.p[1] = d_grp.ptr;
                a.p[2] = d_xh.ptr;
                a.row_bytes = gu_rb;
                a.w_off = 0ULL;
                a.up_off = gu_bytes;
                a.ni = kNi;
                a.no = n_ff;
                a.n_groups_cap = rr;
                a.n_used = kNUsed;
                const g::metal::Access modes[4] = {
                    g::metal::Access::R, g::metal::Access::R, g::metal::Access::R, g::metal::Access::W};
                const size_t sizes[4] = {
                    0ULL, k::kMmvqIdsGroupBytes, size_t(c.M) * size_t(kNi) * 2ULL, size_t(rr) * size_t(n_ff) * 2ULL};
                const g::metal::Grid grid{uint32_t((n_ff + 15) / 16), uint32_t(rr), 1u};

                a.p[3] = d_mid_base.ptr;
                ck(g::metal::dispatch(s, p_base, &a, sizeof(a), grid, {256u, 1u, 1u}, 0,
                                      {a.p, 4u, true, d_tab.ptr, modes, sizes, true}));
                a.p[3] = d_mid_m2r.ptr;
                ck(g::metal::dispatch(s, p_m2r, &a, sizeof(a), grid, {256u, 1u, 1u}, 0,
                                      {a.p, 4u, true, d_tab.ptr, modes, sizes, true}));
                ck(g::stream_synchronize(s));

                auto h_base = d_mid_base.read<uint16_t>(size_t(rr) * size_t(n_ff));
                auto h_m2r = d_mid_m2r.read<uint16_t>(size_t(rr) * size_t(n_ff));
                std::vector<float> f_base(h_base.size()), f_m2r(h_m2r.size());
                for (size_t i = 0; i < h_base.size(); ++i) {
                    f_base[i] = ggml_fp16_to_fp32(h_base[i]);
                    f_m2r[i] = ggml_fp16_to_fp32(h_m2r[i]);
                }
                auto st_coop = eval_l2_err(f_m2r, f_base);
                auto st_cpu = eval_l2_err(f_m2r, cpu_ref);
                worst_vs_coop = std::max(worst_vs_coop, st_coop.rel_err);
                worst_vs_cpu = std::max(worst_vs_cpu, st_cpu.rel_err);
                ++total_checks;
                if (!st_coop.finite || st_coop.rel_err >= kRelTol || !st_cpu.finite || st_cpu.rel_err >= kRelTol) {
                    std::printf("FAIL gu_m2r %s n_ff=%d %s: vs_coop(fin=%d rel=%.3e) vs_cpu(fin=%d rel=%.3e)\n",
                                fc.name, n_ff, c.tag, int(st_coop.finite), st_coop.rel_err,
                                int(st_cpu.finite), st_cpu.rel_err);
                    ++bad;
                }
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS Apple10 GU_M2R parity: %d/%d cases (Q4_K/Q5_K/Q6_K, n_ff=512/513/257, m==2 & mixed), worst vs_coop=%.3e vs_cpu=%.3e\n",
                    total_checks, total_checks, worst_vs_coop, worst_vs_cpu);
    }
    return bad;
}

int test_apple10_dn_wide_parity(g::Stream s) {
    struct DnFmt {
        const char* name;
        int d_type;
    };
    const DnFmt fmts[] = {
        {"Q6_K", 14},
        {"Q5_K", 13},
        {"Q4_K", 12},
    };
    constexpr int kNi = 512, kNUsed = 8;
    constexpr float kRelTol = 3e-3f;
    // Standard aligned width + non-multiple-of-64 / non-multiple-of-16 / non-multiple-of-4 tail widths.
    const int tail_nos[] = {272, 288, 304, 276, 275};
    int bad = 0;
    int total_checks = 0;
    float worst_rel = 0.0f;

    Buffer d_grp(k::kMmvqIdsGroupBytes);
    for (size_t fi = 0; fi < std::size(fmts); ++fi) {
        const auto& fc = fmts[fi];

        // 1) Standard width (no=1024) across M in {4, 8, 12, 15, 16, 20, 24, 32} and DN_WIDE in {16, 32, 64}
        {
            const int no = 1024;
            auto bank = DownBank::build(fc.d_type, kNi, no, 128, 8, uint32_t(21000 + fi * 97));
            for (int M : {4, 8, 12, 15, 16, 20, 24, 32}) {
                const int rr = M * kNUsed;
                std::vector<std::pair<const char*, std::vector<int32_t>>> routings = {
                    {"zipf", gen_routing(64, kNUsed, M, 1.2, uint32_t(22000 + fi * 31 + M))},
                    {"unif", gen_routing(64, kNUsed, M, 0.0, uint32_t(23000 + fi * 31 + M))},
                };
                if (M == 24 || M == 32) routings.push_back({"regime", make_multi_regime_ids(M, kNUsed)});

                for (const auto& [tag, ids] : routings) {
                    auto mid_f = make_unit_rms_x(rr, kNi, uint32_t(24000 + total_checks));
                    Buffer d_mid_f(mid_f);
                    Buffer d_mid_h(size_t(rr) * size_t(kNi) * sizeof(uint16_t));
                    md::dense_a10_f32_to_half_raw(d_mid_f.as(), d_mid_h.ptr, rr * kNi, s);

                    Buffer d_ids(size_t(rr) * sizeof(int32_t));
                    d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
                    p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);
                    ck(g::stream_synchronize(s));

                    HostMmvqIdsGroup got_grp{};
                    ck(g::memcpy_sync(&got_grp, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
                    auto ref = ref_moe_dn_f32(bank, mid_f, got_grp, rr);

                    Buffer d_out(size_t(rr) * size_t(no) * sizeof(float));
                    for (int wide : {16, 32, 64}) {
                        ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(no) * sizeof(float), s));
                        const bool ok = md::moe_a10_down_wide_raw(
                            fc.d_type, bank.table_ptr(), 0ULL, d_grp.ptr, d_mid_h.ptr, d_out.as(),
                            kNi, no, rr, kNUsed, wide, s);
                        if (!ok) {
                            std::printf("FAIL dn_wide %s %s M=%d no=%d wide=%d: dispatch returned false\n",
                                        fc.name, tag, M, no, wide);
                            ++bad;
                            ++total_checks;
                            continue;
                        }
                        ck(g::stream_synchronize(s));
                        auto got = d_out.read(size_t(rr) * size_t(no));
                        auto st = eval_l2_err(got, ref);
                        worst_rel = std::max(worst_rel, st.rel_err);
                        ++total_checks;
                        if (!st.finite || st.rel_err >= kRelTol) {
                            std::printf("FAIL dn_wide %s %s M=%d no=%d wide=%d: finite=%d max_abs=%g rel_err=%.3e\n",
                                        fc.name, tag, M, no, wide, int(st.finite), st.max_abs, st.rel_err);
                            ++bad;
                        }
                    }
                }
            }
        }

        // 2) Non-multiple-of-64 (and non-multiple-of-16/4) `no` tail checks across DN_WIDE in {16, 32, 64}
        for (int no : tail_nos) {
            auto bank = DownBank::build(fc.d_type, kNi, no, 128, 4, uint32_t(25000 + fi * 1000 + no));
            for (int M : {4, 8, 24, 32}) {
                const int rr = M * kNUsed;
                const auto ids = (M >= 24) ? make_multi_regime_ids(M, kNUsed)
                                           : gen_routing(64, kNUsed, M, 1.2, uint32_t(26000 + fi * 100 + no + M));
                auto mid_f = make_unit_rms_x(rr, kNi, uint32_t(27000 + total_checks));
                Buffer d_mid_f(mid_f);
                Buffer d_mid_h(size_t(rr) * size_t(kNi) * sizeof(uint16_t));
                md::dense_a10_f32_to_half_raw(d_mid_f.as(), d_mid_h.ptr, rr * kNi, s);

                Buffer d_ids(size_t(rr) * sizeof(int32_t));
                d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
                p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);
                ck(g::stream_synchronize(s));

                HostMmvqIdsGroup got_grp{};
                ck(g::memcpy_sync(&got_grp, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
                auto ref = ref_moe_dn_f32(bank, mid_f, got_grp, rr);

                Buffer d_out(size_t(rr) * size_t(no) * sizeof(float));
                for (int wide : {16, 32, 64}) {
                    ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(no) * sizeof(float), s));
                    const bool ok = md::moe_a10_down_wide_raw(
                        fc.d_type, bank.table_ptr(), 0ULL, d_grp.ptr, d_mid_h.ptr, d_out.as(),
                        kNi, no, rr, kNUsed, wide, s);
                    if (!ok) {
                        std::printf("FAIL dn_tail %s M=%d no=%d wide=%d: dispatch returned false\n",
                                    fc.name, M, no, wide);
                        ++bad;
                        ++total_checks;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    auto got = d_out.read(size_t(rr) * size_t(no));
                    auto st = eval_l2_err(got, ref);
                    worst_rel = std::max(worst_rel, st.rel_err);
                    ++total_checks;
                    if (!st.finite || st.rel_err >= kRelTol) {
                        std::printf("FAIL dn_tail %s M=%d no=%d wide=%d: finite=%d max_abs=%g rel_err=%.3e\n",
                                    fc.name, M, no, wide, int(st.finite), st.max_abs, st.rel_err);
                        ++bad;
                    }
                }
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS Apple10 DN_WIDE in {16, 32, 64} isolated + non-mult-64 tail parity: %d/%d cases, worst rel_err=%.3e\n",
                    total_checks, total_checks, worst_rel);
    }
    return bad;
}

int test_apple10_moe_parity(g::Stream s, bool nogather, const std::vector<int>& dn_wides) {
    struct FmtCase {
        const char* name;
        int gu_type;
        int d_type;
        int ni;
        int n_ff;
    };
    const FmtCase fmt_cases[] = {
        {"Q4_K/Q6_K", 12, 14, 1024, 512},
        {"Q5_K/Q5_K", 13, 13, 1024, 512},
        {"Q4_K/Q4_K", 12, 12, 1024, 512},
        {"Q6_K/Q6_K", 14, 14, 1024, 512},
        {"Q6_K/Q4_K", 14, 12, 1024, 512},
    };
    constexpr float kRelTol = 3e-3f;
    int bad = 0;
    int total_checks = 0;
    float worst_rel = 0.0f;

    md::metal_moe_a10_set_nogather_override(nogather ? 1 : 0);

    Buffer d_grp(k::kMmvqIdsGroupBytes);
    for (size_t fi = 0; fi < std::size(fmt_cases); ++fi) {
        const auto& fc = fmt_cases[fi];
        auto bank = ExpertBank::build(fc.gu_type, fc.d_type, fc.ni, fc.n_ff, 64, 8, uint32_t(1000 + fi * 97));

        struct RunSpec {
            const char* tag;
            int M;
            int n_used;
            std::vector<int32_t> ids;
        };
        std::vector<RunSpec> runs;
        for (int M : {4, 8, 12, 15, 16, 20, 24, 32}) {
            runs.push_back({"zipf", M, 8, gen_routing(64, 8, M, 1.2, uint32_t(2000 + fi * 31 + M))});
            runs.push_back({"unif", M, 8, gen_routing(64, 8, M, 0.0, uint32_t(3000 + fi * 31 + M))});
        }
        // Non-8 n_used check (n_used = 4)
        runs.push_back({"nused4", 8, 4, gen_routing(32, 4, 8, 1.0, uint32_t(4000 + fi))});
        // m > 16 duplicate-expert stress test (m=37, 17, 9, 1 -> tiles 16+16+5, 16+1, 9, 1)
        {
            std::vector<int32_t> dup_ids(64, 0);
            for (int i = 37; i < 54; ++i) dup_ids[size_t(i)] = 1;
            for (int i = 54; i < 63; ++i) dup_ids[size_t(i)] = 2;
            dup_ids[63] = 3;
            runs.push_back({"dup_m_gt_16", 8, 8, dup_ids});
        }

        for (const auto& rs : runs) {
            if (rs.M > p::metal_a10_max_decode_rows()) continue;
            const int rr = rs.M * rs.n_used;
            auto x_host = make_unit_rms_x(rs.M, fc.ni, uint32_t(5000 + total_checks));
            auto ref = ref_moe_f32(bank, x_host, rs.ids, rs.n_used);

            Buffer d_x(x_host);
            Buffer d_ids(size_t(rr) * sizeof(int32_t));
            d_ids.put(rs.ids.data(), size_t(rr) * sizeof(int32_t));
            Buffer d_out(size_t(rr) * size_t(fc.ni) * sizeof(float));

            std::unique_ptr<Buffer> d_xh_ext;
            void* xh = nullptr;
            if (rs.M <= p::metal_a10_max_decode_rows()) {
                xh = p::metal_dense_a10_to_half(d_x.as(), fc.ni, rs.M, s, false);
            } else {
                d_xh_ext = std::make_unique<Buffer>(size_t(rs.M) * size_t(fc.ni) * sizeof(uint16_t));
                md::dense_a10_f32_to_half_raw(d_x.as(), d_xh_ext->ptr, rs.M * fc.ni, s);
                xh = d_xh_ext->ptr;
            }
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);

            for (int dn_wide : dn_wides) {
                md::metal_moe_a10_set_dn_wide_override(dn_wide);
                ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(fc.ni) * sizeof(float), s));
                const bool ok_gu = xh && p::metal_moe_a10_gu(fc.gu_type, bank.table_ptr(), bank.gu_bytes,
                                                             d_grp.ptr, xh, fc.ni, fc.n_ff, rs.M, rs.n_used, s);
                const bool ok_dn = ok_gu && p::metal_moe_a10_down(fc.d_type, bank.table_ptr(), bank.down_off,
                                                                  d_grp.ptr, d_out.as(), fc.n_ff, fc.ni, rs.M, rs.n_used, s);
                if (!ok_dn) {
                    std::printf("FAIL %s %s M=%d n_used=%d (nogather=%d dn_wide=%d): dispatch returned false\n",
                                fc.name, rs.tag, rs.M, rs.n_used, int(nogather), dn_wide);
                    ++bad;
                    ++total_checks;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto got = d_out.read(size_t(rr) * size_t(fc.ni));
                auto st = eval_l2_err(got, ref);
                worst_rel = std::max(worst_rel, st.rel_err);
                ++total_checks;
                if (!st.finite || st.rel_err >= kRelTol) {
                    std::printf("FAIL %s %s M=%d n_used=%d (nogather=%d dn_wide=%d): finite=%d max_abs=%g rel_err=%.3e (tol=%.1e)\n",
                                fc.name, rs.tag, rs.M, rs.n_used, int(nogather), dn_wide,
                                int(st.finite), st.max_abs, st.rel_err, kRelTol);
                    ++bad;
                }
            }
        }
    }

    md::metal_moe_a10_set_nogather_override(-1);
    md::metal_moe_a10_set_dn_wide_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 moe_a10 e2e parity (nogather=%d, %zu widths): %d/%d cases (M=4..32), worst rel_err=%.3e\n",
                    int(nogather), dn_wides.size(), total_checks, total_checks, worst_rel);
    }
    return bad;
}

int test_apple10_small_n_moe_parity(g::Stream s, bool nogather) {
    struct FmtCase {
        const char* name;
        int gu_type;
        int d_type;
        int ni;
        int n_ff;
    };
    const FmtCase fmt_cases[] = {
        {"Q4_K/Q6_K", 12, 14, 1024, 512},
        {"Q5_K/Q5_K", 13, 13, 1024, 512},
        {"Q6_K/Q6_K", 14, 14, 1024, 512},
    };
    constexpr float kRelTol = 3e-3f;
    int bad = 0;
    int total_checks = 0;
    float worst_rel = 0.0f;

    p::metal_a10_small_n_set_override(3);
    md::metal_moe_a10_set_nogather_override(nogather ? 1 : 0);

    Buffer d_grp(k::kMmvqIdsGroupBytes);
    for (size_t fi = 0; fi < std::size(fmt_cases); ++fi) {
        const auto& fc = fmt_cases[fi];
        auto bank = ExpertBank::build(fc.gu_type, fc.d_type, fc.ni, fc.n_ff, 32, 8, uint32_t(7100 + fi * 97));

        struct RunSpec {
            const char* tag;
            int M;
            int n_used;
            std::vector<int32_t> ids;
        };
        std::vector<RunSpec> runs;
        for (int M : {1, 2, 3}) {
            const int rr = M * 8;
            // All-distinct experts (pure m==1 0-TGSM path).
            std::vector<int32_t> distinct_ids(static_cast<size_t>(rr));
            for (int i = 0; i < rr; ++i) distinct_ids[size_t(i)] = i % 32;
            runs.push_back({"distinct_m1", M, 8, distinct_ids});
            // Shared experts across tokens (exercises m==2 and m==3 COOP_K4 paths alongside m==1).
            if (M >= 2) {
                std::vector<int32_t> shared_ids(static_cast<size_t>(rr));
                for (int t = 0; t < M; ++t) {
                    for (int k = 0; k < 8; ++k) {
                        shared_ids[size_t(t * 8 + k)] = (k < 4) ? k : (4 + t * 4 + (k - 4));
                    }
                }
                runs.push_back({"shared_m23", M, 8, shared_ids});
            }
        }

        for (const auto& rs : runs) {
            if (!p::metal_moe_a10_fits(fc.gu_type, fc.d_type, fc.ni, fc.n_ff, rs.M, rs.n_used)) {
                std::printf("FAIL small_n moe_a10_fits(%s %s M=%d): expected true in mode 3\n",
                            fc.name, rs.tag, rs.M);
                ++bad;
                continue;
            }
            const int rr = rs.M * rs.n_used;
            auto x_host = make_unit_rms_x(rs.M, fc.ni, uint32_t(7500 + total_checks));
            auto ref = ref_moe_f32(bank, x_host, rs.ids, rs.n_used);

            Buffer d_x(x_host);
            Buffer d_ids(size_t(rr) * sizeof(int32_t));
            d_ids.put(rs.ids.data(), size_t(rr) * sizeof(int32_t));
            Buffer d_out(size_t(rr) * size_t(fc.ni) * sizeof(float));

            void* xh = p::metal_dense_a10_to_half(d_x.as(), fc.ni, rs.M, s, false);
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);

            for (int dn_wide : {16, 32, 64}) {
                md::metal_moe_a10_set_dn_wide_override(dn_wide);
                ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(fc.ni) * sizeof(float), s));
                const bool ok_gu = xh && p::metal_moe_a10_gu(fc.gu_type, bank.table_ptr(), bank.gu_bytes,
                                                             d_grp.ptr, xh, fc.ni, fc.n_ff, rs.M, rs.n_used, s);
                const bool ok_dn = ok_gu && p::metal_moe_a10_down(fc.d_type, bank.table_ptr(), bank.down_off,
                                                                  d_grp.ptr, d_out.as(), fc.n_ff, fc.ni, rs.M, rs.n_used, s);
                if (!ok_dn) {
                    std::printf("FAIL small_n %s %s M=%d (nogather=%d dn_wide=%d): dispatch returned false\n",
                                fc.name, rs.tag, rs.M, int(nogather), dn_wide);
                    ++bad;
                    ++total_checks;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto got = d_out.read(size_t(rr) * size_t(fc.ni));
                auto st = eval_l2_err(got, ref);
                worst_rel = std::max(worst_rel, st.rel_err);
                ++total_checks;
                if (!st.finite || st.rel_err >= kRelTol) {
                    std::printf("FAIL small_n %s %s M=%d (nogather=%d dn_wide=%d): finite=%d max_abs=%g rel_err=%.3e\n",
                                fc.name, rs.tag, rs.M, int(nogather), dn_wide,
                                int(st.finite), st.max_abs, st.rel_err);
                    ++bad;
                }
            }
        }
    }

    md::metal_moe_a10_set_nogather_override(-1);
    md::metal_moe_a10_set_dn_wide_override(-1);
    p::metal_a10_small_n_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 moe_a10 small_n parity (M=1..3, nogather=%d): %d/%d cases, worst rel_err=%.3e\n",
                    int(nogather), total_checks, total_checks, worst_rel);
    }
    return bad;
}

int test_apple10_graph_replay_cfg(g::Stream s, bool nogather, int dn_wide) {
    md::metal_moe_a10_set_nogather_override(nogather ? 1 : 0);
    md::metal_moe_a10_set_dn_wide_override(dn_wide);
    p::warm_moe_a10_pipelines();

    const int ni = 2048, n_ff = 512, M = 12, n_used = 8, rr = M * n_used;
    auto bank = ExpertBank::build(12, 14, ni, n_ff, 256, 8, 7777);
    auto ids = gen_routing(256, n_used, M, 1.2, 8888);
    auto x_host = make_unit_rms_x(M, ni, 9999);
    auto ref = ref_moe_f32(bank, x_host, ids, n_used);

    Buffer d_x(x_host);
    Buffer d_ids(size_t(rr) * sizeof(int32_t));
    d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
    Buffer d_grp(k::kMmvqIdsGroupBytes);
    Buffer d_out(size_t(rr) * size_t(ni) * sizeof(float));

    auto run_seq = [&]() -> bool {
        void* xh = p::metal_dense_a10_to_half(d_x.as(), ni, M, s, false);
        if (!xh) return false;
        p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);
        if (!p::metal_moe_a10_gu(12, bank.table_ptr(), bank.gu_bytes, d_grp.ptr, xh, ni, n_ff, M, n_used, s)) {
            return false;
        }
        return p::metal_moe_a10_down(14, bank.table_ptr(), bank.down_off, d_grp.ptr, d_out.as(), n_ff, ni, M, n_used, s);
    };

    // Eager baseline
    ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(ni) * sizeof(float), s));
    if (!run_seq()) {
        std::printf("FAIL graph_replay(nogather=%d, dn_wide=%d): eager sequence failed\n", int(nogather), dn_wide);
        md::metal_moe_a10_set_nogather_override(-1);
        md::metal_moe_a10_set_dn_wide_override(-1);
        return 1;
    }
    ck(g::stream_synchronize(s));
    auto eager = d_out.read(size_t(rr) * size_t(ni));
    auto st = eval_l2_err(eager, ref);
    if (!st.finite || st.rel_err >= 3e-3f) {
        std::printf("FAIL graph_replay(nogather=%d, dn_wide=%d) eager parity: finite=%d rel_err=%.3e\n",
                    int(nogather), dn_wide, int(st.finite), st.rel_err);
        md::metal_moe_a10_set_nogather_override(-1);
        md::metal_moe_a10_set_dn_wide_override(-1);
        return 1;
    }

    // Capture into Metal ICB Graph
    ck(g::begin_capture(s));
    const bool cap_ok = run_seq();
    g::Graph gr{};
    ck(g::end_capture(s, &gr));
    if (!cap_ok) {
        g::graph_destroy(gr);
        std::printf("FAIL graph_replay(nogather=%d, dn_wide=%d): capture sequence failed\n", int(nogather), dn_wide);
        md::metal_moe_a10_set_nogather_override(-1);
        md::metal_moe_a10_set_dn_wide_override(-1);
        return 1;
    }
    g::GraphExec ex{};
    ck(g::graph_instantiate(&ex, gr));

    int bad = 0;
    for (int rep = 0; rep < 3; ++rep) {
        ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(ni) * sizeof(float), s));
        ck(g::graph_launch(ex, s));
        ck(g::stream_synchronize(s));
        auto got = d_out.read(size_t(rr) * size_t(ni));
        if (std::memcmp(got.data(), eager.data(), eager.size() * sizeof(float)) != 0) {
            std::printf("FAIL graph_replay(nogather=%d, dn_wide=%d) rep=%d: output not bitwise identical to eager\n",
                        int(nogather), dn_wide, rep);
            ++bad;
        }
    }
    g::graph_exec_destroy(ex);
    g::graph_destroy(gr);
    md::metal_moe_a10_set_nogather_override(-1);
    md::metal_moe_a10_set_dn_wide_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 ICB Graph capture & 3x replay (nogather=%d, dn_wide=%d, bitwise identical, rel_err=%.3e)\n",
                    int(nogather), dn_wide, st.rel_err);
    }
    return bad;
}

int test_apple10_graph_replay(g::Stream s) {
    int bad = 0;
    bad += test_apple10_graph_replay_cfg(s, /*nogather=*/true, /*dn_wide=*/32);
    bad += test_apple10_graph_replay_cfg(s, /*nogather=*/true, /*dn_wide=*/64);
    return bad;
}

void run_apple10_bench(g::Stream s) {
    struct BenchFmt {
        const char* label;
        int gu_type;
        int d_type;
    };
    const BenchFmt fmts[] = {
        {"Q4_K/Q6_K", 12, 14},
        {"Q5_K/Q5_K", 13, 13},
    };
    constexpr int kNi = 2048, kNFf = 512, kNExp = 256, kNUsed = 8;
    constexpr int kCopies = 16;  // Rotate expert pools to stay cold in L2/SLC

    std::printf("\n=== Apple10 moe_a10 vs cur_k1g_mma A/B (ni=%d, n_ff=%d, n_exp=%d, n_used=%d) ===\n",
                kNi, kNFf, kNExp, kNUsed);
    for (const auto& f : fmts) {
        const size_t gu_b = q::row_bytes(f.gu_type, kNi) * size_t(kNFf);
        const size_t down_off = 2ULL * gu_b;
        const size_t d_b = q::row_bytes(f.d_type, kNFf) * size_t(kNi);
        const size_t slot_stride = (down_off + d_b + 63ULL) & ~63ULL;
        const size_t total_slots = size_t(kNExp);
        // Build one full 256-expert pool (~300 MB for Q4_K/Q6_K) rotated across different routings.
        std::mt19937 rng(4242 + uint32_t(f.gu_type));
        auto wg = make_quant_weights(f.gu_type, kNi, kNFf, rng);
        auto wu = make_quant_weights(f.gu_type, kNi, kNFf, rng);
        auto wd = make_quant_weights(f.d_type, kNFf, kNi, rng);
        std::vector<uint8_t> one_slot(down_off + d_b);
        std::memcpy(one_slot.data(), wg.data(), gu_b);
        std::memcpy(one_slot.data() + gu_b, wu.data(), gu_b);
        std::memcpy(one_slot.data() + down_off, wd.data(), d_b);

        Buffer d_pool(slot_stride * total_slots);
        std::vector<const void*> h_tab(total_slots);
        for (size_t e = 0; e < total_slots; ++e) {
            uint8_t* dst = static_cast<uint8_t*>(d_pool.ptr) + e * slot_stride;
            ck(g::memcpy_sync(dst, one_slot.data(), one_slot.size(), g::kHostToDevice));
            h_tab[e] = dst;
        }
        Buffer d_table(total_slots * sizeof(void*));
        d_table.put(h_tab.data(), total_slots * sizeof(void*));
        ck(g::metal::register_indirect(d_table.ptr, h_tab.data(), total_slots));
        const void* const* table = static_cast<const void* const*>(d_table.ptr);

        auto x_host = make_unit_rms_x(16, kNi, 1234);
        Buffer d_x(x_host);
        Buffer d_xq(16ULL * k::native_q8_1_bytes(kNi));
        Buffer d_q8(128ULL * k::native_q8_1_bytes(kNFf));
        Buffer d_grp(k::kMmvqIdsGroupBytes);
        Buffer d_out(128ULL * size_t(kNi) * sizeof(float));

        std::printf("\nFormat %s (slot=%.1f KiB)\n", f.label, double(down_off + d_b) / 1024.0);
        std::printf("%3s | %4s | %9s | %9s | %7s | %10s\n",
                    "M", "uniq", "cur_us", "a10_us", "speedup", "a10_GB/s");

        for (int M : {4, 8, 12, 15, 16}) {
            const int rr = M * kNUsed;
            std::vector<std::unique_ptr<Buffer>> d_ids_rot;
            int sum_uniq = 0;
            for (int r = 0; r < kCopies; ++r) {
                auto ids = gen_routing(kNExp, kNUsed, M, 1.2, uint32_t(7000 + M * 100 + r));
                std::vector<int32_t> u = ids;
                std::sort(u.begin(), u.end());
                u.erase(std::unique(u.begin(), u.end()), u.end());
                sum_uniq += int(u.size());
                auto buf = std::make_unique<Buffer>(size_t(rr) * sizeof(int32_t));
                buf->put(ids.data(), size_t(rr) * sizeof(int32_t));
                d_ids_rot.push_back(std::move(buf));
            }
            const double avg_uniq = double(sum_uniq) / double(kCopies);
            const double dedup_bytes = avg_uniq * double(down_off + d_b);
            const size_t xq_row = k::native_q8_1_bytes(kNi);
            const size_t q8_row = k::native_q8_1_bytes(kNFf);

            auto run_cur = [&](int r) {
                const int32_t* ids_p = d_ids_rot[size_t(r % kCopies)]->as<int32_t>();
                k::native_quantize_q8_1(d_x.as(), d_xq.ptr, kNi * M, 1, s);
                k::native_mmvq_ids_group(ids_p, rr, d_grp.ptr, s);
                const p::MmvqIdsGuSwiglu gu{table, ids_p, 0, gu_b, d_xq.ptr, xq_row, kNUsed, d_q8.ptr, d_grp.ptr, true};
                p::native_mmvq_ids_gu_swiglu_q8(f.gu_type, gu, rr, kNi, kNFf, s);
                const k::MmvqIds dn{table, ids_p, down_off, d_q8.ptr, q8_row, 1, d_out.as(), size_t(kNi), 0, d_grp.ptr, true};
                k::native_mmvq_ids(f.d_type, dn, rr, kNFf, kNi, s);
            };
            auto run_a10 = [&](int r) {
                const int32_t* ids_p = d_ids_rot[size_t(r % kCopies)]->as<int32_t>();
                void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, M, s, false);
                p::metal_moe_a10_group_sort_desc(ids_p, rr, d_grp.ptr, s);
                p::metal_moe_a10_gu(f.gu_type, table, gu_b, d_grp.ptr, xh, kNi, kNFf, M, kNUsed, s);
                p::metal_moe_a10_down(f.d_type, table, down_off, d_grp.ptr, d_out.as(), kNFf, kNi, M, kNUsed, s);
            };

            auto measure_us = [&](auto&& fn) {
                for (int w = 0; w < 4; ++w) fn(w);
                ck(g::stream_synchronize(s));
                double best = 1e30;
                const int reps = 48;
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

            const double cur_us = measure_us(run_cur);
            const double a10_us = measure_us(run_a10);
            std::printf("%3d | %4.1f | %9.1f | %9.1f | %6.2fx | %10.1f\n",
                        M, avg_uniq, cur_us, a10_us, cur_us / a10_us, dedup_bytes / a10_us / 1e3);
        }

        // Dedicated SLC-cold A/B tables:
        // 1) gu: legacy (gather_x_f16 + gu) vs NOGATHER=1 direct gu
        // 2) dn: NW=1 (16-col) vs NW=2 (32-col) vs NW=4 (64-col)
        Buffer d_xh(16ULL * size_t(kNi) * sizeof(uint16_t));
        md::dense_a10_f32_to_half_raw(d_x.as(), d_xh.ptr, 16 * kNi, s);
        Buffer d_xgrp(128ULL * size_t(kNi) * sizeof(uint16_t));
        auto mid_seed = make_unit_rms_x(128, kNFf, 5678);
        Buffer d_mid_f(mid_seed);
        Buffer d_mid_h(128ULL * size_t(kNFf) * sizeof(uint16_t));
        md::dense_a10_f32_to_half_raw(d_mid_f.as(), d_mid_h.ptr, 128 * kNFf, s);
        ck(g::stream_synchronize(s));

        const char* gu_tag = (f.gu_type == 12) ? "Q4_K" : (f.gu_type == 13 ? "Q5_K" : "Q6_K");
        const char* dn_tag = (f.d_type == 14) ? "Q6_K" : (f.d_type == 13 ? "Q5_K" : "Q4_K");

        struct DistSpec {
            const char* name;
            double zipf;
        };
        const DistSpec dists[] = {
            {"skewed", 1.2},
            {"uniform", 0.0},
        };

        std::printf("\n--- GU SLC-cold A/B: legacy (gather+gu) vs NOGATHER=1 direct (%s, ni=%d, n_ff=%d) ---\n",
                    gu_tag, kNi, kNFf);
        std::printf("%7s | %3s | %4s | %9s | %9s | %9s | %9s | %7s\n",
                    "dist", "M", "uniq", "leg_us", "leg_GB/s", "dir_us", "dir_GB/s", "speedup");

        for (const auto& ds : dists) {
            for (int M : {4, 8, 15}) {
                const int rr = M * kNUsed;
                std::vector<std::unique_ptr<Buffer>> d_grp_rot;
                int sum_uniq = 0;
                for (int r = 0; r < kCopies; ++r) {
                    auto ids = gen_routing(kNExp, kNUsed, M, ds.zipf,
                                           uint32_t(8000 + (ds.zipf > 0.0 ? 0 : 1000) + M * 50 + r));
                    std::vector<int32_t> u = ids;
                    std::sort(u.begin(), u.end());
                    u.erase(std::unique(u.begin(), u.end()), u.end());
                    sum_uniq += int(u.size());
                    Buffer d_ids_tmp(size_t(rr) * sizeof(int32_t));
                    d_ids_tmp.put(ids.data(), size_t(rr) * sizeof(int32_t));
                    auto gb = std::make_unique<Buffer>(k::kMmvqIdsGroupBytes);
                    md::moe_a10_group_sort_desc_raw(d_ids_tmp.as<int32_t>(), rr, gb->ptr, s);
                    d_grp_rot.push_back(std::move(gb));
                }
                ck(g::stream_synchronize(s));
                const double avg_uniq = double(sum_uniq) / double(kCopies);
                const double gu_dedup_b = avg_uniq * 2.0 * double(gu_b);

                auto measure_us = [&](auto&& fn) {
                    for (int w = 0; w < 4; ++w) fn(w);
                    ck(g::stream_synchronize(s));
                    double best = 1e30;
                    const int reps = 48;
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

                const double leg_us = measure_us([&](int r) {
                    void* gp = d_grp_rot[size_t(r % kCopies)]->ptr;
                    md::moe_a10_gather_x_f16_raw(d_xh.ptr, gp, d_xgrp.ptr, M, rr, kNi, kNUsed, s);
                    md::moe_a10_gu_raw(f.gu_type, table, 0ULL, gu_b, gp, d_xgrp.ptr, d_mid_h.ptr,
                                       kNi, kNFf, rr, kNUsed, s);
                });
                const double dir_us = measure_us([&](int r) {
                    void* gp = d_grp_rot[size_t(r % kCopies)]->ptr;
                    md::moe_a10_gu_direct_raw(f.gu_type, table, 0ULL, gu_b, gp, d_xh.ptr, d_mid_h.ptr,
                                              kNi, kNFf, M, rr, kNUsed, s);
                });
                std::printf("%7s | %3d | %4.1f | %9.1f | %9.1f | %9.1f | %9.1f | %6.2fx\n",
                            ds.name, M, avg_uniq, leg_us, gu_dedup_b / leg_us / 1e3,
                            dir_us, gu_dedup_b / dir_us / 1e3, leg_us / dir_us);
            }
        }

        std::printf("\n--- DN SLC-cold A/B: NW=1 (16-col) vs NW=2 (32-col) vs NW=4 (64-col) (%s, ni=%d, no=%d) ---\n",
                    dn_tag, kNFf, kNi);
        std::printf("%7s | %3s | %4s | %8s | %8s | %8s | %8s | %8s | %8s | %6s | %6s\n",
                    "dist", "M", "uniq", "w16_us", "w16_GBs", "w32_us", "w32_GBs", "w64_us", "w64_GBs", "32/16", "64/16");

        for (const auto& ds : dists) {
            for (int M : {4, 8, 15}) {
                const int rr = M * kNUsed;
                std::vector<std::unique_ptr<Buffer>> d_grp_rot;
                int sum_uniq = 0;
                for (int r = 0; r < kCopies; ++r) {
                    auto ids = gen_routing(kNExp, kNUsed, M, ds.zipf,
                                           uint32_t(9000 + (ds.zipf > 0.0 ? 0 : 1000) + M * 50 + r));
                    std::vector<int32_t> u = ids;
                    std::sort(u.begin(), u.end());
                    u.erase(std::unique(u.begin(), u.end()), u.end());
                    sum_uniq += int(u.size());
                    Buffer d_ids_tmp(size_t(rr) * sizeof(int32_t));
                    d_ids_tmp.put(ids.data(), size_t(rr) * sizeof(int32_t));
                    auto gb = std::make_unique<Buffer>(k::kMmvqIdsGroupBytes);
                    md::moe_a10_group_sort_desc_raw(d_ids_tmp.as<int32_t>(), rr, gb->ptr, s);
                    d_grp_rot.push_back(std::move(gb));
                }
                ck(g::stream_synchronize(s));
                const double avg_uniq = double(sum_uniq) / double(kCopies);
                const double dn_dedup_b = avg_uniq * double(d_b);

                auto measure_us = [&](auto&& fn) {
                    for (int w = 0; w < 4; ++w) fn(w);
                    ck(g::stream_synchronize(s));
                    double best = 1e30;
                    const int reps = 48;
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

                const double w16_us = measure_us([&](int r) {
                    void* gp = d_grp_rot[size_t(r % kCopies)]->ptr;
                    md::moe_a10_down_wide_raw(f.d_type, table, down_off, gp, d_mid_h.ptr, d_out.as(),
                                              kNFf, kNi, rr, kNUsed, 16, s);
                });
                const double w32_us = measure_us([&](int r) {
                    void* gp = d_grp_rot[size_t(r % kCopies)]->ptr;
                    md::moe_a10_down_wide_raw(f.d_type, table, down_off, gp, d_mid_h.ptr, d_out.as(),
                                              kNFf, kNi, rr, kNUsed, 32, s);
                });
                const double w64_us = measure_us([&](int r) {
                    void* gp = d_grp_rot[size_t(r % kCopies)]->ptr;
                    md::moe_a10_down_wide_raw(f.d_type, table, down_off, gp, d_mid_h.ptr, d_out.as(),
                                              kNFf, kNi, rr, kNUsed, 64, s);
                });
                std::printf("%7s | %3d | %4.1f | %8.1f | %8.1f | %8.1f | %8.1f | %8.1f | %8.1f | %5.2fx | %5.2fx\n",
                            ds.name, M, avg_uniq,
                            w16_us, dn_dedup_b / w16_us / 1e3,
                            w32_us, dn_dedup_b / w32_us / 1e3,
                            w64_us, dn_dedup_b / w64_us / 1e3,
                            w16_us / w32_us, w16_us / w64_us);
            }
        }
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
    std::printf("moe_a10_parity: is_apple10=%d, optimize=%d, dense_a10=%d, moe_a10=%d\n",
                int(is_a10), int(g::metal::optimize()), int(p::metal_dense_a10_enabled()),
                int(p::metal_moe_a10_enabled()));

    if (!is_a10) {
        if (p::metal_moe_a10_enabled()) {
            std::printf("FAIL non-Apple10: metal_moe_a10_enabled() returned true\n");
            ++bad;
        }
        bad += test_override_controls();
        p::warm_moe_a10_pipelines();
        if (md::moe_a10_scratch_allocated_bytes() != 0) {
            std::printf("FAIL non-Apple10: warm_moe_a10_pipelines allocated %zu bytes (expected 0)\n",
                        md::moe_a10_scratch_allocated_bytes());
            ++bad;
        }
        if (p::metal_moe_a10_fits(12, 14, 2048, 512, 8, 8)) {
            std::printf("FAIL non-Apple10: metal_moe_a10_fits returned true\n");
            ++bad;
        }
        p::metal_a10_small_n_set_override(3);
        for (int m : {1, 2, 3}) {
            if (p::metal_moe_a10_fits(12, 14, 2048, 512, m, 8)) {
                std::printf("FAIL non-Apple10: metal_moe_a10_fits returned true at M=%d with small_n=3\n", m);
                ++bad;
            }
        }
        p::metal_a10_small_n_set_override(-1);
        if (p::metal_moe_a10_gu(12, nullptr, 0, nullptr, nullptr, 2048, 512, 8, 8, s)) {
            std::printf("FAIL non-Apple10: metal_moe_a10_gu returned true\n");
            ++bad;
        }
        if (p::metal_moe_a10_down(14, nullptr, 0, nullptr, nullptr, 512, 2048, 8, 8, s)) {
            std::printf("FAIL non-Apple10: metal_moe_a10_down returned true\n");
            ++bad;
        }
        // Live GPU parity for non-MPP utility kernels + compile-check all 17 MSL pipelines on M4 too.
        bad += test_group_sort_and_gather_parity(s);
        bad += check_compile_all_pipelines();
        if (md::moe_a10_scratch_allocated_bytes() != 0) {
            std::printf("FAIL non-Apple10: scratch allocated %zu bytes (expected 0)\n",
                        md::moe_a10_scratch_allocated_bytes());
            ++bad;
        } else {
            std::printf("PASS non-Apple10 gate: disabled cleanly, 0 scratch bytes allocated\n");
        }
    } else {
        bad += test_apple10_policy();
        if (!p::metal_dense_a10_enabled()) {
            std::printf("NOTE: STRATA_METAL_DENSE_A10 not enabled in env; forcing override=1 for Apple10 parity\n");
            p::metal_dense_a10_set_override(1);
        }
        // Verify NOGATHER=1 allocates ONLY mid_h (512 KiB), skipping the 1.0 MiB x_grp_h buffer.
        md::metal_moe_a10_set_nogather_override(1);
        p::warm_dense_a10_pipelines();
        p::warm_moe_a10_pipelines();
        const size_t warmed_bytes = md::moe_a10_scratch_allocated_bytes();
        if (warmed_bytes != kExpectedMidBytes) {
            std::printf("FAIL Apple10 NOGATHER=1 scratch: got %zu bytes (expected %zu = 512 KiB, skipping 1 MiB x_grp_h)\n",
                        warmed_bytes, kExpectedMidBytes);
            ++bad;
        } else {
            std::printf("PASS Apple10 NOGATHER=1 warm scratch: %zu bytes (512 KiB mid_h only, -1.0 MiB x_grp_h saved)\n",
                        warmed_bytes);
        }
        md::metal_moe_a10_set_nogather_override(-1);

        bad += check_compile_all_pipelines();
        bad += test_group_sort_and_gather_parity(s);
        if (p::metal_moe_a10_enabled()) {
            bad += test_apple10_gu_direct_parity(s);
            bad += test_apple10_gu_m2r_parity(s);
            bad += test_apple10_dn_wide_parity(s);
            bad += test_apple10_moe_parity(s, /*nogather=*/true, {32, 64, 16});
            bad += test_apple10_small_n_moe_parity(s, /*nogather=*/true);
            bad += test_apple10_graph_replay(s);

            const size_t post_ng_bytes = md::moe_a10_scratch_allocated_bytes();
            if (post_ng_bytes != kExpectedMidBytes) {
                std::printf("FAIL Apple10 NOGATHER=1 post-run scratch: got %zu bytes (expected %zu)\n",
                            post_ng_bytes, kExpectedMidBytes);
                ++bad;
            } else {
                std::printf("PASS Apple10 NOGATHER=1 post-run scratch: still %zu bytes (x_grp_h never allocated)\n",
                            post_ng_bytes);
            }

            // Rollback path (NOGATHER=0): verifies legacy gather_x_f16 + lazy x_grp_h allocation (+1.0 MiB).
            bad += test_apple10_moe_parity(s, /*nogather=*/false, {32});
            bad += test_apple10_small_n_moe_parity(s, /*nogather=*/false);
            const size_t post_leg_bytes = md::moe_a10_scratch_allocated_bytes();
            if (post_leg_bytes != kExpectedMidBytes + kExpectedXGrpBytes) {
                std::printf("FAIL Apple10 NOGATHER=0 lazy x_grp_h scratch: got %zu bytes (expected %zu)\n",
                            post_leg_bytes, kExpectedMidBytes + kExpectedXGrpBytes);
                ++bad;
            } else {
                std::printf("PASS Apple10 NOGATHER=0 lazy x_grp_h scratch: %zu bytes (1.5 MiB total)\n",
                            post_leg_bytes);
            }

            if (do_bench) run_apple10_bench(s);
        } else {
            std::printf("FAIL Apple10: metal_moe_a10_enabled() remained false\n");
            ++bad;
        }
    }

    g::metal::set_optimize(false);
    ck(g::stream_destroy(s));
    ggml_quantize_free();
    std::printf("moe_a10_parity: %s\n", bad == 0 ? "ALL PASS" : "FAILED");
    return bad == 0 ? 0 : 1;
}
