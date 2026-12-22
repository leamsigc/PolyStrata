// src/poly/batch_df2_buckets.hpp - Fixed CUDA Graph {2,4,6,8} prefix bucketing and adaptive DFlash2 ladder
// for native strata-poly multi-concurrency speculative decoding (0 bytes diff to upstream Strata core).
#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace strata::poly {

/// Bucketed adaptive batch DFlash2 window planner:
/// Maps an effective slot count `eff_slots` (1-based) to a uniform draft count per slot `W`
/// and maps active slot indices to a canonical prefix bucket `P` in {2, 4, 6, 8, 12, ...}
/// so batch verify CUDA graphs collapse to <= 4 reusable graphs per burst.
struct PolyDf2BucketConfig {
    bool enabled = false;
    int widths[16] = {3, 3, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};  // indexed by (eff_slots - 1)
    int count = 8;
    int max_width = 3;
};

/// Parse STRATA_POLY_BATCH_DF2_BUCKETS:
/// - nullptr / ""     -> if `default_on`, returns default ladder {3,3,2,2,1,1,0,0}; else disabled
/// - "0" / "off"      -> disabled
/// - "1" / "default"  -> default ladder {3,3,2,2,1,1,0,0}
/// - CSV "w1,w2,..."  -> explicit per-slot-count draft widths (clamped to [0, 7])
inline PolyDf2BucketConfig parse_poly_df2_buckets(const char* env_val, bool default_on = false) {
    PolyDf2BucketConfig cfg;
    if (env_val == nullptr || env_val[0] == '\0') {
        cfg.enabled = default_on;
        return cfg;
    }
    if ((env_val[0] == '0' && env_val[1] == '\0') || std::strcmp(env_val, "off") == 0) {
        return cfg;
    }
    cfg.enabled = true;
    if ((env_val[0] == '1' && env_val[1] == '\0') || std::strcmp(env_val, "default") == 0 ||
        std::strcmp(env_val, "on") == 0) {
        return cfg;
    }
    int n = 0;
    int max_w = 0;
    const char* p = env_val;
    while (*p != '\0' && n < 16) {
        while (*p == ' ' || *p == '\t' || *p == ',') ++p;
        if (*p == '\0') break;
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) break;
        const int w = (int) std::max<long>(0, std::min<long>(v, 7));
        cfg.widths[n++] = w;
        if (w > max_w) max_w = w;
        p = end;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == ',') ++p;
    }
    if (n > 0) {
        cfg.count = n;
        cfg.max_width = max_w;
    }
    return cfg;
}

/// Canonical prefix bucket size P in {2, 4, 6, 8, 12, 16, ...} covering slots [0, max_active_slot].
/// Returns 0 when fixed-graph prefix padding should not be used (e.g., active_count < min_active, or when
/// round-robin slot assignment puts active slots high enough that padding would add > max_pad_slack dummy slots).
inline int poly_df2_prefix_bucket(int max_active_slot, int total_slots, int active_count, int min_active,
                                  int max_pad_slack = 1) {
    if (min_active <= 0 || active_count < min_active || max_active_slot < 0 || total_slots <= 0) return 0;
    const int need = max_active_slot + 1;
    if (need > total_slots) return 0;
    int p = need <= 2 ? 2 : need <= 4 ? 4 : need <= 6 ? 6 : need <= 8 ? 8 : ((need + 3) / 4) * 4;
    if (p > total_slots) p = total_slots;
    if (max_pad_slack >= 0 && (p - active_count) > max_pad_slack) return 0;
    return p;
}

/// Uniform draft rows per slot for a bucket of `eff_slots` slots, respecting drafter cap and verify row cap.
inline int poly_df2_bucket_extra(const PolyDf2BucketConfig& cfg, int eff_slots, int max_drafts,
                                 int configured_drafts, int requested_cap, int win_cap) {
    if (!cfg.enabled || eff_slots <= 0 || win_cap < eff_slots) return 0;
    const int idx = std::min(eff_slots, cfg.count) - 1;
    int w = cfg.widths[idx];
    const int fit = std::max(0, win_cap / eff_slots - 1);
    w = std::min({w, fit, max_drafts, configured_drafts, requested_cap});
    return std::max(0, w);
}

/// Default policy for native multi-concurrency batched DFlash2 on CUDA & HIP (0 env vars required; =0 disables).
inline bool poly_batch_df2_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_BATCH_DF2");
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        return !(v && v[0] == '0');
#else
        return v && v[0] == '1';
#endif
    }();
    return on;
}

/// Default policy for fixed-graph {2,4,6,8} prefix bucketing in batch DFlash2 (0 env vars required; =0 disables).
inline bool poly_batch_fixed_graph_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_BATCH_FIXED_GRAPH");
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        return !(v && v[0] == '0');
#else
        return v && v[0] == '1';
#endif
    }();
    return on;
}

}  // namespace strata::poly
