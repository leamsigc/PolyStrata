// src/poly/vram_kv_fallback.hpp - Pure policy helper for Engine::ensure_vram_for_kv() fallback admission (#742).
#pragma once

#include "strata/poly/vram_budget.hpp"

#include <algorithm>
#include <cstdint>

namespace strata::poly {

// Decides whether KV growth of `more` bytes may proceed when evaluate_vram_budget() returned !can_cover_need.
//
// Two invariants for low-VRAM / Windows WDDM GPUs (#742):
//   1. Under --vram-pool (`pool_on == true`), handles already held in `vpool_` are already allocated and already
//      counted in both cuda_free_bytes and dxgi_usage_bytes. When `vpool_bytes >= more` (`ext_more == 0`), mapping
//      those handles allocates 0 new bytes of VRAM and must not be rejected by external headroom floors.
//   2. When new external VRAM is needed (`ext_more > 0`), deduct `snap.pending_dxgi_reclaim_bytes` from
//      `snap.dxgi_usage_bytes` so a shrink_cache() that just freed experts is not falsely rejected while WDDM DXGI
//      usage reporting lags behind cuMemRelease/cudaFree.
inline bool kv_growth_fallback_fits(const VramBudgetConfig& cfg,
                                    const VramBudgetSnapshot& snap,
                                    const VramPressureDecision& dec,
                                    uint64_t more,
                                    uint64_t vpool_bytes,
                                    bool pool_on) noexcept {
    if (dec.can_cover_need) return true;
    const uint64_t from_vpool = pool_on ? std::min(vpool_bytes, more) : 0;
    const uint64_t ext_more = more - from_vpool;
    if (pool_on && ext_more == 0) return true;
    const uint64_t hard_floor = std::min<uint64_t>(dec.effective_margin_bytes, uint64_t(256) << 20);
    if (!cfg.ignore_dxgi_budget && snap.dxgi_valid) {
        const uint64_t eff_dxgi_usage =
            vram_saturating_sub(snap.dxgi_usage_bytes, snap.pending_dxgi_reclaim_bytes);
        if (vram_saturating_add(eff_dxgi_usage, vram_saturating_add(hard_floor, ext_more)) >
            snap.dxgi_budget_bytes) {
            return false;
        }
    }
    const uint64_t cuda_floor = std::min<uint64_t>(hard_floor, uint64_t(64) << 20);
    if (snap.cuda_free_bytes < vram_saturating_add(ext_more, cuda_floor)) {
        return false;
    }
    return true;
}

}  // namespace strata::poly
