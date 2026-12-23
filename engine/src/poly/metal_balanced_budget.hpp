#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace strata::poly {

// Pure balanced Metal budget arithmetic shared by Engine (on Metal) and host-only C++ tests (all platforms).
constexpr size_t kMetalHostReserveBytes = size_t(4) << 30;
constexpr uint64_t kMetalSmallRamThresholdBytes = uint64_t(24) << 30;
constexpr uint64_t kMetal16GbThresholdBytes = uint64_t(16) << 30;
inline constexpr uint64_t kMetal16GbTierMaxBytes = uint64_t(18) << 30;
constexpr size_t kMetal16GbHostReserveBytes = size_t(1536) << 20;
constexpr size_t kMetalSmallInitCushionBytes = size_t(128) << 20;
constexpr size_t kMetalGrowthMarginBytes = size_t(512) << 20;
constexpr size_t kMetalGrowHeadroomBytes = size_t(512) << 20;
constexpr size_t kMetalMaxGrowStepBytes = size_t(1024) << 20;
constexpr size_t kMetalRefillCushionBytes = size_t(256) << 20;
constexpr size_t kMetalFastGrowthDeltaBytes = size_t(1024) << 20;
constexpr size_t kMetalShrinkHysteresisBytes = size_t(512) << 20;
constexpr uint64_t kMetalGrowShrinkCooldownMs = 45000;
constexpr uint64_t kMetalSwapPressureBytes = uint64_t(2) << 30;
constexpr uint64_t kMetalSevereSwapBytes = uint64_t(4) << 30;
constexpr uint64_t kMetalCalmSwapCeilingBytes = uint64_t(13) << 29;   // 6.5 GiB
constexpr uint64_t kMetalCalmSwapMaxTrimBytes = uint64_t(768) << 20;
constexpr uint64_t kMetalSwapJumpBytes = uint64_t(32) << 20;
constexpr uint64_t kMetalSwapCreepBytes = uint64_t(128) << 20;
constexpr uint64_t kMetalSwapThrashBytes = uint64_t(128) << 20;
constexpr uint64_t kMetalNormalPressureSwapCeilingBytes = uint64_t(12) << 30;
constexpr uint64_t kMetalNormalCalmSwapMaxTrimBytes = uint64_t(1024) << 20;     // 1 GiB gentle trim in [6.5, 12) GiB under non-critical pressure
constexpr uint64_t kMetalPressureCriticalMinTrimBytes = uint64_t(1024) << 20;   // 1 GiB min trim under XNU CRITICAL pressure
constexpr uint32_t kMetalVmPressureNormal = 1;
constexpr uint32_t kMetalVmPressureWarn = 2;
constexpr uint32_t kMetalVmPressureCritical = 4;
constexpr size_t kMetalEndReadMinFreedBytes = size_t(64) << 20;
constexpr size_t kMetalEndReadMinGrowBytes = size_t(32) << 20;
constexpr size_t kMetalEndReadMinShrunkBytes = size_t(64) << 20;
constexpr int64_t kMetalEndReadReseedMinRows = 4096;
constexpr int kMetalEndReadReseedDefaultMax = 512;
constexpr int kMetalEndReadReseedMaxLimit = 16384;
constexpr float kMetalEndReadReseedMinRatio = 2.0f;

// On 16 GiB Macs with a ~7 GiB Metal working set, XNU routinely reports WARN (2) as normal steady-state
// immediately after model load; only CRITICAL (4) (or active swapout/wired/compressor growth) is an emergency.
constexpr bool metal_pressure_is_non_critical(uint32_t pressure_level) noexcept {
    return pressure_level == kMetalVmPressureNormal || pressure_level == kMetalVmPressureWarn;
}

constexpr uint64_t metal_calm_swap_ceiling(uint32_t pressure_level) noexcept {
    if (pressure_level >= kMetalVmPressureCritical) return 0;
    if (metal_pressure_is_non_critical(pressure_level)) return kMetalNormalPressureSwapCeilingBytes;
    return kMetalCalmSwapCeilingBytes;
}

constexpr uint32_t metal_effective_pressure(uint32_t pressure_level, bool valid) noexcept {
    if (pressure_level >= kMetalVmPressureCritical) return pressure_level;
    return valid ? pressure_level : 0u;
}

struct MetalVmSample {
    uint64_t wired_bytes = 0;
    uint64_t compressor_bytes = 0;
    uint64_t reclaimable_bytes = 0;
    uint64_t swap_used_bytes = 0;
    bool valid = false;
    uint32_t pressure_level = 0;   // macOS kern.memorystatus_vm_pressure_level: 0=unknown, 1=normal, 2=warn, 4=critical
    uint64_t swapout_bytes = 0;    // cumulative vm_statistics64.swapouts * page_size
};

struct MetalPendingFreeSnapshot {
    size_t freed_bytes = 0;            // wired Metal GPU buffers freed (e.g. expert cache slabs)
    std::optional<uint64_t> pre_file_backed;
    MetalVmSample pre_vm{};
    size_t pageable_freed_bytes = 0;   // pageable host heap freed (e.g. Conversations delete[]); never lowers wired_bytes

    bool has_pending() const noexcept { return freed_bytes > 0 || pageable_freed_bytes > 0; }
};

// Compose a newly reclaimed free snapshot with any already-active pending-free snapshot:
// when an outer snapshot is already active, preserve its pre-free baseline and saturating-add
// wired and pageable freed bytes independently; otherwise install the fresh snapshot.
inline MetalPendingFreeSnapshot metal_compose_pending_free_snapshot(
    const MetalPendingFreeSnapshot& existing,
    size_t wired_freed_bytes,
    size_t pageable_freed_bytes,
    std::optional<uint64_t> pre_file_backed,
    const MetalVmSample& pre_vm) noexcept {
    if (wired_freed_bytes == 0 && pageable_freed_bytes == 0) return existing;
    const auto sat_add = [](size_t a, size_t b) noexcept {
        return a > SIZE_MAX - b ? SIZE_MAX : a + b;
    };
    if (existing.has_pending()) {
        MetalPendingFreeSnapshot merged = existing;
        merged.freed_bytes = sat_add(merged.freed_bytes, wired_freed_bytes);
        merged.pageable_freed_bytes = sat_add(merged.pageable_freed_bytes, pageable_freed_bytes);
        return merged;
    }
    return MetalPendingFreeSnapshot{wired_freed_bytes, pre_file_backed, pre_vm, pageable_freed_bytes};
}

struct MetalKvGrowthReclaimPlan {
    size_t host_cache_target = 0;      // bytes to request from external host cache (Conversations): avail_need only
    size_t metal_or_cap_need = 0;      // max(vram_need, cap_need): only engine-owned Metal/host buffers reduce this
    size_t engine_scratch_target = 0;  // total shortfall = max(host_cache_target, metal_or_cap_need)

    size_t scratch_target_after_host_cache(size_t host_cache_freed) const noexcept {
        const size_t rem_host = host_cache_target > host_cache_freed ? host_cache_target - host_cache_freed : 0;
        return std::max(rem_host, metal_or_cap_need);
    }
};

// Compute exact reclaim targets when balanced Metal KV growth needs `peak` bytes.
// Unlike `peak - clamped_room`, this preserves any shortfall where `*avail_opt < host_reserve`
// (which `metal_host_headroom()` clamps to 0), and keeps Metal-only `vram_need` and <= 24 GiB
// process-local `cap_need` out of `host_cache_target` so external conversations are not evicted
// when only Metal VRAM or engine working-set cap is short.
inline MetalKvGrowthReclaimPlan metal_kv_growth_reclaim_plan(
    size_t peak,
    size_t vram_room,
    std::optional<uint64_t> avail_opt,
    size_t host_reserve,
    size_t cap_room) noexcept {
    const size_t vram_need = peak > vram_room ? peak - vram_room : 0;
    size_t avail_need = 0;
    if (avail_opt) {
        const uint64_t want_avail =
            uint64_t(host_reserve) > UINT64_MAX - uint64_t(peak)
                ? UINT64_MAX
                : uint64_t(host_reserve) + uint64_t(peak);
        if (*avail_opt < want_avail) {
            const uint64_t diff = want_avail - *avail_opt;
            avail_need = diff > uint64_t(SIZE_MAX) ? SIZE_MAX : size_t(diff);
        }
    }
    const size_t cap_need = peak > cap_room ? peak - cap_room : 0;
    const size_t host_cache_target = avail_need;
    const size_t metal_or_cap_need = std::max(vram_need, cap_need);
    const size_t engine_scratch_target = std::max(host_cache_target, metal_or_cap_need);
    return {host_cache_target, metal_or_cap_need, engine_scratch_target};
}

inline size_t metal_external_reserve_bytes_calc(int vram_reserve_mib, int asked_reserve_mib) noexcept {
    const int base_mib = asked_reserve_mib >= 0 ? std::max(asked_reserve_mib, 256) : 256;
    if (vram_reserve_mib <= base_mib) return 0;
    const uint64_t delta_mib = uint64_t(vram_reserve_mib) - uint64_t(base_mib);
    if (delta_mib > (uint64_t(SIZE_MAX) >> 20)) return SIZE_MAX;
    return size_t(delta_mib) << 20;
}

inline size_t metal_effective_small_cap_calc(size_t small_cap, size_t external_reserve_bytes) noexcept {
    if (small_cap == SIZE_MAX) return SIZE_MAX;
    return small_cap > external_reserve_bytes ? small_cap - external_reserve_bytes : 0;
}

// System-wide host availability already deducts any running external GPU process (such as strata-vision).
// On <= 24 GiB Macs (small_cap != SIZE_MAX), eff_small_cap = small_cap - ext already enforces the exact
// process-local reduction both before and after the external process starts; adding ext to host_reserve
// would double-deduct the external process on system-wide host availability and trigger shrink/grow thrashing.
// On > 24 GiB Macs (small_cap == SIZE_MAX), add ext to host_reserve only during pre-launch sizing
// (!for_runtime_mind), and keep base_host_reserve during runtime metal_mind_memory() once the external
// process is resident in system RAM.
inline size_t metal_effective_host_reserve_calc(size_t base_host_reserve,
                                                size_t external_reserve_bytes,
                                                size_t small_cap,
                                                bool for_runtime_mind) noexcept {
    if (small_cap != SIZE_MAX || for_runtime_mind) return base_host_reserve;
    return base_host_reserve > SIZE_MAX - external_reserve_bytes ? SIZE_MAX
                                                                 : base_host_reserve + external_reserve_bytes;
}

inline size_t metal_host_reserve_for_ram_calc(uint64_t total_ram) noexcept {
    if (total_ram == 0 || total_ram > kMetalSmallRamThresholdBytes) return kMetalHostReserveBytes;
    if (total_ram <= kMetal16GbThresholdBytes) return kMetal16GbHostReserveBytes;
    return std::clamp<size_t>(size_t(total_ram / 8), kMetal16GbHostReserveBytes, kMetalHostReserveBytes);
}

inline std::optional<uint64_t> metal_small_ram_avail_from_vm_calc(
    std::optional<uint64_t> file_backed_avail,
    uint64_t total_ram,
    uint64_t wired_bytes,
    uint64_t reclaimable_bytes,
    uint64_t compressor_bytes = 0,
    uint64_t swap_used_bytes = 0,
    uint32_t pressure_level = 0) noexcept {
    if (!file_backed_avail || total_ram == 0) return file_backed_avail;
    // Hard OOM / swap-thrash / external-GPU-pressure guard: XNU CRITICAL memory pressure (4),
    // wired alone > 55% (unpageable kernel/GPU pressure), wired + compressor > 65% (macOS routinely holds
    // 35-55% in idle compressed pages on 16 GiB dev Macs), or swap >= pressure-aware calm ceiling (12 GiB
    // under non-critical XNU NORMAL/WARN pressure, 6.5 GiB when pressure level is unknown) falls back strictly
    // to conservative file-backed availability; below that, `non_pinned` already deducts every wired and compressed byte.
    const uint64_t wired_limit = (total_ram / 100) * 55 + ((total_ram % 100) * 55) / 100;
    const uint64_t pressure_limit = (total_ram / 100) * 65 + ((total_ram % 100) * 65) / 100;
    const uint64_t pinned_or_compressed =
        wired_bytes > UINT64_MAX - compressor_bytes ? UINT64_MAX : wired_bytes + compressor_bytes;
    if (pressure_level >= kMetalVmPressureCritical || wired_bytes > wired_limit ||
        pinned_or_compressed > pressure_limit ||
        swap_used_bytes >= metal_calm_swap_ceiling(pressure_level))
        return file_backed_avail;
    const uint64_t non_pinned = total_ram > pinned_or_compressed ? total_ram - pinned_or_compressed : 0;
    const uint64_t reclaim = std::min(reclaimable_bytes, non_pinned);
    return std::min(non_pinned, std::max(*file_backed_avail, reclaim));
}

inline size_t metal_small_ram_cap_for_calc(uint64_t total_ram, uint64_t swap_used_bytes,
                                           bool swap_growing = false, uint32_t pressure_level = 0,
                                           bool severe_swap_thrash = false) noexcept {
    if (total_ram == 0 || total_ram > kMetalSmallRamThresholdBytes) return SIZE_MAX;
    const size_t base = size_t((total_ram / 100) * 48 + ((total_ram % 100) * 48) / 100);
    const size_t floor = size_t((total_ram / 100) * 30 + ((total_ram % 100) * 30) / 100);
    // Under XNU CRITICAL pressure (4), immediately trim >= 1 GiB (up to 2 GiB with high swap).
    // Calm static desktop swap in [4, 6.5) GiB trims gently by up to 768 MiB; in [6.5, 12) GiB under non-critical
    // XNU NORMAL/WARN pressure trims gently by 1 GiB so <= 24 GiB Macs with idle background swap retain VRAM experts.
    // Mild swap_growing below the calm ceiling applies a smooth bounded trim (<= 1 GiB) instead of a 2 GiB cliff;
    // severe swap thrashing (> 128 MiB swapout jump) or swap at/above the calm ceiling keeps the full 1..2 GiB trim.
    uint64_t trim = 0;
    const uint64_t calm_ceiling = metal_calm_swap_ceiling(pressure_level);
    if (pressure_level >= kMetalVmPressureCritical) {
        const uint64_t swap_trim = swap_used_bytes > (uint64_t(3) << 30)
                                       ? std::min<uint64_t>(swap_used_bytes - (uint64_t(3) << 30), uint64_t(2) << 30)
                                       : 0;
        trim = std::max(kMetalPressureCriticalMinTrimBytes, swap_trim);
    } else if (swap_used_bytes < kMetalSevereSwapBytes) {
        return base;
    } else if (swap_used_bytes >= calm_ceiling || (swap_growing && severe_swap_thrash)) {
        trim = std::min<uint64_t>(swap_used_bytes - (uint64_t(3) << 30), uint64_t(2) << 30);
    } else {
        const uint64_t calm_trim =
            swap_used_bytes < kMetalCalmSwapCeilingBytes
                ? std::min<uint64_t>((swap_used_bytes - kMetalSevereSwapBytes) / 2, kMetalCalmSwapMaxTrimBytes)
                : kMetalNormalCalmSwapMaxTrimBytes;
        if (!swap_growing) {
            trim = calm_trim;
        } else {
            const uint64_t prop =
                swap_used_bytes > (uint64_t(3) << 30) ? (swap_used_bytes - (uint64_t(3) << 30)) / 2
                                                      : (uint64_t(512) << 20);
            trim = std::min<uint64_t>(std::max<uint64_t>(calm_trim + (uint64_t(256) << 20), prop),
                                      uint64_t(1024) << 20);
        }
    }
    const size_t trimmed = base > (size_t) trim ? base - (size_t) trim : 0;
    return std::max(floor, trimmed);
}

inline bool metal_swap_is_growing_calc(const MetalVmSample& vm,
                                       uint64_t prev_swap_bytes,
                                       uint64_t low_swap_bytes, uint64_t prev_swapout_bytes = UINT64_MAX) noexcept {
    if (!vm.valid) return false;
    bool jumped = false;
    bool crept = false;
    if (prev_swap_bytes != UINT64_MAX && vm.swap_used_bytes >= kMetalSwapPressureBytes) {
        jumped = vm.swap_used_bytes > prev_swap_bytes &&
                 (vm.swap_used_bytes - prev_swap_bytes) > kMetalSwapJumpBytes;
        crept = low_swap_bytes != UINT64_MAX && vm.swap_used_bytes > low_swap_bytes &&
                (vm.swap_used_bytes - low_swap_bytes) > kMetalSwapCreepBytes;
    }
    const bool thrashing = prev_swapout_bytes != UINT64_MAX && vm.swapout_bytes > prev_swapout_bytes &&
                           (vm.swapout_bytes - prev_swapout_bytes) > kMetalSwapJumpBytes;
    return jumped || crept || thrashing;
}

struct MetalUnreclaimedFree {
    uint64_t wired_bytes = 0;
    uint64_t pageable_bytes = 0;

    uint64_t total_bytes() const noexcept {
        return wired_bytes > UINT64_MAX - pageable_bytes ? UINT64_MAX : wired_bytes + pageable_bytes;
    }
};

// Compute how much of just-freed wired GPU slabs and/or pageable host heap XNU has not yet reflected
// in host_statistics64 / available_host_bytes. Wired frees reconcile against file-backed, reclaimable,
// and wired drops; pageable frees reconcile only against leftover file-backed / reclaimable gains and
// are tracked separately so they never lower effective wired_bytes.
inline MetalUnreclaimedFree metal_unreclaimed_free_split_calc(const MetalPendingFreeSnapshot& pending,
                                                              std::optional<uint64_t> post_file_backed,
                                                              const MetalVmSample& post_vm) noexcept {
    if (!pending.has_pending()) return {};
    uint64_t reclaim_gain = 0;
    if (pending.pre_file_backed && post_file_backed && *post_file_backed > *pending.pre_file_backed) {
        reclaim_gain = std::max(reclaim_gain, *post_file_backed - *pending.pre_file_backed);
    }
    uint64_t wired_drop = 0;
    if (pending.pre_vm.valid && post_vm.valid) {
        if (post_vm.reclaimable_bytes > pending.pre_vm.reclaimable_bytes) {
            reclaim_gain = std::max(reclaim_gain, post_vm.reclaimable_bytes - pending.pre_vm.reclaimable_bytes);
        }
        if (pending.pre_vm.wired_bytes > post_vm.wired_bytes) {
            wired_drop = pending.pre_vm.wired_bytes - post_vm.wired_bytes;
        }
    }
    const uint64_t wired_freed = uint64_t(pending.freed_bytes);
    const uint64_t wired_reclaimed = std::min(wired_freed, std::max(reclaim_gain, wired_drop));
    const uint64_t unreturned_wired = wired_freed - wired_reclaimed;
    const uint64_t reclaim_used_by_wired = std::min(reclaim_gain, wired_reclaimed);
    const uint64_t pageable_reclaimed = reclaim_gain - reclaim_used_by_wired;
    const uint64_t pageable_freed = uint64_t(pending.pageable_freed_bytes);
    const uint64_t unreturned_pageable =
        pageable_freed > pageable_reclaimed ? pageable_freed - pageable_reclaimed : 0;
    return {unreturned_wired, unreturned_pageable};
}

inline uint64_t metal_unreclaimed_free_bytes_calc(const MetalPendingFreeSnapshot& pending,
                                                  std::optional<uint64_t> post_file_backed,
                                                  const MetalVmSample& post_vm) noexcept {
    return metal_unreclaimed_free_split_calc(pending, post_file_backed, post_vm).total_bytes();
}

inline std::optional<uint64_t> metal_avail_with_pending_free_calc(
    std::optional<uint64_t> post_file_backed,
    uint64_t total_ram,
    uint64_t cap_ram,
    const MetalVmSample& post_vm,
    bool use_small_ram_vm,
    const MetalPendingFreeSnapshot& pending) noexcept {
    if (!post_file_backed) return std::nullopt;
    const MetalUnreclaimedFree unreturned = metal_unreclaimed_free_split_calc(pending, post_file_backed, post_vm);
    const uint64_t unreturned_total = unreturned.total_bytes();
    const auto sat_add = [cap_ram](uint64_t a, uint64_t b) noexcept -> uint64_t {
        const uint64_t sum = a > UINT64_MAX - b ? UINT64_MAX : a + b;
        return cap_ram > 0 ? std::min(sum, cap_ram) : sum;
    };
    const uint64_t eff_file_backed = sat_add(*post_file_backed, unreturned_total);
    if (!use_small_ram_vm || total_ram == 0 || !post_vm.valid) {
        return eff_file_backed;
    }
    // Only wired Metal frees reduce effective wired_bytes; pageable host-heap frees must never
    // weaken the 55% wired or 65% wired+compressor hard OOM guards.
    const uint64_t eff_wired =
        post_vm.wired_bytes > unreturned.wired_bytes ? post_vm.wired_bytes - unreturned.wired_bytes : 0;
    const uint64_t eff_reclaim = sat_add(post_vm.reclaimable_bytes, unreturned_total);
    return metal_small_ram_avail_from_vm_calc(
        eff_file_backed, total_ram, eff_wired, eff_reclaim,
        post_vm.compressor_bytes, post_vm.swap_used_bytes, post_vm.pressure_level);
}

enum class MetalMindAction {
    None,
    Shrink,
    Grow,
};

struct MetalMindInput {
    size_t free_vram_bytes = 0;
    size_t reserve_bytes = 0;
    size_t external_reserve_bytes = 0;
    size_t base_host_reserve_bytes = 0;
    uint64_t total_ram_bytes = 0;
    MetalVmSample vm{};
    std::optional<uint64_t> host_avail_bytes;
    size_t held_cache_bytes = 0;
    size_t metal_allocated_bytes = 0;
    size_t host_footprint_bytes = 0;
    bool all_cached = false;
    bool allow_grow = true;
    bool mid_gen = false;
    bool swap_growing = false;
    bool growth_cooldown = false;
    bool growth_sample_due = true;
    unsigned growth_samples = 0;
    bool shrink_cooldown = false;
    bool severe_swap_thrash = false;
    size_t max_cache_bytes = SIZE_MAX;
};

struct MetalMindResult {
    MetalMindAction action = MetalMindAction::None;
    size_t target_bytes = 0;
    size_t eff_small_cap = SIZE_MAX;
    size_t cap_target = SIZE_MAX;
    size_t host_reserve_bytes = 0;
    size_t metal_non_cache_bytes = 0;
    bool cap_clamped = false;
    unsigned next_growth_samples = 0;
    const char* reason = "none";
};

inline MetalMindResult metal_evaluate_mind_calc(const MetalMindInput& in) noexcept {
    MetalMindResult res{};
    const uint32_t pressure = metal_effective_pressure(in.vm.pressure_level, in.vm.valid);
    const uint64_t calm_ceiling = metal_calm_swap_ceiling(pressure);
    const bool severe_thrash = in.severe_swap_thrash || in.vm.swap_used_bytes >= calm_ceiling;
    const size_t small_cap = metal_small_ram_cap_for_calc(
        in.total_ram_bytes, in.vm.swap_used_bytes, in.swap_growing, pressure, severe_thrash);
    res.eff_small_cap = metal_effective_small_cap_calc(small_cap, in.external_reserve_bytes);
    res.host_reserve_bytes = metal_effective_host_reserve_calc(
        in.base_host_reserve_bytes, in.external_reserve_bytes, small_cap, /*for_runtime_mind=*/true);

    const size_t held = in.held_cache_bytes;
    const size_t available = in.free_vram_bytes > SIZE_MAX - held ? SIZE_MAX : in.free_vram_bytes + held;
    size_t target = available > in.reserve_bytes ? available - in.reserve_bytes : 0;
    const char* shrink_reason = "shrink-vram";

    if (in.host_avail_bytes) {
        const size_t host_total =
            *in.host_avail_bytes > SIZE_MAX - held ? SIZE_MAX : size_t(*in.host_avail_bytes) + held;
        const size_t host_target = host_total > res.host_reserve_bytes ? host_total - res.host_reserve_bytes : 0;
        if (host_target < target) {
            target = host_target;
            shrink_reason = "shrink-host";
        }
    }

    if (res.eff_small_cap != SIZE_MAX) {
        res.metal_non_cache_bytes = in.metal_allocated_bytes > held ? in.metal_allocated_bytes - held : 0;
        const size_t used_non_cache = res.metal_non_cache_bytes > SIZE_MAX - in.host_footprint_bytes
                                          ? SIZE_MAX
                                          : res.metal_non_cache_bytes + in.host_footprint_bytes;
        res.cap_target = res.eff_small_cap > used_non_cache ? res.eff_small_cap - used_non_cache : 0;
        if (res.cap_target < target) {
            res.cap_clamped = true;
            target = res.cap_target;
            shrink_reason = "shrink-cap";
        }
    }

    if (in.max_cache_bytes < target) {
        target = in.max_cache_bytes;
        shrink_reason = "shrink-max-vram";
    }

    res.target_bytes = target;
    if (target < held) {
        res.next_growth_samples = 0;
        const bool emergency_critical = pressure >= kMetalVmPressureCritical;
        const bool emergency_zero = target == 0;
        // Shrink hysteresis (512 MiB deadband): avoid thrashing on minor macOS VM fluctuations;
        // always shrink immediately if target == 0 (hard reserve deficit).
        if (!emergency_zero && (held - target) < kMetalShrinkHysteresisBytes) {
            res.reason = "deadband";
            return res;
        }
        // Only a hard reserve deficit or CRITICAL pressure warrants shrinking mid-generation (mid_gen).
        if (in.mid_gen && !emergency_zero && !emergency_critical) {
            res.reason = "defer-midgen";
            return res;
        }
        // Honor post-grow shrink cooldown for non-emergency shrinks (never suppress target == 0 or CRITICAL!).
        if (in.shrink_cooldown && !emergency_zero && !emergency_critical) {
            res.reason = "grow-shrink-cooldown";
            return res;
        }
        res.action = MetalMindAction::Shrink;
        res.reason = emergency_zero ? "hard-deficit" : (emergency_critical ? "critical" : shrink_reason);
        return res;
    }

    if (!in.allow_grow) {
        res.next_growth_samples = in.growth_samples;
        res.reason = "allow-grow-off";
        return res;
    }

    if (in.growth_cooldown) {
        res.next_growth_samples = 0;
        res.reason = "cooldown";
        return res;
    }

    const uint64_t pinned_or_compressed =
        in.vm.wired_bytes > UINT64_MAX - in.vm.compressor_bytes ? UINT64_MAX
                                                                : in.vm.wired_bytes + in.vm.compressor_bytes;
    const uint64_t growth_pressure_limit =
        (in.total_ram_bytes / 100) * 65 + ((in.total_ram_bytes % 100) * 65) / 100;
    const uint64_t wired_limit = (in.total_ram_bytes / 100) * 55 + ((in.total_ram_bytes % 100) * 55) / 100;
    const bool swap_or_comp_pressure =
        !in.vm.valid || in.swap_growing ||
        in.vm.swap_used_bytes >= calm_ceiling ||
        (in.total_ram_bytes > 0 &&
         (in.vm.wired_bytes > wired_limit || pinned_or_compressed > growth_pressure_limit));
    if (swap_or_comp_pressure) {
        res.next_growth_samples = 0;
        res.reason = "vm-pressure";
        return res;
    }

    if (in.all_cached) {
        res.next_growth_samples = 0;
        res.reason = "all-cached";
        return res;
    }

    // Damped grow target with 512 MiB safety headroom below target so runtime growth never parks on the shrink cliff.
    const size_t safe_grow_target = target > kMetalGrowHeadroomBytes ? target - kMetalGrowHeadroomBytes : 0;
    const size_t host_grow_min = kMetalGrowHeadroomBytes + kMetalGrowthMarginBytes;
    if (safe_grow_target <= held || (safe_grow_target - held) < kMetalGrowthMarginBytes ||
        (in.host_avail_bytes &&
         (*in.host_avail_bytes < res.host_reserve_bytes ||
          size_t(*in.host_avail_bytes - res.host_reserve_bytes) < host_grow_min))) {
        res.next_growth_samples = 0;
        res.reason = "deadband";
        return res;
    }

    const size_t growth_delta = safe_grow_target - held;
    // <= 24 GiB Macs (eff_small_cap != SIZE_MAX) ALWAYS require 2 calm samples before growing;
    // 1-sample severe_underfill fast-path is only permitted on > 24 GiB machines.
    const bool static_mid_swap = in.vm.valid && in.vm.swap_used_bytes >= kMetalSwapPressureBytes;
    const bool severe_underfill =
        (res.eff_small_cap == SIZE_MAX) &&
        !static_mid_swap &&
        growth_delta >= kMetalFastGrowthDeltaBytes &&
        (!in.host_avail_bytes ||
         (*in.host_avail_bytes >= res.host_reserve_bytes &&
          size_t(*in.host_avail_bytes - res.host_reserve_bytes) >=
              kMetalFastGrowthDeltaBytes + kMetalGrowHeadroomBytes));
    if (!severe_underfill && (!in.growth_samples || !in.growth_sample_due)) {
        res.next_growth_samples = 1;
        res.reason = "confirm-sample";
        return res;
    }
    res.next_growth_samples = 0;
    res.action = MetalMindAction::Grow;
    const size_t step_cap = held > SIZE_MAX - kMetalMaxGrowStepBytes ? SIZE_MAX : held + kMetalMaxGrowStepBytes;
    res.target_bytes = std::min(safe_grow_target, step_cap);
    res.reason = "grow-headroom";
    return res;
}

struct MetalEndReadReclaimInput {
    bool allow_refill = true;
    size_t held_cache_bytes = 0;
    size_t target_cache_bytes = 0;
    size_t freed_prompt_bytes = 0;
    size_t peak_cache_bytes = 0;
    uint32_t eff_pressure = 0;
    bool swap_growing = false;
    bool all_cached = false;
    bool unclamp = true;
};

struct MetalEndReadReclaimResult {
    bool should_grow = false;
    size_t target_bytes = 0;
    const char* reason = "none";
};

// Decide whether end_read() should immediately grow the balanced Metal expert cache back into
// safe Decode headroom after releasing temporary prefill buffers (h_res, agg, dq_cache, temp stage_).
// When unclamp == true (<= 18 GiB default; STRATA_METAL_END_READ_UNCLAMP=0 rolls back), skips the
// held + freed_prompt_bytes clamp so a mid-prefill hard-deficit shrink can recover up to the full
// safe target_cache_bytes (which already enforces eff_small_cap, host_reserve, vram_reserve,
// max_vram_mib, and kMetalRefillCushionBytes). Strictly grow-only: end_read() never shrinks the cache.
inline MetalEndReadReclaimResult metal_evaluate_end_read_reclaim_calc(
    const MetalEndReadReclaimInput& in) noexcept {
    if (!in.allow_refill) return {false, in.held_cache_bytes, "refill-disabled"};
    if (in.all_cached) return {false, in.held_cache_bytes, "all-cached"};
    if (in.eff_pressure >= kMetalVmPressureCritical) return {false, in.held_cache_bytes, "critical"};
    if (in.swap_growing) return {false, in.held_cache_bytes, "swap-growing"};
    const bool shrunk_during_prompt =
        in.unclamp && in.peak_cache_bytes > in.held_cache_bytes &&
        (in.peak_cache_bytes - in.held_cache_bytes) >= kMetalEndReadMinShrunkBytes;
    if (in.freed_prompt_bytes < kMetalEndReadMinFreedBytes && !shrunk_during_prompt) {
        return {false, in.held_cache_bytes, "below-trigger"};
    }
    size_t target = in.target_cache_bytes;
    if (!in.unclamp) {
        const size_t max_reclaim =
            in.held_cache_bytes > SIZE_MAX - in.freed_prompt_bytes
                ? SIZE_MAX
                : in.held_cache_bytes + in.freed_prompt_bytes;
        target = std::min(target, max_reclaim);
    }
    if (target <= in.held_cache_bytes || (target - in.held_cache_bytes) < kMetalEndReadMinGrowBytes) {
        return {false, in.held_cache_bytes, "no-headroom"};
    }
    return {true, target, "end-read-reclaim"};
}

struct MetalEndReadReseedCand {
    int il = -1;
    int e = 0;
    int trade = -1;
    float score = 0.f;
    int64_t prior = 0;
};

struct MetalEndReadReseedPair {
    int in_il = -1;
    int in_e = 0;
    int out_il = -1;
    int out_e = 0;
    int trade = -1;
    float gain = 0.f;
};

// STRATA_METAL_END_READ_RESEED is strictly opt-in (default off on all hardware tiers; =1 enables).
constexpr bool metal_end_read_reseed_enabled_calc(bool metal_balanced, bool all_cached,
                                                  int env_override) noexcept {
    if (!metal_balanced || all_cached) return false;
    return env_override > 0;
}

// Gate uncaptured DqStore release in end_read() / dq_cache_free() via STRATA_METAL_DQ_STORE_RELEASE:
// env_override == 0 disables, > 0 enables, unset (< 0) defaults ON strictly on <= 18 GiB unified memory
// and otherwise preserves the #955 condition so unmeasured tiers stay byte-identical.
constexpr bool metal_dq_store_release_enabled_calc(uint64_t host_ram_bytes,
                                                   int env_override,
                                                   bool legacy_955_enabled) noexcept {
    if (env_override == 0) return false;
    if (env_override > 0) return true;
    if (host_ram_bytes > 0 && host_ram_bytes <= kMetal16GbTierMaxBytes) return true;
    return legacy_955_enabled;
}

// Plan bounded in-place hot-for-cold VRAM expert replacements matched strictly within identical L.trade
// size classes (0 bytes of new VRAM allocated). Only pairs with hot.score > cold.score * min_ratio are selected.
inline std::vector<MetalEndReadReseedPair> metal_plan_end_read_reseed_calc(
    std::vector<std::vector<MetalEndReadReseedCand>>& non_res_by_trade,
    std::vector<std::vector<MetalEndReadReseedCand>>& res_by_trade,
    int max_swaps,
    float min_ratio = kMetalEndReadReseedMinRatio) {
    std::vector<MetalEndReadReseedPair> out;
    if (max_swaps <= 0) return out;
    const size_t nt = std::min(non_res_by_trade.size(), res_by_trade.size());
    if (nt == 0) return out;

    const auto hot_first = [](const MetalEndReadReseedCand& a, const MetalEndReadReseedCand& b) noexcept {
        if (a.score != b.score) return a.score > b.score;
        if (a.prior != b.prior) return a.prior > b.prior;
        return a.il != b.il ? a.il < b.il : a.e < b.e;
    };
    const auto cold_first = [](const MetalEndReadReseedCand& a, const MetalEndReadReseedCand& b) noexcept {
        if (a.score != b.score) return a.score < b.score;
        if (a.prior != b.prior) return a.prior < b.prior;
        return a.il != b.il ? a.il < b.il : a.e < b.e;
    };

    for (size_t c = 0; c < nt; ++c) {
        std::sort(non_res_by_trade[c].begin(), non_res_by_trade[c].end(), hot_first);
        std::sort(res_by_trade[c].begin(), res_by_trade[c].end(), cold_first);
    }

    std::vector<size_t> ni(nt, 0);
    std::vector<size_t> ri(nt, 0);
    out.reserve((size_t) max_swaps);
    for (int step = 0; step < max_swaps; ++step) {
        size_t best_c = nt;
        float best_gain = 0.f;
        for (size_t c = 0; c < nt; ++c) {
            if (ni[c] >= non_res_by_trade[c].size() || ri[c] >= res_by_trade[c].size()) continue;
            const MetalEndReadReseedCand& hot = non_res_by_trade[c][ni[c]];
            const MetalEndReadReseedCand& cold = res_by_trade[c][ri[c]];
            if (hot.score <= 0.f) continue;
            if (!(hot.score > cold.score * min_ratio)) continue;
            const float gain = hot.score - cold.score;
            if (best_c == nt || gain > best_gain) {
                best_c = c;
                best_gain = gain;
            }
        }
        if (best_c == nt) break;
        const MetalEndReadReseedCand& hot = non_res_by_trade[best_c][ni[best_c]++];
        const MetalEndReadReseedCand& cold = res_by_trade[best_c][ri[best_c]++];
        out.push_back({hot.il, hot.e, cold.il, cold.e, (int) best_c, best_gain});
    }
    return out;
}

}  // namespace strata::poly
