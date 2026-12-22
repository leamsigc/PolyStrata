#pragma once
// src/poly/wddm_runtime_floor.hpp - Windows WDDM runtime VRAM floor policy and periodic GPU queue kick helper.
//
// Pure C++ header with no platform or CUDA headers so CUDA/HIP/Metal/SYCL builds and standalone host unit tests
// (poly_vram_budget_test) share the exact same policy logic.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace strata::poly {

struct WddmRuntimeMarginInput {
    bool wddm_small_gpu = false;     ///< <= 10 GiB Windows WDDM adapter
    uint64_t wddm_cliff_cap = 0;     ///< >0 when piecewise VMM mapping learned a multi-process cliff ceiling
    bool vram_physical = false;      ///< --vram-physical bypasses DXGI budget
    bool pool_claimed = false;       ///< --vram-pool claimed handles (pool owns its own reserve margin)
    bool ram_tight = false;          ///< host RAM tight relative to model size
    bool explicit_reserve = false;   ///< user passed --vram-reserve-mib >= 0
    bool batch_on = false;           ///< --batch > 0 concurrent multi-slot decode
    int reserve_mib = 0;             ///< load-time reserve_mib_
    int rec_room_mib = 0;            ///< temporary room during graph recording
};

struct WddmRuntimeMargins {
    int base_keep_mib = 0;
    int keep_mib = 0;
    int shrink_mib = 0;
};

// Computes runtime grow (`keep_mib`) and shrink (`shrink_mib`) margins in MiB for Engine::vram_budget_config().
//
// On <= 10 GiB Windows WDDM GPUs without a detected multi-process cliff (raw DXGI CurrentBudget active), secondary
// requests must not halve load-time reserve_mib_ down to 128-192 MiB (shrink floor 64-96 MiB): when local VidMm
// headroom drops that low during streamed-MoE KV growth, WDDM VidMm begins paging out CUDA module code and LUTs.
// Preserving reserve_mib_ as base_keep_mib and clamping the shrink floor to at least min(256/384 MiB, reserve_mib_ - 128)
// keeps a 128 MiB deadband against false post-graph shrinks while protecting secondary requests from VidMm paging.
// When wddm_cliff_cap > 0, snap.dxgi_budget_bytes is already clamped well below raw DXGI budget, so we keep a compact
// margin below the learned cliff without double-counting the startup reserve.
inline WddmRuntimeMargins compute_wddm_runtime_margins(const WddmRuntimeMarginInput& in) noexcept {
    const bool wddm_small_unclamped = in.wddm_small_gpu && !in.vram_physical && !in.pool_claimed &&
                                      in.wddm_cliff_cap == 0 && !in.explicit_reserve;
    const bool full_keep =
        in.explicit_reserve || in.ram_tight || wddm_small_unclamped || (in.wddm_small_gpu && in.batch_on);
    int base_keep_mib = full_keep ? std::max(in.reserve_mib, 0) : std::max(in.reserve_mib / 2, 128);
    if (in.wddm_cliff_cap > 0 && !in.explicit_reserve) {
        base_keep_mib = std::min(base_keep_mib, in.batch_on ? 192 : 128);
    }
    const int keep_mib = std::max(base_keep_mib + in.rec_room_mib, 0);
    int min_shrink_mib = 64;
    if (wddm_small_unclamped) {
        const int target_floor = in.batch_on ? 384 : 256;
        const int deadband_cap = in.reserve_mib > 0 ? std::max(in.reserve_mib - 128, 64) : target_floor;
        min_shrink_mib = std::min(target_floor, deadband_cap);
    } else if (in.wddm_small_gpu && !in.vram_physical && in.wddm_cliff_cap > 0 && !in.explicit_reserve) {
        min_shrink_mib = in.batch_on ? 128 : 96;
    }
    const int shrink_mib = std::max(keep_mib / 2, min_shrink_mib);
    return {base_keep_mib, keep_mib, shrink_mib};
}

enum class KickTick {
    Continue,
    Done,
};

// Waits until `done` becomes true. Zero overhead on the fast path where `done` is already true.
// While waiting on the slow path with `poll_interval > 0`, wakes periodically, drops `mtx`, and invokes `on_tick()`
// so Windows WDDM callers can call `cudaEventQuery` outside the lock to kick deferred WDDM command-buffer submission
// and surface async GPU faults immediately instead of hanging until watchdog timeout.
template <class TickFn>
inline void wait_with_periodic_kick(std::mutex& mtx, std::condition_variable& cv, const std::atomic<bool>& done,
                                    std::chrono::milliseconds poll_interval, TickFn&& on_tick) {
    if (done.load(std::memory_order_acquire)) return;
    std::unique_lock<std::mutex> lk(mtx);
    bool polling = poll_interval.count() > 0;
    while (!done.load(std::memory_order_acquire)) {
        if (!polling) {
            cv.wait(lk, [&] { return done.load(std::memory_order_acquire); });
            break;
        }
        if (cv.wait_for(lk, poll_interval, [&] { return done.load(std::memory_order_acquire); })) {
            break;
        }
        lk.unlock();
        const KickTick res = on_tick();
        if (res == KickTick::Done) polling = false;
        lk.lock();
    }
}

}  // namespace strata::poly
