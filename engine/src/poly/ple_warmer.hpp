#pragma once

#include "strata/poly/cold_budget.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>

namespace strata::poly {

// Interior whole-page subrange [begin, end) strictly inside [p, p + n).
// Partial head and tail pages that may share bytes with neighboring tensors are never included.
struct PlePageRange {
    uintptr_t begin = 0;
    uintptr_t end = 0;

    size_t bytes() const noexcept { return end > begin ? static_cast<size_t>(end - begin) : 0; }
    bool empty() const noexcept { return end <= begin; }
};

inline PlePageRange ple_interior_pages(const uint8_t* p, size_t n, size_t pg) noexcept {
    if (!p || n == 0 || pg == 0) return {};
    const uintptr_t raw = reinterpret_cast<uintptr_t>(p);
    if (std::numeric_limits<uintptr_t>::max() - raw < n) return {};
    const uintptr_t hi = raw + n;
    const uintptr_t rem = raw % pg;
    const uintptr_t skip = rem == 0 ? 0 : (pg - rem);
    if (n <= skip) return {};
    const uintptr_t a = raw + skip;
    const uintptr_t b = hi - (hi % pg);
    if (b <= a) return {};
    return {a, b};
}

// Manages the background PLE mmap warming thread and page-release lifecycle.
// Header-only and free of OS headers so engine headers can embed it without polluting include order;
// OS page advisories are supplied by the caller (see ple_warmer_os.hpp).
class PleWarmer {
public:
    PleWarmer() = default;
    ~PleWarmer() { stop(); }

    PleWarmer(const PleWarmer&) = delete;
    PleWarmer& operator=(const PleWarmer&) = delete;
    PleWarmer(PleWarmer&&) = delete;
    PleWarmer& operator=(PleWarmer&&) = delete;

    bool active() const noexcept { return running_.load(std::memory_order_acquire); }
    size_t touched_bytes() const noexcept { return touched_bytes_.load(std::memory_order_acquire); }

    // Records an upper bound of PLE bytes faulted into the working set / page tables since the last
    // drop_pages() call, saturated at cap. Lock-free for the per-step prepare_ple() hot path.
    void note_touched(size_t bytes, size_t cap) noexcept {
        if (bytes == 0 || cap == 0) return;
        size_t cur = touched_bytes_.load(std::memory_order_relaxed);
        while (cur < cap) {
            const size_t next = std::min(cap, saturating_add_sz(cur, bytes));
            if (touched_bytes_.compare_exchange_weak(cur, next, std::memory_order_release,
                                                     std::memory_order_relaxed))
                break;
        }
    }

    // Starts background sequential warming over [base, base + total) in chunk_bytes increments.
    // When release_chunk_fn is provided (Windows), each warmed chunk's interior pages are released
    // immediately from the active Working Set to the Standby List so peak active WS stays bounded to
    // one chunk while warmed pages remain hot in Standby RAM.
    template <class WillNeedFn, class ReleaseChunkFn>
    bool start(const uint8_t* base, size_t total, size_t page_bytes, size_t chunk_bytes,
               WillNeedFn willneed_fn, ReleaseChunkFn release_chunk_fn) {
        if (!base || total == 0 || page_bytes == 0 || chunk_bytes == 0) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (thread_.joinable()) {
            if (running_.load(std::memory_order_acquire)) return false;
            thread_.join();
        }
        stop_.store(false, std::memory_order_release);
        running_.store(true, std::memory_order_release);
        const bool release_chunks = has_span_fn(release_chunk_fn);
        try {
            thread_ = std::thread([this, base, total, page_bytes, chunk_bytes, release_chunks,
                                   willneed = std::move(willneed_fn),
                                   release = std::move(release_chunk_fn)]() mutable {
                struct RunningGuard {
                    std::atomic<bool>& flag;
                    ~RunningGuard() { flag.store(false, std::memory_order_release); }
                } guard{running_};

                const PlePageRange table_pages = ple_interior_pages(base, total, page_bytes);
                uintptr_t released_end = table_pages.begin;
                uintptr_t last_touched_hi = reinterpret_cast<uintptr_t>(base);
                const volatile uint8_t* vbase = base;
                uint8_t acc = 0;

                constexpr size_t kStopCheckPages = 64;
                for (size_t off = 0; off < total; off += chunk_bytes) {
                    if (stop_.load(std::memory_order_acquire)) break;
                    const size_t len = std::min(chunk_bytes, total - off);
                    invoke_span_fn(willneed, base + off, len);

                    size_t touched_in_chunk = 0;
                    size_t page_idx = 0;
                    bool stopped = false;
                    for (size_t i = 0; i < len; i += page_bytes, ++page_idx) {
                        if ((page_idx & (kStopCheckPages - 1)) == 0 && stop_.load(std::memory_order_acquire)) {
                            stopped = true;
                            break;
                        }
                        acc ^= vbase[off + i];
                        touched_in_chunk = (len - i > page_bytes) ? (i + page_bytes) : len;
                    }
                    if (!stopped && len > 0) {
                        acc ^= vbase[off + len - 1];
                        touched_in_chunk = len;
                    }
                    if (touched_in_chunk > 0) {
                        const uintptr_t touched_hi = reinterpret_cast<uintptr_t>(base + off) + touched_in_chunk;
                        if (touched_hi > last_touched_hi) last_touched_hi = touched_hi;
                        if (release_chunks && !table_pages.empty()) {
                            const uintptr_t chunk_end =
                                std::min(table_pages.end, touched_hi - (touched_hi % page_bytes));
                            if (chunk_end > released_end) {
                                invoke_span_fn(release, reinterpret_cast<const uint8_t*>(released_end),
                                               static_cast<size_t>(chunk_end - released_end));
                                released_end = chunk_end;
                            }
                        } else if (!release_chunks) {
                            note_touched(touched_in_chunk, total);
                        }
                    }
                    if (stopped) break;
                }
                if (release_chunks && !table_pages.empty() && last_touched_hi > released_end) {
                    const uintptr_t fin_end = std::min(table_pages.end, round_up_uintptr(last_touched_hi, page_bytes));
                    if (fin_end > released_end) {
                        invoke_span_fn(release, reinterpret_cast<const uint8_t*>(released_end),
                                       static_cast<size_t>(fin_end - released_end));
                        released_end = fin_end;
                    }
                }
                volatile uint8_t sink = acc;
                (void) sink;
            });
        } catch (...) {
            running_.store(false, std::memory_order_release);
            throw;
        }
        return true;
    }

    // Signals any running warmer thread to exit and joins it. Idempotent and thread-safe.
    void stop() {
        stop_.store(true, std::memory_order_release);
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true, std::memory_order_release);
        if (thread_.joinable()) thread_.join();
        running_.store(false, std::memory_order_release);
    }

    // Joins any finished or running warmer thread without signalling early stop (primarily for tests).
    void wait() {
        std::lock_guard<std::mutex> lk(mu_);
        if (thread_.joinable()) thread_.join();
        running_.store(false, std::memory_order_release);
    }

    // Stops and joins any running warmer thread, then invokes drop_fn(base, total) if pages were
    // touched/warmed since the last drop or if force is true (emergency shrink).
    // Returns bytes newly advised toward shrink_host_ram()'s target without double-counting idle drops.
    template <class DropFn>
    size_t drop_pages(const uint8_t* base, size_t total, bool force, DropFn&& drop_fn) {
        stop_.store(true, std::memory_order_release);
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true, std::memory_order_release);
        const bool had_thread = running_.load(std::memory_order_acquire) || thread_.joinable();
        if (thread_.joinable()) thread_.join();
        running_.store(false, std::memory_order_release);

        const size_t touched = touched_bytes_.exchange(0, std::memory_order_acq_rel);
        if (!base || total == 0) return 0;
        if (touched == 0 && !had_thread && !force) return 0;

        const size_t advised = drop_fn(base, total);
        return std::min(advised, touched);
    }

private:
    template <class Fn>
    static bool has_span_fn(const Fn& fn) noexcept {
        if constexpr (std::is_same_v<std::decay_t<Fn>, std::nullptr_t>) {
            return false;
        } else if constexpr (std::is_convertible_v<Fn, bool>) {
            return static_cast<bool>(fn);
        } else {
            return true;
        }
    }

    template <class Fn>
    static void invoke_span_fn(Fn& fn, const uint8_t* p, size_t n) {
        if constexpr (!std::is_same_v<std::decay_t<Fn>, std::nullptr_t>) {
            if constexpr (std::is_convertible_v<Fn, bool>) {
                if (fn) fn(p, n);
            } else {
                fn(p, n);
            }
        }
    }

    static uintptr_t round_up_uintptr(uintptr_t v, size_t pg) noexcept {
        if (pg <= 1) return v;
        const uintptr_t rem = v % pg;
        if (rem == 0) return v;
        const uintptr_t add = static_cast<uintptr_t>(pg) - rem;
        return std::numeric_limits<uintptr_t>::max() - v < add ? std::numeric_limits<uintptr_t>::max() : v + add;
    }

    std::mutex mu_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> running_{false};
    std::atomic<size_t> touched_bytes_{0};
    std::thread thread_;
};

}  // namespace strata::poly
