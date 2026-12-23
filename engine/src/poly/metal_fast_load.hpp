#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace strata::poly {

enum class MetalFastLoadDropMode : uint8_t {
    Off = 0,
    PerSlabMsync = 1,
    PerSlabMadvise = 2,
};

struct MetalFastLoadConfig {
    int threads = 0;
    bool force_msync = false;

    bool operator==(const MetalFastLoadConfig& other) const noexcept = default;
};

struct PageRange {
    uintptr_t start = 0;
    uintptr_t end = 0;

    bool operator==(const PageRange& other) const noexcept = default;
};

constexpr int metal_fast_load_auto_threads(unsigned hw_threads) noexcept {
    if (hw_threads <= 1u) return 1;
    const unsigned half = hw_threads / 2u;
    if (half < 2u) return 2;
    if (half > 8u) return 8;
    return static_cast<int>(half);
}

// Parse opt-in STRATA_METAL_FAST_LOAD env var (default OFF = {0, false}):
//   - unset / "" / "0" / "off" / "false": off ({0, false})
//   - "1" / "on" / "auto" / "true": parallel with auto threads + RAM-tier drop policy
//   - "msync" / "strict": parallel with auto threads + forced per-slab msync(MS_INVALIDATE)
//   - explicit integer "2".."16" (clamped to [2, 16]): exact thread count + RAM-tier drop policy
//   - invalid / unknown values: fail safe to off ({0, false})
inline MetalFastLoadConfig parse_metal_fast_load_env(const char* raw, unsigned hw_threads) noexcept {
    if (!raw) return {};
    while (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') ++raw;
    const char* end = raw;
    while (*end != '\0') ++end;
    while (end > raw && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;
    const size_t len = static_cast<size_t>(end - raw);
    if (len == 0 || len >= 32) return {};

    char buf[32];
    bool all_digits = true;
    for (size_t i = 0; i < len; ++i) {
        const char c = (raw[i] >= 'A' && raw[i] <= 'Z') ? static_cast<char>(raw[i] - 'A' + 'a') : raw[i];
        buf[i] = c;
        if (c < '0' || c > '9') all_digits = false;
    }
    buf[len] = '\0';

    if (std::strcmp(buf, "0") == 0 || std::strcmp(buf, "off") == 0 || std::strcmp(buf, "false") == 0) {
        return {};
    }
    if (std::strcmp(buf, "1") == 0 || std::strcmp(buf, "on") == 0 || std::strcmp(buf, "auto") == 0 ||
        std::strcmp(buf, "true") == 0) {
        return {metal_fast_load_auto_threads(hw_threads), false};
    }
    if (std::strcmp(buf, "msync") == 0 || std::strcmp(buf, "strict") == 0) {
        return {metal_fast_load_auto_threads(hw_threads), true};
    }
    if (all_digits) {
        int val = 0;
        for (size_t i = 0; i < len; ++i) {
            const int digit = buf[i] - '0';
            if (val > 16) {
                val = 16;
                break;
            }
            val = val * 10 + digit;
        }
        if (val <= 0) return {};
        if (val == 1) return {metal_fast_load_auto_threads(hw_threads), false};
        if (val > 16) val = 16;
        return {val, false};
    }
    return {};
}

constexpr size_t kMetalFastLoadMadviseMinRamBytes = size_t(96) << 30;
constexpr size_t kMetalFastLoadMadviseHeadroomBytes = size_t(16) << 30;

// Retaining inactive mmap file cache via MADV_DONTNEED (instead of evicting via msync(MS_INVALIDATE))
// is safe only on >= 96 GiB unified-memory Macs where available host headroom comfortably covers
// BOTH the Metal expert slabs AND the inactive OS file cache plus >= 16 GiB headroom.
constexpr bool metal_fast_load_madvise_safe(
    size_t host_total_bytes,
    size_t metal_cap_bytes,
    size_t expert_cache_bytes) noexcept {
    if (host_total_bytes < kMetalFastLoadMadviseMinRamBytes) return false;
    if (expert_cache_bytes == 0) return false;
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    if (expert_cache_bytes > (kMax - kMetalFastLoadMadviseHeadroomBytes) / 2) return false;
    const size_t required = 2 * expert_cache_bytes + kMetalFastLoadMadviseHeadroomBytes;
    return metal_cap_bytes >= required;
}

constexpr MetalFastLoadDropMode resolve_metal_fast_load_drop_mode(
    const MetalFastLoadConfig& cfg, bool is_small_ram, bool madvise_safe) noexcept {
    if (cfg.threads <= 0) return MetalFastLoadDropMode::Off;
    if (!cfg.force_msync && !is_small_ram && madvise_safe) {
        return MetalFastLoadDropMode::PerSlabMadvise;
    }
    return MetalFastLoadDropMode::PerSlabMsync;
}

constexpr const char* metal_fast_load_drop_mode_name(MetalFastLoadDropMode mode) noexcept {
    switch (mode) {
        case MetalFastLoadDropMode::PerSlabMsync:
            return "msync";
        case MetalFastLoadDropMode::PerSlabMadvise:
            return "madvise";
        case MetalFastLoadDropMode::Off:
        default:
            return "off";
    }
}

// Merge exact copied byte intervals [ptr, ptr + len) that overlap or touch end-to-end
// (next.start <= cur.end) BEFORE aligning strictly inward to whole OS pages
// [align_up(start, page_size), align_down(end, page_size)).
// Never merges across a non-zero gap so unowned pages between disjoint tensors are never dropped,
// while contiguous experts that share a page boundary merge cleanly without leaking that page.
inline std::vector<PageRange> coalesce_page_ranges(
    std::vector<std::pair<const void*, size_t>> raw_ranges,
    size_t page_size = 16384) {
    std::vector<PageRange> out;
    if (page_size == 0 || raw_ranges.empty()) return out;

    constexpr uintptr_t kMaxAddr = std::numeric_limits<uintptr_t>::max();
    std::vector<PageRange> spans;
    spans.reserve(raw_ranges.size());
    for (const auto& [ptr, len] : raw_ranges) {
        if (!ptr || len == 0) continue;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t n = static_cast<uintptr_t>(len);
        if (n > kMaxAddr - lo) continue;
        spans.push_back({lo, lo + n});
    }
    if (spans.empty()) return out;

    std::sort(spans.begin(), spans.end(), [](const PageRange& a, const PageRange& b) noexcept {
        return a.start != b.start ? a.start < b.start : a.end < b.end;
    });

    std::vector<PageRange> merged;
    merged.reserve(spans.size());
    for (const PageRange& r : spans) {
        if (!merged.empty() && r.start <= merged.back().end) {
            if (r.end > merged.back().end) merged.back().end = r.end;
        } else {
            merged.push_back(r);
        }
    }

    const uintptr_t pg = static_cast<uintptr_t>(page_size);
    out.reserve(merged.size());
    for (const PageRange& m : merged) {
        const uintptr_t rem = m.start % pg;
        if (rem != 0 && m.start > kMaxAddr - (pg - rem)) continue;
        const uintptr_t a = rem == 0 ? m.start : m.start + (pg - rem);
        const uintptr_t b = (m.end / pg) * pg;
        if (b > a) out.push_back({a, b});
    }
    return out;
}

}  // namespace strata::poly
