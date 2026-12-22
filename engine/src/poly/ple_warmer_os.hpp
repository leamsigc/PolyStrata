#pragma once

#include "ple_warmer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::poly {

inline size_t ple_os_page_bytes() noexcept {
    static const size_t pg = []() -> size_t {
#if defined(_WIN32)
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        return si.dwPageSize >= 4096 ? static_cast<size_t>(si.dwPageSize) : size_t(4096);
#elif defined(__APPLE__)
        return static_cast<size_t>(std::max<long>(getpagesize(), 4096));
#elif defined(__linux__)
        return static_cast<size_t>(std::max<long>(sysconf(_SC_PAGESIZE), 4096));
#else
        return 4096;
#endif
    }();
    return pg;
}

inline void ple_advise_willneed(const uint8_t* p, size_t n) noexcept {
#if defined(__linux__) || defined(__APPLE__)
    if (!p || n == 0) return;
    const size_t pg = ple_os_page_bytes();
    const uintptr_t raw = reinterpret_cast<uintptr_t>(p);
    const uintptr_t a = raw - (raw % pg);
    const uintptr_t b = raw + n;
    if (b > a) (void) madvise(reinterpret_cast<void*>(a), static_cast<size_t>(b - a), MADV_WILLNEED);
#else
    (void) p;
    (void) n;
#endif
}

// Releases whole interior mapped pages of [p, p + n) from the process working set / page tables.
// On Windows, VirtualUnlock on unlocked file-backed mapped pages removes them from the active
// Working Set and moves them to the Standby List (returning FALSE / ERROR_NOT_LOCKED on success),
// keeping them warm in Standby RAM while counting them as available in GlobalMemoryStatusEx().
inline size_t drop_ple_mmap_pages(const uint8_t* p, size_t n) noexcept {
    const PlePageRange r = ple_interior_pages(p, n, ple_os_page_bytes());
    if (r.empty()) return 0;
#if defined(_WIN32)
    (void) VirtualUnlock(reinterpret_cast<LPVOID>(r.begin), static_cast<SIZE_T>(r.bytes()));
    return r.bytes();
#elif defined(__APPLE__)
    (void) msync(reinterpret_cast<void*>(r.begin), r.bytes(), MS_INVALIDATE);
    (void) madvise(reinterpret_cast<void*>(r.begin), r.bytes(), MADV_DONTNEED);
    return r.bytes();
#elif defined(__linux__)
    (void) madvise(reinterpret_cast<void*>(r.begin), r.bytes(), MADV_DONTNEED);
    return r.bytes();
#else
    return 0;
#endif
}

}  // namespace strata::poly
