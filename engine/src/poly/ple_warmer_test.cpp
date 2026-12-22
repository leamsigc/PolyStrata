#include "ple_warmer.hpp"
#include "ple_warmer_os.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <psapi.h>
#ifdef _MSC_VER
#pragma comment(lib, "psapi.lib")
#endif
#else
#include <fcntl.h>
#include <sys/stat.h>
#endif

using namespace strata::poly;

namespace {

int g_failed = 0;

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);            \
            ++g_failed;                                                                     \
        }                                                                                   \
    } while (0)

void test_ple_interior_pages() {
    constexpr size_t kPg = 4096;

    // Exact page-aligned range.
    const auto* aligned = reinterpret_cast<const uint8_t*>(uintptr_t(0x10000000u));
    const PlePageRange r0 = ple_interior_pages(aligned, 3 * kPg, kPg);
    CHECK(!r0.empty());
    CHECK(r0.begin == uintptr_t(0x10000000u));
    CHECK(r0.end == uintptr_t(0x10003000u));
    CHECK(r0.bytes() == 3 * kPg);

    // Unaligned head (+64) and unaligned tail (+100): partial boundary pages excluded.
    const auto* unaligned = reinterpret_cast<const uint8_t*>(uintptr_t(0x10000040u));
    const PlePageRange r1 = ple_interior_pages(unaligned, 3 * kPg + 100, kPg);
    CHECK(!r1.empty());
    CHECK(r1.begin == uintptr_t(0x10001000u));
    CHECK(r1.end == uintptr_t(0x10003000u));
    CHECK(r1.bytes() == 2 * kPg);

    // Sub-page and single-page unaligned spans straddling a boundary produce empty range.
    CHECK(ple_interior_pages(unaligned, 1024, kPg).empty());
    CHECK(ple_interior_pages(unaligned, kPg, kPg).empty());
    CHECK(ple_interior_pages(nullptr, 4 * kPg, kPg).empty());
    CHECK(ple_interior_pages(aligned, 0, kPg).empty());
    CHECK(ple_interior_pages(aligned, 4 * kPg, 0).empty());

    // Overflow protection near UINTPTR_MAX.
    const auto* near_max = reinterpret_cast<const uint8_t*>(std::numeric_limits<uintptr_t>::max() - 128);
    CHECK(ple_interior_pages(near_max, 4096, kPg).empty());
}

void test_chunked_release_aligned_and_unaligned() {
    constexpr size_t kPg = 4096;
    constexpr size_t kChunk = 256 * 1024;
    std::vector<uint8_t> backing(4 * kChunk + 3 * kPg, 0x5Au);

    for (size_t head_off : {size_t(0), size_t(64), size_t(4095)}) {
        for (size_t tail_extra : {size_t(0), size_t(123), size_t(4095)}) {
            const uint8_t* base = backing.data() + head_off;
            const size_t total = 3 * kChunk + tail_extra;
            const PlePageRange expected = ple_interior_pages(base, total, kPg);
            CHECK(!expected.empty());

            std::vector<std::pair<uintptr_t, uintptr_t>> released;
            PleWarmer warmer;
            CHECK(warmer.start(
                base, total, kPg, kChunk, nullptr,
                [&](const uint8_t* p, size_t n) {
                    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
                    released.emplace_back(a, a + n);
                }));
            warmer.wait();

            CHECK(!warmer.active());
            // All chunks were released during warming, so active WS touched_bytes remains 0.
            CHECK(warmer.touched_bytes() == 0);
            CHECK(released.size() >= 3);

            // Verify every released span is page-aligned, inside expected, contiguous, with zero gaps or overlap.
            uintptr_t cursor = expected.begin;
            for (const auto& [a, b] : released) {
                CHECK(a % kPg == 0);
                CHECK(b % kPg == 0);
                CHECK(b > a);
                CHECK(a == cursor);
                CHECK(b <= expected.end);
                cursor = b;
            }
            CHECK(cursor == expected.end);
        }
    }
}

void test_no_release_mode_touched_and_idempotency() {
    constexpr size_t kPg = 4096;
    constexpr size_t kChunk = 128 * 1024;
    std::vector<uint8_t> buf(3 * kChunk + 137, 0x3Cu);
    const PlePageRange interior = ple_interior_pages(buf.data(), buf.size(), kPg);

    size_t willneed_bytes = 0;
    PleWarmer warmer;
    CHECK(warmer.start(
        buf.data(), buf.size(), kPg, kChunk,
        [&](const uint8_t*, size_t n) { willneed_bytes += n; }, nullptr));
    warmer.wait();

    CHECK(willneed_bytes == buf.size());
    CHECK(warmer.touched_bytes() == buf.size());

    int drop_calls = 0;
    auto drop_fn = [&](const uint8_t* p, size_t n) -> size_t {
        ++drop_calls;
        return ple_interior_pages(p, n, kPg).bytes();
    };

    // First drop advises once and resets touched_bytes to 0.
    const size_t freed1 = warmer.drop_pages(buf.data(), buf.size(), /*force=*/false, drop_fn);
    CHECK(drop_calls == 1);
    CHECK(freed1 == interior.bytes());
    CHECK(warmer.touched_bytes() == 0);

    // Second idle non-forced drop is a strict no-op (idempotent).
    const size_t freed2 = warmer.drop_pages(buf.data(), buf.size(), /*force=*/false, drop_fn);
    CHECK(drop_calls == 1);
    CHECK(freed2 == 0);

    // Emergency forced drop while idle re-advises (for OS readahead) without double-counting freed bytes.
    const size_t freed_force = warmer.drop_pages(buf.data(), buf.size(), /*force=*/true, drop_fn);
    CHECK(drop_calls == 2);
    CHECK(freed_force == 0);

    // Subsequent inference touch re-arms drop_pages(), capped at touched bytes (not full table size).
    warmer.note_touched(64 * 1024, buf.size());
    CHECK(warmer.touched_bytes() == 64 * 1024);
    const size_t freed3 = warmer.drop_pages(buf.data(), buf.size(), /*force=*/false, drop_fn);
    CHECK(drop_calls == 3);
    CHECK(freed3 == 64 * 1024);
    CHECK(warmer.touched_bytes() == 0);
}

void test_mid_warm_stop_drop_race_and_restart() {
    constexpr size_t kPg = 4096;
    constexpr size_t kChunk = 64 * 1024;
    std::vector<uint8_t> buf(64 * kChunk, 0x7Eu);

    PleWarmer warmer;
    std::atomic<bool> entered_release{false};
    std::atomic<bool> warmer_in_callback{false};
    std::atomic<bool> saw_overlap{false};
    std::atomic<int> drop_calls{0};

    CHECK(warmer.start(
        buf.data(), buf.size(), kPg, kChunk, nullptr,
        [&](const uint8_t*, size_t) {
            warmer_in_callback.store(true, std::memory_order_release);
            entered_release.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            warmer_in_callback.store(false, std::memory_order_release);
        }));

    // Wait until warmer is actively running inside chunk releases.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!entered_release.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    CHECK(entered_release.load(std::memory_order_acquire));

    // Starting a second warmer while active must be rejected without disturbing the running thread.
    CHECK(!warmer.start(buf.data(), buf.size(), kPg, kChunk, nullptr, nullptr));

    // Direct drop_pages() while warmer is mid-flight stops/joins warmer first, then drops once with zero overlap.
    const size_t freed = warmer.drop_pages(buf.data(), buf.size(), /*force=*/false, [&](const uint8_t* p, size_t n) {
        if (warmer_in_callback.load(std::memory_order_acquire) || warmer.active()) {
            saw_overlap.store(true, std::memory_order_release);
        }
        drop_calls.fetch_add(1, std::memory_order_relaxed);
        return ple_interior_pages(p, n, kPg).bytes();
    });
    CHECK(!saw_overlap.load(std::memory_order_acquire));
    CHECK(drop_calls.load(std::memory_order_relaxed) == 1);
    CHECK(!warmer.active());
    CHECK(freed == 0); // release_chunk mode already released chunks; no false freed inflation

    // Concurrent stop() + drop_pages() from two threads must also serialize cleanly without double-join or hang.
    entered_release.store(false, std::memory_order_release);
    CHECK(warmer.start(
        buf.data(), buf.size(), kPg, kChunk, nullptr,
        [&](const uint8_t*, size_t) {
            warmer_in_callback.store(true, std::memory_order_release);
            entered_release.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            warmer_in_callback.store(false, std::memory_order_release);
        }));
    const auto deadline2 = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!entered_release.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline2) {
        std::this_thread::yield();
    }
    std::thread stopper([&] { warmer.stop(); });
    (void) warmer.drop_pages(buf.data(), buf.size(), /*force=*/false, [&](const uint8_t* p, size_t n) {
        if (warmer_in_callback.load(std::memory_order_acquire) || warmer.active()) {
            saw_overlap.store(true, std::memory_order_release);
        }
        return ple_interior_pages(p, n, kPg).bytes();
    });
    stopper.join();
    CHECK(!saw_overlap.load(std::memory_order_acquire));
    CHECK(!warmer.active());

    // Repeated stop() calls are safe and never double-join or hang.
    warmer.stop();
    warmer.stop();
    CHECK(!warmer.active());

    // Clean restart after stop/drop works and finishes cleanly.
    CHECK(warmer.start(buf.data(), buf.size(), kPg, kChunk, nullptr, nullptr));
    warmer.wait();
    CHECK(!warmer.active());
    CHECK(warmer.touched_bytes() == buf.size());
    const size_t freed_after_restart =
        warmer.drop_pages(buf.data(), buf.size(), /*force=*/false,
                          [&](const uint8_t* p, size_t n) { return ple_interior_pages(p, n, kPg).bytes(); });
    CHECK(freed_after_restart == ple_interior_pages(buf.data(), buf.size(), kPg).bytes());
}

void test_real_os_file_mmap_standby_release() {
    namespace fs = std::filesystem;
    const size_t pg = ple_os_page_bytes();
    CHECK(pg >= 4096);

    const size_t file_bytes = (size_t(8) << 20) + 12345;
    std::vector<uint8_t> pattern(file_bytes);
    for (size_t i = 0; i < file_bytes; ++i) {
        pattern[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }

    const fs::path path = fs::temp_directory_path() /
                          ("strata_ple_warmer_test_" +
                           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin");
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        CHECK(out.is_open());
        if (!out.is_open()) return;
        out.write(reinterpret_cast<const char*>(pattern.data()), static_cast<std::streamsize>(pattern.size()));
        CHECK(out.good());
    }

    const uint8_t* view = nullptr;
#if defined(_WIN32)
    HANDLE fh = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
    CHECK(fh != INVALID_HANDLE_VALUE);
    HANDLE mh = nullptr;
    if (fh != INVALID_HANDLE_VALUE) {
        mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CHECK(mh != nullptr);
        if (mh) view = static_cast<const uint8_t*>(MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0));
    }
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    CHECK(fd >= 0);
    if (fd >= 0) {
        void* p = ::mmap(nullptr, file_bytes, PROT_READ, MAP_SHARED, fd, 0);
        if (p != MAP_FAILED) view = static_cast<const uint8_t*>(p);
        ::close(fd);
    }
#endif
    CHECK(view != nullptr);
    if (view) {
        // Test an unaligned interior slice (as in a GGUF tensor starting at a 64-byte offset).
        constexpr size_t kOff = 64;
        const uint8_t* base = view + kOff;
        const size_t total = file_bytes - kOff - 77;
        const PlePageRange interior = ple_interior_pages(base, total, pg);
        CHECK(!interior.empty());

        PleWarmer warmer;
#if defined(_WIN32)
        auto is_resident = [](const uint8_t* p) -> bool {
            PSAPI_WORKING_SET_EX_INFORMATION info{};
            info.VirtualAddress = const_cast<uint8_t*>(p);
            return QueryWorkingSetEx(GetCurrentProcess(), &info, sizeof(info)) != FALSE &&
                   info.VirtualAttributes.Valid != 0;
        };

        // 1. Warm with Windows chunk-by-chunk Working Set release to Standby List.
        CHECK(warmer.start(
            base, total, pg, size_t(2) << 20, nullptr,
            [](const uint8_t* p, size_t n) { (void) drop_ple_mmap_pages(p, n); }));
        warmer.wait();
        CHECK(!warmer.active());
        CHECK(warmer.touched_bytes() == 0);

        // Interior pages across the table must be out of active Working Set (on Standby List).
        const uint8_t* p0 = reinterpret_cast<const uint8_t*>(interior.begin);
        const uint8_t* p_mid = reinterpret_cast<const uint8_t*>(interior.begin + (interior.bytes() / (2 * pg)) * pg);
        const uint8_t* p_last = reinterpret_cast<const uint8_t*>(interior.end - pg);
        CHECK(!is_resident(p0));
        CHECK(!is_resident(p_mid));
        CHECK(!is_resident(p_last));

        // 2. Touching pages brings them into Working Set with exact intact bytes; drop_pages() releases them again.
        const uint8_t b0 = *static_cast<const volatile uint8_t*>(p0);
        const uint8_t b_mid = *static_cast<const volatile uint8_t*>(p_mid);
        const uint8_t b_last = *static_cast<const volatile uint8_t*>(p_last);
        CHECK(b0 == pattern[static_cast<size_t>(p0 - view)]);
        CHECK(b_mid == pattern[static_cast<size_t>(p_mid - view)]);
        CHECK(b_last == pattern[static_cast<size_t>(p_last - view)]);
        CHECK(is_resident(p0) && is_resident(p_mid) && is_resident(p_last));

        warmer.note_touched(3 * pg, total);
        const size_t freed = warmer.drop_pages(
            base, total, /*force=*/false, [](const uint8_t* p, size_t n) { return drop_ple_mmap_pages(p, n); });
        CHECK(freed == 3 * pg);
        CHECK(!is_resident(p0));
        CHECK(!is_resident(p_mid));
        CHECK(!is_resident(p_last));

        // Idempotent second drop while idle.
        CHECK(warmer.drop_pages(base, total, /*force=*/false,
                                [](const uint8_t* p, size_t n) { return drop_ple_mmap_pages(p, n); }) == 0);
#else
        // POSIX: warm with MADV_WILLNEED, then drop via MADV_DONTNEED and verify data remains intact.
        CHECK(warmer.start(
            base, total, pg, size_t(2) << 20, [](const uint8_t* p, size_t n) { ple_advise_willneed(p, n); }, nullptr));
        warmer.wait();
        CHECK(warmer.touched_bytes() == total);

        const size_t freed = warmer.drop_pages(
            base, total, /*force=*/false, [](const uint8_t* p, size_t n) { return drop_ple_mmap_pages(p, n); });
        CHECK(freed == interior.bytes());
        CHECK(warmer.drop_pages(base, total, /*force=*/false,
                                [](const uint8_t* p, size_t n) { return drop_ple_mmap_pages(p, n); }) == 0);
        // Verify file contents remain exact after MADV_DONTNEED.
        for (size_t off : {size_t(0), total / 3, total / 2, total - 1}) {
            CHECK(base[off] == pattern[kOff + off]);
        }
#endif

#if defined(_WIN32)
        UnmapViewOfFile(view);
#else
        ::munmap(const_cast<uint8_t*>(view), file_bytes);
#endif
    }
#if defined(_WIN32)
    if (mh) CloseHandle(mh);
    if (fh != INVALID_HANDLE_VALUE) CloseHandle(fh);
#endif
    std::error_code ec;
    fs::remove(path, ec);
}

}  // namespace

int main() {
    test_ple_interior_pages();
    test_chunked_release_aligned_and_unaligned();
    test_no_release_mode_touched_and_idempotency();
    test_mid_warm_stop_drop_race_and_restart();
    test_real_os_file_mmap_standby_release();
    if (g_failed) {
        std::fprintf(stderr, "poly_ple_warmer_test: %d failed\n", g_failed);
        return 1;
    }
    std::printf("poly_ple_warmer_test: ok\n");
    return 0;
}
