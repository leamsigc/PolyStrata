// src/poly/win_direct_io.cpp - see win_direct_io.hpp.
#include "win_direct_io.hpp"

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::poly {

namespace {

struct Completion {
    uint64_t tag = 0;
    uint32_t bytes = 0;
    bool ok = false;
};

struct Pending {
    uint64_t offset = 0;
    void* buffer = nullptr;
    uint32_t length = 0;
    uint64_t tag = 0;
};

struct Piece {
    uint64_t file_off = 0;   ///< aligned offset in file
    uint32_t io_len = 0;     ///< aligned I/O length
    uint32_t skip = 0;       ///< offset inside bounce slot where wanted bytes start (0 when direct)
    uint32_t copy = 0;       ///< wanted byte count
    uint8_t* dst = nullptr;  ///< caller destination pointer
    bool direct = false;     ///< true: submit directly into `dst`, zero bounce copy
};

uint32_t next_pow2_at_least(uint32_t v, uint32_t floor_align) {
    uint32_t a = floor_align;
    while (a < v && a < (1u << 20)) a <<= 1;
    return a;
}

#if defined(_WIN32)
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 0) {
        const int a = MultiByteToWideChar(CP_ACP, 0, s.c_str(), -1, nullptr, 0);
        if (a <= 0) return {};
        std::wstring out((size_t) a, L'\0');
        MultiByteToWideChar(CP_ACP, 0, s.c_str(), -1, out.data(), a);
        if (!out.empty() && out.back() == L'\0') out.pop_back();
        return out;
    }
    std::wstring out((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), n);
    if (!out.empty() && out.back() == L'\0') out.pop_back();
    return out;
}

struct WinReq {
    OVERLAPPED ov;   ///< must stay first: OVERLAPPED* converts back to WinReq*
    uint64_t tag;
};

constexpr ULONG_PTR kWakeKey = 1;
constexpr ULONG_PTR kNudgeKey = 2;
#endif

}  // namespace

void* DirectIoReader::alloc_aligned(size_t bytes, size_t align) {
    if (bytes == 0) return nullptr;
    const size_t a = std::max<size_t>(align, kDefaultAlign);
    const size_t padded = (bytes + a - 1) / a * a;
#if defined(_WIN32)
    // VirtualAlloc starts at 64 KiB allocation granularity, satisfying 4 KiB+ unbuffered DMA alignment without
    // touching the CRT heap or Windows file cache.
    if (a <= 65536) {
        return VirtualAlloc(nullptr, padded, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    }
    return _aligned_malloc(padded, a);
#else
    void* p = nullptr;
    return posix_memalign(&p, a, padded) == 0 ? p : nullptr;
#endif
}

void DirectIoReader::free_aligned(void* p) {
    if (!p) return;
#if defined(_WIN32)
    // Try VirtualFree first (fast path for all standard <= 64 KiB aligned buffers); if p came from _aligned_malloc,
    // VirtualQuery detects MEM_COMMIT base mismatch, so we keep alloc_aligned strictly VirtualAlloc for <= 64 KiB.
    MEMORY_BASIC_INFORMATION mbi{};
    if (VirtualQuery(p, &mbi, sizeof(mbi)) == sizeof(mbi) && mbi.AllocationBase == p && mbi.Type == MEM_PRIVATE) {
        VirtualFree(p, 0, MEM_RELEASE);
    } else {
        _aligned_free(p);
    }
#else
    std::free(p);
#endif
}

int win_direct_env_mode() noexcept {
    const char* v = std::getenv("STRATA_POLY_WIN_DIRECT");
    if (!v || !v[0]) return -1;
    if (v[0] == '0' || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0 ||
        std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0) {
        return 0;
    }
    return 1;
}

bool win_direct_enabled() noexcept {
    const int mode = win_direct_env_mode();
    if (mode == 0) return false;
    if (mode == 1) return true;
#if defined(_WIN32) || defined(__linux__) || defined(__APPLE__)
    return true;
#else
    return false;
#endif
}

bool should_auto_ple_direct(bool is_qwen4, int ple_direct_opt, int win_direct_mode, const char* auto_ple_env,
                            uint64_t gguf_bytes, uint64_t vram_free_bytes, uint64_t avail_ram_bytes) noexcept {
    if (!is_qwen4 || ple_direct_opt != 0 || win_direct_mode == 0) return false;
    if (!(auto_ple_env && auto_ple_env[0] == '1')) return false;
    if (avail_ram_bytes == 0) return false;
    const uint64_t host_bytes = gguf_bytes > vram_free_bytes ? (gguf_bytes - vram_free_bytes) : 0u;
    constexpr uint64_t kHeadroom = uint64_t(4) << 30;
    return host_bytes > UINT64_MAX - kHeadroom || (host_bytes + kHeadroom) > avail_ram_bytes;
}

#if defined(_WIN32)

struct DirectIoReader::Impl {
    std::mutex call_mu;          ///< serializes concurrent read_batch() calls on one reader
    std::string path;
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE fallback_file = INVALID_HANDLE_VALUE;
    HANDLE port = nullptr;
    bool unbuffered = false;
    uint64_t size = 0;
    uint32_t align = DirectIoReader::kDefaultAlign;

    std::mutex mu;               ///< guards request queue, free_reqs, immediate, inflight
    std::deque<WinReq*> free_reqs;
    std::vector<WinReq*> all_reqs;
    std::deque<Completion> immediate;
    std::deque<Pending> queue;
    size_t inflight = 0;
    std::condition_variable cv;
    bool stop = false;
    std::vector<std::thread> pool;

    uint8_t* bounce = nullptr;
    size_t bounce_slot_bytes = 0;
    std::vector<Piece> pieces;

    WinReq* take_req() {
        if (free_reqs.empty()) {
            WinReq* r = new WinReq();
            all_reqs.push_back(r);
            return r;
        }
        WinReq* r = free_reqs.front();
        free_reqs.pop_front();
        return r;
    }

    void issue(const Pending& p) {
        WinReq* r = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            r = take_req();
            ++inflight;   // tracked before ReadFile so close() cannot miss an immediate completion
        }
        std::memset(&r->ov, 0, sizeof(r->ov));
        r->ov.Offset = (DWORD) (p.offset & 0xFFFFFFFFull);
        r->ov.OffsetHigh = (DWORD) (p.offset >> 32);
        r->tag = p.tag;
        if (!ReadFile(file, p.buffer, p.length, nullptr, &r->ov)) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) {
                std::lock_guard<std::mutex> lk(mu);
                free_reqs.push_back(r);
                --inflight;
                immediate.push_back(Completion{p.tag, 0, e == ERROR_HANDLE_EOF});
                PostQueuedCompletionStatus(port, 0, kNudgeKey, nullptr);
            }
        }
    }

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            issue(p);
            lk.lock();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        for (std::thread& t : pool) {
            if (t.joinable()) t.join();
        }
        pool.clear();
        stop = false;
    }

    void drain() {
        if (file != INVALID_HANDLE_VALUE) CancelIoEx(file, nullptr);
        if (port == nullptr) return;
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(mu);
                if (inflight == 0) return;
            }
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            OVERLAPPED* ov = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(port, &bytes, &key, &ov, INFINITE);
            if (ov == nullptr) {
                if (!ok) return;
                continue;
            }
            std::lock_guard<std::mutex> lk(mu);
            free_reqs.push_back(reinterpret_cast<WinReq*>(ov));
            --inflight;
        }
    }

    bool submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag) {
        if (file == INVALID_HANDLE_VALUE || length == 0) return false;
        if ((offset % align) != 0 || (length % align) != 0 || (reinterpret_cast<uintptr_t>(buffer) % align) != 0) {
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            queue.push_back(Pending{offset, buffer, length, tag});
        }
        cv.notify_one();
        return true;
    }

    int wait_completions(Completion* out, int max) {
        if (max <= 0 || file == INVALID_HANDLE_VALUE) return 0;
        int n = 0;
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(mu);
                while (n < max && !immediate.empty()) {
                    out[n++] = immediate.front();
                    immediate.pop_front();
                }
            }
            if (n > 0) return n;
            OVERLAPPED_ENTRY entries[64];
            ULONG got = 0;
            if (!GetQueuedCompletionStatusEx(port, entries, 64, &got, INFINITE, FALSE)) return n;
            std::lock_guard<std::mutex> lk(mu);
            for (ULONG i = 0; i < got; ++i) {
                if (entries[i].lpOverlapped == nullptr) continue;
                auto* r = reinterpret_cast<WinReq*>(entries[i].lpOverlapped);
                const uint32_t status = (uint32_t) r->ov.Internal;
                Completion c;
                c.tag = r->tag;
                c.bytes = entries[i].dwNumberOfBytesTransferred;
                // STATUS_SUCCESS (0) or STATUS_END_OF_FILE (0xC0000011) for a valid mid-page EOF read.
                c.ok = (status == 0u) || (status == 0xC0000011u);
                if (n < max) out[n++] = c;
                else immediate.push_back(c);
                free_reqs.push_back(r);
                --inflight;
            }
            if (n > 0) return n;
        }
    }

    bool read_buffered_fallback(uint64_t offset, uint8_t* dst, size_t length) {
        if (length == 0) return true;
        if (offset > size || length > size - offset) return false;
        if (fallback_file == INVALID_HANDLE_VALUE) {
            const std::wstring wpath = utf8_to_wide(path);
            fallback_file = CreateFileW(wpath.c_str(), GENERIC_READ,
                                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                        FILE_ATTRIBUTE_NORMAL, nullptr);
            if (fallback_file == INVALID_HANDLE_VALUE) return false;
        }
        size_t done = 0;
        while (done < length) {
            OVERLAPPED ov{};
            const uint64_t pos = offset + done;
            ov.Offset = (DWORD) (pos & 0xFFFFFFFFull);
            ov.OffsetHigh = (DWORD) (pos >> 32);
            DWORD got = 0;
            const DWORD want = (DWORD) std::min<size_t>(length - done, size_t(1) << 30);
            if (!ReadFile(fallback_file, dst + done, want, &got, &ov) || got == 0) return false;
            done += (size_t) got;
        }
        return true;
    }

    bool ensure_bounce() {
        const size_t slot = (size_t) DirectIoReader::kPieceBytes + (size_t) align;
        if (bounce && bounce_slot_bytes >= slot) return true;
        DirectIoReader::free_aligned(bounce);
        bounce = (uint8_t*) DirectIoReader::alloc_aligned(slot * (size_t) DirectIoReader::kQueueDepth, align);
        bounce_slot_bytes = bounce ? slot : 0;
        return bounce != nullptr;
    }

    void close_handles() {
        stop_pool();
        drain();
        if (port != nullptr) {
            CloseHandle(port);
            port = nullptr;
        }
        if (file != INVALID_HANDLE_VALUE) {
            CloseHandle(file);
            file = INVALID_HANDLE_VALUE;
        }
        if (fallback_file != INVALID_HANDLE_VALUE) {
            CloseHandle(fallback_file);
            fallback_file = INVALID_HANDLE_VALUE;
        }
        unbuffered = false;
        size = 0;
        align = DirectIoReader::kDefaultAlign;
        path.clear();
        {
            std::lock_guard<std::mutex> lk(mu);
            immediate.clear();
            queue.clear();
            inflight = 0;
        }
        DirectIoReader::free_aligned(bounce);
        bounce = nullptr;
        bounce_slot_bytes = 0;
    }
};

bool DirectIoReader::open(const std::string& path, std::string& err, int workers, bool mapped_elsewhere,
                          DirectAccessHint hint) {
    std::lock_guard<std::mutex> call_lk(impl_->call_mu);
    impl_->close_handles();
    if (workers < 0 || workers > 64) {
        err = "DirectIoReader: workers must be 0 (default) or 1..64";
        return false;
    }
    const std::wstring wpath = utf8_to_wide(path);
    if (wpath.empty()) {
        err = "DirectIoReader: empty path";
        return false;
    }
    const DWORD buffering = mapped_elsewhere ? 0u : FILE_FLAG_NO_BUFFERING;
    const DWORD access_flag =
        hint == DirectAccessHint::kSequential ? FILE_FLAG_SEQUENTIAL_SCAN : FILE_FLAG_RANDOM_ACCESS;
    impl_->file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING, buffering | FILE_FLAG_OVERLAPPED | access_flag, nullptr);
    if (impl_->file == INVALID_HANDLE_VALUE && !mapped_elsewhere) {
        // Fallback if filesystem/driver refuses FILE_FLAG_NO_BUFFERING (e.g. virtual/network share)
        impl_->unbuffered = false;
        impl_->file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED | access_flag, nullptr);
    } else {
        impl_->unbuffered = (buffering != 0u);
    }
    if (impl_->file == INVALID_HANDLE_VALUE) {
        err = "DirectIoReader: cannot open " + path + " (win32 error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(impl_->file, &sz) || sz.QuadPart < 0) {
        err = "DirectIoReader: cannot size " + path;
        impl_->close_handles();
        return false;
    }
    impl_->size = (uint64_t) sz.QuadPart;
    impl_->path = path;
    FILE_STORAGE_INFO fsi{};
    if (GetFileInformationByHandleEx(impl_->file, FileStorageInfo, &fsi, sizeof(fsi)) &&
        fsi.LogicalBytesPerSector > 0) {
        impl_->align = next_pow2_at_least(fsi.LogicalBytesPerSector, kDefaultAlign);
    } else {
        impl_->align = kDefaultAlign;
    }
    impl_->port = CreateIoCompletionPort(impl_->file, nullptr, 0, 1);
    if (impl_->port == nullptr) {
        err = "DirectIoReader: CreateIoCompletionPort failed (win32 error " + std::to_string(GetLastError()) + ")";
        impl_->close_handles();
        return false;
    }
    const int n = workers > 0 ? workers : kDefaultWinWorkers;
    try {
        impl_->pool.reserve((size_t) n);
        for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { impl_->worker(); });
    } catch (const std::exception& e) {
        impl_->close_handles();
        err = std::string("DirectIoReader: cannot start worker pool: ") + e.what();
        return false;
    }
    return true;
}

#else  // POSIX (Linux O_DIRECT / macOS F_NOCACHE)

struct DirectIoReader::Impl {
    std::mutex call_mu;
    std::string path;
    int fd = -1;
    int fallback_fd = -1;
    bool unbuffered = false;
    uint64_t size = 0;
    uint32_t align = DirectIoReader::kDefaultAlign;

    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::deque<Pending> queue;
    std::deque<Completion> done;
    bool stop = false;
    std::vector<std::thread> pool;

    uint8_t* bounce = nullptr;
    size_t bounce_slot_bytes = 0;
    std::vector<Piece> pieces;

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv_work.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            uint32_t total = 0;
            bool ok = true;
            auto* dst = static_cast<uint8_t*>(p.buffer);
            while (total < p.length) {
                const ssize_t got = ::pread(fd, dst + total, p.length - total, (off_t) (p.offset + total));
                if (got < 0) {
                    if (errno == EINTR) continue;
                    ok = false;
                    total = 0;
                    break;
                }
                if (got == 0) break;   // EOF
                total += (uint32_t) got;
                if (unbuffered && (total % align) != 0) break;   // short unaligned O_DIRECT read indicates EOF
            }
            lk.lock();
            const bool was_empty = done.empty();
            done.push_back(Completion{p.tag, total, ok});
            if (was_empty) cv_done.notify_all();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (std::thread& t : pool) {
            if (t.joinable()) t.join();
        }
        pool.clear();
        stop = false;
    }

    bool submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag) {
        if (fd < 0 || length == 0) return false;
        if ((offset % align) != 0 || (length % align) != 0 || (reinterpret_cast<uintptr_t>(buffer) % align) != 0) {
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            queue.push_back(Pending{offset, buffer, length, tag});
        }
        cv_work.notify_one();
        return true;
    }

    int wait_completions(Completion* out, int max) {
        if (max <= 0 || fd < 0) return 0;
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return !done.empty() || stop; });
        int n = 0;
        while (n < max && !done.empty()) {
            out[n++] = done.front();
            done.pop_front();
        }
        return n;
    }

    bool read_buffered_fallback(uint64_t offset, uint8_t* dst, size_t length) {
        if (length == 0) return true;
        if (offset > size || length > size - offset) return false;
        if (fallback_fd < 0) {
            fallback_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fallback_fd < 0) return false;
        }
        size_t done_b = 0;
        while (done_b < length) {
            const ssize_t got = ::pread(fallback_fd, dst + done_b, length - done_b, (off_t) (offset + done_b));
            if (got < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (got == 0) return false;
            done_b += (size_t) got;
        }
        return true;
    }

    bool ensure_bounce() {
        const size_t slot = (size_t) DirectIoReader::kPieceBytes + (size_t) align;
        if (bounce && bounce_slot_bytes >= slot) return true;
        DirectIoReader::free_aligned(bounce);
        bounce = (uint8_t*) DirectIoReader::alloc_aligned(slot * (size_t) DirectIoReader::kQueueDepth, align);
        bounce_slot_bytes = bounce ? slot : 0;
        return bounce != nullptr;
    }

    void close_handles() {
        stop_pool();
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        if (fallback_fd >= 0) {
            ::close(fallback_fd);
            fallback_fd = -1;
        }
        unbuffered = false;
        size = 0;
        align = DirectIoReader::kDefaultAlign;
        path.clear();
        done.clear();
        queue.clear();
        DirectIoReader::free_aligned(bounce);
        bounce = nullptr;
        bounce_slot_bytes = 0;
    }
};

bool DirectIoReader::open(const std::string& path, std::string& err, int workers, bool mapped_elsewhere,
                          DirectAccessHint hint) {
    std::lock_guard<std::mutex> call_lk(impl_->call_mu);
    impl_->close_handles();
    (void) mapped_elsewhere;   // Linux O_DIRECT does not serialize behind an existing mapping
    if (workers < 0 || workers > 64) {
        err = "DirectIoReader: workers must be 0 (default) or 1..64";
        return false;
    }
#if defined(O_DIRECT)
    impl_->unbuffered = true;
    impl_->fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (impl_->fd < 0 && (errno == EINVAL || errno == EOPNOTSUPP || errno == EPERM)) {
        impl_->unbuffered = false;
        impl_->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    }
    impl_->align = kDefaultAlign;
#elif defined(__APPLE__) && defined(F_NOCACHE)
    impl_->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (impl_->fd >= 0 && fcntl(impl_->fd, F_NOCACHE, 1) == 0) {
        impl_->unbuffered = true;
        impl_->align = 16384;   // macOS UBC bypass requires 16 KiB pages
    } else {
        impl_->unbuffered = false;
        impl_->align = kDefaultAlign;
    }
#else
    impl_->unbuffered = false;
    impl_->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    impl_->align = kDefaultAlign;
#endif
    if (impl_->fd < 0) {
        impl_->unbuffered = false;
        err = "DirectIoReader: cannot open " + path + " (errno " + std::to_string(errno) + ")";
        return false;
    }
    struct stat st{};
    if (fstat(impl_->fd, &st) != 0 || st.st_size < 0) {
        err = "DirectIoReader: cannot size " + path;
        impl_->close_handles();
        return false;
    }
#if defined(__linux__) && defined(POSIX_FADV_SEQUENTIAL)
    if (!impl_->unbuffered) {
        (void) posix_fadvise(impl_->fd, 0, 0,
                             hint == DirectAccessHint::kSequential ? POSIX_FADV_SEQUENTIAL : POSIX_FADV_RANDOM);
    }
#else
    (void) hint;
#endif
    impl_->size = (uint64_t) st.st_size;
    impl_->path = path;
    const int n = workers > 0 ? workers : kDefaultPosixWorkers;
    try {
        impl_->pool.reserve((size_t) n);
        for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { impl_->worker(); });
    } catch (const std::exception& e) {
        impl_->close_handles();
        err = std::string("DirectIoReader: cannot start worker pool: ") + e.what();
        return false;
    }
    return true;
}

#endif

DirectIoReader::DirectIoReader() : impl_(new Impl) {}

DirectIoReader::~DirectIoReader() {
    close();
#if defined(_WIN32)
    for (WinReq* r : impl_->all_reqs) delete r;
#endif
    delete impl_;
}

void DirectIoReader::close() {
    std::lock_guard<std::mutex> call_lk(impl_->call_mu);
    impl_->close_handles();
}

bool DirectIoReader::is_open() const {
#if defined(_WIN32)
    return impl_->file != INVALID_HANDLE_VALUE;
#else
    return impl_->fd >= 0;
#endif
}

bool DirectIoReader::bypasses_cache() const { return is_open() && impl_->unbuffered; }
uint64_t DirectIoReader::file_size() const { return impl_->size; }
uint32_t DirectIoReader::alignment() const { return impl_->align; }

bool DirectIoReader::read_at(uint64_t offset, uint8_t* dst, size_t length, std::string& err, DirectReadStats* stats) {
    DirectReadSpan sp{offset, (uint64_t) length, dst};
    return read_batch(&sp, 1, err, stats);
}

bool DirectIoReader::read_batch(const DirectReadSpan* spans, size_t count, std::string& err, DirectReadStats* stats) {
    std::lock_guard<std::mutex> call_lk(impl_->call_mu);
    if (stats) {
        *stats = DirectReadStats{};
        stats->unbuffered = impl_->unbuffered;
    }
    if (!is_open()) {
        err = "DirectIoReader: file is not open";
        return false;
    }
    if (count == 0) return true;
    if (!spans) {
        err = "DirectIoReader: null spans pointer";
        return false;
    }

    const uint64_t A = (uint64_t) impl_->align;
    const uint64_t kPiece = (uint64_t) kPieceBytes;
    auto& pieces = impl_->pieces;
    pieces.clear();

    bool any_bounce = false;
    uint64_t total_req = 0;

    // Validate all spans upfront and plan direct-landed interior pieces + aligned bounce edge pieces.
    for (size_t si = 0; si < count; ++si) {
        const DirectReadSpan& b = spans[si];
        if (b.length == 0) continue;
        if (!b.dst) {
            err = "DirectIoReader: null destination buffer";
            return false;
        }
        if (b.offset > impl_->size || b.length > impl_->size - b.offset) {
            err = "DirectIoReader: read past end of file";
            return false;
        }
        total_req += b.length;
        const uint64_t end = b.offset + b.length;
        const uint64_t off_mod = b.offset % A;
        const uint64_t dst_mod = reinterpret_cast<uintptr_t>(b.dst) % A;

        if (off_mod == dst_mod) {
            // Same phase modulo A: aligned interior lands directly into b.dst with zero bounce memcpy!
            const uint64_t int_lo = (b.offset + A - 1) / A * A;
            const uint64_t int_hi = end / A * A;

            if (off_mod != 0) {
                const uint64_t head_file = b.offset / A * A;
                const uint64_t head_end = std::min(end, head_file + A);
                pieces.push_back(Piece{head_file, (uint32_t) A, (uint32_t) off_mod,
                                       (uint32_t) (head_end - b.offset), b.dst, false});
                any_bounce = true;
            }
            if (int_hi > int_lo) {
                for (uint64_t at = int_lo; at < int_hi; at += kPiece) {
                    const uint64_t len = std::min(kPiece, int_hi - at);
                    uint8_t* dst = b.dst + (at - b.offset);
                    pieces.push_back(Piece{at, (uint32_t) len, 0u, (uint32_t) len, dst, true});
                }
            }
            const uint64_t covered_end =
                int_hi > int_lo ? int_hi : (off_mod != 0 ? std::min(end, (b.offset / A) * A + A) : b.offset);
            if (covered_end < end) {
                const uint64_t tail_file = covered_end / A * A;
                const uint64_t tail_skip = covered_end - tail_file;
                const uint64_t tail_len = end - covered_end;
                const uint64_t io_end = (end + A - 1) / A * A;
                pieces.push_back(Piece{tail_file, (uint32_t) (io_end - tail_file), (uint32_t) tail_skip,
                                       (uint32_t) tail_len, b.dst + (covered_end - b.offset), false});
                any_bounce = true;
            }
        } else {
            // Different phase modulo A: DMA/O_DIRECT requires aligned dst, so stream through bounce slots.
            any_bounce = true;
            for (uint64_t at = b.offset / A * A; at < end; at += kPiece) {
                const uint64_t lo = std::max(at, b.offset);
                const uint64_t hi = std::min(at + kPiece, end);
                const uint64_t stop = (hi + A - 1) / A * A;
                pieces.push_back(Piece{at, (uint32_t) (stop - at), (uint32_t) (lo - at), (uint32_t) (hi - lo),
                                       b.dst + (lo - b.offset), false});
            }
        }
    }

    if (pieces.empty()) return true;
    if (any_bounce && !impl_->ensure_bounce()) {
        err = "DirectIoReader: cannot allocate aligned bounce buffers";
        return false;
    }

    bool ok = true;
    uint64_t direct_bytes = 0, bounce_bytes = 0, fallback_bytes = 0;
    uint64_t direct_pieces = 0, bounce_pieces = 0;

    const auto by_fallback = [&](const Piece& p) {
        if (impl_->read_buffered_fallback(p.file_off + p.skip, p.dst, p.copy)) {
            fallback_bytes += p.copy;
        } else {
            ok = false;
        }
    };

    size_t next = 0;
    int in_flight = 0;
    size_t piece_of[kQueueDepth] = {};
    bool active[kQueueDepth] = {};

    const auto submit_slot = [&](int slot) {
        while (next < pieces.size()) {
            const size_t idx = next++;
            const Piece& pc = pieces[idx];
            uint8_t* target = pc.direct ? pc.dst : (impl_->bounce + (size_t) slot * impl_->bounce_slot_bytes);
            if (impl_->submit(pc.file_off, target, pc.io_len, (uint64_t) slot)) {
                piece_of[slot] = idx;
                active[slot] = true;
                ++in_flight;
                return;
            }
            by_fallback(pc);
        }
    };

    for (int slot = 0; slot < kQueueDepth && next < pieces.size(); ++slot) submit_slot(slot);

    Completion done[kQueueDepth];
    while (in_flight > 0) {
        const int n = impl_->wait_completions(done, kQueueDepth);
        if (n <= 0) {
            for (int slot = 0; slot < kQueueDepth; ++slot) {
                if (active[slot]) {
                    by_fallback(pieces[piece_of[slot]]);
                    active[slot] = false;
                }
            }
            while (next < pieces.size()) by_fallback(pieces[next++]);
            break;
        }
        for (int c = 0; c < n; ++c) {
            if (done[c].tag >= (uint64_t) kQueueDepth) continue;
            const int slot = (int) done[c].tag;
            if (!active[slot]) continue;
            const Piece& p = pieces[piece_of[slot]];
            active[slot] = false;
            --in_flight;

            if (done[c].ok && p.direct && done[c].bytes == p.io_len) {
                direct_bytes += p.copy;
                ++direct_pieces;
            } else if (done[c].ok && !p.direct && done[c].bytes >= p.skip + p.copy) {
                std::memcpy(p.dst, impl_->bounce + (size_t) slot * impl_->bounce_slot_bytes + p.skip, p.copy);
                bounce_bytes += p.copy;
                ++bounce_pieces;
            } else {
                by_fallback(p);
            }
            submit_slot(slot);
        }
    }

    if (stats) {
        stats->total_bytes = total_req;
        stats->direct_bytes = direct_bytes;
        stats->bounce_bytes = bounce_bytes;
        stats->fallback_bytes = fallback_bytes;
        stats->direct_pieces = direct_pieces;
        stats->bounce_pieces = bounce_pieces;
        stats->unbuffered = impl_->unbuffered;
    }
    if (!ok && err.empty()) err = "DirectIoReader: one or more read pieces failed";
    return ok;
}

}  // namespace strata::poly
