// src/poly/conv_disk_writer.hpp - opt-in async/sync disk spill, single-owner directory lock,
// bounded LRU quota manager, and single-read mmap loader for parked conversations.
//
// Wire format ("POLYCNV1"):
//   [8 B magic "POLYCNV1"][8 B binds][48 B ConvSavedHeader][tokens * 4 B]
//   [marks * (8 B pos + state_bytes)][row_segs * 24 B ConvRowSegDesc]
//   [sum(count) * row_bytes segment payloads][8 B SessionHasher digest]
//
// Preserves exact per-segment (first, count, keep) descriptors because Engine::save_rows(first, n, dst)
// writes layer-major within each n-row chunk across architectures (Qwen4, Qwen35, Lfm2Moe, Glm5Next,
// Flint, Gemma4, Inkling2), and Engine::load_rows(src, from, count, first, n) requires the exact count.
//
// Concurrency & safety invariants:
//  - Lock DAG: Conversations::m_ -> ConvDiskWriter::mu_ (metadata only, never held during disk I/O).
//    Separate io_mu_ serializes disk write/prune between the worker thread and write_sync().
//  - Worker thread NEVER touches Engine or Conversations; completed saves and pruned paths are drained
//    on the main thread via take_completed().
//  - macOS background worker throttles disk I/O via setiopolicy_np(IOPOL_THROTTLE) and uses F_NOCACHE
//    with 1 MiB buffered sequential writes so spills do not pollute unified memory page cache.
//  - Exclusive directory lock (<dir>/.conv-cache.lock) ensures single-process ownership and safe
//    startup cleanup of non-foreign .part files without PID-reuse races.
#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifdef far
#undef far
#endif
#ifdef near
#undef near
#endif
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/resource.h>
#endif
#endif

#include "spill.hpp"

namespace strata::poly {

inline constexpr char kConvMagic[8] = {'P', 'O', 'L', 'Y', 'C', 'N', 'V', '1'};
inline constexpr uint64_t kConvFrameBytes = sizeof(kConvMagic) + sizeof(uint64_t) + sizeof(uint64_t);
inline constexpr uint64_t kConvDefaultFreeFloorMib = 3072;   // 3 GiB floor to protect macOS APFS swap
inline constexpr uint64_t kConvDefaultDiskMib = 2048;        // 2 GiB bounded default when dir set without disk-mib
inline constexpr uint64_t kConvMaxMarks = 64;
inline constexpr uint64_t kConvMaxRowSegs = 1024;
inline constexpr size_t kConvIoBufBytes = size_t(1) << 20;   // 1 MiB sequential F_NOCACHE write buffer

struct ConvSavedHeader {
    uint64_t row_bytes = 0;
    uint64_t state_bytes = 0;
    uint64_t tokens = 0;
    uint64_t prompt = 0;
    uint64_t marks = 0;
    uint64_t row_segs = 0;
};
static_assert(sizeof(ConvSavedHeader) == 48, "ConvSavedHeader must be 48 bytes");

struct ConvRowSegDesc {
    int64_t first = 0;
    int64_t count = 0;
    int64_t keep = 0;
};
static_assert(sizeof(ConvRowSegDesc) == 24, "ConvRowSegDesc must be 24 bytes");

struct ConvKey {
    uint64_t binds = 0;
    uint64_t hash = 0;
    bool operator==(const ConvKey& o) const noexcept { return binds == o.binds && hash == o.hash; }
};

struct ConvKeyHash {
    size_t operator()(const ConvKey& k) const noexcept {
        uint64_t x = k.binds ^ (k.hash * 0x9e3779b97f4a7c15ULL + 0x9e3779b97f4a7c15ULL);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return static_cast<size_t>(x);
    }
};

template<class Hasher>
inline uint64_t conv_file_key(uint64_t binds, const int32_t* tokens, int64_t n) {
    Hasher h(0x434f4e5630303031ull);   // "CONV0001"
    h.update(&binds, sizeof(binds));
    const uint64_t count = static_cast<uint64_t>(n);
    h.update(&count, sizeof(count));
    if (n > 0) h.update(tokens, static_cast<size_t>(n) * sizeof(int32_t));
    return h.digest();
}

inline std::string conv_filename(uint64_t key) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "conv-%016llx.bin", static_cast<unsigned long long>(key));
    return buf;
}

inline bool parse_conv_hash_from_name(const std::string& fname, uint64_t& out_hash) {
    if (fname.size() != 25 || fname.compare(0, 5, "conv-") != 0 || fname.compare(21, 4, ".bin") != 0)
        return false;
    uint64_t val = 0;
    for (size_t i = 5; i < 21; ++i) {
        const char c = fname[i];
        uint64_t d = 0;
        if (c >= '0' && c <= '9') d = static_cast<uint64_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint64_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = static_cast<uint64_t>(c - 'A' + 10);
        else return false;
        val = (val << 4) | d;
    }
    out_hash = val;
    return true;
}

inline bool is_conv_bin_name(const std::string& fname) {
    uint64_t dummy = 0;
    return parse_conv_hash_from_name(fname, dummy);
}

inline bool is_conv_part_name(const std::string& fname) {
    return fname.size() > 10 && fname.rfind("conv-", 0) == 0 && fname.compare(fname.size() - 5, 5, ".part") == 0;
}

inline bool conv_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0 && b > (std::numeric_limits<uint64_t>::max)() / a) return false;
    out = a * b;
    return true;
}

inline bool conv_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > (std::numeric_limits<uint64_t>::max)() - a) return false;
    out = a + b;
    return true;
}

inline bool conv_part_has_foreign_binds(const std::filesystem::path& path, uint64_t our_binds) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return true;   // unreadable: conservative, do not delete
    char magic[sizeof(kConvMagic)];
    uint64_t bound = 0;
    in.read(magic, sizeof(magic));
    if (static_cast<size_t>(in.gcount()) != sizeof(magic)) return false;
    if (std::memcmp(magic, kConvMagic, sizeof(magic)) != 0) return false;
    in.read(reinterpret_cast<char*>(&bound), sizeof(bound));
    if (static_cast<size_t>(in.gcount()) != sizeof(bound)) return false;
    return bound != our_binds;
}

/// Exclusive non-blocking process lock on `<dir>/.conv-cache.lock` (mode 0600 inside 0700 dir).
/// Held for the lifetime of the process so two servers never share or corrupt one cache directory.
class ConvDirLock {
public:
    ConvDirLock() = default;
    ~ConvDirLock() { release(); }
    ConvDirLock(const ConvDirLock&) = delete;
    ConvDirLock& operator=(const ConvDirLock&) = delete;
    ConvDirLock(ConvDirLock&& o) noexcept { *this = std::move(o); }
    ConvDirLock& operator=(ConvDirLock&& o) noexcept {
        if (this != &o) {
            release();
#ifdef _WIN32
            handle_ = o.handle_;
            o.handle_ = INVALID_HANDLE_VALUE;
#else
            fd_ = o.fd_;
            o.fd_ = -1;
#endif
        }
        return *this;
    }

    bool acquire(const std::filesystem::path& dir, bool* already_locked = nullptr, std::string* err = nullptr) {
        release();
        if (already_locked) *already_locked = false;
        if (err) err->clear();
        namespace fs = std::filesystem;
        std::error_code ec;
        if (!fs::exists(dir, ec)) {
            fs::create_directories(dir, ec);
            if (ec) {
                if (err) *err = ec.message();
                return false;
            }
        }
        if (!fs::is_directory(dir, ec)) {
            if (err) *err = "not a directory";
            return false;
        }
        fs::permissions(dir, fs::perms::owner_all, ec);
        const fs::path lock_path = dir / ".conv-cache.lock";
#ifdef _WIN32
        const std::wstring wpath = lock_path.wstring();
        HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE, 0 /* exclusive */, nullptr, OPEN_ALWAYS,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            const DWORD gle = GetLastError();
            if (already_locked && (gle == ERROR_SHARING_VIOLATION || gle == ERROR_LOCK_VIOLATION))
                *already_locked = true;
            if (err) *err = "CreateFileW lock failed (" + std::to_string(static_cast<unsigned long>(gle)) + ")";
            return false;
        }
        fs::permissions(lock_path, fs::perms::owner_read | fs::perms::owner_write, ec);
        handle_ = h;
        return true;
#else
        const int fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (fd < 0) {
            if (err) *err = std::strerror(errno);
            return false;
        }
        (void) ::fchmod(fd, 0600);
        if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
            const int e = errno;
            ::close(fd);
            if (already_locked && (e == EWOULDBLOCK || e == EAGAIN)) *already_locked = true;
            if (err) *err = std::strerror(e);
            return false;
        }
        fd_ = fd;
        return true;
#endif
    }

    void release() noexcept {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

    bool held() const noexcept {
#ifdef _WIN32
        return handle_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }

private:
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

/// Remove all stale `conv-*.part` files belonging to `our_binds` (or unreadable header < 16 B)
/// after acquiring `ConvDirLock`. Never touches foreign-binds `.part` files or unrelated files.
inline size_t cleanup_stale_conv_parts(const std::filesystem::path& dir, uint64_t our_binds) {
    namespace fs = std::filesystem;
    std::error_code ec;
    size_t removed = 0;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code eec;
        if (!it->is_regular_file(eec) || eec) continue;
        const fs::path p = it->path();
        const auto u8 = p.filename().u8string();
        const std::string fname(reinterpret_cast<const char*>(u8.data()), u8.size());
        if (!is_conv_part_name(fname)) continue;
        if (conv_part_has_foreign_binds(p, our_binds)) continue;
        if (fs::remove(p, eec) && !eec) ++removed;
    }
    return removed;
}

struct ConvFileInspect {
    uint64_t binds = 0;
    ConvSavedHeader head{};
    std::vector<int32_t> tokens;
    std::vector<int64_t> mark_positions;
    uint64_t file_size = 0;
    bool foreign_binds = false;
    bool valid = false;
};

/// Fast startup index scan: reads header, tokens, O(marks) seeks for checkpoint positions, and row-segment
/// descriptors (~0.1 ms/file, zero megabytes of state or KV rows read).
inline bool inspect_conv_file(const std::filesystem::path& path, uint64_t want_binds, size_t row_bytes,
                              size_t state_bytes, int64_t max_context, int n_vocab, bool read_tokens,
                              ConvFileInspect& out) {
    namespace fs = std::filesystem;
    out = ConvFileInspect{};
    std::error_code ec;
    out.file_size = fs::file_size(path, ec);
    if (ec || out.file_size < kConvFrameBytes + sizeof(ConvSavedHeader)) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return false;
    char magic[sizeof(kConvMagic)];
    in.read(magic, sizeof(magic));
    if (static_cast<size_t>(in.gcount()) != sizeof(magic) || std::memcmp(magic, kConvMagic, sizeof(magic)) != 0)
        return false;
    in.read(reinterpret_cast<char*>(&out.binds), sizeof(out.binds));
    if (static_cast<size_t>(in.gcount()) != sizeof(out.binds)) return false;
    if (out.binds != want_binds) {
        out.foreign_binds = true;
        return false;
    }
    in.read(reinterpret_cast<char*>(&out.head), sizeof(out.head));
    if (static_cast<size_t>(in.gcount()) != sizeof(out.head)) return false;

    const auto& h = out.head;
    if (h.row_bytes != row_bytes || h.state_bytes != state_bytes || h.tokens == 0 ||
        h.tokens > static_cast<uint64_t>(max_context) || h.prompt > h.tokens || h.marks == 0 ||
        h.marks > kConvMaxMarks || h.row_segs > kConvMaxRowSegs)
        return false;
    if (row_bytes > 0 && h.row_segs == 0) return false;

    uint64_t tok_bytes = 0, mark_rec = 0, marks_bytes = 0, desc_bytes = 0, prefix_end = 0;
    if (!conv_mul_u64(h.tokens, 4, tok_bytes) || !conv_add_u64(8, h.state_bytes, mark_rec) ||
        !conv_mul_u64(h.marks, mark_rec, marks_bytes) ||
        !conv_mul_u64(h.row_segs, sizeof(ConvRowSegDesc), desc_bytes))
        return false;
    prefix_end = kConvFrameBytes + sizeof(ConvSavedHeader);
    if (!conv_add_u64(prefix_end, tok_bytes, prefix_end) || !conv_add_u64(prefix_end, marks_bytes, prefix_end) ||
        !conv_add_u64(prefix_end, desc_bytes, prefix_end) || out.file_size < prefix_end)
        return false;

    if (read_tokens) {
        try {
            out.tokens.resize(static_cast<size_t>(h.tokens));
        } catch (const std::bad_alloc&) {
            return false;
        }
        in.read(reinterpret_cast<char*>(out.tokens.data()), static_cast<std::streamsize>(tok_bytes));
        if (static_cast<uint64_t>(in.gcount()) != tok_bytes) return false;
        for (int32_t t : out.tokens) {
            if (t < 0 || (n_vocab > 0 && t >= n_vocab)) return false;
        }
    } else {
        in.seekg(static_cast<std::streamoff>(tok_bytes), std::ios::cur);
        if (!in.good()) return false;
    }

    out.mark_positions.reserve(static_cast<size_t>(h.marks));
    int64_t prev_pos = 0;
    for (uint64_t k = 0; k < h.marks; ++k) {
        int64_t pos = 0;
        in.read(reinterpret_cast<char*>(&pos), sizeof(pos));
        if (static_cast<size_t>(in.gcount()) != sizeof(pos)) return false;
        if (pos <= prev_pos || pos > static_cast<int64_t>(h.tokens) ||
            ((pos == static_cast<int64_t>(h.tokens)) != (k + 1 == h.marks)))
            return false;
        out.mark_positions.push_back(pos);
        prev_pos = pos;
        if (h.state_bytes > 0) {
            in.seekg(static_cast<std::streamoff>(h.state_bytes), std::ios::cur);
            if (!in.good()) return false;
        }
    }

    int64_t covered = 0;
    uint64_t total_row_count = 0;
    for (uint64_t s = 0; s < h.row_segs; ++s) {
        ConvRowSegDesc d{};
        in.read(reinterpret_cast<char*>(&d), sizeof(d));
        if (static_cast<size_t>(in.gcount()) != sizeof(d)) return false;
        if (d.first != covered || d.keep <= 0 || d.count < d.keep ||
            d.first + d.keep > static_cast<int64_t>(h.tokens))
            return false;
        covered += d.keep;
        if (!conv_add_u64(total_row_count, static_cast<uint64_t>(d.count), total_row_count)) return false;
    }
    if (row_bytes > 0 && covered != static_cast<int64_t>(h.tokens)) return false;
    uint64_t rows_payload = 0, expect_total = 0;
    if (!conv_mul_u64(total_row_count, h.row_bytes, rows_payload) ||
        !conv_add_u64(prefix_end, rows_payload, expect_total))
        return false;
    if (out.file_size != expect_total) return false;
    out.valid = true;
    return true;
}

/// RAII read-only memory mapping for single-read verification + direct load_rows().
class MappedConvFile {
public:
    MappedConvFile() = default;
    ~MappedConvFile() { close(); }
    MappedConvFile(const MappedConvFile&) = delete;
    MappedConvFile& operator=(const MappedConvFile&) = delete;

    bool open(const std::filesystem::path& path, std::string* err = nullptr) {
        close();
        if (err) err->clear();
#ifdef _WIN32
        const std::wstring wpath = path.wstring();
        HANDLE fh = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (fh == INVALID_HANDLE_VALUE) {
            if (err) *err = "cannot open file";
            return false;
        }
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(fh, &sz) || sz.QuadPart <= 0) {
            CloseHandle(fh);
            if (err) *err = "empty or unreadable file";
            return false;
        }
        HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mh) {
            CloseHandle(fh);
            if (err) *err = "CreateFileMappingW failed";
            return false;
        }
        void* p = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
        if (!p) {
            CloseHandle(mh);
            CloseHandle(fh);
            if (err) *err = "MapViewOfFile failed";
            return false;
        }
        file_ = fh;
        mapping_ = mh;
        data_ = static_cast<const uint8_t*>(p);
        size_ = static_cast<uint64_t>(sz.QuadPart);
        return true;
#else
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            if (err) *err = std::strerror(errno);
            return false;
        }
#ifdef F_NOCACHE
        (void) ::fcntl(fd, F_NOCACHE, 1);
#endif
        struct stat st {};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            ::close(fd);
            if (err) *err = "empty or non-regular file";
            return false;
        }
        const size_t sz = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            const int e = errno;
            ::close(fd);
            if (err) *err = std::strerror(e);
            return false;
        }
#ifdef MADV_SEQUENTIAL
        (void) ::madvise(p, sz, MADV_SEQUENTIAL);
#endif
#if defined(__linux__) && defined(MADV_NOHUGEPAGE)
        (void) ::madvise(p, sz, MADV_NOHUGEPAGE);
#endif
        fd_ = fd;
        data_ = static_cast<const uint8_t*>(p);
        size_ = static_cast<uint64_t>(sz);
        return true;
#endif
    }

    void close() noexcept {
#ifdef _WIN32
        if (data_) {
            UnmapViewOfFile(data_);
            data_ = nullptr;
        }
        if (mapping_) {
            CloseHandle(mapping_);
            mapping_ = nullptr;
        }
        if (file_ != INVALID_HANDLE_VALUE) {
            CloseHandle(file_);
            file_ = INVALID_HANDLE_VALUE;
        }
#else
        if (data_) {
#ifdef MADV_DONTNEED
            (void) ::madvise(const_cast<uint8_t*>(data_), static_cast<size_t>(size_), MADV_DONTNEED);
#endif
            ::munmap(const_cast<uint8_t*>(data_), static_cast<size_t>(size_));
            data_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        size_ = 0;
    }

    const uint8_t* data() const noexcept { return data_; }
    uint64_t size() const noexcept { return size_; }

private:
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_ = nullptr;
#else
    int fd_ = -1;
#endif
    const uint8_t* data_ = nullptr;
    uint64_t size_ = 0;
};

struct ConvMarkView {
    int64_t pos = 0;
    const uint8_t* data = nullptr;
    size_t bytes = 0;
};

struct ConvRowSegView {
    int64_t first = 0;
    int64_t count = 0;
    int64_t keep = 0;
    const uint8_t* data = nullptr;
    size_t bytes = 0;
};

enum class DiskConvLoad {
    ok,
    corrupt,   ///< missing, invalid header/binds/checksum; Engine/cur_ untouched -> drop lazy entry & fall back
    memory,    ///< temporary OOM allocating marks; Engine/cur_ untouched -> keep entry on disk & skip
    cut,       ///< failure during Pass 2 after Engine reset; Engine/cur_ already reset -> drop entry & return 0
};

/// Single-read mmap verify + commit: validates magic, binds, header, tokens, marks, segment bounds, and
/// full trailing Hasher digest over the read-only mapping BEFORE calling commit_fn(). Unlinks corrupt
/// files only when magic & binds match our process (never unlinks foreign-model files).
template<class Hasher, class CommitFn>
inline DiskConvLoad load_conv_file_mmap(const std::filesystem::path& path, uint64_t want_binds, size_t row_bytes,
                                        size_t state_bytes, int64_t max_context,
                                        const std::vector<int32_t>& expected_seq, int64_t need, CommitFn&& commit_fn,
                                        FILE* log = nullptr) {
    namespace fs = std::filesystem;
    MappedConvFile map;
    std::string open_err;
    if (!map.open(path, &open_err)) {
        if (log) {
            std::fprintf(log, "strata-poly: conversation disk cache: skipped restore (%s): %s\n",
                         path.string().c_str(), open_err.c_str());
        }
        return DiskConvLoad::corrupt;
    }

    const uint8_t* const base = map.data();
    const uint64_t total = map.size();
    bool own_file = false;
    auto fail_corrupt = [&](const char* why) {
        map.close();
        if (own_file) {
            std::error_code ec;
            fs::remove(path, ec);
        }
        if (log) {
            std::fprintf(log, "strata-poly: conversation disk cache: skipped restore (%s): %s%s\n",
                         path.string().c_str(), why, own_file ? " (unlinked)" : "");
        }
        return DiskConvLoad::corrupt;
    };

    if (total < kConvFrameBytes + sizeof(ConvSavedHeader)) return fail_corrupt("truncated header");
    if (std::memcmp(base, kConvMagic, sizeof(kConvMagic)) != 0) return fail_corrupt("bad magic");
    uint64_t bound = 0;
    std::memcpy(&bound, base + sizeof(kConvMagic), sizeof(bound));
    if (bound != want_binds) return fail_corrupt("model/version mismatch");
    own_file = true;

    ConvSavedHeader h{};
    std::memcpy(&h, base + sizeof(kConvMagic) + sizeof(bound), sizeof(h));
    if (h.row_bytes != row_bytes || h.state_bytes != state_bytes || h.tokens == 0 ||
        h.tokens != expected_seq.size() || h.tokens > static_cast<uint64_t>(max_context) ||
        h.prompt > h.tokens || h.marks == 0 || h.marks > kConvMaxMarks || h.row_segs > kConvMaxRowSegs)
        return fail_corrupt("incompatible header");
    if (row_bytes > 0 && h.row_segs == 0) return fail_corrupt("missing row segments");
    if (need < 1 || need > static_cast<int64_t>(h.tokens)) return fail_corrupt("invalid target position");

    uint64_t off = sizeof(kConvMagic) + sizeof(bound) + sizeof(h);
    uint64_t tok_bytes = 0, mark_rec = 0, marks_bytes = 0, desc_bytes = 0;
    if (!conv_mul_u64(h.tokens, 4, tok_bytes) || !conv_add_u64(8, h.state_bytes, mark_rec) ||
        !conv_mul_u64(h.marks, mark_rec, marks_bytes) ||
        !conv_mul_u64(h.row_segs, sizeof(ConvRowSegDesc), desc_bytes))
        return fail_corrupt("header size overflow");
    uint64_t min_end = off;
    if (!conv_add_u64(min_end, tok_bytes, min_end) || !conv_add_u64(min_end, marks_bytes, min_end) ||
        !conv_add_u64(min_end, desc_bytes, min_end) || !conv_add_u64(min_end, 8, min_end) || total < min_end)
        return fail_corrupt("truncated payload");

    if (std::memcmp(base + off, expected_seq.data(), static_cast<size_t>(tok_bytes)) != 0)
        return fail_corrupt("token mismatch");
    off += tok_bytes;

    std::vector<ConvMarkView> marks;
    marks.reserve(static_cast<size_t>(h.marks));
    int64_t prev_pos = 0;
    bool found_need = false;
    for (uint64_t k = 0; k < h.marks; ++k) {
        int64_t pos = 0;
        std::memcpy(&pos, base + off, sizeof(pos));
        off += sizeof(pos);
        if (pos <= prev_pos || pos > static_cast<int64_t>(h.tokens) ||
            ((pos == static_cast<int64_t>(h.tokens)) != (k + 1 == h.marks)))
            return fail_corrupt("invalid mark position");
        marks.push_back({pos, base + off, static_cast<size_t>(h.state_bytes)});
        if (pos == need) found_need = true;
        prev_pos = pos;
        off += h.state_bytes;
    }
    if (!found_need) return fail_corrupt("requested checkpoint missing");

    std::vector<ConvRowSegDesc> descs(static_cast<size_t>(h.row_segs));
    int64_t covered = 0;
    uint64_t total_row_count = 0;
    for (uint64_t s = 0; s < h.row_segs; ++s) {
        std::memcpy(&descs[static_cast<size_t>(s)], base + off, sizeof(ConvRowSegDesc));
        off += sizeof(ConvRowSegDesc);
        const auto& d = descs[static_cast<size_t>(s)];
        if (d.first != covered || d.keep <= 0 || d.count < d.keep ||
            d.first + d.keep > static_cast<int64_t>(h.tokens))
            return fail_corrupt("invalid row segment descriptor");
        covered += d.keep;
        if (!conv_add_u64(total_row_count, static_cast<uint64_t>(d.count), total_row_count))
            return fail_corrupt("row count overflow");
    }
    if (row_bytes > 0 && covered != static_cast<int64_t>(h.tokens)) return fail_corrupt("incomplete row coverage");
    uint64_t rows_payload = 0, expect_total = 0;
    if (!conv_mul_u64(total_row_count, h.row_bytes, rows_payload) || !conv_add_u64(off, rows_payload, expect_total) ||
        !conv_add_u64(expect_total, 8, expect_total) || total != expect_total)
        return fail_corrupt("file size mismatch");

    // Full integrity hash verification over the read-only mapping BEFORE touching Engine or cur_.
    Hasher hash;
    const uint64_t hashed_len = total - 8;
    for (uint64_t at = 0; at < hashed_len; at += kConvIoBufBytes) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(kConvIoBufBytes, hashed_len - at));
        hash.update(base + at, chunk);
    }
    uint64_t want = 0;
    std::memcpy(&want, base + hashed_len, sizeof(want));
    if (want != hash.digest()) return fail_corrupt("checksum mismatch");

    std::vector<ConvRowSegView> segs;
    segs.reserve(descs.size());
    for (const auto& d : descs) {
        const size_t seg_bytes = static_cast<size_t>(d.count) * row_bytes;
        segs.push_back({d.first, d.count, d.keep, base + off, seg_bytes});
        off += seg_bytes;
    }

    // Pass 2: commit marks and load row segments straight from the verified mapping.
    const DiskConvLoad res = commit_fn(h, marks, segs);
    map.close();
    if (res == DiskConvLoad::ok) {
        std::error_code ec;
        fs::last_write_time(path, fs::file_time_type::clock::now(), ec);
    }
    return res;
}

/// Immutable payload snapshot for async/sync conversation disk spill.
/// Capture retains immutable blobs. The thread streaming the payload pins one slice at a time.
struct ConvDiskPayload {
    ConvSavedHeader head{};
    uint64_t body_bytes = 0;
    size_t heap_bytes = 0;   ///< exclusive heap bytes at capture, excluding shared and file-backed blobs
    std::vector<int32_t> tokens;
    struct MarkSlice {
        int64_t pos = 0;
        std::shared_ptr<const Spill> blob;
    };
    struct RowSegSlice {
        ConvRowSegDesc desc{};
        std::shared_ptr<const Spill> blob;
        size_t byte_len = 0;
    };
    std::vector<MarkSlice> marks;
    std::vector<RowSegSlice> row_segs;

    bool valid() const noexcept {
        if (body_bytes == 0 || head.tokens == 0 || marks.empty() || marks.size() != head.marks ||
            row_segs.size() != head.row_segs || tokens.size() != head.tokens)
            return false;
        const size_t state_b = static_cast<size_t>(head.state_bytes);
        for (const auto& m : marks) {
            if (!m.blob || m.blob->bytes() < state_b) return false;
        }
        for (const auto& rs : row_segs) {
            if (rs.byte_len > 0 && (!rs.blob || rs.blob->bytes() < rs.byte_len)) return false;
        }
        return true;
    }
    void release_buffers() noexcept {
        marks.clear();
        row_segs.clear();
    }
};

template<class Hasher>
class ConvDiskWriterT {
public:
    enum class EnqueueResult {
        queued,
        dedup_inflight,
        dedup_saved,
        queue_full,
        too_large,
        disabled,
        stopping,
        invalid,
    };

    struct Job {
        ConvKey key{};
        std::filesystem::path dir;
        std::string fname;
        std::filesystem::path final_path;
        std::string final_utf8;
        size_t pinned_bytes = 0;
        size_t heap_bytes = 0;
        std::vector<std::filesystem::path> protected_paths;
        ConvDiskPayload payload;
        std::function<void()> before_write_hook;   ///< test hook executed inside worker before writing
    };

    struct CompletedEvent {
        ConvKey key{};
        std::string path_utf8;
        bool ok = false;
        std::vector<std::string> pruned_fnames;
    };

    struct SyncResult {
        bool ok = false;
        bool dedup_inflight = false;
        bool dedup_saved = false;
        double ms = 0.0;
        std::string path_utf8;
        std::vector<std::string> pruned_fnames;
    };

    struct Stats {
        uint64_t queued = 0;
        uint64_t written_async = 0;
        uint64_t written_sync = 0;
        uint64_t dedup_inflight = 0;
        uint64_t dedup_saved = 0;
        uint64_t dropped_full = 0;
        uint64_t dropped_too_large = 0;
        uint64_t skipped_space = 0;
        uint64_t errors = 0;
    };

    /// RAII guard protecting a path being restored (Pass 1 + Pass 2) from LRU pruning.
    class ScopedRestoreProtect {
    public:
        ScopedRestoreProtect() = default;
        ScopedRestoreProtect(ConvDiskWriterT* w, std::filesystem::path p) : w_(w), path_(std::move(p)) {
            if (w_ && !path_.empty()) w_->add_active_restore(path_);
        }
        ~ScopedRestoreProtect() { reset(); }
        ScopedRestoreProtect(ScopedRestoreProtect&& o) noexcept : w_(o.w_), path_(std::move(o.path_)) {
            o.w_ = nullptr;
        }
        ScopedRestoreProtect& operator=(ScopedRestoreProtect&& o) noexcept {
            if (this != &o) {
                reset();
                w_ = o.w_;
                path_ = std::move(o.path_);
                o.w_ = nullptr;
            }
            return *this;
        }
        ScopedRestoreProtect(const ScopedRestoreProtect&) = delete;
        ScopedRestoreProtect& operator=(const ScopedRestoreProtect&) = delete;
        void reset() noexcept {
            if (w_ && !path_.empty()) w_->remove_active_restore(path_);
            w_ = nullptr;
            path_.clear();
        }

    private:
        ConvDiskWriterT* w_ = nullptr;
        std::filesystem::path path_;
    };

    explicit ConvDiskWriterT(size_t max_pending = 2, FILE* log = stderr)
        : max_pending_(std::max<size_t>(max_pending, 1)), log_(log) {}

    ~ConvDiskWriterT() { stop_and_join(); }

    ConvDiskWriterT(const ConvDiskWriterT&) = delete;
    ConvDiskWriterT& operator=(const ConvDiskWriterT&) = delete;

    void configure(uint64_t disk_budget_bytes, uint64_t free_floor_bytes = (kConvDefaultFreeFloorMib << 20)) {
        std::lock_guard<std::mutex> lk(mu_);
        disk_budget_bytes_ = disk_budget_bytes;
        free_floor_bytes_ = free_floor_bytes;
    }

    uint64_t disk_budget_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return disk_budget_bytes_;
    }

    uint64_t free_floor_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return free_floor_bytes_;
    }

    size_t pending_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pending_bytes_;
    }

    size_t pending_heap_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pending_heap_bytes_;
    }

    void mark_existing(uint64_t binds, uint64_t hash) {
        std::lock_guard<std::mutex> lk(mu_);
        saved_keys_.insert({binds, hash});
    }

    void forget_saved(uint64_t binds, uint64_t hash) {
        std::lock_guard<std::mutex> lk(mu_);
        saved_keys_.erase({binds, hash});
    }

    ScopedRestoreProtect protect_restore(const std::filesystem::path& path) {
        return ScopedRestoreProtect(this, path);
    }

    EnqueueResult precheck(uint64_t binds, uint64_t hash, uint64_t total_bytes,
                           const std::filesystem::path& final_path) {
        const ConvKey k{binds, hash};
        bool was_saved = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) return EnqueueResult::stopping;
            if (disk_budget_bytes_ == 0) return EnqueueResult::disabled;
            if (total_bytes > disk_budget_bytes_) {
                ++stats_.dropped_too_large;
                return EnqueueResult::too_large;
            }
            if (in_flight_keys_.count(k)) {
                ++stats_.dedup_inflight;
                return EnqueueResult::dedup_inflight;
            }
            was_saved = saved_keys_.count(k) > 0;
            if (!was_saved && queue_.size() >= max_pending_) {
                ++stats_.dropped_full;
                return EnqueueResult::queue_full;
            }
        }
        if (was_saved) {
            std::error_code ec;
            if (std::filesystem::exists(final_path, ec) && !ec) {
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.dedup_saved;
                return EnqueueResult::dedup_saved;
            }
            std::lock_guard<std::mutex> lk(mu_);
            saved_keys_.erase(k);
            if (queue_.size() >= max_pending_) {
                ++stats_.dropped_full;
                return EnqueueResult::queue_full;
            }
        }
        return EnqueueResult::queued;
    }

    EnqueueResult enqueue(Job&& job) {
        if (!job.payload.valid() || job.fname.empty() || job.final_path.empty()) return EnqueueResult::invalid;
        const uint64_t total = kConvFrameBytes + job.payload.body_bytes;
        bool was_saved = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) return EnqueueResult::stopping;
            if (disk_budget_bytes_ == 0) return EnqueueResult::disabled;
            if (total > disk_budget_bytes_) {
                ++stats_.dropped_too_large;
                return EnqueueResult::too_large;
            }
            if (in_flight_keys_.count(job.key)) {
                ++stats_.dedup_inflight;
                return EnqueueResult::dedup_inflight;
            }
            was_saved = saved_keys_.count(job.key) > 0;
        }
        if (was_saved) {
            std::error_code ec;
            if (std::filesystem::exists(job.final_path, ec) && !ec) {
                std::filesystem::last_write_time(job.final_path, std::filesystem::file_time_type::clock::now(), ec);
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.dedup_saved;
                return EnqueueResult::dedup_saved;
            }
            std::lock_guard<std::mutex> lk(mu_);
            saved_keys_.erase(job.key);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) return EnqueueResult::stopping;
            if (disk_budget_bytes_ == 0) return EnqueueResult::disabled;
            if (in_flight_keys_.count(job.key)) {
                ++stats_.dedup_inflight;
                return EnqueueResult::dedup_inflight;
            }
            if (queue_.size() >= max_pending_) {
                ++stats_.dropped_full;
                if (log_) {
                    std::fprintf(log_,
                                 "strata-poly: conversation disk cache: skipped async spill (%s): queue full (%zu/%zu)\n",
                                 job.fname.c_str(), queue_.size(), max_pending_);
                }
                return EnqueueResult::queue_full;
            }
            if (!started_) {
                started_ = true;
                worker_ = std::thread([this] { worker_loop(); });
            }
            in_flight_keys_.insert(job.key);
            pending_bytes_ += job.pinned_bytes;
            pending_heap_bytes_ += job.heap_bytes;
            queue_.push_back(std::move(job));
            ++stats_.queued;
        }
        cv_.notify_one();
        return EnqueueResult::queued;
    }

    /// Synchronous spill directly from caller-provided `stream_body(put)` callback (used for heap-backed
    /// victims under RAM pressure or discarding park() fallback). When `try_lock_io` is true, skips cleanly
    /// if the background writer is already active on disk (never stalls decode waiting for another spill).
    template<class StreamBodyFn>
    SyncResult write_sync(ConvKey key, const std::filesystem::path& dir, const std::string& fname,
                          const std::filesystem::path& final_path, const std::string& final_utf8,
                          uint64_t body_bytes, const std::vector<std::filesystem::path>& protected_paths,
                          bool try_lock_io, StreamBodyFn&& stream_body) {
        using Clock = std::chrono::steady_clock;
        SyncResult res;
        res.path_utf8 = final_utf8;
        const uint64_t total = kConvFrameBytes + body_bytes;
        uint64_t budget = 0, floor_b = 0;
        bool was_saved = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_ || disk_budget_bytes_ == 0) return res;
            budget = disk_budget_bytes_;
            floor_b = free_floor_bytes_;
            if (total > budget) {
                ++stats_.dropped_too_large;
                return res;
            }
            if (in_flight_keys_.count(key)) {
                ++stats_.dedup_inflight;
                res.dedup_inflight = true;
                return res;
            }
            was_saved = saved_keys_.count(key) > 0;
        }
        if (was_saved) {
            std::error_code ec;
            if (std::filesystem::exists(final_path, ec) && !ec) {
                std::filesystem::last_write_time(final_path, std::filesystem::file_time_type::clock::now(), ec);
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.dedup_saved;
                res.dedup_saved = true;
                res.ok = true;
                return res;
            }
            std::lock_guard<std::mutex> lk(mu_);
            saved_keys_.erase(key);
        }

        std::unique_lock<std::mutex> io_lk(io_mu_, std::defer_lock);
        if (try_lock_io) {
            if (!io_lk.try_lock()) return res;
        } else {
            io_lk.lock();
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_ || disk_budget_bytes_ == 0) return res;
            if (in_flight_keys_.count(key)) {
                ++stats_.dedup_inflight;
                res.dedup_inflight = true;
                return res;
            }
            in_flight_keys_.insert(key);
        }

        const Clock::time_point t0 = Clock::now();
        bool ok = false;
        std::vector<std::string> pruned;
        try {
            ok = write_file_under_io_lock(key, dir, fname, final_path, body_bytes, budget, floor_b, protected_paths,
                                          stream_body, pruned, /*is_sync=*/true);
        } catch (...) {
            ok = false;
        }
        res.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        res.ok = ok;
        res.pruned_fnames = std::move(pruned);
        {
            std::lock_guard<std::mutex> lk(mu_);
            in_flight_keys_.erase(key);
            if (ok) {
                saved_keys_.insert(key);
                ++stats_.written_sync;
            } else {
                ++stats_.errors;
            }
            for (const std::string& pf : res.pruned_fnames) {
                uint64_t ph = 0;
                if (parse_conv_hash_from_name(pf, ph)) saved_keys_.erase({key.binds, ph});
            }
        }
        drain_cv_.notify_all();
        return res;
    }

    void wait_for_key(ConvKey k) {
        std::unique_lock<std::mutex> lk(mu_);
        drain_cv_.wait(lk, [&] { return !in_flight_keys_.count(k) || (stopping_ && queue_.empty() && active_ == 0); });
    }

    void flush() {
        std::unique_lock<std::mutex> lk(mu_);
        drain_cv_.wait(lk, [&] { return queue_.empty() && active_ == 0; });
    }

    bool flush_for(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lk(mu_);
        if (timeout.count() <= 0) return queue_.empty() && active_ == 0;
        return drain_cv_.wait_for(lk, timeout, [&] { return queue_.empty() && active_ == 0; });
    }

    void stop_and_join() {
        std::thread t;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_ && !worker_.joinable()) return;
            stopping_ = true;
            if (worker_.joinable()) t = std::move(worker_);
        }
        cv_.notify_all();
        if (t.joinable()) t.join();
    }

    std::vector<CompletedEvent> take_completed() {
        std::vector<CompletedEvent> out;
        std::lock_guard<std::mutex> lk(mu_);
        out.swap(completed_);
        return out;
    }

    Stats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

    /// Prune own-`binds` `conv-*.bin` files under `io_mu_` until `existing_bytes + reserve_bytes <= budget_bytes`.
    std::vector<std::string> prune_dir_to_budget(const std::filesystem::path& dir, uint64_t binds,
                                                 uint64_t budget_bytes, uint64_t reserve_bytes,
                                                 const std::vector<std::filesystem::path>& extra_protected) {
        std::lock_guard<std::mutex> io_lk(io_mu_);
        return prune_under_io_lock(dir, binds, budget_bytes, reserve_bytes, extra_protected);
    }

private:
    void add_active_restore(const std::filesystem::path& p) {
        std::lock_guard<std::mutex> lk(mu_);
        active_restore_paths_.push_back(p);
    }
    void remove_active_restore(const std::filesystem::path& p) {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = active_restore_paths_.begin(); it != active_restore_paths_.end(); ++it) {
            if (*it == p) {
                active_restore_paths_.erase(it);
                return;
            }
        }
    }

    std::vector<std::string> prune_under_io_lock(const std::filesystem::path& dir, uint64_t binds,
                                                 uint64_t budget_bytes, uint64_t reserve_bytes,
                                                 const std::vector<std::filesystem::path>& extra_protected) {
        namespace fs = std::filesystem;
        std::vector<std::string> removed;
        std::error_code ec;
        struct DiskEntry {
            fs::file_time_type mtime;
            uint64_t size = 0;
            fs::path path;
        };
        std::vector<DiskEntry> matching;
        uint64_t total_existing = 0;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code eec;
            if (!it->is_regular_file(eec) || eec) continue;
            const fs::path p = it->path();
            const auto u8 = p.filename().u8string();
            const std::string fname(reinterpret_cast<const char*>(u8.data()), u8.size());
            if (!is_conv_bin_name(fname)) continue;
            std::ifstream in(p, std::ios::binary);
            if (!in.is_open()) continue;
            char magic[sizeof(kConvMagic)];
            uint64_t bound = 0;
            in.read(magic, sizeof(magic));
            if (static_cast<size_t>(in.gcount()) != sizeof(magic) ||
                std::memcmp(magic, kConvMagic, sizeof(magic)) != 0)
                continue;
            in.read(reinterpret_cast<char*>(&bound), sizeof(bound));
            if (static_cast<size_t>(in.gcount()) != sizeof(bound) || bound != binds) continue;
            const uint64_t sz = it->file_size(eec);
            if (eec) continue;
            const fs::file_time_type mt = it->last_write_time(eec);
            if (eec) continue;
            matching.push_back({mt, sz, p});
            total_existing += sz;
        }
        if (total_existing + reserve_bytes <= budget_bytes) return removed;

        std::vector<fs::path> prot = extra_protected;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const Job& qj : queue_) prot.push_back(qj.final_path);
            for (const fs::path& ap : active_restore_paths_) prot.push_back(ap);
        }
        const auto is_protected = [&](const fs::path& cand) {
            for (const fs::path& p : prot) {
                if (p.empty()) continue;
                if (cand == p) return true;
                std::error_code eq_ec;
                if (fs::equivalent(cand, p, eq_ec) && !eq_ec) return true;
            }
            return false;
        };

        std::sort(matching.begin(), matching.end(), [](const DiskEntry& a, const DiskEntry& b) {
            if (a.mtime != b.mtime) return a.mtime < b.mtime;
            return a.path < b.path;
        });

        for (const DiskEntry& item : matching) {
            if (total_existing + reserve_bytes <= budget_bytes) break;
            if (is_protected(item.path)) continue;
            std::error_code rm_ec;
            // Tolerate deletion failure (e.g. Windows mapped file sharing violation) and retry on next prune.
            if (fs::remove(item.path, rm_ec) && !rm_ec) {
                const auto u8 = item.path.filename().u8string();
                removed.emplace_back(reinterpret_cast<const char*>(u8.data()), u8.size());
                total_existing = total_existing > item.size ? (total_existing - item.size) : 0;
            }
        }
        return removed;
    }

    template<class StreamBodyFn>
    bool write_file_under_io_lock(ConvKey key, const std::filesystem::path& dir, const std::string& fname,
                                  const std::filesystem::path& final_path, uint64_t body_bytes, uint64_t budget_bytes,
                                  uint64_t free_floor_bytes, const std::vector<std::filesystem::path>& protected_paths,
                                  StreamBodyFn&& stream_body, std::vector<std::string>& pruned_out, bool is_sync) {
        namespace fs = std::filesystem;
        using Clock = std::chrono::steady_clock;
        const Clock::time_point t0 = Clock::now();
        const uint64_t total = kConvFrameBytes + body_bytes;
        if (total > budget_bytes) return false;

        std::error_code ec;
        if (!fs::exists(dir, ec)) {
            fs::create_directories(dir, ec);
            if (ec) {
                if (log_) {
                    std::fprintf(log_, "strata-poly: conversation disk cache: skipped spill (mkdir %s): %s\n",
                                 dir.string().c_str(), ec.message().c_str());
                }
                return false;
            }
            fs::permissions(dir, fs::perms::owner_all, ec);
        }

        // Pre-prune oldest unprotected files BEFORE writing so peak disk use fits tight volumes.
        std::vector<fs::path> prot = protected_paths;
        prot.push_back(final_path);
        std::vector<std::string> pre_pruned = prune_under_io_lock(dir, key.binds, budget_bytes, total, prot);
        pruned_out.insert(pruned_out.end(), pre_pruned.begin(), pre_pruned.end());

        const fs::space_info room = fs::space(dir, ec);
        if (ec) {
            if (log_) {
                std::fprintf(log_, "strata-poly: conversation disk cache: skipped spill (%s): %s\n", fname.c_str(),
                             ec.message().c_str());
            }
            return false;
        }
        uint64_t need_free = 0;
        if (!conv_add_u64(total, free_floor_bytes, need_free) || room.available < need_free) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.skipped_space;
            }
            if (log_) {
                std::fprintf(log_,
                             "strata-poly: conversation disk cache: skipped spill (%s): needs %llu MiB + %llu MiB "
                             "free floor, disk has %llu MiB\n",
                             fname.c_str(), static_cast<unsigned long long>(total >> 20),
                             static_cast<unsigned long long>(free_floor_bytes >> 20),
                             static_cast<unsigned long long>(room.available >> 20));
            }
            return false;
        }

#ifdef _WIN32
        const unsigned long pid = static_cast<unsigned long>(GetCurrentProcessId());
#else
        const unsigned long pid = static_cast<unsigned long>(::getpid());
#endif
        const fs::path part = dir / (fname + "." + std::to_string(pid) + ".part");
        struct PartFileGuard {
            const fs::path& path;
#ifndef _WIN32
            int fd = -1;
#else
            HANDLE h = INVALID_HANDLE_VALUE;
#endif
            bool created = false;
            bool committed = false;

            explicit PartFileGuard(const fs::path& p) noexcept : path(p) {}
            PartFileGuard(const PartFileGuard&) = delete;
            PartFileGuard& operator=(const PartFileGuard&) = delete;

#ifndef _WIN32
            int close() noexcept {
                if (fd < 0) return 0;
                const int f = fd;
                fd = -1;
                return ::close(f);
            }
#else
            BOOL close() noexcept {
                if (h == INVALID_HANDLE_VALUE) return TRUE;
                const HANDLE handle = h;
                h = INVALID_HANDLE_VALUE;
                return CloseHandle(handle);
            }
#endif
            void commit() noexcept { committed = true; }

            ~PartFileGuard() noexcept {
                (void) close();
                if (created && !committed) {
                    std::error_code rm_ec;
                    fs::remove(path, rm_ec);
                }
            }
        };

        Hasher hash;
        std::string why;
        bool ok = false;
        std::vector<uint8_t> io_buf;
        try {
            io_buf.reserve(kConvIoBufBytes);
        } catch (const std::bad_alloc&) {
            why = "out of memory for write buffer";
            return false;
        }

        PartFileGuard part_guard(part);
#ifndef _WIN32
        const int fd = ::open(part.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (fd < 0) {
            why = std::strerror(errno);
        } else {
            part_guard.fd = fd;
            part_guard.created = true;
            (void) ::fchmod(fd, 0600);
#ifdef F_NOCACHE
            (void) ::fcntl(fd, F_NOCACHE, 1);
#endif
            const auto write_raw = [&](const void* p, size_t n) -> bool {
                const uint8_t* src = static_cast<const uint8_t*>(p);
                size_t left = n;
                while (left > 0) {
                    const ssize_t w = ::write(fd, src, left);
                    if (w < 0) {
                        if (errno == EINTR) continue;
                        why = std::strerror(errno);
                        return false;
                    }
                    if (w == 0) {
                        why = "short write";
                        return false;
                    }
                    src += w;
                    left -= static_cast<size_t>(w);
                }
                return true;
            };
            const auto flush_buf = [&]() -> bool {
                if (io_buf.empty()) return true;
                const bool w = write_raw(io_buf.data(), io_buf.size());
                io_buf.clear();
                return w;
            };
            const auto write_buffered = [&](const void* p, size_t n) -> bool {
                const uint8_t* src = static_cast<const uint8_t*>(p);
                while (n > 0) {
                    if (io_buf.empty() && n >= kConvIoBufBytes) {
                        const size_t full = (n / kConvIoBufBytes) * kConvIoBufBytes;
                        if (!write_raw(src, full)) return false;
                        src += full;
                        n -= full;
                        continue;
                    }
                    const size_t room_b = kConvIoBufBytes - io_buf.size();
                    const size_t take = std::min(room_b, n);
                    io_buf.insert(io_buf.end(), src, src + take);
                    src += take;
                    n -= take;
                    if (io_buf.size() == kConvIoBufBytes && !flush_buf()) return false;
                }
                return true;
            };
            const auto put = [&](const void* p, size_t n) -> bool {
                hash.update(p, n);
                return write_buffered(p, n);
            };
            ok = put(kConvMagic, sizeof(kConvMagic)) && put(&key.binds, sizeof(key.binds)) && stream_body(put);
            const uint64_t digest = hash.digest();
            if (ok && !write_buffered(&digest, sizeof(digest))) ok = false;
            if (ok && !flush_buf()) ok = false;
            if (ok && ::fsync(fd) != 0) {
                ok = false;
                why = std::strerror(errno);
            }
            if (part_guard.close() != 0 && ok) {
                ok = false;
                why = std::strerror(errno);
            }
        }
#else
        {
            const std::wstring wpart = part.wstring();
            HANDLE h = CreateFileW(wpart.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                why = "CreateFileW failed (" + std::to_string(static_cast<unsigned long>(GetLastError())) + ")";
            } else {
                part_guard.h = h;
                part_guard.created = true;
                const auto write_raw = [&](const void* p, size_t n) -> bool {
                    const uint8_t* src = static_cast<const uint8_t*>(p);
                    size_t left = n;
                    while (left > 0) {
                        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(left, 1u << 24));
                        DWORD wrote = 0;
                        if (!WriteFile(h, src, chunk, &wrote, nullptr) || wrote == 0) {
                            why = "WriteFile failed (" + std::to_string(static_cast<unsigned long>(GetLastError())) + ")";
                            return false;
                        }
                        src += wrote;
                        left -= wrote;
                    }
                    return true;
                };
                const auto flush_buf = [&]() -> bool {
                    if (io_buf.empty()) return true;
                    const bool w = write_raw(io_buf.data(), io_buf.size());
                    io_buf.clear();
                    return w;
                };
                const auto write_buffered = [&](const void* p, size_t n) -> bool {
                    const uint8_t* src = static_cast<const uint8_t*>(p);
                    while (n > 0) {
                        const size_t room_b = kConvIoBufBytes - io_buf.size();
                        const size_t take = std::min(room_b, n);
                        io_buf.insert(io_buf.end(), src, src + take);
                        src += take;
                        n -= take;
                        if (io_buf.size() == kConvIoBufBytes && !flush_buf()) return false;
                    }
                    return true;
                };
                const auto put = [&](const void* p, size_t n) -> bool {
                    hash.update(p, n);
                    return write_buffered(p, n);
                };
                ok = put(kConvMagic, sizeof(kConvMagic)) && put(&key.binds, sizeof(key.binds)) && stream_body(put);
                const uint64_t digest = hash.digest();
                if (ok && !write_buffered(&digest, sizeof(digest))) ok = false;
                if (ok && !flush_buf()) ok = false;
                if (ok && !FlushFileBuffers(h)) {
                    ok = false;
                    why = "FlushFileBuffers failed (" + std::to_string(static_cast<unsigned long>(GetLastError())) + ")";
                }
                if (!part_guard.close() && ok) {
                    ok = false;
                    why = "CloseHandle failed (" + std::to_string(static_cast<unsigned long>(GetLastError())) + ")";
                }
                if (ok) {
                    std::error_code pec;
                    fs::permissions(part, fs::perms::owner_read | fs::perms::owner_write, pec);
                }
            }
        }
#endif

        if (ok) {
            fs::rename(part, final_path, ec);
            if (ec) {
                ok = false;
                why = ec.message();
            } else {
                part_guard.commit();
            }
        }
        if (!ok) {
            if (log_) {
                std::fprintf(log_, "strata-poly: conversation disk cache: skipped spill (%s): %s\n", fname.c_str(),
                             why.empty() ? "write error" : why.c_str());
            }
            return false;
        }

        // Enforce quota after rename as well (excluding the just-written file and protected paths).
        std::vector<std::string> post_pruned = prune_under_io_lock(dir, key.binds, budget_bytes, 0, prot);
        pruned_out.insert(pruned_out.end(), post_pruned.begin(), post_pruned.end());

        const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (log_) {
            std::fprintf(log_,
                         "strata-poly: conversation disk cache: spilled %s (%llu MiB in %.1f ms, %s)\n",
                         fname.c_str(), static_cast<unsigned long long>(total >> 20), elapsed_ms,
                         is_sync ? "sync" : "async");
        }
        return true;
    }

    void worker_loop() {
#if defined(__APPLE__) && defined(IOPOL_TYPE_DISK) && defined(IOPOL_SCOPE_THREAD) && defined(IOPOL_THROTTLE)
        (void) ::setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_THROTTLE);
#endif
        for (;;) {
            Job job;
            uint64_t budget = 0, floor_b = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stopping_ || !queue_.empty(); });
                if (queue_.empty()) {
                    if (stopping_) return;
                    continue;
                }
                job = std::move(queue_.front());
                queue_.pop_front();
                budget = disk_budget_bytes_;
                floor_b = free_floor_bytes_;
                ++active_;
            }

            bool saved_ok = false;
            std::vector<std::string> pruned_fnames;
            try {
                if (job.before_write_hook) job.before_write_hook();
                const auto stream_body = [&](auto&& put) -> bool {
                    if (!put(&job.payload.head, sizeof(job.payload.head))) return false;
                    if (!put(job.payload.tokens.data(), job.payload.tokens.size() * sizeof(int32_t))) return false;
                    const size_t state_b = static_cast<size_t>(job.payload.head.state_bytes);
                    for (const auto& m : job.payload.marks) {
                        Spill::ReadPin pin(m.blob);
                        if (!pin || pin.bytes() < state_b) return false;
                        if (!put(&m.pos, sizeof(m.pos)) || !put(pin.data(), state_b)) return false;
                    }
                    for (const auto& rs : job.payload.row_segs) {
                        if (!put(&rs.desc, sizeof(rs.desc))) return false;
                    }
                    for (const auto& rs : job.payload.row_segs) {
                        if (rs.byte_len > 0) {
                            Spill::ReadPin pin(rs.blob);
                            if (!pin || pin.bytes() < rs.byte_len) return false;
                            if (!put(pin.data(), rs.byte_len)) return false;
                        }
                    }
                    return true;
                };
                std::lock_guard<std::mutex> io_lk(io_mu_);
                saved_ok = write_file_under_io_lock(job.key, job.dir, job.fname, job.final_path,
                                                    job.payload.body_bytes, budget, floor_b, job.protected_paths,
                                                    stream_body, pruned_fnames, /*is_sync=*/false);
            } catch (const std::exception& e) {
                if (log_) {
                    std::fprintf(log_, "strata-poly: conversation disk cache: skipped spill (%s): %s\n",
                                 job.fname.c_str(), e.what());
                }
            } catch (...) {
                if (log_) {
                    std::fprintf(log_, "strata-poly: conversation disk cache: skipped spill (%s): unknown error\n",
                                 job.fname.c_str());
                }
            }

            // Release all Spill references BEFORE signaling completion so RAM/mappings drop promptly.
            job.payload.release_buffers();
            {
                std::lock_guard<std::mutex> lk(mu_);
                in_flight_keys_.erase(job.key);
                pending_bytes_ = pending_bytes_ > job.pinned_bytes ? (pending_bytes_ - job.pinned_bytes) : 0;
                pending_heap_bytes_ = pending_heap_bytes_ > job.heap_bytes ? (pending_heap_bytes_ - job.heap_bytes) : 0;
                if (saved_ok) {
                    saved_keys_.insert(job.key);
                    ++stats_.written_async;
                } else {
                    ++stats_.errors;
                }
                for (const std::string& pf : pruned_fnames) {
                    uint64_t ph = 0;
                    if (parse_conv_hash_from_name(pf, ph)) saved_keys_.erase({job.key.binds, ph});
                }
                completed_.push_back({job.key, std::move(job.final_utf8), saved_ok, std::move(pruned_fnames)});
                --active_;
            }
            drain_cv_.notify_all();
        }
    }

    size_t max_pending_ = 2;
    FILE* log_ = stderr;
    mutable std::mutex mu_;
    mutable std::mutex io_mu_;
    std::condition_variable cv_;
    std::condition_variable drain_cv_;
    std::deque<Job> queue_;
    std::vector<CompletedEvent> completed_;
    std::unordered_set<ConvKey, ConvKeyHash> in_flight_keys_;
    std::unordered_set<ConvKey, ConvKeyHash> saved_keys_;
    std::vector<std::filesystem::path> active_restore_paths_;
    uint64_t disk_budget_bytes_ = 0;
    uint64_t free_floor_bytes_ = kConvDefaultFreeFloorMib << 20;
    size_t pending_bytes_ = 0;
    size_t pending_heap_bytes_ = 0;
    std::thread worker_;
    bool started_ = false;
    bool stopping_ = false;
    size_t active_ = 0;
    Stats stats_{};
};

}  // namespace strata::poly
