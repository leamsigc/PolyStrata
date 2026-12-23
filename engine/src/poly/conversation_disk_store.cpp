// src/poly/conversation_disk_store.cpp - see conversation_disk_store.hpp.
#include "conversation_disk_store.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <new>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <malloc.h>
#include <process.h>
#include <windows.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace strata::poly {

namespace {

constexpr char kMagic[8] = {'P', 'O', 'L', 'Y', 'B', 'C', 'S', '1'};
constexpr int kReaders = 4;
constexpr const char* kExt = ".bcs";

enum FileKind : uint32_t {
    kConvFile = 0,
    kBlockFile = 1,
    kStateFile = 2,
};

enum SectionKind : uint32_t {
    kSecIds = 1,
    kSecCheck = 2,
    kSecBlockRefs = 3,
    kSecLiveState = 4,
    kSecState = 5,
    kSecBlockRows = 6,
    kSecTailSpan = 7,
};

struct Header {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t file_kind;
    uint32_t n_sections;
    uint64_t identity;
    uint64_t key;
    uint64_t prefix_key;
    uint64_t file_bytes;
    uint64_t row_bytes;
    uint64_t state_bytes;
    int64_t n_tokens;
    int64_t prompt_tokens;
    int64_t n_checks;
    int64_t block_cells;
    int64_t n_blocks;
    int64_t position;
    uint64_t table_offset;
    uint64_t table_bytes;
    uint64_t hash_offset;
    uint64_t hash_count;
    uint64_t table_hash;
    uint64_t hashes_hash;
    uint64_t header_hash;
};
static_assert(sizeof(Header) <= kDiskAlign, "Header fits inside one 4096-byte aligned page");

struct Section {
    uint32_t kind;
    uint32_t index;
    uint64_t offset;
    uint64_t bytes;
    uint64_t first_hash;
    int64_t meta[4];
};
static_assert(sizeof(Section) == 64, "Fixed 64-byte section record");

inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) / a * a;
}

inline uint64_t hash_blocks_of(uint64_t bytes) {
    return bytes == 0 ? 0 : (bytes - 1) / kDiskHashBlock + 1;
}

inline bool add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

inline bool mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

constexpr uint64_t P1 = 11400714785074694791ull;
constexpr uint64_t P2 = 14029467366897019727ull;
constexpr uint64_t P3 = 1609587929392839161ull;
constexpr uint64_t P4 = 9650029242287828579ull;
constexpr uint64_t P5 = 2870177450012600261ull;

inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
inline uint64_t round1(uint64_t acc, uint64_t in) { return rotl64(acc + in * P2, 31) * P1; }
inline uint64_t merge1(uint64_t acc, uint64_t v) { return (acc ^ round1(0, v)) * P1 + P4; }
inline uint64_t load64_le(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
inline uint32_t load32_le(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

std::string hex16(uint64_t v) {
    char b[17];
    for (int i = 15; i >= 0; --i, v >>= 4) b[i] = "0123456789abcdef"[v & 15];
    b[16] = '\0';
    return std::string(b, 16);
}

std::string conv_name(uint64_t identity, uint64_t key) {
    return hex16(identity) + "-" + hex16(key) + kExt;
}

std::string part_name(uint64_t identity, char kind, uint64_t key) {
    return hex16(identity) + "-" + kind + hex16(key) + kExt;
}

enum class NameKind { kOther, kConv, kBlock, kState };

NameKind classify_name(const std::string& name, const std::string& prefix) {
    if (name.rfind(prefix, 0) != 0) return NameKind::kOther;
    const size_t base = prefix.size();
    if (name.size() == base + 16 + 4) return NameKind::kConv;
    if (name.size() == base + 17 + 4 && name[base] == 'b') return NameKind::kBlock;
    if (name.size() == base + 17 + 4 && name[base] == 's') return NameKind::kState;
    return NameKind::kOther;
}

// ------------------------------------------------------------------------------------------------ platform I/O

struct DirEntry {
    std::string name;
    uint64_t bytes = 0;
    int64_t mtime = 0;
};

int64_t unix_time_now() {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

uint64_t current_pid() {
#ifdef _WIN32
    return (uint64_t) _getpid();
#else
    return (uint64_t) ::getpid();
#endif
}

std::atomic<uint64_t> g_tmp_seq{1};

std::string make_temp_path(const std::string& final_path) {
    const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    return final_path + "." + std::to_string(current_pid()) + "." + std::to_string(seq) + ".tmp";
}

#ifdef _WIN32

bool to_wide(const std::string& s, std::wstring& out) {
    out.clear();
    if (s.empty()) return true;
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) return false;
    out.assign((size_t) n, L'\0');
    return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), out.data(), n) == n;
}

bool from_wide(const std::wstring& w, std::string& out) {
    out.clear();
    if (w.empty()) return true;
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return false;
    out.assign((size_t) n, '\0');
    return WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), out.data(), n, nullptr, nullptr) == n;
}

int64_t filetime_to_unix(const FILETIME& ft) {
    ULARGE_INTEGER u{};
    u.LowPart = ft.dwLowDateTime;
    u.HighPart = ft.dwHighDateTime;
    constexpr uint64_t kEpochDiff = 116444736000000000ull;
    if (u.QuadPart < kEpochDiff) return 0;
    return (int64_t) ((u.QuadPart - kEpochDiff) / 10000000ull);
}

using NativeFd = HANDLE;
const NativeFd kBadFd = INVALID_HANDLE_VALUE;

bool fd_valid(NativeFd fd) { return fd != INVALID_HANDLE_VALUE && fd != nullptr; }

NativeFd open_read_native(const std::string& path) {
    std::wstring w;
    if (!to_wide(path, w)) return kBadFd;
    return CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                       OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr);
}

NativeFd open_write_native(const std::string& path) {
    std::wstring w;
    if (!to_wide(path, w)) return kBadFd;
    return CreateFileW(w.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, CREATE_ALWAYS,
                       FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
}

void close_native(NativeFd& fd) {
    if (fd_valid(fd)) CloseHandle(fd);
    fd = kBadFd;
}

struct ThreadOvEvent {
    HANDLE h = nullptr;
    ThreadOvEvent() { h = CreateEventW(nullptr, TRUE, FALSE, nullptr); }
    ~ThreadOvEvent() {
        if (h) CloseHandle(h);
    }
};

bool pread_all_native(NativeFd fd, void* dst, uint64_t len, uint64_t off) {
    if (!fd_valid(fd)) return false;
    thread_local ThreadOvEvent ev;
    if (!ev.h) return false;
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (len > 0) {
        ResetEvent(ev.h);
        OVERLAPPED ov{};
        ov.Offset = (DWORD) (off & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD) (off >> 32);
        ov.hEvent = ev.h;
        const DWORD want = (DWORD) std::min<uint64_t>(len, 1ull << 30);
        DWORD got = 0;
        BOOL ok = ReadFile(fd, p, want, &got, &ov);
        if (!ok) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) return false;
            if (!GetOverlappedResult(fd, &ov, &got, TRUE)) return false;
        }
        if (got == 0) return false;
        p += got;
        off += got;
        len -= got;
    }
    return true;
}

bool pwrite_all_native(NativeFd fd, const void* src, uint64_t len, uint64_t off) {
    if (!fd_valid(fd)) return false;
    const uint8_t* p = static_cast<const uint8_t*>(src);
    while (len > 0) {
        OVERLAPPED ov{};
        ov.Offset = (DWORD) (off & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD) (off >> 32);
        const DWORD want = (DWORD) std::min<uint64_t>(len, 1ull << 30);
        DWORD wrote = 0;
        if (!WriteFile(fd, p, want, &wrote, &ov) || wrote == 0) return false;
        p += wrote;
        off += wrote;
        len -= wrote;
    }
    return true;
}

bool sync_native(NativeFd fd) {
    return fd_valid(fd) && FlushFileBuffers(fd) != 0;
}

bool rename_replace_native(const std::string& src, const std::string& dst) {
    std::wstring ws, wd;
    if (!to_wide(src, ws) || !to_wide(dst, wd)) return false;
    for (int attempt = 0; attempt < 6; ++attempt) {
        if (MoveFileExW(ws.c_str(), wd.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return true;
        const DWORD err = GetLastError();
        if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED) return false;
        Sleep(2);
    }
    return false;
}

bool remove_file_native(const std::string& path) {
    std::wstring w;
    if (!to_wide(path, w)) return false;
    return DeleteFileW(w.c_str()) != 0;
}

bool file_size_native(const std::string& path, uint64_t& out) {
    std::wstring w;
    if (!to_wide(path, w)) return false;
    WIN32_FILE_ATTRIBUTE_DATA data{};
    if (!GetFileAttributesExW(w.c_str(), GetFileExInfoStandard, &data)) return false;
    if (data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) return false;
    out = (uint64_t(data.nFileSizeHigh) << 32) | data.nFileSizeLow;
    return true;
}

void touch_file_native(const std::string& path) {
    std::wstring w;
    if (!to_wide(path, w)) return;
    HANDLE h = CreateFileW(w.c_str(), FILE_WRITE_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (!fd_valid(h)) return;
    FILETIME ft{};
    GetSystemTimeAsFileTime(&ft);
    SetFileTime(h, nullptr, nullptr, &ft);
    CloseHandle(h);
}

bool make_dirs_native(const std::string& dir) {
    std::wstring w;
    if (!to_wide(dir, w)) return false;
    std::error_code ec;
    const std::filesystem::path p(w);
    if (std::filesystem::is_directory(p, ec)) return true;
    return std::filesystem::create_directories(p, ec) || std::filesystem::is_directory(p, ec);
}

bool list_files_native(const std::string& dir, std::vector<DirEntry>& out) {
    out.clear();
    std::wstring wdir;
    if (!to_wide(dir, wdir)) return false;
    std::wstring pat = wdir;
    if (!pat.empty() && pat.back() != L'\\' && pat.back() != L'/') pat.push_back(L'\\');
    pat.push_back(L'*');
    WIN32_FIND_DATAW fd{};
    HANDLE h = FindFirstFileW(pat.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) {
        return GetLastError() == ERROR_FILE_NOT_FOUND;
    }
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        std::string name;
        if (!from_wide(fd.cFileName, name)) continue;
        DirEntry e;
        e.name = std::move(name);
        e.bytes = (uint64_t(fd.nFileSizeHigh) << 32) | fd.nFileSizeLow;
        e.mtime = filetime_to_unix(fd.ftLastWriteTime);
        out.push_back(std::move(e));
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    return true;
}

uint64_t disk_free_native(const std::string& dir) {
    std::wstring w;
    if (!to_wide(dir, w)) return 0;
    ULARGE_INTEGER avail{};
    if (!GetDiskFreeSpaceExW(w.c_str(), &avail, nullptr, nullptr)) return 0;
    return avail.QuadPart;
}

#else

using NativeFd = int;
constexpr NativeFd kBadFd = -1;

bool fd_valid(NativeFd fd) { return fd >= 0; }

NativeFd open_read_native(const std::string& path) {
    return ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
}

NativeFd open_write_native(const std::string& path) {
    return ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
}

void close_native(NativeFd& fd) {
    if (fd >= 0) ::close(fd);
    fd = -1;
}

bool pread_all_native(NativeFd fd, void* dst, uint64_t len, uint64_t off) {
    if (fd < 0) return false;
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (len > 0) {
        const ssize_t r = ::pread(fd, p, (size_t) std::min<uint64_t>(len, 1ull << 30), (off_t) off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r;
        off += (uint64_t) r;
        len -= (uint64_t) r;
    }
    return true;
}

bool pwrite_all_native(NativeFd fd, const void* src, uint64_t len, uint64_t off) {
    if (fd < 0) return false;
    const uint8_t* p = static_cast<const uint8_t*>(src);
    while (len > 0) {
        const ssize_t w = ::pwrite(fd, p, (size_t) std::min<uint64_t>(len, 1ull << 30), (off_t) off);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        p += w;
        off += (uint64_t) w;
        len -= (uint64_t) w;
    }
    return true;
}

bool sync_native(NativeFd fd) {
    if (fd < 0) return false;
    while (::fsync(fd) != 0) {
        if (errno == EINTR) continue;
        return false;
    }
    return true;
}

bool rename_replace_native(const std::string& src, const std::string& dst) {
    return ::rename(src.c_str(), dst.c_str()) == 0;
}

bool remove_file_native(const std::string& path) {
    return ::unlink(path.c_str()) == 0;
}

bool file_size_native(const std::string& path, uint64_t& out) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    out = (uint64_t) st.st_size;
    return true;
}

void touch_file_native(const std::string& path) {
    ::utimensat(AT_FDCWD, path.c_str(), nullptr, 0);
}

bool make_dirs_native(const std::string& dir) {
    std::error_code ec;
    const std::filesystem::path p(dir);
    if (std::filesystem::is_directory(p, ec)) return true;
    return std::filesystem::create_directories(p, ec) || std::filesystem::is_directory(p, ec);
}

bool list_files_native(const std::string& dir, std::vector<DirEntry>& out) {
    out.clear();
    DIR* d = ::opendir(dir.c_str());
    if (!d) return false;
    while (struct dirent* ent = ::readdir(d)) {
        const char* n = ent->d_name;
        if (n[0] == '.' && (n[1] == '\0' || (n[1] == '.' && n[2] == '\0'))) continue;
        struct stat st {};
        const std::string full = dir + "/" + n;
        if (::stat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
        DirEntry e;
        e.name = n;
        e.bytes = (uint64_t) st.st_size;
        e.mtime = (int64_t) st.st_mtime;
        out.push_back(std::move(e));
    }
    ::closedir(d);
    return true;
}

uint64_t disk_free_native(const std::string& dir) {
    struct statvfs st {};
    if (::statvfs(dir.c_str(), &st) != 0) return 0;
    return (uint64_t) st.f_bavail * (uint64_t) st.f_frsize;
}

#endif

struct ReadFileGuard {
    NativeFd fd = kBadFd;
    explicit ReadFileGuard(const std::string& path) : fd(open_read_native(path)) {}
    ~ReadFileGuard() { close(); }
    void close() { close_native(fd); }
    bool ok() const { return fd_valid(fd); }
    ReadFileGuard(const ReadFileGuard&) = delete;
    ReadFileGuard& operator=(const ReadFileGuard&) = delete;
};

struct Src {
    Section s{};
    DiskByteSource from;
    uint64_t base = 0;

    bool copy(uint64_t o, uint8_t* d, uint64_t n) const {
        if (n == 0) return true;
        return from.read && from.read(base + o, d, n);
    }
    const uint8_t* view(uint64_t o, uint64_t n) const {
        return from.view ? from.view(base + o, n) : nullptr;
    }
};
using Srcs = std::vector<Src>;

Section& add_sec(Srcs& v, uint32_t kind, uint32_t index, uint64_t bytes, DiskByteSource from = {}, uint64_t base = 0) {
    Src s;
    std::memset(&s.s, 0, sizeof s.s);
    s.s.kind = kind;
    s.s.index = index;
    s.s.bytes = bytes;
    s.from = std::move(from);
    s.base = base;
    v.push_back(std::move(s));
    return v.back().s;
}

uint64_t number_hashes(Srcs& srcs) {
    uint64_t n = 0;
    for (auto& s : srcs) {
        s.s.first_hash = n;
        n += hash_blocks_of(s.s.bytes);
    }
    return n;
}

std::vector<Section> extract_table(const Srcs& srcs) {
    std::vector<Section> t;
    t.reserve(srcs.size());
    for (const auto& s : srcs) t.push_back(s.s);
    return t;
}

uint64_t compute_content_key(const std::vector<Section>& table, const std::vector<uint64_t>& hashes,
                             uint64_t prefix_key) {
    uint64_t h = 17;
    for (const Section& s : table) {
        const uint64_t shape[3] = {s.kind, s.index, s.bytes};
        h = disk_store_hash(shape, sizeof shape, h);
    }
    if (!hashes.empty()) h = disk_store_hash(hashes.data(), hashes.size() * 8, h);
    return disk_store_hash(&h, sizeof h, prefix_key);
}

bool hash_srcs(const Srcs& srcs, DiskAlignedBuf& stage, std::vector<uint64_t>& hashes) {
    uint64_t total = 0;
    for (const auto& s : srcs) total += hash_blocks_of(s.s.bytes);
    hashes.assign((size_t) total, 0);
    for (const auto& s : srcs) {
        for (uint64_t from = 0; from < s.s.bytes; from += kDiskHashBlock) {
            const uint64_t n = std::min(kDiskHashBlock, s.s.bytes - from);
            const uint8_t* p = s.view(from, n);
            if (!p) {
                if (!stage || !s.copy(from, stage.data(), n)) return false;
                p = stage.data();
            }
            hashes[(size_t) (s.s.first_hash + from / kDiskHashBlock)] =
                disk_store_hash(p, (size_t) n, (uint64_t) s.s.kind * 131ull + s.s.index);
        }
    }
    return true;
}

bool write_container(const std::string& tmp, Header h, Srcs& srcs, std::vector<uint64_t>* known_hashes,
                     DiskAlignedBuf& stage, uint64_t& out_file_bytes, std::string& error,
                     const std::function<void()>& progress, int chunk_delay_ms) {
    std::memcpy(h.magic, kMagic, sizeof kMagic);
    h.version = kDiskStoreFormat;
    h.header_bytes = (uint32_t) kDiskAlign;
    h.n_sections = (uint32_t) srcs.size();
    h.table_offset = kDiskAlign;
    h.table_bytes = (uint64_t) srcs.size() * sizeof(Section);
    h.hash_offset = align_up(h.table_offset + h.table_bytes, kDiskAlign);
    h.hash_count = number_hashes(srcs);
    uint64_t at = align_up(h.hash_offset + h.hash_count * 8, kDiskAlign);
    const uint64_t payload_at = at;
    for (auto& s : srcs) {
        s.s.offset = at;
        at = align_up(at + s.s.bytes, kDiskAlign);
    }
    h.file_bytes = at;
    out_file_bytes = at;

    struct TempFileGuard {
        NativeFd fd = kBadFd;
        std::string path;
        bool whole = false;
        ~TempFileGuard() {
            close_native(fd);
            if (!whole && !path.empty()) remove_file_native(path);
        }
    } file{open_write_native(tmp), tmp, false};

    if (!fd_valid(file.fd)) {
        error = "cannot create " + tmp;
        return false;
    }

    std::vector<uint64_t> own_hashes;
    std::vector<uint64_t>& hashes = known_hashes ? *known_hashes : own_hashes;
    if (!known_hashes) hashes.assign((size_t) h.hash_count, 0);

    bool ok = static_cast<bool>(stage) && hashes.size() == (size_t) h.hash_count;
    bool copied = true;
    for (const auto& s : srcs) {
        for (uint64_t from = 0; ok && from < s.s.bytes; from += kDiskWriteChunk) {
            const uint64_t n = std::min(kDiskWriteChunk, s.s.bytes - from);
            const uint64_t len = align_up(n, kDiskAlign);
            if (!s.copy(from, stage.data(), n)) {
                ok = false;
                copied = false;
                break;
            }
            if (len > n) std::memset(stage.data() + n, 0, (size_t) (len - n));
            if (!known_hashes) {
                for (uint64_t b = 0; b < n; b += kDiskHashBlock) {
                    const uint64_t bn = std::min(kDiskHashBlock, n - b);
                    hashes[(size_t) (s.s.first_hash + (from + b) / kDiskHashBlock)] =
                        disk_store_hash(stage.data() + b, (size_t) bn, (uint64_t) s.s.kind * 131ull + s.s.index);
                }
            }
            if (chunk_delay_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(chunk_delay_ms));
            }
            ok = pwrite_all_native(file.fd, stage.data(), len, s.s.offset + from);
            if (progress) progress();
        }
    }

    const std::vector<Section> table = extract_table(srcs);
    h.table_hash = disk_store_hash(table.data(), (size_t) h.table_bytes, 11);
    h.hashes_hash = disk_store_hash(hashes.data(), (size_t) (h.hash_count * 8), 13);
    h.header_hash = 0;
    h.header_hash = disk_store_hash(&h, sizeof h, 7);

    if (ok) {
        DiskAlignedBuf meta((size_t) payload_at);
        ok = static_cast<bool>(meta);
        if (ok) {
            std::memset(meta.data(), 0, (size_t) payload_at);
            std::memcpy(meta.data(), &h, sizeof h);
            if (h.table_bytes > 0) std::memcpy(meta.data() + h.table_offset, table.data(), (size_t) h.table_bytes);
            if (h.hash_count > 0) std::memcpy(meta.data() + h.hash_offset, hashes.data(), (size_t) (h.hash_count * 8));
            ok = pwrite_all_native(file.fd, meta.data(), payload_at, 0);
        }
    }

    file.whole = ok && sync_native(file.fd);
    close_native(file.fd);
    if (!file.whole) {
        error = copied ? ("cannot write " + tmp) : "cannot read snapshot payload";
    }
    return file.whole;
}

bool read_index(NativeFd fd, uint64_t file_bytes, Header& h, std::vector<Section>& table,
                std::vector<uint64_t>& hashes, std::string& error) {
    if (file_bytes < kDiskAlign) {
        error = "truncated header";
        return false;
    }
    DiskAlignedBuf buf(kDiskAlign);
    if (!buf || !pread_all_native(fd, buf.data(), kDiskAlign, 0)) {
        error = "unreadable header";
        return false;
    }
    std::memcpy(&h, buf.data(), sizeof h);
    Header z = h;
    z.header_hash = 0;
    if (std::memcmp(h.magic, kMagic, sizeof kMagic) != 0 || h.version != kDiskStoreFormat ||
        h.header_bytes != kDiskAlign || disk_store_hash(&z, sizeof z, 7) != h.header_hash) {
        error = "invalid container header";
        return false;
    }
    const bool conv = h.file_kind == kConvFile;
    if (h.file_bytes != file_bytes || h.n_sections == 0 || h.n_sections > 100000 || h.file_kind > kStateFile ||
        h.table_offset != kDiskAlign || h.table_bytes != (uint64_t) h.n_sections * sizeof(Section) ||
        h.hash_offset != align_up(h.table_offset + h.table_bytes, kDiskAlign) || h.hash_count > file_bytes / 8 ||
        (conv && (h.n_tokens <= 0 || (uint64_t) h.n_tokens > file_bytes / 4)) ||
        h.n_checks < 0 || (uint64_t) h.n_checks > h.n_sections ||
        h.n_blocks < 0 || (uint64_t) h.n_blocks > file_bytes / 8 || h.block_cells < 0) {
        error = "inconsistent header";
        return false;
    }
    uint64_t hash_end = 0;
    if (!add_u64(h.hash_offset, h.hash_count * 8, hash_end) || hash_end > file_bytes ||
        hash_end > std::numeric_limits<uint64_t>::max() - (kDiskAlign - 1)) {
        error = "truncated file";
        return false;
    }
    const uint64_t meta_end = align_up(hash_end, kDiskAlign);
    if (meta_end > file_bytes) {
        error = "truncated metadata";
        return false;
    }
    const uint64_t span = meta_end - kDiskAlign;
    DiskAlignedBuf meta((size_t) span);
    if (!meta || !pread_all_native(fd, meta.data(), span, kDiskAlign)) {
        error = "unreadable section table";
        return false;
    }
    table.resize(h.n_sections);
    std::memcpy(table.data(), meta.data(), (size_t) h.table_bytes);
    hashes.resize((size_t) h.hash_count);
    if (h.hash_count > 0) {
        std::memcpy(hashes.data(), meta.data() + (h.hash_offset - kDiskAlign), (size_t) (h.hash_count * 8));
    }
    if (disk_store_hash(table.data(), (size_t) h.table_bytes, 11) != h.table_hash ||
        disk_store_hash(hashes.data(), (size_t) (h.hash_count * 8), 13) != h.hashes_hash) {
        error = "section table hash mismatch";
        return false;
    }
    uint64_t at = meta_end;
    uint64_t next_hash = 0;
    for (const Section& s : table) {
        if (s.offset % kDiskAlign != 0 || s.offset < at || s.bytes > file_bytes ||
            s.offset > file_bytes - s.bytes ||
            s.offset + s.bytes > std::numeric_limits<uint64_t>::max() - (kDiskAlign - 1) ||
            s.first_hash != next_hash || hash_blocks_of(s.bytes) > h.hash_count - next_hash) {
            error = "inconsistent section table";
            return false;
        }
        next_hash += hash_blocks_of(s.bytes);
        at = align_up(s.offset + s.bytes, kDiskAlign);
        if (at > file_bytes) {
            error = "truncated payload";
            return false;
        }
    }
    if (next_hash != h.hash_count) {
        error = "inconsistent block hashes";
        return false;
    }
    return true;
}

struct ReadSource {
    NativeFd fd = kBadFd;
    const std::vector<uint64_t>* hashes = nullptr;
};

struct ReadPart {
    size_t file = 0;
    const Section* s = nullptr;
    uint64_t need = 0;
    std::function<bool(uint64_t off, const uint8_t* src, uint64_t len)> dst;
};

enum class ReadStatus { kDone, kFault, kStopped };

ReadStatus read_parts(const std::vector<ReadSource>& files, const std::vector<ReadPart>& parts,
                      uint64_t& bytes_read, std::string& error, size_t& bad_file,
                      std::vector<std::unique_ptr<DiskAlignedBuf>>& bufs) {
    struct Piece {
        const ReadPart* part;
        uint64_t from;
        uint64_t to;
    };
    std::vector<Piece> pieces;
    for (const ReadPart& p : parts) {
        if (p.need == 0) continue;
        const uint64_t end = std::min(p.s->bytes, hash_blocks_of(p.need) * kDiskHashBlock);
        for (uint64_t from = 0; from < end; from += kDiskReadChunk) {
            pieces.push_back({&p, from, std::min(end, from + kDiskReadChunk)});
        }
    }
    if (pieces.empty()) return ReadStatus::kDone;

    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::atomic<bool> fault{false};
    std::atomic<uint64_t> got{0};
    std::mutex emu;

    const int n_threads = (int) std::min<size_t>(kReaders, std::max<size_t>(1, pieces.size()));
    while ((int) bufs.size() < n_threads) bufs.push_back(std::make_unique<DiskAlignedBuf>(kDiskReadChunk));
    for (int t = 0; t < n_threads; ++t) {
        if (!*bufs[(size_t) t]) bufs[(size_t) t] = std::make_unique<DiskAlignedBuf>(kDiskReadChunk);
    }

    auto fail = [&](const char* why, size_t file_idx) {
        failed.store(true, std::memory_order_relaxed);
        if (file_idx != SIZE_MAX) fault.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(emu);
        if (error.empty()) {
            error = why;
            bad_file = file_idx;
        }
    };

    auto work = [&](int tid) {
        DiskAlignedBuf& buf = *bufs[(size_t) tid];
        if (!buf) {
            fail("no read buffer", SIZE_MAX);
            return;
        }
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (failed.load(std::memory_order_relaxed) || i >= pieces.size()) break;
            const Piece& pc = pieces[i];
            const Section& s = *pc.part->s;
            const ReadSource& f = files[pc.part->file];
            const uint64_t n = pc.to - pc.from;
            const uint64_t len = align_up(n, kDiskAlign);
            if (!pread_all_native(f.fd, buf.data(), len, s.offset + pc.from)) {
                fail("read failed", pc.part->file);
                return;
            }
            for (uint64_t b = 0; b < n; b += kDiskHashBlock) {
                const uint64_t bn = std::min(kDiskHashBlock, n - b);
                const uint64_t idx = s.first_hash + (pc.from + b) / kDiskHashBlock;
                if (idx >= f.hashes->size() ||
                    disk_store_hash(buf.data() + b, (size_t) bn, (uint64_t) s.kind * 131ull + s.index) !=
                        (*f.hashes)[(size_t) idx]) {
                    fail("payload hash mismatch", pc.part->file);
                    return;
                }
            }
            const uint64_t want = std::min(pc.to, pc.part->need);
            if (want > pc.from && !pc.part->dst(pc.from, buf.data(), want - pc.from)) {
                fail("sink copy failed", SIZE_MAX);
                return;
            }
            got.fetch_add(len, std::memory_order_relaxed);
        }
    };

    std::vector<std::thread> pool;
    pool.reserve((size_t) (n_threads - 1));
    for (int t = 1; t < n_threads; ++t) pool.emplace_back(work, t);
    work(0);
    for (auto& t : pool) t.join();
    bytes_read += got.load(std::memory_order_relaxed);
    if (!failed.load(std::memory_order_relaxed)) return ReadStatus::kDone;
    return fault.load(std::memory_order_relaxed) ? ReadStatus::kFault : ReadStatus::kStopped;
}

// Keep all root/required checkpoints (explicitly marked is_root, or shortest checkpoint if none) +
// last kDiskTurnStates remaining checkpoints.
std::vector<size_t> select_checkpoints(const std::vector<DiskCheckpointSnapshot>& checks) {
    if (checks.empty()) return {};
    std::vector<uint8_t> is_kept(checks.size(), 0);
    std::vector<size_t> kept;
    kept.reserve(checks.size());
    for (size_t i = 0; i < checks.size(); ++i) {
        if (checks[i].is_root) {
            is_kept[i] = 1;
            kept.push_back(i);
        }
    }
    if (kept.empty()) {
        size_t root = 0;
        for (size_t i = 1; i < checks.size(); ++i) {
            if (checks[i].pos < checks[root].pos) root = i;
        }
        is_kept[root] = 1;
        kept.push_back(root);
    }
    std::vector<size_t> order;
    order.reserve(checks.size());
    for (size_t i = 0; i < checks.size(); ++i) {
        if (!is_kept[i]) order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return checks[a].pos > checks[b].pos; });
    if (order.size() > (size_t) kDiskTurnStates) order.resize((size_t) kDiskTurnStates);
    for (size_t idx : order) kept.push_back(idx);
    std::sort(kept.begin(), kept.end(), [&](size_t a, size_t b) { return checks[a].pos < checks[b].pos; });
    return kept;
}

bool checkpoints_valid(const DiskConversationSnapshot& snap) {
    if (snap.tokens.empty() || snap.row_bytes == 0 || snap.state_bytes == 0) return false;
    const int64_t n = (int64_t) snap.tokens.size();
    int64_t prev = 0;
    for (const auto& c : snap.checkpoints) {
        if (c.pos <= prev || c.pos > n || c.state.size != snap.state_bytes || !c.state.read) return false;
        prev = c.pos;
    }
    const bool has_end_cp = !snap.checkpoints.empty() && snap.checkpoints.back().pos == n;
    if (!has_end_cp && (snap.live_state.size != snap.state_bytes || !snap.live_state.read)) return false;
    for (size_t i = 0; i < snap.blocks.size(); ++i) {
        const auto& blk = snap.blocks[i];
        if (blk.block_index != (int64_t) i) return false;
        if ((blk.block_index + 1) * kDiskBlockCells > n) return false;
        if (blk.existing_key == 0) {
            if (blk.data.size != (uint64_t) kDiskBlockCells * snap.row_bytes || !blk.data.read) return false;
        }
    }
    for (const auto& sp : snap.tail_spans) {
        if (sp.first < 0 || sp.count <= 0 || sp.keep <= 0 || sp.keep > sp.count || sp.first + sp.keep > n) return false;
        if (sp.data.size != (uint64_t) sp.count * snap.row_bytes || !sp.data.read) return false;
    }
    return true;
}

struct CutPlan {
    int live_cp = -1;
    int root_cp = -1;
};

CutPlan plan_cut(const std::vector<int64_t>& checks, int64_t tokens) {
    CutPlan c;
    for (size_t i = 0; i < checks.size(); ++i) {
        if (checks[i] == tokens) c.live_cp = (int) i;
    }
    int64_t shortest = tokens;
    for (size_t i = 0; i < checks.size(); ++i) {
        if (checks[i] < shortest) {
            shortest = checks[i];
            c.root_cp = (int) i;
        }
    }
    return c;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ hash & buffers

uint64_t disk_store_hash(const void* data, size_t n, uint64_t seed) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    const uint8_t* const end = p + n;
    uint64_t h;
    if (n >= 32) {
        uint64_t a = seed + P1 + P2;
        uint64_t b = seed + P2;
        uint64_t c = seed;
        uint64_t d = seed - P1;
        const uint8_t* const limit = end - 32;
        do {
            a = round1(a, load64_le(p));
            b = round1(b, load64_le(p + 8));
            c = round1(c, load64_le(p + 16));
            d = round1(d, load64_le(p + 24));
            p += 32;
        } while (p <= limit);
        h = rotl64(a, 1) + rotl64(b, 7) + rotl64(c, 12) + rotl64(d, 18);
        h = merge1(h, a);
        h = merge1(h, b);
        h = merge1(h, c);
        h = merge1(h, d);
    } else {
        h = seed + P5;
    }
    h += (uint64_t) n;
    for (; p + 8 <= end; p += 8) h = rotl64(h ^ round1(0, load64_le(p)), 27) * P1 + P4;
    if (p + 4 <= end) {
        h = rotl64(h ^ (uint64_t) load32_le(p) * P1, 23) * P2 + P3;
        p += 4;
    }
    for (; p < end; ++p) h = rotl64(h ^ (uint64_t) *p * P5, 11) * P1;
    h ^= h >> 33;
    h *= P2;
    h ^= h >> 29;
    h *= P3;
    h ^= h >> 32;
    return h;
}

uint64_t disk_prefix_key(const int32_t* ids, size_t n, uint64_t identity) {
    return disk_store_hash(ids, n * sizeof(int32_t), identity ^ 0x517CC1B727220A95ull);
}

DiskAlignedBuf::DiskAlignedBuf(size_t bytes) {
    if (bytes == 0) return;
    const size_t sz = (size_t) align_up(bytes, kDiskAlign);
#ifdef _WIN32
    ptr = _aligned_malloc(sz, kDiskAlign);
#else
    if (posix_memalign(&ptr, kDiskAlign, sz) != 0) ptr = nullptr;
#endif
    if (ptr) capacity = sz;
}

DiskAlignedBuf::~DiskAlignedBuf() {
    if (!ptr) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
    ptr = nullptr;
    capacity = 0;
}

DiskAlignedBuf::DiskAlignedBuf(DiskAlignedBuf&& other) noexcept : ptr(other.ptr), capacity(other.capacity) {
    other.ptr = nullptr;
    other.capacity = 0;
}

DiskAlignedBuf& DiskAlignedBuf::operator=(DiskAlignedBuf&& other) noexcept {
    if (this != &other) {
        this->~DiskAlignedBuf();
        ptr = other.ptr;
        capacity = other.capacity;
        other.ptr = nullptr;
        other.capacity = 0;
    }
    return *this;
}

DiskHostBuffer::DiskHostBuffer(size_t n, bool prefault_touch) : size(n) {
    if (n == 0) return;
    ptr = new (std::nothrow) uint8_t[n];
    if (ptr && prefault_touch) {
        constexpr size_t kPage = 4096;
        volatile uint8_t* p = ptr;
        p[0] = 0;
        for (size_t off = kPage - (reinterpret_cast<uintptr_t>(ptr) % kPage); off < n; off += kPage) {
            p[off] = 0;
        }
    }
}

DiskHostBuffer::~DiskHostBuffer() {
    delete[] ptr;
    ptr = nullptr;
    size = 0;
}

// ------------------------------------------------------------------------------------------------ PrefaultPool (#1933)

PrefaultPool::PrefaultPool(uint64_t budget_bytes, size_t target_buf_bytes, std::function<bool(size_t)> admit)
    : budget_bytes_(budget_bytes), target_bytes_(target_buf_bytes), admit_(std::move(admit)) {
    if (budget_bytes_ > 0 && target_bytes_ > 0) {
        thread_ = std::thread([this] { worker(); });
    }
}

PrefaultPool::~PrefaultPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    drain();
}

void PrefaultPool::worker() {
    for (;;) {
        std::shared_ptr<DiskHostBuffer> buf;
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || can_cache_locked(); });
        if (stop_) return;

        // A drain followed by an acquire can unpause the pool during either unlocked step.
        // Keep cancellation latched for this attempt across both of them.
        cancel_refill_ = false;
        const auto cancelled = [&] { return stop_ || cancel_refill_; };
        bool allowed = true;
        if (admit_) {
            lk.unlock();
            allowed = admit_(target_bytes_);
            lk.lock();
            if (cancelled() || !can_cache_locked()) continue;
        }
        if (allowed) {
            lk.unlock();
            buf = std::make_shared<DiskHostBuffer>(target_bytes_, true);
            lk.lock();
            if (cancelled() || !can_cache_locked()) continue;
        }
        if (!buf || !buf->ptr) {
            cv_.wait_for(lk, std::chrono::milliseconds(200), cancelled);
            continue;
        }
        ready_.push_back(std::move(buf));
        cached_bytes_ += target_bytes_;
    }
}

std::shared_ptr<DiskHostBuffer> PrefaultPool::acquire(size_t bytes) {
    if (bytes == 0) return std::make_shared<DiskHostBuffer>(0, false);
    if (budget_bytes_ > 0 && bytes == target_bytes_) {
        std::shared_ptr<DiskHostBuffer> out;
        {
            std::lock_guard<std::mutex> lk(mu_);
            paused_ = false;
            if (!ready_.empty()) {
                out = std::move(ready_.front());
                ready_.pop_front();
                cached_bytes_ -= out->size;
            }
        }
        if (out) {
            hits_.fetch_add(1, std::memory_order_relaxed);
            cv_.notify_one();
            return out;
        }
        cv_.notify_one();
    }
    auto b = std::make_shared<DiskHostBuffer>(bytes, false);
    return b->ptr ? b : nullptr;
}

void PrefaultPool::recycle(std::shared_ptr<DiskHostBuffer> buf) {
    if (!buf || !buf->ptr || budget_bytes_ == 0 || buf->size != target_bytes_) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_ || !can_cache_locked()) return;
    ready_.push_back(std::move(buf));
    cached_bytes_ += target_bytes_;
}

void PrefaultPool::drain() {
    std::deque<std::shared_ptr<DiskHostBuffer>> drop;
    {
        std::lock_guard<std::mutex> lk(mu_);
        paused_ = true;
        cancel_refill_ = true;
        drop.swap(ready_);
        cached_bytes_ = 0;
    }
    cv_.notify_one();
}

uint64_t PrefaultPool::cached_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cached_bytes_;
}

size_t PrefaultPool::cached_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return ready_.size();
}

// ------------------------------------------------------------------------------------------------ DiskByteSource

DiskByteSource DiskByteSource::from_buffer(std::shared_ptr<const DiskHostBuffer> buf) {
    DiskByteSource s;
    if (!buf) return s;
    s.size = buf->size;
    s.owner = buf;
    const uint8_t* p = buf->data();
    s.view = [p](uint64_t off, uint64_t) -> const uint8_t* { return p ? p + off : nullptr; };
    s.read = [p, sz = buf->size](uint64_t off, uint8_t* dst, uint64_t n) -> bool {
        if (n == 0) return true;
        if (!p || off > sz || n > sz - off) return false;
        std::memcpy(dst, p + off, (size_t) n);
        return true;
    };
    return s;
}

DiskByteSource DiskByteSource::from_raw(const void* data, uint64_t bytes, std::shared_ptr<const void> owner) {
    DiskByteSource s;
    s.size = bytes;
    s.owner = std::move(owner);
    const uint8_t* p = static_cast<const uint8_t*>(data);
    s.view = [p](uint64_t off, uint64_t) -> const uint8_t* { return p ? p + off : nullptr; };
    s.read = [p, bytes](uint64_t off, uint8_t* dst, uint64_t n) -> bool {
        if (n == 0) return true;
        if (!p || off > bytes || n > bytes - off) return false;
        std::memcpy(dst, p + off, (size_t) n);
        return true;
    };
    return s;
}

DiskByteSource DiskByteSource::from_vector(std::shared_ptr<const std::vector<uint8_t>> vec) {
    DiskByteSource s;
    if (!vec) return s;
    s.size = vec->size();
    s.owner = vec;
    const uint8_t* p = vec->data();
    s.view = [p](uint64_t off, uint64_t) -> const uint8_t* { return p ? p + off : nullptr; };
    s.read = [p, sz = vec->size()](uint64_t off, uint8_t* dst, uint64_t n) -> bool {
        if (n == 0) return true;
        if (!p || off > sz || n > sz - off) return false;
        std::memcpy(dst, p + off, (size_t) n);
        return true;
    };
    return s;
}

uint64_t DiskConversationSnapshot::estimated_bytes() const {
    uint64_t total = kDiskAlign * 4 + tokens.size() * sizeof(int32_t);
    const auto kept = select_checkpoints(checkpoints);
    for (size_t idx : kept) total += align_up(checkpoints[idx].state.size, kDiskAlign) + kDiskAlign * 3;
    const bool has_end = !checkpoints.empty() && checkpoints.back().pos == (int64_t) tokens.size();
    if (!has_end) total += align_up(live_state.size, kDiskAlign);
    for (const auto& b : blocks) {
        total += align_up((uint64_t) kDiskBlockCells * row_bytes, kDiskAlign) + kDiskAlign * 3;
        (void) b;
    }
    for (const auto& sp : tail_spans) total += align_up(sp.data.size, kDiskAlign);
    return total;
}

uint64_t DiskConversationSnapshot::resident_ram_bytes() const {
    uint64_t total = tokens.size() * sizeof(int32_t);
    for (const auto& c : checkpoints) total += c.state.size;
    total += live_state.size;
    for (const auto& b : blocks) {
        if (b.existing_key == 0) total += b.data.size;
    }
    for (const auto& sp : tail_spans) total += sp.data.size;
    return total;
}

// ------------------------------------------------------------------------------------------------ Entry / Job

struct DiskConversationStore::Job {
    DiskConversationSnapshot snap;
    std::string name;
    uint64_t key = 0;
    uint64_t est_bytes = 0;
    uint64_t ram_bytes = 0;
    std::vector<std::string> pre_held;   // existing_key blocks pinned in parts_ during put()
    std::vector<std::string> held;       // part files held while writing
    std::vector<uint64_t> block_keys;
    std::vector<uint64_t> check_keys;
};

struct DiskConversationStore::Entry {
    uint64_t id = 0;
    std::string name;
    uint64_t key = 0;
    uint64_t bytes = 0;
    uint64_t used = 0;
    bool mine = true;
    int64_t prompt_tokens = 0;
    std::vector<int32_t> tokens;
    std::vector<int64_t> checks;
    std::vector<uint64_t> check_keys;
    std::vector<uint8_t> check_is_root;
    std::vector<uint64_t> block_keys;
    std::vector<std::string> refs;
    std::vector<Section> table;
    Header head{};
    std::shared_ptr<Job> job;
};

// ------------------------------------------------------------------------------------------------ open / close

DiskConversationStore::DiskConversationStore() = default;

DiskConversationStore::~DiskConversationStore() { close(); }

void DiskConversationStore::close() {
    if (!open_.load(std::memory_order_acquire) && !thread_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    open_.store(false, std::memory_order_release);
}

void DiskConversationStore::log_warn(const char* fmt, ...) const {
    if (!opts_.log) return;
    std::fprintf(opts_.log, "strata-poly: conversation disk cache: ");
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(opts_.log, fmt, ap);
    va_end(ap);
    std::fprintf(opts_.log, "\n");
}

bool DiskConversationStore::open(const DiskStoreOptions& opts, std::string& error) {
    if (open_.load(std::memory_order_acquire)) {
        error = "conversation disk store: already open";
        return false;
    }
#if !defined(_WIN32)
    {
        // macOS launchd shells start with a 256 soft FD limit; a long-running
        // daemon that parks/restores conversations (plus the host process's
        // own files) exhausts it and manifest publishes fail with EMFILE,
        // silently dropping disk parks. Raise the soft limit toward the
        // hard limit once, here, where the store first needs many files.
        struct rlimit rl {};
        if (::getrlimit(RLIMIT_NOFILE, &rl) == 0) {
            const rlim_t want = rl.rlim_max == RLIM_INFINITY
                                    ? (rlim_t) 65536
                                    : std::min<rlim_t>(rl.rlim_max, (rlim_t) 65536);
            if (rl.rlim_cur < want) {
                struct rlimit raised = rl;
                raised.rlim_cur = want;
                (void) ::setrlimit(RLIMIT_NOFILE, &raised);
            }
        }
    }
#endif
    if (opts.dir.empty() || !make_dirs_native(opts.dir)) {
        error = "conversation disk store: cannot create directory " + opts.dir;
        return false;
    }
    opts_ = opts;
    if (opts_.budget_bytes == 0) opts_.budget_bytes = 16ull << 30;  // 16 GiB default when dir is set

    std::vector<DirEntry> files;
    if (!list_files_native(opts_.dir, files)) {
        error = "conversation disk store: cannot list " + opts_.dir;
        return false;
    }
    std::sort(files.begin(), files.end(), [](const DirEntry& a, const DirEntry& b) { return a.mtime < b.mtime; });
    const int64_t now = unix_time_now();
    const std::string prefix = hex16(opts_.identity) + "-";

    for (const DirEntry& f : files) {
        const std::string path = opts_.dir + "/" + f.name;
        if (f.name.size() > 4 && f.name.compare(f.name.size() - 4, 4, ".tmp") == 0) {
            if (opts_.stale_tmp_age_s <= 0 || now - f.mtime >= opts_.stale_tmp_age_s) {
                remove_file_native(path);
            }
            continue;
        }
        if (f.name.size() <= 4 || f.name.compare(f.name.size() - 4, 4, kExt) != 0) continue;
        const NameKind nk = classify_name(f.name, prefix);
        if (nk == NameKind::kBlock || nk == NameKind::kState) {
            PartFile& p = parts_[f.name];
            p.bytes = f.bytes;
            p.mtime = f.mtime;
            p.is_block = (nk == NameKind::kBlock);
            continue;
        }
        auto e = std::make_unique<Entry>();
        e->id = ++next_id_;
        e->name = f.name;
        e->bytes = f.bytes;
        e->used = ++clock_;
        e->mine = (nk == NameKind::kConv);
        if (e->mine) {
            std::string why;
            ReadFileGuard rf(path);
            std::vector<uint64_t> hashes;
            bool ok = rf.ok() && read_index(rf.fd, f.bytes, e->head, e->table, hashes, why) &&
                      e->head.identity == opts_.identity && e->head.file_kind == kConvFile;
            if (ok) {
                const Section* ids_sec = nullptr;
                const Section* refs_sec = nullptr;
                for (const Section& s : e->table) {
                    if (s.kind == kSecIds) ids_sec = &s;
                    if (s.kind == kSecBlockRefs) refs_sec = &s;
                    if (s.kind == kSecCheck) {
                        e->checks.push_back(s.meta[0]);
                        e->check_keys.push_back((uint64_t) s.meta[1]);
                        e->check_is_root.push_back(s.meta[2] != 0 ? 1 : 0);
                    }
                }
                ok = ids_sec != nullptr && refs_sec != nullptr &&
                     ids_sec->bytes == (uint64_t) e->head.n_tokens * sizeof(int32_t) &&
                     refs_sec->bytes == (uint64_t) e->head.n_blocks * sizeof(uint64_t) &&
                     (int64_t) e->checks.size() == e->head.n_checks;
                if (ok) {
                    e->tokens.resize((size_t) e->head.n_tokens);
                    e->block_keys.resize((size_t) e->head.n_blocks);
                    std::vector<ReadPart> rparts;
                    rparts.push_back({0, ids_sec, ids_sec->bytes,
                                      [&](uint64_t at, const uint8_t* p, uint64_t n) {
                                          std::memcpy(reinterpret_cast<uint8_t*>(e->tokens.data()) + at, p, (size_t) n);
                                          return true;
                                      }});
                    if (refs_sec->bytes > 0) {
                        rparts.push_back({0, refs_sec, refs_sec->bytes,
                                          [&](uint64_t at, const uint8_t* p, uint64_t n) {
                                              std::memcpy(reinterpret_cast<uint8_t*>(e->block_keys.data()) + at, p,
                                                          (size_t) n);
                                              return true;
                                          }});
                    }
                    uint64_t got = 0;
                    size_t bad = SIZE_MAX;
                    const ReadStatus st = read_parts({ReadSource{rf.fd, &hashes}}, rparts, got, why, bad, read_bufs_);
                    if (st == ReadStatus::kStopped) {
                        error = "conversation disk store: cannot index " + opts_.dir + " (" + why + ")";
                        return false;
                    }
                    ok = (st == ReadStatus::kDone);
                }
                ok = ok && disk_prefix_key(e->tokens.data(), e->tokens.size(), opts_.identity) == e->head.key;
                for (int64_t cp : e->checks) ok = ok && cp > 0 && cp <= e->head.n_tokens;
            }
            if (!ok) {
                log_warn("%s dropped (%s)", f.name.c_str(), why.empty() ? "key/hash mismatch" : why.c_str());
                rf.close();
                remove_file_native(path);
                ++stats_.dropped;
                continue;
            }
            e->key = e->head.key;
            e->prompt_tokens = e->head.prompt_tokens;
            for (uint64_t k : e->block_keys) e->refs.push_back(part_name(opts_.identity, 'b', k));
            for (uint64_t k : e->check_keys) e->refs.push_back(part_name(opts_.identity, 's', k));
        }
        entries_.push_back(std::move(e));
    }

    // Fail closed if any referenced block or state file is missing.
    for (size_t i = 0; i < entries_.size();) {
        Entry& e = *entries_[i];
        bool whole = true;
        for (const std::string& r : e.refs) {
            if (parts_.count(r) == 0) {
                whole = false;
                break;
            }
        }
        if (!whole) {
            log_warn("%s dropped (referenced block or state file missing)", e.name.c_str());
            remove_file_native(opts_.dir + "/" + e.name);
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            ++stats_.dropped;
            continue;
        }
        for (const std::string& r : e.refs) ++parts_[r].refs;
        ++i;
    }

    stop_ = false;
    open_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mu_);
        gc_locked(opts_.orphan_age_s);
        evict_locked();
    }
    thread_ = std::thread([this] { writer_loop(); });
    return true;
}

// ------------------------------------------------------------------------------------------------ matching

DiskMatch DiskConversationStore::best(const int32_t* prompt, size_t n) const {
    DiskMatch best_m;
    if (!open_.load(std::memory_order_acquire) || !prompt || n < 2) return best_m;
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t best_used = 0;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const Entry& e = *entries_[i];
        if (!e.mine || e.tokens.empty()) continue;
        const size_t lim = std::min(e.tokens.size(), n - 1);
        size_t common = 0;
        constexpr size_t kChunk = 4096;
        while (common + kChunk <= lim &&
               std::memcmp(e.tokens.data() + common, prompt + common, kChunk * sizeof(int32_t)) == 0) {
            common += kChunk;
        }
        while (common < lim && e.tokens[common] == prompt[common]) ++common;
        auto consider = [&](int64_t len) {
            if (len > 0 && (size_t) len <= common &&
                (len > best_m.tokens || (len == best_m.tokens && e.used > best_used))) {
                best_m = {i, len, e.id};
                best_used = e.used;
            }
        };
        // Live end is usable if the entry has live_state or a checkpoint at its end (always true by invariant).
        consider((int64_t) e.tokens.size());
        for (int64_t cp : e.checks) consider(cp);
    }
    return best_m;
}

bool DiskConversationStore::holds(const std::vector<int32_t>& ids,
                                  const std::vector<int64_t>* required_checks,
                                  bool durable_only) const {
    if (!open_.load(std::memory_order_acquire) || ids.empty()) return false;
    const uint64_t key = disk_prefix_key(ids.data(), ids.size(), opts_.identity);
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_) {
        if (!e->mine || e->key != key || e->tokens != ids) continue;
        if (durable_only && e->job != nullptr) continue;
        if (!required_checks || required_checks->empty()) return true;
        bool all_found = true;
        for (int64_t cp : *required_checks) {
            if (std::find(e->checks.begin(), e->checks.end(), cp) == e->checks.end()) {
                all_found = false;
                break;
            }
        }
        if (all_found) return true;
    }
    return false;
}

bool DiskConversationStore::has_block(uint64_t content_key) const {
    if (!open_.load(std::memory_order_acquire) || content_key == 0) return false;
    const std::string name = part_name(opts_.identity, 'b', content_key);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = parts_.find(name);
    return it != parts_.end() && it->second.bytes > 0;
}

DiskConversationStore::Entry* DiskConversationStore::find_entry_locked(const DiskMatch& m) const {
    if (m.entry_id == 0) return nullptr;
    if (m.index < entries_.size() && entries_[m.index]->id == m.entry_id) return entries_[m.index].get();
    for (const auto& e : entries_) {
        if (e->id == m.entry_id) return e.get();
    }
    return nullptr;
}

void DiskConversationStore::touch(const DiskMatch& m) {
    std::lock_guard<std::mutex> lk(mu_);
    if (Entry* e = find_entry_locked(m)) e->used = ++clock_;
}

// ------------------------------------------------------------------------------------------------ streaming load

bool DiskConversationStore::load_streamed(const DiskMatch& m, DiskRestoreResult& out, const DiskRowSink& row_sink,
                                          std::string& error) {
    if (!open_.load(std::memory_order_acquire) || m.tokens <= 0 || !row_sink) {
        error = "conversation disk store: invalid restore request";
        return false;
    }
    error.clear();
    out = DiskRestoreResult{};

    struct OpenedFile {
        std::string name;
        std::unique_ptr<ReadFileGuard> rf;
        Header h{};
        std::vector<Section> table;
        std::vector<uint64_t> hashes;
    };

    std::shared_ptr<Job> job;
    std::string name;
    uint64_t entry_id = 0;
    Header head{};
    std::vector<int32_t> all_ids;
    int64_t prompt_tokens = 0;
    std::vector<int64_t> checks;
    std::vector<uint64_t> check_keys;
    std::vector<uint8_t> check_is_root;
    std::vector<uint64_t> block_keys;

    // Shared publication lock held only while snapshotting metadata and opening file descriptors.
    std::vector<OpenedFile> opened;
    std::vector<std::string> reading_names;
    bool registered_reading = false;

    auto release_reading = [&]() {
        for (auto& f : opened) f.rf->close();
        if (!registered_reading) return;
        registered_reading = false;
        std::lock_guard<std::mutex> lk(mu_);
        for (const std::string& rn : reading_names) {
            auto it = reading_.find(rn);
            if (it != reading_.end() && --it->second <= 0) reading_.erase(it);
        }
        unlink_unread_locked();
        if (queue_.empty() && !busy_) gc_locked(0);
    };

    {
        std::shared_lock<std::shared_mutex> pub_lk(publish_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            Entry* ep = find_entry_locked(m);
            if (!ep) {
                error = "conversation disk store: no such entry";
                return false;
            }
            ep->used = ++clock_;
            job = ep->job;
            name = ep->name;
            entry_id = ep->id;
            head = ep->head;
            all_ids = ep->tokens;
            prompt_tokens = ep->prompt_tokens;
            checks = ep->checks;
            check_keys = ep->check_keys;
            check_is_root = ep->check_is_root;
            block_keys = ep->block_keys;
        }

        const int64_t P = m.tokens;
        if ((size_t) P > all_ids.size()) {
            error = "conversation disk store: match exceeds stored tokens";
            return false;
        }

        // Fast path: conversation is still queued in RAM (or currently being written by background thread).
        if (job) {
            const DiskConversationSnapshot& src = job->snap;
            const auto kept_idx = select_checkpoints(src.checkpoints);
            std::vector<int64_t> cp_pos;
            cp_pos.reserve(kept_idx.size());
            for (size_t idx : kept_idx) cp_pos.push_back(src.checkpoints[idx].pos);
            const CutPlan cut = plan_cut(cp_pos, P);
            if (P != (int64_t) src.tokens.size() && cut.live_cp < 0) {
                error = "conversation disk store: no checkpoint at queued match";
                return false;
            }
            auto read_src = [](const DiskByteSource& bs, std::vector<uint8_t>& dst) -> bool {
                dst.resize((size_t) bs.size);
                return bs.size == 0 || (bs.read && bs.read(0, dst.data(), bs.size));
            };
            const DiskByteSource& live_bs =
                cut.live_cp < 0 ? src.live_state : src.checkpoints[kept_idx[(size_t) cut.live_cp]].state;
            if (!read_src(live_bs, out.match_state)) {
                error = "conversation disk store: failed reading queued state";
                return false;
            }
            out.tokens.assign(src.tokens.begin(), src.tokens.begin() + (std::ptrdiff_t) P);
            out.prompt_tokens = std::min(src.prompt_tokens, P);
            if (cut.root_cp >= 0) {
                const auto& rcp = src.checkpoints[kept_idx[(size_t) cut.root_cp]];
                DiskRestoredCheckpoint rc;
                rc.pos = rcp.pos;
                rc.is_root = true;
                if (!read_src(rcp.state, rc.state)) {
                    error = "conversation disk store: failed reading queued root state";
                    return false;
                }
                out.checkpoints.push_back(std::move(rc));
            }
            if (cut.live_cp >= 0) {
                DiskRestoredCheckpoint mc;
                mc.pos = P;
                mc.is_root = src.checkpoints[kept_idx[(size_t) cut.live_cp]].is_root;
                mc.state = out.match_state;
                out.checkpoints.push_back(std::move(mc));
            }

            // Stream blocks: either directly from RAM snapshot or from already-on-disk existing_key file!
            const size_t block_bytes = (size_t) ((uint64_t) kDiskBlockCells * src.row_bytes);
            std::vector<uint8_t> tmp_buf;
            for (const auto& blk : src.blocks) {
                const int64_t c0 = blk.block_index * kDiskBlockCells;
                if (c0 >= P) break;
                const int64_t take_n = std::min<int64_t>(kDiskBlockCells, P - c0);
                if (blk.existing_key == 0) {
                    const uint8_t* ptr = blk.data.view ? blk.data.view(0, block_bytes) : nullptr;
                    if (!ptr) {
                        tmp_buf.resize(block_bytes);
                        if (!blk.data.read || !blk.data.read(0, tmp_buf.data(), block_bytes)) {
                            error = "conversation disk store: failed reading queued block";
                            return false;
                        }
                        ptr = tmp_buf.data();
                    }
                    if (!row_sink(c0, kDiskBlockCells, c0, take_n, ptr)) {
                        error = "conversation disk store: row sink refused queued block";
                        return false;
                    }
                } else {
                    // Existing block already on disk (pinned via job->pre_held).
                    const std::string bname = part_name(opts_.identity, 'b', blk.existing_key);
                    const std::string bpath = opts_.dir + "/" + bname;
                    ReadFileGuard rf(bpath);
                    uint64_t fsz = 0;
                    Header bh{};
                    std::vector<Section> btab;
                    std::vector<uint64_t> bhashes;
                    std::string why;
                    if (!rf.ok() || !file_size_native(bpath, fsz) || !read_index(rf.fd, fsz, bh, btab, bhashes, why) ||
                        bh.identity != opts_.identity || bh.file_kind != kBlockFile || bh.key != blk.existing_key ||
                        btab.size() != 1 || btab[0].kind != kSecBlockRows || btab[0].bytes != block_bytes) {
                        error = "conversation disk store: queued existing block check failed (" + why + ")";
                        return false;
                    }
                    const uint64_t want_pfx =
                        disk_prefix_key(src.tokens.data(), (size_t) (c0 + kDiskBlockCells), opts_.identity);
                    if (bh.prefix_key != want_pfx || bh.position != blk.block_index ||
                        compute_content_key(btab, bhashes, want_pfx) != blk.existing_key) {
                        error = "conversation disk store: queued existing block key mismatch";
                        return false;
                    }
                    tmp_buf.resize(block_bytes);
                    std::vector<ReadPart> rparts;
                    rparts.push_back({0, &btab[0], block_bytes,
                                      [&](uint64_t at, const uint8_t* p, uint64_t len) {
                                          std::memcpy(tmp_buf.data() + at, p, (size_t) len);
                                          return true;
                                      }});
                    uint64_t got = 0;
                    size_t bad = SIZE_MAX;
                    const ReadStatus st = read_parts({ReadSource{rf.fd, &bhashes}}, rparts, got, why, bad, read_bufs_);
                    if (st != ReadStatus::kDone) {
                        error = "conversation disk store: queued existing block read failed (" + why + ")";
                        return false;
                    }
                    if (!row_sink(c0, kDiskBlockCells, c0, take_n, tmp_buf.data())) {
                        error = "conversation disk store: row sink refused queued existing block";
                        return false;
                    }
                    if (c0 + kDiskBlockCells <= P) {
                        out.blocks.push_back({blk.block_index, want_pfx, blk.existing_key});
                    }
                }
            }
            for (const auto& sp : src.tail_spans) {
                if (sp.first >= P) continue;
                const int64_t take_n = std::min<int64_t>(sp.keep, P - sp.first);
                if (take_n <= 0) continue;
                const uint8_t* ptr = sp.data.view ? sp.data.view(0, sp.data.size) : nullptr;
                if (!ptr) {
                    tmp_buf.resize((size_t) sp.data.size);
                    if (!sp.data.read || !sp.data.read(0, tmp_buf.data(), sp.data.size)) {
                        error = "conversation disk store: failed reading queued tail";
                        return false;
                    }
                    ptr = tmp_buf.data();
                }
                if (!row_sink(sp.first, sp.count, sp.first, take_n, ptr)) {
                    error = "conversation disk store: row sink refused queued tail";
                    return false;
                }
            }
            std::lock_guard<std::mutex> lk(mu_);
            ++stats_.restored;
            return true;
        }

        // On-disk path: open & verify headers of manifest + needed state & block files under shared publish_mu_.
        const CutPlan cut = plan_cut(checks, P);
        if (P != head.n_tokens && cut.live_cp < 0) {
            error = "conversation disk store: no state at match";
            return false;
        }
        const int64_t n_blocks_need =
            head.block_cells > 0 ? std::min<int64_t>(head.n_blocks, (P + head.block_cells - 1) / head.block_cells) : 0;
        opened.reserve(3 + (size_t) std::max<int64_t>(0, n_blocks_need));

        auto fail_open = [&](const std::string& why, size_t bad_idx) {
            const std::string bad_part = bad_idx > 0 && bad_idx < opened.size() ? opened[bad_idx].name : "";
            for (auto& f : opened) f.rf->close();
            pub_lk.unlock();
            error = "conversation disk store: " + name + ": " + why;
            drop_read(name, entry_id, bad_part, error);
            return false;
        };

        auto open_one = [&](const std::string& fname, uint32_t kind, uint64_t key, std::string& why) -> bool {
            OpenedFile f;
            f.name = fname;
            const std::string path = opts_.dir + "/" + fname;
            f.rf = std::make_unique<ReadFileGuard>(path);
            uint64_t fsz = 0;
            const bool ok = f.rf->ok() && file_size_native(path, fsz) &&
                            read_index(f.rf->fd, fsz, f.h, f.table, f.hashes, why) &&
                            f.h.identity == opts_.identity && f.h.file_kind == kind && f.h.key == key;
            opened.push_back(std::move(f));
            if (!ok && why.empty()) why = "header verification failed";
            return ok;
        };

        auto open_part = [&](char kind, uint64_t key, int64_t pfx_tokens, int64_t position, std::string& why) -> bool {
            const std::string pname = part_name(opts_.identity, kind, key);
            if (!open_one(pname, kind == 'b' ? kBlockFile : kStateFile, key, why)) return false;
            const OpenedFile& f = opened.back();
            const uint64_t pfx = disk_prefix_key(all_ids.data(), (size_t) pfx_tokens, opts_.identity);
            if (f.h.prefix_key != pfx || f.h.position != position ||
                compute_content_key(f.table, f.hashes, pfx) != key) {
                why = "content/prefix key mismatch";
                return false;
            }
            return true;
        };

        std::string why;
        if (!open_one(name, kConvFile, head.key, why)) return fail_open(why, SIZE_MAX);
        if (std::memcmp(&opened[0].h, &head, sizeof head) != 0) return fail_open("manifest changed on disk", SIZE_MAX);

        if (cut.live_cp >= 0) {
            if (!open_part('s', check_keys[(size_t) cut.live_cp], checks[(size_t) cut.live_cp],
                           checks[(size_t) cut.live_cp], why)) {
                return fail_open(why, opened.size() - 1);
            }
        }
        if (cut.root_cp >= 0) {
            if (!open_part('s', check_keys[(size_t) cut.root_cp], checks[(size_t) cut.root_cp],
                           checks[(size_t) cut.root_cp], why)) {
                return fail_open(why, opened.size() - 1);
            }
        }
        for (int64_t b = 0; b < n_blocks_need; ++b) {
            if ((size_t) b >= block_keys.size()) return fail_open("missing block ref", SIZE_MAX);
            if (!open_part('b', block_keys[(size_t) b], (b + 1) * head.block_cells, b, why)) {
                return fail_open(why, opened.size() - 1);
            }
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            reading_names.reserve(opened.size());
            for (const auto& f : opened) {
                ++reading_[f.name];
                reading_names.push_back(f.name);
            }
            registered_reading = true;
        }
    }  // release publish_mu_ before reading payloads!

    // Ensure `reading_` registrations are ALWAYS released even if `row_sink` throws (e.g. KvFull / BasinKvBlockLost).
    struct ReadingGuard {
        const decltype(release_reading)& fn;
        ~ReadingGuard() noexcept { fn(); }
    } reading_guard{release_reading};

    // Now read states and stream KV blocks & tail spans while writers are unblocked!
    const int64_t P = m.tokens;
    const CutPlan cut = plan_cut(checks, P);
    uint64_t total_read_bytes = 0;

    auto fail_read = [&](const std::string& why, size_t bad_idx, bool is_fault) {
        const std::string bad_part = bad_idx > 0 && bad_idx < opened.size() ? opened[bad_idx].name : "";
        release_reading();
        error = "conversation disk store: " + name + ": " + why;
        if (is_fault) drop_read(name, entry_id, bad_part, error);
        return false;
    };

    // 1. Read live/match state and optional root checkpoint state.
    size_t cur_file = 1;
    std::vector<ReadPart> state_parts;
    std::vector<ReadSource> all_sources;
    all_sources.reserve(opened.size());
    for (const auto& f : opened) all_sources.push_back({f.rf->fd, &f.hashes});

    auto add_state_read = [&](size_t fidx, uint32_t want_kind, std::vector<uint8_t>& dst) -> bool {
        const Section* sec = nullptr;
        for (const Section& s : opened[fidx].table) {
            if (s.kind == want_kind) {
                if (sec != nullptr) return false;
                sec = &s;
            }
        }
        if (!sec || sec->bytes != head.state_bytes) return false;
        dst.resize((size_t) sec->bytes);
        state_parts.push_back({fidx, sec, sec->bytes,
                               [&dst](uint64_t off, const uint8_t* p, uint64_t n) {
                                   std::memcpy(dst.data() + off, p, (size_t) n);
                                   return true;
                               }});
        return true;
    };

    if (cut.live_cp < 0) {
        if (!add_state_read(0, kSecLiveState, out.match_state)) {
            return fail_read("missing live state section", SIZE_MAX, true);
        }
    } else {
        if (!add_state_read(cur_file, kSecState, out.match_state)) {
            return fail_read("invalid match state file", cur_file, true);
        }
        ++cur_file;
    }

    DiskRestoredCheckpoint root_cp;
    if (cut.root_cp >= 0) {
        root_cp.pos = checks[(size_t) cut.root_cp];
        root_cp.is_root = true;
        if (!add_state_read(cur_file, kSecState, root_cp.state)) {
            return fail_read("invalid root state file", cur_file, true);
        }
        ++cur_file;
    }

    {
        std::string why;
        size_t bad = SIZE_MAX;
        const ReadStatus st = read_parts(all_sources, state_parts, total_read_bytes, why, bad, read_bufs_);
        if (st != ReadStatus::kDone) return fail_read(why, bad, st == ReadStatus::kFault);
    }

    // 2. Stream each 4096-cell block file one block at a time into `row_sink` (bounded host RAM!).
    const size_t block_file_start = cur_file;
    const int64_t n_blocks_need =
        head.block_cells > 0 ? std::min<int64_t>(head.n_blocks, (P + head.block_cells - 1) / head.block_cells) : 0;
    const uint64_t expect_block_bytes = (uint64_t) head.block_cells * head.row_bytes;
    std::vector<uint8_t> block_buf;
    if (n_blocks_need > 0) block_buf.resize((size_t) expect_block_bytes);

    for (int64_t b = 0; b < n_blocks_need; ++b) {
        const size_t fidx = block_file_start + (size_t) b;
        const OpenedFile& bf = opened[fidx];
        const Section* bsec = nullptr;
        for (const Section& s : bf.table) {
            if (s.kind == kSecBlockRows) {
                bsec = &s;
                break;
            }
        }
        if (!bsec || bsec->bytes != expect_block_bytes) {
            return fail_read("block payload size mismatch", fidx, true);
        }
        std::vector<ReadPart> bp;
        bp.push_back({fidx, bsec, expect_block_bytes,
                      [&](uint64_t off, const uint8_t* p, uint64_t n) {
                          std::memcpy(block_buf.data() + off, p, (size_t) n);
                          return true;
                      }});
        std::string why;
        size_t bad = SIZE_MAX;
        const ReadStatus st = read_parts(all_sources, bp, total_read_bytes, why, bad, read_bufs_);
        if (st != ReadStatus::kDone) return fail_read(why, bad, st == ReadStatus::kFault);

        const int64_t c0 = b * head.block_cells;
        const int64_t take_n = std::min<int64_t>(head.block_cells, P - c0);
        if (!row_sink(c0, head.block_cells, c0, take_n, block_buf.data())) {
            return fail_read("row sink refused restored block", SIZE_MAX, false);
        }
        if (c0 + head.block_cells <= P) {
            out.blocks.push_back({b, bf.h.prefix_key, bf.h.key});
        }
    }

    // 3. Stream any trailing KV spans from the manifest file.
    std::vector<uint8_t> tail_buf;
    for (const Section& s : opened[0].table) {
        if (s.kind != kSecTailSpan) continue;
        const int64_t first = s.meta[0];
        const int64_t count = s.meta[1];
        const int64_t keep = s.meta[2];
        if (first < 0 || count <= 0 || keep <= 0 || keep > count || s.bytes != (uint64_t) count * head.row_bytes) {
            return fail_read("invalid tail span metadata", SIZE_MAX, true);
        }
        if (first >= P) continue;
        const int64_t take_n = std::min<int64_t>(keep, P - first);
        if (take_n <= 0) continue;
        tail_buf.resize((size_t) s.bytes);
        std::vector<ReadPart> tp;
        tp.push_back({0, &s, s.bytes,
                      [&](uint64_t off, const uint8_t* p, uint64_t n) {
                          std::memcpy(tail_buf.data() + off, p, (size_t) n);
                          return true;
                      }});
        std::string why;
        size_t bad = SIZE_MAX;
        const ReadStatus st = read_parts(all_sources, tp, total_read_bytes, why, bad, read_bufs_);
        if (st != ReadStatus::kDone) return fail_read(why, bad, st == ReadStatus::kFault);
        if (!row_sink(first, count, first, take_n, tail_buf.data())) {
            return fail_read("row sink refused restored tail", SIZE_MAX, false);
        }
    }

    out.tokens.assign(all_ids.begin(), all_ids.begin() + (std::ptrdiff_t) P);
    out.prompt_tokens = std::min(prompt_tokens, P);
    if (cut.root_cp >= 0) out.checkpoints.push_back(std::move(root_cp));
    if (cut.live_cp >= 0) {
        DiskRestoredCheckpoint mc;
        mc.pos = P;
        mc.is_root = (size_t) cut.live_cp < check_is_root.size() && check_is_root[(size_t) cut.live_cp] != 0;
        mc.state = out.match_state;
        out.checkpoints.push_back(std::move(mc));
    }

    std::vector<std::string> touched;
    touched.reserve(opened.size());
    for (const auto& f : opened) touched.push_back(f.name);
    release_reading();
    for (const std::string& fn : touched) touch_file_native(opts_.dir + "/" + fn);

    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.restored;
    stats_.read_bytes += total_read_bytes;
    return true;
}

// ------------------------------------------------------------------------------------------------ indexing & eviction

std::unique_ptr<DiskConversationStore::Entry> DiskConversationStore::make_entry(const DiskConversationSnapshot& snap,
                                                                                uint64_t key, const std::string& name,
                                                                                uint64_t bytes) const {
    auto e = std::make_unique<Entry>();
    e->key = key;
    e->name = name;
    e->bytes = bytes;
    e->mine = true;
    e->prompt_tokens = snap.prompt_tokens;
    e->tokens = snap.tokens;
    const auto kept = select_checkpoints(snap.checkpoints);
    e->checks.reserve(kept.size());
    e->check_is_root.reserve(kept.size());
    for (size_t idx : kept) {
        e->checks.push_back(snap.checkpoints[idx].pos);
        e->check_is_root.push_back(snap.checkpoints[idx].is_root ? 1 : 0);
    }
    return e;
}

std::vector<const DiskConversationStore::Entry*> DiskConversationStore::superseded_locked(const Entry& e) const {
    auto held_at = [&](const std::vector<int32_t>& old_ids, int64_t len) -> bool {
        if (len <= 0 || (size_t) len > e.tokens.size() || (size_t) len > old_ids.size()) return false;
        if (std::memcmp(old_ids.data(), e.tokens.data(), (size_t) len * sizeof(int32_t)) != 0) return false;
        if ((size_t) len == e.tokens.size()) return true;
        return std::find(e.checks.begin(), e.checks.end(), len) != e.checks.end();
    };
    std::vector<const Entry*> out;
    for (const auto& p : entries_) {
        const Entry& old = *p;
        if (!old.mine) continue;
        const bool same = old.key == e.key;
        int64_t deepest = 0;
        for (int64_t cp : old.checks) deepest = std::max(deepest, cp);
        if (deepest == 0) deepest = (int64_t) old.tokens.size();
        const bool superseded = !same && deepest > 0 && held_at(old.tokens, deepest);
        if (same || superseded) out.push_back(&old);
    }
    return out;
}

DiskConversationStore::Entry& DiskConversationStore::place_locked(std::unique_ptr<Entry> e) {
    ++revision_;
    e->used = ++clock_;
    e->id = ++next_id_;
    entries_.push_back(std::move(e));
    return *entries_.back();
}

void DiskConversationStore::supersede_locked(std::vector<const Entry*>& superseded, const Entry& e, bool own_file) {
    std::partition(superseded.begin(), superseded.end(), [&](const Entry* old) { return old->key == e.key; });
    for (const Entry* old : superseded) {
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].get() == old) {
                const bool same = old->key == e.key;
                if (!same) ++stats_.dropped;
                drop_locked(i, same && own_file);
                break;
            }
        }
    }
}

void DiskConversationStore::release_locked(const std::vector<std::string>& refs) {
    for (const std::string& r : refs) {
        auto it = parts_.find(r);
        if (it != parts_.end() && it->second.refs > 0) --it->second.refs;
    }
}

void DiskConversationStore::drop_locked(size_t index, bool keep_file) {
    ++revision_;
    Entry& e = *entries_[index];
    if (e.job) {
        auto it = std::find(queue_.begin(), queue_.end(), e.job);
        if (it != queue_.end()) {
            queue_bytes_ -= (*it)->ram_bytes;
            release_locked((*it)->pre_held);
            (*it)->pre_held.clear();
            queue_.erase(it);
        }
    } else {
        if (!keep_file) {
            if (reading_.count(e.name)) unlinked_.push_back(e.name);
            else remove_file_native(opts_.dir + "/" + e.name);
        }
        release_locked(e.refs);
    }
    entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
}

void DiskConversationStore::drop_read(const std::string& name, uint64_t entry_id, const std::string& bad_part,
                                      std::string& error) {
    if (!bad_part.empty()) error += " (" + bad_part + ")";
    std::lock_guard<std::mutex> lk(mu_);
    if (!bad_part.empty()) {
        if (!reading_.count(bad_part)) remove_file_native(opts_.dir + "/" + bad_part);
        parts_.erase(bad_part);
    }
    bool dropped_self = false;
    for (size_t i = 0; i < entries_.size();) {
        const Entry& e = *entries_[i];
        const bool is_self = e.name == name && e.id == entry_id && !e.job;
        const bool uses_bad =
            !bad_part.empty() && !e.job && std::find(e.refs.begin(), e.refs.end(), bad_part) != e.refs.end();
        if (is_self || uses_bad) {
            dropped_self = dropped_self || is_self;
            drop_locked(i);
            ++stats_.dropped;
            continue;
        }
        ++i;
    }
    if (!dropped_self) ++stats_.dropped;
    gc_locked(0);
}

void DiskConversationStore::unlink_unread_locked() {
    for (size_t i = 0; i < unlinked_.size();) {
        const std::string& nm = unlinked_[i];
        const auto again =
            std::find_if(entries_.begin(), entries_.end(), [&](const auto& e) { return e->name == nm; });
        if (reading_.count(nm) || (again != entries_.end() && (*again)->job)) {
            ++i;
            continue;
        }
        if (again == entries_.end()) remove_file_native(opts_.dir + "/" + nm);
        unlinked_.erase(unlinked_.begin() + (std::ptrdiff_t) i);
    }
}

void DiskConversationStore::gc_locked(int64_t min_age) {
    const int64_t now = min_age > 0 ? unix_time_now() : 0;
    for (auto it = parts_.begin(); it != parts_.end();) {
        if (it->second.refs > 0 || reading_.count(it->first) || (min_age > 0 && now - it->second.mtime < min_age)) {
            ++it;
            continue;
        }
        const std::string path = opts_.dir + "/" + it->first;
        uint64_t sz = 0;
        if (remove_file_native(path) || !file_size_native(path, sz)) {
            it = parts_.erase(it);
        } else {
            ++it;
        }
    }
}

void DiskConversationStore::evict_locked() {
    auto total = [&]() -> uint64_t {
        uint64_t t = 0;
        for (const auto& e : entries_) {
            if (!e->job) t += e->bytes;
        }
        for (const auto& [n, p] : parts_) {
            if (p.refs > 0 || !reading_.count(n)) t += p.bytes;
        }
        return t;
    };
    uint64_t have = total();
    if (have > opts_.budget_bytes) {
        gc_locked(0);
        have = total();
    }
    while (have > opts_.budget_bytes) {
        size_t victim = SIZE_MAX;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (!entries_[i]->job && (victim == SIZE_MAX || entries_[i]->used < entries_[victim]->used)) {
                victim = i;
            }
        }
        if (victim == SIZE_MAX) break;
        drop_locked(victim);
        gc_locked(0);
        ++stats_.evicted;
        have = total();
    }
}

// ------------------------------------------------------------------------------------------------ writing

uint64_t DiskConversationStore::free_space_bytes() const {
    if (test_space_override_) {
        if (auto v = test_space_override_()) return *v;
    }
    return disk_free_native(opts_.dir);
}

bool DiskConversationStore::within_budget(uint64_t bytes) const {
    if (bytes <= opts_.budget_bytes) return true;
    if (!over_said_.exchange(true)) {
        log_warn("conversation of %llu MiB not written: exceeds disk budget %llu MiB",
                 (unsigned long long) (bytes >> 20), (unsigned long long) (opts_.budget_bytes >> 20));
    }
    return false;
}

bool DiskConversationStore::within_queue(uint64_t bytes, uint64_t queue_cap) const {
    if (bytes <= queue_cap) return true;
    if (!queue_said_.exchange(true)) {
        log_warn("conversation of %llu MiB not queued: exceeds disk queue cap %llu MiB",
                 (unsigned long long) (bytes >> 20), (unsigned long long) (queue_cap >> 20));
    }
    return false;
}

uint64_t DiskConversationStore::queued_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return queue_bytes_ + writing_bytes_;
}

bool DiskConversationStore::takes(uint64_t bytes, uint64_t queue_cap) const {
    return open_.load(std::memory_order_acquire) && disk_queue_takes(queued_bytes(), bytes, queue_cap);
}

bool DiskConversationStore::fits(uint64_t bytes, uint64_t queue_cap) const {
    if (!open_.load(std::memory_order_acquire) || !within_budget(bytes) || !within_queue(bytes, queue_cap)) {
        return false;
    }
    const uint64_t queued = queued_bytes();
    const uint64_t free_b = free_space_bytes();
    const uint64_t floor = opts_.space_floor_bytes;
    const bool room = free_b >= floor && queued <= free_b - floor && bytes <= free_b - floor - queued;
    if (!room && !full_said_.exchange(true)) {
        log_warn("%s has %.2f GiB free; skipping disk park (need %.2f GiB + %.2f GiB floor)", opts_.dir.c_str(),
                 (double) free_b / 1073741824.0, (double) bytes / 1073741824.0, (double) floor / 1073741824.0);
    } else if (room && full_said_.exchange(false)) {
        log_warn("%s has room again", opts_.dir.c_str());
    }
    return room;
}

bool DiskConversationStore::may_take(uint64_t bytes) const {
    return open_.load(std::memory_order_acquire) && bytes <= opts_.budget_bytes &&
           fits(bytes, std::numeric_limits<uint64_t>::max());
}

bool DiskConversationStore::put(DiskConversationSnapshot&& snap, uint64_t queue_cap) {
    if (!open_.load(std::memory_order_acquire) || !checkpoints_valid(snap)) return false;
    const uint64_t est_bytes = snap.estimated_bytes();
    const uint64_t ram_bytes = snap.resident_ram_bytes();
    if (!fits(est_bytes, queue_cap)) return false;

    const uint64_t key = disk_prefix_key(snap.tokens.data(), snap.tokens.size(), opts_.identity);
    const std::string name = conv_name(opts_.identity, key);

    auto job = std::make_shared<Job>();
    job->key = key;
    job->name = name;
    job->est_bytes = est_bytes;
    job->ram_bytes = ram_bytes;

    std::unique_lock<std::mutex> lk(mu_);
    const uint64_t queued = queue_bytes_ + writing_bytes_;
    if (!disk_queue_takes(queued, ram_bytes, queue_cap)) {
        lk.unlock();
        log_warn("conversation (%zu tokens, %llu MiB) skipped: queue holds %llu / %llu MiB", snap.tokens.size(),
                 (unsigned long long) (ram_bytes >> 20), (unsigned long long) (queued >> 20),
                 (unsigned long long) (queue_cap >> 20));
        return false;
    }

    // Verify & pin any existing_key blocks before queueing so GC/eviction cannot remove them while queued.
    std::vector<std::string> pinned;
    for (const auto& blk : snap.blocks) {
        if (blk.existing_key == 0) continue;
        const std::string bname = part_name(opts_.identity, 'b', blk.existing_key);
        auto it = parts_.find(bname);
        if (it == parts_.end() || it->second.bytes == 0) {
            release_locked(pinned);
            return false;  // caller will re-capture missing block
        }
        ++it->second.refs;
        pinned.push_back(bname);
    }

    job->snap = std::move(snap);
    job->pre_held = std::move(pinned);

    auto fresh = make_entry(job->snap, key, name, est_bytes);
    entries_.reserve(entries_.size() + 1);
    // While queued, only drop a duplicate still-queued job of the exact same key; on-disk entries stay
    // intact until writer_loop() atomically renames and publishes the new manifest (Basalt 166e4f38 / 17009310).
    for (size_t i = 0; i < entries_.size();) {
        if (entries_[i]->mine && entries_[i]->job && entries_[i]->key == key) {
            drop_locked(i, true);
        } else {
            ++i;
        }
    }
    Entry& e = place_locked(std::move(fresh));
    e.job = job;
    queue_.push_back(job);
    queue_bytes_ += ram_bytes;
    cv_.notify_all();
    return true;
}

bool DiskConversationStore::write_now(Job& job, const DiskConversationSnapshot& snap, uint64_t& wrote,
                                      uint64_t& whole, std::string& error, std::string* staged,
                                      const std::function<void()>& progress) {
    const uint64_t free_b = free_space_bytes();
    const uint64_t floor = opts_.space_floor_bytes;
    if (free_b >= floor && job.est_bytes <= free_b - floor) {
        return write_job(job, snap, wrote, whole, error, staged, progress);
    }
    char msg[256];
    std::snprintf(msg, sizeof msg, "%s has %.2f GiB free (need %.2f GiB + %.2f GiB floor)", opts_.dir.c_str(),
                  (double) free_b / 1073741824.0, (double) job.est_bytes / 1073741824.0, (double) floor / 1073741824.0);
    error = msg;
    return false;
}

bool DiskConversationStore::write_job(Job& job, const DiskConversationSnapshot& snap, uint64_t& wrote,
                                      uint64_t& whole, std::string& error, std::string* staged,
                                      const std::function<void()>& progress) {
    const int64_t n_ids = (int64_t) snap.tokens.size();
    const int delay_ms = test_write_delay_ms_.load(std::memory_order_relaxed);
    DiskAlignedBuf stage(kDiskWriteChunk);
    if (!stage) {
        error = "no write staging buffer";
        return false;
    }

    // Helper: write a content-addressed part file (block or state), deduplicating if already present.
    auto write_part = [&](char kind, Srcs& srcs, Header h, uint64_t& out_key) -> bool {
        number_hashes(srcs);
        std::vector<uint64_t> hashes;
        if (!hash_srcs(srcs, stage, hashes)) {
            error = "cannot hash snapshot payload";
            return false;
        }
        out_key = compute_content_key(extract_table(srcs), hashes, h.prefix_key);
        const std::string name = part_name(opts_.identity, kind, out_key);
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = parts_.find(name);
            job.held.push_back(name);
            if (it != parts_.end()) {
                ++it->second.refs;
                whole += it->second.bytes;
                if (kind == 'b') ++stats_.blocks_deduped;
                else ++stats_.states_deduped;
                return true;
            }
            PartFile& p = parts_[name];
            p.refs = 1;
            p.mtime = unix_time_now();
            p.is_block = (kind == 'b');
        }
        h.identity = opts_.identity;
        h.key = out_key;
        h.row_bytes = snap.row_bytes;
        h.state_bytes = snap.state_bytes;
        uint64_t file_bytes = 0;
        const std::string path = opts_.dir + "/" + name;
        const std::string tmp = make_temp_path(path);

        // Partial-write / exception cleanup (Basalt 56d22638): release reservation on ANY failure or bad_alloc!
        auto rollback_part = [&]() {
            remove_file_native(tmp);
            std::lock_guard<std::mutex> lk(mu_);
            parts_.erase(name);
            if (!job.held.empty() && job.held.back() == name) job.held.pop_back();
        };

        bool placed = false;
        try {
            placed = write_container(tmp, h, srcs, &hashes, stage, file_bytes, error, progress, delay_ms) &&
                     rename_replace_native(tmp, path);
            if (!placed && error.empty()) error = "cannot rename " + tmp;
        } catch (const std::bad_alloc&) {
            rollback_part();
            throw;
        } catch (...) {
            rollback_part();
            throw;
        }
        if (!placed) {
            rollback_part();
            return false;
        }
        wrote += file_bytes;
        whole += file_bytes;
        {
            std::lock_guard<std::mutex> lk(mu_);
            parts_[name].bytes = file_bytes;
            if (kind == 'b') ++stats_.blocks_written;
            else ++stats_.states_written;
        }
        return true;
    };

    // 1. Write (or deduplicate) 4096-cell KV block files.
    job.block_keys.clear();
    job.block_keys.reserve(snap.blocks.size());
    for (const auto& blk : snap.blocks) {
        if (blk.existing_key != 0) {
            const std::string bname = part_name(opts_.identity, 'b', blk.existing_key);
            std::lock_guard<std::mutex> lk(mu_);
            auto it = parts_.find(bname);
            if (it == parts_.end() || it->second.bytes == 0) {
                error = "referenced existing block missing";
                return false;
            }
            ++it->second.refs;
            job.held.push_back(bname);
            whole += it->second.bytes;
            ++stats_.blocks_deduped;
            job.block_keys.push_back(blk.existing_key);
            continue;
        }
        Srcs srcs;
        add_sec(srcs, kSecBlockRows, 0, blk.data.size, blk.data, 0);
        Header h{};
        h.file_kind = kBlockFile;
        h.prefix_key = disk_prefix_key(snap.tokens.data(), (size_t) ((blk.block_index + 1) * kDiskBlockCells),
                                       opts_.identity);
        h.block_cells = kDiskBlockCells;
        h.position = blk.block_index;
        uint64_t bkey = 0;
        if (!write_part('b', srcs, h, bkey)) return false;
        job.block_keys.push_back(bkey);
    }

    // 2. Write (or deduplicate) root + last-3-turn checkpoint state files.
    const auto kept_cps = select_checkpoints(snap.checkpoints);
    job.check_keys.clear();
    job.check_keys.reserve(kept_cps.size());
    for (size_t idx : kept_cps) {
        const auto& cp = snap.checkpoints[idx];
        Srcs srcs;
        add_sec(srcs, kSecState, 0, cp.state.size, cp.state, 0);
        Header h{};
        h.file_kind = kStateFile;
        h.prefix_key = disk_prefix_key(snap.tokens.data(), (size_t) cp.pos, opts_.identity);
        h.position = cp.pos;
        uint64_t skey = 0;
        if (!write_part('s', srcs, h, skey)) return false;
        job.check_keys.push_back(skey);
    }

    // 3. Stage the conversation manifest file.
    Srcs srcs;
    srcs.reserve(4 + kept_cps.size() + snap.tail_spans.size());
    add_sec(srcs, kSecIds, 0, snap.tokens.size() * sizeof(int32_t),
            DiskByteSource::from_raw(snap.tokens.data(), snap.tokens.size() * sizeof(int32_t)));
    add_sec(srcs, kSecBlockRefs, 0, job.block_keys.size() * sizeof(uint64_t),
            DiskByteSource::from_raw(job.block_keys.data(), job.block_keys.size() * sizeof(uint64_t)));

    bool live_checked = false;
    for (size_t j = 0; j < kept_cps.size(); ++j) {
        const auto& cp = snap.checkpoints[kept_cps[j]];
        Section& s = add_sec(srcs, kSecCheck, (uint32_t) j, 0);
        s.meta[0] = cp.pos;
        s.meta[1] = (int64_t) job.check_keys[j];
        s.meta[2] = cp.is_root ? 1 : 0;
        if (cp.pos == n_ids) live_checked = true;
    }
    if (!live_checked) {
        add_sec(srcs, kSecLiveState, 0, snap.live_state.size, snap.live_state, 0);
    }
    for (size_t i = 0; i < snap.tail_spans.size(); ++i) {
        const auto& sp = snap.tail_spans[i];
        Section& s = add_sec(srcs, kSecTailSpan, (uint32_t) i, sp.data.size, sp.data, 0);
        s.meta[0] = sp.first;
        s.meta[1] = sp.count;
        s.meta[2] = sp.keep;
    }

    Header h{};
    h.file_kind = kConvFile;
    h.identity = opts_.identity;
    h.key = job.key;
    h.prefix_key = job.key;
    h.row_bytes = snap.row_bytes;
    h.state_bytes = snap.state_bytes;
    h.n_tokens = n_ids;
    h.prompt_tokens = snap.prompt_tokens;
    h.n_checks = (int64_t) kept_cps.size();
    h.block_cells = snap.blocks.empty() ? 0 : kDiskBlockCells;
    h.n_blocks = (int64_t) job.block_keys.size();

    uint64_t conv_bytes = 0;
    const std::string path = opts_.dir + "/" + job.name;
    const std::string tmp = make_temp_path(path);
    if (!write_container(tmp, h, srcs, nullptr, stage, conv_bytes, error, progress, delay_ms)) return false;

    if (staged) {
        *staged = tmp;
    } else if (!rename_replace_native(tmp, path)) {
        remove_file_native(tmp);
        error = "cannot rename " + tmp;
        return false;
    }
    wrote += conv_bytes;
    whole += conv_bytes;
    return true;
}

bool DiskConversationStore::write(const DiskConversationSnapshot& snap, std::string& error,
                                  const std::function<void()>& progress) try {
    error.clear();
    if (!open_.load(std::memory_order_acquire) || !checkpoints_valid(snap)) {
        error = "conversation disk store: invalid snapshot";
        return false;
    }

    Job job;
    job.key = disk_prefix_key(snap.tokens.data(), snap.tokens.size(), opts_.identity);
    job.name = conv_name(opts_.identity, job.key);
    job.est_bytes = snap.estimated_bytes();
    if (job.est_bytes > opts_.budget_bytes) {
        char msg[160];
        std::snprintf(msg, sizeof msg, "conversation disk store: %.2f MiB exceeds %.2f MiB budget",
                      (double) job.est_bytes / 1048576.0, (double) opts_.budget_bytes / 1048576.0);
        error = msg;
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        ++direct_waiting_;
    }
    std::unique_lock<std::timed_mutex> wl(write_mu_, std::defer_lock);
    while (!wl.try_lock_for(std::chrono::milliseconds(200))) {
        if (progress) progress();
    }
    uint64_t rev0 = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        --direct_waiting_;
        rev0 = revision_;
    }

    std::string staged;
    struct EndGuard {
        DiskConversationStore& st;
        Job& job;
        const std::string& staged;
        bool published = false;
        ~EndGuard() {
            try {
                if (!published && !staged.empty()) remove_file_native(staged);
            } catch (const std::bad_alloc&) {
            }
            std::lock_guard<std::mutex> lk(st.mu_);
            if (!published) {
                st.release_locked(job.held);
                ++st.stats_.dropped;
            }
            try {
                if (st.queue_.empty()) st.gc_locked(0);
                st.unlink_unread_locked();
            } catch (const std::bad_alloc&) {
            }
            st.cv_.notify_all();
        }
    } end{*this, job, staged, false};

    uint64_t wrote = 0;
    uint64_t whole = 0;
    uint64_t file_bytes = 0;
    std::string why;
    Header head{};
    std::vector<Section> table;

    bool ok = write_now(job, snap, wrote, whole, why, &staged, progress);
    if (ok) {
        ReadFileGuard rf(staged);
        std::vector<uint64_t> hashes;
        ok = rf.ok() && file_size_native(staged, file_bytes) && read_index(rf.fd, file_bytes, head, table, hashes, why);
        if (!ok && why.empty()) why = "cannot verify staged manifest";
    }

    // Index-before-rename (Basalt 166e4f38): ALL index allocations happen BEFORE rename_replace!
    std::unique_ptr<Entry> fresh;
    if (ok) {
        fresh = make_entry(snap, job.key, job.name, file_bytes);
        fresh->head = head;
        fresh->table = std::move(table);
        fresh->block_keys = std::move(job.block_keys);
        fresh->check_keys = std::move(job.check_keys);
    }

    std::unique_lock<std::shared_mutex> pub_lk(publish_mu_);
    std::lock_guard<std::mutex> lk(mu_);
    stats_.written_bytes += wrote;

    if (ok && rev0 != revision_) {
        ok = false;
        why = "index changed during write";
    }

    std::vector<const Entry*> superseded;
    if (ok) {
        superseded = superseded_locked(*fresh);
        entries_.reserve(entries_.size() + 1);

        // Strict fits()-before-evict (Basalt 17009310): verify exact on-disk size fits budget BEFORE rename/eviction!
        std::vector<std::string> uniq = job.held;
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        uint64_t kept_bytes = file_bytes;
        for (const std::string& nm : uniq) {
            auto it = parts_.find(nm);
            if (it != parts_.end()) kept_bytes += it->second.bytes;
        }
        if (kept_bytes > opts_.budget_bytes) {
            char msg[160];
            std::snprintf(msg, sizeof msg, "on-disk files (%.2f MiB) exceed %.2f MiB budget",
                          (double) kept_bytes / 1048576.0, (double) opts_.budget_bytes / 1048576.0);
            ok = false;
            why = msg;
        }
    }

    // Optional test fault hook fired AFTER index build and BEFORE rename!
    if (ok && test_fail_before_rename_) test_fail_before_rename_();

    if (ok && !rename_replace_native(staged, opts_.dir + "/" + job.name)) {
        ok = false;
        why = "cannot replace " + job.name;
    }

    if (ok) {
        // From here to place_locked: ZERO allocations!
        fresh->refs = std::move(job.held);
        Entry& e = place_locked(std::move(fresh));
        const uint64_t entry_id = e.id;
        end.published = true;
        ++stats_.written;
        over_said_.store(false, std::memory_order_relaxed);
        queue_said_.store(false, std::memory_order_relaxed);
        stats_.whole_bytes += whole;
        try {
            supersede_locked(superseded, e, true);
            evict_locked();
        } catch (const std::bad_alloc&) {
        }
        ok = std::any_of(entries_.begin(), entries_.end(), [&](const auto& k) { return k->id == entry_id; });
        if (!ok) why = "evicted immediately by budget";
    }
    if (!ok) error = "conversation disk store: " + why;
    return ok;
} catch (const std::bad_alloc&) {
    error = "conversation disk store: allocation failed";
    return false;
}

void DiskConversationStore::writer_loop() {
    for (;;) {
        std::shared_ptr<Job> job;
        std::unique_lock<std::timed_mutex> wl(write_mu_, std::defer_lock);
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || (!queue_.empty() && direct_waiting_ == 0); });
            if (queue_.empty()) return;
            lk.unlock();
            wl.lock();
            lk.lock();
            if (queue_.empty()) {
                idle_.notify_all();
                continue;
            }
            if (direct_waiting_ > 0 && !stop_) continue;
            job = std::move(queue_.front());
            queue_.pop_front();
            queue_bytes_ -= job->ram_bytes;
            writing_bytes_ = job->ram_bytes;
            busy_ = true;
        }

        std::string why;
        std::string staged;
        uint64_t wrote = 0;
        uint64_t whole = 0;
        bool ok = false;
        try {
            ok = write_now(*job, job->snap, wrote, whole, why, &staged, {});
        } catch (const std::bad_alloc&) {
            ok = false;
            why = "allocation failed during async write";
        } catch (const std::exception& ex) {
            ok = false;
            why = ex.what();
        }

        // Verify staged manifest before acquiring publication lock.
        Header head{};
        std::vector<Section> table;
        uint64_t file_bytes = 0;
        if (ok) {
            ReadFileGuard rf(staged);
            std::vector<uint64_t> hashes;
            std::string why2;
            ok = rf.ok() && file_size_native(staged, file_bytes) &&
                 read_index(rf.fd, file_bytes, head, table, hashes, why2);
            if (!ok) why = why2.empty() ? "cannot verify staged async manifest" : why2;
        }

        {
            std::unique_lock<std::shared_mutex> pub_lk(publish_mu_);
            std::unique_lock<std::mutex> lk(mu_);
            writing_bytes_ = 0;
            stats_.written_bytes += wrote;
            // Release pre_held refs now that write_job either moved refs into job->held or failed.
            release_locked(job->pre_held);
            job->pre_held.clear();

            Entry* mine = nullptr;
            size_t mine_idx = SIZE_MAX;
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (entries_[i]->job == job) {
                    mine = entries_[i].get();
                    mine_idx = i;
                    break;
                }
            }

            if (mine == nullptr) {
                if (!staged.empty()) remove_file_native(staged);
                release_locked(job->held);
            } else {
                // Compute superseded entries & check exact on-disk budget BEFORE rename/evict (166e4f38 / 17009310)!
                std::vector<const Entry*> superseded;
                if (ok) {
                    try {
                        for (const auto& p : entries_) {
                            if (p.get() == mine) continue;
                            const Entry& old = *p;
                            if (!old.mine || old.job) continue;
                            const bool same = old.key == mine->key;
                            int64_t deepest = 0;
                            for (int64_t cp : old.checks) deepest = std::max(deepest, cp);
                            if (deepest == 0) deepest = (int64_t) old.tokens.size();
                            const bool sub =
                                !same && deepest > 0 && (size_t) deepest <= mine->tokens.size() &&
                                (size_t) deepest <= old.tokens.size() &&
                                std::memcmp(old.tokens.data(), mine->tokens.data(), (size_t) deepest * sizeof(int32_t)) ==
                                    0 &&
                                ((size_t) deepest == mine->tokens.size() ||
                                 std::find(mine->checks.begin(), mine->checks.end(), deepest) != mine->checks.end());
                            if (same || sub) superseded.push_back(&old);
                        }
                        std::vector<std::string> uniq = job->held;
                        std::sort(uniq.begin(), uniq.end());
                        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
                        uint64_t kept_bytes = file_bytes;
                        for (const std::string& nm : uniq) {
                            auto it = parts_.find(nm);
                            if (it != parts_.end()) kept_bytes += it->second.bytes;
                        }
                        if (kept_bytes > opts_.budget_bytes) {
                            ok = false;
                            why = "on-disk files exceed disk budget";
                        }
                    } catch (const std::bad_alloc&) {
                        ok = false;
                        why = "allocation failed preparing async publish";
                    }
                }
                if (ok && test_fail_before_rename_) {
                    try {
                        test_fail_before_rename_();
                    } catch (const std::bad_alloc&) {
                        ok = false;
                        why = "allocation failed before rename";
                    }
                }
                if (ok && !rename_replace_native(staged, opts_.dir + "/" + job->name)) {
                    ok = false;
                    why = "cannot replace " + job->name;
                }
                if (ok) {
                    mine->head = head;
                    mine->table = std::move(table);
                    mine->bytes = file_bytes;
                    mine->block_keys = std::move(job->block_keys);
                    mine->check_keys = std::move(job->check_keys);
                    mine->refs = std::move(job->held);
                    mine->job.reset();
                    ++stats_.written;
                    over_said_.store(false, std::memory_order_relaxed);
                    queue_said_.store(false, std::memory_order_relaxed);
                    stats_.whole_bytes += whole;
                    try {
                        supersede_locked(superseded, *mine, true);
                    } catch (const std::bad_alloc&) {
                    }
                } else {
                    if (!staged.empty()) remove_file_native(staged);
                    log_warn("async write dropped (%s)", why.c_str());
                    entries_.erase(entries_.begin() + (std::ptrdiff_t) mine_idx);
                    release_locked(job->held);
                    ++stats_.dropped;
                }
            }
            if (queue_.empty()) gc_locked(0);
            evict_locked();
            unlink_unread_locked();
        }

        // Release detached snapshot RAM BEFORE waking flush() callers!
        job.reset();

        {
            std::lock_guard<std::mutex> lk(mu_);
            busy_ = false;
            idle_.notify_all();
        }
    }
}

void DiskConversationStore::flush(const std::function<void()>& waiting) {
    if (!open_.load(std::memory_order_acquire)) return;
    std::unique_lock<std::mutex> lk(mu_);
    while (!idle_.wait_for(lk, std::chrono::milliseconds(100), [&] { return queue_.empty() && !busy_; })) {
        if (!waiting) continue;
        lk.unlock();
        waiting();
        lk.lock();
    }
}

bool DiskConversationStore::flush_for(std::chrono::milliseconds timeout) {
    if (!open_.load(std::memory_order_acquire)) return true;
    std::unique_lock<std::mutex> lk(mu_);
    if (queue_.empty() && !busy_) return true;
    if (timeout.count() <= 0) return false;
    return idle_.wait_for(lk, timeout, [&] { return queue_.empty() && !busy_; });
}

DiskStoreStats DiskConversationStore::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    DiskStoreStats s = stats_;
    s.files = 0;
    s.block_files = 0;
    s.state_files = 0;
    s.bytes = 0;
    s.queued_bytes = queue_bytes_ + writing_bytes_;
    for (const auto& e : entries_) {
        if (e->mine) {
            ++s.files;
            if (!e->job) s.bytes += e->bytes;
        }
    }
    for (const auto& [n, p] : parts_) {
        (void) n;
        s.bytes += p.bytes;
        if (p.is_block) ++s.block_files;
        else ++s.state_files;
    }
    return s;
}

void DiskConversationStore::set_test_fail_before_rename(std::function<void()> fn) {
    std::lock_guard<std::mutex> lk(mu_);
    test_fail_before_rename_ = std::move(fn);
}

void DiskConversationStore::set_test_space_override(std::function<std::optional<uint64_t>()> fn) {
    std::lock_guard<std::mutex> lk(mu_);
    test_space_override_ = std::move(fn);
}

void DiskConversationStore::set_test_write_chunk_delay_ms(int ms) {
    test_write_delay_ms_.store(std::max(0, ms), std::memory_order_relaxed);
}

}  // namespace strata::poly
