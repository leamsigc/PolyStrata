#include "cold_lut_cache.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <new>
#include <stdexcept>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::poly {
namespace fs = std::filesystem;
namespace {
constexpr char magic[] = "TMACLUT1";
constexpr char complete[] = "LUT-DONE";
// Isolate metadata and each expert on all supported page sizes. Checking the trailer, locking
// or dropping a cold expert must never fault a neighbour's weights into the working set.
constexpr size_t page = 65536;
size_t page_round(size_t n) {
    if (n > SIZE_MAX - (page - 1)) throw std::length_error("cold LUT layout too large");
    return (n + page - 1) & ~(page - 1);
}

uint32_t format_id(quant::TmacFormat f) {
    return uint32_t(f.bits | (f.group_size << 8) | (int(f.has_bias) << 16));
}

// Explicit little-endian fields, independent of compiler struct padding.
// Bump the version when changing the packer or disk representation.
struct Header {
    std::vector<uint8_t> bytes;
    std::vector<size_t> offsets, strides;
    size_t file_size;
    std::string tag;
    void field(uint64_t v) {
        for (int i = 0; i < 8; ++i) bytes.push_back(uint8_t(v >> (8 * i)));
    }
    Header(const ColdLutLayout& l, uint64_t fingerprint) {
        const auto mode = quant::tmac_format_for(quant::Type::F32, l.q2);
        tag = l.q2 ? "q2_g" + std::to_string(mode.group_size) + (mode.has_bias ? "_aff" : "_sym") : "lut";
        bytes.insert(bytes.end(), magic, magic + 8);
        field(1);
        field(fingerprint);
        field(l.layers.size());
        field(l.experts);
        field(l.embd);
        field(l.ff);
        field(l.q2);
        field(l.q2 ? format_id(mode) : 0);
        for (const ColdLutLayer& layer : l.layers) {
            for (auto t : layer.types) field(t);
            for (auto f : layer.formats) field(format_id(f));
            for (auto b : layer.bytes) field(b);
        }
        size_t at = page_round(bytes.size() + 8);
        for (const ColdLutLayer& layer : l.layers) {
            offsets.push_back(at);
            const size_t stride = page_round(layer.packed());
            strides.push_back(stride);
            at = saturating_add_sz(at, saturating_mul_sz(size_t(l.experts), stride));
        }
        if (at > SIZE_MAX - 8) throw std::length_error("cold LUT file too large");
        file_size = at + 8;
        field(file_size);
        uint64_t hash = 14695981039346656037ull;
        for (uint8_t b : bytes) hash = (hash ^ b) * 1099511628211ull;
        char suffix[18];
        std::snprintf(suffix, sizeof suffix, ".%016llx", (unsigned long long)hash);
        tag += suffix;
        bytes.resize(page_round(bytes.size()), 0);
    }
};

std::unique_ptr<ColdLutMapping> map_valid(const fs::path& path, const Header& header) {
    auto m = std::make_unique<ColdLutMapping>();
#ifdef _WIN32
    HANDLE f = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) return {};
    LARGE_INTEGER size;
    HANDLE map = nullptr;
    if (GetFileSizeEx(f, &size) && uint64_t(size.QuadPart) == header.file_size)
        map = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (map) {
        m->data = static_cast<const uint8_t*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
        CloseHandle(map);
    }
    CloseHandle(f);
#else
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return {};
    struct stat st{};
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && uint64_t(st.st_size) == header.file_size) {
        void* p = mmap(nullptr, header.file_size, PROT_READ, MAP_SHARED, fd, 0);
        if (p != MAP_FAILED) {
#if defined(__linux__) && defined(MADV_NOHUGEPAGE)
            (void) madvise(p, header.file_size, MADV_NOHUGEPAGE);
#endif
            m->data = static_cast<const uint8_t*>(p);
        }
    }
    close(fd);
#endif
    m->size = header.file_size;
    if (!m->data || std::memcmp(m->data, header.bytes.data(), header.bytes.size()) != 0 ||
        std::memcmp(m->data + m->size - 8, complete, 8) != 0) return {};
    m->offsets = header.offsets;
    m->strides = header.strides;
    return m;
}

struct TempFile {
    fs::path path;
    FILE* file = nullptr;
    explicit TempFile(const fs::path& dest) {
        static std::atomic<unsigned> sequence{0};
#ifdef _WIN32
        const auto pid = GetCurrentProcessId();
#else
        const auto pid = getpid();
#endif
        do {
            path = dest;
            path += ".tmp." + std::to_string(pid) + "." + std::to_string(sequence++);
#ifdef _WIN32
            _wfopen_s(&file, path.c_str(), L"wbx");
#else
            int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
            if (fd >= 0) {
                file = fdopen(fd, "wb");
                if (!file) { close(fd); unlink(path.c_str()); throw std::runtime_error("cannot open cache stream"); }
            }
#endif
        } while (!file && errno == EEXIST);
        if (!file) throw std::system_error(errno, std::generic_category(), "creating temporary cache");
    }
    ~TempFile() {
        if (file) std::fclose(file);
        if (!path.empty()) { std::error_code ec; fs::remove(path, ec); }
    }
    void write(const void* p, size_t n) {
        if (std::fwrite(p, 1, n, file) != n) throw std::system_error(errno, std::generic_category(), "writing cache");
    }
    void publish(const fs::path& dest) {
        if (std::fflush(file) != 0) throw std::system_error(errno, std::generic_category(), "flushing cache");
#ifdef _WIN32
        if (_commit(_fileno(file)) != 0)
#else
        if (fsync(fileno(file)) != 0)
#endif
            throw std::system_error(errno, std::generic_category(), "syncing cache");
        const int rc = std::fclose(file);
        file = nullptr;
        if (rc) throw std::system_error(errno, std::generic_category(), "closing cache");
#ifdef _WIN32
        if (!MoveFileExW(path.c_str(), dest.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            throw std::system_error(int(GetLastError()), std::system_category(), "publishing cache");
#else
        fs::rename(path, dest);
#endif
        path.clear();
    }
};
} // namespace

ColdLutMapping::~ColdLutMapping() {
    if (!data) return;
#ifdef _WIN32
    UnmapViewOfFile(data);
#else
    munmap(const_cast<uint8_t*>(data), size);
#endif
}

ColdLutLayer cold_lut_layer(std::array<uint32_t, 3> types, int embd, int ff, bool q2) {
    ColdLutLayer layer;
    layer.types = types;
    for (size_t i = 0; i < 3; ++i) {
        layer.formats[i] = quant::tmac_format_for(quant::Type(types[i]), q2);
        layer.bytes[i] = quant::tmac_packed_bytes(i == 2 ? embd : ff, i == 2 ? ff : embd, layer.formats[i]);
    }
    if (!layer.bytes[0] || !layer.bytes[1] || !layer.bytes[2]) layer.bytes = {};
    return layer;
}

bool ColdLutLayer::pack(const std::array<const uint8_t*, 3>& src, const std::array<size_t, 3>& row_bytes,
                        int embd, int ff, uint8_t* dst) const try {
    for (size_t i = 0; i < 3; ++i) {
        if (!quant::tmac_pack_matrix(quant::Type(types[i]), src[i], row_bytes[i], i == 2 ? embd : ff,
                                     i == 2 ? ff : embd, formats[i], dst)) return false;
        dst += bytes[i];
    }
    return true;
} catch (const std::bad_alloc&) {
    // Packing runs on worker threads. Report a scratch allocation failure to the writer.
    return false;
}

std::unique_ptr<ColdLutMapping> open_cold_lut_cache(
    const ColdLutLayout& layout, uint64_t fingerprint, const std::string& option, const std::string& primary,
    const PackColdLut& pack, const std::function<void(size_t)>& after_layer, fs::path& path, bool& built) {
    const Header header(layout, fingerprint);
    const std::string& name = option == "auto" ? primary : option;
    path = fs::path(std::u8string(name.begin(), name.end()));
    if (option == "auto") {
        path.replace_extension();
        path += "." + header.tag + ".tmaclut";
    }
    built = false;
    if (auto hit = map_valid(path, header)) return hit;

    // PATH can be user supplied. Only replace an existing file if it is one of our caches.
    if (option != "auto" && fs::exists(path)) {
        char m[8];
        std::ifstream in(path, std::ios::binary);
        in.read(m, sizeof m);
        const size_t n = size_t(in.gcount());
        // A zero-length or partially written magic is recoverable at a sidecar name.
        if (in.bad() || (!n && !in.eof()) || (n < sizeof m && path.extension() != ".tmaclut") ||
            std::memcmp(m, magic, n) != 0)
            throw std::runtime_error("existing file is not a T-MAC cache");
    }
    const fs::path parent = path.has_parent_path() ? path.parent_path() : fs::path(".");
    const auto check_space = [&](size_t remaining) {
        const auto available = fs::space(parent).available;
        constexpr uint64_t margin = uint64_t(2) << 30;
        if (available < margin || remaining > available - margin)
            throw std::runtime_error("insufficient space for cache and 2 GiB free margin");
    };
    check_space(header.file_size);
    TempFile tmp(path);
    tmp.write(header.bytes.data(), header.bytes.size());
    std::vector<uint8_t> scratch;
    for (size_t il = 0; il < layout.layers.size(); ++il) {
        const size_t stride = header.strides[il];
        if (!stride) continue;
        check_space(header.file_size - header.offsets[il]); // other writers may have taken space since preflight
        const int batch = int(std::min(size_t(layout.experts), std::max(size_t(1), (size_t(16) << 20) / stride)));
        scratch.assign(size_t(batch) * stride, 0);
        try {
            for (int first = 0; first < layout.experts;) {
                const int n = std::min(layout.experts - first, batch);
                if (!pack(il, first, n, scratch.data(), stride)) throw std::runtime_error("T-MAC pack failed");
                tmp.write(scratch.data(), size_t(n) * stride);
                first += n;
            }
        } catch (...) {
            after_layer(il);
            throw;
        }
        after_layer(il);
    }
    tmp.write(complete, 8);
    try {
        tmp.publish(path);
    } catch (const std::system_error&) {
        // A concurrent loader may already have published and mapped this file on Windows.
        if (auto winner = map_valid(path, header)) return winner;
        throw;
    }
    auto mapped = map_valid(path, header);
    if (!mapped) throw std::runtime_error("could not map or validate the published cache");
    built = true;
    return mapped;
}

} // namespace strata::poly
