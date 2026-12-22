// src/poly/win_direct_io.hpp - Cache-less async direct file reader with 4 KiB direct RAM-slot landing.
//
// Windows: FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED completed through an I/O completion port (IOCP) at
// queue depth 32, respecting the mapped_elsewhere contract (avoiding unbuffered reads on ranges actively faulted
// through a file mapping).
// Linux / POSIX: O_DIRECT (with clean EINVAL fallback to buffered pread on tmpfs/FUSE/NFS) worker pool at depth 32.
// macOS: F_NOCACHE with 16 KiB UBC-bypass alignment.
//
// Direct landing (Basalt a6cb577f): any span whose file offset and destination pointer share alignment phase
// lands its aligned interior straight into destination RAM (zero bounce buffer, zero staging memcpy), using
// aligned bounce buffers only for unaligned head/tail edges or phase-mismatched spans.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

struct DirectReadSpan {
    uint64_t offset = 0;      ///< byte offset in file
    uint64_t length = 0;      ///< byte length to read
    uint8_t* dst = nullptr;   ///< destination buffer (aligned or unaligned)
};

struct DirectReadStats {
    uint64_t total_bytes = 0;      ///< total requested bytes landed
    uint64_t direct_bytes = 0;     ///< bytes landed directly into dst (zero bounce memcpy)
    uint64_t bounce_bytes = 0;     ///< bytes landed through aligned bounce slots (head/tail/misaligned)
    uint64_t fallback_bytes = 0;   ///< bytes satisfied by buffered fallback after a direct piece error
    uint64_t direct_pieces = 0;    ///< number of direct-landed I/O submissions
    uint64_t bounce_pieces = 0;    ///< number of bounce-buffered I/O submissions
    bool unbuffered = false;       ///< true when OS page/file cache was bypassed
};

enum class DirectAccessHint {
    kSequential = 0,
    kRandom = 1,
};

/// Cross-platform asynchronous direct file reader supporting depth-32 batched reads and 4 KiB direct slot landing.
class DirectIoReader {
public:
    static constexpr uint32_t kDefaultAlign = 4096;
    static constexpr uint32_t kPieceBytes = 1u << 20;   ///< 1 MiB per aligned read submission
    static constexpr int kQueueDepth = 32;              ///< max in-flight pieces (Basalt a6cb577f)
    static constexpr int kDefaultWinWorkers = 8;        ///< IOCP issuing threads on Windows
    static constexpr int kDefaultPosixWorkers = 16;     ///< parallel O_DIRECT pread threads on POSIX

    DirectIoReader();
    ~DirectIoReader();
    DirectIoReader(const DirectIoReader&) = delete;
    DirectIoReader& operator=(const DirectIoReader&) = delete;

    /// Open `path` for asynchronous batched reading.
    /// - `workers`: 0 uses platform default, or 1..64 issuing threads.
    /// - `mapped_elsewhere`: on Windows, when the caller shares the file with actively faulted file-mapped reads,
    ///   pass true to omit FILE_FLAG_NO_BUFFERING so NTFS does not serialize overlapped reads or double-charge cache;
    ///   pass false for cache-less FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED direct loads into pinned host RAM.
    /// - On Linux, O_DIRECT is preferred regardless of mapped_elsewhere, falling back to buffered pread on EINVAL.
    bool open(const std::string& path, std::string& err, int workers = 0, bool mapped_elsewhere = false,
              DirectAccessHint hint = DirectAccessHint::kSequential);
    void close();

    bool is_open() const;
    /// True when the open handle bypasses the OS file/page cache (FILE_FLAG_NO_BUFFERING / O_DIRECT / F_NOCACHE).
    bool bypasses_cache() const;
    uint64_t file_size() const;
    uint32_t alignment() const;

    /// Read `count` spans into their destination buffers at queue depth 32, landing aligned interiors directly in place.
    /// Thread-safe for concurrent callers (serialized per reader instance); empty batch succeeds immediately.
    /// On past-EOF or unrecoverable error, returns false with `err` set while keeping the reader usable for later calls.
    bool read_batch(const DirectReadSpan* spans, size_t count, std::string& err, DirectReadStats* stats = nullptr);

    /// Convenience wrapper for a single span.
    bool read_at(uint64_t offset, uint8_t* dst, size_t length, std::string& err, DirectReadStats* stats = nullptr);

    /// Allocate/free page-aligned host memory suitable for unbuffered DMA / O_DIRECT direct landing.
    static void* alloc_aligned(size_t bytes, size_t align = kDefaultAlign);
    static void free_aligned(void* p);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

/// Parses STRATA_POLY_WIN_DIRECT environment override:
///   0  -> explicit rollback (STRATA_POLY_WIN_DIRECT=0)
///   1  -> force-enable (STRATA_POLY_WIN_DIRECT=1)
///  -1  -> auto (unset; enabled when host RAM headroom allows)
int win_direct_env_mode() noexcept;

/// True when STRATA_POLY_WIN_DIRECT is enabled (either forced =1 or auto on Windows/Linux).
bool win_direct_enabled() noexcept;

/// Returns true when STRATA_POLY_AUTO_PLE_DIRECT=1 opts in to automatic --ple-direct alongside
/// STRATA_POLY_WIN_DIRECT on Windows Qwen4 when host-resident model bytes plus 4 GiB exceed available RAM.
/// Off by default (#672) so mmap PLE prefill speed is not degraded by synchronous unbuffered random SSD reads.
bool should_auto_ple_direct(bool is_qwen4, int ple_direct_opt, int win_direct_mode, const char* auto_ple_env,
                            uint64_t gguf_bytes, uint64_t vram_free_bytes, uint64_t avail_ram_bytes) noexcept;

}  // namespace strata::poly
