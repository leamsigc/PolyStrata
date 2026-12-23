// src/poly/shared_prefix_writer.hpp - serialized async background disk writer for auto-captured shared prefixes.
//
// Moves prefix-<hash>.bin serialization, FNV/SessionHasher checksumming, disk write, fsync, atomic rename, and
// LRU directory pruning off the inference request thread so request latency stays <= ~1-5 ms instead of blocking
// 800-1,500 ms on SSD flush.
//
// Guarantees:
//  - Single background worker thread (lazy start), serialized I/O, bounded pending queue (drops when full).
//  - O(1) deduplication by (binds, prefix_hash) across in-flight and session-saved prefixes (self-healing if removed).
//  - Zero access to Engine or Conversations from the worker thread: completed saves are queued for main-thread drain
//    via take_completed(), so Conversations remains strictly single-threaded.
//  - Safe RAII drain + join on destruction (must be destroyed before Conversations in Session).
#pragma once

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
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
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "spill.hpp"

namespace strata::poly {

struct SharedPrefixKey {
    uint64_t binds = 0;
    uint64_t hash = 0;
    bool operator==(const SharedPrefixKey& o) const noexcept { return binds == o.binds && hash == o.hash; }
};

struct SharedPrefixKeyHash {
    size_t operator()(const SharedPrefixKey& k) const noexcept {
        uint64_t x = k.binds ^ (k.hash * 0x9e3779b97f4a7c15ULL + 0x9e3779b97f4a7c15ULL);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return (size_t) x;
    }
};

struct SharedPrefixSavedHeader {
    uint64_t row_bytes = 0;
    uint64_t state_bytes = 0;
    uint64_t tokens = 0;
    uint64_t prompt = 0;
    uint64_t marks = 0;
    uint64_t piece_rows = 0;
};

struct SharedPrefixRawSpan {
    const uint8_t* ptr = nullptr;  // nullptr means `len` zero bytes (unless aux_off != SIZE_MAX)
    size_t len = 0;
    size_t aux_off = SIZE_MAX;     // when != SIZE_MAX, reads payload.raw_spans_aux.data() + aux_off
};

struct SharedPrefixPayload {
    SharedPrefixSavedHeader head{};
    uint64_t body_bytes = 0;
    std::vector<int32_t> tokens;
    struct MarkSlice {
        int64_t pos = 0;
        std::shared_ptr<const Spill> blob;
    };
    struct RowSlice {
        std::shared_ptr<const Spill> blob;
        size_t byte_offset = 0;
        size_t byte_len = 0;
    };
    std::vector<MarkSlice> marks;
    std::vector<RowSlice> row_slices;
    std::vector<SharedPrefixRawSpan> raw_spans;
    std::vector<uint8_t> raw_spans_aux;
    std::vector<uint8_t> copied_rows;

    bool valid() const noexcept {
        if (body_bytes == 0 || head.tokens == 0 || marks.empty() || marks.size() != head.marks) return false;
        const size_t state_b = static_cast<size_t>(head.state_bytes);
        for (const auto& m : marks) {
            if (!m.blob || m.blob->bytes() < state_b) return false;
        }
        for (const auto& rs : row_slices) {
            if (rs.byte_len > 0 &&
                (!rs.blob || rs.byte_offset > rs.blob->bytes() || rs.byte_len > rs.blob->bytes() - rs.byte_offset))
                return false;
        }
        if (row_slices.empty() && !raw_spans.empty()) {
            if (head.row_bytes != 0 && head.tokens > std::numeric_limits<uint64_t>::max() / head.row_bytes)
                return false;
            const uint64_t expect = head.tokens * head.row_bytes;
            uint64_t sum = 0;
            for (const auto& sp : raw_spans) {
                if (sp.aux_off != SIZE_MAX) {
                    if (sp.ptr != nullptr || sp.aux_off > raw_spans_aux.size() ||
                        sp.len > raw_spans_aux.size() - sp.aux_off)
                        return false;
                }
                if (sp.len > std::numeric_limits<uint64_t>::max() - sum) return false;
                sum += static_cast<uint64_t>(sp.len);
            }
            if (sum != expect) return false;
        }
        return true;
    }

    void release_buffers() noexcept {
        marks.clear();
        row_slices.clear();
        std::vector<SharedPrefixRawSpan>().swap(raw_spans);
        std::vector<uint8_t>().swap(raw_spans_aux);
        std::vector<uint8_t>().swap(copied_rows);
    }
};

template<class Hasher>
class SharedPrefixDiskWriterT {
public:
    static constexpr char kMagic[8] = {'P', 'O', 'L', 'Y', 'S', 'E', 'S', '1'};
    static constexpr uint64_t kFrameBytes = sizeof(kMagic) + 8 + 8;

    enum class EnqueueResult {
        queued,
        dedup_inflight,
        dedup_saved,
        queue_full,
        stopping,
        invalid,
    };

    struct Job {
        SharedPrefixKey key{};
        int64_t at = 0;
        int64_t max_context = 0;
        size_t piece_bytes = 16u << 20;
        uint64_t free_floor_mib = 2048;
        int max_slots = 4;
        std::filesystem::path dir;
        std::string fname;
        std::filesystem::path final_path;
        std::string final_utf8;
        /// Snapshot of already-pinned disk paths captured on the request thread before enqueue (never touches
        /// Conversations from the worker thread).
        std::vector<std::filesystem::path> protected_paths;
        SharedPrefixPayload payload;
        /// Opaque main-thread ref token returned via take_completed_releases() once worker finishes reading payload.
        uint64_t retained_ref_id = 0;
        /// Optional hook invoked on worker thread after atomic rename succeeds (or verified intact on disk).
        /// Caller must ensure thread safety if provided; production callers prefer take_completed() on the main thread.
        std::function<std::vector<std::filesystem::path>(int64_t at, const std::vector<int32_t>& tokens,
                                                         const std::string& path_utf8)>
            on_saved;
        /// Optional prune function returning filenames removed (so saved_keys_ can be invalidated cleanly).
        std::function<std::vector<std::string>(const std::filesystem::path& dir, uint64_t binds, int max_slots,
                                               const std::vector<std::filesystem::path>& protected_paths)>
            prune_fn;
        /// Optional test hook executed inside worker thread before writing (e.g. to test queue-full / dedup).
        std::function<void()> before_write_hook;
    };

    struct Stats {
        uint64_t queued = 0;
        uint64_t written = 0;
        uint64_t verified_skip = 0;
        uint64_t dedup_inflight = 0;
        uint64_t dedup_saved = 0;
        uint64_t dropped_full = 0;
        uint64_t errors = 0;
    };

    explicit SharedPrefixDiskWriterT(size_t max_pending = 2, FILE* log = stderr)
        : max_pending_(std::max<size_t>(max_pending, 1)), log_(log) {}

    ~SharedPrefixDiskWriterT() { stop_and_join(); }

    SharedPrefixDiskWriterT(const SharedPrefixDiskWriterT&) = delete;
    SharedPrefixDiskWriterT& operator=(const SharedPrefixDiskWriterT&) = delete;

    /// Record a prefix already validated on disk at startup so we avoid redundant writes.
    void mark_existing(uint64_t binds, uint64_t hash) {
        std::lock_guard<std::mutex> lk(mu_);
        saved_keys_.insert({binds, hash});
    }

    /// Fast request-thread pre-check BEFORE capturing snapshot bytes (avoids copying BasinKV rows if deduped/full).
    EnqueueResult precheck(uint64_t binds, uint64_t hash, const std::filesystem::path& final_path) {
        const SharedPrefixKey k{binds, hash};
        bool was_saved = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) return EnqueueResult::stopping;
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
        if (job.at < 1 || job.fname.empty() || job.final_path.empty() || !job.payload.valid() ||
            (int64_t) job.payload.tokens.size() < job.at) {
            return EnqueueResult::invalid;
        }
        bool was_saved = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) return EnqueueResult::stopping;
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
                if (job.on_saved) (void) job.on_saved(job.at, job.payload.tokens, job.final_utf8);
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
            if (in_flight_keys_.count(job.key)) {
                ++stats_.dedup_inflight;
                return EnqueueResult::dedup_inflight;
            }
            if (queue_.size() >= max_pending_) {
                ++stats_.dropped_full;
                if (log_) {
                    std::fprintf(log_,
                                 "strata-poly: shared prefix cache: skipped disk save (%s): async writer queue full "
                                 "(%zu/%zu pending)\n",
                                 job.fname.c_str(), queue_.size(), max_pending_);
                }
                return EnqueueResult::queue_full;
            }
            if (!started_) {
                started_ = true;
                worker_ = std::thread([this] { worker_loop(); });
            }
            in_flight_keys_.insert(job.key);
            queue_.push_back(std::move(job));
            ++stats_.queued;
        }
        cv_.notify_one();
        return EnqueueResult::queued;
    }

    /// Block until all queued and active writes have completed.
    void flush() {
        std::unique_lock<std::mutex> lk(mu_);
        drain_cv_.wait(lk, [&] { return queue_.empty() && active_ == 0; });
    }

    /// Wait up to `timeout` for all queued and active writes to complete.
    bool flush_for(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lk(mu_);
        if (timeout.count() <= 0) return queue_.empty() && active_ == 0;
        return drain_cv_.wait_for(lk, timeout, [&] { return queue_.empty() && active_ == 0; });
    }

    /// Stop accepting new jobs, drain all already-queued jobs, and join the worker thread cleanly.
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

    struct CompletedSave {
        int64_t at = 0;
        std::vector<int32_t> tokens;
        std::string path_utf8;
    };

    /// Drain completed saves for main-thread registration (e.g. Conversations::attach_auto_prefix_disk_path).
    std::vector<CompletedSave> take_completed() {
        std::vector<CompletedSave> out;
        std::lock_guard<std::mutex> lk(mu_);
        out.swap(completed_);
        return out;
    }

    /// Drain opaque ref tokens of finished jobs for main-thread release (e.g. Engine::release_kv_cow_prefix).
    std::vector<uint64_t> take_completed_releases() {
        std::vector<uint64_t> out;
        std::lock_guard<std::mutex> lk(mu_);
        out.swap(completed_releases_);
        return out;
    }

    Stats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

    static bool verify_integrity(const std::filesystem::path& path, uint64_t want_binds, size_t row, size_t state,
                                 int64_t most, size_t piece_bytes, int64_t at, const std::vector<int32_t>& ids) {
        namespace fs = std::filesystem;
        if (at < 1 || (int64_t) ids.size() < at) return false;
        std::error_code ec;
        const uint64_t total = fs::file_size(path, ec);
        if (ec || total < kFrameBytes + sizeof(SharedPrefixSavedHeader)) return false;
        std::ifstream in(path, std::ios::binary);
        if (!in.is_open()) return false;
        Hasher hash;
        const auto get = [&](void* p, size_t n) {
            in.read(static_cast<char*>(p), (std::streamsize) n);
            if ((size_t) in.gcount() != n) return false;
            hash.update(p, n);
            return true;
        };
        char magic[sizeof(kMagic)];
        uint64_t bound = 0;
        SharedPrefixSavedHeader h{};
        if (!get(magic, sizeof(magic)) || std::memcmp(magic, kMagic, sizeof(magic)) != 0) return false;
        if (!get(&bound, sizeof(bound)) || bound != want_binds) return false;
        if (!get(&h, sizeof(h))) return false;
        if (h.row_bytes != row || h.state_bytes != state || h.tokens != (uint64_t) at || h.tokens > (uint64_t) most ||
            h.prompt > h.tokens || h.marks == 0 || h.marks > 64 || h.piece_rows == 0 ||
            h.piece_rows > std::max<uint64_t>(piece_bytes / std::max<size_t>(row, 1), 1))
            return false;
        const uint64_t payload_tail = h.marks * (8 + state) + h.tokens * row;
        const uint64_t expect = kFrameBytes + sizeof(h) + h.tokens * 4 + payload_tail;
        if (total != expect) return false;
        std::vector<int32_t> file_tokens;
        try {
            file_tokens.resize((size_t) at);
        } catch (const std::bad_alloc&) {
            return false;
        }
        if (!get(file_tokens.data(), (size_t) at * sizeof(int32_t))) return false;
        if (!std::equal(file_tokens.begin(), file_tokens.end(), ids.begin())) return false;
        uint8_t buf[65536];
        uint64_t left = payload_tail;
        while (left > 0) {
            const size_t chunk = (size_t) std::min<uint64_t>(left, sizeof(buf));
            if (!get(buf, chunk)) return false;
            left -= chunk;
        }
        uint64_t want = 0;
        in.read(reinterpret_cast<char*>(&want), sizeof(want));
        return (size_t) in.gcount() == sizeof(want) && want == hash.digest();
    }

private:
    template <typename PutFn>
    static bool flush_stage_buf(PutFn& put, const uint8_t* data, size_t& used) {
        if (used == 0) return true;
        const bool ok_w = put(data, used);
        used = 0;
        return ok_w;
    }

    template <typename PutFn>
    static bool stream_raw_spans(const SharedPrefixPayload& payload, PutFn&& put) {
        constexpr size_t kStageBytes = 65536;
        std::vector<uint8_t> stage(kStageBytes);
        size_t stage_used = 0;
        for (const auto& sp : payload.raw_spans) {
            if (sp.len == 0) continue;
            const uint8_t* src =
                (sp.aux_off != SIZE_MAX) ? (payload.raw_spans_aux.data() + sp.aux_off) : sp.ptr;
            if (src == nullptr) {
                size_t left = sp.len;
                while (left > 0) {
                    if (stage_used == kStageBytes && !flush_stage_buf(put, stage.data(), stage_used)) return false;
                    const size_t n = std::min(left, kStageBytes - stage_used);
                    std::memset(stage.data() + stage_used, 0, n);
                    stage_used += n;
                    left -= n;
                }
                continue;
            }
            if (sp.len >= kStageBytes) {
                if (!flush_stage_buf(put, stage.data(), stage_used)) return false;
                if (!put(src, sp.len)) return false;
            } else {
                if (stage_used + sp.len > kStageBytes && !flush_stage_buf(put, stage.data(), stage_used)) return false;
                std::memcpy(stage.data() + stage_used, src, sp.len);
                stage_used += sp.len;
            }
        }
        return flush_stage_buf(put, stage.data(), stage_used);
    }

    static bool parse_prefix_hash_from_name(const std::string& fname, uint64_t& out_hash) {
        if (fname.size() != 27 || fname.compare(0, 7, "prefix-") != 0 || fname.compare(23, 4, ".bin") != 0)
            return false;
        uint64_t val = 0;
        for (size_t i = 7; i < 23; ++i) {
            const char c = fname[i];
            uint64_t d = 0;
            if (c >= '0' && c <= '9') d = (uint64_t) (c - '0');
            else if (c >= 'a' && c <= 'f') d = (uint64_t) (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = (uint64_t) (c - 'A' + 10);
            else return false;
            val = (val << 4) | d;
        }
        out_hash = val;
        return true;
    }

    void worker_loop() {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stopping_ || !queue_.empty(); });
                if (queue_.empty()) {
                    if (stopping_) return;
                    continue;
                }
                job = std::move(queue_.front());
                queue_.pop_front();
                ++active_;
            }
            bool saved_ok = false;
            bool was_verified = false;
            std::vector<std::string> pruned_names;
            try {
                run_job(job, saved_ok, was_verified, pruned_names);
            } catch (const std::exception& e) {
                if (log_) {
                    std::fprintf(log_, "strata-poly: shared prefix cache: skipped disk save (%s): %s\n",
                                 job.fname.c_str(), e.what());
                }
            } catch (...) {
                if (log_) {
                    std::fprintf(log_, "strata-poly: shared prefix cache: skipped disk save (%s): unknown error\n",
                                 job.fname.c_str());
                }
            }
            // Ensure Spill blob references are dropped before signaling completion.
            job.payload.release_buffers();
            {
                std::lock_guard<std::mutex> lk(mu_);
                in_flight_keys_.erase(job.key);
                if (job.retained_ref_id != 0) {
                    completed_releases_.push_back(job.retained_ref_id);
                    job.retained_ref_id = 0;
                }
                if (saved_ok) {
                    saved_keys_.insert(job.key);
                    completed_.push_back({job.at, std::move(job.payload.tokens), std::move(job.final_utf8)});
                    if (was_verified) ++stats_.verified_skip;
                    else ++stats_.written;
                } else {
                    ++stats_.errors;
                }
                for (const std::string& pfname : pruned_names) {
                    uint64_t ph = 0;
                    if (parse_prefix_hash_from_name(pfname, ph)) saved_keys_.erase({job.key.binds, ph});
                }
                --active_;
            }
            drain_cv_.notify_all();
        }
    }

    void run_job(Job& job, bool& saved_ok, bool& was_verified, std::vector<std::string>& pruned_names) {
        namespace fs = std::filesystem;
        using Clock = std::chrono::steady_clock;
        const Clock::time_point t0 = Clock::now();
        if (job.before_write_hook) job.before_write_hook();

        std::error_code ec;
        if (!fs::exists(job.dir, ec)) {
            fs::create_directories(job.dir, ec);
            if (ec) {
                if (log_) {
                    std::fprintf(log_, "strata-poly: shared prefix cache: skipped disk save (mkdir %s): %s\n",
                                 job.dir.string().c_str(), ec.message().c_str());
                }
                return;
            }
            fs::permissions(job.dir, fs::perms::owner_all, ec);
        }

        const uint64_t binds = job.key.binds;
        if (fs::exists(job.final_path, ec) &&
            verify_integrity(job.final_path, binds, (size_t) job.payload.head.row_bytes,
                             (size_t) job.payload.head.state_bytes, job.max_context, job.piece_bytes, job.at,
                             job.payload.tokens)) {
            fs::last_write_time(job.final_path, fs::file_time_type::clock::now(), ec);
            job.payload.release_buffers();
            if (job.on_saved) (void) job.on_saved(job.at, job.payload.tokens, job.final_utf8);
            saved_ok = true;
            was_verified = true;
            return;
        }

        const uint64_t total = kFrameBytes + job.payload.body_bytes;
        const fs::space_info room = fs::space(job.dir, ec);
        if (ec) {
            if (log_) {
                std::fprintf(log_, "strata-poly: shared prefix cache: skipped disk save (%s): %s\n",
                             job.fname.c_str(), ec.message().c_str());
            }
            return;
        }
        if (room.available < total + (job.free_floor_mib << 20)) {
            if (log_) {
                std::fprintf(log_,
                             "strata-poly: shared prefix cache: skipped disk save (%s): needs %llu MiB + %llu MiB "
                             "free floor, disk has %llu MiB\n",
                             job.fname.c_str(), (unsigned long long) (total >> 20),
                             (unsigned long long) job.free_floor_mib, (unsigned long long) (room.available >> 20));
            }
            return;
        }

#ifdef _WIN32
        const unsigned long pid = (unsigned long) GetCurrentProcessId();
#else
        const unsigned long pid = (unsigned long) ::getpid();
#endif
        const fs::path part = job.dir / (job.fname + "." + std::to_string(pid) + ".part");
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

        const auto stream_body = [&](auto&& put) -> bool {
            if (!put(kMagic, sizeof(kMagic)) || !put(&binds, sizeof(binds))) return false;
            if (!put(&job.payload.head, sizeof(job.payload.head))) return false;
            if (!put(job.payload.tokens.data(), (size_t) job.at * sizeof(int32_t))) return false;
            const size_t state_b = (size_t) job.payload.head.state_bytes;
            for (const auto& m : job.payload.marks) {
                Spill::ReadPin pin(m.blob);
                if (!pin || pin.bytes() < state_b) {
                    why = "missing mark snapshot";
                    return false;
                }
                if (!put(&m.pos, sizeof(m.pos)) || !put(pin.data(), state_b)) return false;
            }
            if (!job.payload.row_slices.empty()) {
                for (const auto& rs : job.payload.row_slices) {
                    if (rs.byte_len == 0) continue;
                    Spill::ReadPin pin(rs.blob);
                    if (!pin || rs.byte_offset > pin.bytes() || rs.byte_len > pin.bytes() - rs.byte_offset) {
                        why = "missing row snapshot";
                        return false;
                    }
                    if (!put(pin.data() + rs.byte_offset, rs.byte_len)) return false;
                }
            } else if (!job.payload.raw_spans.empty()) {
                if (!stream_raw_spans(job.payload, put)) return false;
            } else if (!job.payload.copied_rows.empty()) {
                if (!put(job.payload.copied_rows.data(), job.payload.copied_rows.size())) return false;
            }
            return true;
        };

        PartFileGuard part_guard(part);
#ifndef _WIN32
        int fd = ::open(part.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (fd < 0) {
            why = std::strerror(errno);
        } else {
            part_guard.fd = fd;
            part_guard.created = true;
            (void) ::fchmod(fd, 0600);
            const auto write_all = [&](const void* p, size_t n) -> bool {
                const uint8_t* src = static_cast<const uint8_t*>(p);
                size_t left = n;
                while (left > 0) {
                    const ssize_t w = ::write(fd, src, std::min<size_t>(left, 1u << 24));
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
                    left -= (size_t) w;
                }
                return true;
            };
            const auto put = [&](const void* p, size_t n) -> bool {
                if (!write_all(p, n)) return false;
                hash.update(p, n);
                return true;
            };
            ok = stream_body(put);
            const uint64_t digest = hash.digest();
            if (ok && !write_all(&digest, sizeof(digest))) ok = false;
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
                why = "CreateFileW failed (" + std::to_string((unsigned long) GetLastError()) + ")";
            } else {
                part_guard.h = h;
                part_guard.created = true;
                const auto write_all = [&](const void* p, size_t n) -> bool {
                    const uint8_t* src = static_cast<const uint8_t*>(p);
                    size_t left = n;
                    while (left > 0) {
                        const DWORD chunk = (DWORD) std::min<size_t>(left, 1u << 24);
                        DWORD wrote = 0;
                        if (!WriteFile(h, src, chunk, &wrote, nullptr) || wrote == 0) {
                            why = "WriteFile failed (" + std::to_string((unsigned long) GetLastError()) + ")";
                            return false;
                        }
                        src += wrote;
                        left -= wrote;
                    }
                    return true;
                };
                const auto put = [&](const void* p, size_t n) -> bool {
                    if (!write_all(p, n)) return false;
                    hash.update(p, n);
                    return true;
                };
                ok = stream_body(put);
                const uint64_t digest = hash.digest();
                if (ok && !write_all(&digest, sizeof(digest))) ok = false;
                if (ok && !FlushFileBuffers(h)) {
                    ok = false;
                    why = "FlushFileBuffers failed (" + std::to_string((unsigned long) GetLastError()) + ")";
                }
                if (!part_guard.close() && ok) {
                    ok = false;
                    why = "CloseHandle failed (" + std::to_string((unsigned long) GetLastError()) + ")";
                }
                if (ok) {
                    std::error_code pec;
                    fs::permissions(part, fs::perms::owner_read | fs::perms::owner_write, pec);
                }
            }
        }
#endif

        // Release Spill references / copied_rows buffers before rename/prune.
        job.payload.release_buffers();

        if (ok) {
            fs::rename(part, job.final_path, ec);
            if (ec) {
                ok = false;
                why = ec.message();
            } else {
                part_guard.commit();
            }
        }
        if (!ok) {
            if (log_) {
                std::fprintf(log_, "strata-poly: shared prefix cache: skipped disk save (%s): %s\n",
                             job.fname.c_str(), why.empty() ? "write error" : why.c_str());
            }
            return;
        }
        const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::vector<fs::path> protected_paths = job.protected_paths;
        protected_paths.push_back(job.final_path);
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const Job& qj : queue_) protected_paths.push_back(qj.final_path);
        }
        if (job.on_saved) {
            for (fs::path& p : job.on_saved(job.at, job.payload.tokens, job.final_utf8))
                protected_paths.push_back(std::move(p));
        }
        if (log_) {
            std::fprintf(log_, "strata-poly: shared prefix cache: saved %lld tokens to disk (%s, %llu MiB in %.0f ms, async)\n",
                         (long long) job.at, job.fname.c_str(), (unsigned long long) (total >> 20), elapsed_ms);
        }
        if (job.prune_fn) {
            pruned_names = job.prune_fn(job.dir, binds, job.max_slots, protected_paths);
        }
        saved_ok = true;
    }

    size_t max_pending_ = 2;
    FILE* log_ = stderr;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable drain_cv_;
    std::deque<Job> queue_;
    std::vector<CompletedSave> completed_;
    std::vector<uint64_t> completed_releases_;
    std::unordered_set<SharedPrefixKey, SharedPrefixKeyHash> in_flight_keys_;
    std::unordered_set<SharedPrefixKey, SharedPrefixKeyHash> saved_keys_;
    std::thread worker_;
    bool started_ = false;
    bool stopping_ = false;
    size_t active_ = 0;
    Stats stats_{};
};

}  // namespace strata::poly
