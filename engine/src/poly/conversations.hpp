// src/poly/conversations.hpp - the conversations a server has read, kept so that a prompt which starts like one of
// them is not read again from its first token.
//
// The engine holds one sequence at a time.  Coming back to an earlier point of a sequence takes two things: the
// recurrent state at that point, which is a checkpoint, and the rows its tokens left in the attention caches.  The
// rows of the sequence in the engine are there already.  A conversation that makes room for another is parked:
// its rows are copied to host memory, up to its last checkpoint.  What is saved is written once and never changed,
// so conversations that start alike share it, and a parked conversation comes back bit for bit.  Between requests
// it leaves the process for the file cache (release(), spill.hpp).
//
// Nothing here knows the model.  E is the engine:
//     void reset();
//     size_t state_bytes() const;  void save_state(uint8_t*);  void load_state(const uint8_t*, int64_t pos);
//     size_t row_bytes() const;    void save_rows(int64_t first, int64_t n, uint8_t*);
//     void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n);
#pragma once

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "conv_disk_writer.hpp"
#include "prefix_disk_index.hpp"
#include "spill.hpp"

#ifndef STRATA_POLY_HAVE_DISK_STORE
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
#define STRATA_POLY_HAVE_DISK_STORE 0
#else
#define STRATA_POLY_HAVE_DISK_STORE 1
#endif
#endif

#if STRATA_POLY_HAVE_DISK_STORE
#include "conversation_disk_store.hpp"
#endif

namespace strata::poly {

enum class DiskConvSpillStatus { skipped, queued, ready };

struct DiskConvSpillOutcome {
    DiskConvSpillStatus status = DiskConvSpillStatus::skipped;
    uint64_t key = 0;
    std::string path_utf8;
    std::vector<std::string> pruned_fnames;
    bool enqueued_pins = true;   ///< false on dedup_saved / dedup_inflight (reused existing entry without writing or taking new async pins)
};

struct DiskConvCompleted {
    uint64_t key = 0;
    std::string path_utf8;
    bool ok = false;
    std::vector<std::string> pruned_fnames;
};

using DiskConvCommitFn =
    std::function<DiskConvLoad(const ConvSavedHeader& head, const std::vector<ConvMarkView>& marks,
                               const std::vector<ConvRowSegView>& segs)>;

namespace detail {
template<class T, class = void>
struct HasRawStateApi : std::false_type {};

template<class T>
struct HasRawStateApi<T, std::void_t<
    decltype(std::declval<const T&>().raw_state_bytes()),
    decltype(std::declval<T&>().pack_state_stage(static_cast<const uint8_t*>(nullptr))),
    decltype(std::declval<const T&>().pack_state_take(static_cast<uint8_t*>(nullptr)))
>> : std::true_type {};

/// Engines that must promise resources before save_rows() (the paged BasinKV pool on Metal).
template<class T, class = void>
struct HasPrepareSaveRows : std::false_type {};

template<class T>
struct HasPrepareSaveRows<T, std::void_t<decltype(std::declval<T&>().prepare_save_rows(int64_t{}))>>
    : std::true_type {};

/// Engines with BasinKV copy-on-write prefix snapshots (--basinkv-pool-mib / --basinkv-paged on CUDA and Metal).
template<class T, class = void>
struct HasCowPrefixApi : std::false_type {};

template<class T>
struct HasCowPrefixApi<T, std::void_t<
    decltype(std::declval<const T&>().supports_cow_prefix()),
    decltype(std::declval<T&>().capture_cow_prefix(int64_t{})),
    decltype(std::declval<T&>().mount_cow_prefix(uint64_t{}, int64_t{})),
    decltype(std::declval<const T&>().has_cow_prefix(uint64_t{})),
    decltype(std::declval<const T&>().cow_prefix_bytes(uint64_t{})),
    decltype(std::declval<T&>().release_cow_prefix(uint64_t{}))
>> : std::true_type {};

/// Engines that report the earliest token position `at <= pos()` directly reachable via `load_state(nullptr, at)`
/// without a saved checkpoint (e.g. pure Full + Ring-SWA models while ring slack remains unoverwritten).
template<class T, class = void>
struct HasLiveTrimFloor : std::false_type {};

template<class T>
struct HasLiveTrimFloor<T, std::void_t<decltype(std::declval<const T&>().live_trim_floor())>>
    : std::true_type {};

/// Engines with Metal 2-segment CoW Q8_0 KV prefix slabs (STRATA_METAL_KV_COW=1, default OFF).
/// Independent from BasinKV's HasCowPrefixApi.
template<class T, class = void>
struct HasKvCowPrefixApi : std::false_type {};

template<class T>
struct HasKvCowPrefixApi<T, std::void_t<
    decltype(std::declval<const T&>().supports_kv_cow_prefix()),
    decltype(std::declval<const T&>().kv_cow_idx_block()),
    decltype(std::declval<const T&>().kv_cow_min_len()),
    decltype(std::declval<T&>().capture_kv_cow_prefix(int64_t{}, int64_t{}, static_cast<uint8_t*>(nullptr))),
    decltype(std::declval<T&>().mount_kv_cow_prefix(uint64_t{}, int64_t{})),
    decltype(std::declval<const T&>().has_kv_cow_prefix(uint64_t{})),
    decltype(std::declval<const T&>().kv_cow_prefix_bytes(uint64_t{})),
    decltype(std::declval<T&>().retain_kv_cow_prefix(uint64_t{})),
    decltype(std::declval<T&>().release_kv_cow_prefix(uint64_t{})),
    decltype(std::declval<const T&>().kv_cow_bound_id())
>> : std::true_type {};

/// Engines supporting zero-copy host-readable span export for immutable Metal KV CoW prefix slabs.
/// Supports both the 5-arg signature (with aux buffer for FP16->FP32 idx_pool conversion) and
/// the legacy 4-arg signature so existing mocks stay compatible.
template<class T, class = void>
struct HasKvCowDiskSpansAuxApi : std::false_type {};

template<class T>
struct HasKvCowDiskSpansAuxApi<T, std::void_t<
    typename T::KvCowRawSpan,
    decltype(std::declval<const T&>().export_kv_cow_row_spans(
        uint64_t{}, int64_t{}, size_t{}, std::declval<std::vector<typename T::KvCowRawSpan>&>(),
        std::declval<std::vector<uint8_t>&>()))
>> : std::true_type {};

template<class T, class = void>
struct HasKvCowDiskSpansLegacyApi : std::false_type {};

template<class T>
struct HasKvCowDiskSpansLegacyApi<T, std::void_t<
    typename T::KvCowRawSpan,
    decltype(std::declval<const T&>().export_kv_cow_row_spans(
        uint64_t{}, int64_t{}, size_t{}, std::declval<std::vector<typename T::KvCowRawSpan>&>()))
>> : std::true_type {};

template<class T>
struct HasKvCowDiskSpansApi
    : std::bool_constant<HasKvCowDiskSpansAuxApi<T>::value || HasKvCowDiskSpansLegacyApi<T>::value> {};

template<class S, class = void>
struct HasKvCowSpanAuxOff : std::false_type {};

template<class S>
struct HasKvCowSpanAuxOff<S, std::void_t<decltype(std::declval<const S&>().aux_off)>> : std::true_type {};

/// Engines exposing the currently bound Metal KV CoW prefix length alongside kv_cow_bound_id().
/// Separate from HasKvCowPrefixApi so existing mocks stay compatible.
template<class T, class = void>
struct HasKvCowBoundLenApi : std::false_type {};

template<class T>
struct HasKvCowBoundLenApi<T, std::void_t<
    decltype(std::declval<const T&>().kv_cow_bound_len())
>> : std::true_type {};

/// Engines exposing non-destructive Metal 2-segment KV CoW prefix capture that preserves live suffix KV and pos_.
/// Separate from HasKvCowPrefixApi so existing mocks stay compatible.
template<class T, class = void>
struct HasKvCowKeepLiveApi : std::false_type {};

template<class T>
struct HasKvCowKeepLiveApi<T, std::void_t<
    decltype(std::declval<T&>().capture_kv_cow_prefix_keep_live(int64_t{}))
>> : std::true_type {};

/// Engines reporting the exact byte footprint that capture_kv_cow_prefix_keep_live() will move into a PfxSlab.
/// Separate from HasKvCowKeepLiveApi so existing mocks stay compatible.
template<class T, class = void>
struct HasKvCowCaptureBytesApi : std::false_type {};

template<class T>
struct HasKvCowCaptureBytesApi<T, std::void_t<
    decltype(std::declval<const T&>().kv_cow_capture_bytes())
>> : std::true_type {};

/// Engines exposing aggregate Metal KV CoW prefix slab bytes across live slabs.
template<class T, class = void>
struct HasKvCowTotalBytesApi : std::false_type {};

template<class T>
struct HasKvCowTotalBytesApi<T, std::void_t<
    decltype(std::declval<const T&>().kv_cow_total_prefix_bytes())
>> : std::true_type {};

/// Engines supporting multiple physical GPU sequences (sequences()/bound()/bind()).
template<class T, class = void>
struct HasMultiSeqApi : std::false_type {};

template<class T>
struct HasMultiSeqApi<T, std::void_t<
    decltype(std::declval<const T&>().sequences()),
    decltype(std::declval<const T&>().bound()),
    decltype(std::declval<T&>().bind(int{}))
>> : std::true_type {};

/// Engines supporting releasing KV VRAM/buffers of a reset sequence.
template<class T, class = void>
struct HasReleaseKv : std::false_type {};

template<class T>
struct HasReleaseKv<T, std::void_t<decltype(std::declval<T&>().release_kv())>> : std::true_type {};
}  // namespace detail

enum class Restored {
    ok,
    other,    ///< not what save() writes for this engine and `bytes`, or longer than `most` tokens; nothing changed
    memory,   ///< no memory for it; nothing changed
    cut,      ///< get() ended inside the rows: the engine holds no conversation now
};

enum class DiskPrefixLoad {
    ok,       ///< payload staged via load() and trailing integrity hash verified; commit into auto_prefixes_
    corrupt,  ///< file missing, invalid, binds mismatch, or checksum failed; drop lazy entry and fall back
    memory,   ///< temporary memory/budget/admit refusal; keep lazy entry untouched on disk and fall back
};

using PrefixStreamLoader =
    std::function<Restored(uint64_t bytes, int64_t most, size_t piece, const std::function<bool(void*, size_t)>& get)>;

struct CacheOptions {
    int checkpoints = 6;       ///< kept per conversation; 0: a prompt is reread unless it goes on from the last token
    int64_t every = 2048;      ///< a checkpoint every so many prompt tokens, besides the one at a prompt's end and
                               ///< the one where its last turn begins (turn_at()); 0: none
    int64_t park_mib = 0;      ///< host memory for parked conversations; 0: none is parked
    int park_slots = 4;        ///< parked conversations at most
    int64_t park_min = 1024;   ///< a conversation with fewer tokens before its last checkpoint is not parked
    int park_checkpoints = 0;  ///< non-shared checkpoints kept when parking (0 = keep all; valid 0 or 2..64)
    int gpu_resident_max = 1;  ///< max simultaneous GPU-resident conversations (1 = legacy single-seq behavior)
    int64_t pin_mib = 0;       ///< host memory limit for pinned prefixes; 0: unlimited
    int64_t auto_prefix_mib = 0;   ///< host memory / spill budget for automatically captured shared prefixes; 0: off
    int auto_prefix_slots = 4;     ///< automatically captured shared prefixes at most
    int64_t auto_prefix_min = 256; ///< minimum prefix length in tokens to auto-pin
    bool radix_prefix = false;     ///< opt-in dynamic Radix fork-point checkpointing, hot-node promotion, and extra_marks
    int64_t radix_fork_min = 128;  ///< minimum additional matched tokens (best_lcp - resumed_at) to arm a fork-point checkpoint
    bool radix_tail_mark = false;  ///< opt-in fine-grained tail checkpoint + nearest-every preservation under radix_prefix (STRATA_POLY_RADIX_TAIL_MARK=1)
    bool prefix_zero_copy = false; ///< opt-in chunk auto-prefix row capture by auto_prefix_piece_bytes for zero-copy async disk enqueue (STRATA_POLY_PREFIX_ZERO_COPY=1)
    size_t auto_prefix_piece_bytes = 16u << 20; ///< piece size for chunked auto-prefix row capture (matches kSessionPiece)
    std::function<bool(size_t)> admit;                 ///< whether the host can spare this many bytes; unset: it can
    std::function<bool(size_t)> auto_prefix_admit;     ///< host RAM admission gate for auto-prefix capture; unset: admit
    std::function<std::optional<uint64_t>()> available;///< live free host RAM sampler; unset: disabled
    /// Optional lazy disk-backed auto-prefix loader: given `path`, verifies header/binds, streams body into `load()`,
    /// verifies trailing checksum, and returns DiskPrefixLoad::ok only when intact.
    std::function<DiskPrefixLoad(const std::string& path, const PrefixStreamLoader& load)> load_disk_prefix;
    /// Optional lazy disk-backed named pin loader (`resident=disk`): same streaming contract as `load_disk_prefix`,
    /// without mutating file mtime so `PIN_CUR` idempotency checks stay stable.
    std::function<DiskPrefixLoad(const std::string& path, const PrefixStreamLoader& load)> load_disk_pin;
    /// Optional disk spill/dehydration callbacks for parked conversations (all unset by default = off).
    std::function<DiskConvSpillOutcome(ConvDiskPayload&& payload, size_t pinned_bytes, bool sync_heap,
                                       bool nonblocking_io, const std::vector<std::string>& protected_paths)>
        spill_disk_conv;
    std::function<DiskConvSpillOutcome(
        const ConvSavedHeader& head, uint64_t body_bytes, const std::vector<int32_t>& tokens,
        const std::function<bool(const std::function<bool(const void*, size_t)>&)>& stream_body,
        const std::vector<std::string>& protected_paths)>
        spill_disk_conv_direct;
    std::function<std::vector<DiskConvCompleted>()> take_completed_disk_convs;
    std::function<void(uint64_t key)> wait_disk_conv;
    std::function<size_t()> pending_disk_conv_bytes;
    std::function<size_t()> pending_disk_conv_heap_bytes;
    std::function<DiskConvLoad(const std::string& path, const std::vector<int32_t>& expected_seq, int64_t need,
                               const DiskConvCommitFn& commit)>
        load_disk_conv;
    /// Optional predicate identifying non-fatal engine load exceptions (e.g. paged-KV `KvFull`) that
    /// `restore_from_disk()` may catch and treat as a recoverable miss so `resume()` falls back to a
    /// shallower RAM prefix instead of aborting the request. Fatal GPU errors / `BasinKvBlockLost` must return false.
    std::function<bool(const std::exception&)> recoverable_load_error;
    FILE* log = nullptr;       ///< where parking is reported; the server reads these lines
    // Opt-in async disk-tier parking (.bcs-style 4096-cell content-addressed blocks). Empty disk_dir = disabled.
    std::string disk_dir;                              ///< directory for async disk-tier parking; empty: off
    int64_t disk_mib = 0;                              ///< on-disk budget in MiB (0: 16384 when disk_dir is set)
    int64_t disk_queue_mib = 4096;                     ///< max RAM in MiB held by in-flight async disk writes
    int64_t disk_min_tokens = 1024;                    ///< minimum tokens before parking to disk
    int64_t prefault_mib = 0;                          ///< opt-in prefaulted host buffer pool in MiB (#1933; 0: off)
    uint64_t disk_identity = 0;                        ///< optional explicit model/KV fingerprint (0: auto-derived)
    uint64_t disk_space_floor_bytes = 4ull << 30;      ///< free space floor kept on disk volume (default 4 GiB)
    bool read_disk_env = true;                         ///< read STRATA_POLY_CONV_DISK_* env vars when disk_dir empty
};

template<class E>
class Conversations {
public:
    using Restored = strata::poly::Restored;
    using DiskPrefixLoad = strata::poly::DiskPrefixLoad;

    struct ResumeTrace {
        double branch_ms = 0.0;
        double cut_ms = 0.0;
        bool kv_cow_hit = false;
    };

    Conversations(E& engine, CacheOptions o) : e_(engine), o_(std::move(o)) {
        if constexpr (detail::HasMultiSeqApi<E>::value) {
            const int nseq = e_.sequences();
            max_gpu_seqs_ = nseq > 1 ? nseq : 1;
        } else {
            max_gpu_seqs_ = 1;
        }
        gpu_resident_max_ = std::clamp(o_.gpu_resident_max, 1, max_gpu_seqs_);
        const size_t n_slots = multi_gpu_enabled()
                                   ? ((size_t) std::max(o_.park_slots, 0) + (size_t) max_gpu_seqs_ + 1)
                                   : ((size_t) std::max(o_.park_slots, 0) + 1);
        slots_.resize(n_slots);
        seq_owner_.assign((size_t) max_gpu_seqs_, slots_.size());
        cur_ = 0;
        active_seq_ = 0;
        slots_[0].gpu_seq = 0;
        seq_owner_[0] = 0;
        init_poly_env();
        init_disk_tier();
    }
    /// CoW prefix snapshots hold blocks/slabs inside the engine: they go back before the engine does.
    ~Conversations() {
        shutdown_disk_tier();
        drain_pending_cow_releases_locked();
        drain_pending_kv_cow_releases_locked();
        for (Slot& s : slots_) release_slot_kv_cow(s);
        for (PinnedEntry& p : pinned_) release_slot_kv_cow(p.slot);
        for (PinnedEntry& p : auto_prefixes_) {
            cow_release(p.cow_id);
            release_slot_kv_cow(p.slot);
        }
    }

    ResumeTrace last_resume_trace() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return last_trace_;
    }

    /// The tokens the engine has read.
    std::vector<int32_t> seq() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return slots_[cur_].seq;
    }

    /// Pure read-only query: the furthest position resume(ids, allow_exact) would reach across slots_, pinned_, and
    /// auto_prefixes_.
    int64_t max_reach(const std::vector<int32_t>& ids, bool allow_exact = false) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const int64_t n = (int64_t) ids.size();
        int64_t best = 0;
        for (size_t i = 0; i < slots_.size(); ++i)
            best = std::max(best, reach(i, common(slots_[i].seq, ids), n, allow_exact));
        for (const PinnedEntry& p : pinned_) {
            if (p.disk_lazy && (p.disk_path.empty() || !has_disk_pin_loader())) continue;
            const int64_t c = common(p.slot.seq, ids);
            const int64_t f = p.disk_lazy ? marked(p.slot, c, n, allow_exact)
                                          : pinned_reach(p.slot, c, n, allow_exact);
            best = std::max(best, f);
        }
        for (const PinnedEntry& p : auto_prefixes_) {
            const int64_t c = common(p.slot.seq, ids);
            if (p.disk_lazy || (p.cow_id != 0 && !cow_has(p.cow_id))) {
                // A lazy or evicted CoW prefix can only use positions in its disk file.
                if (p.disk_path.empty()) continue;
                best = std::max(best, disk_auto_reach(p, c, n, allow_exact));
                continue;
            }
            const int64_t f = p.cow_id != 0 ? marked(p.slot, c, n, allow_exact)
                                            : pinned_reach(p.slot, c, n, allow_exact);
            best = std::max(best, f);
        }
        for (const DiskConvEntry& d : disk_convs_)
            best = std::max(best, marked_positions(d.mark_positions, common(d.seq, ids), n));
        return best;
    }

    /// Alias of max_reach() for callers checking whether resume() already reaches past a batch slot.
    int64_t best_reach(const std::vector<int32_t>& ids, bool allow_exact = false) const {
        return max_reach(ids, allow_exact);
    }

    /// Leaves the engine at the furthest point of `ids` that can be come back to, and returns that position.
    /// When `allow_exact` is true (used only by prefill-only warm-ups that need no next-token logits), an exact
    /// full-length match (`n`) can be resumed directly without rereading the last token.
    /// When `ephemeral` is true, switching away from `cur()` must keep `cur()` in RAM without evicting any
    /// protected long conversation (>= kProtectedLongTokens) or spilling to disk; if it cannot, `resume()` leaves
    /// all state untouched and returns `-1`.
    int64_t resume(const std::vector<int32_t>& ids, bool allow_exact = false, bool ephemeral = false) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        struct EphemeralScope {
            bool& guard;
            bool& refused;
            bool prev_guard;
            bool prev_refused;
            EphemeralScope(bool& g, bool& r, bool on)
                : guard(g), refused(r), prev_guard(g), prev_refused(r) {
                guard = on;
                refused = false;
            }
            ~EphemeralScope() {
                guard = prev_guard;
                refused = prev_refused;
            }
        } ephemeral_scope{ephemeral_guard_, ephemeral_refused_, ephemeral};
        const uint64_t prev_clock = clock_;
        const bool prev_cur_fresh = cur_fresh_;
        const int64_t prev_turn = turn_;
        const int64_t prev_prefix = prefix_;
        const int64_t prev_fork = fork_;
        const int64_t prev_reused_branch = reused_branch_;
        const int64_t prev_resumed_yielded_unread = last_resumed_yielded_unread_;
        const size_t orig_cur = cur_;
        const int orig_seq = active_seq_;
        std::vector<int64_t> prev_extra_marks;
        if (ephemeral) prev_extra_marks = extra_marks_;
        auto abort_ephemeral = [&]() -> int64_t {
            clock_ = prev_clock;
            cur_fresh_ = prev_cur_fresh;
            turn_ = prev_turn;
            prefix_ = prev_prefix;
            fork_ = prev_fork;
            reused_branch_ = prev_reused_branch;
            last_resumed_yielded_unread_ = prev_resumed_yielded_unread;
            extra_marks_ = std::move(prev_extra_marks);
            if (cur_ != orig_cur || active_seq_ != orig_seq) {
                cur_ = orig_cur;
                bind_seq(orig_seq);
            }
            return -1;
        };
        const int64_t n = (int64_t) ids.size();
        last_trace_ = ResumeTrace{};
        turn_ = -1;
        prefix_ = -1;
        reset_radix_request();
        cur_fresh_ = false;
        last_resumed_yielded_unread_ = 0;
        ++clock_;
        drain_disk_convs_locked();
        prune_dead_cow_locked();
        const int64_t best_lcp = o_.radix_prefix ? best_lcp_locked(ids) : 0;
        const auto resumed = [&](int64_t pos) {
            arm_radix_fork(best_lcp, pos, n);
            return pos;
        };
        std::vector<uint64_t> skip_disk_keys;
        std::vector<bool> skip_pin(pinned_.size(), false);
        std::vector<bool> skip_auto(auto_prefixes_.size(), false);
        bool skip_live_trim = false;
#if STRATA_POLY_HAVE_DISK_STORE
        std::vector<uint64_t> skip_bcs_ids;
        auto try_bcs_disk = [&](int64_t beat_tokens, bool* failed_after_reset = nullptr) -> int64_t {
            if (failed_after_reset) *failed_after_reset = false;
            if (!disk_ || !disk_->enabled()) return 0;
            for (;;) {
                const DiskMatch dm = disk_->best(ids.data(), ids.size());
                if (dm.tokens <= beat_tokens) return 0;
                if (std::find(skip_bcs_ids.begin(), skip_bcs_ids.end(), dm.entry_id) != skip_bcs_ids.end())
                    return 0;
                const int64_t got = restore_from_disk(dm);
                if (got < 0) return -1;
                if (got > 0) return got;
                skip_bcs_ids.push_back(dm.entry_id);
                if (failed_after_reset) *failed_after_reset = true;
            }
        };
#endif
        for (;;) {
            AutoPrefixPruneGuard auto_prune_guard(*this, &skip_auto);
            size_t best = cur_;
            int64_t at = 0, same = 0;
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (slots_[i].batch_locked) continue;
                const int64_t c = common(slots_[i].seq, ids), r = reach(i, c, n, allow_exact, !skip_live_trim);
                if (!multi_gpu_enabled()) {
                    if (r > at || (r == at && i == cur_)) best = i, at = r, same = c;
                } else {
                    if (r > at) {
                        best = i, at = r, same = c;
                    } else if (r == at && r > 0) {
                        const bool i_gpu = slots_[i].gpu_seq >= 0;
                        const bool b_gpu = slots_[best].gpu_seq >= 0;
                        if ((i_gpu && !b_gpu) ||
                            (i_gpu == b_gpu &&
                             (i == cur_ || (best != cur_ && slots_[i].stamp > slots_[best].stamp)))) {
                            best = i, at = r, same = c;
                        }
                    }
                }
            }
            // Pinned prefixes get the prompt further than any kept one (longest matching prefix wins; ties prefer
            // RAM-resident entries over lazy disk entries, then longer token match, then newer stamp).
            size_t best_pin = pinned_.size();
            int64_t best_far = at, best_same = 0;
            for (size_t i = 0; i < pinned_.size(); ++i) {
                if (i < skip_pin.size() && skip_pin[i]) continue;
                if (pinned_[i].disk_lazy && (pinned_[i].disk_path.empty() || !has_disk_pin_loader())) continue;
                const int64_t c = common(pinned_[i].slot.seq, ids);
                const int64_t f = pinned_[i].disk_lazy ? marked(pinned_[i].slot, c, n, allow_exact)
                                                       : pinned_reach(pinned_[i].slot, c, n, allow_exact);
                if (f > best_far) {
                    best_pin = i;
                    best_far = f;
                    best_same = c;
                } else if (f == best_far && best_pin < pinned_.size()) {
                    const bool cur_ram = !pinned_[i].disk_lazy;
                    const bool best_ram = !pinned_[best_pin].disk_lazy;
                    if ((cur_ram && !best_ram) ||
                        (cur_ram == best_ram &&
                         (c > best_same || (c == best_same && pinned_[i].stamp > pinned_[best_pin].stamp)))) {
                        best_pin = i;
                        best_same = c;
                    }
                } else if (f == at && at > 0 && best_pin == pinned_.size() && (f > 0)) {
                    best_pin = i;
                    best_same = c;
                }
            }
            // Auto-captured shared prefixes: longest match wins across slots_, pinned_, and auto_prefixes_;
            // ties prefer slots_ / explicit pinned_ over auto_prefixes_, and more recent stamp within auto_prefixes_.
            size_t best_auto = auto_prefixes_.size();
            int64_t best_auto_far = best_far, best_auto_same = 0;
            for (size_t i = 0; i < auto_prefixes_.size(); ++i) {
                if (i < skip_auto.size() && skip_auto[i]) continue;
                const PinnedEntry& p = auto_prefixes_[i];
                const bool disk_only = p.disk_lazy || (p.cow_id != 0 && !cow_has(p.cow_id));
                if (ephemeral_guard_ && disk_only) continue;
                const int64_t c = common(p.slot.seq, ids);
                const int64_t f = disk_only ? disk_auto_reach(p, c, n, allow_exact)
                                            : (p.cow_id != 0 ? marked(p.slot, c, n, allow_exact)
                                                             : pinned_reach(p.slot, c, n, allow_exact));
                if (f > best_auto_far ||
                    (f == best_auto_far && best_auto < auto_prefixes_.size() &&
                     (c > best_auto_same ||
                      (c == best_auto_same && auto_prefixes_[i].stamp > auto_prefixes_[best_auto].stamp)))) {
                    best_auto = i;
                    best_auto_far = f;
                    best_auto_same = c;
                } else if (f == best_far && best_far > 0 && best_auto == auto_prefixes_.size()) {
                    best_auto = i;
                    best_auto_same = c;
                }
            }
            // Dehydrated disk-backed conversations: longest match wins across all tiers; ties strictly prefer RAM.
            size_t best_disk = disk_convs_.size();
            const int64_t best_ram_or_auto = std::max(best_far, best_auto_far);
            int64_t best_disk_far = best_ram_or_auto, best_disk_same = 0;
            for (size_t i = 0; i < disk_convs_.size(); ++i) {
                const DiskConvEntry& d = disk_convs_[i];
                if (std::find(skip_disk_keys.begin(), skip_disk_keys.end(), d.key) != skip_disk_keys.end()) continue;
                const int64_t c = common(d.seq, ids);
                const int64_t f = marked_positions(d.mark_positions, c, n);
                if (f > best_disk_far ||
                    (f == best_disk_far && best_disk < disk_convs_.size() &&
                     (c > best_disk_same || (c == best_disk_same && d.stamp > disk_convs_[best_disk].stamp)))) {
                    best_disk = i;
                    best_disk_far = f;
                    best_disk_same = c;
                }
            }
            if (best_disk < disk_convs_.size() && best_disk_far > best_ram_or_auto) {
#if STRATA_POLY_HAVE_DISK_STORE
                if (const int64_t got = try_bcs_disk(best_disk_far); got < 0) return abort_ephemeral();
                else if (got > 0) return resumed(got);
#endif
                if (disk_convs_[best_disk].pending) {
                    const uint64_t wait_key = disk_convs_[best_disk].key;
                    if (o_.wait_disk_conv) o_.wait_disk_conv(wait_key);
                    drain_disk_convs_locked();
                    for (size_t i = 0; i < disk_convs_.size(); ++i) {
                        if (disk_convs_[i].key == wait_key && disk_convs_[i].pending) {
                            disk_convs_.erase(disk_convs_.begin() + (std::ptrdiff_t) i);
                            break;
                        }
                    }
                    continue;
                }
                const uint64_t disk_key = disk_convs_[best_disk].key;
                const DiskConvLoad dr = restore_disk_conv(best_disk, best_disk_far);
                if (ephemeral_refused_) return abort_ephemeral();
                if (dr == DiskConvLoad::ok) return resumed(best_disk_far);
                if (dr == DiskConvLoad::cut) {
                    erase_disk_conv_by_key(disk_key);
                    clear_slot_keep_gpu(cur_);
                    cur_fresh_ = true;
                    e_.reset();
                    return 0;
                }
                if (dr == DiskConvLoad::corrupt) {
                    erase_disk_conv_by_key(disk_key);
                    continue;
                }
                skip_disk_keys.push_back(disk_key);
                continue;
            }
            if (best_auto < auto_prefixes_.size() && best_auto_far > best_far) {
                ScopedValueGuard auto_load_guard(loading_auto_prefix_, best_auto);
#if STRATA_POLY_HAVE_DISK_STORE
                if (const int64_t got = try_bcs_disk(best_auto_far); got < 0) return abort_ephemeral();
                else if (got > 0) return resumed(got);
#endif
                const bool disk_only = auto_prefixes_[best_auto].disk_lazy ||
                    (auto_prefixes_[best_auto].cow_id != 0 && !cow_has(auto_prefixes_[best_auto].cow_id));
                if (disk_only) {
                    if (ephemeral_guard_) {
                        if (best_auto < skip_auto.size()) skip_auto[best_auto] = true;
                        continue;
                    }
                    size_t idx = best_auto;
                    const DiskPrefixLoad hr = hydrate_disk_auto_prefix(idx);
                    if (hr == DiskPrefixLoad::corrupt) {
                        release_slot_kv_cow(auto_prefixes_[best_auto].slot);
                        auto_prefixes_.erase(auto_prefixes_.begin() + (std::ptrdiff_t) best_auto);
                        if (best_auto < skip_auto.size())
                            skip_auto.erase(skip_auto.begin() + (std::ptrdiff_t) best_auto);
                        continue;
                    }
                    if (hr == DiskPrefixLoad::memory) {
                        if (best_auto < skip_auto.size()) skip_auto[best_auto] = true;
                        continue;
                    }
                    best_auto = idx;
                    loading_auto_prefix_ = best_auto;
                    // The file may have been replaced since header-only indexing. Re-run
                    // selection if its verified marks differ at the requested boundary.
                    // Never pass an index-only position to from_pinned().
                    const Slot& verified = auto_prefixes_[best_auto].slot;
                    if (marked(verified, common(verified.seq, ids), n, allow_exact) != best_auto_far) {
                        skip_auto.assign(auto_prefixes_.size(), false);
                        continue;
                    }
                }
                const uint64_t cid = auto_prefixes_[best_auto].cow_id;
                const uint64_t kv_cid = auto_prefixes_[best_auto].slot.kv_cow_id;
                const int64_t got = from_pinned(auto_prefixes_[best_auto].slot, best_auto_far, " (shared prefix)", cid);
                if (got < 0) return abort_ephemeral();
                if (got > 0 || (cid == 0 && kv_cid == 0)) {
                    auto_prefixes_[best_auto].stamp = clock_;
                    return resumed(got);
                }
                // The CoW mount failed: a disk-backed entry is read from its file in this same request, another
                // one is dropped.
                if (!auto_prefixes_[best_auto].disk_path.empty()) {
                    dehydrate_auto_entry(auto_prefixes_[best_auto]);
                } else {
                    cow_release(cid);
                    release_slot_kv_cow(auto_prefixes_[best_auto].slot);
                    auto_prefixes_.erase(auto_prefixes_.begin() + (std::ptrdiff_t) best_auto);
                    if (best_auto < skip_auto.size()) skip_auto.erase(skip_auto.begin() + (std::ptrdiff_t) best_auto);
                }
                continue;
            }
            if (best_pin < pinned_.size() && best_far > at) {
#if STRATA_POLY_HAVE_DISK_STORE
                if (const int64_t got = try_bcs_disk(best_far); got < 0) return abort_ephemeral();
                else if (got > 0) return resumed(got);
#endif
                if (pinned_[best_pin].disk_lazy) {
                    bool erase_corrupt = false;
                    const DiskConvLoad dr = restore_disk_pin(best_pin, best_far, &erase_corrupt);
                    if (ephemeral_refused_) return abort_ephemeral();
                    if (dr == DiskConvLoad::ok) {
                        cur_fresh_ = true;
                        if (best_auto < auto_prefixes_.size() && best_auto_far == best_far && best_far > 0)
                            auto_prefixes_[best_auto].stamp = clock_;
                        return resumed(best_far);
                    }
                    if (erase_corrupt && best_pin < pinned_.size()) {
                        release_slot_kv_cow(pinned_[best_pin].slot);
                        pinned_.erase(pinned_.begin() + (std::ptrdiff_t) best_pin);
                        if (best_pin < skip_pin.size()) skip_pin.erase(skip_pin.begin() + (std::ptrdiff_t) best_pin);
                    } else if (best_pin < skip_pin.size()) {
                        skip_pin[best_pin] = true;
                    }
                    if (dr == DiskConvLoad::cut) {
                        clear_slot_keep_gpu(cur_);
                        cur_fresh_ = true;
                        e_.reset();
                        return 0;
                    }
                    continue;
                }
                const int64_t got = from_pinned(pinned_[best_pin].slot, best_far);
                if (got < 0) return abort_ephemeral();
                pinned_[best_pin].stamp = clock_;
                if (best_auto < auto_prefixes_.size() && best_auto_far == best_far && best_far > 0)
                    auto_prefixes_[best_auto].stamp = clock_;
                return resumed(got);
            }
#if STRATA_POLY_HAVE_DISK_STORE
            {
                bool bcs_reset = false;
                const int64_t got = try_bcs_disk(at, &bcs_reset);
                if (got < 0) return abort_ephemeral();
                if (got > 0) return resumed(got);
                if (bcs_reset) {
                    // The failed restore already cleared slots_[cur_] and reset
                    // the engine, so falling through would return a stale `at`
                    // on an empty engine. Read from the start instead; the
                    // pinned/auto branches above are safe to fall through because
                    // from_pinned() rebuilds cur() from the pinned slot.
                    cur_fresh_ = true;
                    return 0;
                }
            }
#endif
            const bool best_on_gpu = (best == cur_) || (multi_gpu_enabled() && slots_[best].gpu_seq >= 0);
            if (at == 0) {
                // nothing kept starts like this
                if (multi_gpu_enabled()) {
                    const auto [idx, phys] = acquire_gpu_slot_for_new_conv(slots_.size());
                    if (phys < 0) return abort_ephemeral();
                    cur_ = idx;
                    bind_seq(phys);
                    clear_slot_keep_gpu(cur_);
                    cur_fresh_ = true;
                    e_.reset();
                } else {
                    if (!cur().seq.empty()) {
                        if (park(slots_.size(), nullptr, true)) {
                            const size_t old = cur_;
                            detach_gpu_from_slot(old);
                            cur_ = take(old);
                            attach_gpu_to_slot(cur_, active_seq_);
                        } else if (ephemeral_refused_) {
                            return abort_ephemeral();
                        }
                    }
                    clear_slot_keep_gpu(cur_);
                    cur_fresh_ = true;
                    e_.reset();
                }
            } else if (!best_on_gpu || at < len(slots_[best])) {
                if (!best_on_gpu && ephemeral_guard_ && !slots_[best].ephemeral) {
                    Slot src = slots_[best];
                    const int64_t got = from_pinned(src, at, " (branched)");
                    if (got < 0) return abort_ephemeral();
                    if (best_pin < pinned_.size() && best_far == at && at > 0) pinned_[best_pin].stamp = clock_;
                    if (best_auto < auto_prefixes_.size() && best_auto_far == at && at > 0)
                        auto_prefixes_[best_auto].stamp = clock_;
                    return resumed(got);
                }
                const bool full_live = best_on_gpu;
                const bool live_trim = full_live && e_.state_bytes() > 0 && !has_mark(slots_[best], at);
                BlobPtr live_mark_buf;
                if (live_trim) {
                    live_mark_buf = blob(e_.state_bytes());
                    if (!live_mark_buf) {
                        skip_live_trim = true;
                        continue;
                    }
                }
                if (best_on_gpu && best != cur_) {
                    cur_ = best;
                    bind_seq(slots_[best].gpu_seq);
                }
                constexpr int64_t kLinearTurnTailMax = 128;
                const Slot& target = slots_[best];
                const int64_t turn_pos = target.last_turn;
                const bool at_turn_tail =
                    (at == turn_pos) || (stateless_kv() && at > turn_pos && at <= target.prompt);
                const bool turn_tail_geom = turn_pos > 0 && at_turn_tail &&
                                            same >= turn_pos && target.prompt >= turn_pos &&
                                            target.prompt - turn_pos <= kLinearTurnTailMax;
                const bool base_turn_tail = o_.radix_prefix && turn_tail_geom;
                const bool multi_turn_tail = multi_gpu_enabled() && full_live && !ephemeral_guard_ && turn_tail_geom;
                const bool hdr_match =
                    (base_turn_tail || multi_turn_tail) &&
                    turn_header_matches(target, ids, turn_pos, std::min(len(target), target.prompt), n);
                // With `o_.radix_prefix`, preserve PR #788's `same_turn_tail` (preventing false `reused_branch_`
                // churn on linear turns) while rejecting shared-opener role conflicts (e.g. `<|im_start|> assistant`
                // vs `<|im_start|> user` where `same == turn_pos + 1` and `!hdr_match`). In default single-seq mode
                // (`!o_.radix_prefix && !multi_gpu_enabled()`), keep `branch()` before prefill so cancelled prefills
                // (`eager-evict-4g`) and divergent siblings keep their fallback intact, while `park()` eagerly drops
                // obsolete same-session snapshots once committed. Under multi-resident GPU mode, a confirmed
                // `hdr_match` rolls back in-place on the live GPU sequence while divergent siblings (`!hdr_match`)
                // still branch.
                const bool shared_opener_role_conflict =
                    base_turn_tail && same == turn_pos + 1 && turn_pos + 1 < len(target) && turn_pos + 1 < n && !hdr_match;
                const bool same_turn_tail =
                    (base_turn_tail && !shared_opener_role_conflict) || (multi_turn_tail && hdr_match);
                const bool linear_continue =
                    (ephemeral_guard_ && !target.ephemeral) ? false : (same >= target.prompt || same_turn_tail);
                if (o_.radix_prefix && !linear_continue) reused_branch_ = at;
                if (!full_live && !enter(best, at)) {
                    if (ephemeral_refused_) return abort_ephemeral();
                    cur_fresh_ = true;
                    return 0;
                }
                // The conversation is left at `at`.  If the prompt the client sent for it went on from there, the
                // client may send that again, so the conversation is parked and this one goes on in a copy.
                if (linear_continue) {
                    const Clock::time_point ct0 = Clock::now();
                    cut(cur(), at);
                    last_trace_.cut_ms += std::chrono::duration<double, std::milli>(Clock::now() - ct0).count();
                } else if (!branch(at, full_live)) {
                    if (ephemeral_refused_) return abort_ephemeral();
                    const Clock::time_point ct0 = Clock::now();
                    cut(cur(), at);
                    last_trace_.cut_ms += std::chrono::duration<double, std::milli>(Clock::now() - ct0).count();
                    if (ephemeral_guard_) cur_fresh_ = true;
                } else if (ephemeral_guard_) {
                    cur_fresh_ = true;
                }
                ensure_stateless_mark(cur(), at);
                cur().adopted_tail = false;
                cur().turn_prompt_end = -1;
                cur().yielded_unread = 0;
                if (live_trim) {
                    e_.load_state(nullptr, at);
                    materialize_live_mark(cur(), at, std::move(live_mark_buf));
                } else {
                    e_.load_state(state_ptr_for_load(cur(), at), at);
                }
                if (cur().kv_cow_id != 0) {
                    if (cow2_bound_id() != cur().kv_cow_id) {
                        release_slot_kv_cow(cur());
                        cur().rows.clear();
                    } else if (at < cur().kv_cow_len) {
                        cur().kv_cow_len = at;
                        cur().rows.clear();
                    }
                }
            } else if (ephemeral_guard_ && best_on_gpu && !slots_[best].ephemeral && at == len(slots_[best])) {
                if (n == len(slots_[best])) {
                    // Exact full-length hit on a live non-ephemeral conversation: leave cur_ completely read-only,
                    // and keep cur_fresh_ = false so mark_cur_ephemeral(true) never demotes cur_.
                    clock_ = prev_clock;
                    cur_fresh_ = false;
                    turn_ = prev_turn;
                    prefix_ = prev_prefix;
                    fork_ = prev_fork;
                    reused_branch_ = prev_reused_branch;
                    last_resumed_yielded_unread_ = prev_resumed_yielded_unread;
                    extra_marks_ = std::move(prev_extra_marks);
                    return at;
                }
                if (best != cur_) {
                    cur_ = best;
                    bind_seq(slots_[best].gpu_seq);
                }
                // Extending past a live non-ephemeral cur() during an ephemeral warm-up must never mutate cur()
                // in-place (cancel/rewind or appended tokens would corrupt or wipe it). Branch into a fresh slot
                // (or park/reset when cur() has no checkpoints, e.g. after adopt()).
                int64_t branch_at = marked(cur(), at, n, /*allow_exact=*/true);
                if (stateless_kv() && at >= kStatelessMinMatch && branch_at < at) branch_at = at;
                bool live_branched = false;
                bool tried_park_failed = false;
                if (o_.checkpoints > 0 && e_.state_bytes() > 0 && at > branch_at && at >= kLiveTrimMinMatch) {
                    bool pos_ok = true;
                    if constexpr (requires(const E& e) { e.pos(); }) {
                        pos_ok = (at <= e_.pos());
                    }
                    if (pos_ok && at >= live_trim_floor()) {
                        if (BlobPtr live_mark_buf = blob(e_.state_bytes())) {
                            if (branch(at, /*full_live=*/true)) {
                                cur_fresh_ = true;
                                cur().adopted_tail = false;
                                cur().turn_prompt_end = -1;
                                e_.load_state(nullptr, at);
                                materialize_live_mark(cur(), at, std::move(live_mark_buf));
                                if (cur().kv_cow_id != 0) {
                                    if (cow2_bound_id() != cur().kv_cow_id) {
                                        release_slot_kv_cow(cur());
                                        cur().rows.clear();
                                    } else if (at < cur().kv_cow_len) {
                                        cur().kv_cow_len = at;
                                        cur().rows.clear();
                                    }
                                }
                                live_branched = true;
                            } else if (ephemeral_refused_) {
                                return abort_ephemeral();
                            } else {
                                tried_park_failed = true;
                            }
                        }
                    }
                }
                if (!live_branched) {
                    if (branch_at == 0) {
                        if (multi_gpu_enabled()) {
                            const auto [idx, phys] = acquire_gpu_slot_for_new_conv(best);
                            if (phys < 0) return abort_ephemeral();
                            cur_ = idx;
                            bind_seq(phys);
                            clear_slot_keep_gpu(cur_);
                            cur_fresh_ = true;
                            e_.reset();
                            at = 0;
                        } else {
                            if (!tried_park_failed && !cur().seq.empty()) {
                                if (park(slots_.size(), nullptr, true)) {
                                    const size_t old = cur_;
                                    detach_gpu_from_slot(old);
                                    cur_ = take(old);
                                    attach_gpu_to_slot(cur_, active_seq_);
                                } else if (ephemeral_refused_) {
                                    return abort_ephemeral();
                                }
                            }
                            clear_slot_keep_gpu(cur_);
                            cur_fresh_ = true;
                            e_.reset();
                            at = 0;
                        }
                    } else {
                        if (!tried_park_failed && !branch(branch_at, /*full_live=*/true)) {
                            if (ephemeral_refused_) return abort_ephemeral();
                            cut(cur(), branch_at);
                        } else if (tried_park_failed) {
                            cut(cur(), branch_at);
                        }
                        ensure_stateless_mark(cur(), branch_at);
                        cur_fresh_ = true;
                        cur().adopted_tail = false;
                        cur().turn_prompt_end = -1;
                        e_.load_state(state_ptr_for_load(cur(), branch_at), branch_at);
                        if (cur().kv_cow_id != 0) {
                            if (cow2_bound_id() != cur().kv_cow_id) {
                                release_slot_kv_cow(cur());
                                cur().rows.clear();
                            } else if (branch_at < cur().kv_cow_len) {
                                cur().kv_cow_len = branch_at;
                                cur().rows.clear();
                            }
                        }
                        at = branch_at;
                    }
                }
            } else if (best_on_gpu && at == len(slots_[best])) {
                if (best != cur_) {
                    cur_ = best;
                    bind_seq(slots_[best].gpu_seq);
                }
                last_resumed_yielded_unread_ = cur().yielded_unread;
                cur().yielded_unread = 0;
            }
            if (best_pin < pinned_.size() && best_far == at && at > 0) pinned_[best_pin].stamp = clock_;
            if (best_auto < auto_prefixes_.size() && best_auto_far == at && at > 0) auto_prefixes_[best_auto].stamp = clock_;
            cur().expected_turn = -1;
            cur().incomplete = false;
            cur().explicit_prefix_reported = false;
            cur().stamp = clock_;
            return resumed(at);
        }
    }

    /// One more checkpoint of the prompt resume() took up: where its chat's last turn begins, which the server
    /// knows from the template.  The chat's next request renders the conversation up to there as this one does,
    /// but this turn's header and reply not always in the same tokens (a template drops the reply's thinking), so
    /// the checkpoint before the prompt's last token is seldom where it goes on from.  A place the read does not
    /// pass adds none.
    void turn_at(int64_t at) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        turn_ = at;
        cur().expected_turn = at > 0 ? at : -1;
        if (at > len(cur())) {
            cur().adopted_tail = false;
            cur().turn_prompt_end = -1;
        }
        if (at > 0 && at <= len(cur())) cur().known_turn = at;
        if (at > 0 && has_mark(cur(), at)) cur().last_turn = at;
    }

    /// One more checkpoint of the prompt resume() took up: where its static system/tools prefix ends.
    /// Records `known_prefix` for same-session eviction isolation even when `auto_prefix_mib == 0`,
    /// while remaining a strict no-op for checkpoints and read splitting when `auto_prefix_mib == 0`.
    void prefix_at(int64_t at) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (at > 0) {
            cur().known_prefix = at;
            cur().explicit_prefix_reported = true;
        }
        if (o_.auto_prefix_mib < 1) return;
        prefix_ = at;
        if (at > 0 && has_mark(cur(), at)) cur().last_prefix = at;
    }

    /// Explicit client cache breakpoints (up to 4) for the prompt resume() took up.
    /// Strict no-op when radix_prefix is false or checkpoints < 1 so the default path stays byte-identical.
    void extra_marks(const std::vector<int64_t>& marks) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        extra_marks_.clear();
        if (!o_.radix_prefix || o_.checkpoints < 1) return;
        for (int64_t p : marks)
            if (p > 0) extra_marks_.push_back(p);
        std::sort(extra_marks_.begin(), extra_marks_.end());
        extra_marks_.erase(std::unique(extra_marks_.begin(), extra_marks_.end()), extra_marks_.end());
        if (extra_marks_.size() > kMaxExtraMarks)
            extra_marks_.erase(extra_marks_.begin(), extra_marks_.end() - kMaxExtraMarks);
        // A resumed checkpoint can coincide with a newly requested breakpoint.
        for (Checkpoint& m : cur().marks)
            if (is_extra_mark(m.pos)) m.explicit_mark = true;
    }

    /// The dynamically armed Radix fork-point position once its checkpoint is captured on cur(), else -1.
    int64_t active_fork_pos() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return (o_.radix_prefix && fork_ > 0 && has_mark(cur(), fork_)) ? fork_ : -1;
    }

    /// The checkpoint position reused/branched from `slots_` during resume() once confirmed on cur(), else -1.
    int64_t reused_branch_pos() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return (o_.radix_prefix && reused_branch_ > 0 && has_mark(cur(), reused_branch_)) ? reused_branch_ : -1;
    }

    /// Diagnostic/test helper: the currently armed Radix fork-point position (-1 when none).
    int64_t armed_fork_pos() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return fork_;
    }

    /// Diagnostic/test helper: the currently armed Radix fine-grained tail checkpoint (-1 when none).
    int64_t armed_tail_mark_pos() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return tail_mark_;
    }

    /// Suppress mid-read tail & periodic checkpoints for the current request (e.g. a single-pack BCO co-read
    /// where splitting at `tail_mark_` or `every` would force 2 passes over MoE weights). Normal end-of-prompt
    /// checkpointing and explicit turn/prefix/fork/extra marks remain intact, and the next resume() re-enables them.
    void suppress_tail_mark() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        tail_mark_ = -1;
        tail_every_ = -1;
        suppress_every_ = true;
    }

    /// Of `want` tokens from position `at`, how many to read before the next checkpoint is due.
    int64_t until_checkpoint(int64_t at, int64_t want) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (o_.checkpoints < 1) return want;
        if (o_.every > 0 && !suppress_every_) want = std::min(want, (at / o_.every + 1) * o_.every - at);
        if (turn_ > at) want = std::min(want, turn_ - at);
        if (prefix_ > at) want = std::min(want, prefix_ - at);
        if (fork_ > at) want = std::min(want, fork_ - at);
        if (tail_mark_ > at) want = std::min(want, tail_mark_ - at);
        for (int64_t p : extra_marks_)
            if (p > at) want = std::min(want, p - at);
        return want;
    }

    /// Before the engine reads the token at `at`; `last` says it is the prompt's last.  Takes a checkpoint if one is
    /// due.  One sits before the last token of every prompt, so coming back to it leaves a token to read and the
    /// logits that come with it.
    void before(int64_t at, bool last) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (o_.checkpoints < 1 || at < 1) return;
        const bool is_extra = is_extra_mark(at);
        if (!last && at != turn_ && at != prefix_ && at != fork_ && at != tail_mark_ && !is_extra &&
            (o_.every < 1 || suppress_every_ || at % o_.every != 0))
            return;
        if (const BlobPtr b = mark(at, is_extra)) e_.save_state(b->data());
        if (at == turn_ && has_mark(cur(), at)) cur().last_turn = at;
        if (at == prefix_ && has_mark(cur(), at)) cur().last_prefix = at;
        if (at == fork_ && has_mark(cur(), at)) cur().last_fork = at;
    }

    /// For an engine that reads past checkpoints in one go, of n tokens from `at`: the checkpoints due after the
    /// read's first token.  `out` gets, for each, how many of the read's tokens come before it and where its
    /// state_bytes() go; null where no state is wanted, and the engine still breaks its work there as if one
    /// were.  The engine writes a state when it has it.  The checkpoints are the conversation's once read() has
    /// the read's tokens, and not at all when the read is given up (rewind()).
    ///
    /// A state is wanted for the checkpoints the conversation would still have, had each been taken in turn as
    /// before() takes one.  A long prompt has more due than are kept, and a state can be hundreds of MiB.
    void inside(int64_t at, int64_t n, std::vector<std::pair<int64_t, uint8_t*>>& out) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        out.clear();
        due_.clear();
        after_.clear();
        if (o_.checkpoints < 1) return;
        std::vector<int64_t> due;
        if (o_.every > 0 && !suppress_every_)
            for (int64_t p = (at / o_.every + 1) * o_.every; p < at + n; p += o_.every) due.push_back(p);
        auto add_due = [&](int64_t pos) {
            if (pos > at && pos < at + n && !std::binary_search(due.begin(), due.end(), pos))
                due.insert(std::upper_bound(due.begin(), due.end(), pos), pos);
        };
        add_due(turn_);
        add_due(prefix_);
        add_due(fork_);
        add_due(tail_mark_);
        for (int64_t p : extra_marks_) add_due(p);
        if (due.empty()) return;
        for (const Checkpoint& m : cur().marks) after_.push_back(m.pos);
        for (const int64_t p : due) {
            after_.push_back(p);
            while (after_.size() > (size_t) o_.checkpoints)
                after_.erase(after_.begin() + (std::ptrdiff_t) drop_for_current(after_));
        }
        const size_t due_bytes = raw_state_bytes_of();
        for (const int64_t p : due) {
            const bool stays = std::find(after_.begin(), after_.end(), p) != after_.end();
            due_.push_back({p, stays ? blob(due_bytes) : nullptr, is_extra_mark(p)});
            out.emplace_back(p - at, due_.back().state ? due_.back().state->data() : nullptr);
        }
    }

    /// The engine has read these tokens.  A read that inside() was asked about is done with them, and its
    /// checkpoints take their places.
    void read(const int32_t* t, int64_t n) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        Slot& s = cur();
        s.seq.insert(s.seq.end(), t, t + n);
        if (turn_ > 0 && turn_ <= len(s)) s.known_turn = turn_;
        if (due_.empty()) return;
        const auto stays = [&](const Checkpoint& m) {
            return m.state && std::find(after_.begin(), after_.end(), m.pos) != after_.end();
        };
        if (!needs_state_compaction()) {
            std::vector<Checkpoint> marks;
            for (const Checkpoint& m : s.marks)
                if (stays(m)) marks.push_back(m);
            for (const Checkpoint& m : due_)
                if (stays(m)) marks.push_back(m);
            s.marks = std::move(marks);
        } else {
            // Drop non-staying old marks first, then compact each staying raw due mark through idle h_state_
            // scratch and free its raw blob BEFORE allocating the compact BF16 blob (peak <= F32 peak).
            std::vector<Checkpoint> kept_old;
            for (Checkpoint& m : s.marks)
                if (stays(m)) kept_old.push_back(std::move(m));
            s.marks = std::move(kept_old);
            for (Checkpoint& m : due_) {
                if (!stays(m)) {
                    m.state.reset();
                    continue;
                }
                if constexpr (detail::HasRawStateApi<E>::value) {
                    e_.pack_state_stage(m.state->data());
                    m.state.reset();
                    BlobPtr compact = blob(e_.state_bytes());
                    if (compact) {
                        e_.pack_state_take(compact->data());
                        s.marks.push_back({m.pos, std::move(compact), m.explicit_mark});
                    }
                }
            }
        }
        if (turn_ > 0 && has_mark(s, turn_)) s.last_turn = turn_;
        if (prefix_ > 0 && has_mark(s, prefix_)) s.last_prefix = prefix_;
        if (fork_ > 0 && has_mark(s, fork_)) s.last_fork = fork_;
        due_.clear();
    }

    /// A read was given up part way: what it left in the engine is not the conversation's, and the checkpoints
    /// inside it are not taken.  The conversation goes back to its last checkpoint, which the engine is left
    /// at, or is forgotten when it has none.  Returns where the conversation is then.
    int64_t rewind() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        due_.clear();
        reset_radix_request();
        Slot& s = cur();
        if (s.marks.empty()) {
            clear_slot_keep_gpu(cur_);
            e_.reset();
            return 0;
        }
        const int64_t at = s.marks.back().pos;
        cut(s, at);
        s.incomplete = true;
        e_.load_state(state_ptr_for_load(s, at), at);
        return at;
    }
    /// The first n tokens of the conversation are the prompt the client sent.
    void prompt_was(int64_t n) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (n > len(cur())) cur().incomplete = true;
        cur().prompt = std::min(n, len(cur()));
    }
    /// Mark or clear the current live slot as an ephemeral warm-up that must never be parked or evict real dialogs.
    /// When `v` is true, never demotes an existing non-ephemeral conversation that resume() reused in-place.
    void mark_cur_ephemeral(bool v = true) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (!v) {
            cur().ephemeral = false;
            cur_fresh_ = false;
        } else if (cur_fresh_ || cur().seq.empty()) {
            cur().ephemeral = true;
        }
    }

    /// After an engine error: the conversation being read is lost.  The caller resets the engine.
    void drop() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        drain_pending_kv_cow_releases_locked();
        clear_slot_keep_gpu(cur_);
        cur_fresh_ = false;
        due_.clear();
        turn_ = -1;
        prefix_ = -1;
        reset_radix_request();
    }

    /// A change that makes every held sequence stale (a control-vector switch): forget all of them, not just the
    /// current one, so resume() cannot restore a state computed with the other setting.  The caller resets the engine.
    void drop_all() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        drain_pending_kv_cow_releases_locked();
        for (auto& s : slots_) clear_slot(s);
        for (auto& p : pinned_) release_slot_kv_cow(p.slot);
        pinned_.clear();
        seq_owner_.assign((size_t) max_gpu_seqs_, slots_.size());
        cur_ = 0;
        active_seq_ = 0;
        slots_[0].gpu_seq = 0;
        seq_owner_[0] = 0;
        cur_fresh_ = false;
        last_resumed_yielded_unread_ = 0;
        due_.clear();
        after_.clear();
        turn_ = -1;
        prefix_ = -1;
        reset_radix_request();
    }


    /// The engine's sequence is about to hold another conversation, read elsewhere (a batch slot's copy): the one
    /// it holds is parked, as resume() parks it, or forgotten.  adopt() then says what it holds.
    void leave() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        drain_pending_kv_cow_releases_locked();
        if (!cur().seq.empty() && park(slots_.size(), nullptr, true)) {
            const size_t old = cur_;
            const int phys = active_seq_;
            detach_gpu_from_slot(old);
            cur_ = take(old);
            attach_gpu_to_slot(cur_, phys);
        }
        clear_slot_keep_gpu(cur_);
        cur_fresh_ = false;
        due_.clear();
        turn_ = -1;
        prefix_ = -1;
        reset_radix_request();
    }
    /// Monotonic lineage token for the conversation currently in the engine (0 when empty).
    /// Passed through batch slot `copy_seq` hops so `adopt()` only inherits parked checkpoints/rows from
    /// an exact-provenance predecessor and never mixes independent evaluations (e.g. `BCO`).
    uint64_t current_lineage() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        Slot& s = cur();
        if (s.seq.empty()) return 0;
        if (s.lineage_id == 0) s.lineage_id = ++next_lineage_;
        return s.lineage_id;
    }
    /// Original pre-batch prompt length of the conversation currently in the engine (-1 when empty).
    int64_t current_turn_prompt_end() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const Slot& s = cur();
        if (s.seq.empty()) return -1;
        if (s.turn_prompt_end > 0 && s.turn_prompt_end <= len(s)) return s.turn_prompt_end;
        return s.prompt > 0 ? std::min(s.prompt, len(s)) : -1;
    }

    /// The engine holds `seq` now, with the state at its end: a prompt that goes on from there reads none of it.
    /// When `origin_lineage` is non-zero (batch-slot promotion of a `copy_seq(0, slot)` copy via `from_slot()`),
    /// zero-copy inherits checkpoints, saved rows, and turn/prefix metadata strictly from an exact-lineage parked
    /// predecessor in `slots_` so promoting a mid-decode `--batch` slot back to solo neither drops its `turn_at`
    /// checkpoint nor duplicates already-parked rows in RAM, while never mixing independent evaluations (`BCO`).
    void adopt(std::vector<int32_t> seq, uint64_t origin_lineage = 0, int64_t origin_prompt = -1,
               bool incomplete = false) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        drain_pending_kv_cow_releases_locked();
        Slot next;
        next.seq = std::move(seq);
        const int64_t n = len(next);
        next.prompt = n;
        next.stamp = ++clock_;
        next.lineage_id = origin_lineage != 0 ? origin_lineage : ++next_lineage_;
        next.incomplete = incomplete;
        if (origin_prompt > 0 && origin_prompt <= n) next.turn_prompt_end = origin_prompt;
        if (origin_lineage != 0) {
            size_t best_p = slots_.size();
            int64_t best_end = 0;
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (i == cur_ || slots_[i].batch_locked || slots_[i].seq.empty()) continue;
                const Slot& p = slots_[i];
                if (p.lineage_id != origin_lineage) continue;
                const int64_t p_end = deepest_pos(p);
                if (p_end <= 0 || p_end > n || p.marks.empty() || p.marks.back().pos != p_end) continue;
                if (saved(p) < p_end || !prefix_matches(p, next, p_end)) continue;
                bool valid = true;
                int64_t covered = 0;
                if (p.kv_cow_id != 0) {
                    if (!cow2_has(p.kv_cow_id)) continue;
                    covered = std::min(p.kv_cow_len, p_end);
                }
                for (const Rows& r : p.rows) {
                    if (covered >= p_end) break;
                    if (!r.blob || r.keep <= 0 || r.first != covered) {
                        valid = false;
                        break;
                    }
                    covered += std::min(r.keep, p_end - covered);
                }
                if (!valid || covered != p_end) continue;
                for (const Checkpoint& m : p.marks) {
                    if (m.pos <= 0 || m.pos > p_end || !m.state) {
                        valid = false;
                        break;
                    }
                }
                if (!valid) continue;
                if (p_end > best_end ||
                    (p_end == best_end && best_p < slots_.size() &&
                     (p.marks.size() > slots_[best_p].marks.size() ||
                      (p.marks.size() == slots_[best_p].marks.size() && p.stamp > slots_[best_p].stamp)))) {
                    best_p = i;
                    best_end = p_end;
                }
            }
            if (best_p < slots_.size()) {
                const Slot& p = slots_[best_p];
                if (o_.checkpoints > 0) {
                    next.marks = p.marks;
                    while (next.marks.size() > (size_t) o_.checkpoints) {
                        std::vector<int64_t> pos;
                        for (const Checkpoint& m : next.marks) pos.push_back(m.pos);
                        next.marks.erase(next.marks.begin() + (std::ptrdiff_t) drop_of(pos));
                    }
                }
                const bool inherit_cow_ok =
                    p.kv_cow_id == 0 ||
                    (cow2_has(p.kv_cow_id) && cow2_bound_id() == p.kv_cow_id &&
                     (!detail::HasKvCowBoundLenApi<E>::value ||
                      (p.kv_cow_len > 0 && cow2_bound_len() >= std::min(p.kv_cow_len, best_end))));
                if (inherit_cow_ok) {
                    if (p.kv_cow_id != 0 && cow2_retain(p.kv_cow_id)) {
                        next.kv_cow_id = p.kv_cow_id;
                        next.kv_cow_len = std::min(p.kv_cow_len, best_end);
                    }
                    if (p.kv_cow_id == 0 || next.kv_cow_id != 0) {
                        for (const Rows& r : p.rows) {
                            if (r.first >= best_end) break;
                            next.rows.push_back({r.blob, r.first, r.count, std::min(r.keep, best_end - r.first)});
                        }
                    }
                }
                if (p.last_turn > 0 && p.last_turn <= best_end && has_mark(next, p.last_turn))
                    next.last_turn = p.last_turn;
                const int64_t kt = known_turn_pos(p);
                if (kt > 0 && kt <= best_end) next.known_turn = kt;
                if (p.expected_turn > 0) next.expected_turn = p.expected_turn;
                if (p.incomplete) next.incomplete = true;
                if (p.last_prefix > 0 && p.last_prefix <= best_end && has_mark(next, p.last_prefix))
                    next.last_prefix = p.last_prefix;
                const int64_t kp = explicit_prefix_len(p);
                if (kp > 0 && kp <= best_end) next.known_prefix = kp;
                if (p.last_fork > 0 && p.last_fork <= best_end && has_mark(next, p.last_fork))
                    next.last_fork = p.last_fork;
                const int64_t p_prompt_end =
                    (p.turn_prompt_end > 0 && p.turn_prompt_end <= best_end) ? p.turn_prompt_end
                                                                              : std::min(best_end, p.prompt);
                if (p_prompt_end > 0 && p_prompt_end <= n) next.turn_prompt_end = p_prompt_end;
                // Only bypass the 64-token non-prefix_at turn guard when the exact-lineage predecessor
                // was ALREADY a near-tip turn (<= 64 tokens past `kt`) before batch decoding grew it.
                if (!next.incomplete && kt > 0 && (best_end - kt) <= 64) next.adopted_tail = true;
                const size_t full_blocks = (size_t) (best_end / 4096);
                const size_t copy_blocks = std::min(full_blocks, p.disk_blocks.size());
                next.disk_blocks.assign(p.disk_blocks.begin(), p.disk_blocks.begin() + (std::ptrdiff_t) copy_blocks);
            }
        }
        // A promoted follower slot keeps origin_lineage == 0 so it never inherits parked marks/rows,
        // and an origin_lineage != 0 promotion can also decline a stale parked CoW entry; bind the
        // engine's live prefix slab in either case so later park() only saves rows past it.
        if (next.kv_cow_id == 0 && next.rows.empty() && cow2_supported()) {
            const uint64_t bid = cow2_bound_id();
            const int64_t blen = cow2_bound_len();
            if (bid != 0 && blen > 0 && blen <= n && cow2_has(bid) && cow2_retain(bid)) {
                next.kv_cow_id = bid;
                next.kv_cow_len = blen;
            }
        }
        assign_slot_keep_gpu(cur_, std::move(next));
        cur_fresh_ = false;
        due_.clear();
        turn_ = -1;
        prefix_ = -1;
        reset_radix_request();
    }

    // A session file's part of the conversation in the engine, to come back to in another run of the engine
    // (SAVE and RESTORE in main.cpp, which bind the file to the model and hash it).  The bytes, in order: a Saved,
    // the tokens, each checkpoint's position and state with the state at the conversation's end as the last,
    // then the rows in pieces of Saved::piece_rows rows, each as the engine's save_rows() writes it.
    //
    // Of the conversation's checkpoints a file has the last two: where its last turn began and the end of its
    // prompt, which is where its next turn goes on from when not from its end.  A state is 63 MiB of Qwen3.6's,
    // and with all of them the file of a 24K conversation was half states.  An edit before those two is read
    // from the start after a restore.
    struct Saved {
        uint64_t row_bytes, state_bytes, tokens, prompt, marks, piece_rows;
    };
    /// What save() writes for the conversation as it stands; 0: the engine holds none.
    uint64_t save_bytes() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return slot_save_bytes(cur());
    }
    /// put(data, bytes) gets save_bytes() bytes, the rows in pieces of `piece` bytes at most, and returns false
    /// to stop.  The engine must be at the conversation's end.  The conversation stays as it is.  False: put
    /// stopped, or there was no memory for a piece.
    template<class Put>
    bool save(size_t piece, Put&& put) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const Slot& s = cur();
        const int64_t n = len(s);
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        const int64_t per = std::max<int64_t>((int64_t) (piece / std::max<size_t>(row, 1)), 1);
        const Saved head{row, state, (uint64_t) n, (uint64_t) s.prompt, marks_saved(s), (uint64_t) per};
        const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[std::max((size_t) per * row, state)]);
        if (n < 1 || !buf || !put(&head, sizeof head) || !put(s.seq.data(), (size_t) n * 4)) return false;
        for (size_t k = first_saved(s); k < s.marks.size(); ++k) {
            const Checkpoint& m = s.marks[k];
            if (!m.state->data() || !put(&m.pos, 8) || !put(m.state->data(), state)) return false;
        }
        if (!at_end(s)) {
            e_.save_state(buf.get());
            if (!put(&n, 8) || !put(buf.get(), state)) return false;
        }
        for (int64_t first = 0; first < n; first += per) {
            const int64_t m = std::min(per, n - first);
            e_.save_rows(first, m, buf.get());
            if (!put(buf.get(), (size_t) m * row)) return false;
        }
        return true;
    }

    /// What save_prefix(at, ...) writes for the first `at` tokens of cur(); 0 when cur() cannot save [0..at).
    uint64_t prefix_save_bytes(int64_t at, size_t /*piece*/ = 0) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const Slot& s = cur();
        if (at < 1 || len(s) < at) return 0;
        for (int64_t i = 0; i < at; ++i)
            if (s.seq[(size_t) i] < 0) return 0;
        const std::vector<const Checkpoint*> marks = prefix_marks(s, at);
        if (marks.empty()) return 0;
        const uint64_t n = (uint64_t) at;
        return sizeof(Saved) + n * 4 + (uint64_t) marks.size() * (8 + e_.state_bytes()) + n * e_.row_bytes();
    }
    /// Save [0..at) with the endpoint checkpoint and up to four explicit client breakpoints.
    template<class Put>
    bool save_prefix(int64_t at, size_t piece, Put&& put) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const Slot& s = cur();
        if (at < 1 || len(s) < at) return false;
        for (int64_t i = 0; i < at; ++i)
            if (s.seq[(size_t) i] < 0) return false;
        const std::vector<const Checkpoint*> marks = prefix_marks(s, at);
        if (marks.empty()) return false;
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        const int64_t per = std::max<int64_t>((int64_t) (piece / std::max<size_t>(row, 1)), 1);
        const Saved head{row, state, (uint64_t) at, (uint64_t) at, (uint64_t) marks.size(), (uint64_t) per};
        const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[std::max<size_t>((size_t) per * row, 1)]);
        if (!buf || !put(&head, sizeof head) || !put(s.seq.data(), (size_t) at * 4)) return false;
        for (const Checkpoint* m : marks) {
            const uint8_t* data = m->state->data();
            if (!data || !put(&m->pos, 8) || !put(data, state)) return false;
        }
        for (int64_t first = 0; first < at; first += per) {
            const int64_t m = std::min(per, at - first);
            e_.save_rows(first, m, buf.get());
            if (!put(buf.get(), (size_t) m * row)) return false;
        }
        return true;
    }

    /// Immutable self-contained snapshot of [0..at) for off-thread disk persistence (zero-copy via deferred
    /// Spill::ReadPin on the writer thread when cur()'s rows are already captured in s.rows, falling back to an
    /// on-thread row copy when absent).
    struct PrefixDiskSnapshot {
        Saved head{};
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
        struct RawSpan {
            const uint8_t* ptr = nullptr;  // nullptr means `len` zero bytes (unless aux_off != SIZE_MAX)
            size_t len = 0;
            size_t aux_off = SIZE_MAX;     // when != SIZE_MAX, reads raw_spans_aux.data() + aux_off
        };
        std::vector<MarkSlice> marks;
        std::vector<RowSlice> row_slices;
        std::vector<RawSpan> raw_spans;
        std::vector<uint8_t> raw_spans_aux;
        uint64_t retained_kv_cow_id = 0;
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
        void release_payload() noexcept {
            marks.clear();
            row_slices.clear();
            std::vector<RawSpan>().swap(raw_spans);
            std::vector<uint8_t>().swap(raw_spans_aux);
            std::vector<uint8_t>().swap(copied_rows);
        }
    };

    /// Capture an immutable snapshot of [0..at) on the request thread so a background writer can serialize, hash,
    /// write, and fsync without touching Engine or Conversations state.
    bool capture_prefix_snapshot(int64_t at, size_t piece, PrefixDiskSnapshot& out) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        out = PrefixDiskSnapshot{};
        const Slot& s = cur();
        if (at < 1 || len(s) < at) return false;
        for (int64_t i = 0; i < at; ++i)
            if (s.seq[(size_t) i] < 0) return false;
        const std::vector<const Checkpoint*> marks = prefix_marks(s, at);
        if (marks.empty()) return false;

        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        const int64_t per = std::max<int64_t>((int64_t) (piece / std::max<size_t>(row, 1)), 1);
        out.head = Saved{row, state, (uint64_t) at, (uint64_t) at, (uint64_t) marks.size(), (uint64_t) per};
        out.body_bytes =
            sizeof(Saved) + (uint64_t) at * 4 + (uint64_t) marks.size() * (8 + state) + (uint64_t) at * row;
        out.tokens.assign(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) at);

        out.marks.reserve(marks.size());
        for (const Checkpoint* m : marks) {
            if (!m || !m->state || m->state->bytes() < state) return false;
            out.marks.push_back({m->pos, m->state});
        }

        // Fast zero-copy path: retain existing immutable s.rows blobs ONLY when a segment matches the
        // exact serialized piece stride (`r.first == first && r.count == piece_m && r.keep == piece_m`),
        // because plane-major KV layouts (e.g. Qwen4 separate K/V planes) depend on `r.count` and cannot
        // be byte-sliced at `take < r.count`.
        // Spill::ReadPin is deferred to the background writer thread so cold blobs never fault on the main thread.
        if (row == 0) return true;
        const size_t n_pieces = (size_t) ((at + per - 1) / per);
        std::vector<BlobPtr> matched(n_pieces);
        size_t matched_count = 0;
        size_t r_idx = 0;
        for (size_t pi = 0; pi < n_pieces; ++pi) {
            const int64_t first = (int64_t) pi * per;
            const int64_t piece_m = std::min(per, at - first);
            const size_t bytes = (size_t) piece_m * row;
            while (r_idx < s.rows.size() && s.rows[r_idx].first < first) ++r_idx;
            if (r_idx < s.rows.size()) {
                const Rows& r = s.rows[r_idx];
                if (r.blob && r.first == first && r.count == piece_m && r.keep == piece_m &&
                    r.blob->bytes() == bytes) {
                    matched[pi] = r.blob;
                    ++matched_count;
                }
            }
        }
        if (matched_count == n_pieces) {
            out.row_slices.reserve(n_pieces);
            for (size_t pi = 0; pi < n_pieces; ++pi) {
                const size_t bytes = matched[pi]->bytes();
                out.row_slices.push_back({std::move(matched[pi]), 0, bytes});
            }
            return true;
        }
        if (o_.prefix_zero_copy && matched_count > 0) {
            if constexpr (detail::HasPrepareSaveRows<E>::value) {
                if (!e_.prepare_save_rows(at)) {
                    out = PrefixDiskSnapshot{};
                    return false;
                }
            }
            out.row_slices.reserve(n_pieces);
            for (size_t pi = 0; pi < n_pieces; ++pi) {
                const int64_t first = (int64_t) pi * per;
                const int64_t piece_m = std::min(per, at - first);
                const size_t bytes = (size_t) piece_m * row;
                if (matched[pi]) {
                    out.row_slices.push_back({std::move(matched[pi]), 0, bytes});
                } else {
                    const BlobPtr b = blob(bytes);
                    if (!b) {
                        out = PrefixDiskSnapshot{};
                        return false;
                    }
                    e_.save_rows(first, piece_m, b->data());
                    out.row_slices.push_back({b, 0, bytes});
                }
            }
            return true;
        }

        // Zero-copy host-readable span export for immutable Metal KV CoW prefix slabs: retain on the main thread
        // and let the caller hand `retained_kv_cow_id` to SharedPrefixDiskWriterT for deferred main-thread release.
        if constexpr (detail::HasKvCowDiskSpansApi<E>::value && detail::HasKvCowPrefixApi<E>::value) {
            if (s.kv_cow_id != 0 && cow2_has(s.kv_cow_id) && s.kv_cow_len >= at) {
                std::vector<typename E::KvCowRawSpan> spans;
                std::vector<uint8_t> aux;
                bool exported = false;
                if constexpr (detail::HasKvCowDiskSpansAuxApi<E>::value) {
                    exported = e_.export_kv_cow_row_spans(s.kv_cow_id, at, (size_t) per, spans, aux);
                } else {
                    exported = e_.export_kv_cow_row_spans(s.kv_cow_id, at, (size_t) per, spans);
                }
                if (exported && !spans.empty()) {
                    out.raw_spans.reserve(spans.size());
                    for (const auto& sp : spans) {
                        size_t aoff = SIZE_MAX;
                        if constexpr (detail::HasKvCowSpanAuxOff<typename E::KvCowRawSpan>::value) {
                            aoff = sp.aux_off;
                        }
                        out.raw_spans.push_back({sp.ptr, sp.len, aoff});
                    }
                    out.raw_spans_aux = std::move(aux);
                    if (out.valid() && cow2_retain(s.kv_cow_id)) {
                        out.retained_kv_cow_id = s.kv_cow_id;
                        return true;
                    }
                    std::vector<typename PrefixDiskSnapshot::RawSpan>().swap(out.raw_spans);
                    std::vector<uint8_t>().swap(out.raw_spans_aux);
                }
            }
        }

        // Fallback (when s.rows has no piece-aligned matches): copy rows on request thread so worker never touches Engine.
        out.row_slices.clear();
        const size_t total_row_bytes = (size_t) at * row;
        try {
            out.copied_rows.resize(total_row_bytes);
        } catch (const std::bad_alloc&) {
            out = PrefixDiskSnapshot{};
            return false;
        }
        for (int64_t first = 0; first < at; first += per) {
            const int64_t m = std::min(per, at - first);
            e_.save_rows(first, m, out.copied_rows.data() + (size_t) first * row);
        }
        return true;
    }
    /// What save() wrote, `bytes` of it from get(data, bytes), becomes the conversation in the engine, with its
    /// checkpoints.  The one that was there is parked if it can be.  The caller that then finds the bytes were
    /// not the saved ones (a hash) calls drop() and resets the engine.
    template<class Get>
    Restored restore(uint64_t bytes, int64_t most, size_t piece, Get&& get) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const size_t row = e_.row_bytes();
        Saved head;
        Slot in;
        if (const Restored r = read_start(bytes, most, piece, get, head, in); r != Restored::ok) return r;
        const int64_t n = (int64_t) head.tokens, per = (int64_t) head.piece_rows;
        const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[(size_t) per * row]);
        if (!buf) return Restored::memory;
        // from here the engine holds the file's conversation, or none
        if (multi_gpu_enabled()) {
            const auto [idx, phys] = acquire_gpu_slot_for_new_conv(slots_.size());
            if (phys < 0) return Restored::memory;
            cur_ = idx;
            bind_seq(phys);
            clear_slot_keep_gpu(cur_);
            cur_fresh_ = false;
            due_.clear();
            turn_ = -1;
            prefix_ = -1;
            reset_radix_request();
        } else {
            leave();
        }
        e_.reset();
        for (int64_t first = 0; first < n; first += per) {
            const int64_t m = std::min(per, n - first);
            if (!get(buf.get(), (size_t) m * row)) {
                e_.reset();
                return Restored::cut;
            }
            e_.load_rows(buf.get(), first, m, first, m);
        }
        e_.load_state(in.marks.back().state->data(), n);
        while (!in.marks.empty() && in.marks.size() > (size_t) std::max(o_.checkpoints, 0)) {
            std::vector<int64_t> pos;
            for (const Checkpoint& m : in.marks) pos.push_back(m.pos);
            in.marks.erase(in.marks.begin() + (std::ptrdiff_t) drop_of(pos));
        }
        in.prompt = (int64_t) head.prompt;
        in.stamp = ++clock_;
        assign_slot_keep_gpu(cur_, std::move(in));
        cur_fresh_ = false;
        return Restored::ok;
    }

    struct PinInfo {
        std::string name;
        int64_t tokens = 0;
        size_t bytes = 0;
        bool resident = true;
        bool disk_lazy = false;
    };
    struct PinDiskInfo {
        std::string path;
        uint64_t size = 0;
        int64_t mtime_ns = 0;
        bool verified = false;
    };

    /// What save() wrote becomes the anonymous pinned conversation (`""`), in place of one pinned before: a system
    /// prompt that every chat starts with, read once.
    template<class Get>
    Restored pin(uint64_t bytes, int64_t most, size_t piece, Get&& get) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return pin_named("", true, bytes, most, piece, std::forward<Get>(get));
    }
    /// Pin what save() wrote under `name` beside the conversation cache (resident in RAM when `resident` is true).
    template<class Get>
    Restored pin_named(const std::string& name, bool resident, uint64_t bytes, int64_t most, size_t piece, Get&& get) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        unpin_named(name);
        const size_t row = e_.row_bytes();
        Saved head;
        Slot in;
        if (const Restored r = read_start(bytes, most, piece, get, head, in); r != Restored::ok) return r;
        const int64_t n = (int64_t) head.tokens, per = (int64_t) head.piece_rows;
        for (int64_t first = 0; first < n; first += per) {
            const int64_t m = std::min(per, n - first);
            const BlobPtr b = blob((size_t) m * row);
            if (!b) return Restored::memory;
            if (!get(b->data(), (size_t) m * row)) return Restored::cut;
            in.rows.push_back({b, first, m, m});
        }
        in.prompt = n;
        if (!fit_pins(name, slot_bytes(in))) return Restored::memory;
        if (resident) {
            for (const Checkpoint& m : in.marks)
                if (!m.state->pin_ram()) return Restored::memory;
            for (const Rows& r : in.rows)
                if (!r.blob->pin_ram()) return Restored::memory;
        }
        pinned_.push_back({name, resident, ++clock_, std::move(in)});
        return Restored::ok;
    }
    /// Capture the current conversation in the engine into a named pinned slot (`name` must be non-empty).
    /// Idempotent when `name` already holds the exact same tokens with a valid end checkpoint and saved rows
    /// (upgrades spill -> resident and downgrades resident -> spill in place with zero save_state/save_rows calls).
    Restored pin_current(const std::string& name, bool resident = true, bool* reused = nullptr,
                         PinDiskInfo* existing_disk = nullptr) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (reused) *reused = false;
        if (existing_disk) *existing_disk = PinDiskInfo{};
        if (name.empty()) return Restored::other;
        Slot& s = cur();
        const int64_t n = len(s);
        if (n < 1) return Restored::other;
        for (PinnedEntry& p : pinned_) {
            if (p.name != name) continue;
            if (len(p.slot) == n && std::equal(p.slot.seq.begin(), p.slot.seq.end(), s.seq.begin())) {
                if (p.disk_lazy) {
                    if (!resident) {
                        p.stamp = ++clock_;
                        if (reused) *reused = true;
                        if (existing_disk) *existing_disk = {p.disk_path, p.disk_size, p.disk_mtime_ns, p.disk_verified};
                        return Restored::ok;
                    }
                    break;   // upgrading a disk-lazy pin to RAM: capture cur() into RAM blobs below
                }
                if (has_mark(p.slot, n) && saved(p.slot) == n) {
                    if (p.resident == resident) {
                        p.stamp = ++clock_;
                        if (reused) *reused = true;
                        if (existing_disk) *existing_disk = {p.disk_path, p.disk_size, p.disk_mtime_ns, p.disk_verified};
                        return Restored::ok;
                    }
                    if (!p.resident && resident) {
                        struct PinRollback {
                            std::vector<const Blob*> blobs;
                            bool committed = false;
                            ~PinRollback() {
                                if (!committed)
                                    for (const Blob* b : blobs) b->unpin_ram();
                            }
                        } guard;
                        guard.blobs.reserve(p.slot.marks.size() + p.slot.rows.size());
                        for (const Checkpoint& m : p.slot.marks) {
                            if (!m.state) continue;
                            const bool was_pinned = is_resident_pinned(m.state.get());
                            if (!m.state->pin_ram()) return Restored::memory;
                            if (!was_pinned) guard.blobs.push_back(m.state.get());
                        }
                        for (const Rows& r : p.slot.rows) {
                            if (!r.blob) continue;
                            const bool was_pinned = is_resident_pinned(r.blob.get());
                            if (!r.blob->pin_ram()) return Restored::memory;
                            if (!was_pinned) guard.blobs.push_back(r.blob.get());
                        }
                        guard.committed = true;
                        p.resident = true;
                        p.stamp = ++clock_;
                        if (reused) *reused = true;
                        if (existing_disk) *existing_disk = {p.disk_path, p.disk_size, p.disk_mtime_ns, p.disk_verified};
                        return Restored::ok;
                    }
                    // p.resident && !resident: downgrade in place without re-saving state/rows.
                    p.resident = false;
                    release_unpinned_blobs(p.slot);
                    p.stamp = ++clock_;
                    if (reused) *reused = true;
                    if (existing_disk) *existing_disk = {p.disk_path, p.disk_size, p.disk_mtime_ns, p.disk_verified};
                    return Restored::ok;
                }
            }
            break;
        }
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        const int64_t from = saved(s);
        const bool need_end = !at_end(s);
        size_t need = 0;
        for (const Checkpoint& m : s.marks)
            if (!is_pinned_excluding(m.state.get(), name)) need += m.state->bytes();
        if (need_end) need += state;
        for (const Rows& r : s.rows)
            if (!is_pinned_excluding(r.blob.get(), name)) need += r.blob->bytes();
        if (s.kv_cow_id != 0 && cow2_has(s.kv_cow_id) && !is_pinned_kv_cow_excluding(s.kv_cow_id, name))
            need += cow2_bytes(s.kv_cow_id);
        if (from < n) need += (size_t) (n - from) * row;
        if (!fit_pins(name, need)) return Restored::memory;

        const BlobPtr end_mark = need_end ? blob(state) : nullptr;
        if (need_end && !end_mark) return Restored::memory;
        const BlobPtr tail = from < n ? blob((size_t) (n - from) * row) : nullptr;
        if (from < n && !tail) return Restored::memory;

        if (end_mark) e_.save_state(end_mark->data());
        if (tail) {
            e_.save_rows(from, n - from, tail->data());
            s.rows.push_back({tail, from, n - from, n - from});
        }
        Slot in;
        in.seq = s.seq;
        in.prompt = n;
        in.marks = s.marks;
        if (end_mark) in.marks.push_back({n, end_mark});
        in.rows = s.rows;
        if (s.kv_cow_id != 0 && cow2_has(s.kv_cow_id)) {
            if (!cow2_retain(s.kv_cow_id)) return Restored::memory;
            in.kv_cow_id = s.kv_cow_id;
            in.kv_cow_len = s.kv_cow_len;
        }
        if (resident) {
            for (const Checkpoint& m : in.marks)
                if (!m.state->pin_ram()) { release_slot_kv_cow(in); return Restored::memory; }
            for (const Rows& r : in.rows)
                if (!r.blob->pin_ram()) { release_slot_kv_cow(in); return Restored::memory; }
        }
        unpin_named(name);
        pinned_.push_back({name, resident, ++clock_, std::move(in)});
        return Restored::ok;
    }
    /// Return true when named slot `name` already exists with the exact token sequence of `cur()`, filling
    /// `existing_disk` with its persisted file fingerprint (works for both RAM and lazy disk pins).
    bool match_pinned_current(const std::string& name, PinDiskInfo* existing_disk = nullptr) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (existing_disk) *existing_disk = PinDiskInfo{};
        if (name.empty()) return false;
        const Slot& s = cur();
        const int64_t n = len(s);
        if (n < 1) return false;
        for (const PinnedEntry& p : pinned_) {
            if (p.name != name) continue;
            if (len(p.slot) == n && std::equal(p.slot.seq.begin(), p.slot.seq.end(), s.seq.begin()) &&
                (p.disk_lazy || (has_mark(p.slot, n) && saved(p.slot) == n))) {
                if (existing_disk) *existing_disk = {p.disk_path, p.disk_size, p.disk_mtime_ns, p.disk_verified};
                return true;
            }
            return false;
        }
        return false;
    }
    /// Register an SSD-only lazy named pin holding ONLY the token sequence index and disk path (0 resident KV/state
    /// payload bytes).  Replaces any existing pin of the same name (releasing its RAM blobs) and clears duplicate path
    /// claims.  Note: `disk_size` and `disk_mtime_ns` may be stored alongside `disk_verified = false` for header-only
    /// startup indexing; `disk_verified` becomes true only after full persistence or CRC-verified restore.
    bool register_disk_pin(const std::string& name, std::vector<int32_t> tokens, std::string disk_path,
                           uint64_t disk_size = 0, int64_t disk_mtime_ns = 0, bool disk_verified = false) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (name.empty() || tokens.empty() || disk_path.empty()) return false;
        for (int32_t t : tokens)
            if (t < 0) return false;
        unpin_named(name);
        clear_duplicate_pinned_disk_path_locked(disk_path, name);
        const int64_t n = (int64_t) tokens.size();
        const uint64_t st = ++clock_;
        Slot lazy_slot;
        lazy_slot.seq = std::move(tokens);
        lazy_slot.prompt = n;
        lazy_slot.marks.push_back({n, nullptr});
        lazy_slot.stamp = st;
        PinnedEntry entry;
        entry.name = name;
        entry.resident = false;
        entry.stamp = st;
        entry.slot = std::move(lazy_slot);
        entry.disk_path = std::move(disk_path);
        entry.disk_size = disk_size;
        entry.disk_mtime_ns = disk_mtime_ns;
        entry.disk_verified = disk_verified && disk_size > 0;
        entry.disk_lazy = true;
        pinned_.push_back(std::move(entry));
        return true;
    }
    /// Return the persisted `.bin` path currently recorded for named pin `name`, or empty if none.
    std::string pinned_disk_path(const std::string& name) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (const PinnedEntry& p : pinned_)
            if (p.name == name) return p.disk_path;
        return {};
    }
    /// Convert an existing named pin into a lazy SSD-only pin in place, immediately releasing any RAM blobs it held.
    bool dehydrate_pinned(const std::string& name, std::string disk_path, uint64_t disk_size = 0,
                          int64_t disk_mtime_ns = 0, bool disk_verified = false) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (name.empty() || disk_path.empty()) return false;
        for (PinnedEntry& p : pinned_) {
            if (p.name != name) continue;
            const int64_t n = len(p.slot);
            if (n < 1) return false;
            const bool was_resident = p.resident;
            Slot old_slot;
            if (!p.disk_lazy) {
                old_slot.marks = std::move(p.slot.marks);
                old_slot.rows = std::move(p.slot.rows);
            }
            p.resident = false;
            p.disk_lazy = true;
            p.slot.prompt = n;
            p.slot.marks.clear();
            p.slot.marks.push_back({n, nullptr});
            p.slot.rows.clear();
            release_slot_kv_cow(p.slot);
            p.disk_path = disk_path;
            p.disk_size = disk_verified ? disk_size : 0;
            p.disk_mtime_ns = disk_verified ? disk_mtime_ns : 0;
            p.disk_verified = disk_verified && disk_size > 0;
            p.stamp = ++clock_;
            if (was_resident) release_unpinned_blobs(old_slot);
            clear_duplicate_pinned_disk_path_locked(disk_path, name);
            return true;
        }
        return false;
    }
    /// Record the persisted `.bin` path and fingerprint on an existing pinned entry so repeated PIN_CUR can skip
    /// redundant disk writes; clears any other pinned entry that previously referenced the same path.
    void set_pinned_disk_path(const std::string& name, const std::string& path, uint64_t size = 0,
                              int64_t mtime_ns = 0, bool verified = false) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (PinnedEntry& p : pinned_) {
            if (p.name == name) {
                p.disk_path = path;
                p.disk_size = verified ? size : 0;
                p.disk_mtime_ns = verified ? mtime_ns : 0;
                p.disk_verified = verified && !path.empty() && size > 0;
            }
        }
        if (!path.empty()) clear_duplicate_pinned_disk_path_locked(path, name);
    }
    /// Invalidate persisted disk metadata on any pinned entry referencing `path` (e.g. after SAVE / unlink).
    void invalidate_pinned_disk_path(const std::string& path) {
        if (path.empty()) return;
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (auto it = pinned_.begin(); it != pinned_.end();) {
            if (it->disk_path == path) {
                if (it->disk_lazy) {
                    release_slot_kv_cow(it->slot);
                    it = pinned_.erase(it);
                    continue;
                }
                it->disk_path.clear();
                it->disk_size = 0;
                it->disk_mtime_ns = 0;
                it->disk_verified = false;
            }
            ++it;
        }
    }
    /// Count lazy SSD-only entries currently indexed in `pinned_` (0 resident KV/state payload bytes each).
    size_t pinned_disk_lazy_count() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        size_t n = 0;
        for (const PinnedEntry& p : pinned_)
            if (p.disk_lazy) ++n;
        return n;
    }
    /// Count blobs in pinned slot `name` currently locked in RAM (for tests and diagnostics).
    size_t pinned_ram_blobs(const std::string& name) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (const PinnedEntry& p : pinned_) {
            if (p.name != name) continue;
            size_t n = 0;
            for (const Checkpoint& m : p.slot.marks)
                if (m.state && m.state->is_pinned_ram()) ++n;
            for (const Rows& r : p.slot.rows)
                if (r.blob && r.blob->is_pinned_ram()) ++n;
            return n;
        }
        return 0;
    }
    /// Automatically capture the first `at` tokens of the current conversation as a Spill-backed shared prefix.
    /// Explicit `pinned_` entries are never evicted; only `auto_prefixes_` is LRU-managed within `auto_prefix_mib`,
    /// `auto_prefix_slots`, and `auto_prefix_admit`.
    /// When `captured_new` is non-null, it is set to true ONLY when a brand-new auto-prefix entry (or an unpersisted
    /// lazy entry) is captured.  When `existing_disk_path` is non-null, it receives any already-attached disk path.
    Restored pin_auto_prefix(int64_t at, bool* captured_new = nullptr, std::string* existing_disk_path = nullptr,
                             bool* matched_explicit_pin = nullptr) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (captured_new) *captured_new = false;
        if (existing_disk_path) existing_disk_path->clear();
        if (matched_explicit_pin) *matched_explicit_pin = false;
        if (o_.auto_prefix_mib < 1 || o_.auto_prefix_slots < 1 || at < o_.auto_prefix_min) return Restored::other;
        Slot& s = cur();
        if (len(s) < at) return Restored::other;
        for (int64_t i = 0; i < at; ++i)
            if (s.seq[(size_t) i] < 0) return Restored::other;
        prune_dead_cow_locked();
        for (PinnedEntry& p : pinned_) {
            if (len(p.slot) == at && std::equal(p.slot.seq.begin(), p.slot.seq.end(), s.seq.begin()) &&
                (has_mark(p.slot, at) || (p.disk_lazy && !p.disk_path.empty()))) {
                p.stamp = ++clock_;
                if (matched_explicit_pin) *matched_explicit_pin = true;
                return Restored::ok;
            }
        }
        size_t lazy_idx = auto_prefixes_.size();
        for (size_t i = 0; i < auto_prefixes_.size(); ++i) {
            PinnedEntry& p = auto_prefixes_[i];
            if (len(p.slot) != at || !std::equal(p.slot.seq.begin(), p.slot.seq.end(), s.seq.begin())) continue;
            if (!p.disk_lazy && has_mark(p.slot, at)) {
                // A later request can mark an existing periodic checkpoint explicitly. Upgrade
                // the same host entry through normal budget admission instead of returning a stale hit.
                if (o_.radix_prefix && !p.cow_id && !extra_marks_.empty() && has_mark(s, at) &&
                    std::any_of(extra_marks_.begin(), extra_marks_.end(), [&](int64_t pos) {
                        return pos < at && has_mark(s, pos) && !has_mark(p.slot, pos);
                    })) {
                    lazy_idx = i;
                    break;
                }
                p.stamp = ++clock_;
                if (existing_disk_path) *existing_disk_path = p.disk_path;
                return Restored::ok;
            }
            if (p.disk_lazy) {
                lazy_idx = i;
                break;
            }
        }
        if (!has_mark(s, at)) return Restored::other;

        // BasinKV paged pool: a copy-on-write snapshot of the engine's rows instead of a host copy of them. The
        // entry keeps its checkpoints and no rows; a shared-prefix file is still written from the engine's rows.
        if (cow_supported()) {
            const Restored r = pin_auto_prefix_cow(s, at, lazy_idx, captured_new, existing_disk_path);
            if (r != Restored::other) return r;
        }
        // Metal 2-segment KV CoW: non-destructive prefix slab split preserving live suffix KV and pos_.
        if (cow2_supported()) {
            const Restored r = pin_auto_prefix_cow2(s, at, lazy_idx, captured_new, existing_disk_path);
            if (r != Restored::other) return r;
        }
        const size_t row = e_.row_bytes();
        const int64_t saved_from = saved(s);
        const size_t tail_bytes = saved_from < at ? (size_t) (at - saved_from) * row : 0;
        const size_t budget = (size_t) o_.auto_prefix_mib << 20;
        if (tail_bytes > budget) return Restored::memory;
        const auto& auto_admit = o_.auto_prefix_admit ? o_.auto_prefix_admit : o_.admit;
        if (auto_admit && !auto_admit(tail_bytes)) return Restored::memory;

        std::vector<const Blob*> cur_blobs;
        const auto marks = prefix_marks(s, at);
        for (const Checkpoint* m : marks) cur_blobs.push_back(m->state.get());
        for (const Rows& r : s.rows)
            if (r.first < at && r.blob) cur_blobs.push_back(r.blob.get());
        std::sort(cur_blobs.begin(), cur_blobs.end());
        cur_blobs.erase(std::unique(cur_blobs.begin(), cur_blobs.end()), cur_blobs.end());

        size_t* keep_ptr = lazy_idx < auto_prefixes_.size() ? &lazy_idx : nullptr;
        const uint64_t cur_kv_cow_id = (s.kv_cow_id != 0 && cow2_has(s.kv_cow_id)) ? s.kv_cow_id : 0;
        if (!fit_auto_pins(cur_blobs, tail_bytes, keep_ptr, cur_kv_cow_id)) return Restored::memory;

        if constexpr (detail::HasPrepareSaveRows<E>::value) {
            // the engine cannot save the rows now (its paged cold pool is short): no capture this time
            if (saved_from < at && !e_.prepare_save_rows(at)) return Restored::memory;
        }
        if (saved_from < at) {
            if (o_.prefix_zero_copy && o_.auto_prefix_piece_bytes > 0 && row > 0) {
                const int64_t per = std::max<int64_t>((int64_t) (o_.auto_prefix_piece_bytes / row), 1);
                std::vector<Rows> added;
                int64_t pos = saved_from;
                while (pos < at) {
                    const int64_t next_bound = (pos / per + 1) * per;
                    const int64_t chunk = std::min(at - pos, next_bound - pos);
                    const BlobPtr b = blob((size_t) chunk * row);
                    if (!b) return Restored::memory;
                    added.push_back({b, pos, chunk, chunk});
                    pos += chunk;
                }
                for (Rows& r : added) e_.save_rows(r.first, r.count, r.blob->data());
                s.rows.reserve(s.rows.size() + added.size());
                for (Rows& r : added) s.rows.push_back(std::move(r));
            } else {
                const BlobPtr tail = blob(tail_bytes);
                if (!tail) return Restored::memory;
                e_.save_rows(saved_from, at - saved_from, tail->data());
                s.rows.push_back({tail, saved_from, at - saved_from, at - saved_from});
            }
        }
        Slot in;
        in.seq.assign(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) at);
        in.prompt = at;
        for (const Checkpoint* m : marks) in.marks.push_back(*m);
        for (const Rows& r : s.rows)
            if (r.first < at && r.blob) in.rows.push_back({r.blob, r.first, r.count, std::min(r.keep, at - r.first)});
        if (s.kv_cow_id != 0 && cow2_has(s.kv_cow_id)) {
            if (!cow2_retain(s.kv_cow_id)) return Restored::memory;
            in.kv_cow_id = s.kv_cow_id;
            in.kv_cow_len = std::min(s.kv_cow_len, at);
        }
        const size_t entry_bytes = slot_bytes(in);
        if (keep_ptr) {
            PinnedEntry& entry = auto_prefixes_[lazy_idx];
            cow_release(entry.cow_id);
            entry.cow_id = 0;
            release_slot_kv_cow(entry.slot);
            entry.slot = std::move(in);
            entry.disk_lazy = false;
            entry.stamp = ++clock_;
            if (existing_disk_path) *existing_disk_path = entry.disk_path;
            if (captured_new) *captured_new = entry.disk_path.empty();
        } else {
            PinnedEntry entry;
            entry.resident = false;
            entry.stamp = ++clock_;
            entry.slot = std::move(in);
            entry.disk_lazy = false;
            auto_prefixes_.push_back(std::move(entry));
            if (captured_new) *captured_new = true;
        }
        if (o_.log) {
            std::fprintf(o_.log,
                         "strata-poly: shared prefix cache: captured %lld tokens (%zu MiB); slots=%zu bytes=%zu MiB\n",
                         (long long) at, entry_bytes >> 20, auto_prefixes_.size(), auto_prefix_bytes_locked() >> 20);
        }
        return Restored::ok;
    }
    /// Register an on-disk persisted shared prefix for lazy on-demand hydration (0 RAM/Spill bytes while lazy).
    bool register_disk_auto_prefix(std::vector<int32_t> tokens, std::string disk_path, size_t approx_bytes,
                                   std::vector<int64_t> disk_marks = {}) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (o_.auto_prefix_mib < 1 || o_.auto_prefix_slots < 1 || disk_path.empty()) return false;
        const int64_t at = (int64_t) tokens.size();
        if (at < o_.auto_prefix_min) return false;
        if (!disk_marks.empty() && !valid_disk_prefix_marks(disk_marks, at)) return false;
        for (int32_t t : tokens)
            if (t < 0) return false;
        const size_t budget = (size_t) o_.auto_prefix_mib << 20;
        if (approx_bytes > budget) return false;
        for (const PinnedEntry& p : pinned_)
            if (len(p.slot) == at && std::equal(p.slot.seq.begin(), p.slot.seq.end(), tokens.begin()) &&
                (has_mark(p.slot, at) || (p.disk_lazy && !p.disk_path.empty())))
                return false;
        for (PinnedEntry& p : auto_prefixes_) {
            if (len(p.slot) == at && std::equal(p.slot.seq.begin(), p.slot.seq.end(), tokens.begin())) {
                if (p.disk_path.empty()) {
                    p.disk_path = std::move(disk_path);
                    p.disk_mark_positions = std::move(disk_marks);
                }
                return true;
            }
        }
        if (auto_prefixes_.size() >= (size_t) o_.auto_prefix_slots) return false;
        const uint64_t st = ++clock_;
        Slot lazy_slot;
        lazy_slot.seq = std::move(tokens);
        lazy_slot.prompt = at;
        lazy_slot.marks.push_back({at, nullptr});
        lazy_slot.stamp = st;
        PinnedEntry entry;
        entry.resident = false;
        entry.stamp = st;
        entry.slot = std::move(lazy_slot);
        entry.disk_path = std::move(disk_path);
        entry.disk_mark_positions = std::move(disk_marks);
        entry.disk_lazy = true;
        auto_prefixes_.push_back(std::move(entry));
        return true;
    }
    /// Record the persisted `.bin` path on an existing auto-prefix entry so clear_auto_prefixes() dehydrates it cleanly.
    bool attach_auto_prefix_disk_path(int64_t at, const std::vector<int32_t>& prefix_tokens, std::string disk_path) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (at < 1 || (int64_t) prefix_tokens.size() < at || disk_path.empty()) return false;
        for (PinnedEntry& p : auto_prefixes_) {
            if (len(p.slot) == at && std::equal(p.slot.seq.begin(), p.slot.seq.end(), prefix_tokens.begin())) {
                if (p.disk_path != disk_path) p.disk_mark_positions.clear();
                p.disk_path = std::move(disk_path);
                return true;
            }
        }
        return false;
    }
    /// Remove any auto-captured shared prefix matching `tokens[0..at)` (releasing its CoW reference and deleting its
    /// attached disk file if present). Used to evict prefixes captured during a request that ended with non-finite logits.
    bool drop_auto_prefix_at(const std::vector<int32_t>& tokens, int64_t at) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        drain_pending_cow_releases_locked();
        drain_pending_kv_cow_releases_locked();
        if (at < 1 || (int64_t) tokens.size() < at) return false;
        bool removed = false;
        for (auto it = auto_prefixes_.begin(); it != auto_prefixes_.end();) {
            if (len(it->slot) == at && std::equal(it->slot.seq.begin(), it->slot.seq.end(), tokens.begin())) {
                if (!it->disk_path.empty()) {
                    std::u8string u8(it->disk_path.size(), u8'\0');
                    std::memcpy(u8.data(), it->disk_path.data(), it->disk_path.size());
                    std::error_code ec;
                    std::filesystem::remove(std::filesystem::path(u8), ec);
                }
                cow_release(it->cow_id);
                release_slot_kv_cow(it->slot);
                it = auto_prefixes_.erase(it);
                removed = true;
            } else {
                ++it;
            }
        }
        return removed;
    }
    size_t auto_prefix_count() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return auto_prefixes_.size();
    }
    size_t auto_prefix_disk_lazy_count() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        size_t n = 0;
        for (const PinnedEntry& p : auto_prefixes_)
            if (p.disk_lazy) ++n;
        return n;
    }
    std::vector<std::string> auto_prefix_disk_paths() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        std::vector<std::string> out;
        out.reserve(auto_prefixes_.size());
        for (const PinnedEntry& p : auto_prefixes_)
            if (!p.disk_path.empty()) out.push_back(p.disk_path);
        return out;
    }
    int64_t auto_prefix_tokens() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        int64_t total = 0;
        for (const PinnedEntry& p : auto_prefixes_) total += len(p.slot);
        return total;
    }
    size_t auto_prefix_bytes() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return auto_prefix_bytes_locked();
    }
    void clear_auto_prefixes() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        drain_pending_cow_releases_locked();
        drain_pending_kv_cow_releases_locked();
        if (auto_prefixes_.empty()) return;
        const size_t bytes = auto_prefix_bytes_locked();
        size_t erased = 0, dehydrated = 0;
        for (auto it = auto_prefixes_.begin(); it != auto_prefixes_.end();) {
            if (!it->disk_path.empty()) {
                if (!it->disk_lazy) {
                    dehydrate_auto_entry(*it);
                    ++dehydrated;
                }
                ++it;
            } else {
                cow_release(it->cow_id);
                release_slot_kv_cow(it->slot);
                it = auto_prefixes_.erase(it);
                ++erased;
            }
        }
        if (o_.log && (erased > 0 || dehydrated > 0)) {
            if (dehydrated == 0) {
                std::fprintf(o_.log, "strata-poly: shared prefix cache: cleared %zu entries (%zu MiB)\n",
                             erased, bytes >> 20);
            } else {
                std::fprintf(o_.log,
                             "strata-poly: shared prefix cache: cleared %zu entries, dehydrated %zu disk-backed entries (%zu MiB)\n",
                             erased, dehydrated, bytes >> 20);
            }
        }
    }
    void unpin() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        unpin_named("");
    }
    bool unpin_named(const std::string& name) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (size_t i = 0; i < pinned_.size(); ++i) {
            if (pinned_[i].name != name) continue;
            PinnedEntry old = std::move(pinned_[i]);
            pinned_.erase(pinned_.begin() + (std::ptrdiff_t) i);
            release_slot_kv_cow(old.slot);
            release_unpinned_blobs(old);
            return true;
        }
        return false;
    }
    void unpin_all() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        auto old = std::move(pinned_);
        pinned_.clear();
        for (PinnedEntry& p : old) {
            release_slot_kv_cow(p.slot);
            release_unpinned_blobs(p);
        }
    }
    size_t pinned_count() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return pinned_.size();
    }
    /// Total tokens across all pinned slots (0: none), or one slot's tokens when named.
    int64_t pinned_tokens() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        int64_t total = 0;
        for (const PinnedEntry& p : pinned_) total += len(p.slot);
        return total;
    }
    int64_t pinned_tokens(const std::string& name) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (const PinnedEntry& p : pinned_)
            if (p.name == name) return len(p.slot);
        return 0;
    }
    size_t pinned_bytes() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return pinned_bytes_excluding(nullptr);
    }
    size_t pinned_bytes(const std::string& name) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (const PinnedEntry& p : pinned_)
            if (p.name == name) return slot_bytes(p.slot);
        return 0;
    }
    std::vector<PinInfo> pinned_info() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        std::vector<PinInfo> out;
        out.reserve(pinned_.size());
        for (const PinnedEntry& p : pinned_)
            out.push_back({p.name, len(p.slot), slot_bytes(p.slot), p.resident, p.disk_lazy});
        return out;
    }

    /// Between requests: what the parked conversations hold leaves the process.  On the laptop four parked
    /// conversations of Qwen3.6 held 1.1 to 1.7 GB, one of 29K tokens 1.05 GB.  The one in the engine keeps its
    /// states in memory: every request saves one (63 MB of Qwen3.6's), and the next request most likely goes on
    /// from it, so written to the disk it would mostly be read back at once.  Resident pinned prefixes stay hot in
    /// Host RAM.
    void release() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == cur_) continue;
            for (const Checkpoint& m : slots_[i].marks)
                if (m.state && !is_resident_pinned(m.state.get())) m.state->release();
            for (const Rows& r : slots_[i].rows)
                if (r.blob && !is_resident_pinned(r.blob.get())) r.blob->release();
        }
        for (const PinnedEntry& p : pinned_) {
            if (p.resident || p.disk_lazy) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (m.state && !is_resident_pinned(m.state.get())) m.state->release();
            for (const Rows& r : p.slot.rows)
                if (r.blob && !is_resident_pinned(r.blob.get())) r.blob->release();
        }
        for (const PinnedEntry& p : auto_prefixes_) {
            if (p.disk_lazy) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (m.state && !is_resident_pinned(m.state.get())) m.state->release();
            for (const Rows& r : p.slot.rows)
                if (r.blob && !is_resident_pinned(r.blob.get())) r.blob->release();
        }
    }

    /// Register a persisted on-disk conversation discovered at startup for fast lazy restore (0 blob RAM).
    bool register_disk_conv(uint64_t key, std::vector<int32_t> tokens, int64_t prompt,
                            std::vector<int64_t> mark_positions, std::string disk_path) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (tokens.empty() || (int64_t) tokens.size() < o_.park_min || mark_positions.empty() || disk_path.empty())
            return false;
        if (mark_positions.back() != (int64_t) tokens.size()) return false;
        for (int32_t t : tokens)
            if (t < 0) return false;
        const int64_t last_mark = mark_positions.back();
        upsert_disk_conv_locked(key, std::move(tokens), std::min<int64_t>(prompt, last_mark),
                                std::move(mark_positions), std::move(disk_path), /*pending=*/false);
        return true;
    }

    void drain_completed_disk_convs() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        drain_disk_convs_locked();
    }

    size_t disk_conv_count() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return disk_convs_.size();
    }
    size_t disk_spills() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return disk_spills_;
    }
    size_t disk_restores() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return disk_restores_;
    }
    std::vector<std::string> disk_conv_paths() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return disk_conv_paths_locked();
    }

    /// Prefer heap-backed parked slots until available RAM plus pending spill bytes meets the floor.
    /// Stop if no parked slots remain or o_.available cannot report free memory.
    size_t evict_to_ram_budget(uint64_t min_free_bytes) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        drain_pending_kv_cow_releases_locked();
        if (!o_.available) return 0;
        drain_disk_convs_locked();
        const size_t held_before = held(slots_.size()).bytes;
        size_t evicted = 0;
        uint64_t last_avail = 0;
        size_t sync_spills = 0;   // cap at 1 sync spill per call to bound decode token stall
        for (;;) {
            const std::optional<uint64_t> avail = o_.available();
            if (!avail || *avail >= min_free_bytes) break;
            // A queued file-backed blob cannot free heap RAM. Only credit pending heap bytes
            // while heap-backed victims remain, then use total bytes to avoid cascading evictions.
            bool any_heap_parked = false;
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (i != cur_ && slots_[i].gpu_seq < 0 && !slots_[i].seq.empty() && slot_has_heap(slots_[i])) {
                    any_heap_parked = true;
                    break;
                }
            }
            const auto& pending_bytes = any_heap_parked && o_.pending_disk_conv_heap_bytes
                                            ? o_.pending_disk_conv_heap_bytes
                                            : o_.pending_disk_conv_bytes;
            const uint64_t pending = pending_bytes ? pending_bytes() : 0;
            const uint64_t eff_avail = (*avail > UINT64_MAX - pending) ? UINT64_MAX : (*avail + pending);
            if (eff_avail >= min_free_bytes) break;
            last_avail = *avail;
            const size_t out = pick_eviction_victim(slots_.size(), any_heap_parked).index;
            if (out == slots_.size()) {
                if (any_heap_parked) continue;   // Spill finished filing the last heap victim. Recheck the budget.
                break;
            }
#if STRATA_POLY_HAVE_DISK_STORE
            if (prefault_) prefault_->drain();
            if (disk_ && disk_->enabled()) {
                spill_slot_to_disk_async(slots_[out], out);
            } else
#endif
            if (o_.spill_disk_conv) {
                if (slot_has_heap(slots_[out])) {
                    // Avoid queuing heap-resident blobs under RAM pressure: at most 1 non-blocking sync spill,
                    // then immediately clear slot so heap RAM frees right away; drop further heap victims.
                    if (sync_spills < 1 && spill_slot_to_disk(out, /*sync_heap=*/true, /*nonblocking_io=*/true))
                        ++sync_spills;
                } else {
                    (void) spill_slot_to_disk(out, /*sync_heap=*/false, /*nonblocking_io=*/false);
                }
            }
            clear_slot(slots_[out]);
            ++evictions_;
            ++evicted;
        }
        if (evicted > 0 && o_.log) {
            const Held h = held(slots_.size());
            const size_t freed_bytes = held_before > h.bytes ? held_before - h.bytes : 0;
            std::fprintf(o_.log,
                         "strata-poly: conversation cache: evicted %zu parked (%zu MiB) for host RAM "
                         "(avail=%llu MiB < floor=%llu MiB); parked=%zu bytes=%zu evictions=%zu\n",
                         evicted, freed_bytes >> 20, (unsigned long long) (last_avail >> 20),
                         (unsigned long long) (min_free_bytes >> 20), h.count, h.bytes, evictions_);
        }
        return evicted;
    }

    /// RAII guard suppressing `evict_for_kv_growth()` for the duration of a transactional ephemeral turn
    /// (covering `resume()`, `promote_kv()`, `trim_kv()`, and `read()`).
    class ScopedSuppressKvReclaim {
    public:
        explicit ScopedSuppressKvReclaim(Conversations& convs, bool active = true)
            : convs_(convs), active_(active) {
            if (active_) {
                std::lock_guard<std::recursive_mutex> lk(convs_.m_);
                ++convs_.kv_reclaim_suppressed_;
            }
        }
        ~ScopedSuppressKvReclaim() {
            if (active_) {
                std::lock_guard<std::recursive_mutex> lk(convs_.m_);
                --convs_.kv_reclaim_suppressed_;
            }
        }
        ScopedSuppressKvReclaim(const ScopedSuppressKvReclaim&) = delete;
        ScopedSuppressKvReclaim& operator=(const ScopedSuppressKvReclaim&) = delete;

    private:
        Conversations& convs_;
        bool active_ = false;
    };

    /// Reclaim host heap RAM held by parked conversations and auto-captured shared prefixes when
    /// balanced Metal KV growth runs short of unified-memory headroom.
    /// Reentrant-safe when invoked from Engine::load_rows() during resume().
    /// Never calls back into Engine; returns exact host heap bytes released.
    size_t evict_for_kv_growth(size_t target_bytes) {
        if (target_bytes == 0) return 0;
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (ephemeral_guard_ || kv_reclaim_suppressed_ > 0) return 0;
        drain_disk_convs_locked();

        struct WatchedBlob {
            std::weak_ptr<const Blob> wp;
            size_t bytes = 0;
        };
        const auto collect_heap_blobs = [](const Slot& s) {
            std::vector<const Blob*> seen;
            std::vector<WatchedBlob> watched;
            const auto add = [&](const BlobPtr& bp) {
                if (!bp || bp->bytes() == 0 || !bp->has_heap()) return;
                const Blob* raw = bp.get();
                if (std::find(seen.begin(), seen.end(), raw) != seen.end()) return;
                seen.push_back(raw);
                watched.push_back({bp, bp->bytes()});
            };
            for (const Checkpoint& m : s.marks) add(m.state);
            for (const Rows& r : s.rows) add(r.blob);
            return watched;
        };
        const auto sat_add = [](size_t a, size_t b) noexcept {
            return a > SIZE_MAX - b ? SIZE_MAX : a + b;
        };
        const auto count_expired = [&](const std::vector<WatchedBlob>& watched) noexcept {
            size_t sum = 0;
            for (const WatchedBlob& w : watched) {
                if (w.wp.expired()) sum = sat_add(sum, w.bytes);
            }
            return sum;
        };

        size_t freed = 0;
        size_t evicted_slots = 0;
        size_t dehydrated_auto = 0;
        size_t dropped_auto = 0;

        // Stage 1: evict heap-backed parked conversations directly (cheapest latency loss first).
        // Do not enqueue async disk spills that would keep heap bytes alive.
        while (freed < target_bytes) {
            const size_t out = pick_eviction_victim(loading_slot_, /*heap_only=*/true).index;
            if (out == slots_.size()) break;
            const auto watched = collect_heap_blobs(slots_[out]);
            defer_slot_kv_cow_release(slots_[out]);
            slots_[out] = Slot{};
            ++evictions_;
            ++evicted_slots;
            freed = sat_add(freed, count_expired(watched));
        }
        // During enter()'s post-park load_rows() window, slots_[cur_] holds the already-parked outgoing
        // conversation that enter() no longer reads; evict it last in Stage 1 if still short.
        if (freed < target_bytes && cur_parked_for_switch_ && cur_ != loading_slot_ &&
            !slots_[cur_].seq.empty() && slot_has_heap(slots_[cur_])) {
            const auto watched = collect_heap_blobs(slots_[cur_]);
            defer_slot_kv_cow_release(slots_[cur_]);
            clear_slot_keep_gpu(cur_);
            ++evictions_;
            ++evicted_slots;
            freed = sat_add(freed, count_expired(watched));
        }

        // Stage 2: dehydrate RAM copies of disk-backed auto-prefixes (preserving on-disk .bin for fast reload).
        while (freed < target_bytes) {
            size_t victim = auto_prefixes_.size();
            for (size_t i = 0; i < auto_prefixes_.size(); ++i) {
                if (i == loading_auto_prefix_) continue;
                const PinnedEntry& p = auto_prefixes_[i];
                if (p.disk_path.empty() || p.disk_lazy || !slot_has_heap(p.slot)) continue;
                if (victim == auto_prefixes_.size() || p.stamp < auto_prefixes_[victim].stamp) victim = i;
            }
            if (victim == auto_prefixes_.size()) break;
            PinnedEntry& p = auto_prefixes_[victim];
            const auto watched = collect_heap_blobs(p.slot);
            if (p.cow_id != 0) {
                pending_cow_releases_.push_back(p.cow_id);
                p.cow_id = 0;
            }
            defer_slot_kv_cow_release(p.slot);
            dehydrate_auto_entry(p);
            ++dehydrated_auto;
            freed = sat_add(freed, count_expired(watched));
        }

        // Stage 3: drop RAM-only auto-prefixes. When called reentrantly inside resume(), clear payload
        // in place without shifting vector indices and let AutoPrefixPruneGuard compact on exit.
        while (freed < target_bytes) {
            size_t victim = auto_prefixes_.size();
            for (size_t i = 0; i < auto_prefixes_.size(); ++i) {
                if (i == loading_auto_prefix_) continue;
                const PinnedEntry& p = auto_prefixes_[i];
                if (!p.disk_path.empty() || p.slot.seq.empty() || !slot_has_heap(p.slot)) continue;
                if (victim == auto_prefixes_.size() || p.stamp < auto_prefixes_[victim].stamp) victim = i;
            }
            if (victim == auto_prefixes_.size()) break;
            PinnedEntry& p = auto_prefixes_[victim];
            const auto watched = collect_heap_blobs(p.slot);
            if (p.cow_id != 0) {
                pending_cow_releases_.push_back(p.cow_id);
                p.cow_id = 0;
            }
            defer_slot_kv_cow_release(p.slot);
            if (defer_auto_erase_) {
                p.slot = Slot{};
                deferred_auto_prune_ = true;
            } else {
                auto_prefixes_.erase(auto_prefixes_.begin() + (std::ptrdiff_t) victim);
            }
            ++dropped_auto;
            freed = sat_add(freed, count_expired(watched));
        }

        if (freed > 0 && o_.log) {
            const Held h = held(slots_.size());
            std::fprintf(o_.log,
                         "strata-poly: conversation cache: reclaimed %zu MiB for KV growth "
                         "(parked_evicted=%zu, prefix_dehydrated=%zu, prefix_dropped=%zu; parked=%zu bytes=%zu evictions=%zu)\n",
                         freed >> 20, evicted_slots, dehydrated_auto, dropped_auto, h.count, h.bytes, evictions_);
        }
        return freed;
    }

    /// The parked conversations, the bytes they hold, and how many were pushed out so far.
    size_t parked() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return held(slots_.size()).count;
    }
    size_t parked_bytes() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return held(slots_.size()).bytes;
    }
    size_t evictions() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return evictions_;
    }

    struct FlushResult {
        size_t flushed = 0;
        size_t skipped = 0;
        bool timed_out = false;
        size_t evicted = 0;
        size_t freed_bytes = 0;
    };

    struct EvictResult {
        size_t evicted = 0;
        size_t freed_bytes = 0;
    };

    /// Release RAM parked slots (`i != cur_`) that are already durably persisted in the active
    /// conversation disk tier (`.bcs` store and/or non-pending `POLYCNV1` store). Never touches
    /// `cur_`, `pinned_`, or `auto_prefixes_`, and never drops slots not safely present on disk.
    EvictResult evict_persisted_parked_ram() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        drain_pending_kv_cow_releases_locked();
        drain_disk_convs_locked();
        EvictResult res;
        const size_t held_before = held(slots_.size()).bytes;
#if STRATA_POLY_HAVE_DISK_STORE
        if (prefault_) prefault_->drain();
#endif
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == cur_ || slots_[i].gpu_seq >= 0 || slots_[i].seq.empty()) continue;
            if (!slot_persisted_on_disk_locked(slots_[i])) continue;
            clear_slot(slots_[i]);
            ++evictions_;
            ++res.evicted;
        }
        if (res.evicted > 0) {
            const Held h = held(slots_.size());
            res.freed_bytes = held_before > h.bytes ? held_before - h.bytes : 0;
            if (o_.log) {
                std::fprintf(o_.log,
                             "strata-poly: conversation cache: flush-evicted %zu parked (%zu MiB) from RAM; "
                             "parked=%zu bytes=%zu evictions=%zu\n",
                             res.evicted, res.freed_bytes >> 20, h.count, h.bytes, evictions_);
            }
        }
        return res;
    }

    /// Whether `cur_` is non-empty and a token prefix of `seq` (used by `--batch` `FLUSH_CACHE` to avoid
    /// flushing a redundant pure-prompt prefix on `seq 0` right after flushing a full idle batch slot).
    bool current_is_prefix_of(const std::vector<int32_t>& seq) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const Slot& s = cur();
        if (s.seq.empty() || s.seq.size() > seq.size()) return false;
        return std::equal(s.seq.begin(), s.seq.end(), seq.begin());
    }

    /// Persist completed conversations currently resident in VRAM (`cur_`) and RAM (`parked`) to the
    /// active conversation disk tier (`--conversation-cache-disk-dir` `.bcs` block store and/or
    /// legacy `--conversation-cache-dir` `POLYCNV1` store). By default (`evict_ram=false`) does not
    /// evict or mutate live state; when `evict_ram=true` (and `drain_disk_tier=true`), immediately
    /// releases RAM parked slots that are durably persisted on disk after draining disk writes.
    /// Most recently used conversations are saved first so bounded shutdown flushes keep the hottest sessions.
    FlushResult flush_to_disk(int64_t timeout_ms = 0, bool skip_current = false, bool drain_disk_tier = true,
                              bool evict_ram = false) {
        FlushResult out;
        const bool has_deadline = timeout_ms > 0;
        const Clock::time_point deadline =
            has_deadline ? (Clock::now() + std::chrono::milliseconds(timeout_ms)) : Clock::time_point{};
        const auto expired = [&]() { return has_deadline && Clock::now() >= deadline; };
#if STRATA_POLY_HAVE_DISK_STORE
        const auto remaining_ms = [&]() -> int64_t {
            if (!has_deadline) return 0;
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
            return left > 0 ? left : 0;
        };
        DiskConversationStore* drain_disk = nullptr;
#else
        (void) drain_disk_tier;
#endif
        {
            std::lock_guard<std::recursive_mutex> lk(m_);
            drain_pending_kv_cow_releases_locked();
            drain_disk_convs_locked();
            const bool has_legacy = bool(o_.spill_disk_conv || o_.spill_disk_conv_direct);
            bool has_disk_store = false;
#if STRATA_POLY_HAVE_DISK_STORE
            has_disk_store = (disk_ && disk_->enabled());
            if (has_disk_store) drain_disk = disk_.get();
#endif
            if (!has_legacy && !has_disk_store) return out;

            const int64_t legacy_min = std::max<int64_t>(o_.park_min, 1);
            const int64_t disk_min = std::max<int64_t>(o_.disk_min_tokens, 1);
            const auto eligible = [&](int64_t n) {
                return (has_legacy && n >= legacy_min) || (has_disk_store && n >= disk_min);
            };

            // 1. GPU-resident VRAM conversation(s): `cur_` in single-seq mode, or all non-batch_locked GPU-resident
            //    slots ordered most-recently-used first in multi-resident mode.
            if (multi_gpu_enabled()) {
                std::vector<size_t> gpu_idxs;
                gpu_idxs.reserve((size_t) max_gpu_seqs_);
                for (size_t i = 0; i < slots_.size(); ++i) {
                    if (slots_[i].gpu_seq < 0 || slots_[i].batch_locked) continue;
                    if (skip_current && i == cur_) continue;
                    if (eligible(len(slots_[i]))) gpu_idxs.push_back(i);
                }
                std::sort(gpu_idxs.begin(), gpu_idxs.end(),
                          [&](size_t a, size_t b) { return slots_[a].stamp > slots_[b].stamp; });
                const int orig_seq = active_seq_;
                struct RestoreSeq {
                    Conversations& self;
                    int orig;
                    ~RestoreSeq() {
                        if (self.active_seq_ != orig) {
                            try { self.bind_seq(orig); } catch (...) {}
                        }
                    }
                } restore_seq{*this, orig_seq};
                for (size_t idx : gpu_idxs) {
                    if (expired()) {
                        out.timed_out = true;
                        ++out.skipped;
                        continue;
                    }
                    const Slot& s = slots_[idx];
                    const int64_t n = len(s);
                    bind_seq(s.gpu_seq);
                    bool ok = false;
                    if (has_legacy && n >= legacy_min) {
                        ok = spill_current_for_flush_sync(s) || ok;
                    }
#if STRATA_POLY_HAVE_DISK_STORE
                    if (has_disk_store && n >= disk_min) {
                        ok = flush_bound_to_disk_store_locked(s.seq, s.prompt, &s) || ok;
                    }
#endif
                    if (ok) ++out.flushed;
                    else ++out.skipped;
                }
            } else if (!skip_current) {
                const Slot& s = cur();
                const int64_t n = len(s);
                if (eligible(n)) {
                    if (expired()) {
                        out.timed_out = true;
                        ++out.skipped;
                    } else {
                        bool ok = false;
                        if (has_legacy && n >= legacy_min) {
                            ok = spill_current_for_flush_sync(s) || ok;
                        }
#if STRATA_POLY_HAVE_DISK_STORE
                        if (has_disk_store && n >= disk_min) {
                            ok = flush_bound_to_disk_store_locked(s.seq, s.prompt, &s) || ok;
                        }
#endif
                        if (ok) ++out.flushed;
                        else ++out.skipped;
                    }
                }
            }

            // 2. Parked RAM conversations, ordered most-recently-used first.
            std::vector<size_t> parked_idxs;
            parked_idxs.reserve(slots_.size());
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (i != cur_ && slots_[i].gpu_seq < 0 && eligible(len(slots_[i]))) parked_idxs.push_back(i);
            }
            std::sort(parked_idxs.begin(), parked_idxs.end(),
                      [&](size_t a, size_t b) { return slots_[a].stamp > slots_[b].stamp; });
            for (size_t idx : parked_idxs) {
                if (expired()) {
                    out.timed_out = true;
                    ++out.skipped;
                    continue;
                }
                const int64_t n = len(slots_[idx]);
                bool ok = false;
                if (has_legacy && n >= legacy_min) {
                    ok = spill_slot_to_disk(idx, /*sync_heap=*/true, /*nonblocking_io=*/false) || ok;
                }
#if STRATA_POLY_HAVE_DISK_STORE
                if (has_disk_store && n >= disk_min) {
                    ok = flush_parked_to_disk_store_locked(idx) || ok;
                }
#endif
                if (ok) ++out.flushed;
                else ++out.skipped;
            }
        }

#if STRATA_POLY_HAVE_DISK_STORE
        if (drain_disk_tier && drain_disk && drain_disk->enabled()) {
            if (has_deadline) {
                if (!drain_disk->flush_for(std::chrono::milliseconds(remaining_ms()))) out.timed_out = true;
            } else {
                drain_disk->flush();
            }
        }
#endif
        if (evict_ram && drain_disk_tier) {
            const EvictResult er = evict_persisted_parked_ram();
            out.evicted = er.evicted;
            out.freed_bytes = er.freed_bytes;
        }
        return out;
    }

    /// Persist a completed, idle `--batch` sequence currently bound on `e_` (e.g. sequence `b + 1`)
    /// directly to the active disk tier(s) without mutating `cur_` or VRAM state.
    bool flush_bound_sequence_to_disk(const std::vector<int32_t>& tokens) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        drain_disk_convs_locked();
        const bool has_legacy = bool(o_.spill_disk_conv_direct);
        bool has_disk_store = false;
#if STRATA_POLY_HAVE_DISK_STORE
        has_disk_store = (disk_ && disk_->enabled());
#endif
        if (!has_legacy && !has_disk_store) return false;
        const int64_t end = (int64_t) tokens.size();
        if (end <= 0) return false;
        if constexpr (requires(const E& e) { e.pos(); }) {
            if (e_.pos() != end) return false;
        }
        for (int32_t t : tokens)
            if (t < 0) return false;

        bool any_ok = false;
        const int64_t legacy_min = std::max<int64_t>(o_.park_min, 1);
        if (has_legacy && end >= legacy_min) {
            const size_t row = e_.row_bytes(), state = e_.state_bytes();
            bool prep_ok = true;
            if constexpr (detail::HasPrepareSaveRows<E>::value) {
                if (row > 0 && !e_.prepare_save_rows(end)) prep_ok = false;
            }
            if (prep_ok) {
                std::vector<ConvRowSegDesc> segs;
                uint64_t total_row_count = 0;
                if (row > 0) {
                    const int64_t per =
                        std::max<int64_t>((int64_t) ((size_t(16) << 20) / std::max<size_t>(row, 1)), 1);
                    for (int64_t f = 0; f < end; f += per) {
                        const int64_t m = std::min(per, end - f);
                        segs.push_back({f, m, m});
                        total_row_count += (uint64_t) m;
                    }
                }
                if (segs.size() <= kConvMaxRowSegs) {
                    std::vector<uint8_t> end_state(state);
                    if (state > 0) e_.save_state(end_state.data());
                    std::vector<int64_t> mark_pos{end};

                    const ConvSavedHeader head{row, state, (uint64_t) end, (uint64_t) end, 1, (uint64_t) segs.size()};
                    const uint64_t body_bytes = sizeof(ConvSavedHeader) + (uint64_t) end * 4 + (8 + state) +
                                                (uint64_t) segs.size() * sizeof(ConvRowSegDesc) + total_row_count * row;
                    const auto stream_body = [&](const std::function<bool(const void*, size_t)>& put) -> bool {
                        if (!put(&head, sizeof(head))) return false;
                        if (!put(tokens.data(), tokens.size() * sizeof(int32_t))) return false;
                        if (!put(&end, sizeof(end))) return false;
                        if (state > 0 && !put(end_state.data(), state)) return false;
                        for (const ConvRowSegDesc& d : segs)
                            if (!put(&d, sizeof(d))) return false;
                        if (row > 0) {
                            const int64_t per =
                                std::max<int64_t>((int64_t) ((size_t(16) << 20) / std::max<size_t>(row, 1)), 1);
                            const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[(size_t) per * row]);
                            if (!buf) return false;
                            for (int64_t f = 0; f < end; f += per) {
                                const int64_t m = std::min(per, end - f);
                                e_.save_rows(f, m, buf.get());
                                if (!put(buf.get(), (size_t) m * row)) return false;
                            }
                        }
                        return true;
                    };
                    const std::vector<std::string> prot;
                    const DiskConvSpillOutcome res =
                        o_.spill_disk_conv_direct(head, body_bytes, tokens, stream_body, prot);
                    erase_pruned_disk_convs_locked(res.pruned_fnames);
                    if (res.status != DiskConvSpillStatus::skipped) {
                        upsert_disk_conv_locked(res.key, tokens, end, std::move(mark_pos), res.path_utf8,
                                                res.status == DiskConvSpillStatus::queued,
                                                /*preserve_existing_marks=*/!res.enqueued_pins);
                        ++disk_spills_;
                        any_ok = true;
                    }
                }
            }
        }
#if STRATA_POLY_HAVE_DISK_STORE
        if (has_disk_store && end >= std::max<int64_t>(o_.disk_min_tokens, 1)) {
            any_ok = flush_bound_to_disk_store_locked(tokens, end, /*opt_slot=*/nullptr) || any_ok;
        }
#endif
        return any_ok;
    }

#if STRATA_POLY_HAVE_DISK_STORE
    bool disk_enabled() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return disk_ && disk_->enabled();
    }
    DiskStoreStats disk_stats() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return disk_ && disk_->enabled() ? disk_->stats() : DiskStoreStats{};
    }
    DiskConversationStore* disk_store_for_test() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return disk_.get();
    }
    void flush_disk() {
        DiskConversationStore* d = nullptr;
        {
            std::lock_guard<std::recursive_mutex> lk(m_);
            d = disk_.get();
        }
        if (d && d->enabled()) d->flush();
    }
    bool flush_disk_for(std::chrono::milliseconds timeout) {
        DiskConversationStore* d = nullptr;
        {
            std::lock_guard<std::recursive_mutex> lk(m_);
            d = disk_.get();
        }
        return (!d || !d->enabled()) ? true : d->flush_for(timeout);
    }
    DiskConversationStore* disk_store() { return disk_.get(); }
    PrefaultPool* prefault_pool() { return prefault_.get(); }
#endif

    /// Multi-resident GPU sequence pool APIs (active when `gpu_resident_max > 1`).
    int cur_gpu_seq() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return active_seq_;
    }
    int gpu_resident_max() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return gpu_resident_max_;
    }
    bool multi_gpu_enabled() const noexcept { return gpu_resident_max_ > 1; }
    size_t gpu_resident_count() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        size_t n = 0;
        for (const Slot& s : slots_)
            if (s.gpu_seq >= 0 && !s.seq.empty()) ++n;
        return n;
    }
    int64_t last_resumed_yielded_unread() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return last_resumed_yielded_unread_;
    }
    void mark_cur_yielded(int64_t unread) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        cur().incomplete = true;
        cur().yielded_unread = unread;
        cur().stamp = ++clock_;
    }
    /// Read-only query returning the physical `gpu_seq` of the best matching non-`batch_locked` GPU-resident slot
    /// (`-1` if none). Used by `BCO` so it avoids evicting the sequence the main `BGEN` is about to hit.
    int best_resident_seq_for(const std::vector<int32_t>& ids, bool allow_exact = false) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (!multi_gpu_enabled()) return -1;
        const int64_t n = (int64_t) ids.size();
        int best_seq = -1;
        int64_t best_r = 0;
        uint64_t best_stamp = 0;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const Slot& s = slots_[i];
            if (s.gpu_seq < 0 || s.batch_locked || s.seq.empty()) continue;
            const int64_t c = common(s.seq, ids);
            const int64_t r = reach(i, c, n, allow_exact, /*allow_live_trim=*/i == cur_);
            if (r > best_r ||
                (r == best_r && r > 0 && (i == cur_ || (best_seq != active_seq_ && s.stamp > best_stamp)))) {
                best_r = r;
                best_seq = s.gpu_seq;
                best_stamp = s.stamp;
            }
        }
        return best_seq;
    }
    /// Physical sequences that are completely unused (FREE or empty & unlocked) and not in `exclude_seqs`,
    /// safe for fixed-graph `step_batch()` dummy padding without touching resident conversations.
    std::vector<int> free_pad_seqs(const std::vector<int>& exclude_seqs) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        std::vector<int> out;
        for (int s = 0; s < max_gpu_seqs_; ++s) {
            if (std::find(exclude_seqs.begin(), exclude_seqs.end(), s) != exclude_seqs.end()) continue;
            const size_t owner = seq_owner_[(size_t) s];
            if (owner == slots_.size() || (!slots_[owner].batch_locked && slots_[owner].seq.empty())) {
                out.push_back(s);
            }
        }
        return out;
    }
    /// Lock the currently active GPU-resident conversation for active batch decode (zero `copy_seq`),
    /// detaching `cur_` onto a non-locked physical sequence. Returns the locked physical sequence index.
    int lock_cur_for_batch() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const size_t locked_idx = cur_;
        const int locked_seq = slots_[locked_idx].gpu_seq;
        slots_[locked_idx].batch_locked = true;
        slots_[locked_idx].yielded_unread = 0;
        slots_[locked_idx].stamp = ++clock_;
        cur_fresh_ = false;
        due_.clear();
        turn_ = -1;
        prefix_ = -1;
        reset_radix_request();

        // 1. Prefer an already-attached empty non-locked physical seq.
        for (int s = 0; s < max_gpu_seqs_; ++s) {
            const size_t owner = seq_owner_[(size_t) s];
            if (owner < slots_.size() && !slots_[owner].batch_locked && slots_[owner].seq.empty()) {
                cur_ = owner;
                bind_seq(s);
                return locked_seq;
            }
        }
        // 2. Prefer a FREE physical seq.
        for (int s = 0; s < max_gpu_seqs_; ++s) {
            if (seq_owner_[(size_t) s] == slots_.size()) {
                const size_t idx = take(locked_idx);
                clear_slot(slots_[idx]);
                attach_gpu_to_slot(idx, s);
                cur_ = idx;
                bind_seq(s);
                return locked_seq;
            }
        }
        // 3. Pick the most-recently-used non-batch_locked RESIDENT_IDLE slot (do NOT reset it).
        size_t best = slots_.size();
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].gpu_seq >= 0 && !slots_[i].batch_locked) {
                if (best == slots_.size() || slots_[i].stamp > slots_[best].stamp) best = i;
            }
        }
        if (best < slots_.size()) {
            cur_ = best;
            bind_seq(slots_[best].gpu_seq);
        }
        return locked_seq;
    }
    /// Return a finished batch physical sequence back to the resident idle pool, preserving pre-batch
    /// checkpoints, rows, prompt boundary, turn/prefix metadata, and lineage.
    void unlock_from_batch(int gpu_seq, std::vector<int32_t> held, bool incomplete = false) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        drain_pending_kv_cow_releases_locked();
        if (gpu_seq < 0 || gpu_seq >= max_gpu_seqs_) return;
        size_t idx = seq_owner_[(size_t) gpu_seq];
        if (idx >= slots_.size()) {
            idx = take(cur_);
            clear_slot(slots_[idx]);
            attach_gpu_to_slot(idx, gpu_seq);
        }
        slots_[idx].seq = std::move(held);
        slots_[idx].batch_locked = false;
        slots_[idx].incomplete = incomplete;
        slots_[idx].yielded_unread = 0;
        slots_[idx].stamp = ++clock_;
        if (slots_[idx].prompt <= 0) slots_[idx].prompt = len(slots_[idx]);
        if (cow2_supported()) {
            int prev_bound = active_seq_;
            if constexpr (detail::HasMultiSeqApi<E>::value) {
                prev_bound = e_.bound();
                if (prev_bound != gpu_seq) e_.bind(gpu_seq);
            }
            const uint64_t bid = cow2_bound_id();
            const int64_t blen = cow2_bound_len();
            if constexpr (detail::HasMultiSeqApi<E>::value) {
                if (e_.bound() != prev_bound) e_.bind(prev_bound);
            }
            const int64_t n = len(slots_[idx]);
            if (slots_[idx].kv_cow_id != bid) {
                if (slots_[idx].kv_cow_id != 0) {
                    release_slot_kv_cow(slots_[idx]);
                    slots_[idx].rows.clear();
                }
                if (bid != 0 && blen > 0 && blen <= n && cow2_has(bid) && cow2_retain(bid)) {
                    slots_[idx].kv_cow_id = bid;
                    slots_[idx].kv_cow_len = blen;
                    if (!slots_[idx].rows.empty() && slots_[idx].rows.front().first < blen) {
                        slots_[idx].rows.clear();
                    }
                }
            } else if (slots_[idx].kv_cow_id != 0 && blen < slots_[idx].kv_cow_len) {
                slots_[idx].kv_cow_len = std::max<int64_t>(0, blen);
                if (slots_[idx].kv_cow_len == 0) release_slot_kv_cow(slots_[idx]);
                slots_[idx].rows.clear();
            }
        }
        // Re-attach `cur_` to the finished conversation when `cur_` was parked on an empty FREE sequence and
        // no active prefill sequence is protected, so immediate PIN_CUR / SAVE sees the finished conversation.
        if (!incomplete && protected_gpu_seq_ < 0 && slots_[cur_].seq.empty() && !slots_[cur_].batch_locked) {
            const size_t old_cur = cur_;
            if (old_cur != idx) {
                detach_gpu_from_slot(old_cur);
                clear_slot(slots_[old_cur]);
            }
            cur_ = idx;
            bind_seq(gpu_seq);
        }
    }
    /// Reserve a physical sequence for `BCO` coalesced prefill, avoiding `batch_locked` and `exclude_seqs`,
    /// preferring FREE/empty -> ephemeral -> short -> LRU idle GPU seq (parking Tier 3 to RAM if eligible).
    /// Resets the acquired sequence, marks it `batch_locked`, and restores binding to `cur_`. Returns `-1` if none.
    int acquire_seq_for_bco(const std::vector<int>& exclude_seqs) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        drain_pending_kv_cow_releases_locked();
        const auto is_excluded = [&](int s) {
            return std::find(exclude_seqs.begin(), exclude_seqs.end(), s) != exclude_seqs.end();
        };
        const int orig_seq = active_seq_;

        auto vacate_cur_if_needed = [&](int phys) -> bool {
            if (slots_[cur_].gpu_seq != phys) return true;
            for (int s = 0; s < max_gpu_seqs_; ++s) {
                if (s == phys) continue;
                const size_t owner = seq_owner_[(size_t) s];
                if (owner < slots_.size() && !slots_[owner].batch_locked && slots_[owner].seq.empty()) {
                    cur_ = owner;
                    active_seq_ = s;
                    return true;
                }
            }
            for (int s = 0; s < max_gpu_seqs_; ++s) {
                if (s == phys) continue;
                if (seq_owner_[(size_t) s] == slots_.size()) {
                    const size_t idx = take(cur_);
                    clear_slot(slots_[idx]);
                    attach_gpu_to_slot(idx, s);
                    cur_ = idx;
                    active_seq_ = s;
                    return true;
                }
            }
            size_t best = slots_.size();
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (slots_[i].gpu_seq >= 0 && slots_[i].gpu_seq != phys && !slots_[i].batch_locked) {
                    if (best == slots_.size() || slots_[i].stamp > slots_[best].stamp) best = i;
                }
            }
            if (best == slots_.size()) return false;
            cur_ = best;
            active_seq_ = slots_[best].gpu_seq;
            return true;
        };

        int chosen = -1;
        for (int s = 0; s < max_gpu_seqs_; ++s) {
            if (is_excluded(s)) continue;
            const size_t owner = seq_owner_[(size_t) s];
            if (owner == slots_.size() || (!slots_[owner].batch_locked && slots_[owner].seq.empty())) {
                chosen = s;
                break;
            }
        }
        size_t victim_idx = slots_.size();
        int victim_tier = 3;
        if (chosen < 0) {
            const int64_t short_lim = std::min(o_.park_min, kProtectedLongTokens);
            for (size_t i = 0; i < slots_.size(); ++i) {
                const Slot& sl = slots_[i];
                if (sl.gpu_seq < 0 || sl.batch_locked || is_excluded(sl.gpu_seq)) continue;
                const int tier = sl.ephemeral ? 0 : (len(sl) < short_lim ? 1 : 2);
                if (tier < victim_tier ||
                    (tier == victim_tier && (victim_idx == slots_.size() || sl.stamp < slots_[victim_idx].stamp))) {
                    victim_tier = tier;
                    victim_idx = i;
                }
            }
            if (victim_idx == slots_.size()) return -1;
            chosen = slots_[victim_idx].gpu_seq;
        }

        // Must leave at least one other non-locked sequence so `cur_` remains valid.
        bool other_unlocked = false;
        for (int s = 0; s < max_gpu_seqs_; ++s) {
            if (s == chosen) continue;
            const size_t owner = seq_owner_[(size_t) s];
            if (owner == slots_.size() || !slots_[owner].batch_locked) {
                other_unlocked = true;
                break;
            }
        }
        if (!other_unlocked) return -1;

        if (victim_idx < slots_.size() && victim_tier == 2 && !slots_[victim_idx].seq.empty()) {
            const size_t saved_cur = cur_;
            struct CurBindRestore {
                Conversations& self;
                size_t saved_cur;
                int saved_seq;
                bool active = true;
                ~CurBindRestore() noexcept {
                    if (!active) return;
                    self.cur_ = saved_cur;
                    try { self.bind_seq(saved_seq); } catch (...) {}
                }
            } park_guard{*this, saved_cur, orig_seq};
            cur_ = victim_idx;
            bind_seq(chosen);
            const bool parked_ok = park(slots_.size(), nullptr, /*allow_disk_fallback=*/true);
            park_guard.active = false;
            cur_ = saved_cur;
            if (parked_ok) {
                detach_gpu_from_slot(victim_idx);
                if (cur_ == victim_idx) {
                    const size_t tmp = take(victim_idx);
                    clear_slot(slots_[tmp]);
                    attach_gpu_to_slot(tmp, chosen);
                    cur_ = tmp;
                }
            }
        }

        if (!vacate_cur_if_needed(chosen)) {
            bind_seq(orig_seq);
            return -1;
        }

        size_t bco_idx = seq_owner_[(size_t) chosen];
        if (bco_idx >= slots_.size()) {
            bco_idx = take(cur_);
            clear_slot(slots_[bco_idx]);
            attach_gpu_to_slot(bco_idx, chosen);
        } else {
            clear_slot_keep_gpu(bco_idx);
        }

        const int cur_phys = slots_[cur_].gpu_seq;
        struct RestoreCur {
            Conversations& self;
            int phys;
            ~RestoreCur() {
                try { self.bind_seq(phys); } catch (...) {}
            }
        } restore_cur{*this, cur_phys};
        // Reset `chosen` BEFORE setting `batch_locked = true` so an exception from bind/reset never leaks a lock.
        bind_seq(chosen);
        e_.reset();

        slots_[bco_idx].batch_locked = true;
        slots_[bco_idx].stamp = ++clock_;
        return chosen;
    }
    /// Prepare a fresh GPU sequence on `cur_` before `from_slot()` copies an active batch slot into it,
    /// avoiding clobbering unrelated GPU-resident conversations.
    bool prepare_adopt_seq() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        drain_pending_kv_cow_releases_locked();
        if (!multi_gpu_enabled()) {
            leave();
            return true;
        }
        const auto [idx, phys] = acquire_gpu_slot_for_new_conv(slots_.size());
        if (phys < 0) return false;
        cur_ = idx;
        bind_seq(phys);
        clear_slot_keep_gpu(cur_);
        cur_fresh_ = false;
        due_.clear();
        turn_ = -1;
        prefix_ = -1;
        reset_radix_request();
        return true;
    }
    /// Drop the slot owning physical sequence `gpu_seq` (e.g. after `BasinKvBlockLost` or error),
    /// preserving all ownership invariants.
    void drop_gpu_seq(int gpu_seq) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        drain_pending_kv_cow_releases_locked();
        if (gpu_seq < 0 || gpu_seq >= max_gpu_seqs_) return;
        const size_t idx = seq_owner_[(size_t) gpu_seq];
        if (idx >= slots_.size()) return;
        if (idx == cur_) {
            clear_slot_keep_gpu(cur_);
            cur_fresh_ = false;
            due_.clear();
            turn_ = -1;
            prefix_ = -1;
            reset_radix_request();
        } else {
            detach_gpu_from_slot(idx);
            clear_slot(slots_[idx]);
        }
    }
    /// RAII guard protecting an additional physical GPU sequence (e.g. a mid-prefill sequence during `between()`)
    /// from eviction by `evict_idle_gpu_for_vram()` / `evict_idle_gpu_for_paged_pool()`.
    class ScopedProtectGpuSeq {
    public:
        ScopedProtectGpuSeq(Conversations& convs, int seq) : convs_(convs) {
            std::lock_guard<std::recursive_mutex> lk(convs_.m_);
            prev_ = convs_.protected_gpu_seq_;
            convs_.protected_gpu_seq_ = seq;
        }
        ~ScopedProtectGpuSeq() {
            std::lock_guard<std::recursive_mutex> lk(convs_.m_);
            convs_.protected_gpu_seq_ = prev_;
        }
        ScopedProtectGpuSeq(const ScopedProtectGpuSeq&) = delete;
        ScopedProtectGpuSeq& operator=(const ScopedProtectGpuSeq&) = delete;

    private:
        Conversations& convs_;
        int prev_ = -1;
    };
    /// Evict idle GPU-resident conversations (Tier 1 ephemeral -> Tier 2 short -> Tier 3 LRU) to reclaim
    /// KV VRAM before shrinking the GPU expert cache. Never touches `protect_seq`, `protected_gpu_seq_`,
    /// `batch_locked`, or `loading_slot_`. When `allow_park_to_ram` is true (discrete GPUs with separate Host RAM),
    /// Tier 2 long victims are parked to Host RAM before resetting/releasing their GPU sequence; when false (unified
    /// memory), victims are dropped directly. Returns exact KV bytes released via `release_kv()`.
    size_t evict_idle_gpu_for_vram(size_t need_bytes, int protect_seq, bool release_kv = true,
                                   bool allow_park_to_ram = false) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (reclaiming_gpu_kv_ || ephemeral_guard_ || kv_reclaim_suppressed_ > 0 || !multi_gpu_enabled()) return 0;
        ScopedValueGuard reclaim_guard(reclaiming_gpu_kv_, true);

        int orig_bound = active_seq_;
        if constexpr (detail::HasMultiSeqApi<E>::value) orig_bound = e_.bound();
        struct RestoreBound {
            Conversations& self;
            int orig;
            ~RestoreBound() noexcept {
                if constexpr (detail::HasMultiSeqApi<E>::value) {
                    try {
                        if (self.e_.bound() != orig) self.e_.bind(orig);
                    } catch (...) {
                    }
                }
                self.active_seq_ = self.slots_[self.cur_].gpu_seq;
            }
        } restore{*this, orig_bound};

        size_t freed = 0;
        size_t evicted = 0;
        size_t parked_cnt = 0;
        {
            const size_t cow_before = cow2_total_prefix_bytes();
            drain_pending_kv_cow_releases_locked();
            const size_t cow_after = cow2_total_prefix_bytes();
            if (cow_before > cow_after) {
                const size_t got = cow_before - cow_after;
                freed = (freed > SIZE_MAX - got) ? SIZE_MAX : (freed + got);
            }
        }
        // Tier -1: reap FREE or empty unlocked sequences that still hold grown KV allocations
        // (e.g. after end_slot(), error drop, BCO reset, or Tier 1/2 discard) before touching live conversations.
        if (release_kv) {
            for (int s = 0; s < max_gpu_seqs_; ++s) {
                if (need_bytes > 0 && freed >= need_bytes) break;
                if (s == protect_seq || s == protected_gpu_seq_) continue;
                const size_t owner = seq_owner_[(size_t) s];
                if (owner < slots_.size()) {
                    if (slots_[owner].batch_locked || !slots_[owner].seq.empty() || owner == loading_slot_) continue;
                }
                try {
                    const size_t cow_before = cow2_total_prefix_bytes();
                    if constexpr (detail::HasMultiSeqApi<E>::value) e_.bind(s);
                    e_.reset();
                    const size_t cow_after = cow2_total_prefix_bytes();
                    if (cow_before > cow_after) {
                        const size_t got = cow_before - cow_after;
                        freed = (freed > SIZE_MAX - got) ? SIZE_MAX : (freed + got);
                    }
                    if constexpr (detail::HasReleaseKv<E>::value) {
                        const size_t got = e_.release_kv();
                        freed = (freed > SIZE_MAX - got) ? SIZE_MAX : (freed + got);
                    }
                } catch (...) {
                    break;
                }
            }
        }
        if ((need_bytes > 0 && freed >= need_bytes) || (need_bytes == 0 && freed > 0)) {
            if (o_.log) {
                std::fprintf(o_.log,
                             "strata-poly: multi-resident GPU pool: reclaimed %zu MiB from empty GPU sequence(s) for VRAM\n",
                             freed >> 20);
            }
            return freed;
        }

        struct Victim {
            int gpu_seq;
            int tier;
            uint64_t stamp;
        };
        std::vector<Victim> victims;
        const int64_t short_lim = std::min(o_.park_min, kProtectedLongTokens);
        for (size_t i = 0; i < slots_.size(); ++i) {
            const Slot& sl = slots_[i];
            if (sl.gpu_seq < 0 || sl.batch_locked || sl.seq.empty()) continue;
            if (sl.gpu_seq == protect_seq || sl.gpu_seq == protected_gpu_seq_ || i == loading_slot_) continue;
            const int tier = sl.ephemeral ? 0 : (len(sl) < short_lim ? 1 : 2);
            victims.push_back({sl.gpu_seq, tier, sl.stamp});
        }
        if (victims.empty()) return freed;
        std::sort(victims.begin(), victims.end(), [](const Victim& a, const Victim& b) {
            if (a.tier != b.tier) return a.tier < b.tier;
            return a.stamp < b.stamp;
        });

        for (const Victim& v : victims) {
            if (need_bytes == 0) {
                if (evicted > 0 || freed > 0) break;
            } else if (freed >= need_bytes) {
                break;
            }
            const size_t cow_before = cow2_total_prefix_bytes();
            if (park_or_drop_gpu_victim_locked(v.gpu_seq, v.tier, allow_park_to_ram)) ++parked_cnt;
            try {
                if constexpr (detail::HasMultiSeqApi<E>::value) e_.bind(v.gpu_seq);
                e_.reset();
                const size_t cow_after = cow2_total_prefix_bytes();
                if (cow_before > cow_after) {
                    const size_t got = cow_before - cow_after;
                    freed = (freed > SIZE_MAX - got) ? SIZE_MAX : (freed + got);
                }
                if (release_kv) {
                    if constexpr (detail::HasReleaseKv<E>::value) {
                        const size_t got = e_.release_kv();
                        freed = (freed > SIZE_MAX - got) ? SIZE_MAX : (freed + got);
                    }
                }
            } catch (...) {
                const size_t cow_after = cow2_total_prefix_bytes();
                if (cow_before > cow_after) {
                    const size_t got = cow_before - cow_after;
                    freed = (freed > SIZE_MAX - got) ? SIZE_MAX : (freed + got);
                }
                ++evicted;
                break;
            }
            ++evicted;
        }
        if ((evicted > 0 || freed > 0) && o_.log) {
            std::fprintf(o_.log,
                         "strata-poly: multi-resident GPU pool: evicted %zu idle GPU sequence(s) (%zu MiB, parked=%zu) for VRAM\n",
                         evicted, freed >> 20, parked_cnt);
        }
        return freed;
    }
    /// Evict up to `max_evict` idle non-locked GPU-resident conversations (Tier 1 ephemeral -> Tier 2 short ->
    /// Tier 3 LRU, excluding `protect_seq` / `protected_gpu_seq_` / `loading_slot_`) to free paged BasinKV
    /// cold-pool blocks. Parks eligible Tier 2 long conversations to Host RAM first when `allow_park_to_ram` is true.
    /// Returns number of idle GPU sequences evicted.
    size_t evict_idle_gpu_for_paged_pool(int protect_seq, size_t max_evict = SIZE_MAX, bool allow_park_to_ram = true) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (max_evict == 0 || reclaiming_gpu_kv_ || ephemeral_guard_ || kv_reclaim_suppressed_ > 0 || !multi_gpu_enabled())
            return 0;
        ScopedValueGuard reclaim_guard(reclaiming_gpu_kv_, true);
        drain_pending_kv_cow_releases_locked();

        struct Victim {
            int gpu_seq;
            int tier;
            uint64_t stamp;
        };
        std::vector<Victim> victims;
        const int64_t short_lim = std::min(o_.park_min, kProtectedLongTokens);
        for (size_t i = 0; i < slots_.size(); ++i) {
            const Slot& sl = slots_[i];
            if (sl.gpu_seq < 0 || sl.batch_locked || sl.seq.empty()) continue;
            if (sl.gpu_seq == protect_seq || sl.gpu_seq == protected_gpu_seq_ || i == loading_slot_) continue;
            const int tier = sl.ephemeral ? 0 : (len(sl) < short_lim ? 1 : 2);
            victims.push_back({sl.gpu_seq, tier, sl.stamp});
        }
        if (victims.empty()) return 0;
        std::sort(victims.begin(), victims.end(), [](const Victim& a, const Victim& b) {
            if (a.tier != b.tier) return a.tier < b.tier;
            return a.stamp < b.stamp;
        });

        int orig_bound = active_seq_;
        if constexpr (detail::HasMultiSeqApi<E>::value) orig_bound = e_.bound();
        struct RestoreBound {
            Conversations& self;
            int orig;
            ~RestoreBound() noexcept {
                if constexpr (detail::HasMultiSeqApi<E>::value) {
                    try {
                        if (self.e_.bound() != orig) self.e_.bind(orig);
                    } catch (...) {
                    }
                }
                self.active_seq_ = self.slots_[self.cur_].gpu_seq;
            }
        } restore{*this, orig_bound};

        size_t evicted = 0;
        size_t parked_cnt = 0;
        for (const Victim& v : victims) {
            if (evicted >= max_evict) break;
            if (park_or_drop_gpu_victim_locked(v.gpu_seq, v.tier, allow_park_to_ram)) ++parked_cnt;
            try {
                if constexpr (detail::HasMultiSeqApi<E>::value) e_.bind(v.gpu_seq);
                e_.reset();
                if constexpr (detail::HasReleaseKv<E>::value) (void) e_.release_kv();
            } catch (...) {
                ++evicted;
                break;
            }
            ++evicted;
        }
        if (evicted > 0 && o_.log) {
            std::fprintf(o_.log,
                         "strata-poly: multi-resident GPU pool: evicted %zu idle GPU sequence(s) for paged cold pool (parked=%zu)\n",
                         evicted, parked_cnt);
        }
        return evicted;
    }
    /// Evict a single idle non-locked GPU-resident conversation (Tier 1 -> Tier 2 -> Tier 3 LRU) to free paged
    /// BasinKV cold-pool blocks 1-by-1 inside `Engine::reserve_cold_all_with_reclaim()`. Returns 1 if evicted, else 0.
    size_t evict_one_idle_gpu_for_paged_pool(int protect_seq) {
        return evict_idle_gpu_for_paged_pool(protect_seq, /*max_evict=*/1, /*allow_park_to_ram=*/true);
    }

private:
    using Clock = std::chrono::steady_clock;

    using Blob = Spill;
    using BlobPtr = std::shared_ptr<const Blob>;
    struct Checkpoint {
        int64_t pos;
        BlobPtr state;
        bool explicit_mark = false;   // carried into a later branch even if the client omits cache_control
    };
    // The blob holds `count` rows from row `first`; the first `keep` of them are this conversation's.
    struct Rows {
        BlobPtr blob;
        int64_t first, count, keep;
    };
    struct Slot {
        std::vector<int32_t> seq;
        int64_t prompt = 0;             // seq's first tokens that the client sent
        int64_t last_turn = -1;         // latest recorded turn_at() checkpoint position; -1: none
        int64_t known_turn = -1;        // latest caller-reported turn_at() reached by seq (eviction metadata only); -1: none
        int64_t expected_turn = -1;     // latest caller-announced turn_at() for this request (may exceed seq if cancelled); -1: none
        int64_t last_prefix = -1;       // latest recorded prefix_at() checkpoint position; -1: none
        int64_t last_fork = -1;         // latest recorded dynamic Radix fork checkpoint position; -1: none
        int64_t known_prefix = -1;      // latest caller-reported prefix_at() position (eviction metadata only); -1: none
        bool explicit_prefix_reported = false;  // true only when this request itself called prefix_at() (not inherited via branch())
        bool incomplete = false;        // true when prompt prefill was cancelled/rewound before completion
        bool adopted_tail = false;      // true when exact-lineage promoted from a near-tip parked predecessor
        int64_t turn_prompt_end = -1;   // pre-batch prompt boundary for effort_position="end" header verification; -1: use prompt
        uint64_t lineage_id = 0;        // monotonic provenance token for safe batch-slot adopt() inheritance
        std::vector<Checkpoint> marks;  // by position
        std::vector<Rows> rows;         // back to back from row 0 (or from kv_cow_len when kv_cow_id != 0)
        uint64_t kv_cow_id = 0;         // Metal 2-segment CoW Q8_0 KV slab id (0: none)
        int64_t kv_cow_len = 0;         // immutable prefix rows held in kv_cow_id
        std::vector<std::pair<uint64_t, uint64_t>> disk_blocks;  // (prefix_key, content_key) of whole 4096-cell blocks on disk
        uint64_t stamp = 0;
        bool ephemeral = false;         // true for prefill_only resident="cache" warmups: never parked on switch
        int gpu_seq = -1;               // -1: RAM-parked or empty; 0..max_gpu_seqs_-1: live in engine on gpu_seq
        bool batch_locked = false;      // true: owned by active BGEN or staged BCO; never resumed in-place or evicted
        int64_t yielded_unread = 0;     // original unread count for BYIELD preemption when staying GPU-resident
    };
    struct DiskConvEntry {
        uint64_t key = 0;
        std::vector<int32_t> seq;
        int64_t prompt = 0;
        std::vector<int64_t> mark_positions;
        std::string disk_path;
        uint64_t stamp = 0;
        bool pending = false;
    };
    size_t raw_state_bytes_of() const {
        if constexpr (detail::HasRawStateApi<E>::value) return e_.raw_state_bytes();
        return e_.state_bytes();
    }
    bool needs_state_compaction() const {
        if constexpr (detail::HasRawStateApi<E>::value) return e_.raw_state_bytes() != e_.state_bytes();
        return false;
    }
    struct PinnedEntry {
        std::string name;
        bool resident = true;
        uint64_t stamp = 0;
        Slot slot;
        std::string disk_path;
        uint64_t disk_size = 0;
        int64_t disk_mtime_ns = 0;
        bool disk_verified = false;
        bool disk_lazy = false;
        uint64_t cow_id = 0;   ///< BasinKV CoW snapshot of the rows (auto prefixes only); 0: none
        // Disk positions are independent of RAM marks, which can be added or dropped.
        // Empty means only the endpoint is known (e.g. a newly attached disk path).
        std::vector<int64_t> disk_mark_positions;
    };
    struct Held {
        size_t count = 0, bytes = 0;
    };

    bool cow_supported() const {
        if constexpr (detail::HasCowPrefixApi<E>::value) return e_.supports_cow_prefix();
        return false;
    }
    uint64_t cow_capture(int64_t at) {
        if constexpr (detail::HasCowPrefixApi<E>::value) return e_.capture_cow_prefix(at);
        (void) at;
        return 0;
    }
    bool cow_mount(uint64_t id, int64_t at) {
        if constexpr (detail::HasCowPrefixApi<E>::value) return e_.mount_cow_prefix(id, at);
        (void) id;
        (void) at;
        return false;
    }
    bool cow_has(uint64_t id) const {
        if constexpr (detail::HasCowPrefixApi<E>::value) return id != 0 && e_.has_cow_prefix(id);
        (void) id;
        return false;
    }
    size_t cow_bytes(uint64_t id) const {
        if constexpr (detail::HasCowPrefixApi<E>::value) return id != 0 ? e_.cow_prefix_bytes(id) : 0;
        (void) id;
        return 0;
    }
    void cow_release(uint64_t id) {
        if constexpr (detail::HasCowPrefixApi<E>::value) {
            if (id != 0) e_.release_cow_prefix(id);
        }
        (void) id;
    }
    void drain_pending_cow_releases_locked() {
        if (pending_cow_releases_.empty()) return;
        std::vector<uint64_t> ids;
        ids.swap(pending_cow_releases_);
        for (uint64_t id : ids) cow_release(id);
    }
    bool cow2_supported() const {
        if constexpr (detail::HasKvCowPrefixApi<E>::value) return e_.supports_kv_cow_prefix();
        return false;
    }
    int64_t cow2_idx_block() const {
        if constexpr (detail::HasKvCowPrefixApi<E>::value) return e_.kv_cow_idx_block();
        return 0;
    }
    int64_t cow2_min_len() const {
        if constexpr (detail::HasKvCowPrefixApi<E>::value) return e_.kv_cow_min_len();
        return 0;
    }
    bool cow2_mount(uint64_t id, int64_t len) {
        if constexpr (detail::HasKvCowPrefixApi<E>::value) return id != 0 && e_.mount_kv_cow_prefix(id, len);
        (void) id;
        (void) len;
        return false;
    }
    bool cow2_has(uint64_t id) const {
        if constexpr (detail::HasKvCowPrefixApi<E>::value) return id != 0 && e_.has_kv_cow_prefix(id);
        (void) id;
        return false;
    }
    size_t cow2_bytes(uint64_t id) const {
        if constexpr (detail::HasKvCowPrefixApi<E>::value) return id != 0 ? e_.kv_cow_prefix_bytes(id) : 0;
        (void) id;
        return 0;
    }
    bool cow2_retain(uint64_t id) noexcept {
        if constexpr (detail::HasKvCowPrefixApi<E>::value) return id != 0 && e_.retain_kv_cow_prefix(id);
        (void) id;
        return false;
    }
    void cow2_release(uint64_t id) noexcept {
        if constexpr (detail::HasKvCowPrefixApi<E>::value) {
            if (id != 0) e_.release_kv_cow_prefix(id);
        }
        (void) id;
    }
    uint64_t cow2_bound_id() const noexcept {
        if constexpr (detail::HasKvCowPrefixApi<E>::value) return e_.kv_cow_bound_id();
        return 0;
    }
    int64_t cow2_bound_len() const noexcept {
        if constexpr (detail::HasKvCowBoundLenApi<E>::value) return e_.kv_cow_bound_len();
        return 0;
    }
    bool cow2_keep_live_supported() const noexcept {
        return detail::HasKvCowKeepLiveApi<E>::value && cow2_supported();
    }
    bool cow2_has_capture_bytes() const noexcept {
        return detail::HasKvCowCaptureBytesApi<E>::value;
    }
    size_t cow2_capture_bytes() const noexcept {
        if constexpr (detail::HasKvCowCaptureBytesApi<E>::value) return e_.kv_cow_capture_bytes();
        return 0;
    }
    uint64_t cow2_capture_keep_live(int64_t at) {
        if constexpr (detail::HasKvCowKeepLiveApi<E>::value) return e_.capture_kv_cow_prefix_keep_live(at);
        (void) at;
        return 0;
    }
    size_t cow2_total_prefix_bytes() const noexcept {
        if constexpr (detail::HasKvCowTotalBytesApi<E>::value) return e_.kv_cow_total_prefix_bytes();
        return 0;
    }
    struct KvCowSlotGuard {
        Conversations& self;
        Slot& slot;
        bool armed = true;
        ~KvCowSlotGuard() {
            if (armed) self.release_slot_kv_cow(slot);
        }
    };
    void defer_slot_kv_cow_release(Slot& s) noexcept {
        if (s.kv_cow_id != 0) {
            pending_kv_cow_releases_.push_back(s.kv_cow_id);
            s.kv_cow_id = 0;
            s.kv_cow_len = 0;
        }
    }
    void drain_pending_kv_cow_releases_locked() noexcept {
        if (pending_kv_cow_releases_.empty()) return;
        std::vector<uint64_t> ids;
        ids.swap(pending_kv_cow_releases_);
        for (uint64_t id : ids) cow2_release(id);
    }
    void release_slot_kv_cow(Slot& s) noexcept {
        if (s.kv_cow_id != 0) {
            cow2_release(s.kv_cow_id);
            s.kv_cow_id = 0;
            s.kv_cow_len = 0;
        }
    }
    void clear_slot(Slot& s) noexcept {
        release_slot_kv_cow(s);
        s = Slot{};
    }
    void move_slot_into(Slot& dst, Slot&& src) noexcept {
        release_slot_kv_cow(dst);
        dst = std::move(src);
        src.kv_cow_id = 0;
        src.kv_cow_len = 0;
    }
    /// CoW entries whose snapshot the pool evicted under pressure: a disk-backed one is read from its file next
    /// time (disk_lazy), another one is dropped.
    void prune_dead_cow_locked() {
        drain_pending_cow_releases_locked();
        drain_pending_kv_cow_releases_locked();
        for (auto it = auto_prefixes_.begin(); it != auto_prefixes_.end();) {
            if (it->cow_id == 0 || cow_has(it->cow_id)) {
                ++it;
            } else if (!it->disk_path.empty()) {
                dehydrate_auto_entry(*it);
                ++it;
            } else {
                cow_release(it->cow_id);   // the engine's own records of the snapshot (Qwen4's --basinkv-qsa keys)
                it->cow_id = 0;
                release_slot_kv_cow(it->slot);
                it = auto_prefixes_.erase(it);
            }
        }
    }
    /// pin_auto_prefix() with a CoW snapshot. Restored::other: no snapshot was taken (the host copy goes on).
    Restored pin_auto_prefix_cow(const Slot& s, int64_t at, size_t lazy_idx, bool* captured_new,
                                 std::string* existing_disk_path) {
        std::vector<const Blob*> cur_blobs;
        for (const Checkpoint& m : s.marks)
            if (m.pos <= at && m.state) cur_blobs.push_back(m.state.get());
        std::sort(cur_blobs.begin(), cur_blobs.end());
        cur_blobs.erase(std::unique(cur_blobs.begin(), cur_blobs.end()), cur_blobs.end());
        size_t* keep_ptr = lazy_idx < auto_prefixes_.size() ? &lazy_idx : nullptr;
        if (!fit_auto_pins(cur_blobs, 0, keep_ptr)) return Restored::memory;
        const uint64_t cid = cow_capture(at);
        if (cid == 0) return Restored::other;
        const size_t cow = cow_bytes(cid);
        const size_t budget = (size_t) o_.auto_prefix_mib << 20;
        const auto& auto_admit = o_.auto_prefix_admit ? o_.auto_prefix_admit : o_.admit;
        if (cow > budget || (auto_admit && !auto_admit(cow)) || !fit_auto_pins(cur_blobs, cow, keep_ptr)) {
            // No room for the snapshot: the host copy is tried instead (it is measured against the same limits).
            cow_release(cid);
            return Restored::other;
        }
        Slot in;
        in.seq.assign(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) at);
        in.prompt = at;
        for (const Checkpoint& m : s.marks)
            if (m.pos <= at && m.state) in.marks.push_back(m);
        const size_t entry_bytes = slot_bytes(in) + cow;
        if (keep_ptr) {
            PinnedEntry& entry = auto_prefixes_[lazy_idx];
            cow_release(entry.cow_id);
            release_slot_kv_cow(entry.slot);
            entry.slot = std::move(in);
            entry.cow_id = cid;
            entry.disk_lazy = false;
            entry.stamp = ++clock_;
            if (existing_disk_path) *existing_disk_path = entry.disk_path;
            if (captured_new) *captured_new = entry.disk_path.empty();
        } else {
            PinnedEntry entry;
            entry.resident = false;
            entry.stamp = ++clock_;
            entry.slot = std::move(in);
            entry.cow_id = cid;
            auto_prefixes_.push_back(std::move(entry));
            if (captured_new) *captured_new = true;
        }
        if (o_.log) {
            std::fprintf(o_.log,
                         "strata-poly: shared prefix cache: captured %lld tokens (CoW, %zu MiB); slots=%zu bytes=%zu MiB\n",
                         (long long) at, entry_bytes >> 20, auto_prefixes_.size(), auto_prefix_bytes_locked() >> 20);
        }
        return Restored::ok;
    }

    /// pin_auto_prefix() with a non-destructive Metal 2-segment KV CoW snapshot (STRATA_METAL_KV_COW=1).
    /// Restored::other: no snapshot was taken (the host copy goes on).
    Restored pin_auto_prefix_cow2(Slot& s, int64_t at, size_t lazy_idx, bool* captured_new,
                                  std::string* existing_disk_path) {
        const int64_t blk = cow2_idx_block();
        if (blk <= 0 || (at % blk) != 0 || at <= cow2_min_len()) return Restored::other;
        const bool already_bound = (s.kv_cow_id != 0);
        if (!already_bound && !s.rows.empty()) return Restored::other;
        if (!already_bound && cow2_bound_id() != 0) return Restored::other;
        if (already_bound && (at != s.kv_cow_len || !cow2_has(s.kv_cow_id))) return Restored::other;
        if (!already_bound && !cow2_keep_live_supported()) return Restored::other;

        const auto marks = prefix_marks(s, at);
        if (marks.empty()) return Restored::other;
        std::vector<const Blob*> cur_blobs;
        for (const Checkpoint* m : marks)
            if (m && m->state) cur_blobs.push_back(m->state.get());
        std::sort(cur_blobs.begin(), cur_blobs.end());
        cur_blobs.erase(std::unique(cur_blobs.begin(), cur_blobs.end()), cur_blobs.end());

        size_t* keep_ptr = lazy_idx < auto_prefixes_.size() ? &lazy_idx : nullptr;
        const size_t budget = (size_t) o_.auto_prefix_mib << 20;
        const auto& auto_admit = o_.auto_prefix_admit ? o_.auto_prefix_admit : o_.admit;

        uint64_t id = 0;
        if (already_bound) {
            id = s.kv_cow_id;
        } else {
            if (cow2_has_capture_bytes()) {
                const size_t est_cow = cow2_capture_bytes();
                if (est_cow > budget || (auto_admit && !auto_admit(est_cow)) ||
                    !fit_auto_pins(cur_blobs, est_cow, keep_ptr)) {
                    // Do not split live buffers when the prospective slab cannot fit; let host-RAM pin_auto_prefix try `[0, at)`.
                    return Restored::other;
                }
            } else if (!fit_auto_pins(cur_blobs, 0, keep_ptr)) {
                return Restored::memory;
            }
            id = cow2_capture_keep_live(at);
            if (id == 0) return Restored::other;
            // `s` now owns ref #1 of the live slab bound to seq 0 (no host-RAM rows copied).
            s.kv_cow_id = id;
            s.kv_cow_len = at;
        }

        const size_t cow = is_pinned_kv_cow(id) ? 0 : cow2_bytes(id);
        if (cow > budget || (auto_admit && !auto_admit(cow)) || !fit_auto_pins(cur_blobs, 0, keep_ptr, id)) {
            // `s` keeps ref #1 cleanly so live Turn 1 and subsequent branch_kv_cow(at) reuse the slab.
            return Restored::memory;
        }
        if (!cow2_retain(id)) {
            // `s` keeps ref #1 cleanly; no leak or dangling handle.
            return Restored::memory;
        }

        Slot in;
        KvCowSlotGuard in_cow_guard{*this, in};
        in.kv_cow_id = id;
        in.kv_cow_len = at;
        in.seq.assign(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) at);
        in.prompt = at;
        for (const Checkpoint* m : marks) in.marks.push_back(*m);
        const size_t entry_bytes = slot_bytes(in);
        if (keep_ptr) {
            PinnedEntry& entry = auto_prefixes_[lazy_idx];
            cow_release(entry.cow_id);
            entry.cow_id = 0;
            move_slot_into(entry.slot, std::move(in));
            in_cow_guard.armed = false;
            entry.disk_lazy = false;
            entry.stamp = ++clock_;
            if (existing_disk_path) *existing_disk_path = entry.disk_path;
            if (captured_new) *captured_new = entry.disk_path.empty();
        } else {
            PinnedEntry entry;
            entry.resident = false;
            entry.stamp = ++clock_;
            entry.disk_lazy = false;
            auto_prefixes_.reserve(auto_prefixes_.size() + 1);
            move_slot_into(entry.slot, std::move(in));
            in_cow_guard.armed = false;
            KvCowSlotGuard entry_cow_guard{*this, entry.slot};
            auto_prefixes_.push_back(std::move(entry));
            entry_cow_guard.armed = false;
            if (captured_new) *captured_new = true;
        }
        if (o_.log) {
            std::fprintf(o_.log,
                         "strata-poly: shared prefix cache: captured %lld tokens (kv_cow, %zu MiB); slots=%zu bytes=%zu MiB\n",
                         (long long) at, entry_bytes >> 20, auto_prefixes_.size(), auto_prefix_bytes_locked() >> 20);
        }
        return Restored::ok;
    }

    void dehydrate_auto_entry(PinnedEntry& entry) {
        cow_release(entry.cow_id);
        entry.cow_id = 0;
        const int64_t n = len(entry.slot);
        entry.slot.prompt = n;
        entry.slot.marks.clear();
        entry.slot.marks.push_back({n, nullptr});
        entry.slot.rows.clear();
        release_slot_kv_cow(entry.slot);
        entry.disk_lazy = true;
    }

    static constexpr size_t kMaxExtraMarks = 4;
    bool is_extra_mark(int64_t pos) const {
        return !extra_marks_.empty() && std::binary_search(extra_marks_.begin(), extra_marks_.end(), pos);
    }

    // A periodic checkpoint can be large. Save the endpoint and at most four explicit marks.
    // Prefer this request's breakpoints over any inherited from a previous turn.
    std::vector<const Checkpoint*> prefix_marks(const Slot& s, int64_t at) const {
        std::vector<const Checkpoint*> marks;
        for (const Checkpoint& m : s.marks) {
            if (m.pos > at) break;
            if (m.state && (m.pos == at || m.explicit_mark)) marks.push_back(&m);
        }
        if (marks.empty() || marks.back()->pos != at) return {};
        while (marks.size() > kMaxExtraMarks + 1) {
            auto old = std::find_if(marks.begin(), marks.end() - 1,
                                    [&](const Checkpoint* m) { return !is_extra_mark(m->pos); });
            marks.erase(old);
        }
        return marks;
    }

    uint64_t slot_save_bytes(const Slot& s) const {
        const uint64_t n = (uint64_t) len(s);
        return n == 0 ? 0 : sizeof(Saved) + n * 4 + marks_saved(s) * (8 + e_.state_bytes()) + n * e_.row_bytes();
    }
    size_t slot_bytes(const Slot& s) const {
        size_t bytes = 0;
        for (const Checkpoint& m : s.marks)
            if (m.state) bytes += m.state->bytes();
        for (const Rows& r : s.rows)
            if (r.blob) bytes += r.blob->bytes();
        if (s.kv_cow_id != 0) bytes += cow2_bytes(s.kv_cow_id);
        return bytes;
    }
    bool is_pinned_kv_cow(uint64_t id) const {
        if (id == 0) return false;
        for (const PinnedEntry& p : pinned_)
            if (!p.disk_lazy && p.slot.kv_cow_id == id) return true;
        return false;
    }
    bool is_pinned_kv_cow_excluding(uint64_t id, const std::string& exclude) const {
        if (id == 0) return false;
        for (const PinnedEntry& p : pinned_)
            if (!p.disk_lazy && p.name != exclude && p.slot.kv_cow_id == id) return true;
        return false;
    }
    bool is_auto_prefix_kv_cow(uint64_t id) const {
        if (id == 0) return false;
        for (const PinnedEntry& p : auto_prefixes_)
            if (!p.disk_lazy && p.slot.kv_cow_id == id) return true;
        return false;
    }
    bool is_pinned_blob(const Blob* b) const {
        if (!b) return false;
        for (const PinnedEntry& p : pinned_) {
            if (p.disk_lazy) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (m.state.get() == b) return true;
            for (const Rows& r : p.slot.rows)
                if (r.blob.get() == b) return true;
        }
        return false;
    }
    bool is_auto_prefix_blob(const Blob* b) const {
        if (!b) return false;
        for (const PinnedEntry& p : auto_prefixes_) {
            if (p.disk_lazy) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (m.state.get() == b) return true;
            for (const Rows& r : p.slot.rows)
                if (r.blob.get() == b) return true;
        }
        return false;
    }
    size_t auto_prefix_bytes_locked() const {
        std::vector<const Blob*> seen;
        std::vector<uint64_t> seen_cow2;
        for (const PinnedEntry& p : auto_prefixes_) {
            if (p.disk_lazy) continue;
            if (p.slot.kv_cow_id != 0 && !is_pinned_kv_cow(p.slot.kv_cow_id))
                seen_cow2.push_back(p.slot.kv_cow_id);
            for (const Checkpoint& m : p.slot.marks)
                if (m.state) seen.push_back(m.state.get());
            for (const Rows& r : p.slot.rows)
                if (r.blob) seen.push_back(r.blob.get());
        }
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        std::sort(seen_cow2.begin(), seen_cow2.end());
        seen_cow2.erase(std::unique(seen_cow2.begin(), seen_cow2.end()), seen_cow2.end());
        size_t total = 0;
        for (const Blob* b : seen)
            if (!is_pinned_blob(b)) total += b->bytes();
        for (uint64_t id : seen_cow2) total += cow2_bytes(id);
        for (const PinnedEntry& p : auto_prefixes_)
            if (!p.disk_lazy) total += cow_bytes(p.cow_id);
        return total;
    }
    bool fit_auto_pins(const std::vector<const Blob*>& cur_blobs, size_t tail_bytes, size_t* keep_idx = nullptr,
                       uint64_t cur_kv_cow_id = 0) {
        if (o_.auto_prefix_mib < 1 || o_.auto_prefix_slots < 1) return false;
        const size_t budget = (size_t) o_.auto_prefix_mib << 20;
        size_t alone = tail_bytes;
        if (cur_kv_cow_id != 0 && !is_pinned_kv_cow(cur_kv_cow_id))
            alone += cow2_bytes(cur_kv_cow_id);
        for (const Blob* b : cur_blobs)
            if (b && !is_pinned_blob(b)) alone += b->bytes();
        if (alone > budget) return false;

        const size_t slot_limit = (size_t) o_.auto_prefix_slots;
        const auto need_slot_evict = [&]() {
            return keep_idx ? (auto_prefixes_.size() > slot_limit) : (auto_prefixes_.size() >= slot_limit);
        };
        while (need_slot_evict()) {
            size_t victim = auto_prefixes_.size();
            for (size_t i = 0; i < auto_prefixes_.size(); ++i) {
                if (keep_idx && i == *keep_idx) continue;
                if (victim == auto_prefixes_.size() || auto_prefixes_[i].stamp < auto_prefixes_[victim].stamp)
                    victim = i;
            }
            if (victim == auto_prefixes_.size()) return false;
            cow_release(auto_prefixes_[victim].cow_id);
            release_slot_kv_cow(auto_prefixes_[victim].slot);
            auto_prefixes_.erase(auto_prefixes_.begin() + (std::ptrdiff_t) victim);
            if (keep_idx && victim < *keep_idx) --(*keep_idx);
        }

        auto projected = [&]() {
            std::vector<const Blob*> seen;
            for (const Blob* b : cur_blobs)
                if (b) seen.push_back(b);
            size_t cow_total = 0;
            std::vector<uint64_t> seen_cow2;
            if (cur_kv_cow_id != 0 && !is_pinned_kv_cow(cur_kv_cow_id))
                seen_cow2.push_back(cur_kv_cow_id);
            for (size_t i = 0; i < auto_prefixes_.size(); ++i) {
                if (keep_idx && i == *keep_idx) continue;
                const PinnedEntry& p = auto_prefixes_[i];
                if (p.disk_lazy) continue;
                cow_total += cow_bytes(p.cow_id);
                if (p.slot.kv_cow_id != 0 && !is_pinned_kv_cow(p.slot.kv_cow_id))
                    seen_cow2.push_back(p.slot.kv_cow_id);
                for (const Checkpoint& m : p.slot.marks)
                    if (m.state) seen.push_back(m.state.get());
                for (const Rows& r : p.slot.rows)
                    if (r.blob) seen.push_back(r.blob.get());
            }
            std::sort(seen.begin(), seen.end());
            seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
            std::sort(seen_cow2.begin(), seen_cow2.end());
            seen_cow2.erase(std::unique(seen_cow2.begin(), seen_cow2.end()), seen_cow2.end());
            size_t total = tail_bytes + cow_total;
            for (uint64_t id : seen_cow2) total += cow2_bytes(id);
            for (const Blob* b : seen)
                if (!is_pinned_blob(b)) total += b->bytes();
            return total;
        };
        while (projected() > budget) {
            size_t victim = auto_prefixes_.size();
            for (size_t i = 0; i < auto_prefixes_.size(); ++i) {
                if (keep_idx && i == *keep_idx) continue;
                if (auto_prefixes_[i].disk_lazy) continue;
                if (victim == auto_prefixes_.size() || auto_prefixes_[i].stamp < auto_prefixes_[victim].stamp)
                    victim = i;
            }
            if (victim == auto_prefixes_.size()) return false;
            if (!auto_prefixes_[victim].disk_path.empty()) {
                dehydrate_auto_entry(auto_prefixes_[victim]);
            } else {
                cow_release(auto_prefixes_[victim].cow_id);
                release_slot_kv_cow(auto_prefixes_[victim].slot);
                auto_prefixes_.erase(auto_prefixes_.begin() + (std::ptrdiff_t) victim);
                if (keep_idx && victim < *keep_idx) --(*keep_idx);
            }
        }
        return true;
    }
    DiskPrefixLoad hydrate_disk_auto_prefix(size_t& idx) {
        if (idx >= auto_prefixes_.size() || !o_.load_disk_prefix) return DiskPrefixLoad::corrupt;
        const Clock::time_point t0 = Clock::now();
        const std::string path = auto_prefixes_[idx].disk_path;
        const std::vector<int32_t> expected_seq = auto_prefixes_[idx].slot.seq;
        const int64_t expected_at = (int64_t) expected_seq.size();
        if (path.empty() || expected_at < 1) return DiskPrefixLoad::corrupt;

        Slot staged;
        bool staged_ok = false;
        const PrefixStreamLoader loader = [&](uint64_t bytes, int64_t most, size_t piece,
                                              const std::function<bool(void*, size_t)>& get) -> Restored {
            staged = Slot{};
            staged_ok = false;
            const size_t row = e_.row_bytes(), state = e_.state_bytes();
            const size_t budget = (size_t) std::max<int64_t>(o_.auto_prefix_mib, 0) << 20;
            Saved head{};
            if (bytes < sizeof head || !get(&head, sizeof head) || head.row_bytes != row || head.state_bytes != state ||
                head.tokens == 0 || head.tokens != (uint64_t) expected_at || head.tokens > (uint64_t) most ||
                head.prompt > head.tokens || head.marks == 0 || head.marks > 64 || head.piece_rows == 0 ||
                head.piece_rows > std::max<uint64_t>(piece / std::max<size_t>(row, 1), 1) ||
                bytes != sizeof head + head.tokens * 4 + head.marks * (8 + state) + head.tokens * row)
                return Restored::other;
            const size_t need_bytes = (size_t) head.marks * state + (size_t) head.tokens * row;
            if (need_bytes > budget) return Restored::memory;
            const auto& auto_admit = o_.auto_prefix_admit ? o_.auto_prefix_admit : o_.admit;
            if (auto_admit && !auto_admit(need_bytes)) return Restored::memory;
            const int64_t n = (int64_t) head.tokens, per = (int64_t) head.piece_rows;
            try {
                staged.seq.resize((size_t) n);
            } catch (const std::bad_alloc&) {
                return Restored::memory;
            }
            if (!get(staged.seq.data(), (size_t) n * 4)) return Restored::cut;
            if (staged.seq != expected_seq) return Restored::other;
            for (uint64_t k = 0; k < head.marks; ++k) {
                int64_t pos = 0;
                const int64_t after = staged.marks.empty() ? 0 : staged.marks.back().pos;
                if (!get(&pos, 8) || pos <= after || pos > n || (pos == n) != (k + 1 == head.marks))
                    return Restored::other;
                const BlobPtr b = blob(state);
                if (!b) return Restored::memory;
                if (!get(b->data(), state)) return Restored::cut;
                staged.marks.push_back({pos, b});
            }
            for (int64_t first = 0; first < n; first += per) {
                const int64_t m = std::min(per, n - first);
                const BlobPtr b = blob((size_t) m * row);
                if (!b) return Restored::memory;
                if (!get(b->data(), (size_t) m * row)) return Restored::cut;
                staged.rows.push_back({b, first, m, m});
            }
            staged.prompt = n;
            staged.stamp = clock_;
            staged_ok = has_mark(staged, expected_at);
            return staged_ok ? Restored::ok : Restored::other;
        };

        DiskPrefixLoad res = DiskPrefixLoad::corrupt;
        try {
            res = o_.load_disk_prefix(path, loader);
        } catch (...) {
            return DiskPrefixLoad::corrupt;
        }
        if (res != DiskPrefixLoad::ok) return res;
        if (!staged_ok) return DiskPrefixLoad::corrupt;

        std::vector<int64_t> verified_marks;
        verified_marks.reserve(staged.marks.size());
        for (const Checkpoint& m : staged.marks) verified_marks.push_back(m.pos);
        std::vector<const Blob*> staged_blobs;
        for (const Checkpoint& m : staged.marks)
            if (m.state) staged_blobs.push_back(m.state.get());
        for (const Rows& r : staged.rows)
            if (r.blob) staged_blobs.push_back(r.blob.get());
        std::sort(staged_blobs.begin(), staged_blobs.end());
        staged_blobs.erase(std::unique(staged_blobs.begin(), staged_blobs.end()), staged_blobs.end());
        if (!fit_auto_pins(staged_blobs, 0, &idx)) return DiskPrefixLoad::memory;

        cow_release(auto_prefixes_[idx].cow_id);
        auto_prefixes_[idx].cow_id = 0;   // a hydrated entry is a host copy
        move_slot_into(auto_prefixes_[idx].slot, std::move(staged));
        auto_prefixes_[idx].disk_mark_positions = std::move(verified_marks);
        auto_prefixes_[idx].disk_lazy = false;
        auto_prefixes_[idx].stamp = clock_;
        if (o_.log) {
            std::fprintf(o_.log, "strata-poly: shared prefix cache: loaded %lld tokens from disk (%s, %.0f ms)\n",
                         (long long) expected_at, path.c_str(),
                         std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        return DiskPrefixLoad::ok;
    }
    bool has_disk_pin_loader() const { return bool(o_.load_disk_pin || o_.load_disk_prefix); }

    void clear_duplicate_pinned_disk_path_locked(const std::string& path, const std::string& keep_name) {
        for (auto it = pinned_.begin(); it != pinned_.end();) {
            if (it->name != keep_name && it->disk_path == path) {
                if (it->disk_lazy) {
                    release_slot_kv_cow(it->slot);
                    it = pinned_.erase(it);
                    continue;
                }
                it->disk_path.clear();
                it->disk_size = 0;
                it->disk_mtime_ns = 0;
                it->disk_verified = false;
            }
            ++it;
        }
    }

    // Stream a lazy SSD-only named pin directly from disk into the engine (0 permanent KV/state payload retention on
    // `pinned_`: the pin stays `disk_lazy = true`, only a bounded piece buffer is used transiently during row loading).
    // Engine/GPU exceptions (e.g. `BasinKvBlockLost`, `KvFull`, fatal GPU errors) are NOT swallowed — after clearing
    // `slots_[cur_]`, they propagate to the caller's batch/GPU recovery handlers.
    DiskConvLoad restore_disk_pin(size_t idx, int64_t need, bool* erase_corrupt = nullptr) {
        if (erase_corrupt) *erase_corrupt = false;
        const auto& loader_fn = o_.load_disk_pin ? o_.load_disk_pin : o_.load_disk_prefix;
        if (idx >= pinned_.size() || !loader_fn) {
            if (erase_corrupt) *erase_corrupt = true;
            return DiskConvLoad::corrupt;
        }
        const Clock::time_point t0 = Clock::now();
        const std::string pin_name = pinned_[idx].name;
        const std::string path = pinned_[idx].disk_path;
        const std::vector<int32_t> expected_seq = pinned_[idx].slot.seq;
        const int64_t expected_at = (int64_t) expected_seq.size();
        if (path.empty() || expected_at < 1 || need < 1 || need > expected_at) {
            if (erase_corrupt) *erase_corrupt = true;
            return DiskConvLoad::corrupt;
        }

        Slot in;
        bool engine_mutated = false;
        bool staged_ok = false;
        const int keep_checkpoints = std::max(o_.checkpoints, 0);
        const PrefixStreamLoader stream = [&](uint64_t bytes, int64_t most, size_t piece,
                                              const std::function<bool(void*, size_t)>& get) -> Restored {
            in = Slot{};
            staged_ok = false;
            const size_t row = e_.row_bytes(), state = e_.state_bytes();
            Saved head{};
            if (bytes < sizeof head || !get(&head, sizeof head) || head.row_bytes != row || head.state_bytes != state ||
                head.tokens == 0 || head.tokens != (uint64_t) expected_at || head.tokens > (uint64_t) most ||
                head.prompt > head.tokens || head.marks == 0 || head.marks > 64 || head.piece_rows == 0 ||
                head.piece_rows > std::max<uint64_t>(piece / std::max<size_t>(row, 1), 1) ||
                bytes != sizeof head + head.tokens * 4 + head.marks * (8 + state) + head.tokens * row)
                return Restored::other;
            const int64_t n = (int64_t) head.tokens, per = (int64_t) head.piece_rows;
            try {
                in.seq.resize((size_t) n);
            } catch (const std::bad_alloc&) {
                return Restored::memory;
            }
            if (!get(in.seq.data(), (size_t) n * 4)) return Restored::cut;
            if (in.seq != expected_seq) return Restored::other;
            std::unique_ptr<uint8_t[]> target_state;
            std::unique_ptr<uint8_t[]> skip_state;
            bool found_need = false;
            int64_t prev_mark_pos = 0;
            for (uint64_t k = 0; k < head.marks; ++k) {
                int64_t pos = 0;
                if (!get(&pos, 8) || pos <= prev_mark_pos || pos > n || (pos == n) != (k + 1 == head.marks))
                    return Restored::other;
                prev_mark_pos = pos;
                if (keep_checkpoints == 0) {
                    if (pos == need) {
                        if (state > 0) {
                            target_state.reset(new (std::nothrow) uint8_t[state]);
                            if (!target_state) return Restored::memory;
                            if (!get(target_state.get(), state)) return Restored::cut;
                        }
                        found_need = true;
                    } else if (state > 0) {
                        if (!skip_state) {
                            skip_state.reset(new (std::nothrow) uint8_t[state]);
                            if (!skip_state) return Restored::memory;
                        }
                        if (!get(skip_state.get(), state)) return Restored::cut;
                    }
                } else {
                    const BlobPtr b = blob(state);
                    if (!b) return Restored::memory;
                    if (!get(b->data(), state)) return Restored::cut;
                    in.marks.push_back({pos, b});
                    if (pos == need) found_need = true;
                }
            }
            skip_state.reset();
            if (!found_need) return Restored::other;
            const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[(size_t) per * row]);
            if (!buf) return Restored::memory;

            // Header, tokens, and checkpoints are validated and allocated before touching the engine.
            if (multi_gpu_enabled()) {
                const auto [s_idx, phys] = acquire_gpu_slot_for_new_conv(slots_.size());
                if (phys < 0) return Restored::memory;
                cur_ = s_idx;
                bind_seq(phys);
            } else if (!cur().seq.empty()) {
                if (park(slots_.size(), nullptr, true)) {
                    const size_t old = cur_;
                    detach_gpu_from_slot(old);
                    cur_ = take(old);
                    attach_gpu_to_slot(cur_, active_seq_);
                } else if (ephemeral_refused_) {
                    return Restored::memory;
                }
            }
            engine_mutated = true;
            clear_slot_keep_gpu(cur_);
            e_.reset();
            struct SlotRollback {
                Conversations* self;
                size_t idx;
                bool armed = true;
                ~SlotRollback() {
                    if (armed) self->clear_slot_keep_gpu(idx);
                }
            } rollback{this, cur_};
            try {
                for (int64_t first = 0; first < n; first += per) {
                    const int64_t m = std::min(per, n - first);
                    if (!get(buf.get(), (size_t) m * row)) {
                        e_.reset();
                        return Restored::cut;
                    }
                    if (first < need) {
                        const int64_t take_n = std::min(m, need - first);
                        e_.load_rows(buf.get(), first, m, first, take_n);
                    }
                }
                const uint8_t* st_ptr = keep_checkpoints == 0 ? target_state.get() : state_at(in, need);
                e_.load_state(st_ptr, need);
            } catch (const std::bad_alloc&) {
                clear_slot_keep_gpu(cur_);
                e_.reset();
                rollback.armed = false;
                return Restored::memory;
            }
            // Note: Engine exceptions (BasinKvBlockLost, KvFull, fatal GPU errors) escape with `slots_[cur_]`
            // cleared by `rollback` so `main.cpp` runs full GPU/batch recovery without swallowing lost blocks.
            rollback.armed = false;
            if (need < n) {
                in.seq.resize((size_t) need);
                while (!in.marks.empty() && in.marks.back().pos > need) in.marks.pop_back();
            }
            while (!in.marks.empty() && in.marks.size() > (size_t) keep_checkpoints) {
                std::vector<int64_t> pos;
                for (const Checkpoint& m : in.marks) pos.push_back(m.pos);
                in.marks.erase(in.marks.begin() + (std::ptrdiff_t) drop_of(pos));
            }
            in.prompt = need;
            in.stamp = clock_;
            staged_ok = true;
            return Restored::ok;
        };

        DiskPrefixLoad res = DiskPrefixLoad::corrupt;
        try {
            res = loader_fn(path, stream);
        } catch (const std::bad_alloc&) {
            res = DiskPrefixLoad::memory;
        }
        if (res != DiskPrefixLoad::ok || !staged_ok) {
            if (res != DiskPrefixLoad::memory) {
                if (erase_corrupt) *erase_corrupt = true;
            }
            if (engine_mutated) {
                clear_slot_keep_gpu(cur_);
                e_.reset();
                return DiskConvLoad::cut;
            }
            return res == DiskPrefixLoad::memory ? DiskConvLoad::memory : DiskConvLoad::corrupt;
        }
        assign_slot_keep_gpu(cur_, std::move(in));
        for (PinnedEntry& p : pinned_) {
            if (p.name == pin_name && p.disk_lazy) {
                p.stamp = clock_;
                if (p.disk_path == path && p.disk_size > 0) p.disk_verified = true;
                break;
            }
        }
        say("restored", need, t0, slots_.size(), " (pinned, disk)");
        return DiskConvLoad::ok;
    }

    bool is_pinned_excluding(const Blob* b, const std::string& exclude) const {
        for (const PinnedEntry& p : pinned_) {
            if (p.name == exclude || p.disk_lazy) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (m.state.get() == b) return true;
            for (const Rows& r : p.slot.rows)
                if (r.blob.get() == b) return true;
        }
        return false;
    }
    bool is_resident_pinned(const Blob* b) const {
        for (const PinnedEntry& p : pinned_) {
            if (!p.resident || p.disk_lazy) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (m.state.get() == b) return true;
            for (const Rows& r : p.slot.rows)
                if (r.blob.get() == b) return true;
        }
        return false;
    }
    void release_unpinned_blobs(const Slot& slot) const {
        for (const Checkpoint& m : slot.marks)
            if (m.state && !is_resident_pinned(m.state.get())) m.state->unpin_ram();
        for (const Rows& r : slot.rows)
            if (r.blob && !is_resident_pinned(r.blob.get())) r.blob->unpin_ram();
    }
    void release_unpinned_blobs(const PinnedEntry& dropped) const {
        if (!dropped.resident || dropped.disk_lazy) return;
        release_unpinned_blobs(dropped.slot);
    }
    size_t pinned_bytes_excluding(const std::string* exclude) const {
        std::vector<const Blob*> seen;
        std::vector<uint64_t> seen_cow2;
        for (const PinnedEntry& p : pinned_) {
            if (p.disk_lazy) continue;
            if (exclude && p.name == *exclude) continue;
            if (p.slot.kv_cow_id != 0) seen_cow2.push_back(p.slot.kv_cow_id);
            for (const Checkpoint& m : p.slot.marks)
                if (m.state) seen.push_back(m.state.get());
            for (const Rows& r : p.slot.rows)
                if (r.blob) seen.push_back(r.blob.get());
        }
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        std::sort(seen_cow2.begin(), seen_cow2.end());
        seen_cow2.erase(std::unique(seen_cow2.begin(), seen_cow2.end()), seen_cow2.end());
        size_t total = 0;
        for (const Blob* b : seen) total += b->bytes();
        for (uint64_t id : seen_cow2) total += cow2_bytes(id);
        return total;
    }
    bool fit_pins(const std::string& keep_name, size_t need) {
        if (o_.pin_mib < 1) return true;
        const size_t budget = (size_t) o_.pin_mib << 20;
        while (pinned_bytes_excluding(&keep_name) + need > budget) {
            size_t victim = pinned_.size();
            for (size_t i = 0; i < pinned_.size(); ++i)
                if (!pinned_[i].disk_lazy && pinned_[i].name != keep_name &&
                    (victim == pinned_.size() || pinned_[i].stamp < pinned_[victim].stamp))
                    victim = i;
            if (victim == pinned_.size()) return false;
            PinnedEntry gone = std::move(pinned_[victim]);
            pinned_.erase(pinned_.begin() + (std::ptrdiff_t) victim);
            release_slot_kv_cow(gone.slot);
            release_unpinned_blobs(gone);
            if (o_.log)
                std::fprintf(o_.log, "strata-poly: pinned prefix '%s' evicted (%lld tokens) to stay within %lld MiB\n",
                             gone.name.c_str(), (long long) len(gone.slot), (long long) o_.pin_mib);
        }
        return true;
    }

    Slot& cur() { return slots_[cur_]; }
    const Slot& cur() const { return slots_[cur_]; }
    static int64_t len(const Slot& s) { return (int64_t) s.seq.size(); }
    static int64_t rows_end(const Slot& s) {
        return s.rows.empty() ? 0 : s.rows.back().first + s.rows.back().keep;
    }
    int64_t saved(const Slot& s) const {
        const int64_t r = rows_end(s);
        if (s.kv_cow_id != 0 && cow2_has(s.kv_cow_id)) return std::max(r, s.kv_cow_len);
        return r;
    }
    // The checkpoints save() writes: the last two before the conversation's end, and one at its end, which is
    // the conversation's own when it has one there.
    static bool at_end(const Slot& s) { return !s.marks.empty() && s.marks.back().pos == len(s); }
    static size_t first_saved(const Slot& s) {
        const size_t keep = at_end(s) ? 3 : 2;
        return s.marks.size() > keep ? s.marks.size() - keep : 0;
    }
    static uint64_t marks_saved(const Slot& s) { return s.marks.size() - first_saved(s) + (at_end(s) ? 0 : 1); }

    static int64_t common(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        size_t n = 0;
        while (n < a.size() && n < b.size() && a[n] == b[n]) ++n;
        return (int64_t) n;
    }

    bool radix_tail_mark_active() const noexcept {
        return o_.radix_prefix && o_.radix_tail_mark && o_.checkpoints >= 2;
    }

    void reset_radix_request() {
        fork_ = -1;
        reused_branch_ = -1;
        tail_mark_ = -1;
        tail_every_ = -1;
        suppress_every_ = false;
        extra_marks_.clear();
    }

    int64_t best_lcp_locked(const std::vector<int32_t>& ids) const {
        const int64_t n = (int64_t) ids.size();
        if (n <= 1) return 0;
        int64_t best = 0;
        for (const Slot& s : slots_)
            if (!s.batch_locked && !s.seq.empty()) best = std::max(best, common(s.seq, ids));
        for (const PinnedEntry& p : pinned_)
            if (!p.slot.seq.empty()) best = std::max(best, common(p.slot.seq, ids));
        for (const PinnedEntry& p : auto_prefixes_) {
            if (p.cow_id != 0 && !cow_has(p.cow_id) && p.disk_path.empty()) continue;
            if (!p.slot.seq.empty()) best = std::max(best, common(p.slot.seq, ids));
        }
        for (const DiskConvEntry& d : disk_convs_)
            if (!d.seq.empty()) best = std::max(best, common(d.seq, ids));
        return std::min<int64_t>(best, n - 1);
    }

    void arm_radix_fork(int64_t best_lcp, int64_t resumed_at, int64_t n) {
        const int64_t min_delta = std::max<int64_t>(o_.radix_fork_min, 1);
        if (o_.radix_prefix && o_.checkpoints > 0 && best_lcp > resumed_at &&
            best_lcp - resumed_at >= min_delta && best_lcp < n - 1) {
            fork_ = best_lcp;
        }
        if (radix_tail_mark_active() && n >= 4096) {
            int64_t tp = ((n - 1) / 256) * 256;
            if ((n - 1) - tp < 16) tp -= 256;
            if (tp >= 256 && tp < n - 1) tail_mark_ = tp;
            if (o_.every > 0) {
                const int64_t te = ((n - 2) / o_.every) * o_.every;
                if (te > 0 && te < n - 1) tail_every_ = te;
            }
        }
    }

    // Minimum matched tokens required for arbitrary (unmarked) stateless-KV truncation so unrelated chats
    // sharing only a short chat-template opener never trigger branch()/enter()/from_pinned() thrashing.
    static constexpr int64_t kStatelessMinMatch = 128;

    // Pure-attention engines (no recurrent/SWA hidden state) can resume at any position covered by live or
    // host-saved KV rows without requiring a prior discrete checkpoint.
    bool stateless_kv() const { return o_.checkpoints > 0 && e_.state_bytes() == 0 && e_.row_bytes() > 0; }

    // Contiguous KV rows saved from row 0 in `s.rows`.
    static int64_t saved_rows(const Slot& s) {
        int64_t pos = 0;
        for (const Rows& r : s.rows) {
            if (!r.blob || r.keep <= 0 || r.first != pos) break;
            pos += r.keep;
        }
        return pos;
    }

    static constexpr int64_t kLiveTrimMinMatch = 128;

    int64_t live_trim_floor() const {
        if constexpr (detail::HasLiveTrimFloor<E>::value) return e_.live_trim_floor();
        return INT64_MAX;
    }

    // Captures the live engine's state at `at` (right after a live-ring rewind `load_state(nullptr, at)`)
    // into a real sorted checkpoint on `s`, enforcing `o_.checkpoints` without ever dropping `at`.
    void materialize_live_mark(Slot& s, int64_t at, BlobPtr buf) {
        e_.save_state(buf->data());
        const bool is_extra = is_extra_mark(at);
        auto it = std::lower_bound(s.marks.begin(), s.marks.end(), at,
                                   [](const Checkpoint& m, int64_t p) { return m.pos < p; });
        if (it != s.marks.end() && it->pos == at) {
            it->state = std::move(buf);
            it->explicit_mark = it->explicit_mark || is_extra;
        } else {
            s.marks.insert(it, Checkpoint{at, std::move(buf), is_extra});
        }
        while (s.marks.size() > (size_t) o_.checkpoints) {
            std::vector<int64_t> pos;
            pos.reserve(s.marks.size());
            for (const Checkpoint& m : s.marks) pos.push_back(m.pos);
            s.marks.erase(s.marks.begin() + (std::ptrdiff_t) drop_for_current(pos));
        }
    }

    // How far into a prompt of n tokens slot i gets it, given that they start with `same` tokens alike.
    int64_t reach(size_t i, int64_t same, int64_t n, bool allow_exact = false, bool allow_live_trim = true) const {
        const Slot& s = slots_[i];
        if (s.batch_locked) return 0;
        const bool gpu_live = (i == cur_) || (multi_gpu_enabled() && s.gpu_seq >= 0 && !s.batch_locked);
        if (gpu_live && same > 0 && same == len(s) && (allow_exact ? n >= same : n > same))
            return same;   // live on GPU right there
        const int64_t m = marked(s, same, n, allow_exact);
        int64_t lim = allow_exact ? std::min(same, n) : std::min(same, n - 1);
        if (stateless_kv() && lim >= kStatelessMinMatch) {
            if (gpu_live) return std::max(m, std::min(len(s), lim));
            return std::max(m, std::min(saved_rows(s), lim));
        }
        if (allow_live_trim && i == cur_ && o_.checkpoints > 0 && e_.state_bytes() > 0) {
            // Never live-rewind into the middle of a contiguous negative-token image span.
            while (lim > 0 && lim < len(s) && s.seq[(size_t) lim] < 0 && s.seq[(size_t) (lim - 1)] < 0) --lim;
            if (lim >= kLiveTrimMinMatch && lim <= len(s)) {
                bool pos_ok = true;
                if constexpr (requires(const E& e) { e.pos(); }) {
                    pos_ok = (lim <= e_.pos());
                }
                if (pos_ok) {
                    const int64_t floor = live_trim_floor();
                    if (lim >= floor) return std::max(m, lim);
                }
            }
        }
        return m;
    }
    int64_t pinned_reach(const Slot& s, int64_t same, int64_t n, bool allow_exact = false) const {
        int64_t f = marked(s, same, n, allow_exact);
        if (stateless_kv()) {
            const int64_t lim = allow_exact ? std::min(same, n) : std::min(same, n - 1);
            if (lim >= kStatelessMinMatch) f = std::max(f, std::min(saved_rows(s), lim));
        }
        return f;
    }
    // The last checkpoint of s a prompt of n tokens can be taken up from, when they start with `same` tokens alike.
    static int64_t marked(const Slot& s, int64_t same, int64_t n, bool allow_exact = false) {
        int64_t at = 0;
        const int64_t lim = allow_exact ? std::min(same, n) : std::min(same, n - 1);
        for (const Checkpoint& m : s.marks)
            if (m.pos <= lim) at = m.pos;
        return at;
    }
    static int64_t disk_auto_reach(const PinnedEntry& p, int64_t same, int64_t n, bool allow_exact) {
        const int64_t lim = allow_exact ? std::min(same, n) : std::min(same, n - 1);
        if (p.disk_mark_positions.empty()) {
            const int64_t end = len(p.slot);
            return end > 0 && end <= lim ? end : 0;
        }
        int64_t at = 0;
        for (int64_t pos : p.disk_mark_positions)
            if (pos <= lim) at = pos;
        return at;
    }
    static int64_t marked_positions(const std::vector<int64_t>& pos, int64_t same, int64_t n) {
        int64_t at = 0;
        const int64_t lim = std::min(same, n - 1);
        for (int64_t p : pos)
            if (p <= lim) at = p;
        return at;
    }

    // The start of what save() wrote, for restore() and pin(): the sizes checked against this engine and `bytes`,
    // the tokens and the checkpoints with their states.  The checkpoints are taken as a request's are (mark()),
    // without asking CacheOptions::admit: that is for what parking adds, and on a PC whose RAM the model fills
    // the question refused every restore.
    template<class Get>
    Restored read_start(uint64_t bytes, int64_t most, size_t piece, Get&& get, Saved& head, Slot& in) {
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        if (bytes < sizeof head || !get(&head, sizeof head) || head.row_bytes != row || head.state_bytes != state ||
            head.tokens == 0 || head.tokens > (uint64_t) most || head.prompt > head.tokens || head.marks == 0 ||
            head.marks > 64 || head.piece_rows == 0 ||
            head.piece_rows > std::max<uint64_t>(piece / std::max<size_t>(row, 1), 1) ||
            bytes != sizeof head + head.tokens * 4 + head.marks * (8 + state) + head.tokens * row)
            return Restored::other;
        const int64_t n = (int64_t) head.tokens;
        try {
            in.seq.resize((size_t) n);
        } catch (const std::bad_alloc&) {
            return Restored::memory;
        }
        if (!get(in.seq.data(), (size_t) n * 4)) return Restored::other;
        for (uint64_t k = 0; k < head.marks; ++k) {
            int64_t pos = 0;
            const int64_t after = in.marks.empty() ? 0 : in.marks.back().pos;
            if (!get(&pos, 8) || pos <= after || pos > n || (pos == n) != (k + 1 == head.marks)) return Restored::other;
            const BlobPtr b = blob(state);
            if (!b) return Restored::memory;
            if (!get(b->data(), state)) return Restored::other;
            in.marks.push_back({pos, b});
        }
        return Restored::ok;
    }

    // The engine takes a copy of the pinned conversation's first `at` tokens, a checkpoint of it, and the pinned one
    // stays as it is.  The conversation that leaves is parked if it can be.  The rows it has from the pinned one's
    // blobs are in the caches already: a chat that began as such a copy gives way to the next one without a copy.
    // With `cow_id`, the engine mounts that BasinKV CoW snapshot for the rows instead; 0 when it cannot, and the
    // engine then holds no conversation.
    int64_t from_pinned(const Slot& p, int64_t at, const char* note = " (pinned)", uint64_t cow_id = 0) {
        const Clock::time_point t0 = Clock::now();
        if (cow_id != 0) {
            if (multi_gpu_enabled()) {
                const auto [idx, phys] = acquire_gpu_slot_for_new_conv(slots_.size());
                if (phys < 0) return -1;
                cur_ = idx;
                bind_seq(phys);
            } else if (!cur().seq.empty()) {
                if (park(slots_.size(), nullptr, true)) {
                    const size_t old = cur_;
                    detach_gpu_from_slot(old);
                    cur_ = take(old);
                    attach_gpu_to_slot(cur_, active_seq_);
                } else if (ephemeral_refused_) {
                    return -1;
                }
            }
            if (!cow_mount(cow_id, at)) {
                clear_slot_keep_gpu(cur_);
                cur_fresh_ = true;
                e_.reset();
                return 0;
            }
            e_.load_state(state_at(p, at), at);
            Slot c;
            c.seq.assign(p.seq.begin(), p.seq.begin() + (std::ptrdiff_t) at);
            c.prompt = at;
            for (const Checkpoint& m : p.marks)
                if (m.pos <= at) c.marks.push_back(m);
            while (c.marks.size() > (size_t) std::max(o_.checkpoints, 0)) c.marks.erase(c.marks.begin());
            c.stamp = clock_;
            assign_slot_keep_gpu(cur_, std::move(c));
            cur_fresh_ = true;
            say("restored", at, t0, slots_.size(), " (shared prefix) [CoW]");
            return at;
        }
        int64_t have = 0;
        const bool p_cow = p.kv_cow_id != 0 && p.kv_cow_len > 0 && cow2_has(p.kv_cow_id);
        const int64_t need_from = p_cow ? std::min(p.kv_cow_len, at) : 0;
        const bool missing_kv_prefix =
            p.kv_cow_id != 0 && at > need_from &&
            (p.rows.empty() || p.rows[0].first > need_from) &&
            (p_cow || e_.row_bytes() > 0);
        if (missing_kv_prefix) {
            if (multi_gpu_enabled()) {
                const auto [idx, phys] = acquire_gpu_slot_for_new_conv(slots_.size());
                if (phys < 0) return -1;
                cur_ = idx;
                bind_seq(phys);
            } else if (!cur().seq.empty()) {
                if (park(slots_.size(), nullptr, true)) {
                    const size_t old = cur_;
                    detach_gpu_from_slot(old);
                    cur_ = take(old);
                    attach_gpu_to_slot(cur_, active_seq_);
                } else if (ephemeral_refused_) {
                    return -1;
                }
            }
            clear_slot_keep_gpu(cur_);
            cur_fresh_ = true;
            e_.reset();
            return 0;
        }
        if (multi_gpu_enabled()) {
            std::vector<Rows> old_rows;
            uint64_t old_cow_id = 0;
            int64_t old_cow_len = 0;
            const auto [idx, phys] = acquire_gpu_slot_for_new_conv(slots_.size(), &old_rows, &old_cow_id, &old_cow_len);
            if (phys < 0) return -1;
            cur_ = idx;
            bind_seq(phys);
            if (p_cow && old_cow_id == p.kv_cow_id && cow2_bound_id() == p.kv_cow_id)
                have = std::min({p.kv_cow_len, old_cow_len, at});
            const bool rows_compatible = (!p_cow && old_cow_id == 0) || (p_cow && old_cow_id == p.kv_cow_id);
            if (rows_compatible && (p.rows.empty() || p.rows[0].first == have)) {
                for (size_t k = 0; k < p.rows.size() && k < old_rows.size() && p.rows[k].blob == old_rows[k].blob; ++k) {
                    if (p.rows[k].first != have) break;
                    have = p.rows[k].first + std::min(p.rows[k].keep, old_rows[k].keep);
                    if (p.rows[k].keep != old_rows[k].keep) break;
                }
            }
        } else {
            if (p_cow && cur().kv_cow_id == p.kv_cow_id)
                have = std::min({p.kv_cow_len, cur().kv_cow_len, at});
            if (p.rows.empty() || p.rows[0].first == have) {
                for (size_t k = 0; k < p.rows.size() && k < cur().rows.size() && p.rows[k].blob == cur().rows[k].blob; ++k) {
                    if (p.rows[k].first != have) break;
                    have = p.rows[k].first + std::min(p.rows[k].keep, cur().rows[k].keep);
                    if (p.rows[k].keep != cur().rows[k].keep) break;
                }
            }
            if (!cur().seq.empty()) {
                if (park(slots_.size(), nullptr, true)) {
                    const size_t old = cur_;
                    detach_gpu_from_slot(old);
                    cur_ = take(old);
                    attach_gpu_to_slot(cur_, active_seq_);
                } else if (ephemeral_refused_) {
                    return -1;
                }
            }
        }
        Slot c;
        KvCowSlotGuard c_cow_guard{*this, c};
        c.seq.assign(p.seq.begin(), p.seq.begin() + (std::ptrdiff_t) at);
        c.prompt = at;
        for (const Checkpoint& m : p.marks)
            if (m.pos <= at) c.marks.push_back(m);
        if (p_cow) {
            const int64_t mount_len = std::min(p.kv_cow_len, at);
            if (mount_len <= 0 || !cow2_mount(p.kv_cow_id, mount_len)) {
                clear_slot_keep_gpu(cur_);
                cur_fresh_ = true;
                e_.reset();
                return 0;
            }
            have = std::max(have, mount_len);
            if (cow2_bound_id() == p.kv_cow_id) {
                if (!cow2_retain(p.kv_cow_id)) {
                    clear_slot_keep_gpu(cur_);
                    cur_fresh_ = true;
                    e_.reset();
                    return 0;
                }
                c.kv_cow_id = p.kv_cow_id;
                c.kv_cow_len = mount_len;
            }
        } else if (cow2_bound_id() != 0) {
            // Detach a stale KV CoW prefix slab before loading non-CoW rows from row 0 to avoid materializing it.
            e_.reset();
            have = 0;
        }
        bool inherit_rows = true;
        for (const Rows& r : p.rows) {
            if (r.first >= at) break;
            const int64_t want = std::min(r.keep, at - r.first);
            if (inherit_rows && (c.kv_cow_id != 0 || !p_cow)) {
                // On stateless-KV arbitrary truncation, avoid pinning an oversized parent blob into `c.rows`
                // so later park()/pin_auto_prefix()/pin_current() allocates only the exact rows needed.
                if (stateless_kv() && want < r.count) {
                    inherit_rows = false;
                } else {
                    c.rows.push_back({r.blob, r.first, r.count, want});
                }
            }
            const int64_t a = std::max(r.first, have), b = std::min(r.first + r.keep, at);
            if (a < b) e_.load_rows(r.blob->data(), r.first, r.count, a, b - a);
        }
        e_.load_state(state_ptr_for_load(p, at), at);
        while (c.marks.size() > (size_t) std::max(o_.checkpoints, 0)) c.marks.erase(c.marks.begin());
        ensure_stateless_mark(c, at);
        c.stamp = clock_;
        c_cow_guard.armed = false;
        assign_slot_keep_gpu(cur_, std::move(c));
        cur_fresh_ = true;
        say("restored", at, t0, slots_.size(), note);
        return at;
    }

    static bool has_mark(const Slot& s, int64_t at) {
        for (const Checkpoint& m : s.marks)
            if (m.pos == at && m.state) return true;
        return false;
    }

    static const uint8_t* state_at(const Slot& s, int64_t at) {
        for (const Checkpoint& m : s.marks)
            if (m.pos == at && m.state) return m.state->data();
        return nullptr;   // resume() only goes to positions reach() found
    }

    const uint8_t* state_ptr_for_load(const Slot& s, int64_t at) const {
        if (const uint8_t* p = state_at(s, at)) return p;
        if (e_.state_bytes() == 0) {
            static constexpr uint8_t kEmptyState = 0;
            return &kEmptyState;
        }
        return nullptr;
    }

    // Materialize a 0-byte checkpoint marker at `at` for stateless-KV engines so downstream invariants
    // (rewind(), park(), save(), auto-prefix capture, and disk spill) always see a valid mark at `at`.
    void ensure_stateless_mark(Slot& s, int64_t at) {
        if (!stateless_kv() || at <= 0 || has_mark(s, at)) return;
        const BlobPtr b = blob(0);
        if (!b) return;
        auto it = std::lower_bound(s.marks.begin(), s.marks.end(), at,
                                   [](const Checkpoint& m, int64_t p) { return m.pos < p; });
        s.marks.insert(it, Checkpoint{at, b, false});
        while (s.marks.size() > (size_t) o_.checkpoints) {
            std::vector<int64_t> pos;
            pos.reserve(s.marks.size());
            std::vector<int64_t> tier1;
            tier1.reserve(4);
            tier1.push_back(at);
            if (s.last_prefix > 0) tier1.push_back(s.last_prefix);
            if (o_.park_checkpoints > 0 && s.last_turn > 0) tier1.push_back(s.last_turn);
            if (o_.radix_prefix && s.last_fork > 0) tier1.push_back(s.last_fork);
            std::vector<int64_t> tier2;
            for (const Checkpoint& m : s.marks) {
                pos.push_back(m.pos);
                if (m.explicit_mark) tier2.push_back(m.pos);
            }
            size_t drop = drop_of(pos, tier1, tier2);
            if (s.marks[drop].pos == at) {
                size_t alt = s.marks.size();
                for (size_t k = 0; k < s.marks.size(); ++k) {
                    if (s.marks[k].pos != at) {
                        alt = k;
                        break;
                    }
                }
                if (alt == s.marks.size()) break;
                drop = alt;
            }
            s.marks.erase(s.marks.begin() + (std::ptrdiff_t) drop);
        }
    }

    static BlobPtr blob(size_t bytes) {
        auto b = std::make_shared<Blob>(bytes);
        return b->data() ? b : nullptr;
    }

    // A checkpoint of the current conversation at `at`, its state still to be written.  Null: there is one there,
    // or no memory for it.
    BlobPtr mark(int64_t at, bool explicit_mark) {
        Slot& s = cur();
        if (!s.marks.empty() && s.marks.back().pos == at) return nullptr;
        const BlobPtr b = blob(e_.state_bytes());
        if (!b) return nullptr;
        s.marks.push_back({at, b, explicit_mark});
        while (s.marks.size() > (size_t) o_.checkpoints) {
            std::vector<int64_t> pos;
            for (const Checkpoint& m : s.marks) pos.push_back(m.pos);
            s.marks.erase(s.marks.begin() + (std::ptrdiff_t) drop_for_current(pos));
        }
        return b;
    }

    // Of more checkpoints than are kept, the one that goes: the one whose neighbours are closest together.  The
    // last two stay, the end of this prompt and of the one before being where a client most often comes back to.
    // An active `protect` position (prefix_at) is spared whenever another droppable intermediate checkpoint exists.
    static size_t drop_of(const std::vector<int64_t>& pos, int64_t protect = -1, int64_t protect2 = -1) {
        size_t drop = 0;
        int64_t gap = INT64_MAX;
        for (size_t k = 0; k + 2 < pos.size(); ++k) {
            if ((protect > 0 && pos[k] == protect) || (protect2 > 0 && pos[k] == protect2)) continue;
            const int64_t g = pos[k + 1] - (k ? pos[k - 1] : 0);
            if (g < gap) gap = g, drop = k;
        }
        if (gap == INT64_MAX && pos.size() >= 3) {
            const int64_t penult = pos[pos.size() - 2];
            const bool penult_protected =
                (protect > 0 && penult == protect) || (protect2 > 0 && penult == protect2);
            if (!penult_protected) return pos.size() - 2;
        }
        if (gap == INT64_MAX) {
            for (size_t k = 0; k + 2 < pos.size(); ++k) {
                const int64_t g = pos[k + 1] - (k ? pos[k - 1] : 0);
                if (g < gap) gap = g, drop = k;
            }
        }
        return drop;
    }

    static size_t drop_of(const std::vector<int64_t>& pos, const std::vector<int64_t>& tier1,
                          const std::vector<int64_t>& tier2) {
        const auto in_vec = [](const std::vector<int64_t>& v, int64_t p) {
            for (int64_t q : v)
                if (q > 0 && p == q) return true;
            return false;
        };
        size_t drop = 0;
        int64_t gap = INT64_MAX;
        // Pass 1: drop unprotected intermediate checkpoint (neither Tier 1 nor Tier 2)
        for (size_t k = 0; k + 2 < pos.size(); ++k) {
            if (in_vec(tier1, pos[k]) || in_vec(tier2, pos[k])) continue;
            const int64_t g = pos[k + 1] - (k ? pos[k - 1] : 0);
            if (g < gap) gap = g, drop = k;
        }
        // Pass 1b: spare protected Tier-1/Tier-2 checkpoints over an unprotected penultimate mark (e.g. `--prompt-cache 2`)
        if (gap == INT64_MAX && pos.size() >= 3) {
            const int64_t penult = pos[pos.size() - 2];
            if (!in_vec(tier1, penult) && !in_vec(tier2, penult)) return pos.size() - 2;
        }
        // Pass 2: if all intermediates are protected, drop a Tier-2 (extra_marks_) checkpoint before Tier 1
        if (gap == INT64_MAX) {
            for (size_t k = 0; k + 2 < pos.size(); ++k) {
                if (in_vec(tier1, pos[k])) continue;
                const int64_t g = pos[k + 1] - (k ? pos[k - 1] : 0);
                if (g < gap) gap = g, drop = k;
            }
        }
        if (gap == INT64_MAX && pos.size() >= 3 && !in_vec(tier1, pos[pos.size() - 2])) {
            return pos.size() - 2;
        }
        // Pass 3: final fallback across all intermediates so marks.size() <= o_.checkpoints is always preserved
        if (gap == INT64_MAX) {
            for (size_t k = 0; k + 2 < pos.size(); ++k) {
                const int64_t g = pos[k + 1] - (k ? pos[k - 1] : 0);
                if (g < gap) gap = g, drop = k;
            }
        }
        return drop;
    }

    size_t drop_for_current(const std::vector<int64_t>& pos) const {
        if (!o_.radix_prefix) return drop_of(pos, prefix_, o_.park_checkpoints > 0 ? turn_ : -1);
        std::vector<int64_t> tier1;
        tier1.reserve(6);
        if (prefix_ > 0) tier1.push_back(prefix_);
        if (o_.park_checkpoints > 0 && turn_ > 0) tier1.push_back(turn_);
        if (fork_ > 0) tier1.push_back(fork_);
        if (reused_branch_ > 0) tier1.push_back(reused_branch_);
        if (radix_tail_mark_active()) {
            if (tail_mark_ > 0) tier1.push_back(tail_mark_);
            if (tail_every_ > 0) tier1.push_back(tail_every_);
        }
        return drop_of(pos, tier1, extra_marks_);
    }

    static void cut(Slot& s, int64_t at) {
        if (at >= len(s)) return;
        s.seq.resize((size_t) at);
        s.prompt = std::min(s.prompt, at);
        if (s.last_turn > at) s.last_turn = -1;
        if (s.known_turn > at) s.known_turn = -1;
        if (s.last_prefix > at) s.last_prefix = -1;
        if (s.last_fork > at) s.last_fork = -1;
        if (s.known_prefix > at) s.known_prefix = -1;
        if (s.turn_prompt_end > at) s.turn_prompt_end = -1;
        while (!s.marks.empty() && s.marks.back().pos > at) s.marks.pop_back();
        while (!s.rows.empty() && s.rows.back().first >= at) s.rows.pop_back();
        if (!s.rows.empty()) s.rows.back().keep = std::min(s.rows.back().keep, at - s.rows.back().first);
        if (s.kv_cow_id != 0 && at < s.kv_cow_len) s.kv_cow_len = at;
        const size_t full_blocks = at > 0 ? (size_t) (at / 4096) : 0;
        if (s.disk_blocks.size() > full_blocks) s.disk_blocks.resize(full_blocks);
    }

    bool is_shared_prefix_blob(const Blob* b) const {
        return is_pinned_blob(b) || is_auto_prefix_blob(b);
    }

    // Trim non-shared intermediate marks of s before parking while always preserving tip, last_turn,
    // last_prefix, last_fork (when radix_prefix is enabled), and any pinned/auto-prefix shared blobs, dropping
    // remaining intermediates with drop_of()'s smallest-gap rule.
    void trim_marks_for_park(Slot& s) const {
        if (o_.park_checkpoints < 2 || s.marks.size() <= 1) return;
        const auto non_shared_count = [&]() {
            size_t cnt = 0;
            for (const Checkpoint& m : s.marks)
                if (m.state && !is_shared_prefix_blob(m.state.get())) ++cnt;
            return cnt;
        };
        auto trim_pass = [&](bool protect_fork, bool protect_prefix) {
            const auto is_protected = [&](size_t k) {
                if (k + 1 >= s.marks.size()) return true;   // tip always stays
                const Checkpoint& m = s.marks[k];
                if (s.last_turn > 0 && m.pos == s.last_turn) return true;
                if (protect_prefix && s.last_prefix > 0 && m.pos == s.last_prefix) return true;
                if (protect_fork && o_.radix_prefix && s.last_fork > 0 && m.pos == s.last_fork) return true;
                if (m.state && is_shared_prefix_blob(m.state.get())) return true;
                return false;
            };
            while (non_shared_count() > (size_t) o_.park_checkpoints) {
                size_t drop = s.marks.size();
                int64_t gap = INT64_MAX;
                for (size_t k = 0; k + 1 < s.marks.size(); ++k) {
                    if (is_protected(k)) continue;
                    const int64_t g = s.marks[k + 1].pos - (k ? s.marks[k - 1].pos : 0);
                    if (g < gap) gap = g, drop = k;
                }
                if (drop == s.marks.size()) break;
                s.marks.erase(s.marks.begin() + (std::ptrdiff_t) drop);
            }
        };
        // Pass 1: preserve tip, last_turn, last_prefix, last_fork (when radix_prefix), and all shared blobs.
        trim_pass(/*protect_fork=*/true, /*protect_prefix=*/true);
        // Pass 2: if non_shared_count() still exceeds park_checkpoints (e.g. auto_prefix_mib == 0), allow unshared
        // last_fork, then unshared last_prefix, to be dropped by smallest-gap (always keeping tip, last_turn, shared).
        if (o_.radix_prefix && non_shared_count() > (size_t) o_.park_checkpoints) {
            trim_pass(/*protect_fork=*/false, /*protect_prefix=*/true);
            if (non_shared_count() > (size_t) o_.park_checkpoints)
                trim_pass(/*protect_fork=*/false, /*protect_prefix=*/false);
        }
    }

    static bool slot_has_heap(const Slot& s) {
        for (const Checkpoint& m : s.marks)
            if (m.state && m.state->bytes() > 0 && m.state->has_heap()) return true;
        for (const Rows& r : s.rows)
            if (r.blob && r.blob->bytes() > 0 && r.blob->has_heap()) return true;
        return false;
    }

    size_t slot_exclusive_bytes(const Slot& s, size_t skip_idx, size_t* heap_bytes = nullptr,
                                const std::vector<const Blob*>* already_charged = nullptr,
                                std::vector<const Blob*>* newly_charged = nullptr) const {
        if (heap_bytes) *heap_bytes = 0;
        std::vector<const Blob*> mine;
        for (const Checkpoint& m : s.marks)
            if (m.state) mine.push_back(m.state.get());
        for (const Rows& r : s.rows)
            if (r.blob) mine.push_back(r.blob.get());
        std::sort(mine.begin(), mine.end());
        mine.erase(std::unique(mine.begin(), mine.end()), mine.end());
        size_t bytes = 0;
        for (const Blob* b : mine) {
            if (is_shared_prefix_blob(b)) continue;
            if (already_charged &&
                std::find(already_charged->begin(), already_charged->end(), b) != already_charged->end()) {
                continue;
            }
            bool other = false;
            for (size_t j = 0; j < slots_.size() && !other; ++j) {
                if (j == skip_idx || slots_[j].seq.empty()) continue;
                for (const Checkpoint& m : slots_[j].marks)
                    if (m.state.get() == b) { other = true; break; }
                for (const Rows& r : slots_[j].rows)
                    if (!other && r.blob.get() == b) { other = true; break; }
            }
            if (!other) {
                bytes += b->bytes();
                if (heap_bytes && b->has_heap()) *heap_bytes += b->bytes();
                if (newly_charged) newly_charged->push_back(b);
            }
        }
        if (s.kv_cow_id != 0 && !is_pinned_kv_cow(s.kv_cow_id) && !is_auto_prefix_kv_cow(s.kv_cow_id)) {
            bool other = false;
            for (size_t j = 0; j < slots_.size() && !other; ++j) {
                if (j == skip_idx || slots_[j].seq.empty()) continue;
                if (slots_[j].kv_cow_id == s.kv_cow_id) other = true;
            }
            if (!other) bytes += cow2_bytes(s.kv_cow_id);
        }
        return bytes;
    }

    size_t slot_exclusive_bytes(size_t idx) const {
        return slot_exclusive_bytes(slots_[idx], idx);
    }

    size_t max_disk_conv_entries() const {
        return std::max<size_t>((size_t) std::max(o_.park_slots, 1) * 8, 32);
    }

    std::vector<std::string> disk_conv_paths_locked() const {
        std::vector<std::string> out;
        out.reserve(disk_convs_.size());
        for (const DiskConvEntry& d : disk_convs_)
            if (!d.disk_path.empty()) out.push_back(d.disk_path);
        return out;
    }

    void erase_disk_conv_by_key(uint64_t key) {
        for (auto it = disk_convs_.begin(); it != disk_convs_.end(); ++it) {
            if (it->key == key) {
                disk_convs_.erase(it);
                return;
            }
        }
    }

    void erase_pruned_disk_convs_locked(const std::vector<std::string>& pruned_fnames) {
        for (const std::string& pf : pruned_fnames) {
            if (pf.empty()) continue;
            for (auto it = disk_convs_.begin(); it != disk_convs_.end();) {
                if (!it->pending && it->disk_path.size() >= pf.size() &&
                    it->disk_path.compare(it->disk_path.size() - pf.size(), pf.size(), pf) == 0) {
                    it = disk_convs_.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }

    void upsert_disk_conv_locked(uint64_t key, std::vector<int32_t> tokens, int64_t prompt,
                                 std::vector<int64_t> mark_positions, std::string disk_path, bool pending,
                                 bool preserve_existing_marks = false) {
        const uint64_t st = ++clock_;
        const auto verified_tip_only = [](const std::vector<int64_t>& in_marks, size_t n_tok) {
            std::vector<int64_t> tip;
            if (!in_marks.empty() && n_tok > 0 && in_marks.back() == static_cast<int64_t>(n_tok)) {
                tip.push_back(in_marks.back());
            }
            return tip;
        };
        for (DiskConvEntry& d : disk_convs_) {
            if (d.key == key || (!disk_path.empty() && d.disk_path == disk_path)) {
                d.key = key;
                d.seq = std::move(tokens);
                d.prompt = prompt;
                if (!preserve_existing_marks) {
                    d.mark_positions = std::move(mark_positions);
                } else if (d.mark_positions.empty()) {
                    d.mark_positions = verified_tip_only(mark_positions, d.seq.size());
                }
                if (!disk_path.empty()) d.disk_path = std::move(disk_path);
                d.stamp = st;
                d.pending = pending;
                return;
            }
        }
        if (preserve_existing_marks) {
            // Entry was previously evicted from `disk_convs_` while ConvDiskWriter kept the saved/in-flight
            // key (`dedup_saved`/`dedup_inflight`). Never advertise unverified intermediate checkpoints (a
            // missing checkpoint causes load_conv_file_mmap() to unlink a valid file as corrupt); only the
            // tip checkpoint (`pos == tokens.size()`) is guaranteed by POLYCNV1 (`conv_disk_writer.hpp:628`).
            mark_positions = verified_tip_only(mark_positions, tokens.size());
            if (mark_positions.empty()) return;
        }
        const size_t cap = max_disk_conv_entries();
        while (disk_convs_.size() >= cap) {
            size_t victim = disk_convs_.size();
            for (size_t i = 0; i < disk_convs_.size(); ++i) {
                if (disk_convs_[i].pending) continue;
                if (victim == disk_convs_.size() || disk_convs_[i].stamp < disk_convs_[victim].stamp) victim = i;
            }
            if (victim == disk_convs_.size()) break;
            disk_convs_.erase(disk_convs_.begin() + (std::ptrdiff_t) victim);
        }
        disk_convs_.push_back({key, std::move(tokens), prompt, std::move(mark_positions), std::move(disk_path), st, pending});
    }

    void drain_disk_convs_locked() {
        if (!o_.take_completed_disk_convs) return;
        const auto events = o_.take_completed_disk_convs();
        for (const DiskConvCompleted& ev : events) {
            erase_pruned_disk_convs_locked(ev.pruned_fnames);
            if (!ev.ok) {
                erase_disk_conv_by_key(ev.key);
                continue;
            }
            for (DiskConvEntry& d : disk_convs_) {
                if (d.key == ev.key) {
                    d.pending = false;
                    if (!ev.path_utf8.empty()) d.disk_path = ev.path_utf8;
                    break;
                }
            }
        }
    }

    static std::vector<const Checkpoint*> conv_marks_to_save(const Slot& s,
                                                           const std::vector<int64_t>* required_marks = nullptr) {
        std::vector<const Checkpoint*> out;
        if (s.marks.empty()) return out;
        const size_t n = s.marks.size();
        const size_t max_marks = static_cast<size_t>(kConvMaxMarks);
        // Keep tip, explicitly required recovery checkpoints (bounded by POLYCNV1's kConvMaxMarks = 64
        // limit, prioritizing last_prefix and deepest required marks if > 63 exist), last_turn (if distinct),
        // and fill remaining slots up to at least 3 marks total.
        if (n <= 3 && n <= max_marks) {
            for (const Checkpoint& m : s.marks)
                if (m.state) out.push_back(&m);
            return out;
        }
        std::vector<size_t> idxs;
        auto add_pos = [&](int64_t pos) {
            if (pos <= 0 || idxs.size() >= max_marks) return;
            for (size_t k = 0; k + 1 < n; ++k) {
                if (s.marks[k].pos == pos && s.marks[k].state &&
                    std::find(idxs.begin(), idxs.end(), k) == idxs.end()) {
                    idxs.push_back(k);
                    break;
                }
            }
        };
        if (s.marks[n - 1].state) idxs.push_back(n - 1);
        if (required_marks) {
            if (s.last_prefix > 0 &&
                std::find(required_marks->begin(), required_marks->end(), s.last_prefix) != required_marks->end()) {
                add_pos(s.last_prefix);
            }
            std::vector<int64_t> sorted_req = *required_marks;
            std::sort(sorted_req.begin(), sorted_req.end(), std::greater<int64_t>());
            for (int64_t pos : sorted_req) add_pos(pos);
        }
        const size_t cap = std::min(max_marks, std::max<size_t>(3, idxs.size()));
        if (s.last_turn > 0 && idxs.size() < cap) add_pos(s.last_turn);
        if (s.last_fork > 0 && idxs.size() < cap) add_pos(s.last_fork);
        for (size_t k = n - 1; k > 0 && idxs.size() < cap; --k) {
            const size_t idx = k - 1;
            if (s.marks[idx].state && std::find(idxs.begin(), idxs.end(), idx) == idxs.end()) idxs.push_back(idx);
        }
        std::sort(idxs.begin(), idxs.end());
        for (size_t idx : idxs) out.push_back(&s.marks[idx]);
        return out;
    }

    bool spill_slot_to_disk_impl(const Slot& s, size_t skip_idx, bool sync_heap, bool nonblocking_io,
                                 std::vector<const Blob*>* charged_blobs = nullptr,
                                 const std::vector<int64_t>* required_marks = nullptr) {
        if (!o_.spill_disk_conv) return false;
        const int64_t n = len(s);
        if (n < o_.park_min || n < 1 || !at_end(s) || saved(s) != n) return false;
        for (int32_t t : s.seq)
            if (t < 0) return false;
        const auto marks = conv_marks_to_save(s, required_marks);
        if (marks.empty() || marks.size() > kConvMaxMarks || marks.back()->pos != n) return false;

        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        if (row > 0 && s.rows.empty()) return false;
        if (s.rows.size() > kConvMaxRowSegs) return false;
        int64_t covered = 0;
        uint64_t total_row_count = 0;
        for (const Rows& r : s.rows) {
            if (!r.blob || r.first != covered || r.keep <= 0 || r.count < r.keep) return false;
            if (r.blob->bytes() < (size_t) r.count * row) return false;
            covered += r.keep;
            total_row_count += (uint64_t) r.count;
        }
        if (row > 0 && covered != n) return false;

        ConvDiskPayload payload;
        payload.head = {row, state, (uint64_t) n, (uint64_t) std::min(s.prompt, n),
                        (uint64_t) marks.size(), (uint64_t) (row > 0 ? s.rows.size() : 0)};
        payload.body_bytes = sizeof(ConvSavedHeader) + (uint64_t) n * 4 +
                             (uint64_t) marks.size() * (8 + state) +
                             payload.head.row_segs * sizeof(ConvRowSegDesc) + total_row_count * row;
        payload.tokens = s.seq;

        std::vector<int64_t> mark_pos;
        mark_pos.reserve(marks.size());
        payload.marks.reserve(marks.size());
        for (const Checkpoint* m : marks) {
            if (!m || !m->state || m->state->bytes() < state) return false;
            mark_pos.push_back(m->pos);
            payload.marks.push_back({m->pos, m->state});
        }
        if (row > 0) {
            payload.row_segs.reserve(s.rows.size());
            for (const Rows& r : s.rows) {
                const size_t seg_bytes = (size_t) r.count * row;
                if (!r.blob || r.blob->bytes() < seg_bytes) return false;
                payload.row_segs.push_back({{r.first, r.count, r.keep}, r.blob, seg_bytes});
            }
        }
        std::vector<const Blob*> newly_charged;
        const size_t pinned_b = slot_exclusive_bytes(
            s, skip_idx, &payload.heap_bytes, charged_blobs, charged_blobs ? &newly_charged : nullptr);
        const std::vector<std::string> prot;
        const DiskConvSpillOutcome res =
            o_.spill_disk_conv(std::move(payload), pinned_b, sync_heap, nonblocking_io, prot);
        erase_pruned_disk_convs_locked(res.pruned_fnames);
        if (res.status == DiskConvSpillStatus::skipped) return false;
        // Only record charged_blobs when the spill actually enqueued new async pins (`enqueued_pins`);
        // dedup_saved (`ready`) and dedup_inflight (`enqueued_pins == false`) retain no new pins.
        if (charged_blobs && res.status == DiskConvSpillStatus::queued && res.enqueued_pins)
            charged_blobs->insert(charged_blobs->end(), newly_charged.begin(), newly_charged.end());
        upsert_disk_conv_locked(res.key, s.seq, std::min(s.prompt, n), std::move(mark_pos), res.path_utf8,
                                res.status == DiskConvSpillStatus::queued,
                                /*preserve_existing_marks=*/!res.enqueued_pins);
        ++disk_spills_;
        return true;
    }

    bool spill_slot_to_disk(size_t idx, bool sync_heap, bool nonblocking_io) {
        return spill_slot_to_disk_impl(slots_[idx], idx, sync_heap, nonblocking_io);
    }

    // Direct streaming fallback when park() refuses RAM admission on a discarding switch: writes existing
    // s.rows + remaining [from, end) from Engine using only a 16 MiB staging buffer.
    bool spill_current_to_disk_sync(const Slot& s, int64_t end) {
        if (!o_.spill_disk_conv_direct || end < o_.park_min || end < 1 || len(s) < end) return false;
        for (int64_t i = 0; i < end; ++i)
            if (s.seq[(size_t) i] < 0) return false;
        const auto marks = conv_marks_to_save(s);
        if (marks.empty() || marks.size() > kConvMaxMarks || marks.back()->pos != end) return false;
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        const int64_t from = saved(s);
        if (from > end) return false;

        std::vector<ConvRowSegDesc> segs;
        uint64_t total_row_count = 0;
        if (row > 0) {
            int64_t covered = 0;
            for (const Rows& r : s.rows) {
                if (!r.blob || r.first != covered || r.keep <= 0 || r.count < r.keep) return false;
                segs.push_back({r.first, r.count, r.keep});
                covered += r.keep;
                total_row_count += (uint64_t) r.count;
            }
            if (covered != from) return false;
            const int64_t per = std::max<int64_t>((int64_t) ((size_t(16) << 20) / std::max<size_t>(row, 1)), 1);
            for (int64_t f = from; f < end; f += per) {
                const int64_t m = std::min(per, end - f);
                segs.push_back({f, m, m});
                total_row_count += (uint64_t) m;
            }
        }
        if (segs.size() > kConvMaxRowSegs) return false;

        std::vector<int32_t> tokens(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) end);
        std::vector<int64_t> mark_pos;
        mark_pos.reserve(marks.size());
        for (const Checkpoint* m : marks) mark_pos.push_back(m->pos);

        const ConvSavedHeader head{row, state, (uint64_t) end, (uint64_t) std::min(s.prompt, end),
                                   (uint64_t) marks.size(), (uint64_t) segs.size()};
        const uint64_t body_bytes = sizeof(ConvSavedHeader) + (uint64_t) end * 4 +
                                    (uint64_t) marks.size() * (8 + state) +
                                    (uint64_t) segs.size() * sizeof(ConvRowSegDesc) + total_row_count * row;

        const auto stream_body = [&](const std::function<bool(const void*, size_t)>& put) -> bool {
            if (!put(&head, sizeof(head))) return false;
            if (!put(tokens.data(), tokens.size() * sizeof(int32_t))) return false;
            for (const Checkpoint* m : marks) {
                const uint8_t* ptr = m->state->data();
                if (!ptr || !put(&m->pos, sizeof(m->pos)) || !put(ptr, state)) return false;
            }
            for (const ConvRowSegDesc& d : segs)
                if (!put(&d, sizeof(d))) return false;
            if (row > 0) {
                for (const Rows& r : s.rows) {
                    const uint8_t* ptr = r.blob->data();
                    if (!ptr || !put(ptr, (size_t) r.count * row)) return false;
                }
                if (from < end) {
                    const int64_t per = std::max<int64_t>((int64_t) ((size_t(16) << 20) / std::max<size_t>(row, 1)), 1);
                    const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[(size_t) per * row]);
                    if (!buf) return false;
                    for (int64_t f = from; f < end; f += per) {
                        const int64_t m = std::min(per, end - f);
                        e_.save_rows(f, m, buf.get());
                        if (!put(buf.get(), (size_t) m * row)) return false;
                    }
                }
            }
            return true;
        };
        const std::vector<std::string> prot;
        const DiskConvSpillOutcome res = o_.spill_disk_conv_direct(head, body_bytes, tokens, stream_body, prot);
        erase_pruned_disk_convs_locked(res.pruned_fnames);
        if (res.status == DiskConvSpillStatus::skipped) return false;
        upsert_disk_conv_locked(res.key, std::move(tokens), std::min(s.prompt, end), std::move(mark_pos), res.path_utf8,
                                res.status == DiskConvSpillStatus::queued,
                                /*preserve_existing_marks=*/!res.enqueued_pins);
        ++disk_spills_;
        return true;
    }

    // Read-only flush of VRAM `cur_`: preserves existing checkpoints and captures an end-of-sequence
    // checkpoint on the fly when `e_.pos() == len(s)` (falling back to the last checkpoint otherwise).
    bool spill_current_for_flush_sync(const Slot& s) {
        if (!o_.spill_disk_conv_direct) return false;
        const int64_t n = len(s);
        const int64_t min_tok = std::max<int64_t>(o_.park_min, 1);
        if (n < min_tok) return false;
        if (at_end(s)) {
            const int64_t from = saved(s);
            if constexpr (requires(const E& e) { e.pos(); }) {
                if (from < n && e_.pos() < n) return false;
            }
            if constexpr (detail::HasPrepareSaveRows<E>::value) {
                if (from < n && e_.row_bytes() > 0 && !e_.prepare_save_rows(n)) return false;
            }
            return spill_current_to_disk_sync(s, n);
        }
        bool eng_at_n = true;
        if constexpr (requires(const E& e) { e.pos(); }) {
            eng_at_n = (e_.pos() == n);
        }
        if (!eng_at_n) {
            if (s.marks.empty()) return false;
            const int64_t end = s.marks.back().pos;
            if (end < min_tok) return false;
            const int64_t from = saved(s);
            if constexpr (requires(const E& e) { e.pos(); }) {
                if (from < end && e_.pos() < end) return false;
            }
            if constexpr (detail::HasPrepareSaveRows<E>::value) {
                if (from < end && e_.row_bytes() > 0 && !e_.prepare_save_rows(end)) return false;
            }
            return spill_current_to_disk_sync(s, end);
        }
        for (int64_t i = 0; i < n; ++i)
            if (s.seq[(size_t) i] < 0) return false;
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        const int64_t from = saved(s);
        if (from > n) return false;
        if constexpr (detail::HasPrepareSaveRows<E>::value) {
            if (from < n && row > 0 && !e_.prepare_save_rows(n)) return false;
        }
        auto marks = conv_marks_to_save(s);
        if (marks.size() >= kConvMaxMarks) {
            marks.erase(marks.begin(), marks.begin() + (std::ptrdiff_t) (marks.size() - (kConvMaxMarks - 1)));
        }
        std::vector<uint8_t> end_state(state);
        if (state > 0) e_.save_state(end_state.data());

        std::vector<ConvRowSegDesc> segs;
        uint64_t total_row_count = 0;
        if (row > 0) {
            int64_t covered = 0;
            for (const Rows& r : s.rows) {
                if (!r.blob || r.first != covered || r.keep <= 0 || r.count < r.keep) return false;
                segs.push_back({r.first, r.count, r.keep});
                covered += r.keep;
                total_row_count += (uint64_t) r.count;
            }
            if (covered != from) return false;
            const int64_t per = std::max<int64_t>((int64_t) ((size_t(16) << 20) / std::max<size_t>(row, 1)), 1);
            for (int64_t f = from; f < n; f += per) {
                const int64_t m = std::min(per, n - f);
                segs.push_back({f, m, m});
                total_row_count += (uint64_t) m;
            }
        }
        if (segs.size() > kConvMaxRowSegs) return false;

        std::vector<int32_t> tokens(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) n);
        std::vector<int64_t> mark_pos;
        mark_pos.reserve(marks.size() + 1);
        for (const Checkpoint* m : marks) mark_pos.push_back(m->pos);
        mark_pos.push_back(n);

        const uint64_t n_marks = (uint64_t) mark_pos.size();
        const ConvSavedHeader head{row, state, (uint64_t) n, (uint64_t) std::min(s.prompt, n), n_marks,
                                   (uint64_t) segs.size()};
        const uint64_t body_bytes = sizeof(ConvSavedHeader) + (uint64_t) n * 4 + n_marks * (8 + state) +
                                    (uint64_t) segs.size() * sizeof(ConvRowSegDesc) + total_row_count * row;
        const auto stream_body = [&](const std::function<bool(const void*, size_t)>& put) -> bool {
            if (!put(&head, sizeof(head))) return false;
            if (!put(tokens.data(), tokens.size() * sizeof(int32_t))) return false;
            for (const Checkpoint* m : marks) {
                const uint8_t* ptr = m->state->data();
                if (!ptr || !put(&m->pos, sizeof(m->pos)) || !put(ptr, state)) return false;
            }
            if (!put(&n, sizeof(n))) return false;
            if (state > 0 && !put(end_state.data(), state)) return false;
            for (const ConvRowSegDesc& d : segs)
                if (!put(&d, sizeof(d))) return false;
            if (row > 0) {
                for (const Rows& r : s.rows) {
                    const uint8_t* ptr = r.blob->data();
                    if (!ptr || !put(ptr, (size_t) r.count * row)) return false;
                }
                if (from < n) {
                    const int64_t per = std::max<int64_t>((int64_t) ((size_t(16) << 20) / std::max<size_t>(row, 1)), 1);
                    const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[(size_t) per * row]);
                    if (!buf) return false;
                    for (int64_t f = from; f < n; f += per) {
                        const int64_t m = std::min(per, n - f);
                        e_.save_rows(f, m, buf.get());
                        if (!put(buf.get(), (size_t) m * row)) return false;
                    }
                }
            }
            return true;
        };
        const std::vector<std::string> prot;
        const DiskConvSpillOutcome res = o_.spill_disk_conv_direct(head, body_bytes, tokens, stream_body, prot);
        erase_pruned_disk_convs_locked(res.pruned_fnames);
        if (res.status == DiskConvSpillStatus::skipped) return false;
        upsert_disk_conv_locked(res.key, std::move(tokens), std::min(s.prompt, n), std::move(mark_pos), res.path_utf8,
                                res.status == DiskConvSpillStatus::queued,
                                /*preserve_existing_marks=*/!res.enqueued_pins);
        ++disk_spills_;
        return true;
    }

    DiskConvLoad restore_disk_conv(size_t idx, int64_t need) {
        if (idx >= disk_convs_.size() || !o_.load_disk_conv) return DiskConvLoad::corrupt;
        const Clock::time_point t0 = Clock::now();
        // Bump stamp and copy metadata into locals BEFORE callback so Pass-2 park() cannot invalidate references
        // or LRU-evict this entry. Under ephemeral_guard_, park() never spills to disk and stamp updates on ok below.
        if (!ephemeral_guard_) disk_convs_[idx].stamp = clock_;
        const uint64_t entry_key = disk_convs_[idx].key;
        const std::string path = disk_convs_[idx].disk_path;
        const std::vector<int32_t> expected_seq = disk_convs_[idx].seq;
        const int64_t expected_prompt = disk_convs_[idx].prompt;
        if (path.empty() || expected_seq.empty() || need < 1 || need > (int64_t) expected_seq.size())
            return DiskConvLoad::corrupt;

        std::exception_ptr park_err;
        const DiskConvCommitFn commit = [&](const ConvSavedHeader& head, const std::vector<ConvMarkView>& marks,
                                            const std::vector<ConvRowSegView>& segs) -> DiskConvLoad {
            // Allocate marks BEFORE touching Engine or cur_ so OOM leaves cur_ untouched.
            Slot in;
            try {
                in.seq.assign(expected_seq.begin(), expected_seq.begin() + (std::ptrdiff_t) need);
            } catch (const std::bad_alloc&) {
                return DiskConvLoad::memory;
            }
            for (const ConvMarkView& mv : marks) {
                if (mv.pos > need) break;
                const BlobPtr b = blob(mv.bytes);
                if (!b) return DiskConvLoad::memory;
                if (mv.bytes > 0) std::memcpy(b->data(), mv.data, mv.bytes);
                in.marks.push_back({mv.pos, b});
            }
            if (!has_mark(in, need)) return DiskConvLoad::corrupt;

            // Pass 2: park/clear previous cur_, reset Engine, load rows + state directly from verified mapping.
            // Rethrow engine exceptions from park() directly so production load_disk_conv never triggers
            // forget_saved() on an innocent disk entry before restore_disk_conv rethrows park_err.
            try {
                if (multi_gpu_enabled()) {
                    const auto [s_idx, phys] = acquire_gpu_slot_for_new_conv(slots_.size());
                    if (phys < 0) return DiskConvLoad::memory;
                    cur_ = s_idx;
                    bind_seq(phys);
                } else if (!cur().seq.empty()) {
                    if (park(slots_.size(), nullptr, true)) {
                        const size_t old = cur_;
                        detach_gpu_from_slot(old);
                        cur_ = take(old);
                        attach_gpu_to_slot(cur_, active_seq_);
                    } else if (ephemeral_refused_) {
                        return DiskConvLoad::memory;
                    }
                }
            } catch (...) {
                park_err = std::current_exception();
                throw;
            }
            clear_slot_keep_gpu(cur_);
            e_.reset();
            try {
                for (const ConvRowSegView& rs : segs) {
                    if (rs.first >= need) break;
                    const int64_t take_n = std::min(rs.keep, need - rs.first);
                    if (take_n > 0) e_.load_rows(rs.data, rs.first, rs.count, rs.first, take_n);
                }
                e_.load_state(state_at(in, need), need);
            } catch (...) {
                clear_slot_keep_gpu(cur_);
                e_.reset();
                return DiskConvLoad::cut;
            }
            while (!in.marks.empty() && in.marks.size() > (size_t) std::max(o_.checkpoints, 1)) {
                std::vector<int64_t> pos;
                for (const Checkpoint& m : in.marks) pos.push_back(m.pos);
                in.marks.erase(in.marks.begin() + (std::ptrdiff_t) drop_of(pos));
            }
            in.prompt = std::min<int64_t>((int64_t) head.prompt, need);
            if (in.prompt <= 0) in.prompt = std::min(expected_prompt, need);
            in.stamp = clock_;
            assign_slot_keep_gpu(cur_, std::move(in));
            cur_fresh_ = true;
            return DiskConvLoad::ok;
        };

        DiskConvLoad res = DiskConvLoad::corrupt;
        try {
            res = o_.load_disk_conv(path, expected_seq, need, commit);
        } catch (...) {
            if (park_err) std::rethrow_exception(park_err);
            res = DiskConvLoad::corrupt;
        }
        if (park_err) std::rethrow_exception(park_err);
        if (res != DiskConvLoad::ok) return res;
        for (DiskConvEntry& d : disk_convs_) {
            if (d.key == entry_key) {
                d.stamp = clock_;
                break;
            }
        }
        ++disk_restores_;
        say("restored", need, t0, slots_.size(), " (from disk)");
        return DiskConvLoad::ok;
    }

    // The parked conversations and what they hold; a blob several of them share counts once.  The current one
    // counts when `with` is its slot. GPU-resident slots do not consume `park_slots`.
    Held held(size_t with) const {
        Held h;
        std::vector<const Blob*> seen;
        std::vector<uint64_t> seen_cow2;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const Slot& s = slots_[i];
            if (s.seq.empty()) continue;
            if (i != with && (i == cur_ || s.gpu_seq >= 0)) continue;
            ++h.count;
            for (const Checkpoint& m : s.marks) seen.push_back(m.state.get());
            for (const Rows& r : s.rows) seen.push_back(r.blob.get());
            if (s.kv_cow_id != 0) seen_cow2.push_back(s.kv_cow_id);
        }
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        // what a conversation shares with any pinned or auto-captured prefix is outside the parked budget
        for (const Blob* b : seen)
            if (!is_pinned_blob(b) && !is_auto_prefix_blob(b)) h.bytes += b->bytes();
        std::sort(seen_cow2.begin(), seen_cow2.end());
        seen_cow2.erase(std::unique(seen_cow2.begin(), seen_cow2.end()), seen_cow2.end());
        for (uint64_t id : seen_cow2)
            if (!is_pinned_kv_cow(id) && !is_auto_prefix_kv_cow(id)) h.bytes += cow2_bytes(id);
        return h;
    }

    // Bytes held by non-evictable slots (`cur_` and, when valid, `keep`), deduplicated and excluding
    // shared pinned / auto-prefix blobs. Used to preflight `fit()` before evicting any parked slot.
    size_t irreducible_held_bytes(size_t keep) const {
        std::vector<const Blob*> seen;
        std::vector<uint64_t> seen_cow2;
        auto collect = [&](const Slot& s) {
            if (s.seq.empty()) return;
            for (const Checkpoint& m : s.marks) seen.push_back(m.state.get());
            for (const Rows& r : s.rows) seen.push_back(r.blob.get());
            if (s.kv_cow_id != 0) seen_cow2.push_back(s.kv_cow_id);
        };
        collect(slots_[cur_]);
        if (keep < slots_.size() && keep != cur_) collect(slots_[keep]);
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        size_t bytes = 0;
        for (const Blob* b : seen)
            if (!is_pinned_blob(b) && !is_auto_prefix_blob(b)) bytes += b->bytes();
        std::sort(seen_cow2.begin(), seen_cow2.end());
        seen_cow2.erase(std::unique(seen_cow2.begin(), seen_cow2.end()), seen_cow2.end());
        for (uint64_t id : seen_cow2)
            if (!is_pinned_kv_cow(id) && !is_auto_prefix_kv_cow(id)) bytes += cow2_bytes(id);
        return bytes;
    }

    // Highest restorable token length of a slot (`marks.back().pos` when marked, else `len(s)`).
    static int64_t deepest_pos(const Slot& s) {
        if (s.marks.empty()) return len(s);
        return std::min(len(s), s.marks.back().pos);
    }

    static bool prefix_matches(const Slot& a, const Slot& b, int64_t n) {
        if (n <= 0 || n > len(a) || n > len(b)) return false;
        if (a.seq[0] != b.seq[0] || a.seq[(size_t) (n - 1)] != b.seq[(size_t) (n - 1)]) return false;
        return std::memcmp(a.seq.data(), b.seq.data(), (size_t) n * sizeof(int32_t)) == 0;
    }

    static int64_t explicit_prefix_len(const Slot& s) {
        const int64_t end = deepest_pos(s);
        const int64_t lp = (s.last_prefix > 0 && s.last_prefix <= end) ? s.last_prefix : -1;
        const int64_t kp = (s.known_prefix > 0 && s.known_prefix <= end) ? s.known_prefix : -1;
        return std::max(lp, kp);
    }

    // Longest known static/shared prefix length of `s`, consulting caller-reported `prefix_at()`,
    // explicit `pinned_` entries, and `auto_prefixes_` even when `auto_prefix_mib == 0`.
    int64_t known_shared_prefix_len(const Slot& s) const {
        const int64_t end = deepest_pos(s);
        int64_t best = explicit_prefix_len(s);
        for (const PinnedEntry& p : pinned_) {
            const int64_t pl = len(p.slot);
            if (pl > best && pl <= end && prefix_matches(p.slot, s, pl)) best = pl;
        }
        for (const PinnedEntry& p : auto_prefixes_) {
            const int64_t pl = len(p.slot);
            if (pl > best && pl <= end && prefix_matches(p.slot, s, pl)) best = pl;
        }
        return best;
    }

    // True when `pinned_` or `auto_prefixes_` holds a currently resident (RAM or live CoW) entry
    // with a live checkpoint covering `s[0..at)`. Never trusts lazy disk-only or dead CoW entries.
    bool covered_by_resident_prefix_cache(const Slot& s, int64_t at) const {
        if (at <= 0 || at > len(s)) return false;
        for (const PinnedEntry& p : pinned_) {
            if (p.disk_lazy) continue;
            if (len(p.slot) >= at && saved(p.slot) >= at && prefix_matches(p.slot, s, at) && has_mark(p.slot, at))
                return true;
        }
        for (const PinnedEntry& p : auto_prefixes_) {
            if (p.disk_lazy) continue;
            if (p.cow_id != 0) {
                if (!cow_has(p.cow_id)) continue;
            } else if (saved(p.slot) < at) {
                continue;
            }
            if (len(p.slot) >= at && prefix_matches(p.slot, s, at) && has_mark(p.slot, at)) return true;
        }
        return false;
    }

    // Deepest restorable checkpoint <= `limit` matching `target` inside resident (RAM or live CoW)
    // pinned / auto-prefix caches. Never trusts lazy disk-only, dead CoW, or unsaved host entries.
    int64_t best_resident_prefix_reach(const Slot& target, int64_t limit, int64_t n) const {
        if (limit <= 0 || target.seq.empty()) return 0;
        int64_t best = 0;
        for (const PinnedEntry& p : pinned_) {
            if (p.disk_lazy) continue;
            const int64_t shared = std::min(common(p.slot.seq, target.seq), limit);
            if (shared <= best) continue;
            const int64_t r = marked(p.slot, shared, n, /*allow_exact=*/true);
            if (r > best && saved(p.slot) >= r) best = r;
        }
        for (const PinnedEntry& p : auto_prefixes_) {
            if (p.disk_lazy) continue;
            if (p.cow_id != 0 && !cow_has(p.cow_id)) continue;
            const int64_t shared = std::min(common(p.slot.seq, target.seq), limit);
            if (shared <= best) continue;
            const int64_t r = marked(p.slot, shared, n, /*allow_exact=*/true);
            if (r > best && (p.cow_id != 0 || saved(p.slot) >= r)) best = r;
        }
        return best;
    }

    static int64_t known_turn_pos(const Slot& s) {
        const int64_t end = deepest_pos(s);
        const int64_t lt = (s.last_turn > 0 && s.last_turn <= end) ? s.last_turn : -1;
        const int64_t kt = (s.known_turn > 0 && s.known_turn <= end) ? s.known_turn : -1;
        return std::max(lt, kt);
    }

    // True when `s` holds a cancelled/incomplete prefill (either `prompt_was(n)` saw `n > len(s)`,
    // `rewind()` aborted an in-progress read, or an announced `turn_at()` was never reached by `deepest_pos(s)`).
    static bool slot_is_incomplete(const Slot& s) {
        return s.incomplete || (s.expected_turn > 0 && deepest_pos(s) < s.expected_turn);
    }

    // Aligned with DiskConversationStore::superseded_locked(), tightened to preserve RAM's
    // intermediate checkpoints (`last_turn`, `last_prefix`): `newer` strictly supersedes `old` only
    // when `old`'s deepest checkpoint is an exact prefix of `newer` AND every restorable checkpoint
    // of `old` (in `[1, old_end]`) is also present in `newer`. A checkpoint-poor duplicate (e.g. from
    // batch `adopt()` at equal depth) therefore never proactively deletes a richer `old` slot under
    // abundant RAM, while Tier 1 (`same_session_older_than`) still evicts `old` first under budget pressure.
    static bool strictly_superseded_by(const Slot& old, const Slot& newer) {
        const int64_t old_end = deepest_pos(old);
        const int64_t new_end = deepest_pos(newer);
        if (old_end <= 0 || old_end > new_end) return false;
        if (!prefix_matches(old, newer, old_end)) return false;
        if (old_end < new_end && !has_mark(newer, old_end)) return false;
        for (const Checkpoint& m : old.marks) {
            if (m.pos > 0 && m.pos <= old_end && m.state && !has_mark(newer, m.pos)) return false;
        }
        return true;
    }

    // True when `newer_seq` continues `old`'s turn starting at `old_turn` (not a divergent sibling):
    //  1) Standard >= 2-token header match (`old_turn + 2 <= old_end` and `<= new_end`, e.g.
    //     `<|im_start|> assistant`, `<|turn> model`, or `<|assistant|> \n`), independent of any later
    //     header in `newer_seq`, OR
    //  2) Unambiguous `effort_position="end"` continuation (`server.py:2548`): `old` opens at `old_turn` with
    //     a short trailing reasoning-effort system turn `[op, system, ..., op, assistant, ...]` (`<= 96` prompt
    //     tokens past `old_turn`, with a UNIQUE second `op` within 16 tokens of the original pre-batch prompt end
    //     `hdr_prompt_end`) whose reply role token matches `newer_seq[old_turn + 1]` and differs from
    //     `old.seq[old_turn + 1]`. Under `--batch` promotion (`adopt()`), `old.turn_prompt_end` preserves the exact
    //     pre-batch prompt boundary so generated tokens appended to `old.prompt` never widen or break the header check.
    static bool turn_header_matches(const Slot& old, const std::vector<int32_t>& newer_seq,
                                    int64_t old_turn, int64_t old_end, int64_t new_end) {
        if (old_turn <= 0 || old_turn + 2 > old_end || old_turn + 2 > new_end) return false;
        const auto seq_prefix_matches = [&](int64_t n) {
            if (n <= 0 || len(old) < n || (int64_t) newer_seq.size() < n) return false;
            return std::memcmp(old.seq.data(), newer_seq.data(), (size_t) n * sizeof(int32_t)) == 0;
        };
        if (seq_prefix_matches(old_turn + 2)) return true;
        const int64_t hdr_prompt_end =
            (old.turn_prompt_end > old_turn && old.turn_prompt_end <= old_end)
                ? old.turn_prompt_end
                : std::min(old_end, old.prompt);
        if (hdr_prompt_end > old_turn && hdr_prompt_end <= len(old) && seq_prefix_matches(old_turn + 1)) {
            if (hdr_prompt_end - old_turn <= 96) {
                const int32_t old_op = old.seq[(size_t) old_turn];
                int64_t second_op = -1;
                int op_count = 0;
                for (int64_t p = old_turn + 1; p < hdr_prompt_end; ++p) {
                    if (old.seq[(size_t) p] == old_op) {
                        second_op = p;
                        if (++op_count > 1) break;
                    }
                }
                if (op_count == 1 && (hdr_prompt_end - second_op) <= 16 && second_op + 1 < old_end &&
                    old.seq[(size_t) (second_op + 1)] == newer_seq[(size_t) (old_turn + 1)] &&
                    old.seq[(size_t) (second_op + 1)] != old.seq[(size_t) (old_turn + 1)]) {
                    return true;
                }
            }
        }
        return false;
    }

    // True when `old` is an older/shallower snapshot of the same conversation as `newer`, even when
    // `newer` does not carry an intermediate checkpoint right at `old`'s tip (e.g. after batch `adopt()`,
    // `park_checkpoints` compaction, or a thinking-stripped continuation past `old`'s turn boundary).
    bool same_session_older_than(const Slot& old, const Slot& newer) const {
        const int64_t old_end = deepest_pos(old);
        const int64_t new_end = deepest_pos(newer);
        if (old_end <= 0 || new_end <= 0) return false;
        // Never treat a completed predecessor as superseded by an incomplete/cancelled prefill
        // unless the incomplete snapshot strictly supersedes every checkpoint of `old`.
        if (slot_is_incomplete(newer) && !strictly_superseded_by(old, newer)) return false;
        const int64_t pfx_floor = std::max({int64_t{0}, known_shared_prefix_len(old), known_shared_prefix_len(newer)});
        const int64_t old_turn = known_turn_pos(old);
        if (old_end <= new_end && prefix_matches(old, newer, old_end)) {
            if (old_end < new_end && !strictly_superseded_by(old, newer)) {
                // Never treat a bare static-prefix slot (no tokens past `pfx_floor`) as an obsolete turn
                // of `newer` unless `newer` or a resident prefix-cache entry already covers `old_end`.
                if (old_end <= pfx_floor && !covered_by_resident_prefix_cache(old, old_end)) {
                    return false;
                }
                // Never treat an ambiguous 0/1-token truncated turn header (`old_end <= old_turn + 1`,
                // e.g. `[<|im_start|>]` with no role token saved yet) as superseded by a longer slot
                // lacking its checkpoint (e.g. sibling B sharing `<|im_start|>` with a different role).
                if (old_turn > 0 && old_end <= old_turn + 1) {
                    return false;
                }
            }
            return true;
        }
        // Never treat a strictly deeper exact extension `old` as older than its own shorter prefix `newer`.
        if (new_end < old_end && prefix_matches(newer, old, new_end)) return false;
        // Thinking-stripped continuation: `old_turn` must lie strictly past any known static prefix
        // of EITHER slot (including pinned/auto prefixes), both slots must match through the turn
        // header at `old_turn`, and `newer` must advance to a strictly later completed turn (`new_turn > old_turn`).
        // Always require matching at least 2 tokens at `old_turn` (`std::min(old_end, old_turn + 2)`,
        // e.g. `<|im_start|> assistant`, `<|turn> model`, or `<|assistant|> \n`), completely independent
        // of `newer`'s own turn header at `new_turn`, so concurrent siblings sharing a role-neutral opener
        // (`<|im_start|> assistant` vs `<|im_start|> user`) or using role-specific openers (`<|assistant|>`
        // vs `<|user|>`) NEVER collide even when `newer` has a trailing reasoning-effort system turn
        // (`server.py:2541`) or a truncated header.
        const int64_t new_turn = known_turn_pos(newer);
        const bool both_explicit_pfx =
            (old.explicit_prefix_reported && newer.explicit_prefix_reported &&
             explicit_prefix_len(old) > 0 && explicit_prefix_len(newer) > 0);
        const bool turn_safe =
            (old_turn > pfx_floor) &&
            (both_explicit_pfx || (old_turn > 0 && ((old_end - old_turn) <= 64 || old.adopted_tail)));
        if (turn_safe && new_turn > old_turn && turn_header_matches(old, newer.seq, old_turn, old_end, new_end)) {
            return true;
        }
        return false;
    }

    // Asymmetric order between slots: `cur_` always wins on equal depth; between two parked slots of
    // equal depth the newer stamp (or higher index on equal stamp) supersedes the older one.
    bool equal_depth_older(size_t old_idx, size_t new_idx) const {
        if (old_idx == cur_) return false;
        if (new_idx == cur_) return true;
        if (slots_[old_idx].stamp != slots_[new_idx].stamp) return slots_[old_idx].stamp < slots_[new_idx].stamp;
        return old_idx < new_idx;
    }

    bool slot_strictly_superseded_by(size_t old_idx, size_t new_idx) const {
        if (old_idx == new_idx) return false;
        if (!strictly_superseded_by(slots_[old_idx], slots_[new_idx])) return false;
        if (deepest_pos(slots_[old_idx]) == deepest_pos(slots_[new_idx])) return equal_depth_older(old_idx, new_idx);
        return true;
    }

    bool slot_same_session_older_than(size_t old_idx, size_t new_idx) const {
        if (old_idx == new_idx) return false;
        const Slot& old = slots_[old_idx];
        const Slot& newer = slots_[new_idx];
        if (!same_session_older_than(old, newer)) return false;
        const int64_t old_end = deepest_pos(old);
        if (old_end == deepest_pos(newer) && prefix_matches(old, newer, old_end))
            return equal_depth_older(old_idx, new_idx);
        return true;
    }

    // Computes which parked slots `drop_superseded_by_cur(keep)` can immediately release after `cur_`
    // commits in RAM without losing unique recovery checkpoints and without letting repeated
    // checkpoint-poor adoptions accumulate unbounded snapshots:
    //   - always drops slots strictly superseded by `cur_`;
    //   - for `slot_same_session_older_than(i, cur_)`, protects:
    //       1) equal-depth exact duplicates where `old` carries extra checkpoints (`conv-cache-6`);
    //       2) at most ONE deepest recovery fallback when `cur_` was adopted past its `known_turn`
    //          without a checkpoint there (dominated shallower predecessors still drop immediately);
    //       3) at most ONE newest carrier per uncovered `last_prefix` not covered by `cur_`,
    //          resident prefix caches, or another surviving slot.
    std::vector<uint8_t> compute_eager_drop_mask(size_t keep) const {
        std::vector<uint8_t> drop(slots_.size(), 0);
        if (slots_[cur_].seq.empty()) return drop;
        const Slot& newer = slots_[cur_];
        const int64_t new_end = deepest_pos(newer);

        // Pass A: tentatively mark all droppable slots (strictly superseded or same-session older
        // excluding equal-depth exact duplicates), before evaluating recovery needs against the
        // ACTUAL final survivor set.
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == cur_ || i == keep || slots_[i].gpu_seq >= 0 || slots_[i].seq.empty()) continue;
            if (slot_strictly_superseded_by(i, cur_)) {
                drop[i] = 1;
                continue;
            }
            if (!slot_same_session_older_than(i, cur_)) continue;
            const Slot& old = slots_[i];
            const int64_t old_end = deepest_pos(old);
            if (old_end == new_end && prefix_matches(old, newer, old_end)) continue;
            drop[i] = 1;
        }

        // Pass B1: rescue at most ONE deepest turn fallback for EVERY true survivor (from Pass A's
        // non-dropped set `init_drop`: `cur_`, `keep`, and unsuperseded concurrent siblings like A3,
        // never transitively chaining fallbacks for superseded predecessors rescued solely as fallbacks).
        const std::vector<uint8_t> init_drop = drop;
        for (size_t s_idx = 0; s_idx < slots_.size(); ++s_idx) {
            if (init_drop[s_idx] || slots_[s_idx].batch_locked || slots_[s_idx].seq.empty()) continue;
            const Slot& s = slots_[s_idx];
            const int64_t s_end = deepest_pos(s);
            const int64_t s_turn = known_turn_pos(s);
            if (s_turn <= 0 || s_turn >= s_end || has_mark(s, s_turn)) continue;

            int64_t best_surviving = std::max(marked(s, s_turn, s_end, /*allow_exact=*/true),
                                              best_resident_prefix_reach(s, s_turn, s_end));
            for (size_t j = 0; j < slots_.size(); ++j) {
                if (j == s_idx || drop[j] || slots_[j].batch_locked || slots_[j].seq.empty()) continue;
                const int64_t shared = std::min(common(slots_[j].seq, s.seq), s_turn);
                best_surviving = std::max(best_surviving, marked(slots_[j], shared, s_end, /*allow_exact=*/true));
            }

            size_t best_rescue = slots_.size();
            int64_t best_rescue_reach = best_surviving;
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (!drop[i] || slots_[i].seq.empty()) continue;
                const int64_t shared = std::min(common(slots_[i].seq, s.seq), s_turn);
                const int64_t reach = marked(slots_[i], shared, s_end, /*allow_exact=*/true);
                if (reach > best_rescue_reach) {
                    best_rescue_reach = reach;
                    best_rescue = i;
                } else if (reach == best_rescue_reach && best_rescue != slots_.size()) {
                    const Slot& si = slots_[i];
                    const Slot& sb = slots_[best_rescue];
                    if (si.marks.size() > sb.marks.size() ||
                        (si.marks.size() == sb.marks.size() && si.stamp > sb.stamp)) {
                        best_rescue = i;
                    }
                }
            }
            if (best_rescue != slots_.size()) drop[best_rescue] = 0;
        }

        // Pass B2: newest-first rescue against the FINAL survivor set (`drop[j] == 0`), guaranteeing no
        // slot carrying `last_prefix` is dropped unless its `last_prefix` remains covered by a resident
        // prefix cache or an actually surviving slot (never a candidate that Pass A also marked to drop).
        std::vector<size_t> dropped_order;
        dropped_order.reserve(slots_.size());
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (drop[i] && slots_[i].last_prefix > 0 && has_mark(slots_[i], slots_[i].last_prefix))
                dropped_order.push_back(i);
        }
        std::sort(dropped_order.begin(), dropped_order.end(), [&](size_t a, size_t b) {
            if (slots_[a].stamp != slots_[b].stamp) return slots_[a].stamp > slots_[b].stamp;
            return a > b;
        });
        for (size_t i : dropped_order) {
            const Slot& old = slots_[i];
            const int64_t pfx = old.last_prefix;
            bool covered = covered_by_resident_prefix_cache(old, pfx);
            for (size_t j = 0; !covered && j < slots_.size(); ++j) {
                if (drop[j] || slots_[j].batch_locked || slots_[j].seq.empty()) continue;
                if (pfx <= deepest_pos(slots_[j]) && prefix_matches(old, slots_[j], pfx) && has_mark(slots_[j], pfx))
                    covered = true;
            }
            if (!covered) drop[i] = 0;
        }
        return drop;
    }

    // True when a staged victim `old` (evicted by `fit()` at `tier`) is truly redundant against the
    // currently surviving RAM slots + resident prefix caches and can therefore skip SSD spilling
    // without losing a unique recovery checkpoint for ANY surviving slot.
    // When returning false for a non-Tier-4 victim, records the specific recovery checkpoint positions
    // justifying the spill into `required_marks` so disk serialization never drops them.
    bool victim_is_redundant(const Slot& old, int tier, std::vector<int64_t>* required_marks = nullptr) const {
        if (required_marks) required_marks->clear();
        if (tier >= 4) return false;
        const int64_t old_end = deepest_pos(old);
        if (old_end <= 0) return true;
        // 1) Any surviving slot that strictly supersedes `old` preserves every checkpoint of `old`.
        for (size_t j = 0; j < slots_.size(); ++j) {
            if (slots_[j].seq.empty()) continue;
            if (strictly_superseded_by(old, slots_[j])) return true;
        }
        auto add_req = [&](int64_t pos) {
            if (!required_marks || pos <= 0 || pos >= old_end || !has_mark(old, pos)) return;
            if (std::find(required_marks->begin(), required_marks->end(), pos) == required_marks->end())
                required_marks->push_back(pos);
        };
        bool needs_spill = false;
        // 2) Any `last_prefix` checkpoint on `old` must remain covered by resident prefix caches or a survivor.
        if (old.last_prefix > 0 && has_mark(old, old.last_prefix)) {
            bool covered = covered_by_resident_prefix_cache(old, old.last_prefix);
            for (size_t j = 0; !covered && j < slots_.size(); ++j) {
                if (slots_[j].seq.empty()) continue;
                if (old.last_prefix <= deepest_pos(slots_[j]) &&
                    prefix_matches(old, slots_[j], old.last_prefix) && has_mark(slots_[j], old.last_prefix)) {
                    covered = true;
                }
            }
            if (!covered) {
                needs_spill = true;
                add_req(old.last_prefix);
            }
        }
        // 3) Require at least one surviving superseding slot (not equal-depth) AND verify NO surviving
        //    slot relies on `old` as an equal-depth richer duplicate or missing-`known_turn` fallback.
        bool has_superseder = false;
        for (size_t j = 0; j < slots_.size(); ++j) {
            if (slots_[j].seq.empty()) continue;
            const Slot& s = slots_[j];
            const int64_t s_end = deepest_pos(s);
            if (old_end == s_end && prefix_matches(old, s, old_end)) {
                needs_spill = true;
                for (const Checkpoint& m : old.marks) {
                    if (m.pos > 0 && m.pos < old_end && m.state && !has_mark(s, m.pos)) add_req(m.pos);
                }
                continue;
            }
            if (same_session_older_than(old, s)) has_superseder = true;
            const int64_t s_turn = known_turn_pos(s);
            if (s_turn > 0 && s_turn < s_end && !has_mark(s, s_turn)) {
                int64_t best_surviving = std::max(marked(s, s_turn, s_end, /*allow_exact=*/true),
                                                  best_resident_prefix_reach(s, s_turn, s_end));
                for (size_t k = 0; k < slots_.size(); ++k) {
                    if (k == j || slots_[k].seq.empty()) continue;
                    const int64_t shared = std::min(common(slots_[k].seq, s.seq), s_turn);
                    best_surviving = std::max(best_surviving, marked(slots_[k], shared, s_end, /*allow_exact=*/true));
                }
                const int64_t shared_old = std::min(common(old.seq, s.seq), s_turn);
                const int64_t old_reach = marked(old, shared_old, s_end, /*allow_exact=*/true);
                if (old_reach > best_surviving) {
                    needs_spill = true;
                    add_req(old_reach);
                }
            }
        }
        return !needs_spill && has_superseder;
    }

    // True when `b` is shared with pinned/auto prefix caches or any surviving (non-droppable) slot.
    bool blob_shared_with_kept(const Blob* b, size_t keep, const std::vector<uint8_t>& will_drop) const {
        if (is_shared_prefix_blob(b)) return true;
        for (size_t j = 0; j < slots_.size(); ++j) {
            if (j == cur_ || slots_[j].seq.empty()) continue;
            if (j != keep && j < will_drop.size() && will_drop[j]) continue;
            for (const Rows& r : slots_[j].rows)
                if (r.blob.get() == b) return true;
        }
        return false;
    }

    // When `base_rows` ends with unshared partially-retained `branch()` segments accumulating >= 64
    // dead tail rows, or (when `compact_fragments` is true and the park is strictly growing) >= 4
    // unshared contiguous tail fragments in a disjoint base-4 geometric size band within the rewrite
    // cap, returns the compacted prefix to re-save cleanly from the live engine.
    bool build_compacted_rows(const std::vector<Rows>& base_rows, size_t keep, std::vector<Rows>& out,
                              int64_t end = INT64_MAX, bool compact_fragments = false,
                              int64_t max_frag_seg = 16384, int64_t expected_origin = 0) const {
        if (e_.row_bytes() == 0 || base_rows.empty()) return false;
        static constexpr size_t kFragMinCount = 4;
        static constexpr int64_t kFragMaxRewrite = 49152;
        static constexpr size_t kNumFragBands = 6;
        static constexpr int64_t kBandHi[kNumFragBands] = {16, 64, 256, 1024, 4096, 16384};
        const int64_t base_end = base_rows.back().first + base_rows.back().keep;
        const int64_t new_rows = (end < INT64_MAX && end > base_end) ? (end - base_end) : 0;
        const bool frag_ok = compact_fragments && max_frag_seg > 0 && base_end < end && new_rows < kFragMaxRewrite;

        const std::vector<uint8_t> will_drop = compute_eager_drop_mask(keep);
        const std::vector<uint8_t> no_drop;
        size_t dead_idx = base_rows.size();
        int64_t dead_rows = 0;
        bool band_open[kNumFragBands]{};
        size_t band_cnt[kNumFragBands]{};
        size_t band_idx[kNumFragBands]{};
        int64_t band_rows[kNumFragBands]{};
        bool any_band_open = false;
        for (size_t b = 0; b < kNumFragBands; ++b) {
            const int64_t lo = (b == 0) ? 1 : kBandHi[b - 1];
            band_open[b] = frag_ok && lo < max_frag_seg;
            band_idx[b] = base_rows.size();
            any_band_open = any_band_open || band_open[b];
        }

        for (size_t k = base_rows.size(); k > 0; --k) {
            const Rows& r = base_rows[k - 1];
            if (blob_shared_with_kept(r.blob.get(), keep, will_drop)) break;
            if (r.keep < r.count) {
                dead_rows += (r.count - r.keep);
                dead_idx = k - 1;
            }
            if (any_band_open) {
                const bool contiguous = (k == base_rows.size()) || (r.first + r.keep == base_rows[k].first);
                const bool origin_ok = (k > 1) || (r.first == expected_origin);
                if (!contiguous || !origin_ok || r.keep <= 0 || r.first + r.keep > end ||
                    blob_shared_with_kept(r.blob.get(), keep, no_drop)) {
                    for (size_t b = 0; b < kNumFragBands; ++b) band_open[b] = false;
                    any_band_open = false;
                    continue;
                }
                any_band_open = false;
                for (size_t b = 0; b < kNumFragBands; ++b) {
                    if (!band_open[b]) continue;
                    const int64_t lo = (b == 0) ? 1 : kBandHi[b - 1];
                    const int64_t hi = std::min<int64_t>(kBandHi[b], max_frag_seg);
                    if (r.keep < hi && band_rows[b] + r.keep + new_rows <= kFragMaxRewrite) {
                        band_rows[b] += r.keep;
                        if (r.keep >= lo) {
                            ++band_cnt[b];
                            band_idx[b] = k - 1;
                        }
                        any_band_open = true;
                    } else {
                        band_open[b] = false;
                    }
                }
            }
        }

        size_t compact_idx = base_rows.size();
        if (dead_rows >= 64 && dead_idx < compact_idx) compact_idx = dead_idx;
        if (compact_fragments) {
            for (size_t b = 0; b < kNumFragBands; ++b) {
                if (band_cnt[b] >= kFragMinCount && band_idx[b] < compact_idx) compact_idx = band_idx[b];
            }
        }
        if (compact_idx >= base_rows.size()) return false;
        out.assign(base_rows.begin(), base_rows.begin() + (std::ptrdiff_t) compact_idx);
        return true;
    }

    struct EvictionVictim {
        size_t index = 0;
        int tier = 5;   // 0..3: superseded by cur_ or another slot; 4: cross-session global LRU; 5: none
    };

    struct StagedEviction {
        size_t index = 0;
        int tier = 5;
        Slot slot;
    };

    struct EvictionRollbackGuard {
        std::vector<Slot>& slots;
        std::vector<StagedEviction>& staged;
        bool done = false;
        EvictionRollbackGuard(std::vector<Slot>& sl, std::vector<StagedEviction>& st)
            : slots(sl), staged(st) {}
        EvictionRollbackGuard(const EvictionRollbackGuard&) = delete;
        EvictionRollbackGuard& operator=(const EvictionRollbackGuard&) = delete;
        void restore() {
            if (done) return;
            done = true;
            for (auto it = staged.rbegin(); it != staged.rend(); ++it) {
                slots[it->index] = std::move(it->slot);
                it->slot.kv_cow_id = 0;
                it->slot.kv_cow_len = 0;
            }
            staged.clear();
        }
        void commit() { done = true; }
        ~EvictionRollbackGuard() { restore(); }
    };

    struct MarksRollbackGuard {
        Slot& slot;
        std::vector<Checkpoint> saved;
        bool active = false;
        explicit MarksRollbackGuard(Slot& s) : slot(s) {}
        MarksRollbackGuard(const MarksRollbackGuard&) = delete;
        MarksRollbackGuard& operator=(const MarksRollbackGuard&) = delete;
        void arm(std::vector<Checkpoint> orig) {
            saved = std::move(orig);
            active = true;
        }
        void restore() {
            if (!active) return;
            slot.marks = std::move(saved);
            active = false;
        }
        std::vector<Checkpoint> release_saved() {
            active = false;
            return std::move(saved);
        }
        ~MarksRollbackGuard() { restore(); }
    };

    struct RowsRollbackGuard {
        Slot& slot;
        std::vector<Rows> saved;
        bool active = false;
        explicit RowsRollbackGuard(Slot& s) : slot(s) {}
        RowsRollbackGuard(const RowsRollbackGuard&) = delete;
        RowsRollbackGuard& operator=(const RowsRollbackGuard&) = delete;
        void arm(std::vector<Rows> orig) {
            saved = std::move(orig);
            active = true;
        }
        void restore() {
            if (!active) return;
            slot.rows = std::move(saved);
            active = false;
        }
        void commit() {
            active = false;
            saved.clear();
        }
        ~RowsRollbackGuard() { restore(); }
    };

    // Chooses which parked slot (never `cur_` and never `keep`) to evict next:
    //   0) strictly superseded by `cur_` (exact DiskConversationStore::superseded_locked() semantics)
    //   1) older snapshot of the same conversation as `cur_` (exact prefix or post-last_turn continuation)
    //   2) strictly superseded by another live/parked slot
    //   3) older snapshot of the same conversation as another live/parked slot
    //   4) global LRU (oldest `stamp`)
    // Ties within a tier break by oldest `stamp`.
    EvictionVictim pick_eviction_victim(size_t keep, bool heap_only = false) const {
        size_t best = slots_.size();
        int best_tier = 5;
        const bool cur_live = !slots_[cur_].seq.empty();
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == cur_ || i == keep || i == loading_slot_ || slots_[i].gpu_seq >= 0 || slots_[i].seq.empty()) continue;
            if (heap_only && !slot_has_heap(slots_[i])) continue;
            int tier = 4;
            if (cur_live && slot_strictly_superseded_by(i, cur_)) {
                tier = 0;
            } else if (cur_live && slot_same_session_older_than(i, cur_)) {
                tier = 1;
            } else if (best_tier > 2 || (best_tier == 2 && slots_[i].stamp < slots_[best].stamp)) {
                const bool want_t3 = best_tier > 3 || (best_tier == 3 && slots_[i].stamp < slots_[best].stamp);
                for (size_t j = 0; j < slots_.size(); ++j) {
                    if (j == i || j == cur_ || slots_[j].batch_locked || slots_[j].seq.empty()) continue;
                    if (slot_strictly_superseded_by(i, j)) {
                        tier = 2;
                        break;
                    }
                    if (want_t3 && tier > 3 && slot_same_session_older_than(i, j)) tier = 3;
                }
            }
            if (tier < best_tier || (tier == best_tier && slots_[i].stamp < slots_[best].stamp)) {
                best = i;
                best_tier = tier;
            }
        }
        return {best, best_tier};
    }

    // Finalizes victims staged by `fit()` AFTER `cur_` has safely committed in RAM:
    // Pass 1 drops redundant victims in-place with zero allocations; Pass 2 performs best-effort
    // SSD spill per remaining victim with shared-blob deduplication and exception isolation so
    // post-commit finalization is completely noexcept.
    void commit_staged_evictions(std::vector<StagedEviction>& staged) noexcept {
        for (StagedEviction& ev : staged) {
            if (victim_is_redundant(ev.slot, ev.tier)) {
                clear_slot(ev.slot);
                ++evictions_;
            }
        }

        std::vector<const Blob*> charged_blobs;
        for (StagedEviction& ev : staged) {
            if (ev.slot.seq.empty()) continue;
            if (!ephemeral_guard_) {
                try {
                    std::vector<int64_t> req_marks;
                    (void) victim_is_redundant(ev.slot, ev.tier, &req_marks);
                    const std::vector<int64_t>* req_ptr = req_marks.empty() ? nullptr : &req_marks;
#if STRATA_POLY_HAVE_DISK_STORE
                    if (disk_ && disk_->enabled()) {
                        spill_slot_to_disk_async(ev.slot, ev.index, req_ptr);
                    } else
#endif
                    if (o_.spill_disk_conv) {
                        (void) spill_slot_to_disk_impl(ev.slot, slots_.size(), /*sync_heap=*/false,
                                                       /*nonblocking_io=*/false, &charged_blobs, req_ptr);
                    }
                } catch (...) {
                    // Best-effort secondary disk tier: keep finalizing remaining victims and preserve cur_.
                }
            }
            clear_slot(ev.slot);
            ++evictions_;
        }
        staged.clear();
    }

    // Applies a pre-computed eager-drop mask without allocating (noexcept commit step).
    void apply_eager_drop_mask(const std::vector<uint8_t>& drop) noexcept {
        for (size_t i = 0; i < slots_.size() && i < drop.size(); ++i) {
            if (drop[i]) clear_slot(slots_[i]);
        }
    }

    // Makes the parked conversations, the current one among them and `extra` bytes more, fit the budget and the
    // slots.  Superseded / same-session older snapshots go first (aligned with DiskConversationStore::superseded_locked()),
    // and only when still over budget does global LRU evict other conversations.  Slot `keep` stays; it is the one
    // about to take the engine, if any, so it frees a slot.
    // Victims are moved into `staged` and NOT spilled/destroyed until the caller commits after row capture,
    // so allocation or save_rows() failure rolls back every staged fallback losslessly.
    // False: it does not fit, or the host cannot spare the bytes.
    bool fit(size_t extra, size_t keep, std::vector<StagedEviction>& staged) {
        const size_t budget = (size_t) o_.park_mib << 20;
        if (o_.park_slots < 1) return false;
        // Preflight BEFORE staging any parked slot (especially same-session fallbacks):
        // 1) Host RAM admission must accept `extra` (matches pin_auto_prefix / restore_auto_prefix and
        //    preserves fallback snapshots under size-dependent admission or delayed OS reclamation).
        if (extra > 0 && o_.admit && !o_.admit(extra)) return false;
        // 2) Even evicting every evictable slot cannot make irreducible bytes (cur_ + live keep) + extra fit.
        if (irreducible_held_bytes(keep) + extra > budget) return false;
        if (staged.capacity() < slots_.size()) staged.reserve(slots_.size());
        for (;;) {
            const Held h = held(cur_);
            const size_t leaving =
                keep < slots_.size() && keep != cur_ && slots_[keep].gpu_seq < 0 && !slots_[keep].seq.empty() ? 1 : 0;
            if (h.bytes + extra <= budget && h.count - leaving <= (size_t) o_.park_slots) break;
            const EvictionVictim out = pick_eviction_victim(keep);
            if (out.index == slots_.size()) return false;
            if (ephemeral_guard_ && len(slots_[out.index]) >= kProtectedLongTokens) {
                ephemeral_refused_ = true;
                return false;
            }
            staged.push_back({out.index, out.tier, std::move(slots_[out.index])});
            slots_[out.index].kv_cow_id = 0;
            slots_[out.index].kv_cow_len = 0;
            slots_[out.index] = Slot{};
        }
        return true;
    }

    // True when cur() is already wholly covered by an in-RAM explicit pinned prefix with a restorable checkpoint
    // at `len(cur())` (so parking it would only waste a slot).
    bool cur_exact_pinned_locked() const {
        const Slot& s = cur();
        const int64_t n = len(s);
        if (n < 1) return false;
        for (const PinnedEntry& p : pinned_) {
            if (p.disk_lazy) continue;
            if (len(p.slot) >= n && has_mark(p.slot, n) &&
                std::equal(s.seq.begin(), s.seq.end(), p.slot.seq.begin())) {
                return true;
            }
        }
        return false;
    }

    // Copies the rows the current conversation still has only in the engine, up to its last checkpoint; what it
    // read after that cannot be come back to and is dropped.  False: it cannot be kept in RAM (it may still have
    // overflowed asynchronously to the disk tier when enabled).
    bool park(size_t keep, std::vector<Checkpoint>* pre_trim_marks = nullptr, bool allow_disk_fallback = false,
              int64_t min_keep = 0) {
        drain_pending_kv_cow_releases_locked();
        Slot& s = cur();
        if (s.ephemeral || cur_exact_pinned_locked()) return false;
#if STRATA_POLY_HAVE_DISK_STORE
        if (disk_ && disk_->enabled()) return park_with_disk(keep, pre_trim_marks, allow_disk_fallback, min_keep);
#endif
        const bool full_live = allow_disk_fallback;
        if (ephemeral_guard_) allow_disk_fallback = false;
        if (o_.park_mib < 1 || o_.park_slots < 1) {
            if (ephemeral_guard_ && len(s) >= kProtectedLongTokens) ephemeral_refused_ = true;
            return false;
        }
        MarksRollbackGuard marks_guard{s};
        if (full_live && stateless_kv() && len(s) >= o_.park_min &&
            (s.marks.empty() || s.marks.back().pos < len(s))) {
            std::vector<Checkpoint> orig_marks = s.marks;
            ensure_stateless_mark(s, len(s));
            if (has_mark(s, len(s))) marks_guard.arm(std::move(orig_marks));
        }
        if (s.marks.empty() || s.marks.back().pos < o_.park_min || s.marks.back().pos < min_keep) {
            marks_guard.restore();
            if (ephemeral_guard_ && len(s) >= kProtectedLongTokens) ephemeral_refused_ = true;
            return false;
        }
        const Clock::time_point t0 = Clock::now();
        const int64_t end = s.marks.back().pos;
        const size_t row = e_.row_bytes();
        const bool chunked =
            o_.prefix_zero_copy && o_.auto_prefix_mib > 0 && o_.auto_prefix_piece_bytes > 0 && row > 0;
        const int64_t per = chunked ? std::max<int64_t>((int64_t) (o_.auto_prefix_piece_bytes / row), 1) : 0;
        int64_t tail_split = -1;
        if (chunked) {
            const int64_t last_per_start = (end / per) * per;
            for (const Checkpoint& m : s.marks) {
                if (m.pos > last_per_start && m.pos < end) tail_split = m.pos;
            }
        }
        if (o_.park_checkpoints >= 2 && s.marks.size() > 1) {
            std::vector<Checkpoint> orig_marks = s.marks;
            trim_marks_for_park(s);
            if (s.marks.size() != orig_marks.size() && !marks_guard.active) marks_guard.arm(std::move(orig_marks));
        }

        bool prep_failed = false;
        auto try_ram_park = [&](std::vector<Rows> base_rows) -> bool {
            const int64_t from = base_rows.empty()
                ? (s.kv_cow_id != 0 && cow2_has(s.kv_cow_id) ? s.kv_cow_len : 0)
                : base_rows.back().first + base_rows.back().keep;
            if (!full_live && from < end) return false;
            RowsRollbackGuard rows_guard{s};
            rows_guard.arm(std::move(s.rows));
            s.rows = std::move(base_rows);
            const size_t bytes = from < end ? (size_t) (end - from) * row : 0;
            std::vector<StagedEviction> staged;
            EvictionRollbackGuard evict_guard{slots_, staged};
            if (from < end) {
                if (!fit(bytes, keep, staged)) {
                    evict_guard.restore();
                    rows_guard.restore();
                    return false;
                }
                if (chunked) {
                    std::vector<Rows> added;
                    int64_t pos = from;
                    while (pos < end) {
                        int64_t next_bound = (pos / per + 1) * per;
                        if (tail_split > pos && tail_split < next_bound) next_bound = tail_split;
                        const int64_t chunk = std::min(end - pos, next_bound - pos);
                        const BlobPtr b = blob((size_t) chunk * row);
                        if (!b) {
                            evict_guard.restore();
                            rows_guard.restore();
                            return false;
                        }
                        added.push_back({b, pos, chunk, chunk});
                        pos += chunk;
                    }
                    if constexpr (detail::HasPrepareSaveRows<E>::value) {
                        if (!e_.prepare_save_rows(end)) {
                            prep_failed = true;
                            evict_guard.restore();
                            rows_guard.restore();
                            return false;
                        }
                    }
                    s.rows.reserve(s.rows.size() + added.size());
                    for (Rows& r : added) e_.save_rows(r.first, r.count, r.blob->data());
                    for (Rows& r : added) s.rows.push_back(std::move(r));
                } else {
                    const BlobPtr b = blob(bytes);
                    if (!b) {
                        evict_guard.restore();
                        rows_guard.restore();
                        return false;
                    }
                    if constexpr (detail::HasPrepareSaveRows<E>::value) {
                        if (!e_.prepare_save_rows(end)) {
                            prep_failed = true;
                            evict_guard.restore();
                            rows_guard.restore();
                            return false;
                        }
                    }
                    e_.save_rows(from, end - from, b->data());
                    s.rows.push_back({b, from, end - from, end - from});
                }
            }
            if (!fit(0, keep, staged)) {
                evict_guard.restore();
                rows_guard.restore();
                return false;
            }
            // Compute drop mask BEFORE committing guards so no throwing allocation runs after commit().
            const std::vector<uint8_t> drop_mask =
                ephemeral_guard_ ? std::vector<uint8_t>{} : compute_eager_drop_mask(keep);
            cut(s, end);
            rows_guard.commit();
            evict_guard.commit();
            apply_eager_drop_mask(drop_mask);
            commit_staged_evictions(staged);
            return true;
        };

        const int64_t rows_origin = (s.kv_cow_id != 0 && cow2_has(s.kv_cow_id)) ? s.kv_cow_len : 0;
        const int64_t uncompacted_from = s.rows.empty() ? rows_origin : s.rows.back().first + s.rows.back().keep;
        bool ok = false;
        if (allow_disk_fallback) {
            std::vector<Rows> compacted;
            if (build_compacted_rows(s.rows, keep, compacted, end,
                                     /*compact_fragments=*/!ephemeral_guard_ && !chunked,
                                     /*max_frag_seg=*/16384, rows_origin))
                ok = try_ram_park(std::move(compacted));
        }
        if (!ok && (!prep_failed || uncompacted_from >= end)) ok = try_ram_park(s.rows);
        if (!ok) {
            marks_guard.restore();
            if (ephemeral_guard_) {
                ephemeral_refused_ = true;
                return false;
            }
            const int64_t fallback_end = s.marks.empty() ? 0 : s.marks.back().pos;
            if (!prep_failed && allow_disk_fallback && o_.spill_disk_conv_direct && fallback_end >= o_.park_min) {
                bool disk_prep_ok = true;
                if constexpr (detail::HasPrepareSaveRows<E>::value) {
                    if (saved(s) < fallback_end && e_.row_bytes() > 0 && !e_.prepare_save_rows(fallback_end))
                        disk_prep_ok = false;
                }
                if (disk_prep_ok) (void) spill_current_to_disk_sync(s, fallback_end);
            }
            say("skipped", end, t0, slots_.size());
            return false;
        }
        std::vector<Checkpoint> pre_marks = marks_guard.release_saved();
        if (pre_trim_marks && !pre_marks.empty()) *pre_trim_marks = std::move(pre_marks);
        try {
            say("parked", end, t0, cur_);
        } catch (...) {
        }
        return true;
    }

    // An empty slot other than `keep` that does not own a physical GPU sequence.
    size_t take(size_t keep) {
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == keep) continue;
            if (slots_[i].seq.empty() && slots_[i].gpu_seq < 0) return i;
        }
        size_t out = pick_eviction_victim(keep).index;
        if (out == slots_.size()) {
            for (size_t i = 0; i < slots_.size(); ++i)
                if (i != keep && slots_[i].gpu_seq < 0 &&
                    (out == slots_.size() || slots_[i].stamp < slots_[out].stamp))
                    out = i;
        }
        clear_slot(slots_[out]);   // park() left one empty, so this is not reached
        ++evictions_;
        return out;
    }

    static bool rows_cover_from_zero(const Slot& s, int64_t end) {
        if (s.kv_cow_id != 0) return false;
        int64_t covered = 0;
        for (const Rows& r : s.rows) {
            if (covered >= end) break;
            if (!r.blob || r.keep <= 0 || r.first != covered) return false;
            covered += std::min(r.keep, end - covered);
        }
        return covered >= end;
    }

    void bind_seq(int s) {
        if constexpr (detail::HasMultiSeqApi<E>::value) {
            if (s >= 0 && s < max_gpu_seqs_) e_.bind(s);
        }
        active_seq_ = s;
    }

    void attach_gpu_to_slot(size_t idx, int phys) noexcept {
        slots_[idx].gpu_seq = phys;
        if (phys >= 0 && (size_t) phys < seq_owner_.size()) seq_owner_[(size_t) phys] = idx;
    }

    void detach_gpu_from_slot(size_t idx) noexcept {
        const int s = slots_[idx].gpu_seq;
        if (s >= 0 && (size_t) s < seq_owner_.size() && seq_owner_[(size_t) s] == idx) {
            seq_owner_[(size_t) s] = slots_.size();
        }
        slots_[idx].gpu_seq = -1;
        slots_[idx].batch_locked = false;
        slots_[idx].yielded_unread = 0;
    }

    void clear_slot_keep_gpu(size_t idx) noexcept {
        const int s = slots_[idx].gpu_seq;
        clear_slot(slots_[idx]);
        slots_[idx].gpu_seq = s;
        if (s >= 0 && (size_t) s < seq_owner_.size()) seq_owner_[(size_t) s] = idx;
    }

    void assign_slot_keep_gpu(size_t idx, Slot&& in) noexcept {
        const int s = slots_[idx].gpu_seq;
        move_slot_into(slots_[idx], std::move(in));
        slots_[idx].gpu_seq = s;
        slots_[idx].batch_locked = false;
        if (s >= 0 && (size_t) s < seq_owner_.size()) seq_owner_[(size_t) s] = idx;
    }

    // Try parking a Tier 2 idle GPU victim to Host RAM (when `allow_park_to_ram` and host park budget > 0) before
    // detaching its physical GPU sequence; falls back to `drop_gpu_seq(gpu_seq)` if parking is disabled, ineligible,
    // fails, or throws. Caller must still bind, reset, and release KV on `gpu_seq` to free GPU memory/blocks.
    bool park_or_drop_gpu_victim_locked(int gpu_seq, int tier, bool allow_park_to_ram) {
        const size_t v_idx =
            (gpu_seq >= 0 && gpu_seq < max_gpu_seqs_) ? seq_owner_[(size_t) gpu_seq] : slots_.size();
        if (v_idx >= slots_.size()) return false;
        if (allow_park_to_ram && tier == 2 && !slots_[v_idx].seq.empty() && o_.park_mib > 0 && o_.park_slots > 0) {
            const size_t saved_cur = cur_;
            struct CurRestore {
                size_t& cur;
                size_t saved;
                bool active = true;
                ~CurRestore() noexcept {
                    if (active) cur = saved;
                }
            } cur_restore{cur_, saved_cur};
            bool parked_ok = false;
            try {
                cur_ = v_idx;
                if constexpr (detail::HasMultiSeqApi<E>::value) e_.bind(gpu_seq);
                parked_ok = park(loading_slot_, nullptr, /*allow_disk_fallback=*/true);
            } catch (...) {
                parked_ok = false;
            }
            cur_ = saved_cur;
            cur_restore.active = false;
            if (parked_ok) {
                detach_gpu_from_slot(v_idx);
                if (saved_cur == v_idx) {
                    const size_t tmp = take(v_idx);
                    clear_slot(slots_[tmp]);
                    attach_gpu_to_slot(tmp, gpu_seq);
                    cur_ = tmp;
                    cur_fresh_ = false;
                    due_.clear();
                    turn_ = -1;
                    prefix_ = -1;
                    reset_radix_request();
                }
                return true;
            }
        }
        drop_gpu_seq(gpu_seq);
        return false;
    }

    // Acquire a physical GPU sequence and empty owning slot index for a new conversation, RAM restore,
    // pinned/auto prefix restore, or disk restore under `multi_gpu_enabled()`.
    // Returns `{slot_idx, phys}` (with `slots_[slot_idx]` empty, unlocked, owning `phys`) or `{slots_.size(), -1}`
    // when `ephemeral_guard_` refuses evicting/parking a protected conversation.
    std::pair<size_t, int> acquire_gpu_slot_for_new_conv(size_t exclude_slot,
                                                         std::vector<Rows>* old_rows_out = nullptr,
                                                         uint64_t* old_cow_id_out = nullptr,
                                                         int64_t* old_cow_len_out = nullptr) {
        if (old_rows_out) old_rows_out->clear();
        if (old_cow_id_out) *old_cow_id_out = 0;
        if (old_cow_len_out) *old_cow_len_out = 0;
        if (cur_ != exclude_slot && cur_ != loading_slot_ && cur().seq.empty() && !cur().batch_locked) {
            return {cur_, active_seq_};
        }
        int occupied = 0;
        for (int s = 0; s < max_gpu_seqs_; ++s) {
            const size_t owner = seq_owner_[(size_t) s];
            if (owner < slots_.size() && (slots_[owner].batch_locked || !slots_[owner].seq.empty())) {
                ++occupied;
            }
        }
        if (occupied < gpu_resident_max_) {
            for (int s = 0; s < max_gpu_seqs_; ++s) {
                const size_t owner = seq_owner_[(size_t) s];
                if (owner < slots_.size() && !slots_[owner].batch_locked && slots_[owner].seq.empty() &&
                    owner != exclude_slot && owner != loading_slot_) {
                    return {owner, s};
                }
            }
            for (int s = 0; s < max_gpu_seqs_; ++s) {
                if (seq_owner_[(size_t) s] == slots_.size()) {
                    const size_t idx = take(exclude_slot);
                    clear_slot(slots_[idx]);
                    attach_gpu_to_slot(idx, s);
                    return {idx, s};
                }
            }
        }

        // At `gpu_resident_max_` cap: pick an idle GPU victim (empty -> Tier 1 ephemeral -> Tier 2 short -> Tier 3 LRU).
        size_t victim = slots_.size();
        int victim_tier = 3;
        const int64_t short_lim = std::min(o_.park_min, kProtectedLongTokens);
        for (size_t i = 0; i < slots_.size(); ++i) {
            const Slot& sl = slots_[i];
            if (sl.gpu_seq < 0 || sl.batch_locked || i == exclude_slot || i == loading_slot_) continue;
            const int tier = sl.seq.empty() ? -1 : (sl.ephemeral ? 0 : (len(sl) < short_lim ? 1 : 2));
            if (tier < victim_tier ||
                (tier == victim_tier && (victim == slots_.size() || sl.stamp < slots_[victim].stamp))) {
                victim_tier = tier;
                victim = i;
            }
        }
        if (victim == slots_.size()) {
            // Fallback: if all `gpu_resident_max_` slots are `batch_locked` (e.g. cap < active batch),
            // check if any FREE physical sequence remains.
            for (int s = 0; s < max_gpu_seqs_; ++s) {
                if (seq_owner_[(size_t) s] == slots_.size()) {
                    const size_t idx = take(exclude_slot);
                    clear_slot(slots_[idx]);
                    attach_gpu_to_slot(idx, s);
                    return {idx, s};
                }
            }
            return {slots_.size(), -1};
        }

        const int phys = slots_[victim].gpu_seq;
        if (victim_tier < 0) return {victim, phys};
        if (victim_tier <= 1) {
            bind_seq(phys);
            e_.reset();
            clear_slot_keep_gpu(victim);
            return {victim, phys};
        }

        // Tier 3 LRU: park to Host RAM (or disk fallback) before reassigning physical seq `phys`.
        const size_t orig_cur = cur_;
        const int orig_seq = active_seq_;
        struct CurBindRestore {
            Conversations& self;
            size_t saved_cur;
            int saved_seq;
            bool active = true;
            ~CurBindRestore() noexcept {
                if (!active) return;
                self.cur_ = saved_cur;
                try { self.bind_seq(saved_seq); } catch (...) {}
            }
        } park_guard{*this, orig_cur, orig_seq};
        cur_ = victim;
        bind_seq(phys);
        const bool parked_ok = park(exclude_slot, nullptr, /*allow_disk_fallback=*/true);
        park_guard.active = false;
        if (parked_ok) {
            if (old_rows_out) *old_rows_out = slots_[victim].rows;
            if (old_cow_id_out) *old_cow_id_out = slots_[victim].kv_cow_id;
            if (old_cow_len_out) *old_cow_len_out = slots_[victim].kv_cow_len;
            detach_gpu_from_slot(victim);
            const size_t new_idx = take(exclude_slot);
            clear_slot(slots_[new_idx]);
            attach_gpu_to_slot(new_idx, phys);
            cur_ = new_idx;
            return {new_idx, phys};
        }
        if (ephemeral_refused_) {
            cur_ = orig_cur;
            bind_seq(orig_seq);
            return {slots_.size(), -1};
        }
        e_.reset();
        clear_slot_keep_gpu(victim);
        return {victim, phys};
    }

    // Slot i takes the engine, with its rows before `need` back in the caches.  The conversation that leaves is
    // parked if it can be.  Rows that both have from the same blob are in the caches already.
    bool enter(size_t i, int64_t need) {
        drain_pending_kv_cow_releases_locked();
        ScopedValueGuard slot_load_guard(loading_slot_, i);
        const Clock::time_point t0 = Clock::now();
        const Slot& in = slots_[i];
        const bool in_cow = in.kv_cow_id != 0 && cow2_has(in.kv_cow_id);
        if (multi_gpu_enabled()) {
            std::vector<Rows> old_rows;
            uint64_t old_cow_id = 0;
            int64_t old_cow_len = 0;
            const auto [tmp_idx, phys] = acquire_gpu_slot_for_new_conv(i, &old_rows, &old_cow_id, &old_cow_len);
            if (phys < 0) return false;
            int64_t have = 0;
            cur_ = tmp_idx;
            bind_seq(phys);
            if (in_cow) {
                const int64_t mount_len = std::min(in.kv_cow_len, need);
                if (mount_len > 0) {
                    if (!cow2_mount(in.kv_cow_id, mount_len)) {
                        clear_slot_keep_gpu(cur_);
                        e_.reset();
                        return false;
                    }
                    have = std::max(have, mount_len);
                }
            } else if (old_cow_id != 0 || cow2_bound_id() != 0) {
                // Detach an evicted victim's KV CoW prefix slab before loading non-CoW rows from row 0.
                e_.reset();
            }
            const bool rows_compatible = (!in_cow && old_cow_id == 0) || (in_cow && old_cow_id == in.kv_cow_id);
            if (rows_compatible && (in.rows.empty() || in.rows[0].first == have)) {
                for (size_t k = 0; k < in.rows.size() && k < old_rows.size() && in.rows[k].blob == old_rows[k].blob; ++k) {
                    if (in.rows[k].first != have) break;
                    have = in.rows[k].first + std::min(in.rows[k].keep, old_rows[k].keep);
                    if (in.rows[k].keep != old_rows[k].keep) break;
                }
            }
            for (const Rows& r : in.rows) {
                const int64_t a = std::max(r.first, have), b = std::min(r.first + r.keep, need);
                if (a < b) e_.load_rows(r.blob->data(), r.first, r.count, a, b - a);
            }
            detach_gpu_from_slot(tmp_idx);
            cur_ = i;
            attach_gpu_to_slot(cur_, phys);
            say("restored", need, t0, slots_.size());
            return true;
        }
        int64_t have = 0;
        if (in_cow && cur().kv_cow_id == in.kv_cow_id)
            have = std::min({in.kv_cow_len, cur().kv_cow_len, need});
        if (in.rows.empty() || in.rows[0].first == have) {
            for (size_t k = 0; k < in.rows.size() && k < cur().rows.size() && in.rows[k].blob == cur().rows[k].blob; ++k) {
                if (in.rows[k].first != have) break;
                have = in.rows[k].first + std::min(in.rows[k].keep, cur().rows[k].keep);
                if (in.rows[k].keep != cur().rows[k].keep) break;
            }
        }
        if (!cur().seq.empty()) {
            if (!park(i, nullptr, true)) {
                if (ephemeral_refused_) return false;
                clear_slot_keep_gpu(cur_);
            }
        } else {
            clear_slot_keep_gpu(cur_);
        }
        if (in_cow) {
            const int64_t mount_len = std::min(in.kv_cow_len, need);
            if (mount_len > 0) {
                if (!cow2_mount(in.kv_cow_id, mount_len)) {
                    clear_slot_keep_gpu(cur_);
                    e_.reset();
                    return false;
                }
                have = std::max(have, mount_len);
            }
        }
        {
            ScopedValueGuard switch_guard(cur_parked_for_switch_, true);
            for (const Rows& r : in.rows) {
                const int64_t a = std::max(r.first, have), b = std::min(r.first + r.keep, need);
                if (a < b) e_.load_rows(r.blob->data(), r.first, r.count, a, b - a);
            }
        }
        const size_t old = cur_;
        const int phys = active_seq_;
        detach_gpu_from_slot(old);
        cur_ = i;
        attach_gpu_to_slot(cur_, phys);
        say("restored", need, t0, slots_.size());
        return true;
    }

    bool branch_kv_cow(int64_t at) {
        if constexpr (!detail::HasKvCowPrefixApi<E>::value) {
            (void) at;
            return false;
        } else {
            if (o_.park_mib < 1 || o_.park_slots < 1) return false;
            const size_t from = cur_;
            const int phys = slots_[from].gpu_seq;
            Slot& s = slots_[from];
            if (s.ephemeral || cur_exact_pinned_locked()) return false;
            if (s.marks.empty()) return false;
            const int64_t end = s.marks.back().pos;
            if (at <= 0 || at >= end || end < o_.park_min) return false;
            const bool reusing = s.kv_cow_id != 0;
            if (!reusing && !s.rows.empty()) return false;
            if (reusing && (at != s.kv_cow_len || !cow2_has(s.kv_cow_id) || cow2_bound_id() != s.kv_cow_id))
                return false;
            const int64_t blk = cow2_idx_block();
            if (blk <= 0 || (at % blk) != 0 || at <= cow2_min_len()) return false;

            const size_t row = e_.row_bytes();
            const int64_t saved_tail = reusing ? std::max(rows_end(s), at) : at;
            const size_t tail_bytes = end > saved_tail ? (size_t) (end - saved_tail) * row : 0;
            const size_t fit_extra = tail_bytes + (reusing ? 0 : (size_t) end * row);

            MarksRollbackGuard marks_guard{s};
            if (o_.park_checkpoints >= 2 && s.marks.size() > 1) {
                std::vector<Checkpoint> orig_marks = s.marks;
                trim_marks_for_park(s);
                if (s.marks.size() != orig_marks.size()) marks_guard.arm(std::move(orig_marks));
            }

            std::vector<StagedEviction> staged;
            EvictionRollbackGuard evict_guard{slots_, staged};
            if (!fit(fit_extra, slots_.size(), staged)) {
                evict_guard.restore();
                marks_guard.restore();
                if (ephemeral_guard_) ephemeral_refused_ = false;
                return false;
            }

            BlobPtr tail_blob;
            if (tail_bytes > 0) {
                tail_blob = blob(tail_bytes);
                if (!tail_blob) {
                    evict_guard.restore();
                    marks_guard.restore();
                    return false;
                }
            }

            // Prepare `b` before mutating engine state so allocation failures roll back cleanly.
            const std::vector<Checkpoint>& preview_marks = marks_guard.active ? marks_guard.saved : s.marks;
            Slot b;
            b.seq.assign(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) at);
            b.prompt = std::min(s.prompt, at);
            b.lineage_id = ++next_lineage_;
            for (const Checkpoint& m : preview_marks)
                if (m.pos <= at) b.marks.push_back(m);
            if (s.last_prefix > 0 && s.last_prefix <= at && has_mark(b, s.last_prefix)) b.last_prefix = s.last_prefix;
            if (s.last_fork > 0 && s.last_fork <= at && has_mark(b, s.last_fork)) b.last_fork = s.last_fork;
            const std::vector<uint8_t> drop_mask =
                ephemeral_guard_ ? std::vector<uint8_t>{} : compute_eager_drop_mask(slots_.size());

            uint64_t id = 0;
            if (!reusing) {
                id = e_.capture_kv_cow_prefix(at, end, tail_blob ? tail_blob->data() : nullptr);
                if (id == 0) {
                    evict_guard.restore();
                    marks_guard.restore();
                    return false;
                }
                s.kv_cow_id = id;
                s.kv_cow_len = at;
                s.rows.clear();
                // Case A: capture gave 1 cache_ref for parked `s`; retain 1 more for active `b`.
                if (!cow2_retain(id)) {
                    if (tail_blob) s.rows.push_back({std::move(tail_blob), saved_tail, end - saved_tail, end - saved_tail});
                    cut(s, end);
                    (void) marks_guard.release_saved();
                    evict_guard.commit();
                    apply_eager_drop_mask(drop_mask);
                    commit_staged_evictions(staged);
                    return false;
                }
            } else {
                if (tail_blob) e_.save_rows(saved_tail, end - saved_tail, tail_blob->data());
                // Case B: `s` already owns 1 cache_ref; capture increments cache_refs by +1 for `b`.
                id = e_.capture_kv_cow_prefix(at, end, nullptr);
                if (id == 0) {
                    evict_guard.restore();
                    marks_guard.restore();
                    return false;
                }
            }

            b.kv_cow_id = id;
            b.kv_cow_len = at;
            if (tail_blob) s.rows.push_back({std::move(tail_blob), saved_tail, end - saved_tail, end - saved_tail});
            cut(s, end);
            (void) marks_guard.release_saved();
            evict_guard.commit();
            apply_eager_drop_mask(drop_mask);
            commit_staged_evictions(staged);

            detach_gpu_from_slot(from);
            const size_t to = take(from);
            move_slot_into(slots_[to], std::move(b));
            attach_gpu_to_slot(to, phys);
            cur_ = to;
            cur_fresh_ = true;
            return true;
        }
    }

    // Parks the current conversation whole and goes on at `at` in a copy of its start, which shares what is
    // saved.  False: it cannot be parked.  `full_live` is true only when `e_` still holds the complete
    // outgoing conversation (`best == cur_`), so disk fallback / tail compaction are allowed only then and
    // never after a partial `enter(best, at)` restore.
    bool branch(int64_t at, bool full_live) {
        const Clock::time_point bt0 = Clock::now();
        if (full_live && cow2_supported() && branch_kv_cow(at)) {
            last_trace_.branch_ms += std::chrono::duration<double, std::milli>(Clock::now() - bt0).count();
            last_trace_.kv_cow_hit = true;
            try { say("parked", at, bt0, cur_, " [kv_cow]"); } catch (...) {}
            return true;
        }
        const size_t from = cur_;
        const int phys = slots_[from].gpu_seq;
        const int64_t orig_prompt = slots_[from].prompt;
        const bool live_unmarked = full_live && !stateless_kv() && at > 0 && at <= len(slots_[from]) &&
                                   (slots_[from].marks.empty() || slots_[from].marks.back().pos < at);
        std::vector<int32_t> saved_seq;
        if (live_unmarked) {
            saved_seq.assign(slots_[from].seq.begin(), slots_[from].seq.begin() + (std::ptrdiff_t) at);
        }
        std::vector<Checkpoint> pre_trim_marks;
        const int64_t min_keep = live_unmarked ? 0 : at;
        if (!park(slots_.size(), &pre_trim_marks, /*allow_disk_fallback=*/full_live, min_keep)) return false;
        if (!live_unmarked && len(slots_[from]) < at) return false;
        detach_gpu_from_slot(from);
        const size_t to = take(from);
        const Slot& a = slots_[from];
        const std::vector<Checkpoint>& src_marks = pre_trim_marks.empty() ? a.marks : pre_trim_marks;
        Slot b;
        if (!saved_seq.empty()) b.seq = std::move(saved_seq);
        else b.seq.assign(a.seq.begin(), a.seq.begin() + (std::ptrdiff_t) at);
        b.prompt = std::min(orig_prompt, at);
        b.last_turn = -1;
        b.known_turn = -1;
        b.expected_turn = -1;
        b.last_prefix = -1;
        b.last_fork = -1;
        b.known_prefix = -1;
        b.explicit_prefix_reported = false;
        b.incomplete = false;
        b.adopted_tail = false;
        b.turn_prompt_end = -1;
        b.lineage_id = ++next_lineage_;
        for (const Checkpoint& m : src_marks)
            if (m.pos <= at) b.marks.push_back(m);
        if (a.last_prefix > 0 && a.last_prefix <= at && has_mark(b, a.last_prefix)) b.last_prefix = a.last_prefix;
        if (a.last_fork > 0 && a.last_fork <= at && has_mark(b, a.last_fork)) b.last_fork = a.last_fork;
        if (a.kv_cow_id != 0 && cow2_bound_id() == a.kv_cow_id && cow2_has(a.kv_cow_id) && cow2_retain(a.kv_cow_id)) {
            b.kv_cow_id = a.kv_cow_id;
            b.kv_cow_len = std::min(a.kv_cow_len, at);
        }
        for (const Rows& r : a.rows) {
            if (r.first >= at) break;
            const int64_t want = std::min(r.keep, at - r.first);
            // On stateless-KV arbitrary truncation, only inherit fully covered segments (`want == r.count`)
            // so a child never retains an oversized parent blob across eviction, tight park_mib, or pinning.
            if (stateless_kv() && want < r.count) break;
            if (a.kv_cow_id == 0 || b.kv_cow_id != 0)
                b.rows.push_back({r.blob, r.first, r.count, want});
        }
        const size_t full_blocks = at > 0 ? (size_t) (at / 4096) : 0;
        const size_t copy_blocks = std::min(full_blocks, a.disk_blocks.size());
        b.disk_blocks.assign(a.disk_blocks.begin(), a.disk_blocks.begin() + (std::ptrdiff_t) copy_blocks);
        move_slot_into(slots_[to], std::move(b));
        attach_gpu_to_slot(to, phys);
        cur_ = to;
        cur_fresh_ = true;
        last_trace_.branch_ms += std::chrono::duration<double, std::milli>(Clock::now() - bt0).count();
        return true;
    }

    // `with` is the current slot when its conversation is the one just parked.
    void say(const char* what, int64_t tokens, Clock::time_point t0, size_t with, const char* note = "") const {
        if (!o_.log) return;
        const Held h = held(with);
        std::fprintf(o_.log,
                     "strata-poly: conversation cache: %s %lld tokens%s in %.1f ms; parked=%zu bytes=%zu evictions=%zu\n",
                     what, (long long) tokens, note,
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), h.count, h.bytes, evictions_);
    }

    static bool parse_poly_env_flag(const char* v, bool& dst) noexcept {
        if (!v || !v[0]) return false;
        std::string s(v);
        for (char& c : s) c = (char) std::tolower((unsigned char) c);
        if (s == "0" || s == "false" || s == "off" || s == "no") {
            dst = false;
            return true;
        }
        if (s == "1" || s == "true" || s == "on" || s == "yes") {
            dst = true;
            return true;
        }
        return false;
    }

    void init_poly_env() {
        if (const char* v = std::getenv("STRATA_POLY_RADIX_TAIL_MARK"); v && v[0])
            (void) parse_poly_env_flag(v, o_.radix_tail_mark);
        if (const char* v = std::getenv("STRATA_POLY_PREFIX_ZERO_COPY"); v && v[0])
            (void) parse_poly_env_flag(v, o_.prefix_zero_copy);
    }

    void init_disk_tier() {
#if STRATA_POLY_HAVE_DISK_STORE
        if (o_.read_disk_env) {
            auto env_i64 = [](const char* name, int64_t& dst) {
                if (const char* v = std::getenv(name); v && v[0]) {
                    char* end = nullptr;
                    const long long parsed = std::strtoll(v, &end, 10);
                    if (end != v && *end == '\0' && parsed >= 0) dst = (int64_t) parsed;
                }
            };
            if (o_.disk_dir.empty()) {
                if (const char* d = std::getenv("STRATA_POLY_CONV_DISK_DIR"); d && d[0]) o_.disk_dir = d;
            }
            if (!o_.disk_dir.empty()) {
                if (o_.disk_mib == 0) env_i64("STRATA_POLY_CONV_DISK_MIB", o_.disk_mib);
                if (o_.disk_queue_mib == 4096) env_i64("STRATA_POLY_CONV_DISK_QUEUE_MIB", o_.disk_queue_mib);
                if (o_.disk_min_tokens == 1024) env_i64("STRATA_POLY_CONV_DISK_MIN_TOKENS", o_.disk_min_tokens);
            }
            if (o_.prefault_mib == 0) env_i64("STRATA_POLY_CONV_PREFAULT_MIB", o_.prefault_mib);
        }
        if (o_.disk_dir.empty()) return;

        DiskStoreOptions dopts;
        dopts.dir = o_.disk_dir;
        dopts.identity = o_.disk_identity != 0 ? o_.disk_identity : derive_disk_identity();
        const int64_t eff_mib = o_.disk_mib > 0 ? o_.disk_mib : 16384;
        dopts.budget_bytes = (uint64_t) eff_mib << 20;
        dopts.space_floor_bytes = o_.disk_space_floor_bytes;
        dopts.log = o_.log;

        auto st = std::make_unique<DiskConversationStore>();
        std::string err;
        if (!st->open(dopts, err)) {
            if (o_.log) std::fprintf(o_.log, "strata-poly: %s; disk tier disabled\n", err.c_str());
            return;
        }
        disk_ = std::move(st);
        if (o_.prefault_mib > 0 && e_.row_bytes() > 0) {
            prefault_ = std::make_unique<PrefaultPool>((uint64_t) o_.prefault_mib << 20,
                                                       (size_t) kDiskBlockCells * e_.row_bytes(), o_.admit);
        }
        if (o_.log) {
            const DiskStoreStats ds = disk_->stats();
            std::fprintf(o_.log,
                         "strata-poly: conversation disk cache: dir=%s budget=%lld MiB queue=%lld MiB "
                         "min_tokens=%lld prefault=%lld MiB indexed_files=%zu indexed_bytes=%llu\n",
                         o_.disk_dir.c_str(), (long long) eff_mib, (long long) o_.disk_queue_mib,
                         (long long) o_.disk_min_tokens, (long long) o_.prefault_mib, ds.files,
                         (unsigned long long) ds.bytes);
        }
#endif
    }

    void shutdown_disk_tier() {
#if STRATA_POLY_HAVE_DISK_STORE
        if (disk_ && disk_->enabled()) {
            // Persist any parked RAM slots before shutting down so conversations survive clean restart.
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (i == cur_ || slots_[i].gpu_seq >= 0 || slots_[i].seq.empty()) continue;
                spill_slot_to_disk_async(slots_[i], i);
            }
            disk_->flush();
            disk_->close();
        }
        prefault_.reset();
        disk_.reset();
#endif
    }

#if STRATA_POLY_HAVE_DISK_STORE
    uint64_t derive_disk_identity() const {
        uint64_t h = 0x504F4C594449534Bull;
        const uint64_t rb = (uint64_t) e_.row_bytes();
        const uint64_t sb = (uint64_t) e_.state_bytes();
        h = disk_store_hash(&rb, sizeof rb, h);
        h = disk_store_hash(&sb, sizeof sb, h);
        if constexpr (requires(const E& x) { x.kv_format(); }) {
            const int64_t kvf = (int64_t) e_.kv_format();
            h = disk_store_hash(&kvf, sizeof kvf, h);
        }
        if constexpr (requires(const E& x) { x.row_format_tag(); }) {
            const std::string tag = e_.row_format_tag();
            const uint64_t tlen = (uint64_t) tag.size();
            h = disk_store_hash(&tlen, sizeof tlen, h);
            if (!tag.empty()) h = disk_store_hash(tag.data(), tag.size(), h);
        }
        if constexpr (requires(const E& x) { x.checkpoint_dtype(); }) {
            const uint8_t dt = static_cast<uint8_t>(e_.checkpoint_dtype());
            h = disk_store_hash(&dt, sizeof dt, h);
        }
        if constexpr (requires(const E& x) { x.model_views(); }) {
            for (const auto& [data, size] : e_.model_views()) {
                const uint64_t sz = (uint64_t) size;
                h = disk_store_hash(&sz, sizeof sz, h);
                if (data && size > 0) {
                    const size_t edge = std::min<size_t>(size, 1u << 20);
                    h = disk_store_hash(data, edge, h);
                    h = disk_store_hash(data + (size - edge), edge, h);
                }
            }
        }
        return h;
    }

    uint64_t disk_queue_cap() const {
        return o_.disk_queue_mib > 0 ? ((uint64_t) o_.disk_queue_mib << 20) : 0;
    }

    std::shared_ptr<DiskHostBuffer> acquire_disk_buf(size_t bytes) {
        if (prefault_) return prefault_->acquire(bytes);
        auto b = std::make_shared<DiskHostBuffer>(bytes, false);
        return b->ptr || bytes == 0 ? b : nullptr;
    }

    // Copy a Spill blob into a detached immutable DiskHostBuffer so the background writer never races Spill::release().
    DiskByteSource detach_blob(const BlobPtr& b) {
        if (!b || !b->data()) return {};
        auto buf = acquire_disk_buf(b->bytes());
        if (!buf) return {};
        if (b->bytes() > 0) std::memcpy(buf->data(), b->data(), b->bytes());
        return DiskByteSource::from_buffer(std::move(buf));
    }

    void say_disk(const char* what, int64_t tokens, Clock::time_point t0, size_t with, const char* note) const {
        if (!o_.log) return;
        const Held h = held(with);
        const DiskStoreStats ds = disk_ ? disk_->stats() : DiskStoreStats{};
        std::fprintf(o_.log,
                     "strata-poly: conversation cache: %s %lld tokens%s in %.1f ms; parked=%zu bytes=%zu evictions=%zu "
                     "disk_files=%zu disk_bytes=%llu\n",
                     what, (long long) tokens, note,
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), h.count, h.bytes,
                     evictions_, ds.files, (unsigned long long) ds.bytes);
    }

    // Move an already-parked RAM slot to the async disk writer when evicted from RAM or on clean shutdown.
    bool spill_slot_to_disk_async(const Slot& s, size_t /*slot_idx*/,
                                  const std::vector<int64_t>* required_marks = nullptr) {
        if (!disk_ || !disk_->enabled() || s.marks.empty()) return false;
        const int64_t end = s.marks.back().pos;
        if (end < o_.disk_min_tokens || !rows_cover_from_zero(s, end)) return false;
        std::vector<int32_t> cut_seq(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) end);
        if (disk_->holds(cut_seq, required_marks)) return true;

        DiskConversationSnapshot snap;
        snap.tokens = std::move(cut_seq);
        snap.prompt_tokens = std::min(s.prompt, end);
        snap.row_bytes = e_.row_bytes();
        snap.state_bytes = e_.state_bytes();

        // Mark every required recovery checkpoint outside the trailing `kDiskTurnStates` marks as
        // `is_root = true` so `select_checkpoints()` preserves all of them (falling back to `i == 0`
        // when no required marks fall outside the tail).
        size_t total_valid = 0;
        for (const Checkpoint& m : s.marks) {
            if (m.pos > end) break;
            ++total_valid;
        }
        const size_t tail_start = total_valid > (size_t) kDiskTurnStates ? total_valid - (size_t) kDiskTurnStates : 0;
        bool has_required_early = false;
        if (required_marks && !required_marks->empty()) {
            for (size_t i = 0; i < tail_start; ++i) {
                if (std::find(required_marks->begin(), required_marks->end(), s.marks[i].pos) != required_marks->end()) {
                    has_required_early = true;
                    break;
                }
            }
        }
        for (size_t i = 0; i < total_valid; ++i) {
            DiskCheckpointSnapshot cp;
            cp.pos = s.marks[i].pos;
            cp.is_root = has_required_early
                             ? (i < tail_start &&
                                std::find(required_marks->begin(), required_marks->end(), s.marks[i].pos) !=
                                    required_marks->end())
                             : (i == 0);
            cp.state = detach_blob(s.marks[i].state);
            if (!cp.state.read) return false;
            snap.checkpoints.push_back(std::move(cp));
        }
        // Extract contiguous 4096-cell blocks from row 0 if aligned; any trailing/non-aligned spans go to tail_spans.
        int64_t next_block_row = 0;
        for (const Rows& r : s.rows) {
            if (r.first >= end) break;
            const int64_t keep = std::min(r.keep, end - r.first);
            if (keep <= 0) continue;
            if (r.first == next_block_row && r.count == kDiskBlockCells && keep == kDiskBlockCells) {
                const int64_t b = next_block_row / kDiskBlockCells;
                const uint64_t pfx =
                    disk_prefix_key(snap.tokens.data(), (size_t) ((b + 1) * kDiskBlockCells), disk_->identity());
                if ((size_t) b < s.disk_blocks.size() && s.disk_blocks[(size_t) b].first == pfx &&
                    disk_->has_block(s.disk_blocks[(size_t) b].second)) {
                    snap.blocks.push_back({b, s.disk_blocks[(size_t) b].second, {}});
                } else {
                    DiskByteSource bs = detach_blob(r.blob);
                    if (!bs.read) return false;
                    snap.blocks.push_back({b, 0, std::move(bs)});
                }
                next_block_row += kDiskBlockCells;
            } else {
                DiskByteSource bs = detach_blob(r.blob);
                if (!bs.read) return false;
                snap.tail_spans.push_back({r.first, r.count, keep, std::move(bs)});
                next_block_row = -1;  // stop matching full blocks once a non-block span starts
            }
        }
        const uint64_t qcap = disk_queue_cap();
        if (!disk_->fits(snap.estimated_bytes(), qcap)) return false;
        const Clock::time_point t0 = Clock::now();
        if (disk_->put(std::move(snap), qcap)) {
            say_disk("parked", end, t0, slots_.size(), " (disk, spill)");
            return true;
        }
        return false;
    }

    // Park cur() when disk tier is enabled:
    //  1) If RAM park is allowed and fits, capture in aligned 4096-cell blocks + tail in RAM (zero-cost spill later).
    //  2) Otherwise (RAM park disabled, budget full, or admit() refused — Basalt ff4268e3), overflow straight to disk
    //     asynchronously via detached 4096-cell blocks (with streamed direct write fallback if queue cap is too tight).
    bool park_with_disk(size_t keep, std::vector<Checkpoint>* pre_trim_marks = nullptr,
                        bool allow_disk_fallback = false, int64_t min_keep = 0) {
        Slot& s = cur();
        const bool can_stateless_tip = allow_disk_fallback && stateless_kv() && len(s) >= o_.park_min;
        const int64_t disk_end = s.marks.empty() ? 0 : s.marks.back().pos;
        const int64_t ram_end = can_stateless_tip ? std::max(disk_end, len(s)) : disk_end;
        const bool ram_eligible = (o_.park_mib >= 1 && o_.park_slots >= 1 &&
                                   (can_stateless_tip || !s.marks.empty()) &&
                                   ram_end >= o_.park_min && ram_end >= min_keep);
        const bool disk_eligible =
            (!ephemeral_guard_ && allow_disk_fallback && !s.marks.empty() && disk_end >= o_.disk_min_tokens);
        if (!ram_eligible && !disk_eligible) {
            if (ephemeral_guard_ && len(s) >= kProtectedLongTokens) ephemeral_refused_ = true;
            return false;
        }

        const Clock::time_point t0 = Clock::now();

        bool prep_failed = false;
        if (ram_eligible) {
            MarksRollbackGuard marks_guard{s};
            if (can_stateless_tip && (s.marks.empty() || s.marks.back().pos < len(s))) {
                std::vector<Checkpoint> orig_marks = s.marks;
                ensure_stateless_mark(s, len(s));
                if (has_mark(s, len(s))) marks_guard.arm(std::move(orig_marks));
            }
            if (!s.marks.empty() && s.marks.back().pos >= o_.park_min && s.marks.back().pos >= min_keep) {
                const int64_t end = s.marks.back().pos;
                if (o_.park_checkpoints >= 2 && s.marks.size() > 1) {
                    std::vector<Checkpoint> orig_marks = s.marks;
                    trim_marks_for_park(s);
                    if (s.marks.size() != orig_marks.size() && !marks_guard.active)
                        marks_guard.arm(std::move(orig_marks));
                }

                // Trim trailing partial block in s.rows if end now reaches a full 4096-cell block boundary past it
                // (only when allow_disk_fallback is true and the block is NOT shared with a pin/auto-prefix/survivor,
                // so branch() never drops saved rows and crossing 4096 never duplicates a pinned prefix).
                std::vector<Rows> aligned_rows = s.rows;
                if (allow_disk_fallback && !aligned_rows.empty()) {
                    const Rows& last = aligned_rows.back();
                    const std::vector<uint8_t> will_drop =
                        ephemeral_guard_ ? std::vector<uint8_t>(slots_.size(), 0) : compute_eager_drop_mask(keep);
                    if (last.first % kDiskBlockCells == 0 && last.count < kDiskBlockCells &&
                        end >= last.first + kDiskBlockCells &&
                        !blob_shared_with_kept(last.blob.get(), keep, will_drop)) {
                        aligned_rows.pop_back();
                    }
                }

                auto try_disk_ram_park = [&](std::vector<Rows> base_rows) -> bool {
                    const int64_t from = base_rows.empty()
                        ? (s.kv_cow_id != 0 && cow2_has(s.kv_cow_id) ? s.kv_cow_len : 0)
                        : base_rows.back().first + base_rows.back().keep;
                    if (!allow_disk_fallback && from < end) return false;
                    RowsRollbackGuard rows_guard{s};
                    rows_guard.arm(std::move(s.rows));
                    s.rows = std::move(base_rows);
                    const size_t need = from < end ? (size_t) (end - from) * e_.row_bytes() : 0;
                    std::vector<StagedEviction> staged;
                    EvictionRollbackGuard evict_guard{slots_, staged};
                    if (!fit(need, keep, staged)) {
                        evict_guard.restore();
                        rows_guard.restore();
                        return false;
                    }
                    std::vector<Rows> added;
                    int64_t pos = from;
                    while (pos < end) {
                        const int64_t chunk =
                            (pos % kDiskBlockCells == 0 && end - pos >= kDiskBlockCells) ? kDiskBlockCells : (end - pos);
                        const BlobPtr b = blob((size_t) chunk * e_.row_bytes());
                        if (!b) {
                            evict_guard.restore();
                            rows_guard.restore();
                            return false;
                        }
                        added.push_back({b, pos, chunk, chunk});
                        pos += chunk;
                    }
                    if (!added.empty()) {
                        if constexpr (detail::HasPrepareSaveRows<E>::value) {
                            if (!e_.prepare_save_rows(end)) {
                                prep_failed = true;
                                evict_guard.restore();
                                rows_guard.restore();
                                return false;
                            }
                        }
                        for (const Rows& r : added) e_.save_rows(r.first, r.count, r.blob->data());
                    }
                    s.rows.reserve(s.rows.size() + added.size());
                    for (Rows& r : added) s.rows.push_back(std::move(r));
                    if (!fit(0, keep, staged)) {
                        evict_guard.restore();
                        rows_guard.restore();
                        return false;
                    }
                    // Compute drop mask BEFORE committing guards so no throwing allocation runs after commit().
                    const std::vector<uint8_t> drop_mask =
                        ephemeral_guard_ ? std::vector<uint8_t>{} : compute_eager_drop_mask(keep);
                    cut(s, end);
                    rows_guard.commit();
                    evict_guard.commit();
                    apply_eager_drop_mask(drop_mask);
                    commit_staged_evictions(staged);
                    return true;
                };

                const int64_t rows_origin = (s.kv_cow_id != 0 && cow2_has(s.kv_cow_id)) ? s.kv_cow_len : 0;
                const int64_t uncompacted_from =
                    aligned_rows.empty() ? rows_origin : aligned_rows.back().first + aligned_rows.back().keep;
                bool ok = false;
                if (!ephemeral_guard_ && allow_disk_fallback) {
                    std::vector<Rows> compacted;
                    if (build_compacted_rows(aligned_rows, keep, compacted, end,
                                             /*compact_fragments=*/true,
                                             /*max_frag_seg=*/kDiskBlockCells, rows_origin))
                        ok = try_disk_ram_park(std::move(compacted));
                }
                if (!ok && (!prep_failed || uncompacted_from >= end)) ok = try_disk_ram_park(std::move(aligned_rows));
                if (ok) {
                    std::vector<Checkpoint> pre_marks = marks_guard.release_saved();
                    if (pre_trim_marks && !pre_marks.empty()) *pre_trim_marks = std::move(pre_marks);
                    try {
                        say("parked", end, t0, cur_);
                    } catch (...) {
                    }
                    return true;
                }
            }
            marks_guard.restore();
            if (ephemeral_guard_) {
                ephemeral_refused_ = true;
                return false;
            }
        }

        // RAM refused (or park_mib == 0 / admit() returned false): overflow straight to disk (Basalt ff4268e3)!
        if (prep_failed || !disk_eligible) {
            say("skipped", disk_end, t0, slots_.size());
            return false;
        }
        if constexpr (detail::HasPrepareSaveRows<E>::value) {
            if (!e_.prepare_save_rows(disk_end)) {
                say("skipped", disk_end, t0, slots_.size());
                return false;
            }
        }
        park_current_to_disk(s, disk_end, t0);
        return false;  // not held in RAM slots_
    }

    void park_current_to_disk(const Slot& s, int64_t end, Clock::time_point t0) {
        const size_t rb = e_.row_bytes();
        const size_t sb = e_.state_bytes();
        const int64_t nb = end / kDiskBlockCells;
        const int64_t tail_from = nb * kDiskBlockCells;
        const int64_t tail_n = end - tail_from;
        const uint64_t qcap = disk_queue_cap();

        // Pre-flight size estimate BEFORE any GPU save_rows() DMA (fits-before-evict / zero wasted copies!).
        const auto align4k = [](uint64_t v) -> uint64_t { return (v + kDiskAlign - 1) / kDiskAlign * kDiskAlign; };
        const size_t kept_cp_count = std::min<size_t>(s.marks.size(), (size_t) (1 + kDiskTurnStates));
        const uint64_t est_disk =
            kDiskAlign * 4 + (uint64_t) end * sizeof(int32_t) +
            (uint64_t) kept_cp_count * (align4k(sb) + kDiskAlign * 3) +
            (uint64_t) nb * (align4k((uint64_t) kDiskBlockCells * rb) + kDiskAlign * 3) +
            (tail_n > 0 ? align4k((uint64_t) tail_n * rb) : 0);

        if (!disk_->may_take(est_disk)) {
            say("skipped", end, t0, slots_.size(), " (disk budget/space)");
            return;
        }

        // Find any aligned 4096-cell block already in s.rows (avoid GPU DMA).
        auto find_ram_block = [&](int64_t block_idx) -> const Rows* {
            const int64_t row0 = block_idx * kDiskBlockCells;
            for (const Rows& r : s.rows) {
                if (r.first == row0 && r.count == kDiskBlockCells && r.keep == kDiskBlockCells) return &r;
            }
            return nullptr;
        };

        auto build_async_snapshot = [&](bool allow_existing, DiskConversationSnapshot& snap, bool& oom) -> bool {
            oom = false;
            snap = DiskConversationSnapshot{};
            snap.tokens.assign(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) end);
            snap.prompt_tokens = std::min(s.prompt, end);
            snap.row_bytes = rb;
            snap.state_bytes = sb;

            // Keep root + last kDiskTurnStates checkpoints.
            std::vector<size_t> keep_idx;
            if (!s.marks.empty()) {
                keep_idx.push_back(0);
                const size_t start_tail = s.marks.size() > (size_t) kDiskTurnStates ? s.marks.size() - kDiskTurnStates : 1;
                for (size_t i = start_tail; i < s.marks.size(); ++i) {
                    if (i != 0) keep_idx.push_back(i);
                }
            }
            for (size_t idx : keep_idx) {
                DiskCheckpointSnapshot cp;
                cp.pos = s.marks[idx].pos;
                cp.is_root = (idx == 0);
                cp.state = detach_blob(s.marks[idx].state);
                if (!cp.state.read) {
                    oom = true;
                    return false;
                }
                snap.checkpoints.push_back(std::move(cp));
            }

            // Compute resident RAM cost first so we never DMA if the async queue cap cannot take it.
            uint64_t ram_need = (uint64_t) end * sizeof(int32_t) + (uint64_t) snap.checkpoints.size() * sb +
                                (uint64_t) tail_n * rb;
            std::vector<uint64_t> reuse_keys((size_t) nb, 0);
            for (int64_t b = 0; b < nb; ++b) {
                if (allow_existing && (size_t) b < s.disk_blocks.size()) {
                    const uint64_t pfx =
                        disk_prefix_key(snap.tokens.data(), (size_t) ((b + 1) * kDiskBlockCells), disk_->identity());
                    if (s.disk_blocks[(size_t) b].first == pfx && disk_->has_block(s.disk_blocks[(size_t) b].second)) {
                        reuse_keys[(size_t) b] = s.disk_blocks[(size_t) b].second;
                        continue;
                    }
                }
                ram_need += (uint64_t) kDiskBlockCells * rb;
            }
            if (!disk_->takes(ram_need, qcap)) return false;

            snap.blocks.reserve((size_t) nb);
            for (int64_t b = 0; b < nb; ++b) {
                if (reuse_keys[(size_t) b] != 0) {
                    snap.blocks.push_back({b, reuse_keys[(size_t) b], {}});
                    continue;
                }
                if (const Rows* rr = find_ram_block(b)) {
                    DiskByteSource bs = detach_blob(rr->blob);
                    if (!bs.read) {
                        oom = true;
                        return false;
                    }
                    snap.blocks.push_back({b, 0, std::move(bs)});
                } else {
                    auto buf = acquire_disk_buf((size_t) kDiskBlockCells * rb);
                    if (!buf) {
                        oom = true;
                        return false;
                    }
                    e_.save_rows(b * kDiskBlockCells, kDiskBlockCells, buf->data());
                    snap.blocks.push_back({b, 0, DiskByteSource::from_buffer(std::move(buf))});
                }
            }
            if (tail_n > 0) {
                auto tbuf = acquire_disk_buf((size_t) tail_n * rb);
                if (!tbuf) {
                    oom = true;
                    return false;
                }
                e_.save_rows(tail_from, tail_n, tbuf->data());
                snap.tail_spans.push_back({tail_from, tail_n, tail_n, DiskByteSource::from_buffer(std::move(tbuf))});
            }
            return true;
        };

        // Try fast non-blocking async queue first (retry once without existing_key if a block was concurrently evicted).
        for (int pass = 0; pass < 2; ++pass) {
            DiskConversationSnapshot snap;
            bool oom = false;
            if (!build_async_snapshot(pass == 0, snap, oom)) break;
            if (disk_->put(std::move(snap), qcap)) {
                say_disk("parked", end, t0, slots_.size(), " (disk, async)");
                return;
            }
            if (pass == 0 && s.disk_blocks.empty()) break;
        }

        // Fallback: streamed direct write (c1ecc085) using a single reusable 4096-cell staging buffer (no full RAM copy!).
        if (!disk_->may_take(est_disk)) {
            say("skipped", end, t0, slots_.size(), " (disk queue/budget)");
            return;
        }
        DiskConversationSnapshot direct;
        direct.tokens.assign(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) end);
        direct.prompt_tokens = std::min(s.prompt, end);
        direct.row_bytes = rb;
        direct.state_bytes = sb;
        if (!s.marks.empty()) {
            std::vector<size_t> keep_idx{0};
            const size_t start_tail = s.marks.size() > (size_t) kDiskTurnStates ? s.marks.size() - kDiskTurnStates : 1;
            for (size_t i = start_tail; i < s.marks.size(); ++i) {
                if (i != 0) keep_idx.push_back(i);
            }
            for (size_t idx : keep_idx) {
                const uint8_t* p = s.marks[idx].state->data();
                if (!p) return;
                direct.checkpoints.push_back({s.marks[idx].pos, idx == 0, DiskByteSource::from_raw(p, sb)});
            }
        }
        auto single_stage = std::make_shared<DiskHostBuffer>(
            (size_t) std::max<int64_t>(nb > 0 ? kDiskBlockCells : 0, tail_n) * rb, false);
        if (!single_stage->ptr && (nb > 0 || tail_n > 0)) {
            say("skipped", end, t0, slots_.size(), " (disk oom)");
            return;
        }
        auto staged_from = std::make_shared<int64_t>(-1);
        auto make_engine_source = [&](int64_t row_first, int64_t row_count) -> DiskByteSource {
            DiskByteSource bs;
            bs.size = (uint64_t) row_count * rb;
            bs.read = [this, single_stage, staged_from, row_first, row_count, rb](uint64_t off, uint8_t* dst,
                                                                                  uint64_t n) -> bool {
                if (*staged_from != row_first) {
                    e_.save_rows(row_first, row_count, single_stage->data());
                    *staged_from = row_first;
                }
                const uint64_t total = (uint64_t) row_count * rb;
                if (off > total || n > total - off) return false;
                if (n > 0) std::memcpy(dst, single_stage->data() + off, (size_t) n);
                return true;
            };
            return bs;
        };
        for (int64_t b = 0; b < nb; ++b) {
            direct.blocks.push_back({b, 0, make_engine_source(b * kDiskBlockCells, kDiskBlockCells)});
        }
        if (tail_n > 0) {
            direct.tail_spans.push_back({tail_from, tail_n, tail_n, make_engine_source(tail_from, tail_n)});
        }
        std::string err;
        if (disk_->write(direct, err)) {
            say_disk("parked", end, t0, slots_.size(), " (disk, streamed)");
        } else {
            say("skipped", end, t0, slots_.size(), " (disk write failed)");
        }
    }

    // Read-only flush of a slot whose rows [0..end) and checkpoint at `end` are already fully
    // saved in RAM (`s.rows` + `s.marks`) into `.bcs` DiskConversationStore without touching VRAM.
    // Tries async enqueue when host RAM admission allows, otherwise streams zero-copy via disk_->write().
    bool flush_ram_slot_to_disk_store_locked(const Slot& s, size_t slot_idx) {
        if (!disk_ || !disk_->enabled() || s.marks.empty()) return false;
        const int64_t end = s.marks.back().pos;
        if (end < std::max<int64_t>(o_.disk_min_tokens, 1) || !rows_cover_from_zero(s, end)) return false;
        std::vector<int32_t> cut_seq(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) end);
        if (disk_->holds(cut_seq)) return true;

        const size_t rb = e_.row_bytes(), sb = e_.state_bytes();
        if (rb == 0 || sb == 0) return false;

        // Check host RAM admission BEFORE copying parked RAM blobs into async queue buffers.
        const uint64_t async_ram_need = (uint64_t) end * rb + (uint64_t) std::min<size_t>(s.marks.size(), (size_t) (1 + kDiskTurnStates)) * sb;
        bool async_ram_ok = true;
        if (o_.admit && !o_.admit((size_t) std::min<uint64_t>(async_ram_need, SIZE_MAX))) async_ram_ok = false;
        if (async_ram_ok && o_.available) {
            if (const auto avail = o_.available(); avail && async_ram_need >= *avail) async_ram_ok = false;
        }
        if (async_ram_ok && spill_slot_to_disk_async(s, slot_idx)) return true;

        DiskConversationSnapshot direct;
        direct.tokens = std::move(cut_seq);
        direct.prompt_tokens = std::min(s.prompt, end);
        direct.row_bytes = rb;
        direct.state_bytes = sb;
        std::vector<size_t> keep_idx;
        for (size_t i = 0; i < s.marks.size(); ++i) {
            if (s.marks[i].pos <= end) keep_idx.push_back(i);
        }
        const size_t max_cps = (size_t) (1 + kDiskTurnStates);
        if (keep_idx.size() > max_cps) {
            std::vector<size_t> pruned;
            pruned.push_back(keep_idx.front());
            const size_t start = keep_idx.size() - (size_t) kDiskTurnStates;
            for (size_t k = std::max<size_t>(start, 1); k < keep_idx.size(); ++k) pruned.push_back(keep_idx[k]);
            keep_idx = std::move(pruned);
        }
        for (size_t i = 0; i < keep_idx.size(); ++i) {
            const Checkpoint& m = s.marks[keep_idx[i]];
            const uint8_t* p = m.state ? m.state->data() : nullptr;
            if (!p) return false;
            direct.checkpoints.push_back({m.pos, i == 0, DiskByteSource::from_raw(p, sb)});
        }
        int64_t next_block_row = 0;
        for (const Rows& r : s.rows) {
            if (r.first >= end) break;
            const int64_t keep = std::min(r.keep, end - r.first);
            if (keep <= 0) continue;
            const uint8_t* p = r.blob ? r.blob->data() : nullptr;
            if (!p) return false;
            if (r.first == next_block_row && r.count == kDiskBlockCells && keep == kDiskBlockCells) {
                const int64_t b = next_block_row / kDiskBlockCells;
                const uint64_t pfx =
                    disk_prefix_key(direct.tokens.data(), (size_t) ((b + 1) * kDiskBlockCells), disk_->identity());
                if ((size_t) b < s.disk_blocks.size() && s.disk_blocks[(size_t) b].first == pfx &&
                    disk_->has_block(s.disk_blocks[(size_t) b].second)) {
                    direct.blocks.push_back({b, s.disk_blocks[(size_t) b].second, {}});
                } else {
                    direct.blocks.push_back({b, 0, DiskByteSource::from_raw(p, (uint64_t) kDiskBlockCells * rb)});
                }
                next_block_row += kDiskBlockCells;
            } else {
                direct.tail_spans.push_back(
                    {r.first, r.count, keep, DiskByteSource::from_raw(p, (uint64_t) r.count * rb)});
                next_block_row = -1;
            }
        }
        if (!disk_->may_take(direct.estimated_bytes())) return false;
        const Clock::time_point t0 = Clock::now();
        std::string err;
        if (disk_->write(direct, err)) {
            say_disk("parked", end, t0, slots_.size(), " (disk, flush)");
            return true;
        }
        return false;
    }

    bool flush_parked_to_disk_store_locked(size_t idx) {
        if (idx >= slots_.size()) return false;
        return flush_ram_slot_to_disk_store_locked(slots_[idx], idx);
    }

    // Read-only flush of a completed VRAM sequence currently bound on `e_` (either `cur_` with
    // `opt_slot = &cur()`, or an idle `--batch` slot `1..batch` with `opt_slot = nullptr`) into
    // the `.bcs` DiskConversationStore without mutating live VRAM or `cur_`.
    bool flush_bound_to_disk_store_locked(const std::vector<int32_t>& tokens, int64_t prompt_tokens,
                                          const Slot* opt_slot) {
        if (!disk_ || !disk_->enabled()) return false;
        const size_t rb = e_.row_bytes(), sb = e_.state_bytes();
        if (rb == 0 || sb == 0) return false;
        const int64_t n = (int64_t) tokens.size();
        const int64_t min_tok = std::max<int64_t>(o_.disk_min_tokens, 1);
        if (n < min_tok) return false;

        bool eng_at_n = true;
        if constexpr (requires(const E& e) { e.pos(); }) {
            eng_at_n = (e_.pos() == n);
        }
        int64_t end = n;
        bool need_live_end_state = true;
        if (opt_slot != nullptr) {
            if (at_end(*opt_slot)) {
                end = n;
                need_live_end_state = false;
            } else if (!eng_at_n) {
                if (opt_slot->marks.empty()) return false;
                end = opt_slot->marks.back().pos;
                if (end < min_tok) return false;
                need_live_end_state = false;
            }
        } else if (!eng_at_n) {
            return false;
        }
        for (int64_t i = 0; i < end; ++i)
            if (tokens[(size_t) i] < 0) return false;

        // If every row [0..end) and checkpoint at `end` are already in RAM, flush purely from RAM
        // without touching `e_` (safe even when `e_.pos() < end`).
        if (opt_slot != nullptr && !need_live_end_state && rows_cover_from_zero(*opt_slot, end)) {
            return flush_ram_slot_to_disk_store_locked(*opt_slot, cur_);
        }

        // Any path below may call `e_.save_rows()` up to `end`; strictly reject stale/truncated VRAM!
        if constexpr (requires(const E& e) { e.pos(); }) {
            if (e_.pos() < end) return false;
        }

        std::vector<int32_t> cut_tokens(tokens.begin(), tokens.begin() + (std::ptrdiff_t) end);
        if (disk_->holds(cut_tokens)) return true;

        if constexpr (detail::HasPrepareSaveRows<E>::value) {
            if (!e_.prepare_save_rows(end)) return false;
        }

        const int64_t nb = end / kDiskBlockCells;
        const int64_t tail_from = nb * kDiskBlockCells;
        const int64_t tail_n = end - tail_from;
        const uint64_t qcap = disk_queue_cap();

        const auto align4k = [](uint64_t v) -> uint64_t { return (v + kDiskAlign - 1) / kDiskAlign * kDiskAlign; };
        const size_t raw_cp_count = (opt_slot ? opt_slot->marks.size() : 0) + (need_live_end_state ? 1 : 0);
        const size_t kept_cp_count = std::min<size_t>(std::max<size_t>(raw_cp_count, 1), (size_t) (1 + kDiskTurnStates));
        const uint64_t est_disk =
            kDiskAlign * 4 + (uint64_t) end * sizeof(int32_t) +
            (uint64_t) kept_cp_count * (align4k(sb) + kDiskAlign * 3) +
            (uint64_t) nb * (align4k((uint64_t) kDiskBlockCells * rb) + kDiskAlign * 3) +
            (tail_n > 0 ? align4k((uint64_t) tail_n * rb) : 0);
        const Clock::time_point t0 = Clock::now();
        if (!disk_->may_take(est_disk)) {
            say("skipped", end, t0, slots_.size(), " (disk flush budget/space)");
            return false;
        }

        std::shared_ptr<std::vector<uint8_t>> end_state_vec;
        if (need_live_end_state) {
            end_state_vec = std::make_shared<std::vector<uint8_t>>(sb);
            e_.save_state(end_state_vec->data());
        }

        auto append_checkpoints = [&](DiskConversationSnapshot& snap, bool detach_blobs) -> bool {
            if (opt_slot != nullptr) {
                std::vector<size_t> keep_idx;
                for (size_t i = 0; i < opt_slot->marks.size(); ++i) {
                    if (opt_slot->marks[i].pos <= end) keep_idx.push_back(i);
                }
                const size_t max_cps = (size_t) (1 + kDiskTurnStates);
                const size_t extra =
                    (need_live_end_state && (keep_idx.empty() || opt_slot->marks[keep_idx.back()].pos < end)) ? 1 : 0;
                if (keep_idx.size() + extra > max_cps) {
                    std::vector<size_t> pruned;
                    pruned.push_back(keep_idx.front());
                    const size_t keep_tail = max_cps > 1 + extra ? (max_cps - 1 - extra) : 0;
                    const size_t start = keep_idx.size() > keep_tail ? keep_idx.size() - keep_tail : 1;
                    for (size_t k = std::max<size_t>(start, 1); k < keep_idx.size(); ++k) {
                        pruned.push_back(keep_idx[k]);
                    }
                    keep_idx = std::move(pruned);
                }
                for (size_t i = 0; i < keep_idx.size(); ++i) {
                    const Checkpoint& m = opt_slot->marks[keep_idx[i]];
                    DiskByteSource bs;
                    if (detach_blobs) {
                        bs = detach_blob(m.state);
                    } else if (m.state && m.state->data()) {
                        bs = DiskByteSource::from_raw(m.state->data(), sb);
                    }
                    if (!bs.read) return false;
                    snap.checkpoints.push_back({m.pos, i == 0, std::move(bs)});
                }
            }
            if (need_live_end_state && (snap.checkpoints.empty() || snap.checkpoints.back().pos < end)) {
                snap.checkpoints.push_back(
                    {end, snap.checkpoints.empty(), DiskByteSource::from_vector(end_state_vec)});
            }
            return !snap.checkpoints.empty() && snap.checkpoints.back().pos == end;
        };

        auto find_ram_block = [&](int64_t block_idx) -> const Rows* {
            if (!opt_slot) return nullptr;
            const int64_t row0 = block_idx * kDiskBlockCells;
            for (const Rows& r : opt_slot->rows) {
                if (r.first == row0 && r.count == kDiskBlockCells && r.keep == kDiskBlockCells) return &r;
            }
            return nullptr;
        };

        // 1. Try fast non-blocking async queue first when host RAM admission allows (avoid multi-GiB RAM spikes
        //    on tight hosts by falling straight through to the single-4096-cell streamed direct write below).
        for (int pass = 0; pass < 2; ++pass) {
            uint64_t ram_need = (uint64_t) end * sizeof(int32_t) + (uint64_t) kept_cp_count * sb +
                                (uint64_t) tail_n * rb;
            std::vector<uint64_t> reuse_keys((size_t) nb, 0);
            for (int64_t b = 0; b < nb; ++b) {
                if (pass == 0 && opt_slot && (size_t) b < opt_slot->disk_blocks.size()) {
                    const uint64_t pfx =
                        disk_prefix_key(cut_tokens.data(), (size_t) ((b + 1) * kDiskBlockCells), disk_->identity());
                    if (opt_slot->disk_blocks[(size_t) b].first == pfx &&
                        disk_->has_block(opt_slot->disk_blocks[(size_t) b].second)) {
                        reuse_keys[(size_t) b] = opt_slot->disk_blocks[(size_t) b].second;
                        continue;
                    }
                }
                ram_need += (uint64_t) kDiskBlockCells * rb;
            }
            bool async_ram_ok = disk_->takes(ram_need, qcap);
            if (async_ram_ok && o_.admit && !o_.admit((size_t) std::min<uint64_t>(ram_need, SIZE_MAX))) {
                async_ram_ok = false;
            }
            if (async_ram_ok && o_.available) {
                if (const auto avail = o_.available(); avail && ram_need >= *avail) async_ram_ok = false;
            }
            if (!async_ram_ok) break;

            DiskConversationSnapshot snap;
            snap.tokens = cut_tokens;
            snap.prompt_tokens = std::min(prompt_tokens, end);
            snap.row_bytes = rb;
            snap.state_bytes = sb;
            if (!append_checkpoints(snap, /*detach_blobs=*/true)) break;

            bool ok_blocks = true;
            snap.blocks.reserve((size_t) nb);
            for (int64_t b = 0; b < nb; ++b) {
                if (reuse_keys[(size_t) b] != 0) {
                    snap.blocks.push_back({b, reuse_keys[(size_t) b], {}});
                    continue;
                }
                if (const Rows* rr = find_ram_block(b)) {
                    DiskByteSource bs = detach_blob(rr->blob);
                    if (!bs.read) {
                        ok_blocks = false;
                        break;
                    }
                    snap.blocks.push_back({b, 0, std::move(bs)});
                } else {
                    auto buf = acquire_disk_buf((size_t) kDiskBlockCells * rb);
                    if (!buf) {
                        ok_blocks = false;
                        break;
                    }
                    e_.save_rows(b * kDiskBlockCells, kDiskBlockCells, buf->data());
                    snap.blocks.push_back({b, 0, DiskByteSource::from_buffer(std::move(buf))});
                }
            }
            if (!ok_blocks) break;
            if (tail_n > 0) {
                auto tbuf = acquire_disk_buf((size_t) tail_n * rb);
                if (!tbuf) break;
                e_.save_rows(tail_from, tail_n, tbuf->data());
                snap.tail_spans.push_back({tail_from, tail_n, tail_n, DiskByteSource::from_buffer(std::move(tbuf))});
            }
            if (disk_->put(std::move(snap), qcap)) {
                say_disk("parked", end, t0, slots_.size(), " (disk, flush async)");
                return true;
            }
            if (pass == 0 && (!opt_slot || opt_slot->disk_blocks.empty())) break;
        }

        // 2. Fallback: streamed direct write using a single reusable 4096-cell staging buffer.
        if (!disk_->may_take(est_disk)) return false;
        DiskConversationSnapshot direct;
        direct.tokens = std::move(cut_tokens);
        direct.prompt_tokens = std::min(prompt_tokens, end);
        direct.row_bytes = rb;
        direct.state_bytes = sb;
        if (!append_checkpoints(direct, /*detach_blobs=*/false)) return false;

        auto single_stage = std::make_shared<DiskHostBuffer>(
            (size_t) std::max<int64_t>(nb > 0 ? kDiskBlockCells : 0, tail_n) * rb, false);
        if (!single_stage->ptr && (nb > 0 || tail_n > 0)) return false;
        auto staged_from = std::make_shared<int64_t>(-1);
        auto make_engine_source = [&](int64_t row_first, int64_t row_count) -> DiskByteSource {
            DiskByteSource bs;
            bs.size = (uint64_t) row_count * rb;
            bs.read = [this, single_stage, staged_from, row_first, row_count, rb](uint64_t off, uint8_t* dst,
                                                                                  uint64_t len_b) -> bool {
                if (*staged_from != row_first) {
                    e_.save_rows(row_first, row_count, single_stage->data());
                    *staged_from = row_first;
                }
                const uint64_t total = (uint64_t) row_count * rb;
                if (off > total || len_b > total - off) return false;
                if (len_b > 0) std::memcpy(dst, single_stage->data() + off, (size_t) len_b);
                return true;
            };
            return bs;
        };
        for (int64_t b = 0; b < nb; ++b) {
            direct.blocks.push_back({b, 0, make_engine_source(b * kDiskBlockCells, kDiskBlockCells)});
        }
        if (tail_n > 0) {
            direct.tail_spans.push_back({tail_from, tail_n, tail_n, make_engine_source(tail_from, tail_n)});
        }
        std::string err;
        if (disk_->write(direct, err)) {
            say_disk("parked", end, t0, slots_.size(), " (disk, flush streamed)");
            return true;
        }
        return false;
    }

    int64_t restore_from_disk(const DiskMatch& dm) {
        const Clock::time_point t0 = Clock::now();
        if (!ephemeral_guard_) disk_->touch(dm);
        if (multi_gpu_enabled()) {
            const auto [s_idx, phys] = acquire_gpu_slot_for_new_conv(slots_.size());
            if (phys < 0) return -1;
            cur_ = s_idx;
            bind_seq(phys);
        } else if (!cur().seq.empty()) {
            if (park(slots_.size(), nullptr, true)) {
                const size_t old = cur_;
                detach_gpu_from_slot(old);
                cur_ = take(old);
                attach_gpu_to_slot(cur_, active_seq_);
            } else if (ephemeral_refused_) {
                return -1;
            }
        }
        if (ephemeral_guard_) disk_->touch(dm);
        clear_slot_keep_gpu(cur_);
        e_.reset();

        DiskRestoreResult res;
        std::string err;
        std::string load_err;
        const bool ok = disk_->load_streamed(
            dm, res,
            [&](int64_t from, int64_t count, int64_t first, int64_t n, const uint8_t* data) -> bool {
                try {
                    e_.load_rows(data, from, count, first, n);
                    return true;
                } catch (const std::exception& e) {
                    if (o_.recoverable_load_error && o_.recoverable_load_error(e)) {
                        load_err = e.what();
                        return false;
                    }
                    throw;
                }
            },
            err);
        if (!ok || res.match_state.size() != e_.state_bytes()) {
            e_.reset();
            const std::string& msg = !load_err.empty() ? load_err : err;
            if (o_.log && !msg.empty()) std::fprintf(o_.log, "strata-poly: %s\n", msg.c_str());
            return 0;
        }
        e_.load_state(res.match_state.data(), dm.tokens);

        Slot in;
        in.seq = std::move(res.tokens);
        in.prompt = res.prompt_tokens;
        in.stamp = clock_;
        if (o_.checkpoints >= 1) {
            for (const auto& cp : res.checkpoints) {
                if (cp.state.size() != e_.state_bytes()) continue;
                const BlobPtr b = blob(e_.state_bytes());
                if (!b) continue;
                std::memcpy(b->data(), cp.state.data(), e_.state_bytes());
                in.marks.push_back({cp.pos, b});
            }
            if (in.marks.empty() || in.marks.back().pos != dm.tokens) {
                const BlobPtr b = blob(e_.state_bytes());
                if (b) {
                    std::memcpy(b->data(), res.match_state.data(), e_.state_bytes());
                    in.marks.push_back({dm.tokens, b});
                }
            }
            while (in.marks.size() > (size_t) o_.checkpoints) {
                std::vector<int64_t> pos;
                for (const Checkpoint& m : in.marks) pos.push_back(m.pos);
                in.marks.erase(in.marks.begin() + (std::ptrdiff_t) drop_of(pos));
            }
        }
        for (const auto& blk : res.blocks) {
            if ((size_t) blk.block_index == in.disk_blocks.size()) {
                in.disk_blocks.emplace_back(blk.prefix_key, blk.content_key);
            }
        }
        assign_slot_keep_gpu(cur_, std::move(in));
        cur_fresh_ = true;
        say_disk("restored", dm.tokens, t0, slots_.size(), " (disk)");
        return dm.tokens;
    }
#endif

    bool slot_persisted_on_disk_locked(const Slot& s) const {
        if (s.seq.empty()) return false;
        const int64_t end = s.marks.empty() ? len(s) : s.marks.back().pos;
        if (end <= 0 || end > (int64_t) s.seq.size()) return false;
#if STRATA_POLY_HAVE_DISK_STORE
        if (disk_ && disk_->enabled()) {
            std::vector<int32_t> cut_seq(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) end);
            if (disk_->holds_durable(cut_seq)) return true;
        }
#endif
        for (const DiskConvEntry& d : disk_convs_) {
            if (d.pending) continue;
            if ((int64_t) d.seq.size() >= end &&
                std::equal(s.seq.begin(), s.seq.begin() + (std::ptrdiff_t) end, d.seq.begin())) {
                return true;
            }
        }
        return false;
    }

    E& e_;
    CacheOptions o_;
    mutable std::recursive_mutex m_;
    std::vector<Slot> slots_;           // the current conversation and the parked ones
    std::vector<PinnedEntry> pinned_;   // named & anonymous pinned prefixes beside them, never pushed out by chats
    std::vector<PinnedEntry> auto_prefixes_;   // Spill-backed auto-captured shared prefixes, LRU-managed independently
    std::vector<DiskConvEntry> disk_convs_;    // Dehydrated disk-backed parked conversations (metadata only in RAM)
    static constexpr int64_t kProtectedLongTokens = 8192;
    size_t cur_ = 0;
    bool cur_fresh_ = false;                // true only when the latest resume() created a fresh cur_ slot
    bool ephemeral_guard_ = false;          // true during resume(..., /*ephemeral=*/true)
    bool ephemeral_refused_ = false;        // set when ephemeral_guard_ refuses an eviction/drop/spill
    uint64_t clock_ = 0;
    uint64_t next_lineage_ = 0;
    size_t evictions_ = 0;
    size_t disk_spills_ = 0;
    size_t disk_restores_ = 0;
    std::vector<Checkpoint> due_;   // inside()'s checkpoints, until read() makes them the conversation's
    std::vector<int64_t> after_;    // where the conversation's checkpoints are once that read is done
    int64_t turn_ = -1;             // turn_at()'s place in the prompt being read; -1: none
#if STRATA_POLY_HAVE_DISK_STORE
    std::unique_ptr<DiskConversationStore> disk_;
    std::unique_ptr<PrefaultPool> prefault_;
#endif
    template <class T>
    struct ScopedValueGuard {
        T& target;
        T prev;
        ScopedValueGuard(T& t, T val) noexcept : target(t), prev(t) { target = val; }
        ~ScopedValueGuard() noexcept { target = prev; }
        ScopedValueGuard(const ScopedValueGuard&) = delete;
        ScopedValueGuard& operator=(const ScopedValueGuard&) = delete;
    };
    void prune_empty_auto_prefixes_locked(std::vector<bool>* skip_auto = nullptr) noexcept {
        if (!deferred_auto_prune_) return;
        deferred_auto_prune_ = false;
        size_t write = 0;
        for (size_t read = 0; read < auto_prefixes_.size(); ++read) {
            const PinnedEntry& p = auto_prefixes_[read];
            if (p.disk_path.empty() && p.slot.seq.empty() && p.cow_id == 0 && p.slot.kv_cow_id == 0) continue;
            if (write != read) {
                auto_prefixes_[write] = std::move(auto_prefixes_[read]);
                if (skip_auto && read < skip_auto->size() && write < skip_auto->size()) {
                    (*skip_auto)[write] = (*skip_auto)[read];
                }
            }
            ++write;
        }
        auto_prefixes_.resize(write);
        if (skip_auto && skip_auto->size() > write) skip_auto->resize(write);
    }
    struct AutoPrefixPruneGuard {
        Conversations& self;
        std::vector<bool>* skip_auto;
        bool prev;
        explicit AutoPrefixPruneGuard(Conversations& s, std::vector<bool>* skip = nullptr) noexcept
            : self(s), skip_auto(skip), prev(s.defer_auto_erase_) {
            self.defer_auto_erase_ = true;
        }
        ~AutoPrefixPruneGuard() noexcept {
            self.defer_auto_erase_ = prev;
            if (!prev) self.prune_empty_auto_prefixes_locked(skip_auto);
        }
        AutoPrefixPruneGuard(const AutoPrefixPruneGuard&) = delete;
        AutoPrefixPruneGuard& operator=(const AutoPrefixPruneGuard&) = delete;
    };

    int64_t prefix_ = -1;           // prefix_at()'s place in the prompt being read; -1: none
    int64_t fork_ = -1;             // dynamic Radix fork-point checkpoint armed by resume(); -1: none
    int64_t reused_branch_ = -1;    // slots_ checkpoint branched/reused by resume() for hot-node promotion; -1: none
    int64_t tail_mark_ = -1;        // fine-grained Radix tail checkpoint (< prompt_end - 1) armed by resume(); -1: none
    int64_t tail_every_ = -1;       // nearest every-aligned checkpoint (< prompt_end - 1) protected with tail_mark_; -1: none
    bool suppress_every_ = false;   // single-pack BCO co-read: suppress periodic every/tail splits for this request only
    std::vector<int64_t> extra_marks_;  // explicit client breakpoints from extra_marks(); empty when none
    ResumeTrace last_trace_{};
    size_t loading_slot_ = SIZE_MAX;          // slot index currently being restored via e_.load_rows()
    size_t loading_auto_prefix_ = SIZE_MAX;   // auto_prefixes_ index currently being restored via from_pinned()
    bool cur_parked_for_switch_ = false;      // true during enter()'s post-park load_rows() window
    bool defer_auto_erase_ = false;           // true while resume() holds auto_prefixes_ refs/indices across engine calls
    bool deferred_auto_prune_ = false;        // true when Stage 3 cleared RAM-only auto_prefixes_ entries in place
    int kv_reclaim_suppressed_ = 0;           // > 0 while transactional ephemeral turn suppresses evict_for_kv_growth()
    std::vector<uint64_t> pending_cow_releases_;     // BasinKV CoW snapshot IDs deferred from evict_for_kv_growth()
    std::vector<uint64_t> pending_kv_cow_releases_;  // Metal KV CoW slab IDs deferred from evict_for_kv_growth()
    int max_gpu_seqs_ = 1;
    int gpu_resident_max_ = 1;
    std::vector<size_t> seq_owner_;           // physical gpu_seq -> owning index in slots_ (or slots_.size() if FREE)
    int active_seq_ = 0;
    int64_t last_resumed_yielded_unread_ = 0;
    bool reclaiming_gpu_kv_ = false;
    int protected_gpu_seq_ = -1;
};

}  // namespace strata::poly
