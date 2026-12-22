// src/poly/basinkv_paged.hpp - model-side glue for the opt-in paged shared BasinKV cold pool
// (--basinkv-pool-mib / --basinkv-paged), shared by Qwen35 and Qwen4.
#pragma once

#include "basinkv.hpp"
#include "engine.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace strata::poly {

/// The model's shared cold-block store, or nullptr when the paged pool is off (the default).
inline std::shared_ptr<BasinKvBlockStore> basinkv_make_store(const BasinKvConfig& cfg, int n_seqs, int64_t pool_mib,
                                                             const char* model) {
    if (pool_mib == 0) return nullptr;
    std::shared_ptr<BasinKvBlockStore> store = BasinKvBlockStore::create(cfg, n_seqs, pool_mib);
    const int32_t one_seq_floor = cfg.n_layers * std::min(cfg.max_blocks(), cfg.resident_blocks() + 4);
    std::fprintf(stderr,
                 "strata-poly: %s BasinKV paged cold pool: %d blocks of %zu B (%.1f MiB) shared by %d sequence(s)\n",
                 model, store->capacity_blocks(), cfg.phys_block_bytes(),
                 (double) store->host_bytes() / (1024.0 * 1024.0), n_seqs);
    if ((int64_t) store->capacity_blocks() < (int64_t) n_seqs * one_seq_floor)
        std::fprintf(stderr,
                     "strata-poly: warning: the BasinKV paged pool (%d blocks) is below %d sequences x %d blocks; "
                     "long answers on several sequences at once may end early (raise --basinkv-pool-mib)\n",
                     store->capacity_blocks(), n_seqs, one_seq_floor);
    return store;
}

/// store->reserve() for work on the sequences `mine`. Blocks lost by other sequences, found before anything changed,
/// are not this work's failure: they are put aside for the server (BasinKvBlockStore::take_lost()) and the reserve
/// is tried again once.
inline void basinkv_reserve_for(BasinKvBlockStore* store, const std::vector<int32_t>& mine, int32_t blocks,
                                void* stream) {
    for (int attempt = 0;; ++attempt) {
        try {
            store->reserve(blocks, stream);
            return;
        } catch (const BasinKvBlockLost& e) {
            bool ours = false;
            for (int32_t q : e.seqs) ours = ours || std::find(mine.begin(), mine.end(), q) != mine.end();
            if (ours || !e.before_change || attempt > 0) throw;
            store->defer_lost(e.seqs);
        }
    }
}

/// Engine::reserve_cold() for a model whose per-sequence pools share `store`. pos_of(s) is the sequence's
/// position: the promise covers every layer's writes up to pos + tokens, a lagging layer (MTP) included.
template <class PoolOf, class PosOf>
void basinkv_reserve_cold(BasinKvBlockStore* store, PoolOf&& pool_of, PosOf&& pos_of, const int* seqs,
                          const int* tokens, int n, void* stream) {
    if (!store || n <= 0) return;
    auto compute_need = [&]() -> int32_t {
        int64_t need = 0;
        for (int i = 0; i < n; ++i)
            if (const BasinKvPool* p = pool_of(seqs[i])) {
                const int64_t end = std::min<int64_t>((int64_t) pos_of(seqs[i]) + std::max(0, tokens[i]), INT32_MAX);
                need += p->blocks_needed_to((int32_t) end);
            }
        return (int32_t) std::min<int64_t>(need, INT32_MAX);
    };
    const int32_t fast_need = compute_need();
    try {
        // Fast path: stay zero-sync during uninterrupted CUDA Graph decode while the conservative
        // promise fits in the cached free count (still enters the fallback if any block was lost).
        store->reserve(fast_need, stream, /*allow_sync=*/false);
        return;
    } catch (const BasinKvPoolExhausted&) {
        // Stale device-ahead host lengths (CUDA Graph decode) can over-estimate `blocks_needed_to()`.
        // Sync only this op's pools so exact host lengths are visible before the synchronizing reserve.
        for (int i = 0; i < n; ++i)
            if (BasinKvPool* p = pool_of(seqs[i])) p->sync_host_state(stream);
    }
    std::vector<int32_t> mine(seqs, seqs + n);
    try {
#if !defined(STRATA_GPU_METAL)
        std::vector<BasinKvPool*> pools;
        std::vector<int32_t> ends;
        pools.reserve((size_t) n);
        ends.reserve((size_t) n);
        for (int i = 0; i < n; ++i)
            if (BasinKvPool* p = pool_of(seqs[i])) {
                pools.push_back(p);
                ends.push_back((int32_t) std::min<int64_t>((int64_t) pos_of(seqs[i]) + std::max(0, tokens[i]), INT32_MAX));
            }
        for (int attempt = 0;; ++attempt) {
            try {
                store->reserve_for_pools(pools, ends, stream);
                return;
            } catch (const BasinKvBlockLost& e) {
                bool ours = false;
                for (int32_t q : e.seqs) ours = ours || std::find(mine.begin(), mine.end(), q) != mine.end();
                if (ours || !e.before_change || attempt > 0) throw;
                store->defer_lost(e.seqs);
            }
        }
#else
        const int32_t exact_need = compute_need();
        // Called even when nothing is needed: it starts a new operation and reports a dropped block.
        basinkv_reserve_for(store, mine, exact_need, stream);
#endif
    } catch (const BasinKvPoolExhausted& e) {
        throw KvFull(std::string(e.what()) + "; existing rows are preserved");
    }
}

/// Promise the blocks for saving rows [0, end) of `pool`'s sequence; false when the pool cannot give them.
inline bool basinkv_prepare_save(BasinKvBlockStore* store, BasinKvPool* pool, int64_t end, void* stream) {
    if (!store || !pool || end <= 0) return true;
    const int32_t clamped_end = (int32_t) std::min<int64_t>(end, INT32_MAX);
    try {
        store->reserve(pool->blocks_needed_to(clamped_end), stream, /*allow_sync=*/false);
        return true;
    } catch (const BasinKvPoolExhausted&) {
        pool->sync_host_state(stream);
    }
    try {
#if !defined(STRATA_GPU_METAL)
        const std::vector<int32_t> mine = {pool->seq_tag()};
        const std::vector<BasinKvPool*> pools = {pool};
        const std::vector<int32_t> ends = {clamped_end};
        for (int attempt = 0;; ++attempt) {
            try {
                store->reserve_for_pools(pools, ends, stream);
                return true;
            } catch (const BasinKvBlockLost& e) {
                bool ours = false;
                for (int32_t q : e.seqs) ours = ours || std::find(mine.begin(), mine.end(), q) != mine.end();
                if (ours || !e.before_change || attempt > 0) throw;
                store->defer_lost(e.seqs);
            }
        }
#else
        basinkv_reserve_for(store, {pool->seq_tag()}, pool->blocks_needed_to(clamped_end), stream);
        return true;
#endif
    } catch (const BasinKvPoolExhausted&) {
        return false;
    }
}

/// Atomically preflight (and, on overwrite, pre-truncate) all layers before a multi-layer packed import
/// of rows [first, first + count) (plus optional MTP zero-padding on `pad_layer` up to `first`).
/// Throws KvFull before mutating any layer when the paged store cannot satisfy all layers together.
inline void basinkv_prepare_import(BasinKvBlockStore* store, BasinKvPool* pool, int64_t first, int64_t count,
                                   int32_t pad_layer, void* stream) {
    if (!store || !pool || count <= 0) return;
    const int64_t B = pool->config().block_size;
    const int64_t rounded_end = ((first + count + B - 1) / B) * B;
#if !defined(STRATA_GPU_METAL)
    const int32_t my_tag = pool->seq_tag();
    try {
        for (int attempt = 0;; ++attempt) {
            try {
                pool->preflight_import_all_layers((int32_t) first, (int32_t) count, pad_layer, stream);
                break;
            } catch (const BasinKvBlockLost& e) {
                const bool ours = std::find(e.seqs.begin(), e.seqs.end(), my_tag) != e.seqs.end();
                if (ours || !e.before_change || attempt > 0) throw;
                store->defer_lost(e.seqs);
            }
        }
    } catch (const BasinKvPoolExhausted& e) {
        throw KvFull(std::string(e.what()) + "; existing rows are preserved");
    }
    // Preflight passed across all layers: truncate any layer beyond `first` up front so blocks
    // freed by later layers are immediately available when earlier layers import.
    for (int32_t l = 0; l < pool->config().n_layers; ++l) {
        if (pool->seq_len(l) > (int32_t) first) pool->truncate_layer(l, (int32_t) first, stream);
    }
    (void) rounded_end;
#else
    (void) rounded_end;
    const BasinKvConfig& cfg = pool->config();
    const int32_t L = cfg.n_layers;
    const int32_t M = cfg.max_blocks();
    if (first < 0 || first > cfg.max_seq_len || count > cfg.max_seq_len - first)
        throw std::out_of_range("BasinKV: import exceeds max_seq_len");
    pool->sync_host_state(stream);
    const int32_t first_i = (int32_t) first;
    const int32_t b1 = std::min<int32_t>(M, (int32_t) ((first + count - 1) / B + 1));
    for (int32_t l = 0; l < L; ++l) {
        if (l != pad_layer && first_i > pool->seq_len(l))
            throw std::invalid_argument("BasinKV: non-contiguous packed import (first > seq_len)");
    }
    const BasinKvBlockStore::Accounting acc = store->verify(stream);
    // Report any previously or just-completed lost block before inspecting or mutating state.
    if (acc.oom_flag) basinkv_reserve_for(store, {pool->seq_tag()}, 0, stream);

    // Excess references across the store bound how many distinct mapped blocks in this pool can have
    // refcount >= 2 (pigeonhole): credits exclusively owned drops/reuses even when unrelated blocks are shared.
    const int64_t excess_refs = std::max<int64_t>(0, (int64_t) acc.total_refs - (int64_t) acc.used_blocks);

    struct TruncItem {
        int32_t layer;
        int64_t mapped_freed;
        bool    unmapped_pending = false;
    };
    struct RetainedItem {
        int32_t layer;
        int32_t phys;   // -1 if unmapped (always allocates 1), >= 0 if mapped (only allocates if shared)
    };
    std::vector<TruncItem>    phase1_no_pending;         // truncations without pending-tail flush
    std::vector<TruncItem>    phase2_pending_released;   // pending tail flushed then immediately released (pblk >= keep)
    std::vector<RetainedItem> phase3_pending_retained;   // pending tail flushed AND retained (pblk < keep)

    std::unordered_set<int32_t> keep_phys;
    std::unordered_set<int32_t> drop_phys;
    std::vector<int32_t> bt;
    int64_t import_unmapped = 0;
    int64_t import_pending_non_trunc = 0;
    int64_t import_mapped_kept = 0;

    for (int32_t l = 0; l < L; ++l) {
        const int32_t sl = pool->seq_len(l);
        pool->read_block_table(l, bt, stream);
        const int32_t pblk = (sl > 0 && (sl % B) == 0) ? (int32_t) (sl / B - 1) : -1;
        // Metal's truncate_layer() / import_rows_packed() calls ensure_completed_tail_flushed() when
        // sl > 0 && sl % B == 0: if bt[pblk] < 0 it must allocate 1 block; if bt[pblk] >= 0 and
        // excess_refs > 0, pblk could be unflushed and shared, so treat as may_pending.
        const bool unmapped_pending = (pblk >= 0 && pblk < M && bt[(size_t) pblk] < 0);
        const bool may_pending = (pblk >= 0 && pblk < M) && (unmapped_pending || excess_refs > 0);
        if (first_i < sl) {
            const int32_t fb = (int32_t) (first / B);
            int32_t trunc_keep = 0;
            if (first_i > 0) {
                const bool fb_mapped = (fb < M && bt[(size_t) fb] >= 0) || (may_pending && pblk == fb);
                trunc_keep = ((first % B) != 0 && fb_mapped) ? (fb + 1) : fb;
            }
            int64_t layer_dropped = 0;
            for (int32_t b = trunc_keep; b < M; ++b) {
                const int32_t phys = bt[(size_t) b];
                if (phys >= 0 && drop_phys.insert(phys).second) ++layer_dropped;
            }
            const bool retained_pending = may_pending && (pblk < trunc_keep);
            if (retained_pending) {
                phase3_pending_retained.push_back({l, bt[(size_t) pblk]});
            } else if (may_pending) {
                phase2_pending_released.push_back({l, layer_dropped, unmapped_pending});
            } else {
                phase1_no_pending.push_back({l, layer_dropped, false});
            }
            for (int32_t b = fb; b < b1; ++b) {
                if (retained_pending && b == pblk) {
                    // Phase 3 accounts for pblk once (unconditionally if unmapped, else bounded by rem_excess).
                    continue;
                }
                const int32_t phys = (b < trunc_keep) ? bt[(size_t) b] : -1;
                if (phys < 0) {
                    ++import_unmapped;
                } else {
                    ++import_mapped_kept;
                    keep_phys.insert(phys);
                }
            }
        } else if (first_i == sl) {
            if (unmapped_pending) {
                ++import_pending_non_trunc;
            } else if (may_pending && pblk >= 0 && pblk < M && bt[(size_t) pblk] >= 0) {
                ++import_mapped_kept;
                keep_phys.insert(bt[(size_t) pblk]);
            }
            for (int32_t b = (int32_t) (first / B); b < b1; ++b) {
                const int32_t phys = bt[(size_t) b];
                if (phys < 0) {
                    ++import_unmapped;
                } else {
                    ++import_mapped_kept;
                    keep_phys.insert(phys);
                }
            }
        } else {
            // l == pad_layer && sl < first_i
            const int32_t b0 = unmapped_pending ? (int32_t) (sl / B - 1) : (int32_t) (sl / B);
            if (!unmapped_pending && may_pending && pblk >= 0 && pblk < b0 && bt[(size_t) pblk] >= 0) {
                ++import_mapped_kept;
                keep_phys.insert(bt[(size_t) pblk]);
            }
            for (int32_t b = std::clamp<int32_t>(b0, 0, M); b < b1; ++b) {
                const int32_t phys = bt[(size_t) b];
                if (phys < 0) {
                    ++import_unmapped;
                } else {
                    ++import_mapped_kept;
                    keep_phys.insert(phys);
                }
            }
        }
    }

    // Worst-case cumulative free-block simulation across Phase 1 -> Phase 2 -> Phase 3 -> Phase 4 (import).
    // Assigning `excess_refs` to earliest-freed blocks first maximizes peak deficit (-min_delta).
    int64_t rem_excess = excess_refs;
    std::unordered_set<int32_t> retained_phys;
    for (const RetainedItem& r : phase3_pending_retained)
        if (r.phys >= 0) retained_phys.insert(r.phys);
    int64_t rem_overlap = 0;
    for (int32_t p : drop_phys)
        if (keep_phys.count(p) || retained_phys.count(p)) ++rem_overlap;
    auto consume_freed = [&](int64_t raw_freed) -> int64_t {
        const int64_t ov = std::min(raw_freed, rem_overlap);
        rem_overlap -= ov;
        const int64_t non_ov = raw_freed - ov;
        const int64_t shared = std::min(non_ov, rem_excess);
        rem_excess -= shared;
        return non_ov - shared;
    };

    int64_t delta = 0;
    int64_t min_delta = 0;
    for (const TruncItem& it : phase1_no_pending) {
        delta += consume_freed(it.mapped_freed);
    }
    for (const TruncItem& it : phase2_pending_released) {
        if (it.unmapped_pending || rem_excess > 0) min_delta = std::min(min_delta, delta - 1);
        delta += consume_freed(it.mapped_freed);
    }
    std::unordered_set<int32_t> seen_retained;
    for (const RetainedItem& it : phase3_pending_retained) {
        if (it.phys < 0) {
            delta -= 1;
        } else if (!seen_retained.insert(it.phys).second) {
            // Duplicate mapping of the same physical block inside this pool needs CoW.
            delta -= 1;
        } else if (rem_excess > 0) {
            --rem_excess;
            delta -= 1;
        }
        min_delta = std::min(min_delta, delta);
    }
    const int64_t dup_kept = std::max<int64_t>(0, import_mapped_kept - (int64_t) keep_phys.size());
    const int64_t shared_kept = std::min<int64_t>((int64_t) keep_phys.size(), rem_excess) + dup_kept;
    delta -= (import_unmapped + import_pending_non_trunc + shared_kept);
    min_delta = std::min(min_delta, delta);
    const int64_t reserve_need = std::max<int64_t>(0, -min_delta);

    try {
        basinkv_reserve_for(store, {pool->seq_tag()}, (int32_t) std::min<int64_t>(reserve_need, INT32_MAX), stream);
    } catch (const BasinKvPoolExhausted& e) {
        throw KvFull(std::string(e.what()) + "; existing rows are preserved");
    }
    // Execute truncations in the exact simulated order: releasing phases first, retaining pending layers last.
    for (const TruncItem& it : phase1_no_pending) pool->truncate_layer(it.layer, first_i, stream);
    for (const TruncItem& it : phase2_pending_released) pool->truncate_layer(it.layer, first_i, stream);
    for (const RetainedItem& it : phase3_pending_retained) pool->truncate_layer(it.layer, first_i, stream);
#endif
}

}  // namespace strata::poly
