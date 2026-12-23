// src/poly/ple_global_prefetch.hpp - Opt-in prompt-wide Qwen4 PLE deduplication,
// single-window ascending-LBA batching, bounded prompt-scoped heavy-hitter cache,
// and --ple-mmap batch dedup + offset-sort helpers.
//
// Default ON strictly on <= 18 GiB Metal Macs with --ple-direct (STRATA_PLE_GLOBAL_PREFETCH=0 rolls back);
// opt-in (STRATA_PLE_GLOBAL_PREFETCH=1) on > 18 GiB Macs, --ple-mmap, and CUDA/HIP/SYCL.
#pragma once

#include "metal_balanced_budget.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {

inline constexpr uint32_t kPleHotSlotBit = 0x80000000u;
inline constexpr int kPleDefaultPromptHotMib = 32;
inline constexpr int kPleMaxPromptHotMib = 512;

/// Parse a cross-platform boolean env value (`0/1/on/off/true/false`, unset/empty = false).
/// Throws `std::runtime_error` naming `name` on any invalid non-empty value.
inline bool parse_ple_bool_env(const char* raw, const char* name) {
    if (!raw || !*raw) return false;
    std::string s(raw);
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "0" || s == "false" || s == "off") return false;
    if (s == "1" || s == "true" || s == "on") return true;
    throw std::runtime_error(std::string("invalid ") + (name ? name : "env") +
                             " (expected 0/1/on/off/true/false): " + raw);
}

inline bool parse_ple_global_prefetch_env(const char* raw) {
    return parse_ple_bool_env(raw, "STRATA_PLE_GLOBAL_PREFETCH");
}

/// Hardware-tier whitelisted Metal auto-default for `--ple-direct` on `qwen4exp`:
/// activates ONLY on `<= 18 GiB` unified-memory Macs when neither CLI (`--ple-direct` / `--ple-mmap`)
/// nor `STRATA_PLE_DIRECT` explicitly configured the PLE I/O mode.
/// All `> 18 GiB` Macs and non-Metal backends return false (byte-identical to baseline).
inline bool should_metal_auto_ple_direct(bool is_metal, bool is_qwen4, int ple_direct_opt, bool ple_direct_explicit,
                                         const char* ple_direct_env, uint64_t host_ram_bytes) noexcept {
    if (!is_metal || !is_qwen4 || ple_direct_opt != 0 || ple_direct_explicit) return false;
    if (ple_direct_env && *ple_direct_env) return false;
    return host_ram_bytes > 0 && host_ram_bytes <= kMetal16GbTierMaxBytes;
}

/// Resolve effective `STRATA_PLE_GLOBAL_PREFETCH` setting:
/// - Explicit non-empty env value is strictly parsed and honored on every backend/tier (`0`/`1`/etc.; invalid throws).
/// - When unset/empty, defaults ON strictly on `<= 18 GiB` Metal Macs when direct PLE (`ple_direct`) is active;
///   defaults OFF everywhere else (`> 18 GiB` Macs, `--ple-mmap`, CUDA/HIP/SYCL).
inline bool resolve_ple_global_prefetch_env(const char* raw, bool is_metal, bool ple_direct,
                                            uint64_t host_ram_bytes) {
    if (raw && *raw) return parse_ple_global_prefetch_env(raw);
    return is_metal && ple_direct && host_ram_bytes > 0 && host_ram_bytes <= kMetal16GbTierMaxBytes;
}

/// Parse STRATA_PLE_PROMPT_HOT_MIB: integer in 0..512 (default 32 when unset/empty; 0 disables hot cache).
/// Throws `std::runtime_error` naming `STRATA_PLE_PROMPT_HOT_MIB` on invalid values.
inline int parse_ple_prompt_hot_mib_env(const char* raw) {
    if (!raw || !*raw) return kPleDefaultPromptHotMib;
    if (!std::isdigit((unsigned char) raw[0])) {
        throw std::runtime_error(
            std::string("invalid STRATA_PLE_PROMPT_HOT_MIB (expected integer 0..512): ") + raw);
    }
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || v > (unsigned long long) kPleMaxPromptHotMib) {
        throw std::runtime_error(
            std::string("invalid STRATA_PLE_PROMPT_HOT_MIB (expected integer 0..512): ") + raw);
    }
    return (int) v;
}

/// Read-only PLE hashing parameters matching Qwen4::prepare_ple() bit-for-bit.
struct PleHashConfig {
    int ngram = 3;
    int per_gram = 8;
    int n_heads = 0;
    int32_t eos = 0;
    uint64_t table_rows = 0;
    size_t row_bytes = 0;
    const uint64_t* mult = nullptr;
    const uint64_t* offsets = nullptr;
    const uint64_t* vocab_sizes = nullptr;

    bool valid() const noexcept {
        return ngram >= 2 && ngram <= 8 && per_gram >= 1 && n_heads == (ngram - 1) * per_gram &&
               row_bytes > 0 && mult != nullptr && offsets != nullptr && vocab_sizes != nullptr;
    }
};

/// Compute the `cfg.n_heads` PLE table row IDs for one token, matching Qwen4::prepare_ple()'s hash_token().
template <class GetPrev>
inline void ple_hash_token_rows(const PleHashConfig& cfg, int32_t tok0, GetPrev&& get_prev, uint32_t* out_rows) {
    int64_t ctx[8];
    ctx[0] = (int64_t) tok0;
    bool cut = false;
    for (int s = 1; s < cfg.ngram; ++s) {
        const int32_t pt = cut ? -1 : get_prev(s);
        cut = cut || pt < 0 || pt == cfg.eos;
        ctx[s] = cut ? (int64_t) cfg.eos : (int64_t) pt;
    }
    for (int ng = 2; ng <= cfg.ngram; ++ng) {
        uint64_t mixed = (uint64_t) ctx[0] * cfg.mult[0];
        for (int j = 1; j < ng; ++j) mixed ^= (uint64_t) ctx[j] * cfg.mult[(size_t) j];
        const int base = (ng - 2) * cfg.per_gram;
        for (int g = 0; g < cfg.per_gram; ++g) {
            const int h = base + g;
            out_rows[h] = (uint32_t) (mixed % cfg.vocab_sizes[(size_t) h] + cfg.offsets[(size_t) h]);
        }
    }
}

/// Maps a freshly loaded row in `PleWindowJob::raw` to its destination slot in `PlePromptHotCache::raw`.
struct PleHotFill {
    uint32_t raw_slot = 0;
    uint32_t hot_idx = 0;
};

/// One full read() window `[p0 .. p1)` pre-deduplicated and pre-indexed for O(1) dequantization.
struct PleWindowJob {
    int64_t p0 = 0;
    int64_t p1 = 0;
    int seq = -1;
    uint32_t ticket_id = 0;
    bool has_ticket = false;
    bool collected = false;
    std::array<int32_t, 8> prev_ctx = {-1, -1, -1, -1, -1, -1, -1, -1};  ///< prev_ctx[s - 1] = token at p0 - s
    std::vector<int32_t> tokens;                                         ///< normalized tokens for [p0 .. p1)
    std::vector<uint32_t> unique_rows;                                   ///< sorted ascending unique rows to fetch
    std::vector<uint32_t> tok_slots;   ///< [n * n_heads]: raw index, or (kPleHotSlotBit | hot_idx)
    std::vector<PleHotFill> hot_fills; ///< rows loaded by this window to copy into hot cache after collect()
    std::vector<uint8_t> raw;          ///< landing buffer for PleReader::issue() (unique_rows.size() * row_bytes)
    uint64_t hot_hit_refs = 0;
    uint64_t hot_hit_unique = 0;

    /// Check that the `ngram - 1` ring tokens preceding `sub_p0` match what was hashed for this window.
    template <size_t RingSize>
    bool matches_prev_ctx(int64_t sub_p0, const std::array<int32_t, RingSize>& rg, int ngram) const noexcept {
        if (sub_p0 < p0 || sub_p0 > p1) return false;
        for (int s = 1; s < ngram; ++s) {
            const int64_t pp = sub_p0 - s;
            if (pp < 0) continue;
            const int32_t expected = (pp >= p0) ? tokens[(size_t) (pp - p0)] : prev_ctx[(size_t) (p0 - pp - 1)];
            if (rg[(size_t) (pp & (int64_t) (RingSize - 1))] != expected) return false;
        }
        return true;
    }

    /// Check that `[sub_p0 .. sub_p0 + n)` is completely covered by this window with identical tokens & prefix ring.
    template <size_t RingSize>
    bool matches_slice(int cur_seq, int64_t sub_p0, const int32_t* norm_tokens, int n,
                       const std::array<int32_t, RingSize>& rg, int ngram) const noexcept {
        if (seq != cur_seq || sub_p0 < p0 || sub_p0 + n > p1) return false;
        if (!matches_prev_ctx(sub_p0, rg, ngram)) return false;
        const size_t off = (size_t) (sub_p0 - p0);
        for (int t = 0; t < n; ++t) {
            if (tokens[off + (size_t) t] != norm_tokens[t]) return false;
        }
        return true;
    }
};

/// Bounded prompt-scoped heavy-hitter cache holding rows that appear in >= 2 distinct prompt windows.
/// Allocated during `prompt_begins()` and completely freed (capacity == 0) in `on_end_read()` / `on_reset()` / `on_eval_abort()`.
struct PlePromptHotCache {
    std::vector<uint32_t> keys;   ///< sorted ascending heavy-hitter row IDs
    std::vector<uint8_t> ready;   ///< 1 once populated in `raw`, 0 before first window loads it
    std::vector<uint8_t> raw;     ///< keys.size() * row_bytes
    size_t row_bytes = 0;

    void clear_and_release() noexcept {
        std::vector<uint32_t>().swap(keys);
        std::vector<uint8_t>().swap(ready);
        std::vector<uint8_t>().swap(raw);
        row_bytes = 0;
    }

    size_t raw_capacity_bytes() const noexcept { return raw.capacity(); }

    /// Single-pass scan over all windows `[0 .. ceil(total_n / win_stride))` to find row IDs appearing
    /// in >= 2 distinct windows, capped at `max_hot_rows = (hot_mib << 20) / cfg.row_bytes`.
    void plan(const PleHashConfig& cfg, const int32_t* prompt_tokens, int64_t total_n, int64_t pos0,
              const std::array<int32_t, 8>& prev_ctx, int win_stride, int hot_mib) {
        if (!cfg.valid() || hot_mib <= 0) {
            clear_and_release();
            return;
        }
        const size_t max_hot_rows = (size_t(hot_mib) << 20) / cfg.row_bytes;
        plan_with_max_rows(cfg, prompt_tokens, total_n, pos0, prev_ctx, win_stride, max_hot_rows);
    }

    /// Single-pass heavy-hitter planner with an explicit row-count ceiling (used by `plan()` and unit tests).
    void plan_with_max_rows(const PleHashConfig& cfg, const int32_t* prompt_tokens, int64_t total_n, int64_t pos0,
                            const std::array<int32_t, 8>& prev_ctx, int win_stride, size_t max_hot_rows) {
        clear_and_release();
        if (!cfg.valid() || !prompt_tokens || total_n <= win_stride || win_stride <= 0 || max_hot_rows == 0) return;
        max_hot_rows = std::min<size_t>(max_hot_rows, (size_t) (kPleHotSlotBit - 1));

        // Open-addressed flat hash table tracking (row_id -> last_win_tag, distinct_window_count).
        // Avoids per-node heap allocations of std::unordered_map on 256K+ prompts.
        struct Slot {
            uint32_t key = 0xFFFFFFFFu;
            uint16_t last_win = 0;
            uint16_t win_count = 0;
        };
        constexpr uint32_t kEmpty = 0xFFFFFFFFu;
        const auto mix32 = [](uint32_t x) noexcept -> uint32_t {
            x ^= x >> 16;
            x *= 0x7FEB352Du;
            x ^= x >> 15;
            x *= 0x846CA68Bu;
            x ^= x >> 16;
            return x;
        };

        const size_t est_lookups = (size_t) total_n * (size_t) cfg.n_heads;
        size_t cap = 1024;
        const size_t init_target = std::min<size_t>(est_lookups, size_t(1) << 18);
        while (cap < init_target) cap <<= 1;
        std::vector<Slot> table(cap);
        size_t mask = cap - 1;
        size_t used = 0;

        auto rehash = [&]() {
            const size_t new_cap = cap << 1;
            std::vector<Slot> next(new_cap);
            const size_t new_mask = new_cap - 1;
            for (const Slot& s : table) {
                if (s.key == kEmpty) continue;
                size_t idx = (size_t) mix32(s.key) & new_mask;
                while (next[idx].key != kEmpty) idx = (idx + 1) & new_mask;
                next[idx] = s;
            }
            table.swap(next);
            cap = new_cap;
            mask = new_mask;
        };

        std::vector<uint32_t> row_buf((size_t) cfg.n_heads);
        for (int64_t t = 0; t < total_n; ++t) {
            const int64_t w_idx = t / win_stride;
            const uint16_t win_tag = (uint16_t) (std::min<int64_t>(w_idx, 65534) + 1);
            const int64_t p = pos0 + t;
            ple_hash_token_rows(
                cfg, prompt_tokens[(size_t) t],
                [&](int s) -> int32_t {
                    const int64_t pp = p - s;
                    if (pp < 0) return -1;
                    if (pp >= pos0) return prompt_tokens[(size_t) (pp - pos0)];
                    return prev_ctx[(size_t) (pos0 - pp - 1)];
                },
                row_buf.data());
            for (int h = 0; h < cfg.n_heads; ++h) {
                const uint32_t row = row_buf[(size_t) h];
                if ((uint64_t) row >= cfg.table_rows || row == kEmpty) continue;
                if ((used + 1) * 10 >= cap * 7) rehash();
                size_t idx = (size_t) mix32(row) & mask;
                for (;;) {
                    Slot& sl = table[idx];
                    if (sl.key == kEmpty) {
                        sl.key = row;
                        sl.last_win = win_tag;
                        sl.win_count = 1;
                        ++used;
                        break;
                    }
                    if (sl.key == row) {
                        if (sl.last_win != win_tag) {
                            sl.last_win = win_tag;
                            if (sl.win_count < 65535u) ++sl.win_count;
                        }
                        break;
                    }
                    idx = (idx + 1) & mask;
                }
            }
        }

        struct Candidate {
            uint32_t row;
            uint16_t win_count;
        };
        std::vector<Candidate> cands;
        cands.reserve(std::min(used, max_hot_rows));
        for (const Slot& sl : table) {
            if (sl.key != kEmpty && sl.win_count >= 2) {
                cands.push_back({sl.key, sl.win_count});
            }
        }
        std::vector<Slot>().swap(table);   // release transient hash table immediately

        if (cands.empty()) return;

        // If more rows repeat across windows than fit in the budget, keep the highest-frequency rows
        // (most distinct windows hit) with deterministic ascending row-ID tie-breaking.
        if (cands.size() > max_hot_rows) {
            const auto better = [](const Candidate& a, const Candidate& b) noexcept {
                return a.win_count != b.win_count ? a.win_count > b.win_count : a.row < b.row;
            };
            std::nth_element(cands.begin(), cands.begin() + (std::ptrdiff_t) max_hot_rows, cands.end(), better);
            cands.resize(max_hot_rows);
        }

        keys.resize(cands.size());
        for (size_t i = 0; i < cands.size(); ++i) keys[i] = cands[i].row;
        std::sort(keys.begin(), keys.end());
        ready.assign(keys.size(), 0);
        row_bytes = cfg.row_bytes;
        raw.resize(keys.size() * row_bytes);
    }

    /// Populate newly-loaded heavy-hitter rows from a collected window into `raw` and mark them ready.
    void apply_fills(const PleWindowJob& win) noexcept {
        if (win.hot_fills.empty() || row_bytes == 0 || raw.empty()) return;
        for (const PleHotFill& f : win.hot_fills) {
            if (f.hot_idx < ready.size() && !ready[f.hot_idx]) {
                std::memcpy(raw.data() + (size_t) f.hot_idx * row_bytes,
                            win.raw.data() + (size_t) f.raw_slot * row_bytes, row_bytes);
                ready[f.hot_idx] = 1;
            }
        }
    }
};

/// Build a single-window deduplicated, ascending-sorted `PleWindowJob` ready for one `PleReader::issue()` call.
/// Rows already ready in `hot` are indexed directly via `(kPleHotSlotBit | hot_idx)` and omitted from `unique_rows`.
inline std::unique_ptr<PleWindowJob> build_ple_window_job(const PleHashConfig& cfg, int64_t p0,
                                                          const int32_t* norm_tokens, int n,
                                                          const std::array<int32_t, 8>& prev_ctx, int seq,
                                                          const PlePromptHotCache& hot) {
    if (!cfg.valid() || !norm_tokens || n <= 0) return nullptr;
    const size_t total_slots = (size_t) n * (size_t) cfg.n_heads;
    if (total_slots == 0 || total_slots >= (size_t) kPleHotSlotBit) return nullptr;

    auto win = std::make_unique<PleWindowJob>();
    win->p0 = p0;
    win->p1 = p0 + n;
    win->seq = seq;
    win->prev_ctx = prev_ctx;
    win->tokens.assign(norm_tokens, norm_tokens + n);

    struct RowRef {
        uint32_t row;
        uint32_t pos;
    };
    std::vector<RowRef> refs(total_slots);
    std::vector<uint32_t> row_buf((size_t) cfg.n_heads);
    for (int t = 0; t < n; ++t) {
        const int64_t p = p0 + t;
        ple_hash_token_rows(
            cfg, norm_tokens[t],
            [&](int s) -> int32_t {
                const int64_t pp = p - s;
                if (pp < 0) return -1;
                if (pp >= p0) return norm_tokens[(size_t) (pp - p0)];
                return prev_ctx[(size_t) (p0 - pp - 1)];
            },
            row_buf.data());
        const uint32_t base_pos = (uint32_t) ((size_t) t * (size_t) cfg.n_heads);
        for (int h = 0; h < cfg.n_heads; ++h) {
            refs[base_pos + (uint32_t) h] = RowRef{row_buf[(size_t) h], base_pos + (uint32_t) h};
        }
    }

    std::sort(refs.begin(), refs.end(), [](const RowRef& a, const RowRef& b) noexcept {
        return a.row != b.row ? a.row < b.row : a.pos < b.pos;
    });

    win->tok_slots.resize(total_slots);
    win->unique_rows.reserve(total_slots);

    const size_t hot_n = hot.keys.size();
    size_t hot_cur = 0;
    for (size_t i = 0; i < total_slots;) {
        const uint32_t row = refs[i].row;
        size_t j = i + 1;
        while (j < total_slots && refs[j].row == row) ++j;

        while (hot_cur < hot_n && hot.keys[hot_cur] < row) ++hot_cur;
        const bool is_hot = (hot_cur < hot_n && hot.keys[hot_cur] == row);
        if (is_hot && hot.ready[hot_cur] != 0) {
            const uint32_t encoded = kPleHotSlotBit | (uint32_t) hot_cur;
            for (size_t k = i; k < j; ++k) win->tok_slots[refs[k].pos] = encoded;
            win->hot_hit_refs += (uint64_t) (j - i);
            ++win->hot_hit_unique;
        } else {
            const uint32_t u_idx = (uint32_t) win->unique_rows.size();
            win->unique_rows.push_back(row);
            if (is_hot) win->hot_fills.push_back(PleHotFill{u_idx, (uint32_t) hot_cur});
            for (size_t k = i; k < j; ++k) win->tok_slots[refs[k].pos] = u_idx;
        }
        i = j;
    }

    win->raw.resize(win->unique_rows.size() * cfg.row_bytes);
    return win;
}

/// Resolve the raw byte pointer for `(sub_off + t, h)` inside a collected `PleWindowJob`.
inline const uint8_t* ple_window_row_ptr(const PleWindowJob& win, const PlePromptHotCache& hot, size_t row_bytes,
                                         int n_heads, size_t sub_off, int t, int h) noexcept {
    const uint32_t slot = win.tok_slots[(sub_off + (size_t) t) * (size_t) n_heads + (size_t) h];
    if (slot & kPleHotSlotBit) {
        return hot.raw.data() + (size_t) (slot & ~kPleHotSlotBit) * row_bytes;
    }
    return win.raw.data() + (size_t) slot * row_bytes;
}

/// Part B (--ple-mmap) helper: deduplicate and sort `total` row IDs ascending, emitting
/// `unique_rows` (ascending 64-bit row IDs; negative inputs map to `UINT64_MAX`) and `slots[total]` indirection indices.
inline void dedup_sort_ple_rows(const int64_t* ple_idx, size_t total, std::vector<uint64_t>& unique_rows,
                                std::vector<uint32_t>& slots) {
    unique_rows.clear();
    slots.resize(total);
    if (total == 0) return;

    struct RowRef {
        uint64_t row;
        uint32_t pos;
    };
    std::vector<RowRef> refs(total);
    for (size_t i = 0; i < total; ++i) {
        const uint64_t r = ple_idx[i] < 0 ? std::numeric_limits<uint64_t>::max() : (uint64_t) ple_idx[i];
        refs[i] = RowRef{r, (uint32_t) i};
    }
    std::sort(refs.begin(), refs.end(), [](const RowRef& a, const RowRef& b) noexcept {
        return a.row != b.row ? a.row < b.row : a.pos < b.pos;
    });

    unique_rows.reserve(total);
    for (size_t i = 0; i < total;) {
        const uint64_t row = refs[i].row;
        const uint32_t u_idx = (uint32_t) unique_rows.size();
        unique_rows.push_back(row);
        size_t j = i;
        while (j < total && refs[j].row == row) {
            slots[refs[j].pos] = u_idx;
            ++j;
        }
        i = j;
    }
}

struct PleGlobalPrefetchStats {
    bool active = false;
    uint64_t windows = 0;
    uint64_t issue_calls = 0;
    uint64_t unique_rows_read = 0;
    uint64_t hot_hit_refs = 0;
    uint64_t hot_hit_unique = 0;
    double collect_wait_us = 0.0;
    uint64_t mmap_batches = 0;
    uint64_t mmap_total_refs = 0;
    uint64_t mmap_unique_rows = 0;
};

struct PleGlobalPrefetchState {
    std::vector<int32_t> prompt_tokens;
    std::array<int32_t, 8> prompt_prev_ctx = {-1, -1, -1, -1, -1, -1, -1, -1};
    int64_t prompt_pos0 = 0;
    int prompt_seq = -1;
    int win_stride = 0;
    PlePromptHotCache hot;
    std::unique_ptr<PleWindowJob> cur_win;
    std::unique_ptr<PleWindowJob> next_win;
    PleGlobalPrefetchStats stats;

    void clear_prompt_state() noexcept {
        std::vector<int32_t>().swap(prompt_tokens);
        prompt_prev_ctx.fill(-1);
        prompt_pos0 = 0;
        prompt_seq = -1;
        win_stride = 0;
        hot.clear_and_release();
        stats = PleGlobalPrefetchStats{};
    }
};

}  // namespace strata::poly
