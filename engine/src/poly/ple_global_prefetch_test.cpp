#include "ple_global_prefetch.hpp"

#if defined(STRATA_PLE_TEST_WITH_QWEN4)
#include "gguf_types.hpp"
#include "qwen4.hpp"
#include "runtime.hpp"
#include "strata/ngram/ple_reader.hpp"
#endif

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace strata::poly;

static void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "ple_global_prefetch_test FAILED: %s\n", what);
        std::exit(1);
    }
}

template <class Fn>
static void require_throws_naming(Fn&& fn, const char* expected_substr, const char* what) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        if (std::strstr(e.what(), expected_substr) != nullptr) return;
        std::fprintf(stderr, "ple_global_prefetch_test FAILED (%s): unexpected error message: %s\n", what, e.what());
        std::exit(1);
    }
    std::fprintf(stderr, "ple_global_prefetch_test FAILED (%s): did not throw std::runtime_error\n", what);
    std::exit(1);
}

static void test_env_parsing() {
    // STRATA_PLE_GLOBAL_PREFETCH: unset / empty -> default OFF (false)
    require(!parse_ple_global_prefetch_env(nullptr), "unset STRATA_PLE_GLOBAL_PREFETCH must default OFF");
    require(!parse_ple_global_prefetch_env(""), "empty STRATA_PLE_GLOBAL_PREFETCH must default OFF");
    for (const char* v : {"0", "off", "OFF", "false", "False", "FALSE"}) {
        require(!parse_ple_global_prefetch_env(v), "falsy STRATA_PLE_GLOBAL_PREFETCH value failed");
    }
    for (const char* v : {"1", "on", "ON", "true", "True", "TRUE"}) {
        require(parse_ple_global_prefetch_env(v), "truthy STRATA_PLE_GLOBAL_PREFETCH value failed");
    }
    for (const char* bad : {"2", "-1", "yes", "no", "auto", " 1", "1 ", "enabled"}) {
        require_throws_naming([&] { (void) parse_ple_global_prefetch_env(bad); }, "STRATA_PLE_GLOBAL_PREFETCH",
                              "invalid STRATA_PLE_GLOBAL_PREFETCH must throw naming env var");
    }

    // STRATA_PLE_PROMPT_HOT_MIB: unset / empty -> default 32; valid 0..512; invalid throws naming env var
    require(parse_ple_prompt_hot_mib_env(nullptr) == 32, "unset STRATA_PLE_PROMPT_HOT_MIB must default to 32");
    require(parse_ple_prompt_hot_mib_env("") == 32, "empty STRATA_PLE_PROMPT_HOT_MIB must default to 32");
    require(parse_ple_prompt_hot_mib_env("0") == 0, "STRATA_PLE_PROMPT_HOT_MIB=0 must return 0");
    require(parse_ple_prompt_hot_mib_env("1") == 1, "STRATA_PLE_PROMPT_HOT_MIB=1 must return 1");
    require(parse_ple_prompt_hot_mib_env("32") == 32, "STRATA_PLE_PROMPT_HOT_MIB=32 must return 32");
    require(parse_ple_prompt_hot_mib_env("512") == 512, "STRATA_PLE_PROMPT_HOT_MIB=512 must return 512");
    for (const char* bad : {"-1", "513", "1024", "9999999999999999999999999", "32m", "abc", " 32", "+32", "32 "}) {
        require_throws_naming([&] { (void) parse_ple_prompt_hot_mib_env(bad); }, "STRATA_PLE_PROMPT_HOT_MIB",
                              "invalid STRATA_PLE_PROMPT_HOT_MIB must throw naming env var");
    }
    std::printf("  [PASS] test_env_parsing\n");
}

static void test_metal_18gib_tier_defaults() {
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    static_assert(kMetal16GbTierMaxBytes == 18ull * kGiB, "kMetal16GbTierMaxBytes must be 18 GiB");

    // 1. should_metal_auto_ple_direct(): ONLY <= 18 GiB Metal + qwen4exp + unset CLI/env
    require(should_metal_auto_ple_direct(true, true, 0, false, nullptr, 16 * kGiB),
            "16 GiB Metal qwen4exp must auto-enable --ple-direct");
    require(should_metal_auto_ple_direct(true, true, 0, false, "", 18 * kGiB),
            "18 GiB Metal qwen4exp must auto-enable --ple-direct");
    require(!should_metal_auto_ple_direct(true, true, 0, false, nullptr, 18 * kGiB + 1),
            "> 18 GiB Metal must NOT auto-enable --ple-direct");
    require(!should_metal_auto_ple_direct(true, true, 0, false, nullptr, 24 * kGiB),
            "24 GiB Metal must NOT auto-enable --ple-direct");
    require(!should_metal_auto_ple_direct(true, true, 0, false, nullptr, 64 * kGiB),
            "64 GiB Metal must NOT auto-enable --ple-direct");
    require(!should_metal_auto_ple_direct(true, true, 0, false, nullptr, 0),
            "unknown RAM (0) must NOT auto-enable --ple-direct");
    require(!should_metal_auto_ple_direct(false, true, 0, false, nullptr, 16 * kGiB),
            "non-Metal backends must NOT auto-enable --ple-direct");
    require(!should_metal_auto_ple_direct(true, false, 0, false, nullptr, 16 * kGiB),
            "non-qwen4exp models must NOT auto-enable --ple-direct");
    // Explicit rollbacks / overrides: --ple-mmap (ple_direct_explicit=true), STRATA_PLE_DIRECT=0/1/auto
    require(!should_metal_auto_ple_direct(true, true, 0, true, nullptr, 16 * kGiB),
            "explicit --ple-mmap rollback must keep ple_direct=0 on 16 GiB Metal");
    require(!should_metal_auto_ple_direct(true, true, 0, false, "0", 16 * kGiB),
            "STRATA_PLE_DIRECT=0 rollback must keep ple_direct=0 on 16 GiB Metal");
    require(!should_metal_auto_ple_direct(true, true, 1, true, nullptr, 16 * kGiB),
            "already ple_direct=1 returns false from auto-enabler");
    require(!should_metal_auto_ple_direct(true, true, -1, true, "auto", 16 * kGiB),
            "explicit STRATA_PLE_DIRECT=auto must not be overridden");

    // 2. resolve_ple_global_prefetch_env(): default ON strictly on <= 18 GiB Metal + ple_direct
    require(resolve_ple_global_prefetch_env(nullptr, true, true, 16 * kGiB),
            "16 GiB Metal direct PLE must default STRATA_PLE_GLOBAL_PREFETCH ON");
    require(resolve_ple_global_prefetch_env("", true, true, 18 * kGiB),
            "18 GiB Metal direct PLE must default STRATA_PLE_GLOBAL_PREFETCH ON");
    require(!resolve_ple_global_prefetch_env(nullptr, true, false, 16 * kGiB),
            "16 GiB Metal mmap PLE must default STRATA_PLE_GLOBAL_PREFETCH OFF");
    require(!resolve_ple_global_prefetch_env(nullptr, true, true, 24 * kGiB),
            "24 GiB Metal direct PLE must default STRATA_PLE_GLOBAL_PREFETCH OFF");
    require(!resolve_ple_global_prefetch_env(nullptr, true, true, 64 * kGiB),
            "64 GiB Metal direct PLE must default STRATA_PLE_GLOBAL_PREFETCH OFF");
    require(!resolve_ple_global_prefetch_env(nullptr, true, false, 64 * kGiB),
            "64 GiB Metal mmap PLE must default STRATA_PLE_GLOBAL_PREFETCH OFF");
    require(!resolve_ple_global_prefetch_env(nullptr, false, true, 16 * kGiB),
            "non-Metal direct PLE must default STRATA_PLE_GLOBAL_PREFETCH OFF");
    require(!resolve_ple_global_prefetch_env(nullptr, true, true, 0),
            "unknown RAM (0) must default STRATA_PLE_GLOBAL_PREFETCH OFF");

    // Explicit rollback & opt-in overrides
    require(!resolve_ple_global_prefetch_env("0", true, true, 16 * kGiB),
            "STRATA_PLE_GLOBAL_PREFETCH=0 must roll back on 16 GiB Metal direct PLE");
    require(!resolve_ple_global_prefetch_env("off", true, true, 16 * kGiB),
            "STRATA_PLE_GLOBAL_PREFETCH=off must roll back on 16 GiB Metal direct PLE");
    require(resolve_ple_global_prefetch_env("1", true, true, 64 * kGiB),
            "STRATA_PLE_GLOBAL_PREFETCH=1 must opt in on 64 GiB Metal direct PLE");
    require(resolve_ple_global_prefetch_env("1", true, false, 64 * kGiB),
            "STRATA_PLE_GLOBAL_PREFETCH=1 must opt in on mmap batch dedup");
    require(resolve_ple_global_prefetch_env("on", false, true, 16 * kGiB),
            "STRATA_PLE_GLOBAL_PREFETCH=on must opt in on non-Metal backends");
    require_throws_naming([&] { (void) resolve_ple_global_prefetch_env("bogus", true, true, 16 * kGiB); },
                          "STRATA_PLE_GLOBAL_PREFETCH", "invalid STRATA_PLE_GLOBAL_PREFETCH must throw");

    std::printf("  [PASS] test_metal_18gib_tier_defaults\n");
}

struct SyntheticPleTable {
    static constexpr int kNgram = 3;
    static constexpr int kPerGram = 4;
    static constexpr int kNHeads = (kNgram - 1) * kPerGram;  // 8
    static constexpr int kHeadDim = 16;
    static constexpr size_t kRowBytes = (size_t) kHeadDim * sizeof(float);  // 64 bytes (F32)
    static constexpr uint64_t kRows = 2048;
    static constexpr int32_t kEos = 2;

    std::vector<uint64_t> mult = {1000003ull, 1000033ull, 1000037ull};
    std::vector<uint64_t> offsets;
    std::vector<uint64_t> vocab_sizes;
    std::vector<uint8_t> table;

    SyntheticPleTable() {
        offsets.resize(kNHeads);
        vocab_sizes.resize(kNHeads);
        for (int h = 0; h < kNHeads; ++h) {
            offsets[(size_t) h] = (uint64_t) h * 256ull;
            vocab_sizes[(size_t) h] = 256ull;
        }
        table.resize((size_t) kRows * kRowBytes);
        for (uint64_t r = 0; r < kRows; ++r) {
            float* dst = reinterpret_cast<float*>(table.data() + (size_t) r * kRowBytes);
            for (int d = 0; d < kHeadDim; ++d) {
                dst[d] = (float) ((int) ((r * 31ull + (uint64_t) d * 17ull + 5ull) % 4096ull) - 2048) * 0.0625f;
            }
        }
    }

    PleHashConfig config() const noexcept {
        PleHashConfig c;
        c.ngram = kNgram;
        c.per_gram = kPerGram;
        c.n_heads = kNHeads;
        c.eos = kEos;
        c.table_rows = kRows;
        c.row_bytes = kRowBytes;
        c.mult = mult.data();
        c.offsets = offsets.data();
        c.vocab_sizes = vocab_sizes.data();
        return c;
    }

    const uint8_t* direct_row(uint32_t r) const noexcept {
        return table.data() + (size_t) r * kRowBytes;
    }
};

static std::vector<int32_t> build_multiwindow_prompt(int win_stride, int n_full_wins, int tail_n) {
    const int total = win_stride * n_full_wins + tail_n;
    std::vector<int32_t> toks((size_t) total, 0);
    // Repeated phrase appearing in EVERY window (high-frequency heavy hitters, win_count == n_full_wins + 1)
    const int32_t all_win_phrase[] = {101, 202, 303, 404, 505, 606, 707, 808};
    // Phrase appearing only in windows 0 and 2 (win_count == 2)
    const int32_t two_win_phrase[] = {1111, 2222, 3333, 4444, 5555};
    // Unique-per-window tokens plus intra-window duplicates plus EOS cuts
    for (int i = 0; i < total; ++i) {
        const int w = i / win_stride;
        const int off = i % win_stride;
        if (off < 8) {
            toks[(size_t) i] = all_win_phrase[off];
        } else if (off >= 8 && off < 13 && (w == 0 || w == 2)) {
            toks[(size_t) i] = two_win_phrase[off - 8];
        } else if (off == 14) {
            toks[(size_t) i] = SyntheticPleTable::kEos;  // exercise EOS cut semantics
        } else if (off >= 16 && off < 24) {
            // Repeats within the same window only (distinct per window)
            toks[(size_t) i] = 10000 + w * 100 + (off % 4);
        } else {
            toks[(size_t) i] = 50000 + i * 7 + (w * 13);
        }
    }
    return toks;
}

static void test_planner_and_window_dedup() {
    SyntheticPleTable tbl;
    const PleHashConfig cfg = tbl.config();
    constexpr int kWinStride = 64;
    constexpr int kFullWins = 3;
    constexpr int kTail = 29;
    const std::vector<int32_t> prompt = build_multiwindow_prompt(kWinStride, kFullWins, kTail);
    const int64_t total_n = (int64_t) prompt.size();
    const int64_t pos0 = 17;  // non-zero resumed prompt start
    std::array<int32_t, 8> init_prev{};
    init_prev.fill(-1);
    init_prev[0] = 777;  // token at pos0 - 1
    init_prev[1] = 888;  // token at pos0 - 2

    auto get_prompt_prev_for_window = [&](int64_t wp0) -> std::array<int32_t, 8> {
        std::array<int32_t, 8> pc{};
        pc.fill(-1);
        for (int s = 1; s < cfg.ngram; ++s) {
            const int64_t pp = wp0 - s;
            if (pp < 0) pc[(size_t) (s - 1)] = -1;
            else if (pp >= pos0) pc[(size_t) (s - 1)] = prompt[(size_t) (pp - pos0)];
            else pc[(size_t) (s - 1)] = init_prev[(size_t) (pos0 - pp - 1)];
        }
        return pc;
    };

    // Reference direct row lookup for every (t, h)
    std::vector<uint32_t> expected_rows((size_t) total_n * (size_t) cfg.n_heads);
    std::unordered_map<uint32_t, std::unordered_set<int>> row_windows;
    for (int64_t t = 0; t < total_n; ++t) {
        const int w = (int) (t / kWinStride);
        const int64_t p = pos0 + t;
        uint32_t* dst = expected_rows.data() + (size_t) t * (size_t) cfg.n_heads;
        ple_hash_token_rows(
            cfg, prompt[(size_t) t],
            [&](int s) -> int32_t {
                const int64_t pp = p - s;
                if (pp < 0) return -1;
                if (pp >= pos0) return prompt[(size_t) (pp - pos0)];
                return init_prev[(size_t) (pos0 - pp - 1)];
            },
            dst);
        for (int h = 0; h < cfg.n_heads; ++h) row_windows[dst[h]].insert(w);
    }

    size_t true_repeated = 0;
    for (const auto& [r, ws] : row_windows) {
        if (ws.size() >= 2) ++true_repeated;
    }
    require(true_repeated > 20, "synthetic multi-window prompt should have >20 cross-window repeated rows");

    // Helper to simulate issuing/collecting all 4 windows and verifying bit-for-bit raw byte parity.
    auto run_scenario = [&](size_t max_hot_rows, bool expect_hot_hits) -> std::pair<size_t, size_t> {
        PlePromptHotCache hot;
        if (max_hot_rows > 0) {
            hot.plan_with_max_rows(cfg, prompt.data(), total_n, pos0, init_prev, kWinStride, max_hot_rows);
            require(hot.keys.size() == std::min(true_repeated, max_hot_rows),
                    "hot cache key count must equal min(repeated_count, max_hot_rows)");
            require(std::is_sorted(hot.keys.begin(), hot.keys.end()), "hot.keys must be sorted ascending");
            require(hot.raw.size() == hot.keys.size() * cfg.row_bytes, "hot.raw size mismatch");
            // Every selected key must appear in >= 2 distinct windows
            for (uint32_t k : hot.keys) {
                require(row_windows[k].size() >= 2, "hot cache included a single-window row");
            }
        }

        size_t issue_calls = 0;
        size_t total_unique_issued = 0;
        size_t total_hot_unique_hits = 0;

        for (int64_t off = 0; off < total_n; off += kWinStride) {
            const int wn = (int) std::min<int64_t>(kWinStride, total_n - off);
            const int64_t wp0 = pos0 + off;
            const auto prev_ctx = get_prompt_prev_for_window(wp0);
            auto win = build_ple_window_job(cfg, wp0, prompt.data() + off, wn, prev_ctx, /*seq=*/0, hot);
            require(win != nullptr, "build_ple_window_job returned null");

            // unique_rows must be strictly ascending (deduplicated + sorted)
            for (size_t i = 1; i < win->unique_rows.size(); ++i) {
                require(win->unique_rows[i - 1] < win->unique_rows[i], "win->unique_rows not strictly ascending");
            }

            // Simulate single PleReader::issue() + collect() for this window
            if (!win->unique_rows.empty()) {
                ++issue_calls;
                total_unique_issued += win->unique_rows.size();
                for (size_t u = 0; u < win->unique_rows.size(); ++u) {
                    const uint32_t row = win->unique_rows[u];
                    std::memcpy(win->raw.data() + u * cfg.row_bytes, tbl.direct_row(row), cfg.row_bytes);
                }
            }
            hot.apply_fills(*win);
            total_hot_unique_hits += (size_t) win->hot_hit_unique;

            // Verify bit-for-bit raw bytes for EVERY (t, h) in this window!
            for (int t = 0; t < wn; ++t) {
                for (int h = 0; h < cfg.n_heads; ++h) {
                    const uint8_t* got = ple_window_row_ptr(*win, hot, cfg.row_bytes, cfg.n_heads, 0, t, h);
                    const uint32_t exp_r = expected_rows[(size_t) (off + t) * (size_t) cfg.n_heads + (size_t) h];
                    const uint8_t* exp = tbl.direct_row(exp_r);
                    require(std::memcmp(got, exp, cfg.row_bytes) == 0,
                            "ple_window_row_ptr bytes mismatch vs direct row lookup");
                }
            }
        }

        require(issue_calls <= (size_t) (kFullWins + 1), "must issue at most once per window");
        if (expect_hot_hits) {
            require(total_hot_unique_hits > 0, "expected cross-window hot-cache hits");
        } else {
            require(total_hot_unique_hits == 0, "disabled hot cache must have 0 hot hits");
        }

        // Verify clear_and_release frees 100% of capacity
        hot.clear_and_release();
        require(hot.keys.capacity() == 0 && hot.ready.capacity() == 0 && hot.raw.capacity() == 0,
                "hot.clear_and_release() must drop capacity to 0");
        require(hot.raw_capacity_bytes() == 0, "hot.raw_capacity_bytes() must be 0 after release");
        return {issue_calls, total_unique_issued};
    };

    // Case A: Full hot cache (all cross-window repeated rows fit)
    const auto [issues_full, rows_full] = run_scenario(100000, /*expect_hot_hits=*/true);
    // Case B: Tight cap strictly smaller than true_repeated (e.g. cap = 8)
    const auto [issues_capped, rows_capped] = run_scenario(8, /*expect_hot_hits=*/true);
    // Case C: Disabled hot cache (max_hot_rows = 0)
    const auto [issues_off, rows_off] = run_scenario(0, /*expect_hot_hits=*/false);

    require(issues_full == 4 && issues_capped == 4 && issues_off == 4, "4 windows must issue once per window");
    require(rows_full < rows_capped && rows_capped < rows_off,
            "hot cache must strictly reduce total unique rows read across windows");

    // Case D: Repeated window whose rows are 100% in hot cache -> 0 issue() calls on second window!
    {
        std::vector<int32_t> twin((size_t) (2 * kWinStride));
        for (int i = 0; i < kWinStride; ++i) {
            twin[(size_t) i] = 300 + i;
            twin[(size_t) (kWinStride + i)] = 300 + i;
        }
        // Make the boundary context identical via EOS at end of window 0 and before window 0
        twin[(size_t) (kWinStride - 1)] = SyntheticPleTable::kEos;
        twin[(size_t) (2 * kWinStride - 1)] = SyntheticPleTable::kEos;
        std::array<int32_t, 8> eos_prev{};
        eos_prev.fill(SyntheticPleTable::kEos);

        PlePromptHotCache hot;
        hot.plan_with_max_rows(cfg, twin.data(), (int64_t) twin.size(), 0, eos_prev, kWinStride, 10000);
        auto w0 = build_ple_window_job(cfg, 0, twin.data(), kWinStride, eos_prev, 0, hot);
        require(w0 != nullptr && !w0->unique_rows.empty(), "w0 must fetch rows on first pass");
        for (size_t u = 0; u < w0->unique_rows.size(); ++u) {
            std::memcpy(w0->raw.data() + u * cfg.row_bytes, tbl.direct_row(w0->unique_rows[u]), cfg.row_bytes);
        }
        hot.apply_fills(*w0);

        std::array<int32_t, 8> w1_prev{};
        w1_prev.fill(-1);
        w1_prev[0] = twin[(size_t) (kWinStride - 1)];
        w1_prev[1] = twin[(size_t) (kWinStride - 2)];
        auto w1 = build_ple_window_job(cfg, kWinStride, twin.data() + kWinStride, kWinStride, w1_prev, 0, hot);
        require(w1 != nullptr && w1->unique_rows.empty(),
                "identical second window with full hot cache must need 0 disk rows (0 issue() calls)");
        for (int t = 0; t < kWinStride; ++t) {
            for (int h = 0; h < cfg.n_heads; ++h) {
                const uint8_t* got = ple_window_row_ptr(*w1, hot, cfg.row_bytes, cfg.n_heads, 0, t, h);
                const uint8_t* from_w0 = ple_window_row_ptr(*w0, hot, cfg.row_bytes, cfg.n_heads, 0, t, h);
                require(std::memcmp(got, from_w0, cfg.row_bytes) == 0, "100% hot-hit window parity mismatch");
            }
        }
    }

    std::printf("  [PASS] test_planner_and_window_dedup (rows_read: full=%zu < cap8=%zu < no_hot=%zu)\n", rows_full,
                rows_capped, rows_off);
}

static void test_mmap_dedup_sort() {
    SyntheticPleTable tbl;
    const size_t total = 512 * (size_t) SyntheticPleTable::kNHeads;
    std::vector<int64_t> ple_idx(total);
    for (size_t i = 0; i < total; ++i) {
        // Deliberately unsorted with heavy duplication + out-of-range / negative / >UINT32_MAX indices
        if (i == 77) ple_idx[i] = (int64_t) (SyntheticPleTable::kRows + 5);
        else if (i == 78) ple_idx[i] = -1;
        else if (i == 79) ple_idx[i] = std::numeric_limits<int64_t>::min();
        else if (i == 80) ple_idx[i] = (int64_t(1) << 32) + 5;  // would wrap to valid row 5 if narrowed to uint32_t!
        else if (i == 81) ple_idx[i] = std::numeric_limits<int64_t>::max();
        else ple_idx[i] = (int64_t) (((i * 997u) ^ (i * 13u)) % 300u);
    }

    std::vector<uint64_t> unique_rows;
    std::vector<uint32_t> slots;
    dedup_sort_ple_rows(ple_idx.data(), total, unique_rows, slots);
    require(unique_rows.size() < total, "mmap dedup must collapse duplicate rows");
    for (size_t u = 1; u < unique_rows.size(); ++u) {
        require(unique_rows[u - 1] < unique_rows[u], "mmap unique_rows must be strictly sorted ascending");
    }
    // Negative indices (-1 and INT64_MIN) must both map to UINT64_MAX sentinel, never wrapping to valid rows.
    require(unique_rows[slots[78]] == std::numeric_limits<uint64_t>::max(), "negative -1 must map to UINT64_MAX");
    require(unique_rows[slots[79]] == std::numeric_limits<uint64_t>::max(), "INT64_MIN must map to UINT64_MAX");
    require(slots[78] == slots[79], "negative indices should share the UINT64_MAX sentinel slot");
    require(unique_rows[slots[80]] == (uint64_t(1) << 32) + 5ull,
            ">UINT32_MAX row index must preserve full 64-bit value without wrapping to row 5");
    require(unique_rows[slots[81]] == (uint64_t) std::numeric_limits<int64_t>::max(),
            "INT64_MAX row index must preserve full 64-bit value");

    std::vector<uint8_t> scratch(unique_rows.size() * SyntheticPleTable::kRowBytes);
    for (size_t u = 0; u < unique_rows.size(); ++u) {
        uint8_t* dst = scratch.data() + u * SyntheticPleTable::kRowBytes;
        if (unique_rows[u] < SyntheticPleTable::kRows)
            std::memcpy(dst, tbl.direct_row((uint32_t) unique_rows[u]), SyntheticPleTable::kRowBytes);
        else
            std::memset(dst, 0, SyntheticPleTable::kRowBytes);
    }

    std::vector<uint8_t> zeros(SyntheticPleTable::kRowBytes, 0);
    for (size_t i = 0; i < total; ++i) {
        const uint8_t* got = scratch.data() + (size_t) slots[i] * SyntheticPleTable::kRowBytes;
        const bool in_range = ple_idx[i] >= 0 && (uint64_t) ple_idx[i] < SyntheticPleTable::kRows;
        const uint8_t* exp = in_range ? tbl.direct_row((uint32_t) ple_idx[i]) : zeros.data();
        require(std::memcmp(got, exp, SyntheticPleTable::kRowBytes) == 0, "mmap dedup parity mismatch");
    }
    std::printf("  [PASS] test_mmap_dedup_sort (%zu refs -> %zu unique sorted rows)\n", total, unique_rows.size());
}

#if defined(STRATA_PLE_TEST_WITH_QWEN4)
namespace strata::poly {

struct PleGlobalPrefetchTestAccess {
    static void configure(Qwen4& q, const SyntheticPleTable& tbl, const std::string& file_path, bool direct,
                          bool global_prefetch, int hot_mib, int rows, int read_rows, uint64_t reader_cache_rows,
                          float* emb_buf, uint8_t* raw_buf) {
        q.has_ple_ = true;
        q.ple_layer_ = 1;
        q.lo_ = 0;
        q.hi_ = 2;
        q.n_layer_ = 2;
        q.ple_ngram_ = SyntheticPleTable::kNgram;
        q.ple_per_gram_ = SyntheticPleTable::kPerGram;
        q.ple_n_heads_ = SyntheticPleTable::kNHeads;
        q.ple_head_dim_ = SyntheticPleTable::kHeadDim;
        q.ple_dim_ = SyntheticPleTable::kNHeads * SyntheticPleTable::kHeadDim;
        q.ple_eos_ = SyntheticPleTable::kEos;
        q.ple_img_ = SyntheticPleTable::kEos;
        q.ple_mult_ = tbl.mult;
        q.ple_offsets_ = tbl.offsets;
        q.ple_vocab_sizes_ = tbl.vocab_sizes;
        q.ple_type_ = kTypeF32;
        q.ple_table_rows_ = SyntheticPleTable::kRows;
        q.ple_row_bytes_ = SyntheticPleTable::kRowBytes;
        q.ple_table_bytes_ = tbl.table.size();
        q.rows_ = rows;
        q.read_rows_ = read_rows;
        q.bound_ = 0;
        q.pos_ = 0;
        q.ple_ring_.assign(2, {});
        for (auto& rg : q.ple_ring_) rg.fill(q.ple_eos_);
        q.ple_idx_.assign((size_t) rows * (size_t) q.ple_n_heads_, 0);
        q.h_ple_emb_ = emb_buf;
        q.h_ple_raw_ = raw_buf;
        q.ple_global_prefetch_enabled_ = global_prefetch;
        q.ple_prompt_hot_mib_ = hot_mib;
        q.ple_ahead_ = true;
        q.ple_workers_ = std::make_unique<Workers>(4);

        if (direct) {
            q.ple_table_ = nullptr;
            q.ple_reader_ = std::make_unique<strata::ngram::PleReader>();
            std::string err;
            const bool ok = q.ple_reader_->open(file_path, 0, SyntheticPleTable::kRows, 64, reader_cache_rows, err,
                                                /*io_thread=*/true, (uint32_t) SyntheticPleTable::kRowBytes);
            require(ok, ("PleReader::open failed: " + err).c_str());
            q.ple_direct_ = true;
        } else {
            q.ple_reader_.reset();
            q.ple_direct_ = false;
            q.ple_table_ = tbl.table.data();
        }
    }

    static void set_pos(Qwen4& q, int64_t pos) { q.pos_ = pos; }
    static void set_bound(Qwen4& q, int b) { q.bound_ = b; }
    static void call_read_begins(Qwen4& q, const int32_t* toks, int n) { q.read_begins(toks, n); }
    static void call_prepare_ple(Qwen4& q, const int32_t* toks, int n) {
        q.prepare_ple(toks, n, /*async_stream=*/false, /*direct_metal=*/false, /*upload_gpu=*/false);
    }
    static void call_on_end_read(Qwen4& q) { q.on_end_read(); }
    static void call_on_reset(Qwen4& q) { q.on_reset(); }
    static void call_on_eval_abort(Qwen4& q) { q.on_eval_abort(); }
    static size_t call_host_extra_bytes(const Qwen4& q) { return q.host_extra_bytes(); }
    static const PleGlobalPrefetchStats& stats(const Qwen4& q) { return q.ple_global_.stats; }
    static const PleGlobalPrefetchState& state(const Qwen4& q) { return q.ple_global_; }
    static PleGlobalPrefetchState& state_mut(Qwen4& q) { return q.ple_global_; }
    static strata::ngram::PleReader* reader(Qwen4& q) { return q.ple_reader_.get(); }
    static const std::array<int32_t, 32>& ring0(const Qwen4& q) { return q.ple_ring_[0]; }
    static void seed_ring0(Qwen4& q, int64_t pos, int32_t tok) { q.ple_ring_[0][(size_t) (pos & 31)] = tok; }
    static void detach_test_buffers(Qwen4& q) {
        q.h_ple_emb_ = nullptr;
        q.h_ple_raw_ = nullptr;
    }
    static int call_ple_window_stride(const Qwen4& q) { return q.ple_window_stride(); }
    static void set_stride_policy_state(Qwen4& q, int rows, int read_rows, bool moe_agg, bool all_cached_flag,
                                        int agg_window) {
        q.rows_ = rows;
        q.read_rows_ = read_rows;
        q.opt_.moe_agg = moe_agg;
        q.n_moe_ = 1;
        q.n_expert_ = 8;
        q.cached_ = all_cached_flag ? 8 : 2;
#if defined(STRATA_GPU_METAL)
        q.metal_moe_agg_window_ = agg_window;
        q.metal_moe_agg_window_explicit_ = true;
#else
        (void) agg_window;
#endif
    }
    static void force_capped_hot_plan(Qwen4& q, const int32_t* toks, int64_t total_n, int64_t pos0,
                                      size_t max_hot_rows) {
        q.ple_global_reset(/*emit_stats=*/false);
        q.ple_global_.prompt_pos0 = pos0;
        q.ple_global_.prompt_seq = q.bound_;
        q.ple_global_.win_stride = q.ple_window_stride();
        q.ple_global_.prompt_tokens.assign(toks, toks + total_n);
        q.ple_global_.prompt_prev_ctx.fill(-1);
        for (int s = 1; s < q.ple_ngram_; ++s) {
            const int64_t pp = pos0 - s;
            q.ple_global_.prompt_prev_ctx[(size_t) (s - 1)] = pp >= 0 ? q.ple_ring_[0][(size_t) (pp & 31)] : -1;
        }
        q.ple_global_.hot.plan_with_max_rows(q.ple_hash_config(), q.ple_global_.prompt_tokens.data(), total_n, pos0,
                                             q.ple_global_.prompt_prev_ctx, q.ple_global_.win_stride, max_hot_rows);
        q.ple_global_.stats.active = true;
        const int64_t w0_end = std::min<int64_t>(pos0 + total_n, pos0 + (int64_t) q.ple_global_.win_stride);
        q.ple_global_.cur_win = q.build_and_issue_ple_prompt_window(pos0, w0_end);
    }
};

}  // namespace strata::poly

static void test_qwen4_e2e_direct_and_lifecycle() {
    namespace fs = std::filesystem;
    SyntheticPleTable tbl;
    const fs::path tmp = fs::temp_directory_path() / "polystrata_ple_global_prefetch_test.bin";
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code ec;
            fs::remove(p, ec);
        }
    } cleanup{tmp};

    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(tbl.table.data()), (std::streamsize) tbl.table.size());
        require(out.good(), "failed to write temp PLE table file");
    }

    constexpr int kRows = 64;
    constexpr int kReadRows = 128;
    constexpr int kTail = 29;
    const std::vector<int32_t> prompt = build_multiwindow_prompt(kReadRows, 3, kTail);  // 413 tokens (3x128 + 29)
    const int64_t total_n = (int64_t) prompt.size();
    const int ple_dim = SyntheticPleTable::kNHeads * SyntheticPleTable::kHeadDim;

    // 1. Baseline run (STRATA_PLE_GLOBAL_PREFETCH=0, direct)
    std::vector<float> ref_emb((size_t) total_n * (size_t) ple_dim, 0.f);
    std::array<int32_t, 32> ref_ring{};
    uint64_t base_requests = 0;
    {
        std::vector<float> emb_buf((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<uint8_t> raw_buf((size_t) kRows * (size_t) SyntheticPleTable::kNHeads * SyntheticPleTable::kRowBytes,
                                     0);
        Qwen4 q;
        PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/false,
                                               /*hot_mib=*/32, kRows, kReadRows, /*reader_cache_rows=*/0,
                                               emb_buf.data(), raw_buf.data());
        for (int64_t w = 0; w < total_n; w += kReadRows) {
            const int wn = (int) std::min<int64_t>(kReadRows, total_n - w);
            PleGlobalPrefetchTestAccess::set_pos(q, w);
            PleGlobalPrefetchTestAccess::call_read_begins(q, prompt.data() + w, wn);
            for (int off = 0; off < wn; off += kRows) {
                const int sub_n = std::min(kRows, wn - off);
                PleGlobalPrefetchTestAccess::set_pos(q, w + off);
                PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data() + w + off, sub_n);
                std::memcpy(ref_emb.data() + (size_t) (w + off) * (size_t) ple_dim, emb_buf.data(),
                            (size_t) sub_n * (size_t) ple_dim * sizeof(float));
            }
        }
        PleGlobalPrefetchTestAccess::call_on_end_read(q);
        ref_ring = PleGlobalPrefetchTestAccess::ring0(q);
        base_requests = PleGlobalPrefetchTestAccess::reader(q)->snapshot().requests;
        PleGlobalPrefetchTestAccess::detach_test_buffers(q);
    }

    // 2. Global prefetch run (STRATA_PLE_GLOBAL_PREFETCH=1, direct, full hot cache)
    {
        std::vector<float> emb_buf((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<uint8_t> raw_buf((size_t) kRows * (size_t) SyntheticPleTable::kNHeads * SyntheticPleTable::kRowBytes,
                                     0);
        Qwen4 q;
        PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/true,
                                               /*hot_mib=*/32, kRows, kReadRows, /*reader_cache_rows=*/0,
                                               emb_buf.data(), raw_buf.data());
        const size_t base_extra = PleGlobalPrefetchTestAccess::call_host_extra_bytes(q);
        require(base_extra == 0, "reader_cache_rows=0 should have 0 baseline host_extra_bytes");

        q.prompt_begins(prompt.data(), 0, total_n);
        const size_t active_extra = PleGlobalPrefetchTestAccess::call_host_extra_bytes(q);
        require(active_extra > 0 && active_extra == PleGlobalPrefetchTestAccess::state(q).hot.raw_capacity_bytes(),
                "host_extra_bytes() must account for hot.raw.capacity() while active");

        std::vector<float> got_emb((size_t) total_n * (size_t) ple_dim, -999.f);
        for (int64_t w = 0; w < total_n; w += kReadRows) {
            const int wn = (int) std::min<int64_t>(kReadRows, total_n - w);
            PleGlobalPrefetchTestAccess::set_pos(q, w);
            PleGlobalPrefetchTestAccess::call_read_begins(q, prompt.data() + w, wn);
            for (int off = 0; off < wn; off += kRows) {
                const int sub_n = std::min(kRows, wn - off);
                PleGlobalPrefetchTestAccess::set_pos(q, w + off);
                PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data() + w + off, sub_n);
                std::memcpy(got_emb.data() + (size_t) (w + off) * (size_t) ple_dim, emb_buf.data(),
                            (size_t) sub_n * (size_t) ple_dim * sizeof(float));
            }
        }

        require(std::memcmp(got_emb.data(), ref_emb.data(), ref_emb.size() * sizeof(float)) == 0,
                "STRATA_PLE_GLOBAL_PREFETCH=1 direct output must be bit-identical to baseline");
        require(PleGlobalPrefetchTestAccess::ring0(q) == ref_ring,
                "STRATA_PLE_GLOBAL_PREFETCH=1 must leave ple_ring_ identical to baseline");

        const PleGlobalPrefetchStats st = PleGlobalPrefetchTestAccess::stats(q);
        const auto rstats = PleGlobalPrefetchTestAccess::reader(q)->snapshot();
        require(st.windows == 4, "expected 4 windows (3x128 + 29)");
        require(st.issue_calls == 4, "expected exactly 1 PleReader::issue() per window");
        require(st.hot_hit_unique > 0 && st.hot_hit_refs > 0, "expected cross-window hot-cache hits");
        require(rstats.requests == st.unique_rows_read,
                "zero second PleReader::issue() calls: reader requests must equal unique_rows_read");
        require(rstats.requests < base_requests,
                "global dedup + hot cache must issue strictly fewer row requests than baseline");

        PleGlobalPrefetchTestAccess::call_on_end_read(q);
        require(PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) == base_extra,
                "on_end_read() must release hot_raw back to 0 bytes");
        require(PleGlobalPrefetchTestAccess::state(q).hot.raw.capacity() == 0,
                "on_end_read() must drop hot.raw.capacity() to 0");
        // Idempotent second on_end_read()
        PleGlobalPrefetchTestAccess::call_on_end_read(q);
        require(PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) == base_extra,
                "second on_end_read() must remain clean");

        PleGlobalPrefetchTestAccess::detach_test_buffers(q);
    }

    // 3. Tight hot-cache cap smaller than repeated count on real Qwen4 + PleReader
    {
        std::vector<float> emb_buf((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<uint8_t> raw_buf((size_t) kRows * (size_t) SyntheticPleTable::kNHeads * SyntheticPleTable::kRowBytes,
                                     0);
        Qwen4 q;
        PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/true,
                                               /*hot_mib=*/32, kRows, kReadRows, /*reader_cache_rows=*/0,
                                               emb_buf.data(), raw_buf.data());
        PleGlobalPrefetchTestAccess::force_capped_hot_plan(q, prompt.data(), total_n, 0, /*max_hot_rows=*/8);
        require(PleGlobalPrefetchTestAccess::state(q).hot.keys.size() == 8, "tight cap must keep exactly 8 hot rows");

        std::vector<float> got_emb((size_t) total_n * (size_t) ple_dim, -999.f);
        for (int64_t w = 0; w < total_n; w += kReadRows) {
            const int wn = (int) std::min<int64_t>(kReadRows, total_n - w);
            PleGlobalPrefetchTestAccess::set_pos(q, w);
            PleGlobalPrefetchTestAccess::call_read_begins(q, prompt.data() + w, wn);
            for (int off = 0; off < wn; off += kRows) {
                const int sub_n = std::min(kRows, wn - off);
                PleGlobalPrefetchTestAccess::set_pos(q, w + off);
                PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data() + w + off, sub_n);
                std::memcpy(got_emb.data() + (size_t) (w + off) * (size_t) ple_dim, emb_buf.data(),
                            (size_t) sub_n * (size_t) ple_dim * sizeof(float));
            }
        }
        require(std::memcmp(got_emb.data(), ref_emb.data(), ref_emb.size() * sizeof(float)) == 0,
                "capped hot cache direct output must be bit-identical to baseline");
        PleGlobalPrefetchTestAccess::call_on_end_read(q);
        PleGlobalPrefetchTestAccess::detach_test_buffers(q);
    }

    // 4. Contiguous window-boundary straddle (e.g. serve `between` chunk crossing win_stride boundary)
    {
        std::vector<float> emb_buf((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<uint8_t> raw_buf((size_t) kRows * (size_t) SyntheticPleTable::kNHeads * SyntheticPleTable::kRowBytes,
                                     0);
        Qwen4 q;
        PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/true,
                                               /*hot_mib=*/32, kRows, kReadRows, /*reader_cache_rows=*/0,
                                               emb_buf.data(), raw_buf.data());
        q.prompt_begins(prompt.data(), 0, total_n);
        const int slices[] = {64, 32, 64, 64, 64, 64, 61};  // 96..160 straddles 128!
        std::vector<float> got_emb((size_t) total_n * (size_t) ple_dim, -999.f);
        int64_t cur_pos = 0;
        for (int s : slices) {
            PleGlobalPrefetchTestAccess::set_pos(q, cur_pos);
            PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data() + cur_pos, s);
            std::memcpy(got_emb.data() + (size_t) cur_pos * (size_t) ple_dim, emb_buf.data(),
                        (size_t) s * (size_t) ple_dim * sizeof(float));
            cur_pos += s;
        }
        require(cur_pos == total_n, "straddle slices must sum to total_n");
        require(std::memcmp(got_emb.data(), ref_emb.data(), ref_emb.size() * sizeof(float)) == 0,
                "contiguous straddle output must be bit-identical to baseline");
        PleGlobalPrefetchTestAccess::call_on_end_read(q);
        PleGlobalPrefetchTestAccess::detach_test_buffers(q);
    }

    // 5. Token mismatch fallback safety: mutated token drops stale window and produces exact output
    {
        std::vector<int32_t> mutated = prompt;
        mutated[135] = 99999;  // diverge inside Window 1
        std::vector<float> emb_mut_ref((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<float> emb_mut_got((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<uint8_t> raw_buf((size_t) kRows * (size_t) SyntheticPleTable::kNHeads * SyntheticPleTable::kRowBytes,
                                     0);

        // Baseline for mutated window 1 first 64 tokens
        {
            Qwen4 q;
            PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/false,
                                                   /*hot_mib=*/32, kRows, kReadRows, 0, emb_mut_ref.data(),
                                                   raw_buf.data());
            for (int64_t p = 0; p < kReadRows; p += kRows) {
                PleGlobalPrefetchTestAccess::set_pos(q, p);
                PleGlobalPrefetchTestAccess::call_prepare_ple(q, mutated.data() + p, kRows);
            }
            PleGlobalPrefetchTestAccess::set_pos(q, kReadRows);
            PleGlobalPrefetchTestAccess::call_prepare_ple(q, mutated.data() + kReadRows, kRows);
            PleGlobalPrefetchTestAccess::detach_test_buffers(q);
        }
        // Global prefetch armed with original `prompt`, then fed `mutated` at Window 1
        {
            Qwen4 q;
            PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/true,
                                                   /*hot_mib=*/32, kRows, kReadRows, 0, emb_mut_got.data(),
                                                   raw_buf.data());
            q.prompt_begins(prompt.data(), 0, total_n);
            for (int64_t p = 0; p < kReadRows; p += kRows) {
                PleGlobalPrefetchTestAccess::set_pos(q, p);
                PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data() + p, kRows);
            }
            // Window 1 (`next_win`) is in flight for original `prompt`; now feed `mutated`!
            PleGlobalPrefetchTestAccess::set_pos(q, kReadRows);
            PleGlobalPrefetchTestAccess::call_prepare_ple(q, mutated.data() + kReadRows, kRows);
            require(PleGlobalPrefetchTestAccess::state(q).cur_win == nullptr &&
                        PleGlobalPrefetchTestAccess::state(q).next_win == nullptr,
                    "token mismatch must safely drain and drop stale windows");
            require(std::memcmp(emb_mut_got.data(), emb_mut_ref.data(), emb_mut_ref.size() * sizeof(float)) == 0,
                    "token mismatch fallback output must match baseline bit-for-bit");
            PleGlobalPrefetchTestAccess::call_on_end_read(q);
            PleGlobalPrefetchTestAccess::detach_test_buffers(q);
        }
    }

    // 6. Lifecycle & cancellation UAF safety under real delayed worker-thread I/O:
    //    on_eval_abort(), on_reset(), and ~Qwen4() with tickets actively in flight!
    {
        std::vector<float> emb_buf((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<uint8_t> raw_buf((size_t) kRows * (size_t) SyntheticPleTable::kNHeads * SyntheticPleTable::kRowBytes,
                                     0);
        // 6a. on_eval_abort() and on_reset() while tickets are actively delayed in worker
        {
            Qwen4 q;
            PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/true,
                                                   /*hot_mib=*/32, kRows, kReadRows, 0, emb_buf.data(), raw_buf.data());
            PleGlobalPrefetchTestAccess::reader(q)->set_injected_delay_us(5000.0);

            q.prompt_begins(prompt.data(), 0, total_n);
            require(PleGlobalPrefetchTestAccess::state(q).cur_win != nullptr &&
                        PleGlobalPrefetchTestAccess::state(q).cur_win->has_ticket,
                    "Window 0 ticket must be in flight");
            PleGlobalPrefetchTestAccess::call_on_eval_abort(q);
            require(PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) == 0,
                    "on_eval_abort() must free hot_raw");
            require(PleGlobalPrefetchTestAccess::state(q).cur_win == nullptr &&
                        PleGlobalPrefetchTestAccess::state(q).next_win == nullptr,
                    "on_eval_abort() must drain and clear windows");

            // Re-arm, advance to trigger async next_win, then call on_reset() while next_win is delayed in flight
            PleGlobalPrefetchTestAccess::set_pos(q, 0);
            q.prompt_begins(prompt.data(), 0, total_n);
            PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data(), kRows);
            require(PleGlobalPrefetchTestAccess::state(q).next_win != nullptr &&
                        PleGlobalPrefetchTestAccess::state(q).next_win->has_ticket,
                    "Window 1 next_win ticket must be in flight");
            PleGlobalPrefetchTestAccess::call_on_reset(q);
            require(PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) == 0,
                    "on_reset() must free hot_raw");
            require(PleGlobalPrefetchTestAccess::state(q).cur_win == nullptr &&
                        PleGlobalPrefetchTestAccess::state(q).next_win == nullptr,
                    "on_reset() must drain and clear windows");

            // 6b. ~Qwen4() while next_win is actively delayed in flight!
            PleGlobalPrefetchTestAccess::set_pos(q, 0);
            q.prompt_begins(prompt.data(), 0, total_n);
            PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data(), kRows);
            require(PleGlobalPrefetchTestAccess::state(q).next_win != nullptr &&
                        PleGlobalPrefetchTestAccess::state(q).next_win->has_ticket,
                    "Window 1 ticket must be in flight before ~Qwen4()");
            PleGlobalPrefetchTestAccess::detach_test_buffers(q);
        }  // ~Qwen4() runs here with in-flight delayed ticket — must drain cleanly with 0 UAF!
    }

    // 7. Part B (--ple-mmap) batch dedup + offset-sort bit-exact parity on real Qwen4
    {
        std::vector<float> emb_base((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<float> emb_opt((size_t) kRows * (size_t) ple_dim, -1.f);
        {
            Qwen4 q;
            PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/false, /*global_prefetch=*/false,
                                                   /*hot_mib=*/32, kRows, kReadRows, 0, emb_base.data(), nullptr);
            PleGlobalPrefetchTestAccess::set_pos(q, 0);
            PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data(), kRows);
            PleGlobalPrefetchTestAccess::detach_test_buffers(q);
        }
        {
            Qwen4 q;
            PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/false, /*global_prefetch=*/true,
                                                   /*hot_mib=*/32, kRows, kReadRows, 0, emb_opt.data(), nullptr);
            PleGlobalPrefetchTestAccess::set_pos(q, 0);
            PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data(), kRows);
            require(std::memcmp(emb_opt.data(), emb_base.data(), emb_base.size() * sizeof(float)) == 0,
                    "--ple-mmap batch dedup + sort output must be bit-identical to baseline");
            const PleGlobalPrefetchStats st = PleGlobalPrefetchTestAccess::stats(q);
            require(st.mmap_batches == 1 && st.mmap_unique_rows < st.mmap_total_refs,
                    "--ple-mmap batch dedup must record deduplicated batch stats");
            PleGlobalPrefetchTestAccess::call_on_end_read(q);
            PleGlobalPrefetchTestAccess::detach_test_buffers(q);
        }
    }

    // 8. ple_window_stride() policy: only clamp to agg_max_window() when opt_.moe_agg && all_cached()
    {
        Qwen4 q;
        PleGlobalPrefetchTestAccess::set_stride_policy_state(q, /*rows=*/1024, /*read_rows=*/32768,
                                                             /*moe_agg=*/true, /*all_cached=*/false,
                                                             /*agg_window=*/8192);
        require(PleGlobalPrefetchTestAccess::call_ple_window_stride(q) == 32768,
                "ple_window_stride() must return read_rows_ when !all_cached() (layer-outer read)");

        PleGlobalPrefetchTestAccess::set_stride_policy_state(q, /*rows=*/1024, /*read_rows=*/32768,
                                                             /*moe_agg=*/true, /*all_cached=*/true,
                                                             /*agg_window=*/8192);
#if defined(STRATA_GPU_METAL)
        require(PleGlobalPrefetchTestAccess::call_ple_window_stride(q) == 8192,
                "ple_window_stride() on Metal must return agg_max_window() when opt_.moe_agg && all_cached()");
#else
        require(PleGlobalPrefetchTestAccess::call_ple_window_stride(q) == 32768,
                "ple_window_stride() on non-Metal must return read_rows_");
#endif

        PleGlobalPrefetchTestAccess::set_stride_policy_state(q, /*rows=*/1024, /*read_rows=*/32768,
                                                             /*moe_agg=*/false, /*all_cached=*/true,
                                                             /*agg_window=*/8192);
        require(PleGlobalPrefetchTestAccess::call_ple_window_stride(q) == 32768,
                "ple_window_stride() must return read_rows_ when !opt_.moe_agg");
    }

    // 9. prompt_begins() early-return stale-state cleanup (short / mismatched pos0 / null tokens)
    {
        std::vector<float> emb_buf((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<uint8_t> raw_buf((size_t) kRows * (size_t) SyntheticPleTable::kNHeads * SyntheticPleTable::kRowBytes,
                                     0);
        Qwen4 q;
        PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/true,
                                               /*hot_mib=*/32, kRows, kReadRows, 0, emb_buf.data(), raw_buf.data());

        // Arm active cur_win + hot_raw, then call short prompt_begins (< kStageRows)
        q.prompt_begins(prompt.data(), 0, total_n);
        require(PleGlobalPrefetchTestAccess::state(q).cur_win != nullptr &&
                    PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) > 0,
                "valid prompt_begins() must arm cur_win and hot_raw");
        q.prompt_begins(prompt.data(), 0, kStageRows - 1);
        require(PleGlobalPrefetchTestAccess::state(q).cur_win == nullptr &&
                    PleGlobalPrefetchTestAccess::state(q).next_win == nullptr &&
                    PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) == 0,
                "short prompt_begins() early return must clear stale cur_win and hot_raw");

        // Re-arm, then call prompt_begins() with mismatched pos0 != pos_
        q.prompt_begins(prompt.data(), 0, total_n);
        require(PleGlobalPrefetchTestAccess::state(q).cur_win != nullptr &&
                    PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) > 0,
                "valid prompt_begins() must re-arm cur_win and hot_raw");
        q.prompt_begins(prompt.data(), 10, total_n);
        require(PleGlobalPrefetchTestAccess::state(q).cur_win == nullptr &&
                    PleGlobalPrefetchTestAccess::state(q).next_win == nullptr &&
                    PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) == 0,
                "mismatched-pos0 prompt_begins() early return must clear stale cur_win and hot_raw");

        // Re-arm, then call prompt_begins() with nullptr tokens
        q.prompt_begins(prompt.data(), 0, total_n);
        require(PleGlobalPrefetchTestAccess::state(q).cur_win != nullptr &&
                    PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) > 0,
                "valid prompt_begins() must re-arm before null-tokens check");
        q.prompt_begins(nullptr, 0, total_n);
        require(PleGlobalPrefetchTestAccess::state(q).cur_win == nullptr &&
                    PleGlobalPrefetchTestAccess::state(q).next_win == nullptr &&
                    PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) == 0,
                "null-tokens prompt_begins() early return must clear stale cur_win and hot_raw");

        PleGlobalPrefetchTestAccess::detach_test_buffers(q);
    }

    std::printf("  [PASS] test_qwen4_e2e_direct_and_lifecycle\n");
}
#endif

int main() {
    std::printf("ple_global_prefetch_test:\n");
    test_env_parsing();
    test_metal_18gib_tier_defaults();
    test_planner_and_window_dedup();
    test_mmap_dedup_sort();
#if defined(STRATA_PLE_TEST_WITH_QWEN4)
    test_qwen4_e2e_direct_and_lifecycle();
#endif
    std::puts("ple_global_prefetch_test: ALL PASSED");
    return 0;
}
