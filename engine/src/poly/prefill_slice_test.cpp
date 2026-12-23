// Host-only unit tests for PrefillSliceController (no GPU required).
#include "prefill_slice.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using strata::poly::PrefillSliceConfig;
using strata::poly::PrefillSliceController;

void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "prefill_slice_test FAILED: %s\n", msg);
        std::exit(1);
    }
}

void test_disabled_default_is_legacy_byte_identical() {
    PrefillSliceConfig cfg;  // enabled = false
    PrefillSliceController ctl(cfg);
    require(!ctl.enabled(), "default must be disabled (opt-in)");
    require(ctl.next_chunk(1024, false, true) == 0, "not writing -> 0");
    require(ctl.next_chunk(1024, true, true) == 512, "disabled -> exact 512");
    require(ctl.next_chunk(256, true, true) == 256, "disabled -> min(max_rows, 512)");
    require(std::fabs(ctl.decode_budget_ms(100.0, true) - 50.0) < 1e-9, "disabled -> 0.5 * piece_ms");
    require(!ctl.decode_burst_continue(0, 0.0, 0.0, true), "disabled -> strict < 0.5*piece_ms");
    ctl.observe_chunk(512, 120.0, 1024, true);
    require(ctl.next_chunk(1024, true, true) == 512, "disabled ignores observations");
}

void test_partial_cache_m4_never_shrinks_below_512() {
    PrefillSliceConfig cfg;
    cfg.enabled = true;
    cfg.target_slice_ms = 20.0;
    cfg.min_chunk = 64;
    cfg.max_chunk = 512;
    PrefillSliceController ctl(cfg);

    require(!ctl.active(/*all_cached=*/false), "!all_cached must keep controller inactive");
    require(ctl.next_chunk(1024, true, false) == 512, "!all_cached must return exact 512");
    require(ctl.next_chunk(256, true, false) == 256, "!all_cached respects max_rows < 512");
    require(std::fabs(ctl.decode_budget_ms(800.0, false) - 400.0) < 1e-9, "!all_cached keeps legacy 0.5*piece_ms");
    ctl.observe_chunk(512, 950.0, 1024, false);
    require(ctl.next_chunk(1024, true, false) == 512, "!all_cached never shrinks below 512");
}

void test_all_cached_multiples_of_64_and_adaptation() {
    PrefillSliceConfig cfg;
    cfg.enabled = true;
    cfg.target_slice_ms = 20.0;
    cfg.min_chunk = 64;
    cfg.max_chunk = 512;
    PrefillSliceController ctl(cfg);

    // Cold start conservatively at 128 (multiple of 64 in [64, 512])
    const int64_t c0 = ctl.next_chunk(1024, true, true);
    require(c0 == 128 && (c0 % 64 == 0), "cold start chunk should be 128");

    // Slow chunk (>20 ms) shrinks to 64
    ctl.observe_chunk(128, 36.0, 1024, true);
    const int64_t c1 = ctl.next_chunk(1024, true, true);
    require(c1 == 64 && (c1 % 64 == 0), "36ms at 128 tok should shrink to 64");

    // Anomalous OS pause outlier (>10x target = 200ms) is ignored
    const double ewma_before = ctl.ewma_chunk_ms();
    ctl.observe_chunk(64, 250.0, 1024, true);
    require(std::fabs(ctl.ewma_chunk_ms() - ewma_before) < 1e-9, "outlier >10x target must be ignored");

    // Fast chunks (<0.75 * target = 15 ms) ramp up smoothly by +64 up to 512
    for (int i = 0; i < 20; ++i) {
        const int64_t cur = ctl.next_chunk(1024, true, true);
        require(cur >= 64 && cur <= 512 && (cur % 64 == 0), "chunk must stay 64-aligned in [64,512]");
        ctl.observe_chunk(cur, 8.0, 1024, true);
    }
    require(ctl.next_chunk(1024, true, true) == 512, "fast prefill should ramp up to 512");

    // When writing stops, reverts to 0 (full solo kPiece * max_rows)
    require(ctl.next_chunk(1024, false, true) == 0, "solo prefill reverts to 0");

    // Active (MIXED_BATCH=1) predictive decode cap respects steps_done==0 guarantee and 0.5*last_step_ms pad
    require(ctl.decode_burst_continue(0, 0.0, 40.0, true, 0, 18.0), "active steps_done==0 always returns true");
    require(!ctl.decode_burst_continue(1, 15.0, 40.0, true, 0, 12.0), "active 15 + 6 >= 20 stops");
    require(ctl.decode_burst_continue(1, 13.0, 40.0, true, 0, 12.0), "active 13 + 6 < 20 continues");
}

void test_weight_floor_guard_prevents_collapse() {
    PrefillSliceConfig cfg;
    cfg.enabled = true;
    cfg.target_slice_ms = 20.0;
    cfg.min_chunk = 64;
    cfg.max_chunk = 512;
    PrefillSliceController ctl(cfg);

    // Ramp up to >=256 first
    for (int i = 0; i < 3; ++i) ctl.observe_chunk(ctl.next_chunk(1024, true, true), 10.0, 1024, true);
    const int64_t c_hi = ctl.next_chunk(1024, true, true);
    require(c_hi >= 256, "ramped to >=256");

    // First >target sample shrinks
    ctl.observe_chunk(c_hi, 25.0, 1024, true);
    const int64_t after_first = ctl.next_chunk(1024, true, true);
    require(after_first < c_hi, "first >target sample shrinks");

    // Now suppose shrinking to `after_first` still took 23ms (<15% drop from 25ms -> weight floor!)
    ctl.observe_chunk(after_first, 23.0, 1024, true);
    require(ctl.next_chunk(1024, true, true) == after_first, "weight-floor guard must hold chunk steady");
}

void test_simulated_clock_room_a_tpot_under_25ms() {
    // Injectable simulated clock: Room A decoding at 4 ms/step alongside Room B 16K prefill
    // at M5+MPP speed (T(c) = 6 ms fixed + 0.08 ms/tok -> 128 tok = 16.24 ms, 256 tok = 26.48 ms).
    PrefillSliceConfig cfg;
    cfg.enabled = true;
    cfg.target_slice_ms = 20.0;
    cfg.min_chunk = 64;
    cfg.max_chunk = 512;
    cfg.decode_share = 0.5;
    PrefillSliceController ctl(cfg);

    double sim_clock_ms = 0.0;
    const double step_ms = 4.0;
    int64_t prefill_rem = 16384;
    double last_tok_ms = 0.0;
    double max_tpot_ms = 0.0;
    int decode_tokens = 0;

    while (prefill_rem > 0) {
        const int64_t c = std::min(prefill_rem, ctl.next_chunk(1024, true, true));
        require(c >= 64 && c <= 512 && (c % 64 == 0), "simulated chunk 64-aligned");
        const double piece_ms = 6.0 + 0.08 * static_cast<double>(c);
        sim_clock_ms += piece_ms;
        prefill_rem -= c;

        ctl.observe_chunk(c, piece_ms, 1024, true);

        const double burst_t0 = sim_clock_ms;
        int steps = 0;
        while (ctl.decode_burst_continue(steps, sim_clock_ms - burst_t0, piece_ms, true)) {
            sim_clock_ms += step_ms;
            const double gap = sim_clock_ms - last_tok_ms;
            if (decode_tokens > 0 && gap > max_tpot_ms) max_tpot_ms = gap;
            last_tok_ms = sim_clock_ms;
            ++decode_tokens;
            ++steps;
        }
        require(steps >= 1, "at least 1 decode step per prefill slice");
    }

    require(decode_tokens > 100, "Room A produced continuous decode tokens");
    // Steady-state max gap should stay well below 25 ms (16.24 ms slice + 4 ms step = 20.24 ms)
    require(max_tpot_ms < 25.0, "simulated Room A max TPOT must stay < 25 ms");
    std::printf("PASS prefill_slice_test (simulated 16K concurrent max_tpot=%.2f ms, decode_toks=%d)\n",
                max_tpot_ms, decode_tokens);
}

void test_byield_min_remaining_512_alignment() {
    // Matches server.py YIELD_MIN_REMAINING_TOKENS = 512 and main.cpp kBatchDenseSoloPieceMax = 512
    // with inclusive remaining >= yield_min check.
    require(PrefillSliceController::kLegacyWritingChunk == 512, "legacy writing chunk must be 512");

    PrefillSliceController legacy_ctl(PrefillSliceConfig{});  // enabled = false
    const int64_t legacy_min_cached = legacy_ctl.byield_min_remaining(512, true);
    const int64_t legacy_min_partial = legacy_ctl.byield_min_remaining(512, false);
    require(legacy_min_cached == 512, "legacy byield_min_remaining(512, true) == 512");
    require(legacy_min_partial == 512, "legacy byield_min_remaining(512, false) == 512");
    require(512 >= legacy_min_cached, "exact 512 remaining must be eligible for BYIELD");
    require(!(511 >= legacy_min_cached), "511 remaining must be rejected for BYIELD");

    PrefillSliceConfig active_cfg;
    active_cfg.enabled = true;
    PrefillSliceController active_ctl(active_cfg);
    require(active_ctl.byield_min_remaining(512, true) == 512, "active 512 piece -> 512 min remaining");
    require(active_ctl.byield_min_remaining(256, true) == 256, "active 256 piece -> 256 min remaining");
    require(active_ctl.byield_min_remaining(64, true) == 128, "active 64 piece floors min remaining at 128");
    require(active_ctl.byield_min_remaining(512, false) == 512, "inactive (!all_cached) keeps 512");
}

void test_batch_prefill_chunk_and_decode_cap() {
    // 1) Auto Apple10 PREFILL_A10=1 with all_cached -> min(max_rows, 2048); default config stays false -> 512
    {
        PrefillSliceConfig def_cfg;
        require(!def_cfg.auto_large_writing_chunk, "auto_large_writing_chunk must default to false");
        PrefillSliceConfig cfg;
        cfg.enabled = false;
        cfg.auto_large_writing_chunk = true;
        PrefillSliceController ctl(cfg);
        require(ctl.next_chunk(2048, false, true) == 0, "auto A10 not writing -> 0");
        require(ctl.next_chunk(2048, true, true) == 2048, "auto A10 all_cached max_rows=2048 -> 2048");
        require(ctl.next_chunk(1024, true, true) == 1024, "auto A10 all_cached max_rows=1024 -> 1024");
        require(ctl.next_chunk(4096, true, true) == 2048, "auto A10 all_cached max_rows=4096 -> capped at 2048");
        // !all_cached guard (e.g. 16 GB M4 partial expert cache): strictly 512 + legacy 0.5*piece_ms!
        require(ctl.next_chunk(2048, true, false) == 512, "auto A10 !all_cached -> strictly 512");
        require(std::fabs(ctl.decode_budget_ms(300.0, false, 2048) - 150.0) < 1e-9,
                "!all_cached must keep legacy 0.5 * piece_ms even if chunk arg > 512");
        require(!ctl.decode_burst_continue(0, 0.0, 0.0, false, 2048),
                "!all_cached keeps strict legacy < 0.5 * piece_ms");
        // When writing_chunk > 512 and all_cached: capped at batch_decode_cap_ms (40 ms default) with >=1 step!
        require(std::fabs(ctl.decode_budget_ms(300.0, true, 2048) - 40.0) < 1e-9,
                "writing_chunk=2048 caps decode budget at 40 ms instead of 150 ms");
        require(std::fabs(ctl.decode_budget_ms(40.0, true, 2048) - 20.0) < 1e-9,
                "writing_chunk=2048 keeps min(0.5*piece_ms, 40 ms)");
        require(ctl.decode_burst_continue(0, 0.0, 0.0, true, 2048),
                "writing_chunk>512 guarantees >=1 decode step at chunk boundary");
        require(ctl.decode_burst_continue(1, 39.0, 300.0, true, 2048),
                "writing_chunk>512 continues below 40 ms cap when last_step_ms=0");
        require(!ctl.decode_burst_continue(1, 40.0, 300.0, true, 2048),
                "writing_chunk>512 stops at 40 ms cap");
        // Predictive cap: a 35 ms step at elapsed=39 ms (39 + 17.5 = 56.5 >= 40) must NOT launch a 2nd step!
        require(!ctl.decode_burst_continue(1, 39.0, 300.0, true, 2048, 35.0),
                "predictive cap blocks 2nd 35 ms step at elapsed=39 ms (budget=40 ms)");
        require(!ctl.decode_burst_continue(1, 25.0, 300.0, true, 2048, 35.0),
                "predictive cap blocks 2nd 35 ms step at elapsed=25 ms (25 + 17.5 = 42.5 >= 40)");
        require(ctl.decode_burst_continue(1, 20.0, 300.0, true, 2048, 35.0),
                "predictive cap allows 2nd step when elapsed + 0.5*last_step_ms < budget (20 + 17.5 < 40)");
        require(ctl.decode_burst_continue(0, 100.0, 0.0, true, 2048, 35.0),
                "steps_done==0 always guarantees >=1 decode step even with large last_step_ms");
        require(ctl.decode_burst_continue(1, 39.0, 300.0, true, 2048, -10.0),
                "negative last_step_ms clamped to 0");
        require(ctl.decode_burst_continue(1, 39.0, 300.0, true, 2048, std::nan("")),
                "NaN last_step_ms ignored safely");
        // When writing_chunk <= 512: legacy 0.5 * piece_ms
        require(std::fabs(ctl.decode_budget_ms(300.0, true, 512) - 150.0) < 1e-9,
                "writing_chunk=512 keeps legacy 0.5 * piece_ms");
        require(!ctl.decode_burst_continue(0, 0.0, 0.0, true, 512),
                "writing_chunk=512 keeps strict legacy < 0.5 * piece_ms");
    }

    // 2) Rollback: explicit 0 or 512 overrides auto A10 back to exact 512
    {
        PrefillSliceConfig cfg;
        cfg.auto_large_writing_chunk = true;
        cfg.batch_prefill_chunk = 0;
        PrefillSliceController ctl0(cfg);
        require(ctl0.next_chunk(2048, true, true) == 512, "explicit chunk=0 reverts auto A10 to 512");

        cfg.batch_prefill_chunk = 512;
        PrefillSliceController ctl512(cfg);
        require(ctl512.next_chunk(2048, true, true) == 512, "explicit chunk=512 returns 512");
    }

    // 3) Explicit positive chunks (1024, 1500->1472, 4096 without truncation) + custom decode cap
    {
        PrefillSliceConfig cfg;
        cfg.auto_large_writing_chunk = false;
        cfg.batch_prefill_chunk = 1024;
        cfg.batch_decode_cap_ms = 25.0;
        PrefillSliceController ctl(cfg);
        require(ctl.next_chunk(2048, true, true) == 1024, "explicit 1024 honored when all_cached");
        require(ctl.next_chunk(2048, true, false) == 512, "explicit 1024 blocked when !all_cached");
        require(std::fabs(ctl.decode_budget_ms(200.0, true, 1024) - 25.0) < 1e-9,
                "custom batch_decode_cap_ms=25.0 honored");

        cfg.batch_prefill_chunk = 1500;
        PrefillSliceController ctl_round(cfg);
        require(ctl_round.next_chunk(2048, true, true) == 1472, "non-multiple of 64 rounds down to 1472");
        cfg.batch_prefill_chunk = 4096;
        PrefillSliceController ctl4k(cfg);
        require(ctl4k.next_chunk(4096, true, true) == 4096, "explicit 4096 chunk honored without truncation");
        require(ctl4k.next_chunk(2048, true, true) == 2048, "explicit 4096 clamped to max_rows=2048");
        require(ctl4k.next_chunk(4096, true, false) == 512, "explicit 4096 blocked when !all_cached");
    }

    // 4) Environment parsing round-trip via PrefillSliceConfig::from_env()
    {
#if !defined(_WIN32)
        setenv("STRATA_POLY_BATCH_PREFILL_CHUNK", "4096", 1);
        setenv("STRATA_POLY_BATCH_DECODE_CAP_MS", "35.5", 1);
        const PrefillSliceConfig env_cfg = PrefillSliceConfig::from_env();
        require(env_cfg.batch_prefill_chunk == 4096, "from_env parses STRATA_POLY_BATCH_PREFILL_CHUNK=4096");
        require(std::fabs(env_cfg.batch_decode_cap_ms - 35.5) < 1e-9,
                "from_env parses STRATA_POLY_BATCH_DECODE_CAP_MS=35.5");

        setenv("STRATA_POLY_BATCH_PREFILL_CHUNK", "0", 1);
        const PrefillSliceConfig env_zero = PrefillSliceConfig::from_env();
        require(env_zero.batch_prefill_chunk == 0, "from_env parses STRATA_POLY_BATCH_PREFILL_CHUNK=0");

        setenv("STRATA_POLY_BATCH_PREFILL_CHUNK", "-1", 1);
        PrefillSliceConfig env_auto = PrefillSliceConfig::from_env();
        require(env_auto.batch_prefill_chunk == -1, "from_env parses STRATA_POLY_BATCH_PREFILL_CHUNK=-1 as auto");
        env_auto.auto_large_writing_chunk = true;
        require(PrefillSliceController(env_auto).next_chunk(4096, true, true) == 2048,
                "STRATA_POLY_BATCH_PREFILL_CHUNK=-1 with auto_large_writing_chunk=true returns 2048");
        env_auto.auto_large_writing_chunk = false;
        require(PrefillSliceController(env_auto).next_chunk(4096, true, true) == 512,
                "STRATA_POLY_BATCH_PREFILL_CHUNK=-1 with auto_large_writing_chunk=false returns 512");
        unsetenv("STRATA_POLY_BATCH_PREFILL_CHUNK");
        unsetenv("STRATA_POLY_BATCH_DECODE_CAP_MS");
        const PrefillSliceConfig env_unset = PrefillSliceConfig::from_env();
        require(env_unset.batch_prefill_chunk == -1, "unset STRATA_POLY_BATCH_PREFILL_CHUNK defaults to -1 (auto)");
        require(std::fabs(env_unset.batch_decode_cap_ms - 40.0) < 1e-9,
                "unset STRATA_POLY_BATCH_DECODE_CAP_MS defaults to 40.0");
#endif
    }
    std::printf("PASS prefill_slice_test (batch_prefill_chunk + batch_decode_cap_ms + !all_cached guard)\n");
}

void test_decode_gap_ms_mode() {
    // 1) decode_gap_ms == 0 is byte-identical to legacy
    {
        PrefillSliceConfig cfg;
        cfg.decode_gap_ms = 0.0;
        PrefillSliceController ctl(cfg);
        require(!ctl.gap_active(true), "decode_gap_ms=0 -> gap_active false");
        require(ctl.next_chunk(4096, true, true) == 512, "decode_gap_ms=0 -> 512");
        require(std::fabs(ctl.decode_budget_ms(100.0, true) - 50.0) < 1e-9, "decode_gap_ms=0 -> 0.5 * piece_ms");
        require(!ctl.decode_burst_continue(0, 0.0, 0.0, true), "decode_gap_ms=0 -> strict legacy");
        require(ctl.byield_min_remaining(64, true) == 64, "decode_gap_ms=0 -> legacy byield_min_remaining");
    }

    // 2) decode_gap_ms == 400: conservative start 512, shrink on slow 2.0 ms/tok -> 192, weight-floor guard
    {
        PrefillSliceConfig cfg;
        cfg.decode_gap_ms = 400.0;
        PrefillSliceController ctl(cfg);
        require(ctl.gap_active(true), "decode_gap_ms=400 all_cached -> gap_active");
        require(!ctl.gap_active(false), "decode_gap_ms=400 !all_cached -> inactive");
        require(ctl.next_chunk(4096, false, true) == 0, "decode_gap_ms=400 not writing -> 0");
        require(ctl.next_chunk(4096, true, true) == 512, "decode_gap_ms=400 conservative first chunk -> 512");
        require(ctl.next_chunk(4096, true, false) == 512, "decode_gap_ms=400 !all_cached floor -> 512");
        require(ctl.byield_min_remaining(64, true) == 128, "decode_gap_ms=400 byield min 128");
        require(ctl.byield_min_remaining(64, false) == 64, "decode_gap_ms=400 !all_cached byield legacy");

        // Anomalous pause (> 10 * 400 = 4000 ms) ignored
        ctl.observe_chunk(512, 5000.0, 4096, true);
        require(ctl.next_chunk(4096, true, true) == 512, "decode_gap_ms ignores >10x outlier");

        // Slow 2.0 ms/tok: 512 * 2.0 = 1024 ms -> floor(400 / 2.0) = 200 -> round_down_64 = 192
        ctl.observe_chunk(512, 1024.0, 4096, true);
        require(ctl.next_chunk(4096, true, true) == 192, "decode_gap_ms slow 2.0 ms/tok shrinks to 192");

        // Weight-floor guard: shrinking 512 -> 192 only dropped 1024 -> 950 (<15%) and still > 400 ms -> hold 192
        ctl.observe_chunk(192, 950.0, 4096, true);
        require(ctl.next_chunk(4096, true, true) == 192, "decode_gap_ms weight-floor guard holds 192");

        // !all_cached never shrinks below 512 and ignores observation
        ctl.observe_chunk(512, 2000.0, 4096, false);
        require(ctl.next_chunk(4096, true, false) == 512, "decode_gap_ms !all_cached stays 512");

        // At least 1 decode step guaranteed per chunk boundary, then bounded by min(decode_share*piece_ms, cap)
        require(ctl.decode_burst_continue(0, 0.0, 0.0, true, 192, 50.0), "decode_gap_ms guarantees >=1 step");
        require(std::fabs(ctl.decode_budget_ms(400.0, true, 192) - 40.0) < 1e-9, "decode_gap_ms caps at batch_decode_cap_ms");
        require(std::fabs(ctl.decode_budget_ms(50.0, true, 192) - 25.0) < 1e-9, "decode_gap_ms uses min(share*piece, cap)");
        require(!ctl.decode_burst_continue(1, 30.0, 400.0, true, 192, 25.0), "decode_gap_ms stops when elapsed+pad >= budget");
    }

    // 3) Fast 0.1 ms/tok grows beyond 512 up to round_down_64(400/0.1)=3968 (and 0.09 -> max_rows=4096)
    {
        PrefillSliceConfig cfg;
        cfg.decode_gap_ms = 400.0;
        PrefillSliceController ctl(cfg);
        ctl.observe_chunk(512, 51.2, 4096, true);
        require(ctl.next_chunk(4096, true, true) == 3968, "decode_gap_ms fast 0.1 ms/tok grows to 3968");
        ctl.observe_chunk(512, 51.2, 2048, true);
        require(ctl.next_chunk(2048, true, true) == 2048, "decode_gap_ms fast 0.1 ms/tok clamps to max_rows=2048");
        ctl.observe_chunk(512, 40.0, 4096, true);
        require(ctl.next_chunk(4096, true, true) == 4096, "decode_gap_ms very fast grows to max_rows=4096");
    }

    // 4) MIXED_BATCH=1 takes precedence over decode_gap_ms
    {
        PrefillSliceConfig cfg;
        cfg.enabled = true;
        cfg.target_slice_ms = 20.0;
        cfg.min_chunk = 64;
        cfg.max_chunk = 512;
        cfg.decode_gap_ms = 400.0;
        PrefillSliceController ctl(cfg);
        require(ctl.active(true) && !ctl.gap_active(true), "MIXED_BATCH=1 takes precedence over decode_gap_ms");
        require(ctl.next_chunk(4096, true, true) == 128, "MIXED_BATCH=1 cold start stays 128");
        ctl.observe_chunk(128, 12.8, 4096, true);
        require(ctl.next_chunk(4096, true, true) == 192, "MIXED_BATCH=1 adapts by +64 up to 512");
    }

    // 5) Environment parsing & clamping
    {
#if !defined(_WIN32)
        unsetenv("STRATA_POLY_PREFILL_DECODE_GAP_MS");
        require(PrefillSliceConfig::from_env().decode_gap_ms == 0.0, "unset DECODE_GAP_MS defaults to 0.0");
        setenv("STRATA_POLY_PREFILL_DECODE_GAP_MS", "400", 1);
        require(std::fabs(PrefillSliceConfig::from_env().decode_gap_ms - 400.0) < 1e-9, "DECODE_GAP_MS=400");
        setenv("STRATA_POLY_PREFILL_DECODE_GAP_MS", "5", 1);
        require(std::fabs(PrefillSliceConfig::from_env().decode_gap_ms - 20.0) < 1e-9, "DECODE_GAP_MS clamps low to 20");
        setenv("STRATA_POLY_PREFILL_DECODE_GAP_MS", "25000", 1);
        require(std::fabs(PrefillSliceConfig::from_env().decode_gap_ms - 10000.0) < 1e-9, "DECODE_GAP_MS clamps high to 10000");
        unsetenv("STRATA_POLY_PREFILL_DECODE_GAP_MS");
#endif
    }
    std::printf("PASS prefill_slice_test (decode_gap_ms mode)\n");
}

void test_align_cache_every_for_max_rows() {
    using strata::poly::align_cache_every_for_max_rows;

    // 1) Default OFF: keeps original every regardless of max_rows.
    require(align_cache_every_for_max_rows(2048, 4096, false, false) == 2048,
            "align_cache_every OFF keeps every=2048");
    // 2) Enabled + implicit every + max_rows > every: raises every to max_rows.
    require(align_cache_every_for_max_rows(2048, 4096, false, true) == 4096,
            "align_cache_every ON raises every 2048 -> 4096");
    // 3) Explicit --prompt-cache-every always wins even when enabled.
    require(align_cache_every_for_max_rows(2048, 4096, true, true) == 2048,
            "align_cache_every ON preserves explicit --prompt-cache-every");
    // 4) Small max_rows (e.g. 1024 <= 2048): does not shrink every.
    require(align_cache_every_for_max_rows(2048, 1024, false, true) == 2048,
            "align_cache_every ON does not shrink every when max_rows <= every");
    // 5) Periodic checkpoints disabled (every == 0): stays 0.
    require(align_cache_every_for_max_rows(0, 4096, false, true) == 0,
            "align_cache_every ON keeps every=0");

#if !defined(_WIN32)
    unsetenv("STRATA_POLY_ALIGN_CACHE_EVERY");
    require(!PrefillSliceConfig::env_truthy("STRATA_POLY_ALIGN_CACHE_EVERY", false),
            "unset STRATA_POLY_ALIGN_CACHE_EVERY defaults to false");
    setenv("STRATA_POLY_ALIGN_CACHE_EVERY", "1", 1);
    require(PrefillSliceConfig::env_truthy("STRATA_POLY_ALIGN_CACHE_EVERY", false),
            "STRATA_POLY_ALIGN_CACHE_EVERY=1 parses true");
    setenv("STRATA_POLY_ALIGN_CACHE_EVERY", "0", 1);
    require(!PrefillSliceConfig::env_truthy("STRATA_POLY_ALIGN_CACHE_EVERY", false),
            "STRATA_POLY_ALIGN_CACHE_EVERY=0 parses false");
    unsetenv("STRATA_POLY_ALIGN_CACHE_EVERY");
#endif
    std::printf("PASS prefill_slice_test (align_cache_every_for_max_rows)\n");
}

}  // namespace

int main() {
    test_disabled_default_is_legacy_byte_identical();
    test_partial_cache_m4_never_shrinks_below_512();
    test_all_cached_multiples_of_64_and_adaptation();
    test_weight_floor_guard_prevents_collapse();
    test_simulated_clock_room_a_tpot_under_25ms();
    test_byield_min_remaining_512_alignment();
    test_batch_prefill_chunk_and_decode_cap();
    test_decode_gap_ms_mode();
    test_align_cache_every_for_max_rows();
    return 0;
}
