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

}  // namespace

int main() {
    test_disabled_default_is_legacy_byte_identical();
    test_partial_cache_m4_never_shrinks_below_512();
    test_all_cached_multiples_of_64_and_adaptation();
    test_weight_floor_guard_prevents_collapse();
    test_simulated_clock_room_a_tpot_under_25ms();
    test_byield_min_remaining_512_alignment();
    return 0;
}
