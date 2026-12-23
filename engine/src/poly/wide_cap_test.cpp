// src/poly/wide_cap_test.cpp - --partial-window's window rule and WideCap's rises and falls (wide_cap.hpp).
#include "wide_cap.hpp"

#include <cstdio>
#include <cstdlib>

using strata::poly::burst_window_cap;
using strata::poly::burst_window_slice_cap;
using strata::poly::partial_window;
using strata::poly::ro_burst_graph_cap;
using strata::poly::WideCap;
using strata::poly::widem_verify_logit_rows;

namespace {

int failures = 0;

void check(bool ok, const char* what, int line) {
    if (ok) return;
    std::fprintf(stderr, "wide_cap_test:%d: FAILED: %s\n", line, what);
    ++failures;
}
#define CHECK(x) check((x), #x, __LINE__)

// A full round of the block at the cap: cap - 1 guesses, all right, no CPU experts.
void full(WideCap& w, double cold = 0.0) { w.saw(false, w.cap(), w.cap() - 1, w.cap() - 1, cold, w.cap() * 2 - 1); }

void raise_to(WideCap& w, int cap) {
    for (int i = 0; i < 1000 && w.cap() < cap; ++i) full(w);
}

void test_partial_window() {
    // off, or not narrowed by the auto rule: the auto window as it was
    CHECK(partial_window(8, 2, true, 0, 3) == 2);
    CHECK(partial_window(8, 2, true, 2, 3) == 2);
    CHECK(partial_window(8, 8, true, 4, 3) == 8);    // all cached / STRATA_AUTO_WINDOW=0: no narrowing to undo
    CHECK(partial_window(4, 4, false, 8, 3) == 4);
    CHECK(partial_window(1, 1, true, 4, 3) == 1);
    // narrowed: the asked window, never above the model's own
    CHECK(partial_window(8, 2, true, 3, 3) == 3);
    CHECK(partial_window(8, 2, true, 4, 3) == 4);
    CHECK(partial_window(8, 2, true, 8, 3) == 8);
    CHECK(partial_window(4, 2, true, 8, 3) == 4);
    // a model that keeps a snapshot per guess: no more than kSnapPlaces + 1
    CHECK(partial_window(8, 2, false, 8, 3) == 4);
    CHECK(partial_window(4, 2, false, 3, 3) == 3);
}

void test_inactive() {
    WideCap off;
    CHECK(!off.active());
    WideCap two(2);
    CHECK(!two.active());
    for (int i = 0; i < 50; ++i) two.saw(false, 2, 1, 1, 0.0, 3);
    CHECK(two.cap() == 2 && two.backoffs() == 0);
}

void test_rise_and_ceiling() {
    WideCap w(4);
    CHECK(w.active() && w.cap() == 2);
    for (int i = 0; i < WideCap::kRaise - 1; ++i) full(w);
    CHECK(w.cap() == 2);
    full(w);
    CHECK(w.cap() == 3);
    for (int i = 0; i < WideCap::kRaise; ++i) full(w);
    CHECK(w.cap() == 4);
    for (int i = 0; i < 5 * WideCap::kRaise; ++i) full(w);
    CHECK(w.cap() == 4);   // never above hi
    CHECK(w.backoffs() == 0);
}

void test_streak_rules() {
    WideCap w(4);
    // a round that sent fewer guesses than the cap allows, all right: neutral
    for (int i = 0; i < WideCap::kRaise - 1; ++i) full(w);
    CHECK(w.streak() == WideCap::kRaise - 1);
    raise_to(w, 3);
    CHECK(w.cap() == 3 && w.streak() == 0);
    for (int i = 0; i < 4; ++i) full(w);
    w.saw(false, 2, 1, 1, 0.0, 3);   // Guesses took one guess under a cap of three, and it was right
    CHECK(w.streak() == 4 && w.cap() == 3);
    // a partial accept resets the streak
    w.saw(false, 3, 2, 1, 0.0, 5);
    CHECK(w.streak() == 0 && w.cap() == 3);
    // a lookup round and a one-token round teach nothing
    for (int i = 0; i < 3; ++i) full(w);
    w.saw(true, 8, 0, 0, 100.0, 8);
    w.saw(false, 1, 0, 0, 0.0, 1);
    CHECK(w.streak() == 3 && w.cap() == 3 && w.backoffs() == 0);
}

void test_acceptance_fall_and_hold() {
    WideCap w(4);
    raise_to(w, 4);
    CHECK(w.cap() == 4);
    // wide rounds with no right guess: the mean falls below kAccFloor within a few rounds
    int rounds = 0;
    while (w.cap() == 4 && rounds < 20) {
        w.saw(false, 4, 3, 0, 0.0, 7);
        ++rounds;
    }
    CHECK(w.cap() == 2 && w.backoffs() == 1);
    CHECK(rounds == 6);   // 0.875^n < 0.5 at n = 6
    CHECK(w.hold() == WideCap::kHold0);
    // no rise while the hold lasts, even with full rounds
    for (int i = 0; i < WideCap::kHold0 - 1; ++i) full(w);
    CHECK(w.cap() == 2);
    full(w);
    CHECK(w.cap() == 3);   // the hold is over and the streak was long enough
    // the next fall holds twice as long, up to kHoldMax
    raise_to(w, 4);
    for (int i = 0; i < 20 && w.cap() == 4; ++i) w.saw(false, 4, 3, 0, 0.0, 7);
    CHECK(w.backoffs() == 2 && w.hold() == 2 * WideCap::kHold0);
    int expect = 2 * WideCap::kHold0;
    for (int k = 0; k < 6; ++k) {
        while (w.hold() > 0) w.saw(false, 1, 0, 0, 0.0, 1);
        raise_to(w, 3);
        for (int i = 0; i < 20 && w.cap() == 3; ++i) w.saw(false, 3, 2, 0, 0.0, 5);
        expect = expect * 2 > WideCap::kHoldMax ? WideCap::kHoldMax : expect * 2;
        CHECK(w.hold() == expect);
    }
    CHECK(w.hold() == WideCap::kHoldMax);
    // kCalm rounds past the hold without a fall bring the hold back to kHold0
    while (w.hold() > 0) w.saw(false, 1, 0, 0, 0.0, 1);
    for (int i = 0; i < WideCap::kCalm; ++i) w.saw(false, 1, 0, 0, 0.0, 1);
    raise_to(w, 3);
    for (int i = 0; i < 20 && w.cap() == 3; ++i) w.saw(false, 3, 2, 0, 0.0, 5);
    CHECK(w.hold() == WideCap::kHold0);
}

void test_cold_spike() {
    WideCap w(4);
    // With a base of one CPU expert per row, the spike threshold is 6 on Metal and 3 elsewhere.
#if defined(STRATA_GPU_METAL)
    constexpr double threshold = 6.0;
#else
    constexpr double threshold = 3.0;
#endif
    for (int i = 0; i < WideCap::kRaise; ++i) w.saw(false, 2, 1, 1, 3.0, 3);
    CHECK(w.cap() == 3);
    CHECK(w.base_cold() > 0.99 && w.base_cold() < 1.01);
    // A round under the threshold must not count toward a spike
    w.saw(false, 3, 2, 2, (threshold - 0.1) * 5, 5);
    CHECK(w.cap() == 3 && w.backoffs() == 0);
    // one spike alone does not fall; a calm round between two spikes resets the count
    w.saw(false, 3, 2, 2, (threshold + 1.0) * 5, 5);
    CHECK(w.cap() == 3);
    w.saw(false, 3, 2, 2, 1.0 * 5, 5);
    w.saw(false, 3, 2, 2, (threshold + 1.0) * 5, 5);
    CHECK(w.cap() == 3 && w.backoffs() == 0);
    // two in a row fall, even with every guess right
    w.saw(false, 3, 2, 2, (threshold + 1.0) * 5, 5);
    CHECK(w.cap() == 2 && w.backoffs() == 1);
#if defined(STRATA_GPU_METAL)
    // Metal high-hit-rate regime (base_ ~ 0.5 cold/row, kSpikeAdd = 4.0): 2 normal cold experts/row must NOT trip a spike
    WideCap hi(4);
    for (int i = 0; i < WideCap::kRaise; ++i) hi.saw(false, 2, 1, 1, 1.5, 3);
    CHECK(hi.cap() == 3 && hi.base_cold() > 0.49 && hi.base_cold() < 0.51);
    for (int i = 0; i < 6; ++i) hi.saw(false, 3, 2, 2, 2.0 * 5, 5);
    CHECK(hi.cap() == 3 && hi.backoffs() == 0);
#endif
    // zero rows and negative counts are harmless
    WideCap z(4);
    z.saw(false, 2, 1, 1, -5.0, 0);
    CHECK(z.base_cold() == 0.0);
}

void test_answer_start() {
    WideCap w(4);
    for (int i = 0; i < WideCap::kRaise; ++i) w.saw(false, 2, 1, 1, 3.0, 3);
    CHECK(w.cap() == 3);
    // force a backoff so hold_ and backoffs_ are non-zero before the next answer starts
    for (int i = 0; i < 20 && w.cap() == 3; ++i) w.saw(false, 3, 2, 0, 0.0, 5);
    CHECK(w.backoffs() == 1 && w.hold() == WideCap::kHold0);
    const double base = w.base_cold();
    const double acc = w.acceptance();
    w.start();
    CHECK(w.cap() == 2 && w.streak() == 0);
    // start() halves/caps cross-request hold_ (kHold0 -> kHold0 / 2) and resets next_hold_ to kHold0
    CHECK(w.hold() == WideCap::kHold0 / 2 && w.backoffs() == 1);
    CHECK(w.base_cold() == base && w.acceptance() == acc);
    // decayed hold_ still blocks raising until it counts down
    for (int i = 0; i < WideCap::kHold0 / 2 - 1; ++i) full(w);
    CHECK(w.cap() == 2);
    full(w);
    CHECK(w.cap() == 3);
    // next fall after start() uses reset next_hold_ == kHold0 (not doubled 2 * kHold0)
    for (int i = 0; i < 20 && w.cap() == 3; ++i) w.saw(false, 3, 2, 0, 0.0, 5);
    CHECK(w.hold() == WideCap::kHold0);
    // verify large hold_ (e.g. kHoldMax) is capped to kHold0 on start()
    for (int k = 0; k < 5; ++k) {
        while (w.hold() > 0) w.saw(false, 1, 0, 0, 0.0, 1);
        raise_to(w, 3);
        for (int i = 0; i < 20 && w.cap() == 3; ++i) w.saw(false, 3, 2, 0, 0.0, 5);
    }
    CHECK(w.hold() == WideCap::kHoldMax);
    w.start();
    CHECK(w.hold() == WideCap::kHold0);
}

void test_burst_window_cap() {
    constexpr size_t kRec = 16u * 1024u * 1024u;   // ~64 MiB f32 recurrent state
    constexpr int kStage = 32;

    // 1. rec_n == 0 (pure attention model, no recurrent state): 15 (partial) / 64 (all_cached)
    CHECK(burst_window_cap(/*opt_window=*/2, /*rows=*/64, /*all_cached=*/false, /*rec_n=*/0,
                           /*snap_available=*/false, /*snap_alloc_bytes=*/0, /*has_draft=*/false,
                           /*ro_max_rows=*/0, kStage) == 15);
    CHECK(burst_window_cap(2, 64, true, 0, false, 0, false, 0, kStage) == 64);
    CHECK(burst_window_cap(8, 64, false, 0, false, 0, true, 0, kStage) == 15);
    CHECK(burst_window_cap(8, 64, true, 0, false, 0, true, 0, kStage) == 64);

    // 2. rec_n > 0 with snap_alloc_bytes >= rec_n * 4 (f32 1 slot, or fp16/bf16 >= 2 slots): 15 / 64
    CHECK(burst_window_cap(2, 64, false, kRec, true, kRec * 4, false, 0, kStage) == 15);
    CHECK(burst_window_cap(2, 64, true, kRec, true, kRec * 4, false, 0, kStage) == 64);
    CHECK(burst_window_cap(4, 64, false, kRec, true, kRec * 6, true, 0, kStage) == 15);   // fp16 3 slots
    CHECK(burst_window_cap(4, 64, true, kRec, true, kRec * 6, true, 0, kStage) == 64);

    // 3. rec_n > 0 with snap_alloc_bytes == rec_n * 2 (fp16/bf16 1 slot), RO verify inactive -> opt_window
    CHECK(burst_window_cap(2, 64, false, kRec, true, kRec * 2, false, 0, kStage) == 2);
    CHECK(burst_window_cap(2, 64, true, kRec, true, kRec * 2, false, 0, kStage) == 2);
    CHECK(burst_window_cap(8, 64, true, kRec, true, kRec * 2, false, 0, kStage) == 8);
    CHECK(burst_window_cap(4, 64, true, kRec, true, kRec * 4 - 1, false, 0, kStage) == 4);   // 1 byte short

    // 4. rec_n > 0 with snap_alloc_bytes == rec_n * 2, RO verify active (ro_max_rows == 15), !has_draft
    //    -> capped at 15 (strictly < kStageRows), even when all_cached == true
    CHECK(burst_window_cap(2, 64, false, kRec, true, kRec * 2, false, 15, kStage) == 15);
    CHECK(burst_window_cap(2, 64, true, kRec, true, kRec * 2, false, 15, kStage) == 15);
    CHECK(burst_window_cap(8, 64, true, kRec, true, kRec * 2, false, 15, kStage) == 15);
    // Even if ro_max_rows >= kStageRows, RO burst cap stays strictly < kStageRows (31) and <= 15 on partial cache
    CHECK(burst_window_cap(2, 64, true, kRec, true, kRec * 2, false, 64, kStage) == kStage - 1);
    CHECK(burst_window_cap(2, 64, false, kRec, true, kRec * 2, false, 64, kStage) == 15);

    // 5. rec_n > 0 with snap_alloc_bytes == rec_n * 2, RO verify active, has_draft == true -> opt_window
    CHECK(burst_window_cap(2, 64, false, kRec, true, kRec * 2, true, 15, kStage) == 2);
    CHECK(burst_window_cap(2, 64, true, kRec, true, kRec * 2, true, 15, kStage) == 2);
    CHECK(burst_window_cap(8, 64, true, kRec, true, kRec * 2, true, 15, kStage) == 8);

    // Edge cases: snap_ unavailable despite non-zero shared step_snap_ bytes, small rows, ro_max_rows < opt_window,
    // and rec_n overflow guard.
    CHECK(burst_window_cap(2, 64, true, kRec, false, kRec * 8, false, 0, kStage) == 2);
    CHECK(burst_window_cap(2, 10, true, kRec, true, kRec * 2, false, 15, kStage) == 10);
    CHECK(burst_window_cap(8, 64, true, kRec, true, kRec * 2, false, 4, kStage) == 8);
    CHECK(burst_window_cap(2, 64, true, kRec, true, kRec * 2, false, 1, kStage) == 2);
    CHECK(burst_window_cap(2, 64, true, SIZE_MAX, true, kRec * 4, false, 0, kStage) == 2);
}

void test_widem_verify_policy() {
    // 1. RO burst graph cap: default 15, opt-in 16; wn non-collision with halves slot [wn, 3*wn).
    CHECK(ro_burst_graph_cap(false) == 15);
    CHECK(ro_burst_graph_cap(true) == 16);
    {
        const int opt_window = 8;
        const size_t wn_off = (size_t) std::max(opt_window, ro_burst_graph_cap(false));
        const size_t wn_on = (size_t) std::max(opt_window, ro_burst_graph_cap(true));
        CHECK(wn_off == 15u);
        CHECK(wn_on == 16u);
        // For n=16, rec = n - 1 = 15 must lie strictly below wn_on so it never collides with halves[0] = wn_on.
        CHECK((size_t) (16 - 1) < wn_on);
    }

    // 2. wlogits_rows_ floor: strictly 0 when OFF (0 extra VRAM), min(rows, 16) when ON.
    CHECK(widem_verify_logit_rows(false, 64) == 0);
    CHECK(widem_verify_logit_rows(false, 16) == 0);
    CHECK(widem_verify_logit_rows(false, 0) == 0);
    CHECK(widem_verify_logit_rows(true, 64) == 16);
    CHECK(widem_verify_logit_rows(true, 16) == 16);
    CHECK(widem_verify_logit_rows(true, 12) == 12);
    CHECK(widem_verify_logit_rows(true, 0) == 0);
    CHECK(widem_verify_logit_rows(true, -4) == 0);

    // 3. burst_window LM head slice_cap:
    //    OFF -> min({wlogits_rows, opt_window, 8})
    CHECK(burst_window_slice_cap(8, 8, false) == 8);
    CHECK(burst_window_slice_cap(16, 8, false) == 8);
    CHECK(burst_window_slice_cap(32, 8, false) == 8);
    CHECK(burst_window_slice_cap(16, 2, false) == 2);
    CHECK(burst_window_slice_cap(4, 8, false) == 4);
    CHECK(burst_window_slice_cap(0, 8, false) == 1);
    //    ON with wlogits_rows >= 16 -> 16 (single LM head pass for M=9..16)
    CHECK(burst_window_slice_cap(16, 8, true) == 16);
    CHECK(burst_window_slice_cap(32, 8, true) == 16);
    CHECK(burst_window_slice_cap(16, 2, true) == 16);
    CHECK(burst_window_slice_cap(16, 8, true, /*use_picks=*/true, /*d_picks_rows=*/64) == 16);
    CHECK(burst_window_slice_cap(16, 8, true, /*use_picks=*/true, /*d_picks_rows=*/16) == 16);
    CHECK(burst_window_slice_cap(16, 8, true, /*use_picks=*/true, /*d_picks_rows=*/12) == 12);
    //    ON defensive fallback if wlogits_rows < 16
    CHECK(burst_window_slice_cap(15, 8, true) == 8);
    CHECK(burst_window_slice_cap(8, 8, true) == 8);
    CHECK(burst_window_slice_cap(4, 8, true) == 4);
}

}  // namespace

int main() {
    test_partial_window();
    test_burst_window_cap();
    test_widem_verify_policy();
    test_inactive();
    test_rise_and_ceiling();
    test_streak_rules();
    test_acceptance_fall_and_hold();
    test_cold_spike();
    test_answer_start();
    if (failures) {
        std::fprintf(stderr, "wide_cap_test: %d failed\n", failures);
        return 1;
    }
    std::printf("wide_cap_test: ok\n");
    return 0;
}
