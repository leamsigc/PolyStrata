// metal/poly_tests/online_tune_test.cpp - Unit tests for zero-disk-cache OnlineTwoWayBandit.
#include "online_tune.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

using strata::poly::metal_detail::OnlineBanditConfig;
using strata::poly::metal_detail::OnlineBanditPick;
using strata::poly::metal_detail::OnlineTwoWayBandit;

int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL online_tune_test.cpp:%d: %s\n", line, expr);
        ++g_fail;
    }
}

#define CHECK(x) check((x), #x, __LINE__)

bool near(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) <= eps;
}

void test_warmup_and_margin_gating() {
    // Case A: arm1 = 0.97 * arm0 -> does NOT beat 0.95 win ratio, keeps conservative arm 0.
    OnlineTwoWayBandit b_keep;
    const int want_arms[4] = {0, 1, 0, 1};
    const double vals_a[4] = {1.00, 0.97, 1.00, 0.97};
    for (int i = 0; i < 4; ++i) {
        CHECK(!b_keep.warmed_up());
        const OnlineBanditPick p = b_keep.pick();
        CHECK(p.arm == want_arms[i]);
        CHECK(p.measure);
        b_keep.record(p.arm, vals_a[i]);
    }
    CHECK(b_keep.warmed_up());
    CHECK(b_keep.samples(0) == 2 && b_keep.samples(1) == 2);
    CHECK(near(b_keep.ema(0), 1.00));
    CHECK(near(b_keep.ema(1), 0.97));
    CHECK(b_keep.winner() == 0);
    // Steady state immediately after warmup exploits arm 0 with zero measurement overhead.
    for (int i = 0; i < 15; ++i) {
        const OnlineBanditPick p = b_keep.pick();
        CHECK(p.arm == 0);
        CHECK(!p.measure);
    }

    // Case B: arm1 = 0.90 * arm0 -> beats 0.95 win ratio, switches to arm 1.
    OnlineTwoWayBandit b_win;
    const double vals_b[4] = {1.00, 0.90, 1.00, 0.90};
    for (int i = 0; i < 4; ++i) {
        const OnlineBanditPick p = b_win.pick();
        CHECK(p.arm == want_arms[i] && p.measure);
        b_win.record(p.arm, vals_b[i]);
    }
    CHECK(b_win.warmed_up());
    CHECK(b_win.winner() == 1);
    for (int i = 0; i < 15; ++i) {
        const OnlineBanditPick p = b_win.pick();
        CHECK(p.arm == 1 && !p.measure);
    }
}

void test_exponential_backoff_and_pair_reprobe() {
    OnlineTwoWayBandit b;
    // Warmup: arm 1 clearly wins (0.80 vs 1.00).
    for (int i = 0; i < 4; ++i) {
        const OnlineBanditPick p = b.pick();
        CHECK(p.measure);
        b.record(p.arm, p.arm == 0 ? 1.00 : 0.80);
    }
    CHECK(b.winner() == 1);
    CHECK(b.backoff() == 0);
    CHECK(b.reprobe_interval() == 16);

    const std::vector<int> expected_intervals = {16, 32, 64, 128, 256, 256};
    for (size_t step = 0; step < expected_intervals.size(); ++step) {
        const int iv = expected_intervals[step];
        CHECK(b.reprobe_interval() == iv);
        // iv - 1 unmeasured steady-state calls on winner (arm 1)
        for (int c = 0; c < iv - 1; ++c) {
            const OnlineBanditPick p = b.pick();
            CHECK(p.arm == 1 && !p.measure);
        }
        // Call iv: re-probes non-winner (arm 0) with measure=true
        const OnlineBanditPick p_non = b.pick();
        CHECK(p_non.arm == 0 && p_non.measure);
        b.record(p_non.arm, 1.00);
        // Very next call: refreshes winner (arm 1) with measure=true
        const OnlineBanditPick p_win = b.pick();
        CHECK(p_win.arm == 1 && p_win.measure);
        b.record(p_win.arm, 0.80);
        CHECK(b.winner() == 1);
    }
    CHECK(b.backoff() == 4);
    CHECK(b.reprobe_interval() == 256);
}

void test_regime_reversal_resets_backoff() {
    OnlineTwoWayBandit b;
    // Warmup: arm 1 (hybrid SME) starts faster (0.80 vs 1.00).
    for (int i = 0; i < 4; ++i) {
        const OnlineBanditPick p = b.pick();
        b.record(p.arm, p.arm == 0 ? 1.00 : 0.80);
    }
    CHECK(b.winner() == 1);

    // Advance through 2 stable re-probe cycles so backoff > 0 (16 -> 32 -> 64).
    for (int iv : {16, 32}) {
        for (int c = 0; c < iv - 1; ++c) {
            const OnlineBanditPick p = b.pick();
            CHECK(p.arm == 1 && !p.measure);
        }
        const OnlineBanditPick p0 = b.pick();
        CHECK(p0.arm == 0 && p0.measure);
        b.record(0, 1.00);
        const OnlineBanditPick p1 = b.pick();
        CHECK(p1.arm == 1 && p1.measure);
        b.record(1, 0.80);
    }
    CHECK(b.backoff() == 2);
    CHECK(b.reprobe_interval() == 64);

    // Regime reversal: host CPU contention makes arm 1 slow (2.20 vs arm 0's 1.00).
    // Next re-probe at interval 64 refreshes arm 0 (1.00) then arm 1 (2.20):
    // ema[1] = 0.25*2.20 + 0.75*0.80 = 1.15 > 0.95 * 1.00 -> flips immediately to arm 0 and resets backoff to 0!
    for (int c = 0; c < 63; ++c) {
        const OnlineBanditPick p = b.pick();
        CHECK(p.arm == 1 && !p.measure);
    }
    const OnlineBanditPick p_non = b.pick();
    CHECK(p_non.arm == 0 && p_non.measure);
    b.record(0, 1.00);
    const OnlineBanditPick p_win = b.pick();
    CHECK(p_win.arm == 1 && p_win.measure);
    b.record(1, 2.20);

    CHECK(b.winner() == 0);
    CHECK(b.backoff() == 0);
    CHECK(b.reprobe_interval() == 16);

    // Now simulate host becoming idle again (arm 1 drops to 0.70): lagging arm uses behind_alpha=0.50:
    // ema[1] = 0.50*0.70 + 0.50*1.15 = 0.925 <= 0.95*1.00 -> flips back to arm 1 on the very first re-probe!
    for (int c = 0; c < 15; ++c) {
        const OnlineBanditPick p = b.pick();
        CHECK(p.arm == 0 && !p.measure);
    }
    const OnlineBanditPick p_rec = b.pick();
    CHECK(p_rec.arm == 1 && p_rec.measure);
    b.record(1, 0.70);
    CHECK(b.winner() == 1);
    CHECK(b.backoff() == 0);
    CHECK(b.reprobe_interval() == 16);
}

void test_invalid_samples_and_reset() {
    OnlineTwoWayBandit b;
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    b.record(-1, 1.0);
    b.record(2, 1.0);
    b.record(0, 0.0);
    b.record(0, -1.5);
    b.record(0, qnan);
    b.record(0, inf);
    b.record(1, -inf);
    CHECK(b.samples(0) == 0 && b.samples(1) == 0);
    CHECK(b.samples(-1) == 0 && b.samples(2) == 0);
    CHECK(near(b.ema(-1), 0.0) && near(b.ema(2), 0.0));
    CHECK(!b.warmed_up() && b.winner() == 0);

    for (int i = 0; i < 4; ++i) {
        const OnlineBanditPick p = b.pick();
        b.record(p.arm, p.arm == 0 ? 1.0 : 0.7);
    }
    CHECK(b.warmed_up() && b.winner() == 1);
    // Invalid samples after warmup must not corrupt EMA or winner
    const double ema0 = b.ema(0), ema1 = b.ema(1);
    b.record(1, qnan);
    b.record(1, inf);
    b.record(1, 0.0);
    b.record(1, -2.0);
    CHECK(near(b.ema(0), ema0) && near(b.ema(1), ema1));
    CHECK(b.samples(0) == 2 && b.samples(1) == 2);
    CHECK(b.winner() == 1);

    b.reset();
    CHECK(!b.warmed_up() && b.samples(0) == 0 && b.samples(1) == 0);
    CHECK(b.winner() == 0 && b.backoff() == 0);
    CHECK(near(b.ema(0), 0.0) && near(b.ema(1), 0.0));
}

}  // namespace

int main() {
    test_warmup_and_margin_gating();
    test_exponential_backoff_and_pair_reprobe();
    test_regime_reversal_resets_backoff();
    test_invalid_samples_and_reset();
    if (g_fail != 0) {
        std::fprintf(stderr, "online_tune_test: %d checks failed\n", g_fail);
        return 1;
    }
    std::printf("online_tune_test: OK\n");
    return 0;
}
