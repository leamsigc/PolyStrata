// metal/poly_tests/poly_batch_budget_test.cpp - Standalone unit test suite for
// Phase 3 data-driven MoE concave-cost adaptive cross-lane verification budget allocator.
#include "batch_budget.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <vector>

namespace {

using strata::poly::BatchBudgetAllocator;
using strata::poly::BudgetPlan;
using strata::poly::ConcaveStepCostModel;
using strata::poly::LaneDraftInput;
using strata::poly::MultiLaneDepthCalibrator;
using strata::poly::parse_batch_adapt_budget_env;

int g_fail = 0;
int g_pass_checks = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL poly_batch_budget_test.cpp:%d: %s\n", line, expr);
        ++g_fail;
    } else {
        ++g_pass_checks;
    }
}

#define CHECK(x) check_impl((x), #x, __LINE__)

bool near(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) <= eps;
}

bool rel_near(double got, double want, double rel_tol) {
    const double denom = std::max(std::fabs(want), 1e-12);
    return std::fabs(got - want) / denom <= rel_tol;
}

struct XorShift64 {
    uint64_t state;
    explicit XorShift64(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next_u64() {
        uint64_t x = state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        state = x;
        return x;
    }
    double uniform(double lo, double hi) {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return lo + u * (hi - lo);
    }
    int randint(int lo, int hi) {
        return lo + static_cast<int>(next_u64() % static_cast<uint64_t>(hi - lo + 1));
    }
};

// -----------------------------------------------------------------------------
// 1. Basis & Cold-Start Safety
// -----------------------------------------------------------------------------
void test_basis_and_cold_start() {
    // Exact MoE coupon-collector basis verification: E=128, k=8 (p = 1/16).
    ConcaveStepCostModel moe(128, 8, 64, 64);
    CHECK(near(moe.basis_phi(1), 1.0, 1e-15));
    CHECK(near(moe.basis_phi(0), 1.0, 1e-15));   // clamped R < 1 -> 1
    CHECK(near(moe.basis_phi(-5), 1.0, 1e-15));

    const double p = 8.0 / 128.0;
    double geo_sum = 0.0;
    double pow_q = 1.0;
    for (int r = 1; r <= 64; ++r) {
        geo_sum += pow_q;
        pow_q *= (1.0 - p);
        const double closed = (1.0 - std::pow(1.0 - p, static_cast<double>(r))) / p;
        const double phi = moe.basis_phi(r);
        CHECK(near(phi, geo_sum, 1e-12));
        CHECK(near(phi, closed, 1e-12));
    }

    // Strict monotonicity & strict concavity for R = 1..63.
    for (int r = 2; r <= 63; ++r) {
        const double d_prev = moe.basis_phi(r) - moe.basis_phi(r - 1);
        const double d_next = moe.basis_phi(r + 1) - moe.basis_phi(r);
        CHECK(d_prev > 0.0);
        CHECK(d_next > 0.0);
        CHECK(d_prev > d_next);
    }

    // Dense / invalid metadata fallback -> exact linear phi(R) = R.
    const std::array<std::pair<int, int>, 6> dense_cases = {{
        {0, 0},
        {1, 1},
        {1, 0},
        {64, 0},
        {64, -4},
        {64, 64},
    }};
    for (const auto& [E, k] : dense_cases) {
        ConcaveStepCostModel m(E, k, 32, 64);
        for (int r = 1; r <= 32; ++r) {
            CHECK(near(m.basis_phi(r), static_cast<double>(r), 1e-15));
        }
    }
    ConcaveStepCostModel k_gt_e(16, 32, 32, 64);
    for (int r = 1; r <= 16; ++r) {
        CHECK(near(k_gt_e.basis_phi(r), static_cast<double>(r), 1e-15));
    }

    // Clamping of max_rows and fresh_rounds.
    ConcaveStepCostModel clamp_lo(128, 8, 0, 1);
    CHECK(clamp_lo.max_rows() == 1);
    CHECK(clamp_lo.fresh_rounds() == 4);
    ConcaveStepCostModel clamp_hi(128, 8, 999, 99999);
    CHECK(clamp_hi.max_rows() == ConcaveStepCostModel::kMaxRows);
    CHECK(clamp_hi.fresh_rounds() == 10000);

    // Stage 0 (0 observations): dimensionless concave prior, zero hardcoded ms constants.
    CHECK(!moe.has_observations());
    CHECK(!moe.has_fitted());
    CHECK(moe.fresh_distinct_count() == 0);
    CHECK(near(moe.draft_ms(), 0.0, 1e-15));
    const auto p0 = moe.params();
    CHECK(near(p0.c0, 1.0, 1e-15));
    CHECK(near(p0.c1, 0.0, 1e-15));
    CHECK(near(p0.c2, 0.15, 1e-15));
    CHECK(near(moe.predict_ms(1), 1.0, 1e-15));
    for (int r = 2; r <= 31; ++r) {
        const double d1 = moe.predict_ms(r) - moe.predict_ms(r - 1);
        const double d2 = moe.predict_ms(r + 1) - moe.predict_ms(r);
        CHECK(d1 > 0.0 && d2 > 0.0 && d1 > d2);
    }
    // Stage 0 unit-safety: dimensionless prior MUST ignore real-ms draft_override_ms so first step
    // is never swamped by real millisecond drafter times.
    CHECK(near(moe.total_ms(1, 25.0), moe.predict_ms(1), 1e-15));
    CHECK(near(moe.total_ms(8, 25.0), moe.predict_ms(8), 1e-15));
    CHECK(near(moe.total_ms(31, 100.0), moe.predict_ms(31), 1e-15));
    {
        const float p0_probs[7] = {0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f};
        std::array<LaneDraftInput, 4> p0_lanes{};
        for (auto& L : p0_lanes) L = LaneDraftInput{p0_probs, 7, 64, 512, 8, false};
        MultiLaneDepthCalibrator p0_cal;
        BatchBudgetAllocator p0_alloc;
        const BudgetPlan plan_no_draft = p0_alloc.allocate(p0_lanes.data(), 4, 31, moe, p0_cal, false, -1.0);
        const BudgetPlan plan_hi_draft = p0_alloc.allocate(p0_lanes.data(), 4, 31, moe, p0_cal, false, 25.0);
        CHECK(plan_no_draft.total_rows == plan_hi_draft.total_rows);
        for (int i = 0; i < 4; ++i) {
            CHECK(plan_no_draft.win_counts[static_cast<size_t>(i)] ==
                  plan_hi_draft.win_counts[static_cast<size_t>(i)]);
        }
    }

    // Stage 1 (single distinct R0): exact scaling across arbitrary time scales (hardware agnostic).
    for (double y_r0 : {0.234, 23.4, 2340.0}) {
        ConcaveStepCostModel s1(128, 8, 32, 64);
        s1.observe_step(8, y_r0, 1.5);
        CHECK(s1.has_observations());
        CHECK(!s1.has_fitted());
        CHECK(s1.fresh_distinct_count() == 1);
        CHECK(rel_near(s1.predict_ms(8), y_r0, 1e-12));
        CHECK(near(s1.draft_ms(), 1.5, 1e-12));
        CHECK(near(s1.total_ms(8), y_r0 + 1.5, 1e-11));
        CHECK(near(s1.total_ms(8, 4.2), y_r0 + 4.2, 1e-11));
        const auto ps1 = s1.params();
        CHECK(ps1.c0 > 0.0);
        CHECK(near(ps1.c1, 0.0, 1e-15));
        CHECK(rel_near(ps1.c2, 0.15 * ps1.c0, 1e-12));
        for (int r = 2; r <= 31; ++r) {
            const double d1 = s1.predict_ms(r) - s1.predict_ms(r - 1);
            const double d2 = s1.predict_ms(r + 1) - s1.predict_ms(r);
            CHECK(d1 > 0.0 && d2 > 0.0 && d1 > d2);
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Data-Driven Concave vs Linear Fitting & Hardware Agnosticism
// -----------------------------------------------------------------------------
void test_concave_vs_linear_and_hardware_agnosticism() {
    // 2A. M5-like concave all-VRAM latency curve.
    ConcaveStepCostModel m5(128, 8, 32, 64);
    const auto m5_true = [&](int r) {
        return 12.0 + 0.15 * static_cast<double>(r - 1) + 0.65 * (m5.basis_phi(r) - 1.0);
    };
    const std::array<int, 7> sample_rs = {2, 4, 8, 12, 16, 24, 32};
    for (int rep = 0; rep < 3; ++rep) {
        for (int r : sample_rs) {
            m5.observe_step(r, m5_true(r), 1.2);
        }
    }
    CHECK(m5.has_observations());
    CHECK(m5.has_fitted());
    CHECK(m5.fresh_distinct_count() == 7);
    for (int r = 1; r <= 32; ++r) {
        CHECK(rel_near(m5.predict_ms(r), m5_true(r), 0.02));
    }
    CHECK(near(m5.total_ms(16, 3.5), m5.predict_ms(16) + 3.5, 1e-11));
    for (int r = 2; r <= 31; ++r) {
        const double d1 = m5.predict_ms(r) - m5.predict_ms(r - 1);
        const double d2 = m5.predict_ms(r + 1) - m5.predict_ms(r);
        CHECK(d1 >= 0.0 && d2 >= 0.0 && d1 + 1e-12 >= d2);
    }

    // 2B. M4-like high-spill steeper latency curve.
    ConcaveStepCostModel m4(128, 8, 32, 64);
    const auto m4_true = [&](int r) {
        return 35.0 + 2.5 * static_cast<double>(r - 1) + 12.0 * (m4.basis_phi(r) - 1.0);
    };
    for (int rep = 0; rep < 3; ++rep) {
        for (int r : sample_rs) {
            m4.observe_step(r, m4_true(r), 1.2);
        }
    }
    CHECK(m4.has_fitted());
    for (int r = 1; r <= 32; ++r) {
        CHECK(rel_near(m4.predict_ms(r), m4_true(r), 0.02));
    }

    // Same 4 moderate-confidence lanes: M4 spill hardware MUST allocate far fewer rows than M5!
    const float mod_probs[7] = {0.72f, 0.72f, 0.72f, 0.72f, 0.72f, 0.72f, 0.72f};
    std::array<LaneDraftInput, 4> lanes{};
    for (auto& L : lanes) {
        L.probs = mod_probs;
        L.avail = 7;
        L.rem_new = 64;
        L.rem_ctx = 512;
        L.max_win = 8;
        L.stop = false;
    }
    MultiLaneDepthCalibrator cal;
    BatchBudgetAllocator alloc;
    const BudgetPlan plan_m5 = alloc.allocate(lanes.data(), 4, 32, m5, cal);
    const BudgetPlan plan_m4 = alloc.allocate(lanes.data(), 4, 32, m4, cal);
    CHECK(plan_m5.total_rows > plan_m4.total_rows + 4);
    CHECK(plan_m4.total_rows <= 12);
    CHECK(plan_m5.total_rows >= 16);

    // 2C. Strictly linear data on MoE metadata -> NNLS fits c2 ~ 0 and matches linear accurately.
    ConcaveStepCostModel lin_moe(128, 8, 32, 64);
    const auto lin_true = [](int r) { return 10.0 + 1.5 * static_cast<double>(r - 1); };
    for (int rep = 0; rep < 3; ++rep) {
        for (int r : {2, 4, 8, 16, 24}) {
            lin_moe.observe_step(r, lin_true(r), 0.0);
        }
    }
    CHECK(lin_moe.has_fitted());
    const auto lp = lin_moe.params();
    CHECK(lp.c2 < 1e-2);
    CHECK(rel_near(lp.c0, 10.0, 0.01));
    CHECK(rel_near(lp.c1, 1.5, 0.01));
    for (int r = 1; r <= 32; ++r) {
        CHECK(rel_near(lin_moe.predict_ms(r), lin_true(r), 0.01));
    }

    // 2D. Strictly linear data on dense metadata (collinear ell == psi) -> accurate prediction.
    ConcaveStepCostModel lin_dense(1, 1, 32, 64);
    for (int r : {2, 4, 8, 16, 24}) {
        lin_dense.observe_step(r, lin_true(r), 0.0);
    }
    CHECK(lin_dense.has_fitted());
    for (int r = 1; r <= 32; ++r) {
        CHECK(rel_near(lin_dense.predict_ms(r), lin_true(r), 0.01));
    }

    // 2E. Noisy inverted observations (larger R measures faster) -> NNLS stays monotone & concave.
    ConcaveStepCostModel noisy(128, 8, 32, 64);
    noisy.observe_step(4, 20.0);
    noisy.observe_step(16, 15.0);
    CHECK(noisy.has_fitted());
    CHECK(noisy.params().c0 > 0.0);
    CHECK(noisy.params().c1 >= 0.0);
    CHECK(noisy.params().c2 >= 0.0);
    for (int r = 2; r <= 32; ++r) {
        CHECK(noisy.predict_ms(r) >= noisy.predict_ms(r - 1) - 1e-12);
    }

    // 2F. Concave vs Linear allocation divergence test with MATCHED T(4) and T(16)!
    // E=32, k=8 (p=0.25) gives clear MoE saturation concavity.
    ConcaveStepCostModel model_concave(32, 8, 32, 64);
    ConcaveStepCostModel model_linear(32, 8, 32, 64);

    const auto true_concave = [&](int r) {
        return 5.0 + 10.0 * (model_concave.basis_phi(r) - 1.0);
    };
    const double t4 = true_concave(4);
    const double t16 = true_concave(16);
    const double lin_slope = (t16 - t4) / 12.0;
    const double lin_c0 = t4 - 3.0 * lin_slope;
    const auto true_linear = [&](int r) {
        return lin_c0 + lin_slope * static_cast<double>(r - 1);
    };
    CHECK(near(true_concave(4), true_linear(4), 1e-12));
    CHECK(near(true_concave(16), true_linear(16), 1e-12));

    for (int rep = 0; rep < 3; ++rep) {
        for (int r : {2, 4, 8, 12, 16, 24}) {
            model_concave.observe_step(r, true_concave(r), 0.0);
            model_linear.observe_step(r, true_linear(r), 0.0);
        }
    }
    CHECK(rel_near(model_concave.predict_ms(4), model_linear.predict_ms(4), 0.005));
    CHECK(rel_near(model_concave.predict_ms(16), model_linear.predict_ms(16), 0.005));

    const float div_probs[7] = {0.65f, 0.65f, 0.65f, 0.65f, 0.65f, 0.65f, 0.65f};
    std::array<LaneDraftInput, 4> div_lanes{};
    for (auto& L : div_lanes) {
        L.probs = div_probs;
        L.avail = 7;
        L.rem_new = 64;
        L.rem_ctx = 512;
        L.max_win = 8;
        L.stop = false;
    }

    const BudgetPlan p_conc = alloc.allocate(div_lanes.data(), 4, 28, model_concave, cal);
    const BudgetPlan p_lin = alloc.allocate(div_lanes.data(), 4, 28, model_linear, cal);

    // Concave MoE curve flattens after saturation, so allocator profitably uses deeper windows;
    // linear curve keeps constant high marginal cost, so allocator stops much earlier.
    CHECK(p_conc.total_rows > p_lin.total_rows + 4);
    CHECK(p_conc.win_counts != p_lin.win_counts);

    // Each plan must strictly beat the other when evaluated on its own true latency curve!
    const double conc_on_conc = p_conc.expected_tokens / true_concave(p_conc.total_rows);
    const double lin_on_conc = p_lin.expected_tokens / true_concave(p_lin.total_rows);
    CHECK(conc_on_conc > lin_on_conc * 1.05);

    const double lin_on_lin = p_lin.expected_tokens / true_linear(p_lin.total_rows);
    const double conc_on_lin = p_conc.expected_tokens / true_linear(p_conc.total_rows);
    CHECK(lin_on_lin > conc_on_lin * 1.05);
}

// -----------------------------------------------------------------------------
// 3. Outlier Resistance, Exclusions & Freshness Aging
// -----------------------------------------------------------------------------
void test_outliers_exclusions_and_freshness() {
    ConcaveStepCostModel m(128, 8, 32, 64);
    for (int i = 0; i < 6; ++i) {
        m.observe_step(4, 15.0, 2.0);
        m.observe_step(16, 24.0, 2.0);
    }

    // 3A. exclude = true leaves state bit-identical even on a 500ms graph-capture spike.
    const auto before_params = m.params();
    const double before_draft = m.draft_ms();
    const uint64_t before_round = m.round();
    std::array<double, 33> before_preds{};
    for (int r = 1; r <= 32; ++r) before_preds[static_cast<size_t>(r)] = m.predict_ms(r);

    m.observe_step(4, 500.0, 200.0, /*exclude=*/true);
    m.observe_step(16, 999.0, 300.0, /*exclude=*/true);

    CHECK(m.round() == before_round);
    CHECK(m.draft_ms() == before_draft);
    CHECK(m.params().c0 == before_params.c0);
    CHECK(m.params().c1 == before_params.c1);
    CHECK(m.params().c2 == before_params.c2);
    for (int r = 1; r <= 32; ++r) {
        CHECK(m.predict_ms(r) == before_preds[static_cast<size_t>(r)]);
    }

    // 3B. Invalid inputs (NaN, +Inf, -Inf, <= 0, out-of-range R) leave state bit-identical.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    m.observe_step(0, 15.0, 2.0);
    m.observe_step(-3, 15.0, 2.0);
    m.observe_step(33, 15.0, 2.0);
    m.observe_step(8, 0.0, 2.0);
    m.observe_step(8, -10.0, 2.0);
    m.observe_step(8, nan, 2.0);
    m.observe_step(8, inf, 2.0);
    m.observe_step(8, -inf, 2.0);
    CHECK(m.round() == before_round);
    CHECK(m.draft_ms() == before_draft);
    for (int r = 1; r <= 32; ++r) {
        CHECK(m.predict_ms(r) == before_preds[static_cast<size_t>(r)]);
    }
    // Valid verify_ms with NaN / -Inf draft_ms updates verify without corrupting draft_ms.
    m.observe_step(4, 15.0, nan);
    CHECK(std::isfinite(m.draft_ms()));
    CHECK(near(m.draft_ms(), 2.0, 1e-12));

    // 3C. Winsorization of a 10x single-step jitter spike.
    ConcaveStepCostModel w(128, 8, 32, 64);
    for (int i = 0; i < 8; ++i) {
        w.observe_step(8, 20.0, 3.0);
    }
    CHECK(near(w.predict_ms(8), 20.0, 1e-12));
    CHECK(near(w.draft_ms(), 3.0, 1e-12));

    // Inject 10x spike: Winsorized to 2x (40.0 and 6.0), EMA alpha = 0.15 -> 23.0 and 3.45.
    w.observe_step(8, 200.0, 30.0);
    CHECK(near(w.predict_ms(8), 23.0, 1e-9));
    CHECK(near(w.draft_ms(), 3.45, 1e-9));

    // 3D. Fused draft_ms == 0.0 allowed and later transition to > 0 is not clamped to 0.
    ConcaveStepCostModel fused(128, 8, 32, 64);
    fused.observe_step(8, 12.0, 0.0);
    CHECK(near(fused.draft_ms(), 0.0, 1e-15));
    fused.observe_step(8, 12.0, 2.0);
    CHECK(fused.draft_ms() > 0.5);

    // 3E. Freshness aging & regime shift (e.g. context growth 4K -> 64K).
    ConcaveStepCostModel shift(128, 8, 32, /*fresh_rounds=*/10);
    // Old regime: fast (10ms at R=4, 15ms at R=16), draft=2.5ms.
    shift.observe_step(4, 10.0, 2.5);
    shift.observe_step(16, 15.0, 2.5);
    CHECK(shift.fresh_distinct_count() == 2);
    CHECK(shift.has_fitted());
    CHECK(near(shift.draft_ms(), 2.5, 1e-12));

    // Advance 11 rounds (> fresh_rounds=10) observing ONLY R=8 at 50ms, no draft_ms:
    // old R=4, old R=16, and old draft_ms ALL expire -> cleanly drops back to Stage 1!
    for (int i = 0; i < 11; ++i) {
        shift.observe_step(8, 50.0, -1.0);
    }
    CHECK(shift.fresh_distinct_count() == 1);
    CHECK(shift.has_observations());
    CHECK(!shift.has_fitted());
    CHECK(near(shift.draft_ms(), 0.0, 1e-15));  // expired draft_ms returns 0.0
    CHECK(rel_near(shift.predict_ms(8), 50.0, 1e-9));

    // Observe second distinct R=24 at 90ms in new slow regime -> Stage 2 fits new regime cleanly!
    for (int i = 0; i < 4; ++i) {
        shift.observe_step(24, 90.0, -1.0);
    }
    CHECK(shift.fresh_distinct_count() == 2);
    CHECK(shift.has_fitted());
    CHECK(rel_near(shift.predict_ms(8), 50.0, 0.02));
    CHECK(rel_near(shift.predict_ms(24), 90.0, 0.02));
    // Old R=4 point (10ms) must no longer drag down predictions!
    CHECK(shift.predict_ms(4) > 30.0);
}

// -----------------------------------------------------------------------------
// 4. Multi-Lane Online Depth Calibration
// -----------------------------------------------------------------------------
void test_depth_calibration() {
    // 4A. Overconfident drafter: raw p = 0.9, actual acceptance = 40%.
    MultiLaneDepthCalibrator over;
    const float hi_probs[7] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
    for (int i = 0; i < 100; ++i) {
        // 40% accept depth 0, 60% reject at depth 0.
        const int acc = (i % 5 < 2) ? 1 : 0;
        over.observe_lane(hi_probs, 7, acc);
    }
    CHECK(over.factor(0) < 0.70);
    CHECK(over.factor(0) >= 0.50);

    // Feed all depths with 40% per-depth conditional acceptance so allocator trims depth!
    MultiLaneDepthCalibrator over_all;
    for (int i = 0; i < 120; ++i) {
        // Geometric acceptance with p_true = 0.40:
        // 60% acc=0, 24% acc=1, 10% acc=2, 4% acc=3, 2% acc=4.
        const int m = i % 100;
        int acc = 0;
        if (m < 60) acc = 0;
        else if (m < 84) acc = 1;
        else if (m < 94) acc = 2;
        else if (m < 98) acc = 3;
        else acc = 4;
        over_all.observe_lane(hi_probs, 7, acc);
    }
    CHECK(over_all.factor(0) < 0.70);
    CHECK(over_all.factor(1) < 0.75);

    ConcaveStepCostModel cost(128, 8, 32, 64);
    for (int r : {2, 4, 8, 16, 24}) {
        cost.observe_step(r, 12.0 + 1.2 * static_cast<double>(r - 1), 0.0);
    }
    std::array<LaneDraftInput, 4> lanes{};
    for (auto& L : lanes) {
        L.probs = hi_probs;
        L.avail = 7;
        L.rem_new = 64;
        L.rem_ctx = 512;
        L.max_win = 8;
        L.stop = false;
    }
    MultiLaneDepthCalibrator neutral;
    BatchBudgetAllocator alloc;
    const BudgetPlan plan_neutral = alloc.allocate(lanes.data(), 4, 32, cost, neutral);
    const BudgetPlan plan_over = alloc.allocate(lanes.data(), 4, 32, cost, over_all);
    CHECK(plan_over.total_rows < plan_neutral.total_rows);

    // 4B. Underconfident drafter: raw p = 0.6, actual acceptance = 90%.
    MultiLaneDepthCalibrator under;
    const float lo_probs[7] = {0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f};
    for (int i = 0; i < 120; ++i) {
        // 90% accept all 7 drafts, 10% reject at depth 0.
        const int acc = (i % 10 == 0) ? 0 : 7;
        under.observe_lane(lo_probs, 7, acc);
    }
    CHECK(under.factor(0) > 1.10);
    CHECK(under.factor(0) <= 1.25);
    CHECK(under.factor(1) > 1.15);

    for (auto& L : lanes) L.probs = lo_probs;
    const BudgetPlan plan_neutral_lo = alloc.allocate(lanes.data(), 4, 32, cost, neutral);
    const BudgetPlan plan_under = alloc.allocate(lanes.data(), 4, 32, cost, under);
    CHECK(plan_under.total_rows > plan_neutral_lo.total_rows);

    // 4C. Right-censoring correctness: sent = 7, accepted = 1 -> depths 2..6 untouched!
    MultiLaneDepthCalibrator rc;
    for (int i = 0; i < 20; ++i) {
        rc.observe_lane(hi_probs, 7, 1);
    }
    CHECK(rc.observations(0) == 20);
    CHECK(rc.observations(1) == 20);
    for (int d = 2; d < 7; ++d) {
        CHECK(rc.observations(d) == 0);
        CHECK(near(rc.factor(d), 1.0, 1e-15));
    }

    // 4D. Early-stop evaluated_cap correctness: sent = 7, accepted = 2, evaluated_cap = 2
    // (lane hit EOS after 2 accepted drafts -> depth 2 MUST NOT be penalized as a miss!).
    MultiLaneDepthCalibrator ec;
    for (int i = 0; i < 20; ++i) {
        ec.observe_lane(hi_probs, 7, 2, /*evaluated_cap=*/2);
    }
    CHECK(ec.observations(0) == 20);
    CHECK(ec.observations(1) == 20);
    CHECK(ec.observations(2) == 0);
    CHECK(near(ec.factor(2), 1.0, 1e-15));
    // Also evaluated_cap == 0 (EOS on base token) -> depth 0 untouched.
    MultiLaneDepthCalibrator ec0;
    ec0.observe_lane(hi_probs, 7, 0, /*evaluated_cap=*/0);
    CHECK(ec0.observations(0) == 0);

    // 4E. Hostile / invalid inputs to MultiLaneDepthCalibrator.
    MultiLaneDepthCalibrator safe;
    safe.observe_lane(nullptr, 7, 2);
    safe.observe_lane(hi_probs, 0, 0);
    safe.observe_lane(hi_probs, -3, 1);
    CHECK(safe.observations(0) == 0);

    const float bad_probs[4] = {
        std::numeric_limits<float>::quiet_NaN(),
        0.8f,
        std::numeric_limits<float>::infinity(),
        -0.5f,
    };
    safe.observe_lane(bad_probs, 4, 4);
    CHECK(safe.observations(0) == 0);  // NaN skipped
    CHECK(safe.observations(1) == 1);  // valid
    CHECK(safe.observations(2) == 0);  // +Inf skipped
    CHECK(safe.observations(3) == 1);  // -0.5 clamped to 0.01
    CHECK(std::isfinite(safe.factor(0)));
    CHECK(std::isfinite(safe.factor(3)));
    CHECK(near(safe.calibrated_prob(0, std::numeric_limits<float>::quiet_NaN()), 0.0, 1e-15));
    CHECK(near(safe.calibrated_prob(0, -1.0f), 0.0, 1e-15));
    CHECK(near(safe.calibrated_prob(0, 2.0f), 0.995, 1e-15));
    CHECK(safe.observations(-1) == 0);
    CHECK(safe.observations(MultiLaneDepthCalibrator::kMaxDepth) == 0);
}

// -----------------------------------------------------------------------------
// 5. Cross-Lane Unequal Confidence, Tie-Breaking & Draft Amortization
// -----------------------------------------------------------------------------
void test_unequal_confidence_tiebreak_and_draft_amortization() {
    ConcaveStepCostModel cost(128, 8, 32, 64);
    for (int r : {2, 4, 8, 12, 16, 20, 24}) {
        const double t = 12.0 + 0.25 * static_cast<double>(r - 1) +
                         0.80 * (cost.basis_phi(r) - 1.0);
        cost.observe_step(r, t, 1.0);
    }
    MultiLaneDepthCalibrator cal;
    BatchBudgetAllocator alloc;

    // 5A. 2 high-confidence lanes (0.95) + 2 low-confidence lanes (0.20), r_cap = 20.
    const float p_hi[7] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
    const float p_lo[7] = {0.20f, 0.20f, 0.20f, 0.20f, 0.20f, 0.20f, 0.20f};
    std::array<LaneDraftInput, 4> lanes{};
    for (int i = 0; i < 4; ++i) {
        lanes[static_cast<size_t>(i)].probs = (i < 2) ? p_hi : p_lo;
        lanes[static_cast<size_t>(i)].avail = 7;
        lanes[static_cast<size_t>(i)].rem_new = 64;
        lanes[static_cast<size_t>(i)].rem_ctx = 512;
        lanes[static_cast<size_t>(i)].max_win = 8;
        lanes[static_cast<size_t>(i)].stop = false;
    }

    const BudgetPlan plan = alloc.allocate(lanes.data(), 4, 20, cost, cal);
    CHECK(plan.n_lanes == 4);
    CHECK(plan.total_rows <= 20);
    // High-confidence lanes get full or near-full windows; low-confidence lanes get minimal rows.
    CHECK(plan.win_counts[0] >= 7);
    CHECK(plan.win_counts[1] >= 7);
    CHECK(plan.win_counts[2] <= 2);
    CHECK(plan.win_counts[3] <= 2);

    // Compare against EVERY uniform fair water-filling allocation [w, w, w, w] for w = 1..5.
    const auto eval_plan_rate = [&](const std::array<int, 4>& ws) {
        int rows = 0;
        double E = 4.0;
        for (int i = 0; i < 4; ++i) {
            rows += ws[static_cast<size_t>(i)];
            double cum = 1.0;
            for (int m = 0; m < ws[static_cast<size_t>(i)] - 1; ++m) {
                cum *= cal.calibrated_prob(m, lanes[static_cast<size_t>(i)].probs[m]);
                E += cum;
            }
        }
        return E / cost.total_ms(rows);
    };
    for (int w = 1; w <= 5; ++w) {
        const double fair_rate = eval_plan_rate({w, w, w, w});
        CHECK(plan.expected_tps_per_ms > fair_rate * 1.05);
    }

    // 5B. Equal-confidence lanes with tight r_cap = 14 -> deterministic fair water-filling [4,4,3,3].
    const float p_eq[7] = {0.90f, 0.90f, 0.90f, 0.90f, 0.90f, 0.90f, 0.90f};
    for (auto& L : lanes) L.probs = p_eq;
    const BudgetPlan eq_plan = alloc.allocate(lanes.data(), 4, 14, cost, cal);
    CHECK(eq_plan.total_rows == 14);
    CHECK(eq_plan.win_counts[0] == 4);
    CHECK(eq_plan.win_counts[1] == 4);
    CHECK(eq_plan.win_counts[2] == 3);
    CHECK(eq_plan.win_counts[3] == 3);

    // Tie-break on equal marginal gain at DIFFERENT cur_k: prefers smaller cur_k!
    // Use exact binary-representable floats so gains tie within 1e-9:
    // Lane 0: probs = [0.75, 0.50] -> gains = [0.75, 0.375].
    // Lane 1: probs = [0.375, 0.50] -> gains = [0.375, 0.1875].
    // With r_cap = 4 (2 extra rows): step 1 picks Lane 0 (g=0.75 -> cur_k=[1,0]);
    // step 2 ties at g=0.375 between Lane 0 (cur_k=1) and Lane 1 (cur_k=0) -> MUST pick Lane 1!
    const float tb0[2] = {0.75f, 0.50f};
    const float tb1[2] = {0.375f, 0.50f};
    std::array<LaneDraftInput, 2> tb_lanes{};
    tb_lanes[0] = {tb0, 2, 64, 512, 8, false};
    tb_lanes[1] = {tb1, 2, 64, 512, 8, false};
    const BudgetPlan tb_plan = alloc.allocate(tb_lanes.data(), 2, 4, cost, cal, /*force_max=*/true);
    CHECK(tb_plan.total_rows == 4);
    CHECK(tb_plan.win_counts[0] == 2);
    CHECK(tb_plan.win_counts[1] == 2);

    // 5C. High draft_ms amortization: larger fixed draft_ms -> larger optimal row budget R!
    ConcaveStepCostModel amort_cost(128, 8, 32, 64);
    for (int r : {2, 4, 8, 16, 24}) {
        amort_cost.observe_step(r, 8.0 + 1.4 * static_cast<double>(r - 1), 0.0);
    }
    const float p_am[7] = {0.72f, 0.72f, 0.72f, 0.72f, 0.72f, 0.72f, 0.72f};
    for (auto& L : lanes) L.probs = p_am;

    const BudgetPlan p_low_draft = alloc.allocate(lanes.data(), 4, 32, amort_cost, cal, false, 0.0);
    const BudgetPlan p_high_draft = alloc.allocate(lanes.data(), 4, 32, amort_cost, cal, false, 30.0);
    CHECK(p_high_draft.total_rows > p_low_draft.total_rows);

    // Also verify via observed draft_ms (no override).
    ConcaveStepCostModel amort_cost_obs(128, 8, 32, 64);
    for (int r : {2, 4, 8, 16, 24}) {
        amort_cost_obs.observe_step(r, 8.0 + 1.4 * static_cast<double>(r - 1), 30.0);
    }
    const BudgetPlan p_obs_draft = alloc.allocate(lanes.data(), 4, 32, amort_cost_obs, cal);
    CHECK(p_obs_draft.total_rows == p_high_draft.total_rows);
}

// -----------------------------------------------------------------------------
// 6. Global Optimality vs Brute-Force Oracle (30 Randomized + Concave Non-Greedy)
// -----------------------------------------------------------------------------
void test_global_optimality_vs_brute_force() {
    XorShift64 rng(0x5eed1684ULL);
    BatchBudgetAllocator alloc;

    for (int tc = 0; tc < 30; ++tc) {
        // Construct diverse cost models: MoE concave, dense linear, cold-start, Stage-1, high-spill.
        const int E = (tc % 5 == 0) ? 1 : (tc % 3 == 0 ? 32 : 128);
        const int k = (E == 1) ? 1 : 8;
        ConcaveStepCostModel cost(E, k, 32, 64);
        const double draft_ms = (tc % 4 == 0) ? 0.0 : rng.uniform(0.2, 20.0);

        if (tc == 0) {
            // Stage 0 cold start (no observations).
        } else if (tc == 1) {
            // Stage 1 single-point observation.
            cost.observe_step(8, rng.uniform(5.0, 40.0), draft_ms);
        } else {
            const double c0 = rng.uniform(4.0, 40.0);
            const double c1 = (tc % 3 == 1) ? 0.0 : rng.uniform(0.05, 3.0);
            const double c2 = (tc % 3 == 2) ? 0.0 : rng.uniform(0.2, 15.0);
            for (int r : {2, 4, 8, 12, 16, 24}) {
                const double t = c0 + c1 * static_cast<double>(r - 1) +
                                 c2 * (cost.basis_phi(r) - 1.0);
                cost.observe_step(r, t, draft_ms);
            }
        }

        // Varying calibrator states.
        MultiLaneDepthCalibrator cal;
        if (tc % 3 == 1) {
            const float fp[7] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
            for (int i = 0; i < 25; ++i) cal.observe_lane(fp, 7, i % 3);
        } else if (tc % 3 == 2) {
            const float fp[7] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
            for (int i = 0; i < 25; ++i) cal.observe_lane(fp, 7, 6);
        }

        // 4 randomized lanes with diverse confidences and constraints.
        std::array<std::array<float, 7>, 4> prob_buf{};
        std::array<LaneDraftInput, 4> lanes{};
        std::array<int, 4> eff_cap{};
        std::array<std::array<double, 7>, 4> gain{};

        for (int i = 0; i < 4; ++i) {
            const double base_p = rng.uniform(0.15, 0.97);
            for (int d = 0; d < 7; ++d) {
                const double jitter = rng.uniform(-0.15, 0.15);
                prob_buf[static_cast<size_t>(i)][static_cast<size_t>(d)] =
                    static_cast<float>(std::clamp(base_p + jitter, 0.02, 0.99));
            }
            LaneDraftInput& L = lanes[static_cast<size_t>(i)];
            L.probs = prob_buf[static_cast<size_t>(i)].data();
            L.avail = rng.randint(0, 7);
            L.rem_new = rng.randint(1, 10);
            L.rem_ctx = rng.randint(1, 12);
            L.max_win = rng.randint(1, 8);
            L.stop = (rng.randint(0, 9) == 0);

            if (L.stop || L.avail <= 0 || L.max_win <= 1 || L.rem_new <= 1 || L.rem_ctx <= 1) {
                eff_cap[static_cast<size_t>(i)] = 0;
            } else {
                eff_cap[static_cast<size_t>(i)] = static_cast<int>(std::min<int64_t>(
                    {static_cast<int64_t>(L.avail), static_cast<int64_t>(L.max_win - 1),
                     L.rem_new - 1, L.rem_ctx - 1, 7}));
            }
            double cum = 1.0;
            for (int d = 0; d < eff_cap[static_cast<size_t>(i)]; ++d) {
                cum *= cal.calibrated_prob(
                    d, prob_buf[static_cast<size_t>(i)][static_cast<size_t>(d)]);
                gain[static_cast<size_t>(i)][static_cast<size_t>(d)] = cum;
            }
        }

        const int r_cap = rng.randint(4, 28);
        const BudgetPlan plan = alloc.allocate(lanes.data(), 4, r_cap, cost, cal);

        // Exhaustive brute-force enumeration over ALL feasible (w0, w1, w2, w3).
        double brute_best = -1.0;
        for (int k0 = 0; k0 <= eff_cap[0]; ++k0) {
            double e0 = 1.0;
            for (int d = 0; d < k0; ++d) e0 += gain[0][static_cast<size_t>(d)];
            for (int k1 = 0; k1 <= eff_cap[1]; ++k1) {
                if (4 + k0 + k1 > r_cap) break;
                double e1 = e0 + 1.0;
                for (int d = 0; d < k1; ++d) e1 += gain[1][static_cast<size_t>(d)];
                for (int k2 = 0; k2 <= eff_cap[2]; ++k2) {
                    if (4 + k0 + k1 + k2 > r_cap) break;
                    double e2 = e1 + 1.0;
                    for (int d = 0; d < k2; ++d) e2 += gain[2][static_cast<size_t>(d)];
                    for (int k3 = 0; k3 <= eff_cap[3]; ++k3) {
                        const int R = 4 + k0 + k1 + k2 + k3;
                        if (R > r_cap) break;
                        double e3 = e2 + 1.0;
                        for (int d = 0; d < k3; ++d) e3 += gain[3][static_cast<size_t>(d)];
                        const double rate = e3 / cost.total_ms(R);
                        if (rate > brute_best) brute_best = rate;
                    }
                }
            }
        }

        // Verify structural validity & global optimality!
        int sum_w = 0;
        double recomputed_E = 4.0;
        for (int i = 0; i < 4; ++i) {
            const int w = plan.win_counts[static_cast<size_t>(i)];
            CHECK(w >= 1 && w <= eff_cap[static_cast<size_t>(i)] + 1);
            sum_w += w;
            for (int d = 0; d < w - 1; ++d) {
                recomputed_E += gain[static_cast<size_t>(i)][static_cast<size_t>(d)];
            }
        }
        CHECK(sum_w == plan.total_rows);
        CHECK(sum_w <= r_cap);
        CHECK(near(plan.expected_tokens, recomputed_E, 1e-12));
        CHECK(near(plan.expected_ms, cost.total_ms(sum_w), 1e-12));
        CHECK(near(plan.expected_tps_per_ms, recomputed_E / cost.total_ms(sum_w), 1e-12));
        CHECK(plan.expected_tps_per_ms >= brute_best - 1e-9);
    }

    // Explicit non-greedy concave dip test: verify full sweep finds global optimum past an initial
    // local dip in E(R)/T(R) when T(R) is strongly concave!
    // E=4, k=2 (p=0.5) => phi(1)=1.0, phi(2)=1.5, phi(8)=1.992.
    ConcaveStepCostModel dip_cost(4, 2, 32, 64);
    for (int r : {1, 2, 3, 4, 6, 8}) {
        const double t = 10.0 + 20.0 * (dip_cost.basis_phi(r) - 1.0);
        dip_cost.observe_step(r, t, 0.0);
    }
    // At R=1: E=1.0, T=10.0 -> rate=0.1000
    // At R=2: E=1.8, T=20.0 -> rate=0.0900 (LOCAL DIP below R=1!)
    // At R=8: E=1 + 0.8 + 0.64 + ... = 3.95, T=29.84 -> rate=0.1324 (GLOBAL MAX beats R=1!)
    const float dip_p[7] = {0.80f, 0.80f, 0.80f, 0.80f, 0.80f, 0.80f, 0.80f};
    LaneDraftInput dip_lane = {dip_p, 7, 64, 512, 8, false};
    MultiLaneDepthCalibrator cal;
    const BudgetPlan dip_plan = alloc.allocate(&dip_lane, 1, 8, dip_cost, cal);
    const double rate_r1 = 1.0 / dip_cost.total_ms(1);
    const double rate_r2 = 1.8 / dip_cost.total_ms(2);
    CHECK(rate_r2 < rate_r1);  // confirms genuine local dip at step 1!
    CHECK(dip_plan.total_rows > 2);
    CHECK(dip_plan.expected_tps_per_ms > rate_r1);
}

// -----------------------------------------------------------------------------
// 7. Boundary & Hostile Inputs, Idempotency & Env Parser
// -----------------------------------------------------------------------------
void test_boundaries_hostile_idempotency_and_env() {
    ConcaveStepCostModel cost(128, 8, 32, 64);
    for (int r : {2, 4, 8, 16}) {
        cost.observe_step(r, 10.0 + 0.1 * static_cast<double>(r - 1), 0.5);
    }
    MultiLaneDepthCalibrator cal;
    BatchBudgetAllocator alloc;

    // 7A. Empty / null inputs.
    const BudgetPlan p_null = alloc.allocate(nullptr, 4, 16, cost, cal);
    CHECK(p_null.n_lanes == 0 && p_null.total_rows == 0 && near(p_null.expected_tokens, 0.0));
    LaneDraftInput dummy{};
    const BudgetPlan p_zero = alloc.allocate(&dummy, 0, 16, cost, cal);
    CHECK(p_zero.n_lanes == 0 && p_zero.total_rows == 0);
    const BudgetPlan p_neg = alloc.allocate(&dummy, -3, 16, cost, cal);
    CHECK(p_neg.n_lanes == 0 && p_neg.total_rows == 0);

    // 7B. r_cap < n_lanes, r_cap == 0, r_cap < 0 -> base plan (win=1 per lane).
    const float p99[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
    std::array<LaneDraftInput, 4> base_lanes{};
    for (auto& L : base_lanes) L = {p99, 7, 64, 512, 8, false};
    for (int rcap : {-10, 0, 2, 4}) {
        const BudgetPlan pb = alloc.allocate(base_lanes.data(), 4, rcap, cost, cal, /*force_max=*/true);
        CHECK(pb.n_lanes == 4);
        CHECK(pb.total_rows == 4);
        CHECK(near(pb.expected_tokens, 4.0, 1e-12));
        for (int i = 0; i < 4; ++i) CHECK(pb.win_counts[static_cast<size_t>(i)] == 1);
    }

    // 7C. rem_new, rem_ctx, grammar avail, stop=true (even under force_max=true).
    std::array<LaneDraftInput, 6> bnd{};
    bnd[0] = {p99, 7, 1, 512, 8, false};    // rem_new == 1 -> win == 1
    bnd[1] = {p99, 7, 3, 512, 8, false};    // rem_new == 3 -> win <= 3
    bnd[2] = {p99, 7, 64, 2, 8, false};     // rem_ctx == 2 -> win <= 2
    bnd[3] = {p99, 1, 64, 512, 8, false};   // grammar avail == 1 -> win <= 2
    bnd[4] = {p99, 7, 64, 512, 8, true};    // stop == true -> win == 1 strictly!
    bnd[5] = {p99, 7, std::numeric_limits<int64_t>::min(),
              std::numeric_limits<int64_t>::min(), -2, false};  // overflow safety -> win == 1
    const BudgetPlan p_bnd = alloc.allocate(bnd.data(), 6, 48, cost, cal, /*force_max=*/true);
    CHECK(p_bnd.win_counts[0] == 1);
    CHECK(p_bnd.win_counts[1] == 3);
    CHECK(p_bnd.win_counts[2] == 2);
    CHECK(p_bnd.win_counts[3] == 2);
    CHECK(p_bnd.win_counts[4] == 1);
    CHECK(p_bnd.win_counts[5] == 1);
    CHECK(p_bnd.total_rows == 10);

    // 7D. probs == nullptr, NaN / -1.0 / 0.0 / +Inf / 2.0 probabilities & force_max gain order.
    const float p_nan[4] = {0.9f, std::numeric_limits<float>::quiet_NaN(), 0.9f, 0.9f};
    const float p_neg_val[4] = {0.8f, 0.8f, -1.0f, 0.8f};
    const float p_over[3] = {2.0f, 2.0f, 0.0f};  // 2.0 clamped to 0.995; 0.0 truncates at depth 2!
    const float p_inf[3] = {std::numeric_limits<float>::infinity(), 0.9f, 0.9f};
    std::array<LaneDraftInput, 5> hostile{};
    hostile[0] = {nullptr, 7, 64, 512, 8, false};
    hostile[1] = {p_nan, 4, 64, 512, 8, false};      // valid cap = 1 (gain [0.9])
    hostile[2] = {p_neg_val, 4, 64, 512, 8, false};  // valid cap = 2 (gain [0.8, 0.64])
    hostile[3] = {p_over, 3, 64, 512, 8, false};     // valid cap = 2 (gain [0.995, 0.990025])
    hostile[4] = {p_inf, 3, 64, 512, 8, false};      // valid cap = 0

    // Tight r_cap = 8 (3 extra rows) with force_max=true -> MUST pick top 3 marginal gains:
    // #1: lane 3 depth 0 (0.995)
    // #2: lane 3 depth 1 (0.990025)
    // #3: lane 1 depth 0 (0.90)
    const BudgetPlan p_fm_tight = alloc.allocate(hostile.data(), 5, 8, cost, cal, /*force_max=*/true);
    CHECK(p_fm_tight.total_rows == 8);
    CHECK(p_fm_tight.win_counts[0] == 1);
    CHECK(p_fm_tight.win_counts[1] == 2);
    CHECK(p_fm_tight.win_counts[2] == 1);
    CHECK(p_fm_tight.win_counts[3] == 3);
    CHECK(p_fm_tight.win_counts[4] == 1);

    // Loose r_cap = 32 with force_max=true -> still NEVER allocates past truncated invalid/0 probs!
    const BudgetPlan p_fm_loose = alloc.allocate(hostile.data(), 5, 32, cost, cal, /*force_max=*/true);
    CHECK(p_fm_loose.win_counts[0] == 1);
    CHECK(p_fm_loose.win_counts[1] == 2);
    CHECK(p_fm_loose.win_counts[2] == 3);
    CHECK(p_fm_loose.win_counts[3] == 3);
    CHECK(p_fm_loose.win_counts[4] == 1);
    CHECK(p_fm_loose.total_rows == 10);

    // 7E. n_lanes == 1 and n_lanes > kMaxLanes (clamped to 64, zero OOB under ASan).
    LaneDraftInput single = {p99, 5, 64, 512, 8, false};
    const BudgetPlan p_one = alloc.allocate(&single, 1, 8, cost, cal);
    CHECK(p_one.n_lanes == 1);
    CHECK(p_one.total_rows == p_one.win_counts[0]);
    CHECK(p_one.win_counts[0] >= 1 && p_one.win_counts[0] <= 6);

    std::vector<LaneDraftInput> many(70, LaneDraftInput{p99, 2, 64, 512, 8, false});
    const BudgetPlan p_many = alloc.allocate(many.data(), 70, 96, cost, cal);
    CHECK(p_many.n_lanes == BatchBudgetAllocator::kMaxLanes);
    CHECK(p_many.total_rows >= 64 && p_many.total_rows <= 96);

    // 7F. Idempotency: repeated calls produce bit-identical BudgetPlan.
    const BudgetPlan r1 = alloc.allocate(base_lanes.data(), 4, 20, cost, cal);
    const BudgetPlan r2 = alloc.allocate(base_lanes.data(), 4, 20, cost, cal);
    CHECK(r1.n_lanes == r2.n_lanes);
    CHECK(r1.total_rows == r2.total_rows);
    CHECK(r1.expected_tokens == r2.expected_tokens);
    CHECK(r1.expected_ms == r2.expected_ms);
    CHECK(r1.expected_tps_per_ms == r2.expected_tps_per_ms);
    CHECK(r1.win_counts == r2.win_counts);

    // 7G. Stateless env parser tests.
    CHECK(parse_batch_adapt_budget_env(nullptr) == -1);
    CHECK(parse_batch_adapt_budget_env("") == -1);
    CHECK(parse_batch_adapt_budget_env("   ") == -1);
    CHECK(parse_batch_adapt_budget_env("auto") == -1);
    CHECK(parse_batch_adapt_budget_env("AUTO") == -1);
    CHECK(parse_batch_adapt_budget_env("0") == 0);
    CHECK(parse_batch_adapt_budget_env("false") == 0);
    CHECK(parse_batch_adapt_budget_env("FALSE") == 0);
    CHECK(parse_batch_adapt_budget_env("off") == 0);
    CHECK(parse_batch_adapt_budget_env("no") == 0);
    CHECK(parse_batch_adapt_budget_env("  0  ") == 0);
    CHECK(parse_batch_adapt_budget_env("1") == 1);
    CHECK(parse_batch_adapt_budget_env("true") == 1);
    CHECK(parse_batch_adapt_budget_env("TRUE") == 1);
    CHECK(parse_batch_adapt_budget_env("on") == 1);
    CHECK(parse_batch_adapt_budget_env("yes") == 1);
    CHECK(parse_batch_adapt_budget_env("  true  ") == 1);
    CHECK(parse_batch_adapt_budget_env("2") == -1);
    CHECK(parse_batch_adapt_budget_env("1 0") == -1);
    CHECK(parse_batch_adapt_budget_env("very_long_invalid_token_value") == -1);
}

// ============================================================================
// 8. Discrete / low-cardinality graph-cache-friendly shape snapping
// ============================================================================
void test_discrete_snapped_shapes() {
    ConcaveStepCostModel cost_flat(128, 8, 32);
    ConcaveStepCostModel cost_steep(128, 8, 32);
    for (int r : {4, 8, 12, 16, 20, 24, 28, 31}) {
        for (int rep = 0; rep < 4; ++rep) {
            cost_flat.observe_step(r, 10.0 + 0.08 * static_cast<double>(r - 1), 2.0);
            cost_steep.observe_step(r, 10.0 + 2.2 * static_cast<double>(r - 1), 2.0);
        }
    }
    MultiLaneDepthCalibrator cal;
    BatchBudgetAllocator alloc;

    // 8A. 4-lane low cardinality across 200 randomized diverse-confidence rounds (r_cap = 31).
    uint32_t rng = 0x51a7c0deu;
    auto next_u = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<float>((rng >> 8) & 0xFFFFu) / 65535.0f;
    };

    std::set<std::array<int, 4>> snapped_shapes4;
    std::set<std::array<int, 4>> unsnapped_shapes4;
    bool saw_r31 = false;
    for (int round = 0; round < 200; ++round) {
        float probs[4][7]{};
        std::array<LaneDraftInput, 4> lanes{};
        // Mix low, medium, and high confidence across rounds and lanes to exercise all budgets.
        const float round_scale = 0.25f + 0.72f * (static_cast<float>(round % 20) / 19.0f);
        for (int i = 0; i < 4; ++i) {
            const float lane_bias = 0.45f + 0.55f * next_u();
            for (int d = 0; d < 7; ++d) {
                const float p = std::clamp(round_scale * lane_bias * (0.65f + 0.35f * next_u()), 0.05f, 0.99f);
                probs[i][d] = p;
            }
            lanes[i] = {probs[i], 7, 128, 1024, 8, false};
        }
        const ConcaveStepCostModel& cm = (round % 3 == 0) ? cost_flat : cost_steep;
        const BudgetPlan ps = alloc.allocate(lanes.data(), 4, 31, cm, cal, false, -1.0, /*snap_shapes=*/true);
        const BudgetPlan pu = alloc.allocate(lanes.data(), 4, 31, cm, cal, false, -1.0, /*snap_shapes=*/false);

        CHECK(ps.n_lanes == 4);
        CHECK(ps.total_rows >= 4 && ps.total_rows <= 31);
        int sum_w = 0;
        for (int i = 0; i < 4; ++i) {
            CHECK(ps.win_counts[static_cast<size_t>(i)] >= 1 && ps.win_counts[static_cast<size_t>(i)] <= 8);
            sum_w += ps.win_counts[static_cast<size_t>(i)];
        }
        CHECK(sum_w == ps.total_rows);
        CHECK(near(ps.expected_tps_per_ms, ps.expected_tokens / ps.expected_ms, 1e-12));

        // Canonical shape invariant: for 4 unconstrained lanes, either all equal or (8,8,8,7).
        if (ps.total_rows == 31) {
            saw_r31 = true;
            CHECK(ps.win_counts[0] == 8 && ps.win_counts[1] == 8 &&
                  ps.win_counts[2] == 8 && ps.win_counts[3] == 7);
        } else {
            CHECK(ps.win_counts[0] == ps.win_counts[1] &&
                  ps.win_counts[1] == ps.win_counts[2] &&
                  ps.win_counts[2] == ps.win_counts[3]);
        }
        snapped_shapes4.insert({ps.win_counts[0], ps.win_counts[1], ps.win_counts[2], ps.win_counts[3]});
        unsnapped_shapes4.insert({pu.win_counts[0], pu.win_counts[1], pu.win_counts[2], pu.win_counts[3]});
    }
    CHECK(saw_r31);
    CHECK(snapped_shapes4.size() <= 8u);
    CHECK(unsnapped_shapes4.size() > snapped_shapes4.size());

    // 8B. 2-lane snapping restricts active lanes to {1, 2, 4, 6, 8} (<= 25 distinct shapes).
    std::set<std::array<int, 2>> snapped_shapes2;
    for (int round = 0; round < 200; ++round) {
        float probs[2][7]{};
        std::array<LaneDraftInput, 2> lanes{};
        for (int i = 0; i < 2; ++i) {
            const float base = 0.25f + 0.72f * next_u();
            for (int d = 0; d < 7; ++d) {
                probs[i][d] = std::clamp(base * (0.7f + 0.3f * next_u()), 0.05f, 0.99f);
            }
            lanes[i] = {probs[i], 7, 128, 1024, 8, false};
        }
        const BudgetPlan p2 = alloc.allocate(lanes.data(), 2, 31, cost_steep, cal, false, -1.0, /*snap_shapes=*/true);
        CHECK(p2.n_lanes == 2);
        CHECK(p2.total_rows == p2.win_counts[0] + p2.win_counts[1]);
        CHECK(p2.total_rows <= 31);
        for (int i = 0; i < 2; ++i) {
            const int w = p2.win_counts[static_cast<size_t>(i)];
            const bool in_grid = (w == 1 || w == 2 || w == 4 || w == 6 || w == 8);
            CHECK(in_grid);
        }
        snapped_shapes2.insert({p2.win_counts[0], p2.win_counts[1]});
    }
    CHECK(snapped_shapes2.size() <= 25u);

    // 8C. Budget monotonicity: higher confidence and flatter cost yield >= rows under snap_shapes=true.
    const float p_lo[7] = {0.20f, 0.20f, 0.20f, 0.20f, 0.20f, 0.20f, 0.20f};
    const float p_md[7] = {0.72f, 0.72f, 0.72f, 0.72f, 0.72f, 0.72f, 0.72f};
    const float p_hi[7] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
    std::array<LaneDraftInput, 4> l_lo{}, l_md{}, l_hi{};
    for (int i = 0; i < 4; ++i) {
        l_lo[i] = {p_lo, 7, 128, 1024, 8, false};
        l_md[i] = {p_md, 7, 128, 1024, 8, false};
        l_hi[i] = {p_hi, 7, 128, 1024, 8, false};
    }
    const BudgetPlan m_lo = alloc.allocate(l_lo.data(), 4, 31, cost_steep, cal, false, -1.0, true);
    const BudgetPlan m_md = alloc.allocate(l_md.data(), 4, 31, cost_steep, cal, false, -1.0, true);
    const BudgetPlan m_hi = alloc.allocate(l_hi.data(), 4, 31, cost_steep, cal, false, -1.0, true);
    CHECK(m_lo.total_rows <= m_md.total_rows);
    CHECK(m_md.total_rows <= m_hi.total_rows);
    CHECK(m_lo.total_rows < m_hi.total_rows);

    const BudgetPlan md_flat = alloc.allocate(l_md.data(), 4, 31, cost_flat, cal, false, -1.0, true);
    CHECK(md_flat.total_rows > m_md.total_rows);

    // 8D. Tight r_cap canonical round-robin trim (r_cap = 15, B = 4 -> (4,4,4,3)) + stop/rem_new clamping.
    const BudgetPlan p_trim = alloc.allocate(l_hi.data(), 4, 15, cost_flat, cal, false, -1.0, true);
    CHECK(p_trim.total_rows == 15);
    CHECK(p_trim.win_counts[0] == 4 && p_trim.win_counts[1] == 4 &&
          p_trim.win_counts[2] == 4 && p_trim.win_counts[3] == 3);

    std::array<LaneDraftInput, 4> l_mix = l_hi;
    l_mix[1].stop = true;
    l_mix[2].rem_new = 3;   // max window = 3
    const BudgetPlan p_mix = alloc.allocate(l_mix.data(), 4, 31, cost_flat, cal, false, -1.0, true);
    CHECK(p_mix.win_counts[0] == 8);
    CHECK(p_mix.win_counts[1] == 1);
    CHECK(p_mix.win_counts[2] == 3);
    CHECK(p_mix.win_counts[3] == 8);
    CHECK(p_mix.total_rows == 20);
}

// ============================================================================
// 9. Total-R discrete bucket snapping + per-lane marginal-gain water-filling
// ============================================================================
void test_waterfill_bucket_snapping() {
    ConcaveStepCostModel cost_flat(128, 8, 32);
    ConcaveStepCostModel cost_steep(128, 8, 32);
    for (int r : {4, 8, 12, 16, 20, 24, 28, 31}) {
        for (int rep = 0; rep < 4; ++rep) {
            cost_flat.observe_step(r, 10.0 + 0.08 * static_cast<double>(r - 1), 2.0);
            cost_steep.observe_step(r, 10.0 + 1.8 * static_cast<double>(r - 1), 2.0);
        }
    }
    MultiLaneDepthCalibrator cal;
    BatchBudgetAllocator alloc;

    // 9A. Discrete total-R bucket AND bounded-tuple cardinality invariant across 200 randomized
    // asymmetric 4-lane warm runs (r_cap = 31):
    // - total_rows MUST be in {4, 16, 24, 31};
    // - distinct ordered 4-tuples MUST stay <= 8 (fitting cleanly inside 16-slot ICB LRU cache).
    uint32_t rng = 0x1716b007u;
    auto next_u = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<float>((rng >> 8) & 0xFFFFu) / 65535.0f;
    };
    std::set<int> seen_total_r;
    std::set<std::array<int, 4>> seen_tuples;
    for (int round = 0; round < 200; ++round) {
        float probs[4][7]{};
        std::array<LaneDraftInput, 4> lanes{};
        for (int i = 0; i < 4; ++i) {
            // Varying asymmetric confidences across all 4 lanes (rotating which lanes are high/low).
            const bool hi_lane = ((i + round) % 4) < 2;
            const float lane_conf = hi_lane ? (0.78f + 0.20f * next_u()) : (0.12f + 0.25f * next_u());
            for (int d = 0; d < 7; ++d) {
                probs[i][d] = std::clamp(lane_conf * (0.85f + 0.15f * next_u()), 0.05f, 0.99f);
            }
            lanes[i] = {probs[i], 7, 128, 1024, 8, false};
        }
        const ConcaveStepCostModel& cm = (round % 2 == 0) ? cost_flat : cost_steep;
        const BudgetPlan pw = alloc.allocate(lanes.data(), 4, 31, cm, cal, false, -1.0,
                                             /*snap_shapes=*/true, /*waterfill_buckets=*/true);

        CHECK(pw.n_lanes == 4);
        CHECK(pw.total_rows == 4 || pw.total_rows == 16 || pw.total_rows == 24 || pw.total_rows == 31);
        seen_total_r.insert(pw.total_rows);
        int sum_w = 0;
        std::array<int, 4> tup{};
        for (int i = 0; i < 4; ++i) {
            const int w = pw.win_counts[static_cast<size_t>(i)];
            CHECK(w >= 1 && w <= 8);
            tup[static_cast<size_t>(i)] = w;
            sum_w += w;
        }
        CHECK(sum_w == pw.total_rows);
        CHECK(near(pw.expected_tps_per_ms, pw.expected_tokens / pw.expected_ms, 1e-12));
        seen_tuples.insert(tup);
    }
    CHECK(seen_total_r.size() <= 4u);
    CHECK(seen_tuples.size() <= 8u);

    // 9B. Cold/hard-capped lane redistribution + highest-gain remainder tie-break:
    // Lane 1 is cold/no-draft (avail=0 -> cap=1), lanes 0 & 2 are high-conf (0.95), lane 3 is mid-conf (0.60).
    // At r_cap = 24, waterfill_buckets=true redistributes lane 1's unused rows to hit exact R=24 as (8, 1, 8, 7),
    // giving +1 remainder to the higher-gain lanes (0 and 2) instead of leaving lane 3 >= lane 2!
    const float p_hi[7] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
    const float p_mid[7] = {0.60f, 0.60f, 0.60f, 0.60f, 0.60f, 0.60f, 0.60f};
    const float p_lo[7] = {0.15f, 0.15f, 0.15f, 0.15f, 0.15f, 0.15f, 0.15f};
    std::array<LaneDraftInput, 4> cold_mix = {{
        {p_hi, 7, 128, 1024, 8, false},
        {nullptr, 0, 128, 1024, 8, false},  // cold / no-draft lane -> capped at 1
        {p_hi, 7, 128, 1024, 8, false},
        {p_mid, 7, 128, 1024, 8, false},
    }};
    const BudgetPlan p_cold_wf = alloc.allocate(cold_mix.data(), 4, 24, cost_flat, cal, false, -1.0,
                                                /*snap_shapes=*/true, /*waterfill_buckets=*/true);
    CHECK(p_cold_wf.total_rows == 24);
    CHECK(p_cold_wf.win_counts[0] == 8 && p_cold_wf.win_counts[1] == 1 &&
          p_cold_wf.win_counts[2] == 8 && p_cold_wf.win_counts[3] == 7);

    // Also verify B == 2 preserves exact per-lane asymmetric discrete allocation.
    std::array<LaneDraftInput, 2> asym2 = {{
        {p_hi, 7, 128, 1024, 8, false},
        {p_lo, 7, 128, 1024, 8, false},
    }};
    const BudgetPlan p_b2_wf = alloc.allocate(asym2.data(), 2, 16, cost_steep, cal, false, -1.0,
                                              /*snap_shapes=*/true, /*waterfill_buckets=*/true);
    CHECK(p_b2_wf.win_counts[0] > p_b2_wf.win_counts[1]);

    // 9C. Bounds enforcement: stop=true, rem_new, rem_ctx, avail, and r_cap < 16 clamping.
    std::array<LaneDraftInput, 4> bnd = {{
        {p_hi, 7, 128, 1024, 8, false},   // cap 7 -> max 8
        {p_hi, 7, 128, 1024, 8, true},    // stop -> forced 1
        {p_hi, 7, 3, 1024, 8, false},     // rem_new=3 -> max 3
        {p_hi, 2, 128, 1024, 8, false},   // avail=2 -> max 3
    }};
    // Sum of max windows = 8 + 1 + 3 + 3 = 15 < 16 -> bucket 16 clamps to r_max = 15!
    const BudgetPlan p_bnd = alloc.allocate(bnd.data(), 4, 31, cost_flat, cal, false, -1.0,
                                            /*snap_shapes=*/true, /*waterfill_buckets=*/true);
    CHECK(p_bnd.total_rows == 15);
    CHECK(p_bnd.win_counts[0] == 8);
    CHECK(p_bnd.win_counts[1] == 1);
    CHECK(p_bnd.win_counts[2] == 3);
    CHECK(p_bnd.win_counts[3] == 3);

    // Tight r_cap = 12 (< 16) clamps cleanly to 12 in canonical near-uniform order (3, 3, 3, 3).
    std::array<LaneDraftInput, 4> asym = {{
        {p_hi, 7, 128, 1024, 8, false},
        {p_hi, 7, 128, 1024, 8, false},
        {p_lo, 7, 128, 1024, 8, false},
        {p_lo, 7, 128, 1024, 8, false},
    }};
    const BudgetPlan p_tight = alloc.allocate(asym.data(), 4, 12, cost_flat, cal, false, -1.0,
                                              /*snap_shapes=*/true, /*waterfill_buckets=*/true);
    CHECK(p_tight.total_rows == 12);
    CHECK(p_tight.win_counts[0] == 3 && p_tight.win_counts[1] == 3 &&
          p_tight.win_counts[2] == 3 && p_tight.win_counts[3] == 3);

    // 9D. Opt-in default (=0) and rollback equivalence (waterfill_buckets=false == default 8-arg uniform snapping).
    CHECK(parse_batch_adapt_budget_env(nullptr) != 1);
    CHECK(parse_batch_adapt_budget_env("0") != 1);
    CHECK(parse_batch_adapt_budget_env("1") == 1);
    const BudgetPlan rb_explicit = alloc.allocate(asym.data(), 4, 31, cost_flat, cal, false, -1.0, true, false);
    const BudgetPlan rb_default = alloc.allocate(asym.data(), 4, 31, cost_flat, cal, false, -1.0, true);
    CHECK(rb_explicit.total_rows == rb_default.total_rows);
    CHECK(rb_explicit.win_counts == rb_default.win_counts);
    CHECK(near(rb_explicit.expected_tokens, rb_default.expected_tokens, 1e-12));
}

}  // namespace

int main() {
    test_basis_and_cold_start();
    test_concave_vs_linear_and_hardware_agnosticism();
    test_outliers_exclusions_and_freshness();
    test_depth_calibration();
    test_unequal_confidence_tiebreak_and_draft_amortization();
    test_global_optimality_vs_brute_force();
    test_boundaries_hostile_idempotency_and_env();
    test_discrete_snapped_shapes();
    test_waterfill_bucket_snapping();

    if (g_fail != 0) {
        std::fprintf(stderr, "poly_batch_budget_test FAILED (%d failures, %d passed checks)\n",
                     g_fail, g_pass_checks);
        return 1;
    }
    std::printf("poly_batch_budget_test PASSED (%d checks)\n", g_pass_checks);
    return 0;
}
