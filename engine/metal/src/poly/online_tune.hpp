// metal/src/poly/online_tune.hpp - Zero-disk-cache in-situ online two-way EMA bandit
// for dynamic Metal runtime decisions (MOE_DQ vs poly_mm, SME_SHARE hybrid split).
#pragma once

namespace strata::poly::metal_detail {

struct OnlineBanditConfig {
    int warmup_per_arm = 2;       // alternating samples per arm before locking winner
    double arm1_win_ratio = 0.95; // arm 1 must achieve <= 0.95 * arm0_ema to beat conservative arm 0
    double ema_alpha = 0.25;      // steady-state EMA smoothing
    double behind_alpha = 0.50;   // faster adaptation when lagging arm recovers (like kWayBehind)
    int reprobe_base = 16;        // initial calls between periodic re-probes of non-winning arm
    int reprobe_max = 256;        // cap on exponential backoff re-probe interval
};

struct OnlineBanditPick {
    int arm = 0;            // 0 = conservative baseline, 1 = opt-in candidate
    bool measure = false;   // true ONLY on warmup or re-probe calls (zero sync overhead in steady state)
};

class OnlineTwoWayBandit {
public:
    explicit OnlineTwoWayBandit(OnlineBanditConfig cfg = {}) noexcept;

    OnlineBanditPick pick() noexcept;
    void record(int arm, double elapsed_per_unit) noexcept;

    bool warmed_up() const noexcept;
    int winner() const noexcept;
    int samples(int arm) const noexcept;
    double ema(int arm) const noexcept;
    int backoff() const noexcept;
    int reprobe_interval() const noexcept;
    const OnlineBanditConfig& config() const noexcept { return cfg_; }
    void reset() noexcept;

private:
    OnlineBanditConfig cfg_;
    int n_[2] = {0, 0};
    double ema_[2] = {0.0, 0.0};
    int calls_since_probe_ = 0;
    int backoff_ = 0;
    int pending_refresh_arm_ = -1;
};

}  // namespace strata::poly::metal_detail
