// metal/src/poly/online_tune.cpp - Zero-disk-cache in-situ online two-way EMA bandit.
#include "online_tune.hpp"

#include <algorithm>
#include <cmath>

namespace strata::poly::metal_detail {

namespace {

OnlineBanditConfig sanitize_config(OnlineBanditConfig cfg) noexcept {
    if (cfg.warmup_per_arm < 1) cfg.warmup_per_arm = 1;
    if (!std::isfinite(cfg.arm1_win_ratio) || cfg.arm1_win_ratio <= 0.0) cfg.arm1_win_ratio = 0.95;
    if (!std::isfinite(cfg.ema_alpha) || cfg.ema_alpha <= 0.0 || cfg.ema_alpha > 1.0) cfg.ema_alpha = 0.25;
    if (!std::isfinite(cfg.behind_alpha) || cfg.behind_alpha <= 0.0 || cfg.behind_alpha > 1.0) cfg.behind_alpha = 0.50;
    if (cfg.reprobe_base < 1) cfg.reprobe_base = 1;
    if (cfg.reprobe_max < cfg.reprobe_base) cfg.reprobe_max = cfg.reprobe_base;
    return cfg;
}

}  // namespace

OnlineTwoWayBandit::OnlineTwoWayBandit(OnlineBanditConfig cfg) noexcept
    : cfg_(sanitize_config(cfg)) {}

bool OnlineTwoWayBandit::warmed_up() const noexcept {
    return n_[0] >= cfg_.warmup_per_arm && n_[1] >= cfg_.warmup_per_arm;
}

int OnlineTwoWayBandit::winner() const noexcept {
    if (!warmed_up()) return 0;
    return (ema_[1] <= cfg_.arm1_win_ratio * ema_[0]) ? 1 : 0;
}

int OnlineTwoWayBandit::samples(int arm) const noexcept {
    return (arm == 0 || arm == 1) ? n_[arm] : 0;
}

double OnlineTwoWayBandit::ema(int arm) const noexcept {
    return (arm == 0 || arm == 1) ? ema_[arm] : 0.0;
}

int OnlineTwoWayBandit::backoff() const noexcept {
    return backoff_;
}

int OnlineTwoWayBandit::reprobe_interval() const noexcept {
    int iv = cfg_.reprobe_base;
    for (int i = 0; i < backoff_ && iv < cfg_.reprobe_max; ++i) {
        if (iv > cfg_.reprobe_max / 2) {
            iv = cfg_.reprobe_max;
            break;
        }
        iv *= 2;
    }
    return iv;
}

void OnlineTwoWayBandit::reset() noexcept {
    n_[0] = 0;
    n_[1] = 0;
    ema_[0] = 0.0;
    ema_[1] = 0.0;
    calls_since_probe_ = 0;
    backoff_ = 0;
    pending_refresh_arm_ = -1;
}

OnlineBanditPick OnlineTwoWayBandit::pick() noexcept {
    if (!warmed_up()) {
        const int arm = (n_[1] < n_[0]) ? 1 : 0;
        return {arm, true};
    }
    if (pending_refresh_arm_ == 0 || pending_refresh_arm_ == 1) {
        const int arm = pending_refresh_arm_;
        pending_refresh_arm_ = -1;
        return {arm, true};
    }
    const int w = winner();
    const int iv = reprobe_interval();
    if (++calls_since_probe_ >= iv) {
        calls_since_probe_ = 0;
        if (iv < cfg_.reprobe_max) ++backoff_;
        pending_refresh_arm_ = w;
        return {1 - w, true};
    }
    return {w, false};
}

void OnlineTwoWayBandit::record(int arm, double elapsed_per_unit) noexcept {
    if (arm != 0 && arm != 1) return;
    if (!std::isfinite(elapsed_per_unit) || elapsed_per_unit <= 0.0) return;
    const bool was_warm = warmed_up();
    if (n_[arm] < cfg_.warmup_per_arm) {
        ema_[arm] = (ema_[arm] * double(n_[arm]) + elapsed_per_unit) / double(n_[arm] + 1);
        ++n_[arm];
        return;
    }
    const int prev_winner = was_warm ? winner() : 0;
    const bool lagging = was_warm && ((arm != prev_winner) || (ema_[arm] > ema_[1 - arm]));
    const double alpha = lagging ? cfg_.behind_alpha : cfg_.ema_alpha;
    ema_[arm] = alpha * elapsed_per_unit + (1.0 - alpha) * ema_[arm];
    ++n_[arm];
    if (was_warm && winner() != prev_winner) {
        calls_since_probe_ = 0;
        backoff_ = 0;
    }
}

}  // namespace strata::poly::metal_detail
