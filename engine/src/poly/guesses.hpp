// src/poly/guesses.hpp - a round's guesses from the draft block: whether it is asked, and how many join the window.
//
// A round feeds the token the model wrote and, when they pay, guesses at what follows it (Engine::window).  The
// block guesses, each guess from the one before.  A guess joins the window while the window is then expected to
// write more tokens a millisecond.  The chance that the guesses up to it are all right is the product of the
// block's own, and what a token more costs is what the rounds so far have measured: what a round takes, by the
// tokens of its window, and what asking the block takes.
//
// A length the rule gives up is not run, and a block that is not asked takes no time, so a time that once stopped
// the guesses was never measured again: one slow stretch ended the guessing for the rest of an answer.  The
// stretch can be a busy machine, or the first answer after a start, when the model's pages still come from the
// disk.  So a time older than kFresh rounds is not believed.  Until its length is run again a token more counts
// as the policy counts one it has not seen, and asking as free, and the time measured then stands as it is.  A
// round among fresh ones counts for twice the time before it at most, so one stall moves a time by a tenth.
//
// Nothing here knows the model or the engine.
#pragma once

#include "strata/spec/draft_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace strata::poly {

/// DFlash2 cumulative confidence cap: return the longest prefix of `p[0..n-1]` whose cumulative
/// probability product stays >= `conf_cut`. Returns `n` unchanged when `conf_cut <= 0` or non-finite.
inline int df2_conf_cap(const float* p, int n, float conf_cut) noexcept {
    if (n <= 0 || !p) return 0;
    if (!(conf_cut > 0.f) || !std::isfinite(conf_cut)) return n;
    double chain = 1.0;
    int keep = 0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(p[i]) || p[i] <= 0.f) break;
        chain *= std::min((double) p[i], 1.0);
        if (chain < (double) conf_cut) break;
        ++keep;
    }
    return keep;
}

/// Hardware-tier auto threshold for DFlash2 cumulative confidence cutoff (`--dflash2-conf-cut auto`).
/// Applies steeper cutoffs on partial-cache streaming and lower-core Apple Silicon GPUs while staying
/// off (0.0f) on high-core flat-verify GPUs (>40 cores) and all-cached non-Metal backends.
inline float resolve_df2_conf_cut_auto(int gpu_cores, bool all_cached) noexcept {
    if (!all_cached) return 0.55f;
    if (gpu_cores > 0 && gpu_cores <= 24) return 0.50f;
    if (gpu_cores > 24 && gpu_cores <= 40) return 0.35f;
    return 0.0f;
}

/// Parse STRATA_POLY_DF2_CONF_CUT value:
/// - null/empty/whitespace, case-insensitive 0/off/false/no, or non-negative float 0 -> 0.0f (off, *valid = true)
/// - case-insensitive auto/on/true/yes -> -1.0f (auto, *valid = true)
/// - finite float x in (0, 1] -> x (*valid = true)
/// - anything else -> 0.0f (*valid = false, fail closed to off)
inline float parse_df2_conf_cut_env(const char* raw, bool* valid = nullptr) noexcept {
    auto finish = [&](float v, bool ok) noexcept {
        if (valid) *valid = ok;
        return v;
    };
    if (!raw) return finish(0.0f, true);
    auto is_space = [](unsigned char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (*raw && is_space(static_cast<unsigned char>(*raw))) ++raw;
    const char* end_trim = raw;
    while (*end_trim) ++end_trim;
    while (end_trim > raw && is_space(static_cast<unsigned char>(end_trim[-1]))) --end_trim;
    const size_t len = static_cast<size_t>(end_trim - raw);
    if (len == 0) return finish(0.0f, true);

    if (len >= 64) return finish(0.0f, false);
    char buf[64];
    for (size_t i = 0; i < len; ++i) {
        const char c = raw[i];
        buf[i] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    }
    buf[len] = '\0';

    if (std::strcmp(buf, "0") == 0 || std::strcmp(buf, "off") == 0 ||
        std::strcmp(buf, "false") == 0 || std::strcmp(buf, "no") == 0) {
        return finish(0.0f, true);
    }
    if (std::strcmp(buf, "auto") == 0 || std::strcmp(buf, "on") == 0 ||
        std::strcmp(buf, "true") == 0 || std::strcmp(buf, "yes") == 0) {
        return finish(-1.0f, true);
    }
    if (buf[0] == '-') return finish(0.0f, false);
    char* num_end = nullptr;
    const float x = std::strtof(buf, &num_end);
    if (num_end == buf || *num_end != '\0' || !std::isfinite(x) || std::signbit(x) || x < 0.0f || x > 1.0f) {
        return finish(0.0f, false);
    }
    return finish(x == 0.0f ? 0.0f : x, true);
}

/// Drafter family whose cumulative acceptance bin table is queried (Basalt c30aefe1).
/// MTP and DFlash2 keep separate calibration tables so MTP's conservative RAM-spill tuning never slows DFlash2
/// and DFlash2's higher-acceptance bins never over-draft MTP chains.
enum class DraftCumTable : int {
    Mtp,
    Dflash2,
};

/// Acceptance rate assigned to a draft by its probability bin (Basalt c30aefe1).
inline float draft_cum_acc(DraftCumTable t, float p) noexcept {
    if (t == DraftCumTable::Dflash2)
        return p < 0.30f ? 0.12f : p < 0.50f ? 0.32f : p < 0.70f ? 0.50f : p < 0.80f ? 0.64f
             : p < 0.90f ? 0.75f : p < 0.95f ? 0.85f : p < 0.99f ? 0.93f : 0.99f;
    return p < 0.30f ? 0.12f : p < 0.50f ? 0.26f : p < 0.70f ? 0.43f : p < 0.80f ? 0.51f
         : p < 0.90f ? 0.59f : p < 0.95f ? 0.66f : p < 0.99f ? 0.79f : 0.96f;
}

/// Whether draft `j` stays in the window under the cumulative acceptance rule:
/// prod_{i <= j} draft_cum_acc(t, probs[i]) >= th.
inline bool draft_keep(DraftCumTable t, const float* probs, int j, float th) noexcept {
    float c = 1.0f;
    for (int i = 0; i <= j; ++i) c *= draft_cum_acc(t, probs[i]);
    return c >= th;
}

/// Per-request adaptive cumulative confidence threshold (Basalt c30aefe1).
/// Starts at `base = 0.35 * cpu_scale * user_scale` and relaxes linearly toward `lo = 0.25 * cpu_scale * user_scale`
/// when observed acceptance beats the bin table's prediction (ratio in [0.9, 1.1]).
struct DraftCumAdapt {
    static constexpr float kBase0 = 0.35f;
    static constexpr float kLo0 = 0.25f;

    DraftCumTable table = DraftCumTable::Mtp;
    float cpu_scale = 1.0f;    ///< [1.0, 1.5]: higher when routed experts spill to CPU RAM
    float user_scale = 1.0f;   ///< optional STRATA_POLY_MTP_CUM_SCALE multiplier
    float base = kBase0;
    float lo = kLo0;
    double obs = 0.0, exp = 0.0;
    float cur = kBase0;

    explicit DraftCumAdapt(DraftCumTable t = DraftCumTable::Mtp) noexcept : table(t) { recompute_bounds(); }

    void set_scales(float cpu_s, float user_s = 1.0f) noexcept {
        cpu_scale = std::clamp(cpu_s, 1.0f, 1.5f);
        user_scale = (std::isfinite(user_s) && user_s > 0.0f) ? user_s : 1.0f;
        recompute_bounds();
        reset();
    }

    void reset() noexcept {
        obs = 0.0;
        exp = 0.0;
        cur = base;
    }

    float th() const noexcept { return cur; }
    bool keep(const float* probs, int j) const noexcept { return draft_keep(table, probs, j, cur); }

    void observe(const float* probs, int n, int acc) noexcept {
        if (n <= 0) return;
        double c = 1.0, e = 0.0;
        for (int j = 0; j < n; ++j) {
            c *= (double) draft_cum_acc(table, probs[j]);
            e += c;
        }
        observe_expected(e, acc);
    }

    void observe_expected(double e, int acc) noexcept {
        constexpr double kDecay = 0.97, kRlo = 0.9, kRhi = 1.1;
        obs = obs * kDecay + (double) acc;
        exp = exp * kDecay + e;
        if (exp < 0.5) return;
        const double t = std::clamp((obs / exp - kRlo) / (kRhi - kRlo), 0.0, 1.0);
        cur = base + (float) t * (std::min(lo, base) - base);
    }

private:
    void recompute_bounds() noexcept {
        base = kBase0 * cpu_scale * user_scale;
        lo = kLo0 * cpu_scale * user_scale;
        cur = base;
    }
};

// Whether asking the block pays at all.  A guess costs a run of the block before it is known to be worth a
// window, and a window costs more the less its layers' matrices like several tokens at once, so with some
// models, or with most experts on the CPU, an answer is written faster without the block.  The tokens a
// millisecond of the rounds that asked it and of the rounds that did not are compared, and the side that is
// behind still gets a round now and then, so that it stays measured; its few rounds each count for more, so
// that both sides remember about as long a stretch of the answer.  How often depends on what the round
// costs.  The block behind is asked every 8th round: that costs little, and a stretch of text it guesses
// badly ends.  A round without the block costs the most where the block is far ahead: every 96th when it is
// more than a tenth ahead, else every 24th.  The block's first rounds are not counted: its windows are short
// until the policy has seen some.
struct Gate {
    double tokens[2] = {}, ms[2] = {};   // [asked]: sums that forget
    int seen[2] = {};
    long long rounds = 0;
    bool pays = true;

    bool ask() {
        ++rounds;
        if (seen[1] < 24) return true;
        if (seen[0] < 2) return false;
        const double with = tokens[1] * ms[0], without = tokens[0] * ms[1];   // the two rates, over one divisor
        pays = pays ? with >= 0.90 * without : with >= without;
        return rounds % (!pays ? 4 : with > 1.05 * without ? 96 : 32) == 0 ? !pays : pays;
    }
    void saw(bool asked, int n, double round_ms) {
        if (++seen[asked] <= 8 && asked) return;
        const double keep = asked == pays ? 0.97 : 0.7;
        tokens[asked] = tokens[asked] * keep + n;
        ms[asked] = ms[asked] * keep + round_ms;
    }
};

class Guesses {
public:
    static constexpr int kFresh = 32;             ///< the rounds for which a time is believed
    /// A token more, of a token alone, where it is not measured: the step of the policy's shape (draft_policy.cpp).
    static constexpr double kUnmeasured = 0.35;

    Gate gate;

    /// A round begins.  `blocks`: the block may be asked in it.  `at_once`: the first draft call makes the whole
    /// block's guesses and the later ones only read them.  Returns whether it is asked at all.
    bool begin(bool blocks, const spec::DraftPolicy& policy, bool at_once = false) {
        ++round_;
        blocks_ = blocks;
        at_once_ = at_once;
        fixed_ = policy.fixed();
        asked_ = 0;
        round_ask_ms_ = 0.0;
        prev_ask_ms_ = ask_ms_;
        prev_asked_at_ = asked_at_;
        sure_ = tokens_ = 1.0;
        mtp_cum_ = 1.0f;
        last_n_ = 0;
        one_ = (!fixed_ && at_[1]) ? ms_[1] : policy.cost_ms(1);   // a token alone is the measure, old or not
        return blocks && (fixed_ || gate.ask());
    }

    /// Whether the block is asked for a guess more, the window having n of them.
    bool wants(int n) {
        const int to = n + 2;   // the window's tokens with this guess
        more_ = (!fixed_ && knows(to)) ? std::clamp((ms_[to] - round_ms(to - 1)) / one_, 0.2, 0.8) : kUnmeasured;
        // asking takes time too: not when a guess the block were sure of would not pay for it (with at_once, only
        // the first call runs the block; later guesses are already computed)
        const double ask = (!fixed_ && measured_ && fresh(asked_at_) && (!at_once_ || n == 0)) ? ask_ms_ : 0.0;
        return sure_ * round_ms(to - 1) > tokens_ * (more_ * one_ + ask);
    }

    /// The block's guess after n others, right with probability p; asking took `ms`.  Returns whether it joins
    /// the window.
    bool takes(int n, double p, double ms) {
        round_ask_ms_ += ms;
        if (!fixed_) {
            if (ms > 0.0 && (!at_once_ || n == 0)) {
                ask_ms_ = fresh(asked_at_) ? ask_ms_ + 0.1 * (std::min(ms, 2.0 * ask_ms_) - ask_ms_) : ms;
                asked_at_ = round_;
            } else if (ms == 0.0 && asked_at_) {
                asked_at_ = round_;
            }
        }
        ++asked_;
        sure_ *= p;
        if (sure_ * round_ms(n + 1) <= tokens_ * more_ * one_) return false;
        tokens_ += sure_;
        return true;
    }

    /// AngelSpec D-cut: given an at-once block drafter's n draft probabilities p[0..n-1] (computed in `ask_ms` ms, or
    /// 0 when fused into the prior verify pass), choose the verification depth k in [0, n] maximizing expected
    /// tokens / ms using online per-position confidence calibration and measured verify latencies.
    /// Optional `conf_cut > 0` caps candidate depths via `df2_conf_cap(p, n, conf_cut)`.
    int choose_block(const float* p, int n, double ask_ms, float conf_cut = 0.0f) {
        n = p ? std::clamp(n, 0, kMaxD) : 0;
        round_ask_ms_ += ask_ms;
        if (!fixed_) {
            if (ask_ms > 0.0) {
                ask_ms_ = fresh(asked_at_) ? ask_ms_ + 0.1 * (std::min(ask_ms, 2.0 * ask_ms_) - ask_ms_) : ask_ms;
                asked_at_ = round_;
            } else if (asked_at_) {
                asked_at_ = round_;   // keep measured draft cost fresh across consecutive fused single-sync rounds
            }
        }
        asked_ = n;
        for (int i = 0; i < n; ++i) last_p_[i] = p[i];
        last_n_ = n;
        if (n <= 0) return 0;
        if (dcut_force_max()) return n;
        const int cap = (conf_cut > 0.0f) ? df2_conf_cap(p, n, conf_cut) : n;
        if (cap <= 0) return 0;

        // Estimate marginal verify cost per extra token from fresh measured latencies
        const double step = fixed_ ? (0.25 * one_) : estimate_step_ms(n + 1);
        const double ask_base = (!fixed_ && fresh(asked_at_)) ? ask_ms_ : 0.0;
        auto cost_for = [&](int t) -> double {
            if (t <= 1) return ask_base + one_;
            if (!fixed_ && knows(t)) return ask_base + ms_[t];
            if (fixed_) return ask_base + one_ + step * double(t - 1);
            // Interpolate if bracketed by two fresh measurements, else extrapolate with measured marginal slope
            int lo = -1, hi = -1;
            for (int j = t - 1; j >= 1; --j)
                if (j == 1 || knows(j)) {
                    lo = j;
                    break;
                }
            for (int j = t + 1; j <= spec::DraftPolicy::kMaxT; ++j)
                if (knows(j)) {
                    hi = j;
                    break;
                }
            if (lo >= 1 && hi > lo) {
                const double vlo = lo == 1 ? one_ : ms_[lo];
                const double vhi = ms_[hi];
                return ask_base + vlo + (vhi - vlo) * double(t - lo) / double(hi - lo);
            }
            if (lo >= 1) {
                const double vlo = lo == 1 ? one_ : ms_[lo];
                return ask_base + vlo + step * double(t - lo);
            }
            return ask_base + one_ + step * double(t - 1);
        };

        int best_k = 0;
        double best_rate = 1.0 / std::max(1e-6, cost_for(1));
        double joint = 1.0;
        double exp_tok = 1.0;
        for (int k = 1; k <= cap; ++k) {
            const double pk = std::clamp(double(p[k - 1]) * cal(k - 1), 0.0, 0.995);
            joint *= pk;
            exp_tok += joint;
            const double rate = exp_tok / std::max(1e-6, cost_for(1 + k));
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        return best_k;
    }

    /// Update online per-position acceptance calibration after verifying `sent` draft tokens and accepting `right`.
    void observe_block(int sent, int right) {
        const int tested = std::min({sent, last_n_, right + 1});
        for (int i = 0; i < tested; ++i) {
            const double q = std::clamp(double(last_p_[i]), 0.01, 0.999);
            const double y = i < right ? 1.0 : 0.0;
            pred_sum_[i] = pred_sum_[i] * 0.95 + q;
            acc_sum_[i] = acc_sum_[i] * 0.95 + y;
        }
    }

    bool has_ask_ms() const { return fresh(asked_at_) && ask_ms_ > 0.0; }
    double ask_ms() const { return (!fixed_ && fresh(asked_at_)) ? ask_ms_ : 0.0; }
    double round_ask_ms() const { return round_ask_ms_; }

    /// Estimated verify window cost (ms) for `t` tokens using live measured latencies + `ask_base` draft cost.
    double estimate_window_ms(int t, double ask_base = -1.0) const {
        const double ab = ask_base >= 0.0 ? ask_base : ((!fixed_ && fresh(asked_at_)) ? ask_ms_ : 0.0);
        if (t <= 1) return ab + one_;
        if (!fixed_ && knows(t)) return ab + ms_[t];
        const double step = fixed_ ? (0.25 * one_) : estimate_step_ms(t);
        if (fixed_) return ab + one_ + step * double(t - 1);
        int lo = -1, hi = -1;
        for (int j = t - 1; j >= 1; --j)
            if (j == 1 || knows(j)) { lo = j; break; }
        for (int j = t + 1; j <= spec::DraftPolicy::kMaxT; ++j)
            if (knows(j)) { hi = j; break; }
        if (lo >= 1 && hi > lo) {
            const double vlo = lo == 1 ? one_ : ms_[lo];
            return ab + vlo + (ms_[hi] - vlo) * double(t - lo) / double(hi - lo);
        }
        if (lo >= 1) return ab + (lo == 1 ? one_ : ms_[lo]) + step * double(t - lo);
        return ab + one_ + step * double(t - 1);
    }

    /// Online calibrated per-position multiplier for depth `d` (0-based draft depth).
    double depth_cal(int d) const { return cal(std::clamp(d, 0, kMaxD - 1)); }

    /// MTP window > 4 cumulative confidence rule (separate DraftCumTable::Mtp bins + per-request adaptive threshold).
    void reset_mtp_request() { mtp_adapt_.reset(); }
    void set_mtp_cpu_scale(float cpu_scale) {
        float user_scale = 1.0f;
        if (const char* e = std::getenv("STRATA_POLY_MTP_CUM_SCALE"); e && *e) {
            const float v = std::strtof(e, nullptr);
            if (std::isfinite(v) && v > 0.0f) user_scale = v;
        }
        mtp_adapt_.set_scales(cpu_scale, user_scale);
    }
    float mtp_threshold() const { return mtp_adapt_.th(); }

    /// Whether asking the MTP block for draft `n` pays under BOTH the separate MTP cumulative confidence policy
    /// (`DraftCumTable::Mtp`, Basalt c30aefe1) AND measured per-round cost-aware rate maximization (`Guesses`).
    bool mtp_wants(int n) {
        if (n <= 0) return true;
        if (mtp_cum_ * draft_cum_acc(DraftCumTable::Mtp, 1.0f) < mtp_adapt_.th()) return false;
        if (fixed_ || !measured_) return true;
        const int to = n + 2;
        more_ = knows(to) ? std::clamp((ms_[to] - round_ms(to - 1)) / one_, 0.12, 0.85)
                          : std::clamp(estimate_step_ms(to) / std::max(1e-6, one_), 0.12, 0.85);
        const double ask = fresh(asked_at_) ? ask_ms_ : 0.0;
        const double next_e = (double) mtp_cum_ * (double) draft_cum_acc(DraftCumTable::Mtp, 1.0f);
        return next_e * (round_ms(to - 1) + round_ask_ms_) > tokens_ * (more_ * one_ + ask);
    }

    /// Record MTP draft `n` (probability `p`, latency `ms`) and return whether it joins the verify window.
    /// Drops drafts that fail either the adaptive `DraftCumTable::Mtp` threshold or marginal verify cost-rate
    /// (matching Basalt `qfn_session.cpp:366` / `decode.cpp:247` window trimming so unprofitable tail drafts never
    /// trigger wasted CPU RAM expert reads or extra D2H logits copies).
    bool mtp_takes(int n, double p, double ms) {
        round_ask_ms_ += ms;
        if (!fixed_) {
            if (ms > 0.0) {
                ask_ms_ = fresh(asked_at_) ? ask_ms_ + 0.1 * (std::min(ms, 2.0 * ask_ms_) - ask_ms_) : ms;
                asked_at_ = round_;
            } else if (ms == 0.0 && asked_at_) {
                asked_at_ = round_;
            }
        }
        ++asked_;
        if (n >= 0 && n < kMaxD) {
            last_p_[n] = (float) p;
            last_n_ = std::max(last_n_, n + 1);
        }
        mtp_cum_ *= draft_cum_acc(DraftCumTable::Mtp, (float) p);
        if (mtp_cum_ < mtp_adapt_.th()) return false;
        if (!fixed_ && measured_) {
            const int to = n + 2;
            const double m = knows(to) ? std::clamp((ms_[to] - round_ms(to - 1)) / one_, 0.12, 0.85)
                                       : std::clamp(estimate_step_ms(to) / std::max(1e-6, one_), 0.12, 0.85);
            if ((double) mtp_cum_ * (round_ms(n + 1) + round_ask_ms_) <= tokens_ * m * one_) return false;
        }
        tokens_ += (double) mtp_cum_;
        return true;
    }

    /// Update per-request MTP cumulative threshold from verified window (`sent` drafts offered, `right` accepted).
    void observe_mtp(int sent, int right) {
        const int n = std::min(sent, last_n_);
        if (n > 0) mtp_adapt_.observe(last_p_, n, right);
    }

    /// STRATA_POLY_MTP_CUM override: -1 unset (auto: on when mtp_window > 4), 0 forced off, 1 forced on.
    static int mtp_cum_env() {
        const char* v = std::getenv("STRATA_POLY_MTP_CUM");
        if (!v || !*v) return -1;
        return v[0] == '0' ? 0 : 1;
    }

    /// Set default dcut minimum marginal slope (fraction of one_ per extra token) used when
    /// STRATA_POLY_DCUT_MIN_SLOPE is unset (default 0.16).
    void set_default_min_slope(double v) noexcept {
        if (v > 0.0 && v < 0.9) default_min_slope_ = v;
    }

    static bool dcut_enabled() {
        static const bool on = [] {
            const char* v = std::getenv("STRATA_DCUT");
            return !v || v[0] != '0';
        }();
        return on;
    }

    /// Test-only runtime override for dcut_force_max(): -1 = env, 0 = off, 1 = on.
    static void set_dcut_force_max_for_test(int mode) noexcept { dcut_force_max_override_() = mode; }

    static bool dcut_force_max() {
        const int ov = dcut_force_max_override_();
        if (ov >= 0) return ov != 0;
        static const bool force_max = [] {
            const char* v = std::getenv("STRATA_POLY_DCUT_FORCE_MAX");
            return v && v[0] == '1';
        }();
        return force_max;
    }

    /// The round is over: a window of t tokens wrote `wrote` of them in `ms`.  Returns the time as it counts,
    /// which is the policy's too: none for a round that recorded launches or had cold-expert swap warm-up churn,
    /// which took many rounds' time and would otherwise pollute `ms_[t]` or falsely trip `gate`.
    /// `fused`: true when the window also ran the next round's draft block inside the same GPU sync.
    /// `warmup`: true when cold experts were swapped into VRAM during this round (Magnitude 60f1ffe3e).
    double end(int t, int wrote, double ms, bool recorded, bool fused = false, bool warmup = false) {
        if (recorded || warmup) {
            ask_ms_ = prev_ask_ms_;
            asked_at_ = prev_asked_at_;
            return 0.0;
        }
        if (fixed_) return ms;
        t = std::clamp(t, 1, spec::DraftPolicy::kMaxT);
        // ms_[t] tracks verify time without draft time so fused single-sync drafts do not inflate marginal verify cost
        const double fused_draft_ms = (fused && fresh(asked_at_)) ? ask_ms_ : 0.0;
        const double vms = std::max(0.0, ms - round_ask_ms_ - fused_draft_ms);
        const double sample = knows(t) ? std::min(vms, 2.0 * ms_[t]) : vms;
        ms_[t] = knows(t) ? ms_[t] + 0.1 * (sample - ms_[t]) : sample;
        at_[t] = round_;
        measured_ = true;
        const double ask_cap = asked_ > 0 && fresh(asked_at_)
                                   ? std::min(round_ask_ms_, 2.0 * ask_ms_ * (at_once_ ? 1 : asked_))
                                   : round_ask_ms_;
        const double seen_ms = sample + ask_cap + fused_draft_ms;
        if (blocks_) gate.saw(asked_ > 0, wrote, seen_ms);
        return seen_ms;
    }

private:
    static int& dcut_force_max_override_() noexcept {
        static int mode = -1;
        return mode;
    }
    static constexpr int kMaxD = spec::DraftPolicy::kMaxT;
    bool fresh(long long at) const { return at && round_ - at <= kFresh; }
    bool knows(int t) const { return t >= 1 && t <= spec::DraftPolicy::kMaxT && fresh(at_[t]); }
    double cal(int i) const { return std::clamp((acc_sum_[i] + 8.0) / (pred_sum_[i] + 8.0), 0.75, 1.15); }
    double estimate_step_ms(int max_t) const {
        int hi = -1;
        for (int t = std::min(max_t, spec::DraftPolicy::kMaxT); t >= 2; --t)
            if (knows(t)) {
                hi = t;
                break;
            }
        if (hi >= 2 && one_ > 0.0) {
            const double slope = (ms_[hi] - one_) / double(hi - 1);
            static const double env_min_slope = [] {
                const char* v = std::getenv("STRATA_POLY_DCUT_MIN_SLOPE");
                if (v && *v) {
                    const double x = std::atof(v);
                    if (x > 0.0 && x < 0.9) return x;
                }
                return -1.0;
            }();
            const double min_slope = env_min_slope > 0.0 ? env_min_slope : default_min_slope_;
            return std::clamp(slope, min_slope * one_, 0.95 * one_);
        }
        return 0.25 * one_;
    }
    // what a round with a window of t tokens takes: as measured, or a token more than the next shorter one
    double round_ms(int t) const {
        return t <= 1 ? one_ : (!fixed_ && knows(t)) ? ms_[t] : round_ms(t - 1) + kUnmeasured * one_;
    }

    long long round_ = 0;                            // the first is 1
    double ms_[spec::DraftPolicy::kMaxT + 1] = {};   // a round's verify time by its window's tokens
    long long at_[spec::DraftPolicy::kMaxT + 1] = {};   // the round that time is of; 0: none yet
    double ask_ms_ = 0.0, prev_ask_ms_ = 0.0;        // what one guess (or block) takes
    long long asked_at_ = 0, prev_asked_at_ = 0;
    bool measured_ = false;                          // some round's time is known: asking can be weighed against it
    // online per-position calibration for AngelSpec D-cut
    double pred_sum_[kMaxD] = {};
    double acc_sum_[kMaxD] = {};
    float last_p_[kMaxD] = {};
    int last_n_ = 0;
    // separate MTP cumulative confidence policy (DraftCumTable::Mtp; c30aefe1)
    DraftCumAdapt mtp_adapt_{DraftCumTable::Mtp};
    float mtp_cum_ = 1.0f;
    // of the round
    bool blocks_ = false;
    bool at_once_ = false;
    bool fixed_ = false;
    int asked_ = 0;
    double round_ask_ms_ = 0.0;
    double one_ = 1.0, more_ = kUnmeasured, sure_ = 1.0, tokens_ = 1.0;
    double default_min_slope_ = 0.16;
};

}  // namespace strata::poly
