// src/poly/guesses_test.cpp - Guesses on a machine whose times are set: the block goes on guessing after a slow
// stretch, a stalled round and a stalled ask, comes back when windows begin to pay, and costs little where they
// do not.
//
//   g++ -std=c++20 -Iinclude src/poly/guesses_test.cpp src/spec/draft_policy.cpp -o guesses_test && ./guesses_test
#include "guesses.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <random>

using strata::poly::Guesses;
using strata::poly::df2_conf_cap;
using strata::poly::parse_df2_conf_cut_env;
using strata::poly::resolve_df2_conf_cut_auto;
using strata::spec::DraftPolicy;

namespace {

int checks = 0;
void check(bool ok, const char* what, double got) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s (%.3f)\n", what, got);
        std::exit(1);
    }
}

// A token alone takes `one` ms, a token more in a window `step` of that, and asking the block `ask`: a block that
// is a model of its own, as Gemma 4's, takes about this much of a token.  A round's time is multiplied by
// slow(round), an ask's by slow_ask(round).
struct Machine {
    double one = 18.0, step = 0.33, ask = 5.0;
    std::function<double(long long)> slow = [](long long) { return 1.0; };
    std::function<double(long long)> slow_ask = [](long long) { return 1.0; };
};

struct Sum {
    long long rounds = 0, windows = 0, tokens = 0;
    double ms = 0.0;
    double share() const { return double(windows) / double(rounds); }   // of the rounds, those with a guess in
    double rate() const { return 1000.0 * double(tokens) / ms; }        // tokens a second
};

// Rounds as Session::generate() makes them, without repeats.  More than half of the block's guesses are nearly
// sure, some are likely and a few are not, and a guess is right as often as the block says.
template<class G>
struct Play {
    G g;
    DraftPolicy policy{4};
    std::mt19937 rng{20261010};
    long long round = 0;

    Sum rounds(const Machine& m, long long n) {
        Sum s;
        std::uniform_real_distribution<double> u(0.0, 1.0);
        for (long long i = 0; i < n; ++i, ++round) {
            const bool ask = g.begin(true, policy);
            bool right[3] = {};
            double asking = 0.0;
            int n_d = 0;
            if (ask)
                for (; n_d < 3 && g.wants(n_d); ++n_d) {
                    const double kind = u(rng);
                    const double p = kind < 0.55 ? 0.85 + 0.14 * u(rng) : kind < 0.85 ? 0.5 + 0.35 * u(rng) : 0.05 + 0.45 * u(rng);
                    const double took = m.ask * m.slow_ask(round);
                    asking += took;
                    right[n_d] = u(rng) < p;
                    if (!g.takes(n_d, p, took)) break;
                }
            const int t = 1 + n_d;
            int ok = 0;
            while (ok < n_d && right[ok]) ++ok;
            const double ms = m.one * (1.0 + m.step * (t - 1)) * m.slow(round) + asking;
            policy.observe(false, t, ok, 0, g.end(t, 1 + ok, ms, false));
            ++s.rounds, s.windows += t > 1, s.tokens += 1 + ok, s.ms += ms;
        }
        return s;
    }
};

// What each case measures, for any rule with Guesses' four calls.
struct Cases {
    double steady = 0, steady_rate = 0;   // the share of rounds with a guess on the machine as it is, and tokens/s
    double after_stretch = 0;             // that share after 30 rounds that took 20 times as long
    double after_round = 0;               // after one round that took 30 times as long
    double after_ask = 0;                 // after one ask that took 100 times as long
    double after_cold = 0;                // after 400 rounds in which a token more cost nearly a token
    double dear_rate = 0;                 // tokens/s where a token more always costs nearly a token
};

template<class G>
Cases cases() {
    Cases c;
    const Machine plain;
    {
        Play<G> p;
        p.rounds(plain, 300);
        const Sum s = p.rounds(plain, 2000);
        c.steady = s.share(), c.steady_rate = s.rate();
    }
    {
        Play<G> p;
        Machine m;
        m.slow = [](long long r) { return r >= 300 && r < 330 ? 20.0 : 1.0; };
        p.rounds(m, 300 + 30 + 100);
        c.after_stretch = p.rounds(m, 300).share();
    }
    {
        Play<G> p;
        Machine m;
        m.slow = [](long long r) { return r == 300 ? 30.0 : 1.0; };
        p.rounds(m, 301);
        c.after_round = p.rounds(m, 300).share();
    }
    {
        Play<G> p;
        Machine m;
        m.slow_ask = [](long long r) { return r == 300 ? 100.0 : 1.0; };
        p.rounds(m, 301);
        c.after_ask = p.rounds(m, 300).share();
    }
    {
        Play<G> p;
        Machine dear;
        dear.step = 0.97;
        p.rounds(dear, 400);
        p.rounds(plain, 150);
        c.after_cold = p.rounds(plain, 300).share();
    }
    {
        Play<G> p;
        Machine dear;
        dear.step = 0.97;
        p.rounds(dear, 300);
        c.dear_rate = p.rounds(dear, 4000).rate();
    }
    return c;
}

}  // namespace

#ifndef GUESSES_TEST_NO_MAIN
int main() {
    const Cases c = cases<Guesses>();
    const double alone = 1000.0 / Machine().one;   // tokens a second without a guess
    check(c.steady > 0.8, "on a machine as it is, most rounds have a guess", c.steady);
    check(c.steady_rate > 1.05 * alone, "and the answer is written faster for them", c.steady_rate / alone);
    check(c.after_stretch > 0.9 * c.steady, "the guesses come back after a slow stretch", c.after_stretch);
    check(c.after_round > 0.9 * c.steady, "one stalled round does not stop them", c.after_round);
    check(c.after_ask > 0.9 * c.steady, "nor does one stalled ask", c.after_ask);
    check(c.after_cold > 0.9 * c.steady, "they begin when windows begin to pay", c.after_cold);
    check(c.dear_rate > 0.97 * alone, "where a window does not pay, looking again costs under 3%", c.dear_rate / alone);

    // AngelSpec D-cut: fast full-VRAM GPU (step = 0.05) should keep deeper windows; slow verify (step = 0.45) with
    // overconfident tail probabilities should truncate and beat naive full-block verify.
    {
        std::mt19937 rng{4242};
        std::uniform_real_distribution<double> u(0.0, 1.0);
        // Overconfident top-16 probabilities (reported ~0.85 while true acceptance decays by slot)
        const double true_p[7] = {0.82, 0.72, 0.60, 0.45, 0.30, 0.20, 0.15};
        const float rep_p[7] = {0.92f, 0.88f, 0.85f, 0.80f, 0.75f, 0.70f, 0.65f};
        auto run_sim = [&](double step, bool use_dcut) {
            Guesses g;
            DraftPolicy pol{8};
            double tot_ms = 0.0;
            long long tot_tok = 0, tot_k = 0;
            const int rounds = 600;
            for (int r = 0; r < rounds; ++r) {
                g.begin(true, pol, true);
                const int k = use_dcut ? g.choose_block(rep_p, 7, 1.5) : 7;
                int ok = 0;
                while (ok < k && u(rng) < true_p[ok]) ++ok;
                const double vms = 10.0 * (1.0 + step * double(k));
                const double ms = vms + 1.5;
                if (use_dcut) g.observe_block(k, ok);
                g.end(1 + k, 1 + ok, ms, false);
                if (r >= 100) {
                    tot_ms += ms;
                    tot_tok += 1 + ok;
                    tot_k += k;
                }
            }
            return std::pair<double, double>{1000.0 * double(tot_tok) / tot_ms, double(tot_k) / 500.0};
        };
        const auto [fast_rate, fast_k] = run_sim(0.05, true);
        const auto [fast_full, _f] = run_sim(0.05, false);
        const auto [slow_dcut, slow_k] = run_sim(0.45, true);
        const auto [slow_full, _s] = run_sim(0.45, false);
        check(fast_k > slow_k + 1.0, "D-cut keeps deeper windows on fast GPU than slow verify", fast_k - slow_k);
        check(slow_dcut > slow_full * 1.10, "D-cut beats naive full-block when verify is expensive", slow_dcut / slow_full);
        check(fast_rate >= fast_full * 0.99 && fast_rate > 205.0,
              "D-cut matches or beats full-block on fast full-VRAM GPU", fast_rate / fast_full);
    }
    // Cold-expert swap warm-up protection (Magnitude 60f1ffe3e): warmup=true rounds must not pollute ms_[t],
    // ask_ms_, or trip Gate::pays even under severe transient SSD/RAM-to-VRAM swap latency spikes.
    {
        Guesses g;
        DraftPolicy pol{8};
        const float p[4] = {0.9f, 0.85f, 0.8f, 0.75f};
        for (int r = 0; r < 30; ++r) {
            const bool ask = g.begin(true, pol, true);
            if (ask) {
                (void) g.choose_block(p, 4, 1.5);
                g.end(5, 4, 14.0, false, false, false);
            } else {
                g.end(1, 1, 10.0, false, false, false);
            }
        }
        const double est_before = g.estimate_window_ms(5);
        const int seen1_before = g.gate.seen[1];
        const double ms1_before = g.gate.ms[1];
        check(g.gate.pays, "steady-state drafting pays before cold-swap burst", est_before);
        for (int w = 0; w < 20; ++w) {
            (void) g.begin(true, pol, true);
            (void) g.choose_block(p, 4, 40.0);
            const double counted = g.end(5, 1, 500.0, false, false, /*warmup=*/true);
            check(counted == 0.0, "cold-swap warmup round returns 0.0 counted ms", counted);
        }
        check(g.gate.pays, "cold-swap warmup burst does not falsely trip DraftGate", g.gate.ms[1]);
        check(g.gate.seen[1] == seen1_before && g.gate.ms[1] == ms1_before,
              "cold-swap warmup burst leaves Gate counters and EMA untouched", g.gate.ms[1] - ms1_before);
        check(std::fabs(g.estimate_window_ms(5) - est_before) < 1e-6,
              "cold-swap warmup burst leaves verify/ask latency estimates untouched",
              g.estimate_window_ms(5) - est_before);
    }

    // DFlash2 cumulative confidence cutoff helpers (df2_conf_cap, resolve_df2_conf_cut_auto, parse_df2_conf_cut_env).
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        const float p4[4] = {0.95f, 0.85f, 0.70f, 0.55f};
        check(df2_conf_cap(p4, 4, 0.0f) == 4, "df2_conf_cap: 0.0f returns n", df2_conf_cap(p4, 4, 0.0f));
        check(df2_conf_cap(p4, 4, -0.5f) == 4, "df2_conf_cap: negative cutoff returns n", df2_conf_cap(p4, 4, -0.5f));
        check(df2_conf_cap(p4, 4, qnan) == 4, "df2_conf_cap: NaN cutoff returns n", df2_conf_cap(p4, 4, qnan));
        check(df2_conf_cap(p4, 4, inf) == 4, "df2_conf_cap: +Inf cutoff returns n", df2_conf_cap(p4, 4, inf));
        // Cumulative products: 0.95, 0.8075, 0.56525, 0.3108875
        check(df2_conf_cap(p4, 4, 0.50f) == 3, "df2_conf_cap: [0.95,0.85,0.70,0.55] @ 0.50 -> 3",
              df2_conf_cap(p4, 4, 0.50f));
        check(df2_conf_cap(p4, 4, 0.80f) == 2, "df2_conf_cap: [0.95,0.85,0.70,0.55] @ 0.80 -> 2",
              df2_conf_cap(p4, 4, 0.80f));
        check(df2_conf_cap(p4, 4, 0.96f) == 0, "df2_conf_cap: [0.95,0.85,0.70,0.55] @ 0.96 -> 0",
              df2_conf_cap(p4, 4, 0.96f));
        const float p_exact[3] = {1.0f, 1.0f, 0.99f};
        check(df2_conf_cap(p_exact, 3, 1.0f) == 2, "df2_conf_cap: exact 1.0 cutoff keeps 1.0 prefix",
              df2_conf_cap(p_exact, 3, 1.0f));

        // Hostile inputs: nullptr, n<=0, NaN, -Inf, +Inf, negative, zero, >1.0 clamping
        check(df2_conf_cap(nullptr, 4, 0.50f) == 0, "df2_conf_cap: nullptr returns 0",
              df2_conf_cap(nullptr, 4, 0.50f));
        check(df2_conf_cap(p4, 0, 0.50f) == 0, "df2_conf_cap: n=0 returns 0", df2_conf_cap(p4, 0, 0.50f));
        check(df2_conf_cap(p4, -3, 0.50f) == 0, "df2_conf_cap: n<0 returns 0", df2_conf_cap(p4, -3, 0.50f));
        const float p_nan[3] = {0.95f, qnan, 0.95f};
        const float p_ninf[3] = {0.95f, -inf, 0.95f};
        const float p_pinf[3] = {0.95f, inf, 0.95f};
        const float p_neg[3] = {0.95f, -0.5f, 0.95f};
        const float p_zero[3] = {0.95f, 0.0f, 0.95f};
        const float p_over[3] = {1.5f, 0.60f, 0.60f};   // clamped: 1.0, 0.60, 0.36
        check(df2_conf_cap(p_nan, 3, 0.50f) == 1, "df2_conf_cap: breaks on NaN probability",
              df2_conf_cap(p_nan, 3, 0.50f));
        check(df2_conf_cap(p_ninf, 3, 0.50f) == 1, "df2_conf_cap: breaks on -Inf probability",
              df2_conf_cap(p_ninf, 3, 0.50f));
        check(df2_conf_cap(p_pinf, 3, 0.50f) == 1, "df2_conf_cap: breaks on +Inf probability",
              df2_conf_cap(p_pinf, 3, 0.50f));
        check(df2_conf_cap(p_neg, 3, 0.50f) == 1, "df2_conf_cap: breaks on negative probability",
              df2_conf_cap(p_neg, 3, 0.50f));
        check(df2_conf_cap(p_zero, 3, 0.50f) == 1, "df2_conf_cap: breaks on zero probability",
              df2_conf_cap(p_zero, 3, 0.50f));
        check(df2_conf_cap(p_over, 3, 0.50f) == 2, "df2_conf_cap: clamps p>1.0 to 1.0",
              df2_conf_cap(p_over, 3, 0.50f));

        // Hardware-tier auto thresholds
        check(std::fabs(resolve_df2_conf_cut_auto(10, false) - 0.55f) < 1e-6f,
              "resolve_df2_conf_cut_auto: !all_cached (10 cores) -> 0.55",
              resolve_df2_conf_cut_auto(10, false));
        check(std::fabs(resolve_df2_conf_cut_auto(64, false) - 0.55f) < 1e-6f,
              "resolve_df2_conf_cut_auto: !all_cached (64 cores) -> 0.55",
              resolve_df2_conf_cut_auto(64, false));
        check(std::fabs(resolve_df2_conf_cut_auto(0, false) - 0.55f) < 1e-6f,
              "resolve_df2_conf_cut_auto: !all_cached (non-Metal) -> 0.55",
              resolve_df2_conf_cut_auto(0, false));
        check(std::fabs(resolve_df2_conf_cut_auto(10, true) - 0.50f) < 1e-6f,
              "resolve_df2_conf_cut_auto: 10 cores all_cached -> 0.50",
              resolve_df2_conf_cut_auto(10, true));
        check(std::fabs(resolve_df2_conf_cut_auto(20, true) - 0.50f) < 1e-6f,
              "resolve_df2_conf_cut_auto: 20 cores all_cached -> 0.50",
              resolve_df2_conf_cut_auto(20, true));
        check(std::fabs(resolve_df2_conf_cut_auto(24, true) - 0.50f) < 1e-6f,
              "resolve_df2_conf_cut_auto: 24 cores all_cached -> 0.50",
              resolve_df2_conf_cut_auto(24, true));
        check(std::fabs(resolve_df2_conf_cut_auto(32, true) - 0.35f) < 1e-6f,
              "resolve_df2_conf_cut_auto: 32 cores all_cached -> 0.35",
              resolve_df2_conf_cut_auto(32, true));
        check(std::fabs(resolve_df2_conf_cut_auto(40, true) - 0.35f) < 1e-6f,
              "resolve_df2_conf_cut_auto: 40 cores all_cached -> 0.35",
              resolve_df2_conf_cut_auto(40, true));
        check(resolve_df2_conf_cut_auto(64, true) == 0.0f,
              "resolve_df2_conf_cut_auto: 64 cores all_cached -> 0.0",
              resolve_df2_conf_cut_auto(64, true));
        check(resolve_df2_conf_cut_auto(0, true) == 0.0f,
              "resolve_df2_conf_cut_auto: 0 cores all_cached -> 0.0",
              resolve_df2_conf_cut_auto(0, true));

        // Env parsing helper
        bool ok = false;
        check(parse_df2_conf_cut_env(nullptr, &ok) == 0.0f && ok, "parse_df2_conf_cut_env: nullptr -> off", ok);
        check(parse_df2_conf_cut_env("", &ok) == 0.0f && ok, "parse_df2_conf_cut_env: empty -> off", ok);
        check(parse_df2_conf_cut_env("  \t ", &ok) == 0.0f && ok, "parse_df2_conf_cut_env: whitespace -> off", ok);
        check(parse_df2_conf_cut_env("0", &ok) == 0.0f && ok, "parse_df2_conf_cut_env: 0 -> off", ok);
        check(parse_df2_conf_cut_env("0.0", &ok) == 0.0f && ok, "parse_df2_conf_cut_env: 0.0 -> off", ok);
        check(parse_df2_conf_cut_env("OFF", &ok) == 0.0f && ok, "parse_df2_conf_cut_env: OFF -> off", ok);
        check(parse_df2_conf_cut_env("false", &ok) == 0.0f && ok, "parse_df2_conf_cut_env: false -> off", ok);
        check(parse_df2_conf_cut_env("No", &ok) == 0.0f && ok, "parse_df2_conf_cut_env: No -> off", ok);
        check(parse_df2_conf_cut_env("auto", &ok) == -1.0f && ok, "parse_df2_conf_cut_env: auto -> -1", ok);
        check(parse_df2_conf_cut_env("AUTO", &ok) == -1.0f && ok, "parse_df2_conf_cut_env: AUTO -> -1", ok);
        check(parse_df2_conf_cut_env("On", &ok) == -1.0f && ok, "parse_df2_conf_cut_env: On -> -1", ok);
        check(parse_df2_conf_cut_env("TRUE", &ok) == -1.0f && ok, "parse_df2_conf_cut_env: TRUE -> -1", ok);
        check(parse_df2_conf_cut_env("yes", &ok) == -1.0f && ok, "parse_df2_conf_cut_env: yes -> -1", ok);
        check(std::fabs(parse_df2_conf_cut_env(" 0.55 ", &ok) - 0.55f) < 1e-6f && ok,
              "parse_df2_conf_cut_env: 0.55 -> 0.55", ok);
        check(std::fabs(parse_df2_conf_cut_env("1.0", &ok) - 1.0f) < 1e-6f && ok,
              "parse_df2_conf_cut_env: 1.0 -> 1.0", ok);
        check(parse_df2_conf_cut_env("-0.5", &ok) == 0.0f && !ok, "parse_df2_conf_cut_env: negative fails closed", ok);
        check(parse_df2_conf_cut_env("-0", &ok) == 0.0f && !ok, "parse_df2_conf_cut_env: -0 fails closed", ok);
        check(parse_df2_conf_cut_env("1.5", &ok) == 0.0f && !ok, "parse_df2_conf_cut_env: >1 fails closed", ok);
        check(parse_df2_conf_cut_env("nan", &ok) == 0.0f && !ok, "parse_df2_conf_cut_env: nan fails closed", ok);
        check(parse_df2_conf_cut_env("inf", &ok) == 0.0f && !ok, "parse_df2_conf_cut_env: inf fails closed", ok);
        check(parse_df2_conf_cut_env("0.5abc", &ok) == 0.0f && !ok, "parse_df2_conf_cut_env: trailing garbage fails", ok);
        check(parse_df2_conf_cut_env("bogus", &ok) == 0.0f && !ok, "parse_df2_conf_cut_env: bogus fails closed", ok);
    }

    // Guesses::choose_block with conf_cut: identical to 3-arg call when 0.f, trims over-proposed tails when > 0.f,
    // and preserves dcut_force_max override.
    {
        struct ForceMaxGuard {
            ~ForceMaxGuard() { Guesses::set_dcut_force_max_for_test(-1); }
        } guard;
        Guesses::set_dcut_force_max_for_test(0);

        const float probs[7] = {0.95f, 0.85f, 0.70f, 0.55f, 0.50f, 0.45f, 0.40f};
        Guesses g_ref, g_zero, g_cut;
        DraftPolicy pol_ref{8}, pol_zero{8}, pol_cut{8};
        // Warm up with flat verify curve (step = 0.05) so unconstrained choose_block picks k > 3.
        for (int r = 0; r < 20; ++r) {
            (void) g_ref.begin(true, pol_ref, true);
            (void) g_zero.begin(true, pol_zero, true);
            (void) g_cut.begin(true, pol_cut, true);
            const int k_ref = g_ref.choose_block(probs, 7, 1.5);
            const int k_zero = g_zero.choose_block(probs, 7, 1.5, 0.0f);
            const int k_cut = g_cut.choose_block(probs, 7, 1.5, 0.50f);
            check(k_zero == k_ref, "choose_block(conf_cut=0.0f) matches 3-arg call", k_zero - k_ref);
            check(k_cut <= 3, "choose_block(conf_cut=0.50f) caps depth at df2_conf_cap=3", k_cut);
            if (r >= 5) {
                check(k_ref > 3, "unconstrained choose_block keeps >3 on flat verify curve", k_ref);
                check(k_cut < k_ref, "conf_cut=0.50f trims over-proposed tail vs unconstrained", k_ref - k_cut);
            }
            const double ms_ref = 10.0 * (1.0 + 0.05 * double(k_ref)) + 1.5;
            const double ms_cut = 10.0 * (1.0 + 0.05 * double(k_cut)) + 1.5;
            g_ref.observe_block(k_ref, std::min(k_ref, 2));
            g_zero.observe_block(k_zero, std::min(k_zero, 2));
            g_cut.observe_block(k_cut, std::min(k_cut, 2));
            g_ref.end(1 + k_ref, 1 + std::min(k_ref, 2), ms_ref, false);
            g_zero.end(1 + k_zero, 1 + std::min(k_zero, 2), ms_ref, false);
            g_cut.end(1 + k_cut, 1 + std::min(k_cut, 2), ms_cut, false);
        }

        // Cutoff > p[0] returns 0 cleanly.
        (void) g_cut.begin(true, pol_cut, true);
        const int k_none = g_cut.choose_block(probs, 7, 1.5, 0.99f);
        check(k_none == 0, "choose_block(conf_cut=0.99f > p[0]) returns 0", k_none);

        // dcut_force_max overrides conf_cut.
        Guesses::set_dcut_force_max_for_test(1);
        (void) g_cut.begin(true, pol_cut, true);
        const int k_forced = g_cut.choose_block(probs, 7, 1.5, 0.99f);
        check(k_forced == 7, "dcut_force_max overrides conf_cut and returns n", k_forced);
    }
    std::printf("guesses_test: %d checks passed\n", checks);
    return 0;
}
#endif
