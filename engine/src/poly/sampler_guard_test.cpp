// src/poly/sampler_guard_test.cpp - Standalone CPU unit tests for non-finite logits (NaN / +Inf) guardrails
// across most_likely_guarded(), Sampler::pick(), Sampler::verify_leviathan(), grammar masks, penalties, and logit_bias.
#define STRATA_POLY_SAMPLER_STANDALONE 1
#include "sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::poly;

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void check_eq_i(int got, int expected, const char* msg) {
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s (got=%d expected=%d)\n", msg, got, expected);
        ++g_fail;
    }
}

inline bool bit_allowed(const int32_t* mask, int id) {
    return ((static_cast<uint32_t>(mask[id >> 5]) >> (id & 31)) & 1u) != 0u;
}

inline void set_bit(std::vector<int32_t>& mask, int id) {
    mask[static_cast<size_t>(id >> 5)] |= static_cast<int32_t>(1u << (id & 31));
}

int ref_most_likely_finite(const std::vector<float>& logits) {
    if (logits.empty()) return 0;
    int best = 0;
    float mx = logits[0];
    for (int i = 1; i < static_cast<int>(logits.size()); ++i) {
        if (logits[static_cast<size_t>(i)] > mx) {
            mx = logits[static_cast<size_t>(i)];
            best = i;
        }
    }
    return best;
}

std::vector<float> make_finite_logits(int n, uint64_t seed) {
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    std::vector<float> v(static_cast<size_t>(n));
    for (float& x : v) x = dist(gen);
    return v;
}

std::vector<int32_t> make_mixed_mask(int n_vocab) {
    const int n_words = (n_vocab + 31) >> 5;
    std::vector<int32_t> mask(static_cast<size_t>(n_words), 0);
    for (int wi = 0; wi < n_words; ++wi) {
        const int r = wi % 5;
        if (r == 0) mask[static_cast<size_t>(wi)] = 0;
        else if (r == 1) mask[static_cast<size_t>(wi)] = static_cast<int32_t>(0xFFFFFFFFu);   // full 32 bits
        else if (r == 2) mask[static_cast<size_t>(wi)] = static_cast<int32_t>(0x00100105u);   // 4 bits (scalar branch)
        else if (r == 3) mask[static_cast<size_t>(wi)] = static_cast<int32_t>(0x10410105u);   // 6 bits (8-wide branch)
        else mask[static_cast<size_t>(wi)] = static_cast<int32_t>(0xFFFEFFFDu);               // 30 bits (partial dense)
    }
    if ((n_vocab & 31) != 0) {
        // Set dirty upper padding bits in last word to verify tail_mask clears them.
        mask.back() |= static_cast<int32_t>(~((1u << (n_vocab & 31)) - 1u));
    }
    return mask;
}

template <typename Fn>
void expect_collapse(Fn&& fn, Sampler* sp, const char* label) {
    const uint64_t g_before = nonfinite_logit_stats().collapse_aborts;
    const uint64_t l_before = sp ? sp->nonfinite_stats().collapse_aborts : 0;
    bool threw = false;
    try {
        fn();
    } catch (const NonFiniteLogitsError& e) {
        threw = (e.what() != nullptr && e.what()[0] != '\0');
    }
    check(threw, label);
    check(nonfinite_logit_stats().collapse_aborts == g_before + 1, label);
    if (sp) check(sp->nonfinite_stats().collapse_aborts == l_before + 1, label);
}

// 1. Finite logits bit/byte-exact parity across all paths; zero non-finite counters.
void test_finite_parity() {
    reset_nonfinite_logit_stats();
    Sampler sp, sp_ref;

    // Edge cases: empty / null
    check_eq_i(most_likely_guarded(nullptr, 10), 0, "null logits returns 0");
    const float dummy = 1.0f;
    check_eq_i(most_likely_guarded(&dummy, 0), 0, "n=0 returns 0");

    // All-negative finite logits + ties (lowest id wins)
    {
        std::vector<float> neg = {-500.f, -100.f, -100.f, -200.f, -100.f, -999.f, -100.f, -300.f, -100.f};
        check_eq_i(most_likely_guarded(neg.data(), static_cast<int>(neg.size())), 1,
                   "negative finite logits lowest-id tie break");
    }

    for (int n_vocab : {317, 2048}) {
        auto logits = make_finite_logits(n_vocab, 1001ull + static_cast<uint64_t>(n_vocab));
        logits[42] = 12.5f;
        logits[137] = 12.5f;  // exact tie -> 42 must win
        logits[static_cast<size_t>(n_vocab - 1)] = 12.5f;

        check_eq_i(most_likely_guarded(logits.data(), n_vocab), ref_most_likely_finite(logits),
                   "most_likely_guarded finite parity");
        check_eq_i(most_likely_guarded(logits.data(), n_vocab), 42, "most_likely_guarded tie-break");

        const std::vector<int32_t> history = {42, 42, 137, 5, 19, n_vocab - 1};
        const auto mask = make_mixed_mask(n_vocab);
        std::vector<float> naive(static_cast<size_t>(n_vocab));
        for (int i = 0; i < n_vocab; ++i) {
            naive[static_cast<size_t>(i)] = bit_allowed(mask.data(), i) ? logits[static_cast<size_t>(i)] : -INFINITY;
        }

        // Greedy (unconstrained & grammar-constrained, with and without penalties/bias)
        {
            Sampling s;
            s.temperature = 0.f;
            std::mt19937_64 r1(11), r2(11);
            check_eq_i(sp.pick(logits.data(), n_vocab, s, history, r1), 42, "Sampler greedy finite");
            const int gf = sp.pick(logits.data(), n_vocab, s, history, r1, mask.data());
            const int gr = sp_ref.pick(naive.data(), n_vocab, s, history, r2, nullptr);
            check_eq_i(gf, gr, "Sampler grammar greedy parity");
            check(bit_allowed(mask.data(), gf), "Sampler grammar greedy allowed");

            s.penalty_last_n = 16;
            s.penalty_repeat = 1.2f;
            s.penalty_freq = 0.3f;
            s.penalty_present = 0.2f;
            s.logit_bias = {{42, -100.f}, {7, 3.0f}};
            const int gfp = sp.pick(logits.data(), n_vocab, s, history, r1, mask.data());
            const int grp = sp_ref.pick(naive.data(), n_vocab, s, history, r2, nullptr);
            check_eq_i(gfp, grp, "Sampler grammar greedy + penalties/bias parity");
        }

        // Stochastic top_k < n_vocab and top_k == n_vocab, top_p, min_p, temperature, penalties, bias, grammar
        for (int tk : {0, 1, 20, 64}) {
            Sampling s;
            s.temperature = 0.7f;
            s.top_k = tk;
            s.top_p = 0.9f;
            s.min_p = 0.05f;
            s.penalty_last_n = 32;
            s.penalty_repeat = 1.15f;
            s.penalty_freq = 0.2f;
            s.penalty_present = 0.1f;
            s.logit_bias = {{42, -100.f}, {137, 1.5f}};
            for (int trial = 0; trial < 10; ++trial) {
                const uint64_t seed = 5000ull + static_cast<uint64_t>(tk * 97 + trial);
                std::mt19937_64 r1(seed), r2(seed);
                const int tf = sp.pick(logits.data(), n_vocab, s, history, r1, mask.data());
                const int tr = sp_ref.pick(naive.data(), n_vocab, s, history, r2, nullptr);
                check_eq_i(tf, tr, "Sampler stochastic grammar vs naive parity");
                check(bit_allowed(mask.data(), tf), "Sampler stochastic grammar allowed");
            }
        }

        // verify_leviathan (one-hot and multi-candidate, with & without grammar)
        {
            Sampling s;
            s.temperature = 0.8f;
            s.top_k = 20;
            s.top_p = 0.95f;
            const int32_t q_ids[2] = {42, 137};
            const float q_p[2] = {0.6f, 0.4f};
            std::mt19937_64 r1(909), r2(909);
            int32_t out1 = -1, out2 = -1;
            const bool acc1 = sp.verify_leviathan(logits.data(), n_vocab, s, history, r1, 42, q_ids, q_p, 2, out1);
            check(out1 >= 0 && out1 < n_vocab, "verify_leviathan finite token in range");
            if (acc1) check_eq_i(out1, 42, "verify_leviathan accepted returns draft");

            const bool acc2 = sp.verify_leviathan(logits.data(), n_vocab, s, history, r2, 42, nullptr, nullptr, 0,
                                                  out2, mask.data());
            (void) acc2;
            check(out2 >= 0 && out2 < n_vocab && bit_allowed(mask.data(), out2),
                  "verify_leviathan grammar finite allowed");
        }
    }

    const auto gs = nonfinite_logit_stats();
    const auto ls = sp.nonfinite_stats();
    check(gs.sanitized_rows == 0 && gs.sanitized_values == 0 && gs.collapse_aborts == 0,
          "finite parity keeps global nonfinite stats zero");
    check(ls.sanitized_rows == 0 && ls.sanitized_values == 0 && ls.collapse_aborts == 0,
          "finite parity keeps local nonfinite stats zero");
    std::printf("[PASS] test_finite_parity\n");
}

// 2. Partial NaN in first k, middle, tail, k == n_vocab, and <k finite tokens (with & without grammar).
void test_partial_nan() {
    reset_nonfinite_logit_stats();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    constexpr int kVocab = 517;   // non-multiple of 8 and 32
    const std::vector<int32_t> history;
    const std::vector<int> nan_ids = {0, 1, 5, 19, 64, 128, 255, 513, 515, 516};
    auto is_nan_id = [&](int id) {
        return std::find(nan_ids.begin(), nan_ids.end(), id) != nan_ids.end();
    };

    auto logits = make_finite_logits(kVocab, 2026);
    for (float& x : logits) x = -5.0f;
    const int winner = 300;
    logits[static_cast<size_t>(winner)] = 20.0f;
    logits[static_cast<size_t>(winner + 1)] = 2.0f;
    for (int id : nan_ids) logits[static_cast<size_t>(id)] = qnan;

    // most_likely_guarded
    check_eq_i(most_likely_guarded(logits.data(), kVocab), winner, "most_likely_guarded ignores partial NaN");

    // Sampler::pick (greedy, top_k=20, top_k=0)
    Sampler sp;
    std::mt19937_64 rng(77);
    {
        Sampling sg;
        sg.temperature = 0.f;
        check_eq_i(sp.pick(logits.data(), kVocab, sg, history, rng), winner, "Sampler greedy ignores partial NaN");
    }
    for (int tk : {20, 0}) {
        sp.reset_nonfinite_stats();
        Sampling s;
        s.temperature = 0.7f;
        s.top_k = tk;
        s.top_p = 0.95f;
        for (int d = 0; d < 200; ++d) {
            const int tok = sp.pick(logits.data(), kVocab, s, history, rng);
            check(!is_nan_id(tok) && tok == winner, "Sampler partial NaN never picks NaN and picks finite winner");
        }
        check(sp.nonfinite_stats().sanitized_rows == 200, "partial NaN in scanned candidates increments sanitized_rows");
        check(sp.nonfinite_stats().sanitized_values >= 200 * 4, "partial NaN increments sanitized_values");
        check(sp.nonfinite_stats().collapse_aborts == 0, "partial NaN never aborts");
    }

    // verify_leviathan with NaN draft token must reject 100% and return finite winner
    {
        Sampling s;
        s.temperature = 0.7f;
        s.top_k = 20;
        for (int d = 0; d < 200; ++d) {
            int32_t out = -1;
            const bool acc = sp.verify_leviathan(logits.data(), kVocab, s, history, rng, 0, nullptr, nullptr, 0, out);
            check(!acc && out == winner && !is_nan_id(out), "verify_leviathan rejects NaN draft and picks finite");
        }
    }

    // Fewer than k finite tokens (3 finite, rest NaN): no UB in make_heap / sort / softmax, trailing -INF trimmed
    {
        std::vector<float> sparse(kVocab, qnan);
        sparse[17] = 10.0f;
        sparse[250] = 9.0f;
        sparse[514] = 8.0f;
        Sampling s;
        s.temperature = 0.8f;
        s.top_k = 20;
        sp.reset_nonfinite_stats();
        for (int d = 0; d < 200; ++d) {
            const int tok = sp.pick(sparse.data(), kVocab, s, history, rng);
            check(tok == 17 || tok == 250 || tok == 514, "<k finite with NaN only draws from the 3 finite tokens");
        }
        check(sp.nonfinite_stats().sanitized_rows == 200, "<k finite records sanitized_rows");
    }

    // Grammar-constrained partial NaN (greedy, top_k=20, top_k=0, verify_leviathan)
    {
        const int n_words = (kVocab + 31) >> 5;
        std::vector<int32_t> mask(static_cast<size_t>(n_words), 0);
        // Include NaNs from first k, middle, tail plus finite winner in both sparse and dense words.
        for (int id : nan_ids) set_bit(mask, id);
        for (int id = 288; id < 320; ++id) set_bit(mask, id);   // full 32-bit word containing winner=300
        set_bit(mask, 290);
        logits[290] = qnan;   // NaN inside full 32-bit grammar word

        Sampling sg;
        sg.temperature = 0.f;
        check_eq_i(sp.pick(logits.data(), kVocab, sg, history, rng, mask.data()), winner,
                   "grammar greedy ignores partial NaN");

        for (int tk : {20, 0}) {
            sp.reset_nonfinite_stats();
            Sampling s;
            s.temperature = 0.7f;
            s.top_k = tk;
            for (int d = 0; d < 200; ++d) {
                const int tok = sp.pick(logits.data(), kVocab, s, history, rng, mask.data());
                check(bit_allowed(mask.data(), tok) && tok == winner,
                      "grammar sampled partial NaN picks finite allowed winner");
            }
            check(sp.nonfinite_stats().sanitized_rows == 200, "grammar partial NaN increments sanitized_rows");
        }

        Sampling sv;
        sv.temperature = 0.7f;
        sv.top_k = 20;
        for (int d = 0; d < 50; ++d) {
            int32_t out = -1;
            const bool acc =
                sp.verify_leviathan(logits.data(), kVocab, sv, history, rng, 290, nullptr, nullptr, 0, out, mask.data());
            check(!acc && out == winner && bit_allowed(mask.data(), out),
                  "grammar verify_leviathan rejects NaN draft");
        }
    }

    std::printf("[PASS] test_partial_nan\n");
}

// 3. Partial +Inf (single and multiple, in first k, 8-wide loop, and scalar tail) across all paths.
void test_partial_pos_inf() {
    reset_nonfinite_logit_stats();
    const float pinf = std::numeric_limits<float>::infinity();
    constexpr int kVocab = 517;
    const std::vector<int32_t> history;
    const int winner = 300;

    // Single +Inf in middle (8-wide loop)
    {
        std::vector<float> logits(kVocab, -4.0f);
        logits[winner] = 20.0f;
        logits[127] = pinf;

        NonFiniteLogitStats local{};
        check_eq_i(most_likely_guarded(logits.data(), kVocab, &local), winner,
                   "most_likely_guarded excludes single +Inf");
        check(local.sanitized_rows == 1 && local.sanitized_values == 1 && local.collapse_aborts == 0,
              "most_likely_guarded single +Inf exact telemetry");
    }

    // Multiple +Inf across first k, 8-wide fast-skip loop, and scalar tail
    const std::vector<int> inf_ids = {0, 3, 19, 40, 127, 256, kVocab - 2, kVocab - 1};
    std::vector<float> logits(kVocab, -4.0f);
    logits[winner] = 20.0f;
    for (int id : inf_ids) logits[static_cast<size_t>(id)] = pinf;

    {
        NonFiniteLogitStats local{};
        check_eq_i(most_likely_guarded(logits.data(), kVocab, &local), winner,
                   "most_likely_guarded excludes multiple +Inf");
        check(local.sanitized_rows == 1 && local.sanitized_values == inf_ids.size(),
              "most_likely_guarded multiple +Inf counts every +Inf");
    }

    Sampler sp;
    std::mt19937_64 rng(31337);

    // Sampler::pick greedy
    {
        sp.reset_nonfinite_stats();
        Sampling sg;
        sg.temperature = 0.f;
        check_eq_i(sp.pick(logits.data(), kVocab, sg, history, rng), winner, "Sampler greedy excludes +Inf");
        check(sp.nonfinite_stats().sanitized_rows == 1 && sp.nonfinite_stats().sanitized_values == inf_ids.size(),
              "Sampler greedy +Inf telemetry");
    }

    // Sampler::pick stochastic (top_k=20 and top_k=0): must NOT collapse to uniform 0..19!
    for (int tk : {20, 0}) {
        sp.reset_nonfinite_stats();
        Sampling s;
        s.temperature = 0.7f;
        s.top_k = tk;
        s.top_p = 0.95f;
        for (int d = 0; d < 200; ++d) {
            const int tok = sp.pick(logits.data(), kVocab, s, history, rng);
            check_eq_i(tok, winner, "Sampler stochastic excludes +Inf and picks finite winner");
        }
        check(sp.nonfinite_stats().sanitized_rows == 200, "Sampler stochastic +Inf sanitized_rows");
        check(sp.nonfinite_stats().sanitized_values == 200ull * inf_ids.size(),
              "Sampler stochastic +Inf catches all +Inf in first-k, 8-wide loop, and tail");
    }

    // verify_leviathan: drafting a +Inf token must reject 100% and replace with finite winner
    {
        sp.reset_nonfinite_stats();
        Sampling s;
        s.temperature = 0.7f;
        s.top_k = 20;
        for (int d = 0; d < 100; ++d) {
            int32_t out = -1;
            const bool acc = sp.verify_leviathan(logits.data(), kVocab, s, history, rng, 19, nullptr, nullptr, 0, out);
            check(!acc && out == winner, "verify_leviathan rejects +Inf draft and selects finite winner");
        }
        check(sp.nonfinite_stats().sanitized_rows == 100, "verify_leviathan +Inf telemetry");
    }

    // Grammar-constrained +Inf (sparse, partial-dense, full 32-bit, tail) + disallowed +Inf does NOT trigger telemetry
    {
        const int n_words = (kVocab + 31) >> 5;
        std::vector<int32_t> mask(static_cast<size_t>(n_words), 0);
        for (int id : inf_ids) set_bit(mask, id);
        for (int id = 288; id < 320; ++id) set_bit(mask, id);   // full word with winner=300
        for (int id = 32; id < 42; ++id) set_bit(mask, id);     // partial dense (>4 bits) containing inf id 40
        logits[295] = pinf;   // +Inf inside full 32-bit word

        const uint64_t expected_inf = inf_ids.size() + 1;

        sp.reset_nonfinite_stats();
        Sampling sg;
        sg.temperature = 0.f;
        check_eq_i(sp.pick(logits.data(), kVocab, sg, history, rng, mask.data()), winner,
                   "grammar greedy excludes +Inf");
        check(sp.nonfinite_stats().sanitized_rows == 1 && sp.nonfinite_stats().sanitized_values == expected_inf,
              "grammar greedy +Inf exact count");

        for (int tk : {20, 0}) {
            sp.reset_nonfinite_stats();
            Sampling s;
            s.temperature = 0.7f;
            s.top_k = tk;
            for (int d = 0; d < 50; ++d) {
                const int tok = sp.pick(logits.data(), kVocab, s, history, rng, mask.data());
                check_eq_i(tok, winner, "grammar stochastic excludes +Inf");
            }
            check(sp.nonfinite_stats().sanitized_rows == 50 &&
                      sp.nonfinite_stats().sanitized_values == 50ull * expected_inf,
                  "grammar stochastic +Inf exact count");
        }

        // Disallowed +Inf only (all allowed tokens finite) -> zero sanitized telemetry!
        std::vector<float> clean(kVocab, -2.0f);
        clean[winner] = 10.0f;
        clean[70] = pinf;   // bit 70 is NOT allowed in mask
        check(!bit_allowed(mask.data(), 70), "sanity: token 70 disallowed");
        sp.reset_nonfinite_stats();
        check_eq_i(sp.pick(clean.data(), kVocab, sg, history, rng, mask.data()), winner,
                   "grammar greedy ignores disallowed +Inf");
        Sampling ss;
        ss.temperature = 0.7f;
        ss.top_k = 20;
        check_eq_i(sp.pick(clean.data(), kVocab, ss, history, rng, mask.data()), winner,
                   "grammar stochastic ignores disallowed +Inf");
        check(sp.nonfinite_stats().sanitized_rows == 0 && sp.nonfinite_stats().sanitized_values == 0,
              "disallowed +Inf does not increment sanitized stats");
    }

    std::printf("[PASS] test_partial_pos_inf\n");
}

// 4. Legal -INFINITY preservation (logit_bias <= -100 banning top tokens OR every token).
void test_legal_neg_inf_preservation() {
    reset_nonfinite_logit_stats();
    constexpr int kVocab = 129;
    const std::vector<int32_t> history;
    Sampler sp;
    std::mt19937_64 rng(4242);

    // Partial legal ban via logit_bias <= -100: top token banned, runner-up wins, zero non-finite counts
    {
        std::vector<float> logits(kVocab, -5.0f);
        logits[10] = 25.0f;   // will be banned
        logits[77] = 18.0f;   // must win

        Sampling sg;
        sg.temperature = 0.f;
        sg.logit_bias = {{10, -100.f}};
        check_eq_i(sp.pick(logits.data(), kVocab, sg, history, rng), 77, "logit_bias -100 greedy skips banned token");

        for (int tk : {20, 0}) {
            Sampling s;
            s.temperature = 0.7f;
            s.top_k = tk;
            s.logit_bias = {{10, -100.f}};
            for (int d = 0; d < 100; ++d) {
                const int tok = sp.pick(logits.data(), kVocab, s, history, rng);
                check(tok != 10 && tok == 77, "logit_bias -100 stochastic excludes banned token");
            }
        }
    }

    // All-(-INFINITY) vocab (every token legitimately banned via logit_bias <= -100): MUST NOT throw!
    {
        std::vector<float> logits(kVocab, 1.0f);
        std::vector<float> all_ninf(kVocab, -std::numeric_limits<float>::infinity());
        check_eq_i(most_likely_guarded(all_ninf.data(), kVocab), 0, "all -INFINITY most_likely_guarded returns 0");

        Sampling base;
        for (int i = 0; i < kVocab; ++i) base.logit_bias.push_back({i, -100.f});

        Sampling sg = base;
        sg.temperature = 0.f;
        check_eq_i(sp.pick(logits.data(), kVocab, sg, history, rng), 0, "all logit_bias-banned greedy returns 0");

        for (int tk : {20, 0}) {
            Sampling s = base;
            s.temperature = 0.7f;
            s.top_k = tk;
            s.top_p = 0.9f;
            s.min_p = 0.05f;
            const int tok = sp.pick(logits.data(), kVocab, s, history, rng);
            check(tok >= 0 && tok < kVocab, "all logit_bias-banned stochastic falls back cleanly");
        }

        // verify_leviathan on all -INFINITY must not throw
        {
            Sampling s = base;
            s.temperature = 0.7f;
            s.top_k = 20;
            int32_t out = -1;
            (void) sp.verify_leviathan(logits.data(), kVocab, s, history, rng, 0, nullptr, nullptr, 0, out);
            check(out >= 0 && out < kVocab, "all logit_bias-banned verify_leviathan falls back cleanly");
        }

        // Grammar-constrained all -INFINITY: greedy returns first_allowed, stochastic returns allowed, NO throw
        const int n_words = (kVocab + 31) >> 5;
        std::vector<int32_t> mask(static_cast<size_t>(n_words), 0);
        set_bit(mask, 37);
        set_bit(mask, 73);
        set_bit(mask, 128);
        check_eq_i(sp.pick(logits.data(), kVocab, sg, history, rng, mask.data()), 37,
                   "grammar all-banned greedy returns first_allowed");
        for (int tk : {20, 0}) {
            Sampling s = base;
            s.temperature = 0.7f;
            s.top_k = tk;
            const int tok = sp.pick(logits.data(), kVocab, s, history, rng, mask.data());
            check(bit_allowed(mask.data(), tok), "grammar all-banned stochastic returns allowed token");
        }
    }

    const auto gs = nonfinite_logit_stats();
    const auto ls = sp.nonfinite_stats();
    check(gs.sanitized_rows == 0 && gs.sanitized_values == 0 && gs.collapse_aborts == 0,
          "legal -INFINITY never increments global nonfinite counters");
    check(ls.sanitized_rows == 0 && ls.sanitized_values == 0 && ls.collapse_aborts == 0,
          "legal -INFINITY never increments local nonfinite counters");
    std::printf("[PASS] test_legal_neg_inf_preservation\n");
}

// 5. Total collapse fail-fast (NonFiniteLogitsError + collapse_aborts telemetry).
void test_total_collapse_fail_fast() {
    reset_nonfinite_logit_stats();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    constexpr int kVocab = 259;
    const std::vector<int32_t> history;
    Sampler sp;
    std::mt19937_64 rng(999);

    auto run_all_paths = [&](const std::vector<float>& bad, const char* tag) {
        const std::string p(tag);
        expect_collapse([&] { (void) most_likely_guarded(bad.data(), kVocab); }, nullptr,
                        (p + ": most_likely_guarded").c_str());

        Sampling sg;
        sg.temperature = 0.f;
        expect_collapse([&] { (void) sp.pick(bad.data(), kVocab, sg, history, rng); }, &sp,
                        (p + ": Sampler greedy").c_str());

        for (int tk : {20, 0}) {
            Sampling s;
            s.temperature = 0.7f;
            s.top_k = tk;
            expect_collapse([&] { (void) sp.pick(bad.data(), kVocab, s, history, rng); }, &sp,
                            (p + ": Sampler stochastic tk=" + std::to_string(tk)).c_str());
        }

        Sampling sv;
        sv.temperature = 0.7f;
        sv.top_k = 20;
        expect_collapse([&] {
            int32_t out = -1;
            (void) sp.verify_leviathan(bad.data(), kVocab, sv, history, rng, 0, nullptr, nullptr, 0, out);
        }, &sp, (p + ": verify_leviathan").c_str());
    };

    // 5a. All NaN
    run_all_paths(std::vector<float>(kVocab, qnan), "all-NaN");

    // 5b. All +Inf
    run_all_paths(std::vector<float>(kVocab, pinf), "all-+Inf");

    // 5c. Mix of NaN + -Inf + +Inf (zero finite)
    {
        std::vector<float> mixed(kVocab);
        for (int i = 0; i < kVocab; ++i) {
            if (i % 3 == 0) mixed[static_cast<size_t>(i)] = qnan;
            else if (i % 3 == 1) mixed[static_cast<size_t>(i)] = ninf;
            else mixed[static_cast<size_t>(i)] = pinf;
        }
        run_all_paths(mixed, "mixed-NaN/-Inf/+Inf");
    }

    // 5d. Sneaky mix: first k tokens are legal -INFINITY, remaining k..n_vocab-1 are all NaN
    {
        constexpr int k = 20;
        std::vector<float> sneaky(kVocab, qnan);
        for (int i = 0; i < k; ++i) sneaky[static_cast<size_t>(i)] = ninf;
        Sampling s;
        s.temperature = 0.7f;
        s.top_k = k;
        expect_collapse([&] { (void) sp.pick(sneaky.data(), kVocab, s, history, rng); }, &sp,
                        "sneaky first-k -INF + rest NaN must fail fast");
    }

    // 5e. Grammar-constrained collapse: allowed tokens are all NaN / all +Inf / sneaky (-INF + NaN),
    //     even though all disallowed tokens are finite!
    {
        const int n_words = (kVocab + 31) >> 5;
        std::vector<int32_t> mask(static_cast<size_t>(n_words), 0);
        // Mix of sparse word, full 32-bit word, and tail bits -> >25 allowed tokens total
        set_bit(mask, 2);
        set_bit(mask, 15);
        for (int i = 64; i < 96; ++i) set_bit(mask, i);
        set_bit(mask, kVocab - 1);

        auto test_grammar_collapse = [&](auto fill_allowed, const char* tag) {
            std::vector<float> logits(kVocab, 5.0f);   // disallowed tokens finite!
            int ord = 0;
            for (int i = 0; i < kVocab; ++i) {
                if (bit_allowed(mask.data(), i)) logits[static_cast<size_t>(i)] = fill_allowed(ord++);
            }
            Sampling sg;
            sg.temperature = 0.f;
            expect_collapse([&] { (void) sp.pick(logits.data(), kVocab, sg, history, rng, mask.data()); }, &sp, tag);

            for (int tk : {20, 0}) {
                Sampling s;
                s.temperature = 0.7f;
                s.top_k = tk;
                expect_collapse([&] { (void) sp.pick(logits.data(), kVocab, s, history, rng, mask.data()); }, &sp, tag);
            }
            Sampling sv;
            sv.temperature = 0.7f;
            sv.top_k = 20;
            expect_collapse([&] {
                int32_t out = -1;
                (void) sp.verify_leviathan(logits.data(), kVocab, sv, history, rng, 2, nullptr, nullptr, 0, out,
                                           mask.data());
            }, &sp, tag);
        };

        test_grammar_collapse([&](int) { return qnan; }, "grammar all-allowed NaN");
        test_grammar_collapse([&](int) { return pinf; }, "grammar all-allowed +Inf");
        test_grammar_collapse([&](int ord) { return ord < 20 ? ninf : qnan; },
                              "grammar sneaky first-k allowed -INF + rest NaN");
    }

    std::printf("[PASS] test_total_collapse_fail_fast (collapse_aborts=%llu)\n",
                (unsigned long long) nonfinite_logit_stats().collapse_aborts);
}

// 6. Penalties + logit_bias interaction with NaN / +Inf / legal -INFINITY.
void test_penalties_and_logit_bias_with_nonfinite() {
    reset_nonfinite_logit_stats();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    constexpr int kVocab = 128;
    const std::vector<int32_t> history = {0, 1, 2, 3, 2, 3};
    Sampler sp;
    std::mt19937_64 rng(606);

    // 6a. Partial: history tokens have NaN, +Inf, and legal -INFINITY (via logit_bias = -100)
    {
        std::vector<float> logits(kVocab, -4.0f);
        logits[0] = qnan;
        logits[1] = pinf;
        logits[2] = 50.0f;   // banned to -INFINITY by logit_bias
        logits[3] = 10.0f;   // finite, penalized
        logits[40] = 20.0f;  // finite winner

        Sampling s;
        s.temperature = 0.7f;
        s.top_k = 20;
        s.penalty_last_n = 16;
        s.penalty_repeat = 1.2f;
        s.penalty_freq = 0.5f;
        s.penalty_present = 0.5f;
        s.logit_bias = {{2, -100.f}, {1, 2.0f}, {0, 1.0f}};

        for (int d = 0; d < 100; ++d) {
            const int tok = sp.pick(logits.data(), kVocab, s, history, rng);
            check(tok != 0 && tok != 1 && tok != 2 && tok == 40,
                  "penalties + logit_bias preserve exclusion of NaN, +Inf, and banned -INF");
        }
        check(sp.nonfinite_stats().sanitized_rows == 100 && sp.nonfinite_stats().sanitized_values == 200,
              "penalties + logit_bias count exact NaN/+Inf values without counting legal -INF");
    }

    // 6b. penalty_repeat == 0.0f must NOT corrupt legal -INFINITY into NaN (-INF * 0 = NaN if unguarded!)
    //     and must NOT divide positive finite logits by 0.0f to create +Inf!
    {
        reset_nonfinite_logit_stats();
        sp.reset_nonfinite_stats();
        std::vector<float> logits(kVocab, 1.0f);
        Sampling s;
        s.temperature = 0.f;
        s.penalty_last_n = 16;
        s.penalty_repeat = 0.f;
        s.penalty_freq = 0.5f;
        s.penalty_present = 0.5f;
        for (int i = 0; i < kVocab; ++i) s.logit_bias.push_back({i, -100.f});

        check_eq_i(sp.pick(logits.data(), kVocab, s, history, rng), 0,
                   "penalty_repeat=0 on all -INFINITY must not produce NaN or throw");
        check(sp.nonfinite_stats().collapse_aborts == 0 && nonfinite_logit_stats().collapse_aborts == 0,
              "penalty_repeat=0 on legal -INFINITY triggers zero collapse aborts");

        // Positive finite history logit with penalty_repeat == 0.0f (must still apply freq/present without div-by-0!)
        std::vector<float> pos_logits(kVocab, 1.0f);
        pos_logits[2] = 5.0f;   // in history twice -> 5.0 - (2*0.5 + 0.5) = 3.5
        pos_logits[7] = 4.0f;   // not in history -> 4.0 > 3.5 -> token 7 wins
        Sampling sp0;
        sp0.temperature = 0.f;
        sp0.penalty_last_n = 16;
        sp0.penalty_repeat = 0.f;
        sp0.penalty_freq = 0.5f;
        sp0.penalty_present = 0.5f;
        check_eq_i(sp.pick(pos_logits.data(), kVocab, sp0, history, rng), 7,
                   "penalty_repeat=0 on positive finite history logit does not divide by 0 and still applies freq/present");
        sp0.temperature = 0.7f;
        sp0.top_k = 20;
        const int tok = sp.pick(pos_logits.data(), kVocab, sp0, history, rng);
        check(tok >= 0 && tok < kVocab, "penalty_repeat=0 stochastic draw succeeds cleanly");
        check(sp.nonfinite_stats().sanitized_rows == 0 && sp.nonfinite_stats().collapse_aborts == 0 &&
                  nonfinite_logit_stats().sanitized_rows == 0 && nonfinite_logit_stats().collapse_aborts == 0,
              "penalty_repeat=0 on positive finite logit creates zero non-finite values");
    }

    // 6c. Total collapse with penalties active still throws NonFiniteLogitsError
    {
        std::vector<float> all_nan(kVocab, qnan);
        std::vector<float> all_inf(kVocab, pinf);
        Sampling s;
        s.temperature = 0.7f;
        s.top_k = 20;
        s.penalty_last_n = 16;
        s.penalty_repeat = 1.2f;
        s.penalty_freq = 0.5f;
        s.penalty_present = 0.5f;
        expect_collapse([&] { (void) sp.pick(all_nan.data(), kVocab, s, history, rng); }, &sp,
                        "all-NaN with penalties aborts");
        expect_collapse([&] { (void) sp.pick(all_inf.data(), kVocab, s, history, rng); }, &sp,
                        "all-+Inf with penalties aborts");
    }

    std::printf("[PASS] test_penalties_and_logit_bias_with_nonfinite\n");
}

// 7. Informational timing sanity check on 248,320-vocab finite logits.
void test_microbench_248k() {
    reset_nonfinite_logit_stats();
    constexpr int kVocab = 248320;
    constexpr int kIters = 100;
    const auto logits = make_finite_logits(kVocab, 248320ull);
    const std::vector<int32_t> history;
    Sampler sp;
    Sampling s;
    s.temperature = 0.7f;
    s.top_k = 20;
    s.top_p = 0.95f;
    std::mt19937_64 rng(123456);

    // Warmup
    volatile int sink = most_likely_guarded(logits.data(), kVocab);
    sink = sp.pick(logits.data(), kVocab, s, history, rng);

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) sink = most_likely_guarded(logits.data(), kVocab);
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) sink = sp.pick(logits.data(), kVocab, s, history, rng);
    const auto t2 = std::chrono::steady_clock::now();
    (void) sink;

    const double greedy_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kIters);
    const double sample_us =
        std::chrono::duration<double, std::micro>(t2 - t1).count() / static_cast<double>(kIters);

    const auto gs = nonfinite_logit_stats();
    check(gs.sanitized_rows == 0 && gs.sanitized_values == 0 && gs.collapse_aborts == 0,
          "248K finite microbench keeps nonfinite stats zero");
    std::printf("[PASS] test_microbench_248k (n_vocab=%d, iters=%d: most_likely_guarded=%.1f us/call, "
                "Sampler::pick(k=20,p=0.95,T=0.7)=%.1f us/call)\n",
                kVocab, kIters, greedy_us, sample_us);
}

}  // namespace

int main() {
    set_nonfinite_logit_warnings(false);
    test_finite_parity();
    test_partial_nan();
    test_partial_pos_inf();
    test_legal_neg_inf_preservation();
    test_total_collapse_fail_fast();
    test_penalties_and_logit_bias_with_nonfinite();
    test_microbench_248k();
    std::printf("%s\n", g_fail == 0 ? "sampler_guard_test: ALL PASSED" : "sampler_guard_test: FAILED");
    return g_fail == 0 ? 0 : 1;
}
