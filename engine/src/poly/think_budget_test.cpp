// src/poly/think_budget_test.cpp - Unit tests for per-request native thinking budget state machine.
#include "think_budget.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

bool near(float a, float b, float eps = 1e-5f) { return std::fabs(a - b) <= eps; }

}  // namespace

int main() {
    using namespace strata::poly;

    // 1. Disabled configurations: budget < 0 or empty end_ids must be strict no-ops with zero OOB.
    {
        ThinkBudgetConfig cfg;
        ThinkBudgetState st(cfg);
        int32_t tok = -1;
        float bias = 0.0f;
        check(!st.enabled(), "default config is disabled");
        check(!st.in_think && !st.injecting, "disabled state starts idle");
        check(!st.next_forced_token(tok), "disabled never forces tokens");
        check(!st.pending_soft_bias(tok, bias), "disabled never biases");
        check(!st.needs_host_sampling(), "disabled never forces host sampling");
        check(!st.restricts_speculation(8) && st.max_spec_window(8) == 8, "disabled does not cap speculation");
        for (int i = 0; i < 16; ++i) st.observe(100 + i);
        check(!st.in_think && !st.injecting && st.think_tokens == 0, "disabled observe is no-op");

        // Positive budget with empty end_ids is safely disabled.
        ThinkBudgetConfig empty_end;
        empty_end.budget = 0;
        empty_end.end_ids.clear();
        ThinkBudgetState st_empty(empty_end);
        check(!st_empty.enabled(), "empty end_ids disables even for budget=0");
        check(!st_empty.next_forced_token(tok), "empty end_ids never dereferences end_ids[0]");
        check(!st_empty.pending_soft_bias(tok, bias), "empty end_ids never emits soft bias");
        check(!st_empty.needs_host_sampling(), "empty end_ids does not force host sampling");
        check(st_empty.max_spec_window(15) == 15, "empty end_ids does not cap speculation");
        st_empty.observe(42);
        check(!st_empty.injecting && st_empty.think_tokens == 0, "empty end_ids observe stays idle");
    }

    // 2. Zero thinking budget (budget == 0): single-token and multi-token immediate in-place injection.
    {
        ThinkBudgetConfig cfg;
        cfg.budget = 0;
        cfg.end_ids = {151668};
        cfg.initially_open = true;
        ThinkBudgetState st(cfg);
        int32_t out = -1;
        float bias = 0.0f;
        check(st.enabled() && st.in_think && st.injecting && st.inject_idx == 0, "budget=0 enters injecting immediately");
        check(st.needs_host_sampling(), "budget=0 needs host sampling on step 0");
        check(st.restricts_speculation(2) && st.max_spec_window(8) == 1, "budget=0 clamps window to 1");
        check(!st.pending_soft_bias(out, bias), "injecting step has no soft bias");
        check(st.next_forced_token(out) && out == 151668, "budget=0 forces end_ids[0]");
        st.observe(out);
        check(!st.in_think && !st.injecting && st.done_think, "budget=0 exits thinking right after single end_id");
        check(!st.next_forced_token(out) && !st.needs_host_sampling(), "post-exit zero interference");
        check(!st.restricts_speculation(8) && st.max_spec_window(8) == 8, "post-exit restores full speculation");

        // Multi-token end_ids with budget == 0
        ThinkBudgetConfig cfg2;
        cfg2.budget = 0;
        cfg2.end_ids = {151668, 198, 271};
        ThinkBudgetState st2(cfg2);
        std::vector<int32_t> emitted;
        while (st2.next_forced_token(out)) {
            emitted.push_back(out);
            st2.observe(out);
        }
        check(emitted.size() == 3 && emitted[0] == 151668 && emitted[1] == 198 && emitted[2] == 271,
              "budget=0 injects full multi-token end_ids in exact order");
        check(!st2.in_think && !st2.injecting && st2.done_think, "budget=0 multi-token exits cleanly");
        check(st2.max_spec_window(15) == 15, "budget=0 multi-token restores speculation after exit");
    }

    // 3. Natural exit before soft/hard boundary (single-token and repeating-prefix KMP multi-token).
    {
        ThinkBudgetConfig cfg;
        cfg.budget = 20;
        cfg.end_ids = {151668};
        ThinkBudgetState st(cfg);
        int32_t tok = -1;
        float bias = 0.0f;
        for (int i = 0; i < 5; ++i) st.observe(10 + i);
        check(st.in_think && st.think_tokens == 5 && !st.needs_host_sampling(), "5 tokens before soft_start");
        st.observe(151668);
        check(!st.in_think && !st.injecting && st.done_think, "natural single-token exit clears in_think");
        for (int i = 0; i < 30; ++i) {
            check(!st.next_forced_token(tok) && !st.pending_soft_bias(tok, bias), "zero interference after natural exit");
            st.observe(200 + i);
        }

        // Repeating-prefix KMP test: end_ids = [10, 10, 20], stream = [9, 10, 10, 10, 20]
        ThinkBudgetConfig kmp_cfg;
        kmp_cfg.budget = 20;
        kmp_cfg.end_ids = {10, 10, 20};
        ThinkBudgetState kmp_st(kmp_cfg);
        kmp_st.observe(9);
        check(kmp_st.end_match == 0 && kmp_st.in_think, "kmp: non-match stays 0");
        kmp_st.observe(10);
        check(kmp_st.end_match == 1 && kmp_st.in_think, "kmp: first 10 -> match 1");
        kmp_st.observe(10);
        check(kmp_st.end_match == 2 && kmp_st.in_think, "kmp: second 10 -> match 2");
        kmp_st.observe(10);
        check(kmp_st.end_match == 2 && kmp_st.in_think, "kmp: third 10 falls back to prefix match 2 (not 1!)");
        kmp_st.observe(20);
        check(!kmp_st.in_think && kmp_st.done_think && kmp_st.end_match == 0,
              "kmp: trailing 20 completes [10,10,20] natural exit");
    }

    // 4. Soft linear ramp bias (85% default) & parameter clamping.
    {
        ThinkBudgetConfig cfg;
        cfg.budget = 20;
        cfg.end_ids = {151668};
        cfg.soft_ratio = 0.85f;
        cfg.soft_bias = 6.0f;
        ThinkBudgetState st(cfg);
        check(st.soft_start() == 17, "budget=20 soft_ratio=0.85 -> soft_start=17");

        int32_t tok = -1;
        float bias = 0.0f;
        for (int i = 0; i < 17; ++i) {
            check(!st.pending_soft_bias(tok, bias), "no soft bias before soft_start");
            check(!st.needs_host_sampling(), "GPU argmax allowed before soft_start");
            st.observe(500 + i);
        }
        // think_tokens == 17, 18, 19 -> bias = 2.0, 4.0, 6.0
        const float expected[3] = {2.0f, 4.0f, 6.0f};
        for (int k = 0; k < 3; ++k) {
            check(st.pending_soft_bias(tok, bias), "soft bias active in [soft_start, budget)");
            check(tok == 151668 && near(bias, expected[k]), "linear ramp matches exact formula");
            check(st.needs_host_sampling(), "soft bias forces host sampling");
            check(st.max_spec_window(8) == 1 && st.restricts_speculation(2), "soft zone clamps spec window to 1");
            check(!st.next_forced_token(tok), "no forced token yet in soft zone");
            st.observe(600 + k);
        }
        // Now think_tokens == 20 == budget -> hard injection
        check(!st.pending_soft_bias(tok, bias), "hard zone disables soft bias");
        check(st.next_forced_token(tok) && tok == 151668, "hard budget injects end_ids[0]");
        check(st.needs_host_sampling(), "hard injection forces host sampling");
        st.observe(tok);
        check(!st.in_think && !st.injecting && st.done_think, "exits after hard injection");

        // soft_ratio = 1.0 skips soft zone straight to hard injection.
        ThinkBudgetConfig hard_only;
        hard_only.budget = 4;
        hard_only.end_ids = {151668};
        hard_only.soft_ratio = 1.0f;
        hard_only.soft_bias = 6.0f;
        ThinkBudgetState st_ho(hard_only);
        check(st_ho.soft_start() == 4, "soft_ratio=1.0 -> soft_start == budget");
        for (int i = 0; i < 4; ++i) {
            check(!st_ho.pending_soft_bias(tok, bias) && !st_ho.needs_host_sampling(), "soft_ratio=1.0 skips soft zone");
            st_ho.observe(100 + i);
        }
        check(st_ho.next_forced_token(tok) && tok == 151668, "soft_ratio=1.0 reaches hard injection directly");

        // Out-of-range and NaN clamping.
        ThinkBudgetConfig clamp_cfg;
        clamp_cfg.budget = 10;
        clamp_cfg.end_ids = {7};
        clamp_cfg.soft_ratio = 2.5f;
        clamp_cfg.soft_bias = 999.0f;
        ThinkBudgetState st_hi(clamp_cfg);
        check(near(st_hi.soft_ratio, 1.0f) && near(st_hi.soft_bias, 100.0f), "clamps high soft_ratio/soft_bias");

        clamp_cfg.soft_ratio = -0.5f;
        clamp_cfg.soft_bias = -10.0f;
        ThinkBudgetState st_lo(clamp_cfg);
        check(near(st_lo.soft_ratio, 0.0f) && near(st_lo.soft_bias, 0.0f), "clamps negative soft_ratio/soft_bias");
        check(!st_lo.pending_soft_bias(tok, bias), "zero soft_bias produces no pending bias");

        clamp_cfg.soft_ratio = std::numeric_limits<float>::quiet_NaN();
        clamp_cfg.soft_bias = std::numeric_limits<float>::infinity();
        ThinkBudgetState st_nan(clamp_cfg);
        check(near(st_nan.soft_ratio, 0.85f) && near(st_nan.soft_bias, 6.0f), "non-finite soft params reset to defaults");
    }

    // 5. Hard injection for multi-token end_ids + partial prefix continuation (no duplicate prefix).
    {
        // Full multi-token injection when no prefix matched.
        ThinkBudgetConfig cfg;
        cfg.budget = 3;
        cfg.end_ids = {151668, 198};
        cfg.soft_ratio = 1.0f;
        ThinkBudgetState st(cfg);
        st.observe(1);
        st.observe(2);
        st.observe(3);
        int32_t out = -1;
        std::vector<int32_t> injected;
        while (st.next_forced_token(out)) {
            injected.push_back(out);
            st.observe(out);
        }
        check(injected.size() == 2 && injected[0] == 151668 && injected[1] == 198,
              "full multi-token hard injection emits all end_ids");

        // Partial prefix match at budget boundary: model emitted end_ids[0] on last budget token.
        ThinkBudgetState st_part(cfg);
        st_part.observe(1);
        st_part.observe(2);
        st_part.observe(151668);  // partial prefix match of length 1 at budget == 3
        check(st_part.injecting && st_part.inject_idx == 1, "partial prefix resumes from inject_idx=1");
        injected.clear();
        while (st_part.next_forced_token(out)) {
            injected.push_back(out);
            st_part.observe(out);
        }
        check(injected.size() == 1 && injected[0] == 198,
              "partial prefix injects only remaining suffix [198], never duplicating 151668");
        check(!st_part.in_think && !st_part.injecting && st_part.done_think, "partial prefix finishes cleanly");

        // KMP repeating-prefix partial match at budget boundary: end_ids = [10, 10, 20], stream = [10, 10, 10].
        ThinkBudgetConfig cfg_kmp;
        cfg_kmp.budget = 3;
        cfg_kmp.end_ids = {10, 10, 20};
        cfg_kmp.soft_ratio = 1.0f;
        ThinkBudgetState st_kmp(cfg_kmp);
        st_kmp.observe(10);
        st_kmp.observe(10);
        st_kmp.observe(10);
        check(st_kmp.injecting && st_kmp.inject_idx == 2, "kmp partial prefix resumes from inject_idx=2");
        injected.clear();
        while (st_kmp.next_forced_token(out)) {
            injected.push_back(out);
            st_kmp.observe(out);
        }
        check(injected.size() == 1 && injected[0] == 20, "kmp partial prefix injects only trailing [20]");
    }

    // 6. initially_open == false: strict reply-start prefix match (aligns with OutputParser & kMaybeThinking).
    {
        // Multi-token open_ids at start of reply -> enters thinking at token count 0.
        ThinkBudgetConfig cfg;
        cfg.budget = 3;
        cfg.open_ids = {5, 6, 7};
        cfg.end_ids = {99};
        cfg.initially_open = false;
        cfg.soft_ratio = 1.0f;
        ThinkBudgetState st(cfg);
        int32_t out = -1;
        check(!st.in_think && !st.injecting && !st.done_think, "initially_open=false starts outside thinking");
        st.observe(5);
        check(!st.in_think && !st.done_think && st.open_match == 1 && st.think_tokens == 0,
              "matched open_ids[0] stays waiting");
        st.observe(6);
        check(!st.in_think && !st.done_think && st.open_match == 2 && st.think_tokens == 0,
              "matched open_ids[0..1] stays waiting");
        st.observe(7);
        check(st.in_think && st.think_tokens == 0 && !st.injecting, "matched open_ids enters thinking at 0 tokens");
        st.observe(41);
        st.observe(42);
        st.observe(43);
        check(st.injecting && st.next_forced_token(out) && out == 99, "counts budget from 0 after open_ids match");
        st.observe(out);
        check(!st.in_think && st.done_think, "exits after hard injection");
        // Re-emitting open_ids later in content must NOT re-enter thinking.
        st.observe(5);
        st.observe(6);
        st.observe(7);
        check(!st.in_think && !st.injecting && st.done_think, "does not re-enter thinking after done_think");

        // Mismatch on token 0 immediately sets done_think = true: body <think> is never hijacked & speculation unlocks!
        ThinkBudgetConfig cfg0;
        cfg0.budget = 0;
        cfg0.open_ids = {151667};
        cfg0.end_ids = {151668};
        cfg0.initially_open = false;
        ThinkBudgetState st_direct(cfg0);
        check(!st_direct.in_think && !st_direct.injecting && !st_direct.needs_host_sampling(),
              "budget=0 initially_open=false waits cleanly on token 0");
        check(st_direct.max_spec_window(8) == 1 && st_direct.restricts_speculation(2),
              "budget=0 initially_open=false caps spec window to 1 only before token 0");
        st_direct.observe(123);  // model answers directly without <think>
        check(!st_direct.in_think && !st_direct.injecting && st_direct.done_think,
              "first non-open token permanently sets done_think=true");
        check(st_direct.max_spec_window(15) == 15 && !st_direct.restricts_speculation(15),
              "direct answer immediately restores full speculation after token 0");
        // Body later quotes <think>: MUST NOT hijack into thinking or inject </think>!
        st_direct.observe(151667);
        check(!st_direct.in_think && !st_direct.injecting && !st_direct.next_forced_token(out),
              "body occurrence of open_ids never hijacks direct answer");

        // Partial prefix mismatch on multi-token open_ids ([5, 6, 7] given [5, 99]) also abandons immediately.
        ThinkBudgetState st_partial_miss(cfg);
        st_partial_miss.observe(5);
        check(!st_partial_miss.done_think && st_partial_miss.open_match == 1, "prefix[0] matched");
        st_partial_miss.observe(99);
        check(!st_partial_miss.in_think && st_partial_miss.done_think && st_partial_miss.open_match == 0,
              "mismatch on open_ids[1] immediately sets done_think=true");
        st_partial_miss.observe(5);
        st_partial_miss.observe(6);
        st_partial_miss.observe(7);
        check(!st_partial_miss.in_think && !st_partial_miss.injecting,
              "later open_ids in body never re-opens after prefix mismatch");

        // initially_open == false with budget == 0 when reply DOES start with open_ids -> immediate close.
        ThinkBudgetState st_open0(cfg0);
        st_open0.observe(151667);  // reply opens <think> at token 0
        check(st_open0.in_think && st_open0.injecting && st_open0.next_forced_token(out) && out == 151668,
              "budget=0 initially_open=false immediately injects end_ids when reply starts with open_ids");
        st_open0.observe(out);
        check(!st_open0.in_think && !st_open0.injecting && st_open0.done_think,
              "budget=0 initially_open=false closes cleanly");
    }

    // 7. Speculation window clamping across all boundaries.
    {
        ThinkBudgetConfig cfg;
        cfg.budget = 20;
        cfg.end_ids = {151668};
        cfg.soft_ratio = 0.85f;  // soft_start = 17
        cfg.soft_bias = 6.0f;
        ThinkBudgetState st(cfg);

        // At think_tokens = 0, distance to soft_start(17) is 17 -> window 8 & 15 unrestricted, window 31 clamped to 17.
        check(st.max_spec_window(8) == 8 && !st.restricts_speculation(8), "far from soft_start: window 8 allowed");
        check(st.max_spec_window(15) == 15 && !st.restricts_speculation(15), "far from soft_start: window 15 allowed");
        check(st.max_spec_window(31) == 17 && st.restricts_speculation(31), "window 31 clamped to 17");

        for (int i = 0; i < 12; ++i) st.observe(100 + i);  // think_tokens = 12, remaining = 5
        check(st.max_spec_window(8) == 5 && st.restricts_speculation(8), "remaining=5 clamps window 8 -> 5");
        check(st.max_spec_window(4) == 4 && !st.restricts_speculation(4), "remaining=5 allows window 4");

        for (int i = 0; i < 4; ++i) st.observe(200 + i);  // think_tokens = 16, remaining = 1
        check(st.max_spec_window(8) == 1 && st.restricts_speculation(2), "1 token before soft_start -> window 1");
        check(!st.needs_host_sampling(), "still 1 token before soft_start -> GPU argmax still valid for this 1 token");

        st.observe(300);  // think_tokens = 17 == soft_start
        check(st.max_spec_window(8) == 1 && st.needs_host_sampling(), "at soft_start -> window 1 + host sampling");

        // Natural exit inside soft zone restores full speculation immediately.
        st.observe(151668);
        check(st.max_spec_window(63) == 63 && !st.restricts_speculation(63) && !st.needs_host_sampling(),
              "natural exit restores full burst speculation and GPU argmax");
    }

    // 8. Multi-slot concurrent isolation (parallel threads with heterogeneous budgets).
    {
        constexpr int kSlots = 4;
        ThinkBudgetState slots[kSlots];
        // Slot 0: disabled
        slots[0].reset(ThinkBudgetConfig{});
        // Slot 1: budget = 0, single end_id
        {
            ThinkBudgetConfig c;
            c.budget = 0;
            c.end_ids = {151668};
            slots[1].reset(c);
        }
        // Slot 2: budget = 10, soft 0.8 -> soft_start = 8, natural exit at token 9
        {
            ThinkBudgetConfig c;
            c.budget = 10;
            c.end_ids = {151668};
            c.soft_ratio = 0.8f;
            c.soft_bias = 4.0f;
            slots[2].reset(c);
        }
        // Slot 3: budget = 6, multi-token [151668, 198], hits hard budget with partial match
        {
            ThinkBudgetConfig c;
            c.budget = 6;
            c.end_ids = {151668, 198};
            c.soft_ratio = 0.85f;
            c.soft_bias = 6.0f;
            slots[3].reset(c);
        }

        bool slot_ok[kSlots] = {};
        std::vector<std::thread> threads;
        threads.reserve(kSlots);
        for (int s = 0; s < kSlots; ++s) {
            threads.emplace_back([&, s]() {
                ThinkBudgetState& st = slots[s];
                bool ok = true;
                int32_t tok = -1;
                float bias = 0.0f;
                if (s == 0) {
                    for (int step = 0; step < 20; ++step) {
                        ok = ok && !st.needs_host_sampling() && st.max_spec_window(8) == 8;
                        st.observe(1000 + step);
                    }
                } else if (s == 1) {
                    ok = ok && st.next_forced_token(tok) && tok == 151668;
                    st.observe(tok);
                    ok = ok && !st.in_think && !st.needs_host_sampling();
                    for (int step = 0; step < 10; ++step) st.observe(2000 + step);
                    ok = ok && !st.next_forced_token(tok);
                } else if (s == 2) {
                    for (int step = 0; step < 8; ++step) {
                        ok = ok && !st.pending_soft_bias(tok, bias);
                        st.observe(3000 + step);
                    }
                    ok = ok && st.pending_soft_bias(tok, bias) && tok == 151668 && near(bias, 2.0f);
                    st.observe(3008);
                    ok = ok && st.pending_soft_bias(tok, bias) && tok == 151668 && near(bias, 4.0f);
                    st.observe(151668);  // natural close on soft step 2
                    ok = ok && !st.in_think && !st.injecting && st.done_think;
                } else if (s == 3) {
                    for (int step = 0; step < 5; ++step) st.observe(4000 + step);
                    // soft_start = floor(6 * 0.85) = 5 -> soft bias active at think_tokens = 5
                    ok = ok && st.pending_soft_bias(tok, bias) && tok == 151668 && near(bias, 6.0f);
                    st.observe(151668);  // partial match at budget == 6
                    ok = ok && st.next_forced_token(tok) && tok == 198;
                    st.observe(tok);
                    ok = ok && !st.in_think && !st.injecting && st.done_think;
                }
                slot_ok[s] = ok;
            });
        }
        for (auto& th : threads) th.join();
        for (int s = 0; s < kSlots; ++s) {
            check(slot_ok[s], "concurrent multi-slot isolation passed");
        }
    }

    // 9. Wire parser tests for think_end_ids / think_open_ids (CSV + JSON array).
    {
        std::vector<int32_t> ids;
        check(parse_think_id_list("151668", ids) && ids.size() == 1 && ids[0] == 151668, "parse single CSV id");
        check(parse_think_id_list("151668,198", ids) && ids.size() == 2 && ids[0] == 151668 && ids[1] == 198,
              "parse multi CSV ids");
        check(parse_think_id_list("[151668]", ids) && ids.size() == 1 && ids[0] == 151668, "parse single JSON array");
        check(parse_think_id_list("[151668, 198]", ids) && ids.size() == 2 && ids[0] == 151668 && ids[1] == 198,
              "parse multi JSON array with spaces");
        check(parse_think_id_list("[]", ids) && ids.empty(), "parse empty JSON array");
        check(!parse_think_id_list("", ids), "reject empty string");
        check(!parse_think_id_list(nullptr, ids), "reject nullptr");
        check(!parse_think_id_list("-1", ids), "reject negative id");
        check(!parse_think_id_list("151668,", ids), "reject trailing comma CSV");
        check(!parse_think_id_list("[151668,]", ids), "reject trailing comma JSON");
        check(!parse_think_id_list("[151668", ids), "reject unclosed bracket");
        check(!parse_think_id_list("151668]", ids), "reject stray closing bracket");
        check(!parse_think_id_list("abc", ids), "reject non-numeric");
        check(!parse_think_id_list("9999999999999", ids), "reject int32 overflow");
    }

    // 10. Separate inject_ids (safe newline-wrapped close) vs natural end_ids (bare </think>).
    {
        ThinkBudgetConfig cfg;
        cfg.budget = 4;
        cfg.end_ids = {151668};
        cfg.inject_ids = {271, 151668, 198};  // "\n\n</think>\n"
        cfg.soft_ratio = 0.75f;               // soft_start = 3
        cfg.soft_bias = 6.0f;

        // 10a: Natural bare </think> exits without triggering inject_ids.
        ThinkBudgetState st_nat(cfg);
        int32_t tok = -1;
        float bias = 0.0f;
        st_nat.observe(1);
        st_nat.observe(2);
        st_nat.observe(3);
        check(st_nat.pending_soft_bias(tok, bias) && tok == 151668 && near(bias, 6.0f),
              "soft bias targets bare end_ids[0] even when inject_ids is wrapped");
        st_nat.observe(151668);
        check(!st_nat.in_think && !st_nat.injecting && st_nat.done_think,
              "natural bare end_ids exits cleanly");

        // 10b: Reaching hard budget injects full inject_ids sequence [271, 151668, 198].
        ThinkBudgetState st_hard(cfg);
        for (int i = 0; i < 4; ++i) st_hard.observe(10 + i);
        std::vector<int32_t> injected;
        while (st_hard.next_forced_token(tok)) {
            injected.push_back(tok);
            st_hard.observe(tok);
        }
        check(injected.size() == 3 && injected[0] == 271 && injected[1] == 151668 && injected[2] == 198,
              "hard budget injects full wrapped inject_ids");
        check(!st_hard.in_think && !st_hard.injecting && st_hard.done_think, "inject_ids finishes cleanly");
    }

    // 11. Continuation-leg resume (initial_think_tokens, initial_end_match, initial_open_match).
    {
        // 11a: Resume mid-soft-zone with partial multi-token end_ids match preserves exact soft bias & KMP state.
        ThinkBudgetConfig leg;
        leg.budget = 20;
        leg.end_ids = {10, 20};
        leg.soft_ratio = 0.85f;  // soft_start = 17
        leg.soft_bias = 6.0f;
        leg.initial_think_tokens = 18;
        leg.initial_end_match = 1;
        ThinkBudgetState st(leg);
        int32_t tok = -1;
        float bias = 0.0f;
        check(st.in_think && !st.injecting && st.think_tokens == 18 && st.end_match == 1,
              "continuation resumes inside thinking with exact elapsed and end_match");
        check(st.pending_soft_bias(tok, bias) && tok == 20 && near(bias, 4.0f),
              "continuation preserves exact soft ramp bias (no soft_start drift) and targets end_ids[1]");
        check(st.max_spec_window(8) == 1 && st.needs_host_sampling(),
              "continuation inside soft zone stays in host-sampling single-token mode");
        // Emitting 20 completes [10, 20] immediately!
        st.observe(20);
        check(!st.in_think && st.done_think, "continuation completes partial end_ids match on first token");

        // 11b: Resume mid-open_ids prefix preserves open_match.
        ThinkBudgetConfig open_leg;
        open_leg.budget = 5;
        open_leg.open_ids = {5, 6, 7};
        open_leg.end_ids = {99};
        open_leg.initially_open = false;
        open_leg.initial_open_match = 2;
        ThinkBudgetState st_o(open_leg);
        check(!st_o.in_think && !st_o.done_think && st_o.open_match == 2,
              "continuation preserves partial open_ids match");
        st_o.observe(7);
        check(st_o.in_think && st_o.think_tokens == 0, "continuation finishes open_ids and starts counting at 0");
    }

    // 12. INT_MAX budget overflow safety (verified under UBSan).
    {
        ThinkBudgetConfig big;
        big.budget = INT_MAX;
        big.end_ids = {151668};
        big.soft_ratio = 1.0f;
        big.soft_bias = 6.0f;
        ThinkBudgetState st_big(big);
        check(st_big.soft_start() == INT_MAX, "INT_MAX with soft_ratio=1.0 produces INT_MAX without float->int UB");
        check(st_big.max_spec_window(15) == 15 && !st_big.needs_host_sampling(),
              "INT_MAX budget behaves cleanly on speculation/host-sampling");

        big.soft_ratio = 0.85f;
        ThinkBudgetState st_big85(big);
        const int ss85 = st_big85.soft_start();
        check(ss85 > 1800000000 && ss85 < INT_MAX, "INT_MAX with soft_ratio=0.85 stays finite and in range");
    }

    std::printf("%s\n", g_fail == 0 ? "think_budget_test: all passed" : "think_budget_test: FAILED");
    return g_fail == 0 ? 0 : 1;
}
