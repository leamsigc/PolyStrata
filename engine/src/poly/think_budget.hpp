// src/poly/think_budget.hpp - Per-request soft/hard thinking budget state machine for strata-poly.
//
// Pure host-side state machine with zero shared mutable state so each single-stream or --batch slot
// runs independently. Disabled by default (budget < 0 or empty end_ids) with zero overhead on the
// default path.
#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::poly {

struct ThinkBudgetConfig {
    int budget = -1;                  // < 0: disabled; 0: zero thinking; > 0: max thinking tokens
    std::vector<int32_t> end_ids;     // token sequence closing thinking naturally; empty disables the mechanism
    std::vector<int32_t> inject_ids;  // optional forced-injection sequence on hard budget (empty => use end_ids)
    std::vector<int32_t> open_ids;    // optional reply-start opening sequence when initially_open == false
    bool initially_open = true;
    float soft_ratio = 0.85f;         // clamped to [0.0f, 1.0f]
    float soft_bias = 6.0f;           // clamped to [0.0f, 100.0f]
    // Continuation-leg initial progress (default 0 on leg 0; preserves exact soft ramp & KMP/prefix progress).
    int initial_think_tokens = 0;
    int initial_end_match = 0;
    int initial_open_match = 0;

    bool enabled() const noexcept { return budget >= 0 && !end_ids.empty(); }
};

/// Parse a comma-separated list (`151668` or `151668,198`) or JSON integer array (`[151668,198]` / `[]`)
/// of non-negative int32 token IDs. Rejects malformed syntax, negative values, trailing commas, and overflow.
inline bool parse_think_id_list(const char* raw, std::vector<int32_t>& out) {
    out.clear();
    if (!raw || *raw == '\0') return false;
    const char* s = raw;
    while (*s == ' ') ++s;
    const bool bracketed = (*s == '[');
    if (bracketed) {
        ++s;
        while (*s == ' ') ++s;
        if (*s == ']') {
            ++s;
            while (*s == ' ') ++s;
            return *s == '\0';
        }
    }
    if (*s == '\0') return false;
    for (;;) {
        if (!std::isdigit(static_cast<unsigned char>(*s))) {
            out.clear();
            return false;
        }
        errno = 0;
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (errno == ERANGE || end == s || v < 0 || v > INT32_MAX) {
            out.clear();
            return false;
        }
        out.push_back(static_cast<int32_t>(v));
        s = end;
        while (*s == ' ') ++s;
        if (*s == ',') {
            ++s;
            while (*s == ' ') ++s;
            if (*s == '\0' || (bracketed && *s == ']')) {
                out.clear();
                return false;
            }
            continue;
        }
        if (bracketed) {
            if (*s != ']') {
                out.clear();
                return false;
            }
            ++s;
            while (*s == ' ') ++s;
        }
        if (*s != '\0') {
            out.clear();
            return false;
        }
        return !out.empty();
    }
}

/// Independent per-request / per-slot soft + hard thinking budget state machine.
///
/// Lifecycle per generated token:
///   1. Before picking the next token:
///      - Check `next_forced_token(tok)`: if true, skip sampling and emit `tok` in-place.
///      - Else check `pending_soft_bias(tok_id, bias)`: if true, temporarily add `bias` to `tok_id`
///        on the host sampler (never mutating the request's base `Sampling::logit_bias`).
///   2. Before launching a decode/speculative step:
///      - Disable GPU argmax (`card_picks` / `on_card`) whenever `needs_host_sampling()` is true.
///      - Clamp speculative verify window to `max_spec_window(requested)` so drafts never cross the
///        soft-bias or hard-budget boundary in one pass.
///   3. After each token is committed/emitted (sampled, forced, or verified):
///      - Call `observe(tok)` in exact emission order (alongside `grammar->accept(tok)`).
///
/// Opening semantics (`initially_open == false`):
///   Aligns with `OutputParser` and `PolyGrammarState::Phase::kMaybeThinking`: `open_ids` is matched
///   strictly as a prefix at the start of the reply. The first mismatching token sets `done_think = true`
///   permanently, so occurrences of `<think>` inside body text/JSON are never hijacked and full
///   speculative decoding resumes immediately.
struct ThinkBudgetState {
    int budget = -1;
    std::vector<int32_t> end_ids;
    std::vector<int32_t> inject_ids;
    std::vector<int32_t> open_ids;
    bool initially_open = true;
    float soft_ratio = 0.85f;
    float soft_bias = 6.0f;

    bool in_think = false;
    int think_tokens = 0;
    size_t inject_idx = 0;
    bool injecting = false;
    size_t open_match = 0;
    size_t end_match = 0;
    bool done_think = false;

    ThinkBudgetState() = default;
    explicit ThinkBudgetState(const ThinkBudgetConfig& cfg) { reset(cfg); }

    void reset(const ThinkBudgetConfig& cfg) {
        budget = cfg.budget;
        end_ids = cfg.end_ids;
        inject_ids = cfg.inject_ids;
        open_ids = cfg.open_ids;
        initially_open = cfg.initially_open;
        soft_ratio = std::isfinite(cfg.soft_ratio) ? std::clamp(cfg.soft_ratio, 0.0f, 1.0f) : 0.85f;
        soft_bias = std::isfinite(cfg.soft_bias) ? std::clamp(cfg.soft_bias, 0.0f, 100.0f) : 6.0f;

        end_lps_ = build_lps(end_ids);

        in_think = false;
        think_tokens = 0;
        inject_idx = 0;
        injecting = false;
        open_match = 0;
        end_match = 0;
        done_think = false;

        if (!enabled()) return;
        const int init_elapsed = std::max(0, cfg.initial_think_tokens);
        const size_t init_end_m =
            end_ids.size() > 1 ? std::min(static_cast<size_t>(std::max(0, cfg.initial_end_match)), end_ids.size() - 1)
                               : 0;
        const size_t init_open_m = static_cast<size_t>(std::max(0, cfg.initial_open_match));

        if (initially_open) {
            in_think = true;
            think_tokens = init_elapsed;
            end_match = init_end_m;
            if (think_tokens >= budget) {
                enter_injecting();
            }
        } else if (open_ids.empty()) {
            done_think = true;
        } else if (init_open_m >= open_ids.size()) {
            in_think = true;
            think_tokens = init_elapsed;
            end_match = init_end_m;
            if (think_tokens >= budget) {
                enter_injecting();
            }
        } else {
            open_match = init_open_m;
        }
    }

    bool enabled() const noexcept { return budget >= 0 && !end_ids.empty(); }

    const std::vector<int32_t>& active_inject_ids() const noexcept {
        return inject_ids.empty() ? end_ids : inject_ids;
    }

    int soft_start() const noexcept {
        if (budget <= 0) return 0;
        const double prod = std::floor(static_cast<double>(budget) * static_cast<double>(soft_ratio));
        const double clamped = std::clamp(prod, 0.0, static_cast<double>(budget));
        return static_cast<int>(clamped);
    }

    bool next_forced_token(int32_t& out) const noexcept {
        if (!enabled() || !in_think || !injecting) return false;
        const auto& inj = active_inject_ids();
        if (inject_idx >= inj.size()) return false;
        out = inj[inject_idx];
        return true;
    }

    bool pending_soft_bias(int32_t& tok_id, float& bias) const noexcept {
        if (!enabled() || !in_think || injecting || budget <= 0 || soft_bias <= 0.0f) return false;
        const int ss = soft_start();
        if (ss >= budget || think_tokens < ss || think_tokens >= budget) return false;
        const double frac =
            static_cast<double>(static_cast<int64_t>(think_tokens) - static_cast<int64_t>(ss) + 1) /
            static_cast<double>(static_cast<int64_t>(budget) - static_cast<int64_t>(ss));
        const size_t idx = end_match < end_ids.size() ? end_match : 0;
        tok_id = end_ids[idx];
        bias = static_cast<float>(static_cast<double>(soft_bias) * frac);
        return bias > 0.0f;
    }

    /// True when the next token cannot use GPU greedy argmax (`card_picks` / `on_card`).
    bool needs_host_sampling() const noexcept {
        int32_t tok = -1;
        float bias = 0.0f;
        return next_forced_token(tok) || pending_soft_bias(tok, bias);
    }

    /// Maximum safe verify window size (including the anchor token `w[0]`) that cannot cross the
    /// soft-bias start or hard-budget injection boundary within this round.
    int max_spec_window(int requested) const noexcept {
        if (requested <= 1 || !enabled() || done_think) return requested;
        const int ss = soft_start();
        const int boundary = (budget > 0 && soft_bias > 0.0f && ss < budget) ? ss : budget;
        if (in_think) {
            if (injecting || think_tokens >= boundary) return 1;
            const int64_t rem = static_cast<int64_t>(boundary) - static_cast<int64_t>(think_tokens);
            return static_cast<int>(std::min<int64_t>(requested, std::max<int64_t>(1, rem)));
        }
        if (open_ids.empty()) return requested;
        const int64_t open_rem = static_cast<int64_t>(open_ids.size() - open_match);
        const int64_t safe_rem = open_rem + static_cast<int64_t>(std::max(0, boundary));
        return static_cast<int>(std::min<int64_t>(requested, std::max<int64_t>(1, safe_rem)));
    }

    /// True when speculation of `window_size` tokens (including anchor) must be curtailed.
    bool restricts_speculation(int window_size = 2) const noexcept {
        return window_size > 1 && max_spec_window(window_size) < window_size;
    }

    void observe(int32_t tok) noexcept {
        if (!enabled() || done_think) return;
        if (injecting) {
            ++inject_idx;
            if (inject_idx >= active_inject_ids().size()) {
                injecting = false;
                in_think = false;
                done_think = true;
                end_match = 0;
            }
            return;
        }
        if (!in_think) {
            if (!initially_open && !open_ids.empty()) {
                if (open_match < open_ids.size() && tok == open_ids[open_match]) {
                    ++open_match;
                    if (open_match == open_ids.size()) {
                        in_think = true;
                        think_tokens = 0;
                        open_match = 0;
                        end_match = 0;
                        if (budget == 0) {
                            enter_injecting();
                        }
                    }
                } else {
                    // Reply did not begin with open_ids: permanently abandon waiting.
                    open_match = 0;
                    done_think = true;
                }
            }
            return;
        }
        end_match = kmp_advance(end_ids, end_lps_, end_match, tok);
        if (end_match == end_ids.size()) {
            in_think = false;
            done_think = true;
            injecting = false;
            end_match = 0;
            return;
        }
        if (think_tokens < INT_MAX) ++think_tokens;
        if (think_tokens >= budget) {
            enter_injecting();
        }
    }

private:
    std::vector<size_t> end_lps_;

    void enter_injecting() noexcept {
        const auto& inj = active_inject_ids();
        injecting = true;
        if (inject_ids.empty()) {
            inject_idx = end_match;
        } else if (end_match > 0 && end_match <= inject_ids.size() &&
                   std::equal(end_ids.begin(), end_ids.begin() + static_cast<std::ptrdiff_t>(end_match),
                              inject_ids.begin())) {
            inject_idx = end_match;
        } else {
            inject_idx = 0;
        }
        if (inject_idx >= inj.size()) {
            injecting = false;
            in_think = false;
            done_think = true;
            end_match = 0;
        }
    }

    static std::vector<size_t> build_lps(const std::vector<int32_t>& pat) {
        std::vector<size_t> lps(pat.size(), 0);
        size_t len = 0;
        for (size_t i = 1; i < pat.size(); ++i) {
            while (len > 0 && pat[i] != pat[len]) len = lps[len - 1];
            if (pat[i] == pat[len]) ++len;
            lps[i] = len;
        }
        return lps;
    }

    static size_t kmp_advance(const std::vector<int32_t>& pat, const std::vector<size_t>& lps,
                              size_t matched, int32_t tok) noexcept {
        if (pat.empty()) return 0;
        if (matched >= pat.size()) matched = pat.size() - 1;
        while (matched > 0 && tok != pat[matched]) matched = lps[matched - 1];
        if (tok == pat[matched]) ++matched;
        return matched;
    }
};

}  // namespace strata::poly
