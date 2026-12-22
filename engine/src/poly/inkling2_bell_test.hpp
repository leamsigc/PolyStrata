// 13a-c. Run the same nonzero, looped IQ3_S/IQ4_NL model on CUDA and Metal.
// Count host work completed for real multi-row requests, not capture-time calls.
#pragma once

#include "engine.hpp"
#include "regression_fixture.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>

namespace strata::poly {

struct InklingBellTestAccess {
    static void* launched(const Engine& e) {
        for (const auto& item : e.step_passes_) {
            auto it = e.step_used_.find(item.second);
            if (it != e.step_used_.end() && it->second == e.step_no_) return item.second;
        }
        return nullptr;
    }
    static bool solo_bell(const Engine& e) { return e.bell_on(1); }
    static int64_t solo_replays(const Engine& e) { return e.pass_hits_; }
    static uint64_t pool_clock(const Engine& e) { return e.pool_now_; }
    static bool used_pool(const Engine& e, uint64_t before) {
        return e.pool_ && std::any_of(e.pool_tick_.begin(), e.pool_tick_.end(),
                                      [&](uint64_t t) { return t > before && t <= e.pool_now_; });
    }
    // pool_fill() can fit every cold expert in 16 MiB for this fixture.
    // Evict its idle entries after prefill so decode must repopulate it.
    static void cold_start(Engine& e) {
        if (!e.pool_) throw std::runtime_error("cold pool was not allocated");
        for (size_t v = 0; v < e.pool_who_.size(); ++v) {
            const int64_t x = e.pool_who_[v];
            if (x < 0 || e.pool_pin_[v] || e.pool_state_[v].load() != 0) continue;
            e.pool_of_[(size_t) x] = -1;
            e.pool_who_[v] = -1;
            e.pool_tick_[v] = 0;
            e.pool_ref_[v] = 0;
            if (e.pool_prot_[v]) {
                --e.pool_sizes_[e.pool_size_of_[(size_t) x / e.n_expert_]].nprot;
                e.pool_prot_[v] = 0;
            }
        }
    }
    static int occupied(const Engine& e) {
        return (int) std::count_if(e.pool_who_.begin(), e.pool_who_.end(), [](int64_t x) { return x >= 0; });
    }
    static void check_nopool(const Engine& e) {
        // Zero multi-row serves alone cannot rule out step() copying GPU picks to the host.
        if (e.bell_on(1) || e.picks_like_alone())
            throw std::runtime_error("nopool still uses the solo doorbell for routing");
        if (!e.step_passes_.empty())
            throw std::runtime_error("nopool recorded a whole step with uncached experts");
    }
    static void check_prompt(const Engine& e) {
        // Exercise the generic capacity guard even though Inkling opts in only
        // for step(). In particular, a 128-job mailbox cannot make d_ larger.
        if (e.bell_on(7) || e.bell_on(11))
            throw std::runtime_error("multi-row bell escaped into Inkling prefill");
#if !defined(STRATA_GPU_METAL)
        if (e.card_rows() != 32 || !e.Engine::bell_on(7) || e.Engine::bell_on(11))
            throw std::runtime_error("expected 28 picks to fit and 44 picks to require the host router copy");
#endif
    }
    // The 11-token prompt used to reach the host with both pinned buffers
    // untouched. Make a missing copy deterministic, even on fresh allocations.
    static void check_router_copy(Engine& e, const std::vector<int32_t>& prompt) {
        const int n = (int) prompt.size();
        if (n > e.buf_rows_) throw std::runtime_error("prompt exceeds router scratch");
        e.sync_st("before router copy check");
        const auto nan = std::numeric_limits<float>::quiet_NaN();
        std::fill_n(e.h_rl_, n * e.n_expert_, nan);
        std::fill_n(e.h_x_, n * e.n_embd_, nan);
        e.eval(prompt.data(), n, false);
        e.sync_st("after router copy check");
        const auto finite = [](float v) { return std::isfinite(v); };
        if (!std::all_of(e.h_rl_, e.h_rl_ + n * e.n_expert_, finite) ||
            !std::all_of(e.h_x_, e.h_x_ + n * e.n_embd_, finite))
            throw std::runtime_error("prefill did not refresh every host router row");
        std::printf("  prefill rows=%d refreshed scores=%d inputs=%d\n", n, n * e.n_expert_, n * e.n_embd_);
    }
};

namespace test::inkling_bell {

using Access = InklingBellTestAccess;
using Trace = std::array<std::vector<float>, 3>;
constexpr int vocab = 64, steps = 6;
constexpr double tolerance = 1e-5;

inline void require(bool ok, const char* error) {
    if (!ok) throw std::runtime_error(error);
}

inline Trace run(const std::string& path, KvFmt kv, int cached, int rank, bool greedy, const std::vector<int>& seq,
                 const char* bell, const char* multi, bool graphs, int pool, bool expect_bell) {
    const std::vector<int32_t> prompt[] = {{3, 7, 11, 15, 19, 23, 27},
                                           {2, 5, 9, 14, 18, 21, 25, 29, 33, 37, 41}, {10, 8, 1, 31, 21}};
    const int32_t feed[][steps] = {{4, 12, 20, 28, 36, 44}, {6, 13, 22, 31, 39, 47}, {21, 28, 33, 15, 29, 41}};
    ScopedEnv be("STRATA_POLY_BELL", bell), enable("STRATA_POLY_INKLING_BELL_MULTI", multi);
    Options o;
    o.model = path;
    o.max_context = cached == 8 ? 128 : 256;
    o.prompt_batch = 64;
    o.kv_grow = false;
    o.graphs = graphs;
    o.freeze_experts = true;
    o.cpu_share = 0;
    o.threads = 4;
    o.batch = seq.size() == 1 ? 0 : (int) seq.size();
    o.defer_rank = rank;
    o.ram_experts_mib = pool;
    o.pool_uncached = pool > 0;  // bypass the mmap keep set even when the tiny model fits
    o.kv_format = kv;
    auto e = Engine::open(o);
    require(e->stage_cached_experts(0) == cached && e->total_experts() == 24 && e->n_vocab() == vocab,
            "expected partial VRAM and the nonzero Inkling 2 fixture");
    if (expect_bell && !greedy && pool < 0) Access::check_prompt(*e);
    auto order = seq;
    std::sort(order.begin(), order.end());  // identical prefill order, permute only the step rows
    for (int q : order) {
        e->bind(o.batch ? q : 0);
        e->reset();
        const auto& v = prompt[q - 1];
        if (expect_bell && !greedy && pool < 0 && q == 2) Access::check_router_copy(*e, v);
        else e->eval(v.data(), (int) v.size(), false);
    }
    if (pool > 0) Access::cold_start(*e);
    const auto initial = Access::occupied(*e);
    Trace out;
    const Stats before = e->stats();
    const auto solo_before = Access::solo_replays(*e);
    int32_t tokens[3]{};
    int hits = 0, pool_steps = 0, replays = 0;
    std::set<void*> passes;
    const auto start = std::chrono::steady_clock::now();
    for (int s = 0; s < steps; ++s) {
        const auto serves = e->stats().multi_bell_serves;
        const auto old_cpu = e->stats().cpu_experts;
        const auto tick = Access::pool_clock(*e);
        if (!greedy || s == 0)
            for (size_t i = 0; i < seq.size(); ++i) tokens[i] = feed[seq[i] - 1][s];
        if (o.batch) e->step(seq.data(), tokens, o.batch);
        else e->eval(tokens, 1, true);
        if (auto* pass = Access::launched(*e)) {
            if (!passes.insert(pass).second) ++replays;
        }
        // The three distinct layers need at least 12 different resident
        // experts for an all-hit token. This fixture has at most 10.
        require(e->stats().cpu_experts > old_cpu, "no misses served for decode token");
        if (e->stats().multi_bell_serves > serves) ++hits;
        if (pool > 0 && Access::used_pool(*e, tick)) ++pool_steps;
        for (size_t i = 0; i < seq.size(); ++i) {
            const auto* p = o.batch ? e->logits_of((int) i) : e->logits();
            double peak = 0;
            for (int k = 0; k < vocab; ++k) {
                require(std::isfinite(p[k]), "non-finite Inkling logit");
                peak = std::max(peak, std::fabs(double(p[k])));
            }
            require(peak > 1e-4, "empty Inkling logits");
            auto& v = out[seq[i] - 1];
            v.insert(v.end(), p, p + vocab);
            tokens[i] = most_likely(p, vocab);
        }
    }
    const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
    const Stats st = e->stats();
    const auto cpu = st.cpu_experts - before.cpu_experts, gpu = st.gpu_experts - before.gpu_experts;
    const auto deferred = st.deferred_experts - before.deferred_experts;
    const auto def_serves = st.multi_bell_deferred - before.multi_bell_deferred;
    const auto solo = Access::solo_replays(*e) - solo_before;
    const int fills = Access::occupied(*e) - initial;
    const char* generic_env = std::getenv("STRATA_POLY_BELL_MULTI");
    std::printf("Inkling2 cache=%d/24 kv=%d rank=%d %s order=", cached, (int) kv, rank, greedy ? "greedy" : "forced");
    for (int q : seq) std::printf("%d", q);
    std::printf(" bell=%s multi=%s generic=%s graphs=%d pool=%d MiB pool_steps=%d fills=%d hit_steps=%d serves=%lld def_serves=%lld "
                "cpu=%lld gpu=%lld deferred=%lld step_graphs=%zu replays=%d solo_replays=%lld ms=%.2f\n",
                bell, multi ? multi : "unset", generic_env ? generic_env : "unset", graphs, pool, pool_steps, fills, hits,
                (long long) (st.multi_bell_serves - before.multi_bell_serves), (long long) def_serves,
                (long long) cpu, (long long) gpu, (long long) deferred, passes.size(), replays, (long long) solo,
                elapsed.count());
    std::fflush(stdout);
    require(cpu > 0 && gpu > 0, "expected both CPU and GPU expert work during decode");
    require(hits == (expect_bell ? steps : 0), "wrong number of steps serving multi-row doorbells");
    require((rank >= 0) == (deferred > 0), "unexpected deferred CPU work");
    require((rank >= 0 && expect_bell) == (def_serves > 0), "wrong deferred doorbell path");
    if (expect_bell && graphs) require(replays > 0, "no whole-step graph replay");
    if (pool > 0 && std::strcmp(bell, "nopool") == 0) Access::check_nopool(*e);
    if (!o.batch && rank < 0 && bell[0] == '1') require(Access::solo_bell(*e), "solo doorbell disabled");
#if defined(STRATA_GPU_METAL)
    if (!o.batch && graphs && rank < 0 && bell[0] == '1')
        require(solo > 0, "no solo doorbell graph replay");
#endif
    if (pool > 0) require(pool_steps == steps && fills > 0, "decode did not refill and use the bounded cold pool");
    return out;
}

inline void compare(const Trace& ref, const Trace& actual, const char* name) {
    for (size_t q = 0; q < actual.size(); ++q) {
        const auto& v = actual[q];
        if (v.empty()) continue;
        require(v.size() == steps * vocab && ref[q].size() == v.size(), "incomplete slot trace");
        double diff = 0;
        int mismatch = 0;
        std::printf("  vs=%s slot=%d tokens=", name, int(q + 1));
        for (int s = 0; s < steps; ++s) {
            const int i = s * vocab;
            const int token = most_likely(&v[i], vocab);
            std::printf("%s%d", s ? "," : "", token);
            mismatch += token != most_likely(&ref[q][i], vocab);
            for (int k = 0; k < vocab; ++k)
                diff = std::max(diff, std::fabs(double(ref[q][i + k]) - v[i + k]));
        }
        std::printf(" max_abs=%.9g mismatches=%d\n", diff, mismatch);
        require(diff <= tolerance && !mismatch, "Inkling slot differs from reference");
    }
}

// A path is expected to run only where that backend implements it. An
// unavailable path on any other configuration is a failure, never a skip.
inline void check(const std::string& path, KvFmt kv, int cached, int rank) {
    const auto cap = std::to_string(cached);
    ScopedEnv cache("STRATA_GPU_EXPERTS", cap.c_str()), cold("STRATA_COLD_POOL", "1"),
              generic("STRATA_POLY_BELL_MULTI", "1");
#if defined(STRATA_GPU_METAL)
    ScopedEnv force("STRATA_METAL_BELL_FORCE", "1"), metal("STRATA_METAL_BELL", "1");
    const bool enabled = rank < 0;  // Inkling needs the previous pass's convolution when deferring
#else
    const bool enabled = true;
#endif
#ifdef _WIN32
    // Windows keeps mmap pages when all the tiny experts fit the budget.
    const int pool = 1;
#else
    const int pool = 16;
#endif
    const int primary_pool = cached == 8 ? pool : -1;
    for (bool greedy : {false, true}) {
        const auto decode = [&](std::vector<int> seq, const char* bell, const char* multi, bool graphs,
                                int mib, bool hit) {
            return run(path, kv, cached, rank, greedy, seq, bell, multi, graphs, mib, hit);
        };
        Trace solo;
        for (int q : {1, 2, 3}) {
            solo[q - 1] = decode({q}, "0", nullptr, false, -1, false)[q - 1];
            compare(solo, decode({q}, "1", "1", true, -1, false), "solo-host");
        }
        // 13c slot 2 also exercises solo decode without the Inkling multi-row opt-in.
        if (cached == 8) compare(solo, decode({2}, "1", nullptr, true, -1, false), "default-solo-host");
        // BELL=0 must still win when the model-specific switch is explicitly set.
        const auto host = decode({1, 2, 3}, "0", "1", false, -1, false);
        compare(solo, host, "solo");
        const auto two = decode({1, 2}, "0", "1", false, primary_pool, false);
        compare(solo, two, "solo");
        if (cached == 10) {
            compare(solo, decode({1, 2}, "1", nullptr, true, -1, false), "default-fallback");
            ScopedEnv off("STRATA_POLY_BELL_MULTI", "0");
            compare(solo, decode({1, 2}, "1", "1", true, -1, false), "multi-off");
        }
        const auto forward = decode({1, 2}, "1", "1", true, primary_pool, enabled);
        compare(solo, forward, "solo");
        compare(two, forward, "host");
        const auto reverse = decode({2, 1}, "1", "1", true, primary_pool, enabled);
        compare(forward, reverse, "order-12");
        compare(solo, reverse, "solo");
        compare(two, decode({1, 2}, "1", "1", false, primary_pool, enabled), "host-no-graphs");
        if (primary_pool < 0) {
            const auto pooled = decode({1, 2}, "1", "1", true, pool, enabled);
            compare(two, pooled, "host-pool");
            compare(pooled, decode({2, 1}, "1", "1", true, pool, enabled), "pool-order-12");
        }
        const auto three = decode({1, 2, 3}, "1", "1", true, pool, enabled);
        compare(solo, three, "solo");
        compare(host, three, "host");
        if (cached == 8) {
            compare(two, decode({1, 2}, "nopool", "1", true, pool, false), "nopool");
            compare(two, decode({1, 2}, "nopool", "1", true, -1, enabled), "nopool-without-pool");
        }
    }
}

}  // namespace test::inkling_bell
}  // namespace strata::poly
