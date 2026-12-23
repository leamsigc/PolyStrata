// metal/poly_tests/qwen4_batch_mtp_chain_test.cpp - Unit and real tiny Qwen4 Metal engine tests
// for opt-in native chained multi-way MTP (STRATA_METAL_BATCH_MTP_K=2|3, STRATA_METAL_BATCH_MTP_MIN_PROB)
// over draft_many_chain() + step_multi() + keep_step_multi().
#include "engine.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <vector>

extern char** environ;

namespace strata::poly {

struct BatchMtpChainTestAccess {
    static int64_t draft_pos(const Engine& e) { return e.draft_pos_; }
    static int64_t ahead_pos(const Engine& e) { return e.ahead_pos_; }
    static int step_h_rows(const Engine& e) { return e.step_h_rows_; }
    static const float* step_chain_h(const Engine& e) { return e.step_chain_h_; }
    static bool step_multi_pending(const Engine& e) {
        return !e.step_seqs_.empty() || !e.step_tok_.empty() || e.step_multi_ro_verify_ || e.step_multi_has_mtp_;
    }
};

}  // namespace strata::poly

namespace {

using strata::poly::BatchMtpChainTestAccess;
using strata::poly::BatchMtpMode;
using strata::poly::Engine;
using strata::poly::Options;
using strata::poly::most_likely;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

void set_env_val(const char* name, const char* val) {
    if (val) setenv(name, val, 1);
    else unsetenv(name);
}

void test_env_and_pruning_unit() {
    // STRATA_METAL_BATCH_MTP_K parsing: 0/1/2/3, clamping, invalid rollback to 1.
    require(Engine::parse_metal_batch_mtp_k_env(nullptr) == 1, "k env: nullptr -> 1");
    require(Engine::parse_metal_batch_mtp_k_env("") == 1, "k env: empty -> 1");
    require(Engine::parse_metal_batch_mtp_k_env("   ") == 1, "k env: spaces -> 1");
    require(Engine::parse_metal_batch_mtp_k_env("0") == 1, "k env: 0 -> 1");
    require(Engine::parse_metal_batch_mtp_k_env("-2") == 1, "k env: -2 -> 1");
    require(Engine::parse_metal_batch_mtp_k_env("1") == 1, "k env: 1 -> 1");
    require(Engine::parse_metal_batch_mtp_k_env("2") == 2, "k env: 2 -> 2");
    require(Engine::parse_metal_batch_mtp_k_env("3") == 3, "k env: 3 -> 3");
    require(Engine::parse_metal_batch_mtp_k_env(" 3 ") == 3, "k env: trimmed 3 -> 3");
    require(Engine::parse_metal_batch_mtp_k_env("4") == 3, "k env: 4 clamped -> 3");
    require(Engine::parse_metal_batch_mtp_k_env("99") == 3, "k env: 99 clamped -> 3");
    require(Engine::parse_metal_batch_mtp_k_env("abc") == 1, "k env: invalid string -> 1");
    require(Engine::parse_metal_batch_mtp_k_env("2x") == 1, "k env: trailing garbage -> 1");

    // STRATA_METAL_BATCH_MTP_MIN_PROB parsing: [0.0, 1.0], default 0.35, invalid rollback to 0.35.
    auto eqf = [](float a, float b) { return std::fabs(a - b) < 1e-6f; };
    require(eqf(Engine::parse_metal_batch_mtp_min_prob_env(nullptr), 0.35f), "min_prob: nullptr -> 0.35");
    require(eqf(Engine::parse_metal_batch_mtp_min_prob_env(""), 0.35f), "min_prob: empty -> 0.35");
    require(eqf(Engine::parse_metal_batch_mtp_min_prob_env("0"), 0.0f), "min_prob: 0 -> 0.0");
    require(eqf(Engine::parse_metal_batch_mtp_min_prob_env("0.0"), 0.0f), "min_prob: 0.0 -> 0.0");
    require(eqf(Engine::parse_metal_batch_mtp_min_prob_env("0.35"), 0.35f), "min_prob: 0.35 -> 0.35");
    require(eqf(Engine::parse_metal_batch_mtp_min_prob_env(" 0.6 "), 0.6f), "min_prob: trimmed 0.6 -> 0.6");
    require(eqf(Engine::parse_metal_batch_mtp_min_prob_env("1.0"), 1.0f), "min_prob: 1.0 -> 1.0");
    require(eqf(Engine::parse_metal_batch_mtp_min_prob_env("1.5"), 1.0f), "min_prob: 1.5 clamped -> 1.0");
    require(eqf(Engine::parse_metal_batch_mtp_min_prob_env("-0.2"), 0.0f), "min_prob: -0.2 clamped -> 0.0");
    require(eqf(Engine::parse_metal_batch_mtp_min_prob_env("nan"), 0.35f), "min_prob: nan -> 0.35");
    require(eqf(Engine::parse_metal_batch_mtp_min_prob_env("inf"), 0.35f), "min_prob: inf -> 0.35");
    require(eqf(Engine::parse_metal_batch_mtp_min_prob_env("abc"), 0.35f), "min_prob: invalid -> 0.35");
    require(eqf(Engine::parse_metal_batch_mtp_min_prob_env("0.4x"), 0.35f), "min_prob: trailing -> 0.35");

    // Cumulative probability pruning logic.
    {
        const float p_low0[3] = {0.20f, 0.99f, 0.99f};
        require(Engine::prune_batch_mtp_chain_probs(p_low0, 3, 0.35f) == 1,
                "prune: hop 0 always kept even below threshold, stops before hop 1");
        require(Engine::prune_batch_mtp_chain_probs(p_low0, 3, 0.0f) == 3,
                "prune: min_prob == 0 disables pruning");
    }
    {
        const float p_cut2[3] = {0.80f, 0.50f, 0.80f};  // cum: 0.80, 0.40, 0.32
        require(Engine::prune_batch_mtp_chain_probs(p_cut2, 3, 0.35f) == 2,
                "prune: hop 1 (0.40 >= 0.35) kept, hop 2 (0.32 < 0.35) pruned");
    }
    {
        const float p_all3[3] = {0.80f, 0.50f, 0.90f};  // cum: 0.80, 0.40, 0.36
        require(Engine::prune_batch_mtp_chain_probs(p_all3, 3, 0.35f) == 3,
                "prune: all 3 hops >= 0.35 kept");
    }
    {
        const float p_eq[3] = {0.35f, 1.0f, 1.0f};
        require(Engine::prune_batch_mtp_chain_probs(p_eq, 3, 0.35f) == 3,
                "prune: inclusive >= boundary kept");
    }
    {
        const float p_nan[3] = {std::numeric_limits<float>::quiet_NaN(), 0.9f, 0.9f};
        require(Engine::prune_batch_mtp_chain_probs(p_nan, 3, 0.35f) == 1,
                "prune: NaN prob treated as 0.0, hop 0 kept, hops >= 1 stopped");
    }
    std::puts("PASS env_and_pruning_unit");
}

float max_f32_diff(const uint8_t* a, const uint8_t* b, size_t nbytes) {
    float mx = 0.0f;
    const size_t nf = nbytes / sizeof(float);
    for (size_t i = 0; i < nf; ++i) {
        float fa = 0.f, fb = 0.f;
        std::memcpy(&fa, a + i * sizeof(float), sizeof(float));
        std::memcpy(&fb, b + i * sizeof(float), sizeof(float));
        if (!std::isfinite(fa) || !std::isfinite(fb)) return INFINITY;
        mx = std::max(mx, std::fabs(fa - fb));
    }
    return mx;
}

int32_t eval_prompt(Engine& eng, const std::vector<int32_t>& prompt) {
    eng.reset();
    eng.eval(prompt.data(), static_cast<int>(prompt.size()), true);
    return static_cast<int32_t>(most_likely(eng.logits(), eng.n_vocab()));
}

std::vector<int32_t> run_solo_ar(Engine& eng, const std::vector<int32_t>& prompt, int n_gen,
                                 std::vector<uint8_t>* out_state = nullptr) {
    eng.bind(0);
    std::vector<int32_t> out;
    out.reserve((size_t) n_gen);
    int32_t t = eval_prompt(eng, prompt);
    for (int i = 0; i < n_gen; ++i) {
        out.push_back(t);
        eng.eval(&t, 1, true);
        t = static_cast<int32_t>(most_likely(eng.logits(), eng.n_vocab()));
    }
    if (out_state) {
        out_state->resize(eng.state_bytes());
        if (!out_state->empty()) eng.save_state(out_state->data());
    }
    return out;
}

Options make_qwen4_opts(const std::string& model_path, int batch, bool graphs) {
    Options opt;
    opt.model = model_path;
    opt.max_context = 128;
    opt.prompt_batch = 32;
    opt.window = 4;
    opt.threads = 2;
    opt.draft = true;
    opt.batch = batch;
    opt.batch_mtp = true;
    opt.batch_mtp_mode = BatchMtpMode::kOn;
    opt.graphs = graphs;
    opt.metal_optimize = true;
    return opt;
}

void test_batch_parity_k1_vs_k2_k3(const std::string& model_path, int n_seqs, bool graphs) {
    const int n_gen = 12;
    std::vector<std::vector<int32_t>> prompts((size_t) n_seqs);
    for (int s = 0; s < n_seqs; ++s) {
        prompts[(size_t) s] = {static_cast<int32_t>(3 + s * 11), static_cast<int32_t>(17 + s * 7),
                               static_cast<int32_t>(41 + s * 5), static_cast<int32_t>(73 + s * 3),
                               static_cast<int32_t>(101 + s * 2), static_cast<int32_t>(13 + s * 13)};
    }

    // 1) Default k=1 baseline: verify zero extra chained allocations and compute solo AR reference.
    set_env_val("STRATA_METAL_BATCH_MTP_K", "1");
    set_env_val("STRATA_METAL_BATCH_MTP_MIN_PROB", "0");
    auto eng1 = Engine::open(make_qwen4_opts(model_path, n_seqs, graphs));
    require(eng1->steps_guesses(), "k=1: expected steps_guesses()");
    require(eng1->batch_mtp_chain_k() == 1, "k=1: expected batch_mtp_chain_k() == 1");
    require(BatchMtpChainTestAccess::step_h_rows(*eng1) == 2 * (n_seqs + 1),
            "k=1: expected default step_h_rows_ unchanged");
    require(BatchMtpChainTestAccess::step_chain_h(*eng1) == nullptr,
            "k=1: expected zero step_chain_h_ allocation on default path");

    std::vector<std::vector<int32_t>> want((size_t) n_seqs);
    for (int s = 0; s < n_seqs; ++s) want[(size_t) s] = run_solo_ar(*eng1, prompts[(size_t) s], n_gen);

    // Run k=1 legacy draft_many + step + keep_step and verify parity against solo AR.
    {
        std::vector<int> seqs((size_t) n_seqs);
        std::vector<int32_t> next((size_t) n_seqs);
        std::vector<std::vector<int32_t>> got((size_t) n_seqs);
        for (int s = 0; s < n_seqs; ++s) {
            seqs[(size_t) s] = s + 1;
            eng1->bind(s + 1);
            next[(size_t) s] = eval_prompt(*eng1, prompts[(size_t) s]);
        }
        eng1->bind(0);
        while (true) {
            std::vector<int> live;
            std::vector<int32_t> feed;
            for (int s = 0; s < n_seqs; ++s) {
                if ((int) got[(size_t) s].size() < n_gen) {
                    live.push_back(s + 1);
                    feed.push_back(next[(size_t) s]);
                }
            }
            if (live.empty()) break;
            std::vector<int32_t> guesses(live.size(), -1);
            eng1->draft_many(live.data(), feed.data(), (int) live.size(), guesses.data());
            eng1->step_picks();
            eng1->step(live.data(), feed.data(), (int) live.size(), guesses.data());
            std::vector<int> kept(live.size(), 1);
            for (size_t i = 0, row = 0; i < live.size(); ++i) {
                const size_t s = (size_t) live[i] - 1;
                got[s].push_back(feed[i]);
                int32_t t = eng1->picked((int) row);
                if (guesses[i] >= 0 && t == guesses[i] && (int) got[s].size() < n_gen) {
                    got[s].push_back(t);
                    kept[i] = 2;
                    t = eng1->picked((int) row + 1);
                }
                next[s] = t;
                row += guesses[i] >= 0 ? 2 : 1;
            }
            eng1->keep_step(kept.data());
        }
        for (int s = 0; s < n_seqs; ++s) {
            require(got[(size_t) s] == want[(size_t) s], "k=1 legacy batch_mtp diverged from solo AR");
        }
    }
    eng1.reset();

    // 2) Chained k=2 and k=3 over draft_many_chain + step_multi + keep_step_multi.
    for (int chain_k : {2, 3}) {
        const std::string ks = std::to_string(chain_k);
        set_env_val("STRATA_METAL_BATCH_MTP_K", ks.c_str());
        set_env_val("STRATA_METAL_BATCH_MTP_MIN_PROB", "0");
        auto eng = Engine::open(make_qwen4_opts(model_path, n_seqs, graphs));
        require(eng->steps_multi_mtp(), "k=" + ks + ": expected steps_multi_mtp()");
        require(eng->batch_mtp_chain_k() == chain_k, "k=" + ks + ": unexpected batch_mtp_chain_k()");
        require(BatchMtpChainTestAccess::step_chain_h(*eng) != nullptr,
                "k=" + ks + ": expected step_chain_h_ allocated");

        std::vector<int32_t> next((size_t) n_seqs);
        std::vector<std::vector<int32_t>> got((size_t) n_seqs);
        for (int s = 0; s < n_seqs; ++s) {
            eng->bind(s + 1);
            next[(size_t) s] = eval_prompt(*eng, prompts[(size_t) s]);
        }
        eng->bind(0);

        constexpr int kStride = 3;
        while (true) {
            std::vector<int> live;
            std::vector<int32_t> feed;
            for (int s = 0; s < n_seqs; ++s) {
                if ((int) got[(size_t) s].size() < n_gen) {
                    live.push_back(s + 1);
                    feed.push_back(next[(size_t) s]);
                }
            }
            if (live.empty()) break;
            std::vector<int32_t> drafts(live.size() * (size_t) kStride, 0);
            std::vector<int> n_drafts(live.size(), 0);
            eng->draft_many_chain(live.data(), feed.data(), (int) live.size(), chain_k,
                                  drafts.data(), n_drafts.data(), kStride, 0.0f);
            for (size_t i = 0; i < live.size(); ++i) {
                require(n_drafts[i] == chain_k, "k=" + ks + ": expected full chain depth with min_prob=0");
            }
            eng->step_picks();
            eng->step_multi(live.data(), feed.data(), (int) live.size(), drafts.data(), n_drafts.data(), kStride);
            std::vector<int> kept(live.size(), 1);
            for (size_t i = 0, row = 0; i < live.size(); ++i) {
                const size_t s = (size_t) live[i] - 1;
                const int nd = n_drafts[i];
                const int32_t* dr = drafts.data() + i * (size_t) kStride;
                got[s].push_back(feed[i]);
                int kept_n = 1;
                int32_t t = eng->picked((int) row);
                for (int d = 0; d < nd; ++d) {
                    if (t != dr[d] || (int) got[s].size() >= n_gen) break;
                    got[s].push_back(t);
                    ++kept_n;
                    t = eng->picked((int) row + 1 + d);
                }
                next[s] = t;
                kept[i] = kept_n;
                row += (size_t) (1 + nd);
            }
            eng->keep_step_multi(kept.data());
            for (int seq : live) {
                eng->bind(seq);
                require(BatchMtpChainTestAccess::draft_pos(*eng) == eng->pos(),
                        "k=" + ks + ": draft_pos_ != pos_ after keep_step_multi");
                require(BatchMtpChainTestAccess::ahead_pos(*eng) == -1,
                        "k=" + ks + ": ahead_pos_ not cleared after keep_step_multi");
            }
            eng->bind(0);
        }
        for (int s = 0; s < n_seqs; ++s) {
            require(got[(size_t) s] == want[(size_t) s],
                    "k=" + ks + " n_seqs=" + std::to_string(n_seqs) + " graphs=" + std::to_string(graphs) +
                        ": diverged from solo AR");
        }
        std::printf("PASS batch_parity n_seqs=%d graphs=%d k=%d\n", n_seqs, graphs ? 1 : 0, chain_k);
    }
}

void test_heterogeneous_accept_and_state_parity(const std::string& model_path) {
    set_env_val("STRATA_METAL_BATCH_MTP_K", "3");
    set_env_val("STRATA_METAL_BATCH_MTP_MIN_PROB", "0");
    auto eng = Engine::open(make_qwen4_opts(model_path, 2, /*graphs=*/true));
    const int nv = eng->n_vocab();

    const std::vector<int32_t> p1 = {5, 19, 37, 61, 83, 107};
    const std::vector<int32_t> p2 = {11, 29, 53, 79, 97, 131};

    // Build solo AR ground-truth trajectories + final snapshots at exact target lengths:
    // Seq 1: round1 keeps 1 + round2 keeps 2 + 6 single/multi tokens = 9 total tokens fed after prompt.
    // Seq 2: round1 keeps 3 + round2 keeps 3 + 6 single/multi tokens = 12 total tokens fed after prompt.
    std::vector<uint8_t> ref_state1, ref_state2;
    const std::vector<int32_t> ar1 = run_solo_ar(*eng, p1, 9, &ref_state1);
    const std::vector<int32_t> ar2 = run_solo_ar(*eng, p2, 12, &ref_state2);

    // Initialize seq 1 and seq 2 on the same engine.
    eng->bind(1);
    const int32_t s1_t0 = eval_prompt(*eng, p1);
    require(s1_t0 == ar1[0], "hetero: seq 1 t0 mismatch");
    eng->bind(2);
    const int32_t s2_t0 = eval_prompt(*eng, p2);
    require(s2_t0 == ar2[0], "hetero: seq 2 t0 mismatch");
    eng->bind(0);

    const int seqs[2] = {1, 2};
    constexpr int kStride = 3;

    // Live MIN_PROB pruning check before Round 1:
    // min_prob=0.0 drafts full depth 3; min_prob=0.9999 prunes hops >= 1 while keeping identical hop-0 drafts.
    {
        const int32_t anc[2] = {ar1[0], ar2[0]};
        int32_t d_full[6] = {}, d_pruned[6] = {};
        int n_full[2] = {}, n_pruned[2] = {};
        eng->draft_many_chain(seqs, anc, 2, 3, d_full, n_full, kStride, 0.0f);
        require(n_full[0] == 3 && n_full[1] == 3, "live prune: expected full depth 3 at min_prob=0");
        eng->draft_many_chain(seqs, anc, 2, 3, d_pruned, n_pruned, kStride, 0.9999f);
        require(n_pruned[0] == 1 && n_pruned[1] == 1, "live prune: expected pruned depth 1 at min_prob=0.9999");
        require(d_pruned[0] == d_full[0] && d_pruned[kStride] == d_full[kStride],
                "live prune: hop-0 draft must stay identical under pruning");
    }

    // Round 1: prime ahead_pos_ + approx blk.40 KV via draft_many_chain, then force heterogeneous accept:
    //   seq 1: mismatch at hop 0 -> kept[0] = 1
    //   seq 2: exact match at both hops -> kept[1] = 3
    {
        const int32_t feed[2] = {ar1[0], ar2[0]};
        int32_t dummy_d[6] = {};
        int dummy_n[2] = {};
        eng->draft_many_chain(seqs, feed, 2, 2, dummy_d, dummy_n, kStride, 0.0f);

        const int32_t wrong1 = (ar1[1] + 1) % nv;
        const int32_t wrong2 = (ar1[2] + 2) % nv;
        const int32_t forced_drafts[6] = {
            wrong1, wrong2, 0,
            ar2[1], ar2[2], 0,
        };
        const int n_drafts[2] = {2, 2};
        eng->step_picks();
        eng->step_multi(seqs, feed, 2, forced_drafts, n_drafts, kStride);
        require(eng->picked(0) == ar1[1], "hetero r1: seq 1 row 0 pick mismatch");
        require(eng->picked(3) == ar2[1] && eng->picked(4) == ar2[2] && eng->picked(5) == ar2[3],
                "hetero r1: seq 2 rows 0..2 pick mismatch");
        const int kept[2] = {1, 3};
        eng->keep_step_multi(kept);
        eng->bind(1);
        require(eng->pos() == (int64_t) p1.size() + 1 && BatchMtpChainTestAccess::draft_pos(*eng) == eng->pos(),
                "hetero r1: seq 1 pos/draft_pos mismatch");
        eng->bind(2);
        require(eng->pos() == (int64_t) p2.size() + 3 && BatchMtpChainTestAccess::draft_pos(*eng) == eng->pos(),
                "hetero r1: seq 2 pos/draft_pos mismatch");
        eng->bind(0);
    }

    // Round 2: prime again via draft_many_chain, then force partial accept on seq 1 vs full accept on seq 2:
    //   seq 1: match hop 0, mismatch hop 1 -> kept[0] = 2 (verifies j=1 true blk.40 KV overwrite + j=2 truncate!)
    //   seq 2: match both hops -> kept[1] = 3 (verifies j=1,2 true blk.40 KV overwrite!)
    {
        const int32_t feed[2] = {ar1[1], ar2[3]};
        int32_t dummy_d[6] = {};
        int dummy_n[2] = {};
        eng->draft_many_chain(seqs, feed, 2, 2, dummy_d, dummy_n, kStride, 0.0f);

        const int32_t wrong_hop1 = (ar1[3] + 3) % nv;
        const int32_t forced_drafts[6] = {
            ar1[2], wrong_hop1, 0,
            ar2[4], ar2[5], 0,
        };
        const int n_drafts[2] = {2, 2};
        eng->step_picks();
        eng->step_multi(seqs, feed, 2, forced_drafts, n_drafts, kStride);
        require(eng->picked(0) == ar1[2] && eng->picked(1) == ar1[3],
                "hetero r2: seq 1 rows 0..1 pick mismatch");
        require(eng->picked(3) == ar2[4] && eng->picked(4) == ar2[5] && eng->picked(5) == ar2[6],
                "hetero r2: seq 2 rows 0..2 pick mismatch");
        const int kept[2] = {2, 3};
        eng->keep_step_multi(kept);
        eng->bind(1);
        require(eng->pos() == (int64_t) p1.size() + 3 && BatchMtpChainTestAccess::draft_pos(*eng) == eng->pos(),
                "hetero r2: seq 1 pos/draft_pos mismatch");
        eng->bind(2);
        require(eng->pos() == (int64_t) p2.size() + 6 && BatchMtpChainTestAccess::draft_pos(*eng) == eng->pos(),
                "hetero r2: seq 2 pos/draft_pos mismatch");
        eng->bind(0);
    }

    // Round 3: advance 6 more tokens on both seqs via chained step_multi (matching exact ar1[3..8] and ar2[6..11]).
    size_t idx1 = 3, idx2 = 6;
    while (idx1 < ar1.size() || idx2 < ar2.size()) {
        std::vector<int> live;
        std::vector<int32_t> feed;
        std::vector<size_t*> curs;
        std::vector<const std::vector<int32_t>*> refs;
        if (idx1 < ar1.size()) {
            live.push_back(1);
            feed.push_back(ar1[idx1]);
            curs.push_back(&idx1);
            refs.push_back(&ar1);
        }
        if (idx2 < ar2.size()) {
            live.push_back(2);
            feed.push_back(ar2[idx2]);
            curs.push_back(&idx2);
            refs.push_back(&ar2);
        }
        std::vector<int32_t> drafts(live.size() * (size_t) kStride, 0);
        std::vector<int> n_drafts(live.size(), 0);
        eng->draft_many_chain(live.data(), feed.data(), (int) live.size(), 3,
                              drafts.data(), n_drafts.data(), kStride, 0.0f);
        for (size_t i = 0; i < live.size(); ++i) {
            const int rem = (int) (refs[i]->size() - *curs[i] - 1);
            n_drafts[i] = std::min(n_drafts[i], std::max(0, rem));
        }
        eng->step_picks();
        eng->step_multi(live.data(), feed.data(), (int) live.size(), drafts.data(), n_drafts.data(), kStride);
        std::vector<int> kept(live.size(), 1);
        for (size_t i = 0, row = 0; i < live.size(); ++i) {
            const int nd = n_drafts[i];
            const int32_t* dr = drafts.data() + i * (size_t) kStride;
            const std::vector<int32_t>& ar = *refs[i];
            size_t& idx = *curs[i];
            int k = 1;
            int32_t t = eng->picked((int) row);
            if (idx + 1 < ar.size()) require(t == ar[idx + 1], "hetero r3: next token diverged from solo AR");
            for (int d = 0; d < nd; ++d) {
                if (t != dr[d]) break;
                ++k;
                t = eng->picked((int) row + 1 + d);
                if (idx + (size_t) k < ar.size()) {
                    require(t == ar[idx + (size_t) k], "hetero r3: accepted draft follow-up diverged from solo AR");
                }
            }
            kept[i] = k;
            idx += (size_t) k;
            row += (size_t) (1 + nd);
        }
        eng->keep_step_multi(kept.data());
    }

    // Compare full recurrent+hn state, subsequent probe logits/picks, AND next MTP draft token vs solo AR!
    auto check_seq = [&](int seq, const std::vector<uint8_t>& ref_state, const std::string& label) {
        eng->bind(seq);
        require(BatchMtpChainTestAccess::draft_pos(*eng) == eng->pos(), label + ": draft_pos_ != pos_");
        std::vector<uint8_t> got_state(eng->state_bytes());
        if (!got_state.empty()) eng->save_state(got_state.data());
        require(got_state.size() == ref_state.size(), label + ": state size mismatch");
        const float state_diff = max_f32_diff(ref_state.data(), got_state.data(), ref_state.size());
        // Multi-row Apple10 mma256 vs single-row SIMT AR accumulates up to ~2e-3 across 12 steps.
        require(std::isfinite(state_diff) && state_diff <= 5e-3f,
                label + ": state diff too large: " + std::to_string(state_diff));
        std::printf("PASS %s state_diff=%.6g\n", label.c_str(), state_diff);
    };
    check_seq(1, ref_state1, "hetero_seq1_state");
    check_seq(2, ref_state2, "hetero_seq2_state");

    // Verify subsequent greedy probes AND next MTP draft token match solo AR identically!
    auto check_probes = [&](int seq, const std::vector<int32_t>& prompt, const std::vector<int32_t>& body,
                            const std::string& label) {
        eng->bind(seq);
        const int32_t fixed_probes[3] = {13, 47, 89};
        std::vector<std::vector<float>> got_lg;
        std::vector<int32_t> got_picks;
        for (int32_t p : fixed_probes) {
            eng->eval(&p, 1, true);
            std::vector<float> lg(eng->logits(), eng->logits() + eng->n_vocab());
            got_picks.push_back(static_cast<int32_t>(most_likely(lg.data(), eng->n_vocab())));
            got_lg.push_back(std::move(lg));
        }
        float got_prob = 0.0f;
        const int32_t got_draft = eng->draft(got_picks.back(), 0, &got_prob);

        // Fresh solo AR replay on seq 0 for exact same fixed_probes.
        eng->bind(0);
        eng->reset();
        eng->eval(prompt.data(), (int) prompt.size(), true);
        for (int32_t tok : body) eng->eval(&tok, 1, true);
        float max_ld = 0.0f;
        std::vector<int32_t> ref_picks;
        for (size_t i = 0; i < 3; ++i) {
            eng->eval(&fixed_probes[i], 1, true);
            const float* lg = eng->logits();
            ref_picks.push_back(static_cast<int32_t>(most_likely(lg, eng->n_vocab())));
            for (int v = 0; v < eng->n_vocab(); ++v) {
                max_ld = std::max(max_ld, std::fabs(lg[v] - got_lg[i][(size_t) v]));
            }
        }
        float ref_prob = 0.0f;
        const int32_t ref_draft = eng->draft(ref_picks.back(), 0, &ref_prob);
        require(got_picks == ref_picks, label + ": probe picks diverged from solo AR");
        require(std::isfinite(max_ld) && max_ld <= 5e-3f,
                label + ": probe logit diff too large: " + std::to_string(max_ld));
        require(got_draft == ref_draft,
                label + ": post-keep MTP draft token diverged (blk.40 KV/hn mismatch)");
        std::printf("PASS %s max_logit_diff=%.6g picks_eq=1 draft_eq=1\n", label.c_str(), max_ld);
    };
    check_probes(1, p1, ar1, "hetero_seq1_probes");
    check_probes(2, p2, ar2, "hetero_seq2_probes");

    // Verify abandon_pending() cleans step_multi native MTP state cleanly.
    {
        eng->bind(1);
        const int32_t t1 = eval_prompt(*eng, p1);
        eng->bind(2);
        const int32_t t2 = eval_prompt(*eng, p2);
        eng->bind(0);
        const int32_t feed[2] = {t1, t2};
        int32_t drafts[6] = {};
        int n_drafts[2] = {};
        eng->draft_many_chain(seqs, feed, 2, 2, drafts, n_drafts, kStride, 0.0f);
        eng->step_picks();
        eng->step_multi(seqs, feed, 2, drafts, n_drafts, kStride);
        require(BatchMtpChainTestAccess::step_multi_pending(*eng), "abandon: expected pending step_multi state");
        eng->abandon_pending();
        require(!BatchMtpChainTestAccess::step_multi_pending(*eng), "abandon: pending state was not cleared");
        eng->bind(1);
        const int32_t t1b = eval_prompt(*eng, p1);
        eng->bind(2);
        const int32_t t2b = eval_prompt(*eng, p2);
        eng->bind(0);
        const int32_t feed_b[2] = {t1b, t2b};
        eng->draft_many_chain(seqs, feed_b, 2, 2, drafts, n_drafts, kStride, 0.0f);
        eng->step_picks();
        eng->step_multi(seqs, feed_b, 2, drafts, n_drafts, kStride);
        const int kept_one[2] = {1, 1};
        eng->keep_step_multi(kept_one);
        std::puts("PASS abandon_pending_recovery");
    }

    // Verify duplicate-seq rejection in draft_many_chain() and mixed skip-guess (n_drafts={0,2}) parity.
    {
        eng->bind(1);
        const int32_t t1 = eval_prompt(*eng, p1);
        eng->bind(2);
        const int32_t t2 = eval_prompt(*eng, p2);
        eng->bind(0);
        require(t1 == ar1[0] && t2 == ar2[0], "skip_guess: prompt t0 mismatch");

        const int dup_seqs[2] = {1, 1};
        const int32_t feed[2] = {t1, t2};
        int32_t drafts[6] = {};
        int n_drafts[2] = {};
        bool dup_threw = false;
        try {
            eng->draft_many_chain(dup_seqs, feed, 2, 2, drafts, n_drafts, kStride, 0.0f);
        } catch (const std::logic_error&) {
            dup_threw = true;
        }
        require(dup_threw, "hostile: duplicate seq in draft_many_chain must throw");
        require(!BatchMtpChainTestAccess::step_multi_pending(*eng), "hostile: pending state after throw");

        // Draft only seq 2 (seq 1 skipped with n_drafts[0]=0, ahead_pos_=-1).
        int32_t s2_drafts[3] = {};
        int s2_n = 0;
        eng->draft_many_chain(&seqs[1], &feed[1], 1, 2, s2_drafts, &s2_n, kStride, 0.0f);
        require(s2_n == 2, "skip_guess: expected seq 2 to draft 2 tokens");

        const int32_t mixed_drafts[6] = {
            0, 0, 0,
            ar2[1], ar2[2], 0,
        };
        const int mixed_n[2] = {0, 2};
        eng->step_picks();
        eng->step_multi(seqs, feed, 2, mixed_drafts, mixed_n, kStride);
        require(eng->picked(0) == ar1[1], "skip_guess: seq 1 row 0 pick mismatch");
        require(eng->picked(1) == ar2[1] && eng->picked(2) == ar2[2] && eng->picked(3) == ar2[3],
                "skip_guess: seq 2 rows 0..2 pick mismatch");
        const int mixed_kept[2] = {1, 3};
        eng->keep_step_multi(mixed_kept);
        eng->bind(1);
        require(eng->pos() == (int64_t) p1.size() + 1 && BatchMtpChainTestAccess::draft_pos(*eng) == eng->pos() &&
                    BatchMtpChainTestAccess::ahead_pos(*eng) == -1,
                "skip_guess: seq 1 pos/draft_pos/ahead_pos mismatch");
        eng->bind(2);
        require(eng->pos() == (int64_t) p2.size() + 3 && BatchMtpChainTestAccess::draft_pos(*eng) == eng->pos() &&
                    BatchMtpChainTestAccess::ahead_pos(*eng) == -1,
                "skip_guess: seq 2 pos/draft_pos/ahead_pos mismatch");
        eng->bind(0);
        std::puts("PASS skip_guess_and_hostile_args");
    }
}

void test_fused_epilogue_mtp_chain_parity(const std::string& model_path) {
    const char* mc = std::getenv("STRATA_METAL_MTP_CHAIN");
    const char* fe = std::getenv("STRATA_METAL_FUSED_EPILOGUE");
    require(mc && mc[0] == '1', "fused_chain: STRATA_METAL_MTP_CHAIN=1 must be set before engine init");
    require(fe && fe[0] == '1', "fused_chain: STRATA_METAL_FUSED_EPILOGUE=1 must be set before engine init");

    const int n_seqs = 2;
    const int n_gen = 12;
    const std::vector<std::vector<int32_t>> prompts = {
        {7, 23, 43, 71, 97, 127},
        {13, 31, 59, 83, 109, 137},
    };
    const int seqs[2] = {1, 2};
    constexpr int kStride = 3;

    for (int chain_k : {2, 3}) {
        const std::string ks = std::to_string(chain_k);
        set_env_val("STRATA_METAL_BATCH_MTP_K", ks.c_str());
        set_env_val("STRATA_METAL_BATCH_MTP_MIN_PROB", "0");

        auto eng_eager = Engine::open(make_qwen4_opts(model_path, n_seqs, /*graphs=*/false));
        auto eng_graph = Engine::open(make_qwen4_opts(model_path, n_seqs, /*graphs=*/true));
        require(eng_eager->steps_multi_mtp() && eng_eager->batch_mtp_chain_k() == chain_k,
                "fused_chain eager k=" + ks + ": expected steps_multi_mtp() active");
        require(eng_graph->steps_multi_mtp() && eng_graph->batch_mtp_chain_k() == chain_k,
                "fused_chain graph k=" + ks + ": expected steps_multi_mtp() active");

        std::vector<std::vector<int32_t>> want((size_t) n_seqs);
        for (int s = 0; s < n_seqs; ++s) want[(size_t) s] = run_solo_ar(*eng_eager, prompts[(size_t) s], n_gen);

        std::vector<int32_t> next_e((size_t) n_seqs), next_g((size_t) n_seqs);
        std::vector<std::vector<int32_t>> got_e((size_t) n_seqs), got_g((size_t) n_seqs);
        for (int s = 0; s < n_seqs; ++s) {
            eng_eager->bind(s + 1);
            next_e[(size_t) s] = eval_prompt(*eng_eager, prompts[(size_t) s]);
            eng_graph->bind(s + 1);
            next_g[(size_t) s] = eval_prompt(*eng_graph, prompts[(size_t) s]);
            require(next_e[(size_t) s] == next_g[(size_t) s],
                    "fused_chain k=" + ks + ": initial prompt pick mismatch");
        }
        eng_eager->bind(0);
        eng_graph->bind(0);

        while (true) {
            std::vector<int> live;
            std::vector<int32_t> feed_e, feed_g;
            for (int s = 0; s < n_seqs; ++s) {
                if ((int) got_e[(size_t) s].size() < n_gen) {
                    live.push_back(seqs[s]);
                    feed_e.push_back(next_e[(size_t) s]);
                    feed_g.push_back(next_g[(size_t) s]);
                }
            }
            if (live.empty()) break;
            require(feed_e == feed_g, "fused_chain k=" + ks + ": feed mismatch between eager and graph");

            std::vector<int32_t> drafts_e(live.size() * (size_t) kStride, 0);
            std::vector<int32_t> drafts_g(live.size() * (size_t) kStride, 0);
            std::vector<int> nd_e(live.size(), 0), nd_g(live.size(), 0);
            eng_eager->draft_many_chain(live.data(), feed_e.data(), (int) live.size(), chain_k,
                                        drafts_e.data(), nd_e.data(), kStride, 0.0f);
            eng_graph->draft_many_chain(live.data(), feed_g.data(), (int) live.size(), chain_k,
                                        drafts_g.data(), nd_g.data(), kStride, 0.0f);
            require(nd_e == nd_g, "fused_chain k=" + ks + ": draft count mismatch between eager and graph");
            require(drafts_e == drafts_g,
                    "fused_chain k=" + ks + ": chained draft tokens diverged under MTP_CHAIN=1 + FUSED_EPILOGUE=1");

            eng_eager->step_picks();
            eng_eager->step_multi(live.data(), feed_e.data(), (int) live.size(), drafts_e.data(), nd_e.data(), kStride);
            eng_graph->step_picks();
            eng_graph->step_multi(live.data(), feed_g.data(), (int) live.size(), drafts_g.data(), nd_g.data(), kStride);

            std::vector<int> kept_e(live.size(), 1), kept_g(live.size(), 1);
            for (size_t i = 0, row = 0; i < live.size(); ++i) {
                const size_t s = (size_t) live[i] - 1;
                const int nd = nd_e[i];
                const int32_t* dr = drafts_e.data() + i * (size_t) kStride;
                got_e[s].push_back(feed_e[i]);
                got_g[s].push_back(feed_g[i]);
                int ke = 1;
                int32_t te = eng_eager->picked((int) row);
                int32_t tg = eng_graph->picked((int) row);
                require(te == tg, "fused_chain k=" + ks + ": row-0 verify pick diverged between eager and graph");
                for (int d = 0; d < nd; ++d) {
                    if (te != dr[d] || (int) got_e[s].size() >= n_gen) break;
                    got_e[s].push_back(te);
                    got_g[s].push_back(tg);
                    ++ke;
                    te = eng_eager->picked((int) row + 1 + d);
                    tg = eng_graph->picked((int) row + 1 + d);
                    require(te == tg, "fused_chain k=" + ks + ": draft follow-up pick diverged between eager and graph");
                }
                next_e[s] = te;
                next_g[s] = tg;
                kept_e[i] = ke;
                kept_g[i] = ke;
                row += (size_t) (1 + nd);
            }
            eng_eager->keep_step_multi(kept_e.data());
            eng_graph->keep_step_multi(kept_g.data());
            for (int seq : live) {
                eng_graph->bind(seq);
                require(BatchMtpChainTestAccess::draft_pos(*eng_graph) == eng_graph->pos(),
                        "fused_chain k=" + ks + ": draft_pos_ != pos_ after keep_step_multi");
                require(BatchMtpChainTestAccess::ahead_pos(*eng_graph) == -1,
                        "fused_chain k=" + ks + ": ahead_pos_ not cleared after keep_step_multi");
            }
            eng_graph->bind(0);
        }
        for (int s = 0; s < n_seqs; ++s) {
            require(got_e[(size_t) s] == want[(size_t) s], "fused_chain eager k=" + ks + ": diverged from solo AR");
            require(got_g[(size_t) s] == want[(size_t) s], "fused_chain graph k=" + ks + ": diverged from solo AR");
        }
        std::printf("PASS fused_epilogue_mtp_chain_parity k=%d (exact draft_tok + verify parity)\n", chain_k);
    }
}

void run_fused_chain_subprocess(const char* self_exe, const std::string& model_path) {
    std::vector<std::string> env_store;
    if (environ) {
        for (char** p = environ; *p; ++p) {
            const std::string entry(*p);
            if (entry.rfind("STRATA_METAL_MTP_CHAIN=", 0) == 0 ||
                entry.rfind("STRATA_METAL_FUSED_EPILOGUE=", 0) == 0) {
                continue;
            }
            env_store.push_back(entry);
        }
    }
    env_store.push_back("STRATA_METAL_MTP_CHAIN=1");
    env_store.push_back("STRATA_METAL_FUSED_EPILOGUE=1");
    std::vector<char*> envp;
    envp.reserve(env_store.size() + 1);
    for (std::string& s : env_store) envp.push_back(s.data());
    envp.push_back(nullptr);

    std::string exe_s(self_exe);
    std::string model_s(model_path);
    std::string flag_s("--fused-chain-only");
    char* argv_child[4] = {exe_s.data(), model_s.data(), flag_s.data(), nullptr};

    pid_t pid = 0;
    const int rc = posix_spawn(&pid, self_exe, nullptr, nullptr, argv_child, envp.data());
    require(rc == 0, "posix_spawn failed for --fused-chain-only subprocess");
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) require(false, "waitpid failed for --fused-chain-only subprocess");
    }
    require(WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "fused_chain subprocess failed with status " + std::to_string(status));
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 3 && argv[1] && argv[1][0] && std::strcmp(argv[2], "--fused-chain-only") == 0) {
            test_fused_epilogue_mtp_chain_parity(argv[1]);
            return 0;
        }
        test_env_and_pruning_unit();
        if (argc >= 2 && argv[1] && argv[1][0]) {
            const std::string model_path = argv[1];
            test_batch_parity_k1_vs_k2_k3(model_path, 2, /*graphs=*/false);
            test_batch_parity_k1_vs_k2_k3(model_path, 2, /*graphs=*/true);
            test_batch_parity_k1_vs_k2_k3(model_path, 4, /*graphs=*/true);
            test_heterogeneous_accept_and_state_parity(model_path);
            const char* mc = std::getenv("STRATA_METAL_MTP_CHAIN");
            const char* fe = std::getenv("STRATA_METAL_FUSED_EPILOGUE");
            if (mc && mc[0] == '1' && fe && fe[0] == '1') {
                test_fused_epilogue_mtp_chain_parity(model_path);
            } else {
                run_fused_chain_subprocess(argv[0], model_path);
            }
        }
        std::puts("PASS poly_qwen4_batch_mtp_chain_test");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL poly_qwen4_batch_mtp_chain_test: %s\n", e.what());
        return 1;
    }
}
