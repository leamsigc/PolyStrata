// metal/poly_tests/hybrid_df2_state_test.cpp - Deterministic state-machine unit test for
// Hybrid DFlash2 (active=1 DFlash2 / active>=2 --batch-mtp) ownership, transitions,
// Guardrail #4 exact mid-burst stop & keep(k+1), KvFull rollback, and =0 rollback switch.
#include "dflash2_poly.hpp"
#include "hybrid_df2_policy.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct MockHybridEngine {
    static constexpr int kEos = 2;
    int max_context = 64;
    int bound = 0;
    int win = 0;
    bool hybrid_enabled = true;
    bool df2_loaded = true;
    bool fused_ready = false;

    // Per-seq state (seq 0 + batch slots 1..N)
    std::vector<int64_t> pos;
    std::vector<int64_t> blk40_kv_pos;

    // DFlash2 ring ownership state (mirrors Qwen4 exactly)
    int df2_epoch = 0;
    int df2_owner_seq = -1;
    int64_t df2_synced_pos = -1;
    int64_t df2_warm_tokens = 0;
    int64_t df2_fused_pos0 = 0;
    int df2_fused_n = 0;

    explicit MockHybridEngine(int n_batch)
        : pos(size_t(n_batch + 1), 0), blk40_kv_pos(size_t(n_batch + 1), 0) {}

    bool hybrid_df2_active() const { return hybrid_enabled && df2_loaded; }
    bool df2_needs_seed() const {
        return df2_loaded && (df2_owner_seq != bound || df2_synced_pos != pos[size_t(bound)] || df2_warm_tokens <= 0);
    }

    void bind(int s) {
        if (win > 0) throw std::logic_error("bind while win > 0");
        bound = s;
    }

    void ensure_df2_owner(int64_t pos0) {
        if (!df2_loaded) return;
        if (df2_owner_seq == bound && df2_synced_pos == pos0) return;
        ++df2_epoch;
        df2_owner_seq = bound;
        df2_synced_pos = pos0;
        df2_warm_tokens = 0;
        df2_fused_n = 0;
    }

    void read_prompt(int64_t n) {
        const int64_t p0 = pos[size_t(bound)];
        ensure_df2_owner(p0);
        pos[size_t(bound)] += n;
        blk40_kv_pos[size_t(bound)] = pos[size_t(bound)];
        df2_synced_pos = pos[size_t(bound)];
        df2_warm_tokens += n;
    }

    void copy_seq(int from, int to) {
        if (win > 0) throw std::logic_error("copy_seq while win > 0");
        pos[size_t(to)] = pos[size_t(from)];
        blk40_kv_pos[size_t(to)] = blk40_kv_pos[size_t(from)];
        if (hybrid_enabled && from == df2_owner_seq && from == 0 && to > 0 &&
            df2_synced_pos == pos[size_t(to)]) {
            df2_owner_seq = to;
        } else if (!hybrid_enabled || to == df2_owner_seq) {
            df2_synced_pos = -1;
            df2_warm_tokens = 0;
            df2_fused_n = 0;
        }
    }

    void reset_bound() {
        pos[size_t(bound)] = 0;
        blk40_kv_pos[size_t(bound)] = 0;
        if (!hybrid_enabled || df2_owner_seq == bound || df2_owner_seq < 0) {
            ++df2_epoch;
            df2_owner_seq = bound;
            df2_synced_pos = 0;
            df2_warm_tokens = 0;
            df2_fused_n = 0;
            fused_ready = false;
        }
    }

    void eval_one() {
        const int64_t p0 = pos[size_t(bound)];
        ensure_df2_owner(p0);
        pos[size_t(bound)] += 1;
        blk40_kv_pos[size_t(bound)] = pos[size_t(bound)];
        df2_synced_pos = pos[size_t(bound)];
        df2_warm_tokens += 1;
    }

    void window(int t, bool throw_kvfull, bool fuse_next, int fused_right) {
        if (throw_kvfull) throw std::runtime_error("KvFull");
        win = t;
        if (fuse_next) {
            fused_ready = true;
            df2_fused_pos0 = pos[size_t(bound)];
            df2_fused_n = fused_right + 1;
        } else {
            fused_ready = false;
            df2_fused_n = 0;
        }
    }

    void keep(int n) {
        if (n < 1 || n > win) throw std::logic_error("invalid keep");
        const int64_t p0 = pos[size_t(bound)];
        // blk.40 stays warm on every DFlash2 round
        blk40_kv_pos[size_t(bound)] = p0 + n;
        if (df2_fused_n > 0) {
            const bool exact = (df2_fused_pos0 == p0 && n == df2_fused_n);
            df2_fused_n = 0;
            if (exact) {
                df2_synced_pos = p0 + n;
                df2_warm_tokens += n;
            } else {
                // Early mid-burst stop: reset ring cleanly!
                fused_ready = false;
                ++df2_epoch;
                df2_synced_pos = -1;
                df2_warm_tokens = 0;
            }
        } else {
            ensure_df2_owner(p0);
            df2_synced_pos = p0 + n;
            df2_warm_tokens += n;
        }
        pos[size_t(bound)] = p0 + n;
        win = 0;
    }

    void step_batch(const std::vector<int>& seqs, const std::vector<int>& kept) {
        // on_before_step()
        for (int s : seqs) {
            if (s == df2_owner_seq) {
                df2_synced_pos = -1;
                df2_warm_tokens = 0;
                df2_fused_n = 0;
                fused_ready = false;
            }
        }
        for (size_t i = 0; i < seqs.size(); ++i) {
            const int s = seqs[i];
            if (blk40_kv_pos[size_t(s)] != pos[size_t(s)])
                throw std::logic_error("blk.40 KV stale during --batch-mtp handoff!");
            pos[size_t(s)] += kept[i];
            blk40_kv_pos[size_t(s)] = pos[size_t(s)];
        }
    }
};

struct MockSlot {
    bool active = false;
    bool stop = false;
    int64_t produced = 0;
    int64_t max_new = 32;
    int32_t next = 10;
    std::vector<int32_t> held;
};

int check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        return 1;
    }
    return 0;
}

// Mirrors main.cpp's exact Guardrail #4 mid-burst sampling/stop/keep(kept_n) loop
int run_solo_window(MockHybridEngine& eng, MockSlot& sl, int seq, const std::vector<int32_t>& w,
                    const std::vector<int32_t>& target_picks, bool fuse_next, int fused_right,
                    std::vector<int32_t>& emitted, std::string& fin_out) {
    struct RestoreBound {
        MockHybridEngine& e;
        ~RestoreBound() { e.bind(0); }
    } rb{eng};
    eng.bind(seq);
    eng.window(int(w.size()), false, fuse_next, fused_right);

    fin_out.clear();
    auto emit_tok = [&](int32_t tok) -> bool {
        ++sl.produced;
        emitted.push_back(tok);
        if (tok == MockHybridEngine::kEos) fin_out = "stop";
        else if (sl.stop) fin_out = "cancel";
        else if (sl.produced >= sl.max_new) fin_out = "length";
        else if (int64_t(sl.held.size()) + 2 > eng.max_context) fin_out = "length";
        if (!fin_out.empty()) sl.active = false;
        return fin_out.empty();
    };

    sl.held.push_back(w[0]);
    int kept_n = 1;
    int32_t t = target_picks[0];
    bool more = emit_tok(t);
    while (more && kept_n < int(w.size()) && t == w[size_t(kept_n)]) {
        sl.held.push_back(t);
        t = target_picks[size_t(kept_n)];
        ++kept_n;
        more = emit_tok(t);
    }
    sl.next = t;
    eng.keep(kept_n);
    return kept_n;
}

}  // namespace

int main() {
    int bad = 0;

    // 1) active=1 prefill on seq 0 -> copy_seq(0, 1) transfers warm ring (0 re-seed) -> DFlash2 -> active=2 -> active=1
    {
        MockHybridEngine eng(4);
        eng.bind(0);
        eng.read_prompt(10);
        bad += check(eng.df2_owner_seq == 0 && eng.df2_synced_pos == 10 && eng.df2_warm_tokens == 10,
                     "seq 0 prompt warms df2 ring");
        eng.copy_seq(0, 1);
        eng.bind(1);
        bad += check(eng.df2_owner_seq == 1 && !eng.df2_needs_seed(),
                     "copy_seq(0, 1) transfers warm ring to slot 1 with zero re-seed");

        // Inactive slot 2 reset must NOT clobber slot 1's warm ring!
        eng.bind(2);
        eng.reset_bound();
        eng.bind(1);
        bad += check(eng.df2_owner_seq == 1 && !eng.df2_needs_seed(),
                     "inactive slot reset preserves active slot 1 df2 ring");

        // Run a solo DFlash2 round on slot 1 (accept 3 guesses -> kept_n = 4)
        MockSlot sl1;
        sl1.active = true;
        sl1.held.assign(10, 1);
        sl1.next = 100;
        std::vector<int32_t> emitted;
        std::string fin;
        eng.bind(0);
        const int kept = run_solo_window(eng, sl1, 1, {100, 101, 102, 103, 104},
                                         {101, 102, 103, 999, 105}, /*fuse_next=*/true, /*fused_right=*/3,
                                         emitted, fin);
        bad += check(kept == 4 && eng.bound == 0 && eng.win == 0, "normal round kept=4 & bound=0");
        bad += check(int64_t(sl1.held.size()) == eng.pos[1] && eng.pos[1] == 14, "slot 1 held == pos == 14");
        bad += check(eng.blk40_kv_pos[1] == 14 && eng.fused_ready, "blk.40 warm & fused draft ready");

        // 2nd sequence arrives -> active=2 --batch-mtp handoff (zero re-prefill, blk.40 already at pos 14!)
        eng.bind(2);
        eng.pos[2] = 5;
        eng.blk40_kv_pos[2] = 5;
        eng.bind(0);
        eng.step_batch({1, 2}, {2, 1});
        bad += check(eng.pos[1] == 16 && eng.pos[2] == 6 && !eng.fused_ready,
                     "active=2 batch-mtp step succeeded & invalidated fused draft");

        // Sequence 2 finishes -> drops back to active=1 on slot 1: needs 1-tok seed, then resumes DFlash2!
        eng.bind(1);
        bad += check(eng.df2_needs_seed(), "dropping 2->1 triggers df2_needs_seed()");
        const int ep_before = eng.df2_epoch;
        eng.eval_one();
        bad += check(eng.df2_epoch == ep_before + 1 && !eng.df2_needs_seed() && eng.pos[1] == 17,
                     "1-tok seed bumps epoch O(1) and restores warm DFlash2 state");
    }

    // 2) Guardrail #4: mid-burst EOS even when EOS matched draft w[2] -> must keep EXACTLY k+1=2 tokens, NOT 3!
    {
        MockHybridEngine eng(2);
        eng.bind(1);
        eng.read_prompt(8);
        eng.bind(0);
        MockSlot sl;
        sl.active = true;
        sl.max_new = 20;
        sl.held.assign(8, 5);
        sl.next = 50;
        std::vector<int32_t> emitted;
        std::string fin;
        // w = {50, 51, EOS, 53}, picks = {51, EOS, 53, 54} -> GPU fused thought right=2 (n_acc=3),
        // but host stops at EOS after w[0] & w[1] -> MUST keep(2), NOT keep(3), and reset fused ring!
        const int kept = run_solo_window(eng, sl, 1, {50, 51, MockHybridEngine::kEos, 53},
                                         {51, MockHybridEngine::kEos, 53, 54},
                                         /*fuse_next=*/true, /*fused_right=*/2, emitted, fin);
        bad += check(kept == 2, "mid-burst EOS kept exact k+1=2 tokens");
        bad += check(fin == "stop" && !sl.active, "mid-burst EOS set fin=stop and inactive");
        bad += check(emitted.size() == 2 && emitted[0] == 51 && emitted[1] == MockHybridEngine::kEos,
                     "emitted exactly 2 tokens ending with EOS");
        bad += check(int64_t(sl.held.size()) == eng.pos[1] && eng.pos[1] == 10,
                     "EOS shown and never fed into KV (held==pos==10)");
        bad += check(!eng.fused_ready && eng.df2_synced_pos == -1,
                     "mismatched fused draft cleanly invalidated on mid-burst EOS");
    }

    // 3) Guardrail #4: mid-burst max_new stop & KvFull rollback invariants
    {
        MockHybridEngine eng(2);
        eng.bind(1);
        eng.read_prompt(4);
        eng.bind(0);
        MockSlot sl;
        sl.active = true;
        sl.produced = 8;
        sl.max_new = 10;  // only 2 tokens left!
        sl.held.assign(4, 9);
        sl.next = 70;
        std::vector<int32_t> emitted;
        std::string fin;
        const int kept = run_solo_window(eng, sl, 1, {70, 71, 72, 73}, {71, 72, 73, 74},
                                         false, 0, emitted, fin);
        bad += check(kept == 2 && fin == "length" && sl.produced == 10 && eng.pos[1] == 6 &&
                         int64_t(sl.held.size()) == 6,
                     "mid-burst max_new stops at exact 2 tokens and keeps held==pos");

        // KvFull during window leaves win == 0 and RAII restores bound == 0
        bool caught = false;
        try {
            struct RestoreBound {
                MockHybridEngine& e;
                ~RestoreBound() { e.bind(0); }
            } rb{eng};
            eng.bind(1);
            eng.window(4, /*throw_kvfull=*/true, false, 0);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        bad += check(caught && eng.win == 0 && eng.bound == 0,
                     "KvFull rollback preserves win==0 and RAII bound==0");
    }

    // 4) Explicit =0 rollback switch
    {
        MockHybridEngine eng(2);
        eng.hybrid_enabled = false;
        bad += check(!eng.hybrid_df2_active(), "STRATA_POLY_HYBRID_DF2=0 disables hybrid handoff");
    }

    // 5) batch_df2_configured_for_load() load-time precondition invariants
    //    Mirrors Qwen4::ro_step_verify_supported() / batch_window_rows_cap() at Engine::load_shape() time
    //    so embedded blk.40 is kept whenever Batch DFlash2 cannot activate.
    {
        using strata::poly::detail::BatchDf2LoadConfig;
        using strata::poly::detail::batch_df2_configured_for_load;
        auto base_cfg = []() {
            BatchDf2LoadConfig c;
            c.batch_df2_en = true;
            c.opt_batch = 4;
            c.max_batch_slots = 16;
            c.gpu_experts = true;
            return c;
        };
        bad += check(batch_df2_configured_for_load(base_cfg()),
                     "all-cached --batch 4 passes batch_df2_configured_for_load()");

        // Default-OFF / batch==0 -> false
        {
            auto c = base_cfg();
            c.batch_df2_en = false;
            bad += check(!batch_df2_configured_for_load(c), "batch_df2_en=false -> false");
            c.batch_df2_en = true;
            c.opt_batch = 0;
            bad += check(!batch_df2_configured_for_load(c), "opt_batch=0 -> false");
        }

        // --batch 16 -> (16 + 1) = 17 > max_batch_slots(16) -> false; --batch 15 fits!
        {
            auto c = base_cfg();
            c.opt_batch = 16;
            bad += check(!batch_df2_configured_for_load(c),
                         "--batch 16 exceeds max_batch_slots=16 (17 > 16) -> false");
            c.opt_batch = 15;  // 15 + 1 == 16 <= max_batch_slots
            bad += check(batch_df2_configured_for_load(c),
                         "--batch 15 fits max_batch_slots=16 (16 <= 16)");
        }
        // 65-slot capacity (slot 0 + lazy 1..64): --batch 64 fits, --batch 65 exceeds!
        {
            auto c = base_cfg();
            c.max_batch_slots = 65;
            c.opt_batch = 64;  // 64 + 1 == 65 <= 65
            bad += check(batch_df2_configured_for_load(c),
                         "--batch 64 fits max_batch_slots=65 (65 <= 65)");
            c.opt_batch = 65;  // 65 + 1 == 66 > 65
            bad += check(!batch_df2_configured_for_load(c),
                         "--batch 65 exceeds max_batch_slots=65 (66 > 65) -> false");
        }
        // Dynamic boundary against compiled DFlash2Drafter::kMaxBatchSlots: (kMaxBatchSlots - 1) fits, kMaxBatchSlots exceeds!
        {
            const int prod_slots = strata::poly::DFlash2Drafter::kMaxBatchSlots;
            auto c = base_cfg();
            c.max_batch_slots = prod_slots;
            c.opt_batch = prod_slots - 1;
            bad += check(batch_df2_configured_for_load(c),
                         "opt_batch == DFlash2Drafter::kMaxBatchSlots - 1 fits");
            c.opt_batch = prod_slots;
            bad += check(!batch_df2_configured_for_load(c),
                         "opt_batch == DFlash2Drafter::kMaxBatchSlots exceeds slot count");
        }
        // --basinkv -> must keep blk.40!
        {
            auto c = base_cfg();
            c.basinkv = true;
            bad += check(!batch_df2_configured_for_load(c), "--basinkv -> batch_df2_configured=false");
        }
        // kv_ring > 0 -> must keep blk.40!
        {
            auto c = base_cfg();
            c.kv_ring = 2048;
            bad += check(!batch_df2_configured_for_load(c), "kv_ring>0 -> batch_df2_configured=false");
        }
        // --loop-adapter -> must keep blk.40!
        {
            auto c = base_cfg();
            c.loop_on = true;
            bad += check(!batch_df2_configured_for_load(c), "loop_on -> batch_df2_configured=false");
        }
        // --no-gpu-experts or partial-cache -> must keep blk.40!
        {
            auto c = base_cfg();
            c.gpu_experts = false;
            bad += check(!batch_df2_configured_for_load(c), "--no-gpu-experts -> batch_df2_configured=false");
            c.gpu_experts = true;
            c.partial_cache_pred = true;
            bad += check(!batch_df2_configured_for_load(c), "partial-cache -> batch_df2_configured=false");
        }
        // --dmtp / STRATA_POLY_DMTP_DIR -> must keep blk.40 so load_dmtp_drafter() never throws!
        {
            auto c = base_cfg();
            c.dmtp_configured = true;
            bad += check(!batch_df2_configured_for_load(c), "--dmtp -> batch_df2_configured=false");
        }
        // --layer-split / pipeline next/pass -> must keep blk.40!
        {
            auto c = base_cfg();
            c.split = true;
            bad += check(!batch_df2_configured_for_load(c), "split -> batch_df2_configured=false");
            c.split = false;
            c.has_next = true;
            bad += check(!batch_df2_configured_for_load(c), "has_next -> batch_df2_configured=false");
            c.has_next = false;
            c.has_pass = true;
            bad += check(!batch_df2_configured_for_load(c), "has_pass -> batch_df2_configured=false");
        }
    }

    if (bad) {
        std::printf("FAILED: %d checks failed\n", bad);
        return 1;
    }
    std::printf("ALL hybrid_df2_state_test TESTS PASSED\n");
    return 0;
}
