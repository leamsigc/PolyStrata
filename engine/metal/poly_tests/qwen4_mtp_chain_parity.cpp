// metal/poly_tests/qwen4_mtp_chain_parity.cpp - Parity tests for GPU-chained MTP pick (q4_mtp_pick),
// captured multi-step MTP graph chain vs eager reference, and DFlash2 fused-accept (q4_df2_eval_accept).
#include "test_utils.hpp"
#include "qwen4_ple_mtp.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace p = strata::poly;

namespace {

int test_mtp_pick_parity(g::Stream s) {
    int bad = 0;

    // 1) Full vocab with unique max and large shifted range
    {
        const int nv = 131072;
        std::vector<float> logits((size_t) nv);
        for (int i = 0; i < nv; ++i) logits[i] = -30.0f + 0.0001f * float(i % 1000);
        logits[54321] = 12.5f;
        logits[54322] = 12.0f;
        logits[100] = -25.0f;  // outside m - 20 window

        Buffer d_logits(logits);
        Buffer d_tok(sizeof(int32_t));
        Buffer d_blk(sizeof(p::Likeliest));
        Buffer d_ref(sizeof(p::Likeliest));

        p::q4_mtp_pick(d_logits.as<float>(), nv, nullptr, d_tok.as<int32_t>(), d_blk.as<p::Likeliest>(), s);
        p::likeliest(d_logits.as<float>(), nv, d_ref.as<p::Likeliest>(), s);
        ck(g::stream_synchronize(s));

        const int32_t got_tok = d_tok.read<int32_t>(1)[0];
        const p::Likeliest got_blk = d_blk.read<p::Likeliest>(1)[0];
        const p::Likeliest ref_blk = d_ref.read<p::Likeliest>(1)[0];
        if (got_tok != ref_blk.token || got_blk.token != ref_blk.token ||
            std::abs(got_blk.prob - ref_blk.prob) > 1e-6f) {
            std::printf("mtp_pick full vocab FAIL: got=(%d, %d, %.7f) ref=(%d, %.7f)\n",
                        got_tok, got_blk.token, got_blk.prob, ref_blk.token, ref_blk.prob);
            ++bad;
        } else {
            std::printf("mtp_pick full vocab OK: tok=%d prob=%.7f\n", got_tok, got_blk.prob);
        }
    }

    // 2) Exact tie-breaking (lowest index wins) + curated remap table
    {
        const int nv = 16384;
        std::vector<float> logits(size_t(nv), -5.0f);
        logits[4096] = 9.25f;
        logits[8192] = 9.25f;  // tie with 4096 -> index 4096 must win!
        logits[12000] = 9.25f;
        std::vector<int32_t> vmap((size_t) nv);
        for (int i = 0; i < nv; ++i) vmap[i] = 200000 - i;  // descending remap so index order != id order

        Buffer d_logits(logits);
        Buffer d_vmap(vmap.size() * sizeof(int32_t));
        d_vmap.put(vmap.data(), vmap.size() * sizeof(int32_t));
        Buffer d_tok(sizeof(int32_t));
        Buffer d_blk(sizeof(p::Likeliest));
        Buffer d_ref(sizeof(p::Likeliest));

        p::q4_mtp_pick(d_logits.as<float>(), nv, d_vmap.as<int32_t>(), d_tok.as<int32_t>(),
                       d_blk.as<p::Likeliest>(), s);
        p::likeliest(d_logits.as<float>(), nv, d_ref.as<p::Likeliest>(), s);
        ck(g::stream_synchronize(s));

        const int32_t got_tok = d_tok.read<int32_t>(1)[0];
        const p::Likeliest got_blk = d_blk.read<p::Likeliest>(1)[0];
        p::Likeliest ref_blk = d_ref.read<p::Likeliest>(1)[0];
        ref_blk.token = vmap[(size_t) ref_blk.token];
        const int32_t expect_tok = vmap[4096];
        if (got_tok != expect_tok || got_blk.token != ref_blk.token ||
            std::abs(got_blk.prob - ref_blk.prob) > 1e-6f) {
            std::printf("mtp_pick tie+remap FAIL: got=(%d, %d, %.7f) ref=(%d, %.7f) expect=%d\n",
                        got_tok, got_blk.token, got_blk.prob, ref_blk.token, ref_blk.prob, expect_tok);
            ++bad;
        } else {
            std::printf("mtp_pick tie+remap OK: tok=%d prob=%.7f\n", got_tok, got_blk.prob);
        }
    }
    return bad;
}

int test_captured_mtp_chain(g::Stream s) {
    // Capture a 3-step GPU-chained loop:
    //   step j: q4_embed_gather(d_tok[j]) -> gemv_f32(W) -> q4_mtp_pick -> d_tok[j+1], d_blk[j]
    // Replay twice with different starting tokens and verify bit-exact parity vs eager execution!
    const int n_vocab = 128;
    const int n_embd = 64;
    const int K = 3;

    auto emb = values(size_t(n_vocab) * size_t(n_embd), 0.75f);
    auto head = values(size_t(n_vocab) * size_t(n_embd), 0.5f);
    Buffer d_emb(emb), d_head(head);
    Buffer d_x(size_t(n_embd) * sizeof(float));
    Buffer d_logits(size_t(n_vocab) * sizeof(float));
    Buffer d_tok(size_t(K + 1) * sizeof(int32_t));
    Buffer d_blk(size_t(K) * sizeof(p::Likeliest));

    auto run_chain_body = [&]() {
        for (int j = 0; j < K; ++j) {
            p::q4_embed_gather(d_emb.ptr, 0u, size_t(n_embd) * sizeof(float), uint64_t(n_vocab),
                               d_tok.as<int32_t>() + j, d_x.as<float>(), n_embd, 1, 1, 1.0f, s);
            p::gemv_f32(d_head.as<float>(), d_x.as<float>(), d_logits.as<float>(), n_embd, n_vocab, n_vocab, 1, s);
            p::q4_mtp_pick(d_logits.as<float>(), n_vocab, nullptr, d_tok.as<int32_t>() + j + 1,
                           d_blk.as<p::Likeliest>() + j, s);
        }
    };

    // Capture graph
    ck(g::begin_capture(s));
    run_chain_body();
    g::Graph graph = nullptr;
    ck(g::end_capture(s, &graph));
    g::GraphExec exec = nullptr;
    ck(g::graph_instantiate(&exec, graph));
    ck(g::graph_destroy(graph));

    int bad = 0;
    auto* tok_hv = static_cast<int32_t*>(g::host_view(d_tok.ptr));
    auto* blk_hv = static_cast<const p::Likeliest*>(g::host_view(d_blk.ptr));
    if (!tok_hv || !blk_hv) {
        std::printf("captured_mtp_chain: missing host_view\n");
        g::graph_exec_destroy(exec);
        return 1;
    }

    for (int32_t start_tok : {7, 42, 103}) {
        // 1) Graph replay (single launch, single sync)
        tok_hv[0] = start_tok;
        ck(g::graph_launch(exec, s));
        ck(g::stream_synchronize(s));
        std::vector<p::Likeliest> got((size_t) K);
        for (int j = 0; j < K; ++j) got[size_t(j)] = blk_hv[j];

        // 2) Eager step-by-step reference (with host bounce between steps)
        std::vector<p::Likeliest> ref((size_t) K);
        int32_t cur = start_tok;
        for (int j = 0; j < K; ++j) {
            tok_hv[0] = cur;
            p::q4_embed_gather(d_emb.ptr, 0u, size_t(n_embd) * sizeof(float), uint64_t(n_vocab),
                               d_tok.as<int32_t>(), d_x.as<float>(), n_embd, 1, 1, 1.0f, s);
            p::gemv_f32(d_head.as<float>(), d_x.as<float>(), d_logits.as<float>(), n_embd, n_vocab, n_vocab, 1, s);
            p::likeliest(d_logits.as<float>(), n_vocab, d_blk.as<p::Likeliest>(), s);
            ck(g::stream_synchronize(s));
            ref[size_t(j)] = blk_hv[0];
            cur = ref[size_t(j)].token;
        }

        for (int j = 0; j < K; ++j) {
            if (got[size_t(j)].token != ref[size_t(j)].token ||
                std::abs(got[size_t(j)].prob - ref[size_t(j)].prob) > 1e-6f) {
                std::printf("captured_mtp_chain start=%d step=%d FAIL: got=(%d, %.7f) ref=(%d, %.7f)\n",
                            start_tok, j, got[size_t(j)].token, got[size_t(j)].prob,
                            ref[size_t(j)].token, ref[size_t(j)].prob);
                ++bad;
            }
        }
    }
    ck(g::graph_exec_destroy(exec));
    if (!bad) std::printf("captured_mtp_chain: 3-step chain graph == eager bit-exact across 3 seeds\n");
    return bad;
}

// Guardrail #6: Verify STRATA_METAL_DF2_FUSE_NEXT acceptance & meta staging across partial-reject and full-accept!
int test_df2_fused_accept(g::Stream s) {
    int bad = 0;
    const int t = 8;
    const int32_t mask_tok = 151669;
    Buffer d_picks(size_t(t) * sizeof(p::Likeliest));
    Buffer d_wtok(size_t(t) * sizeof(int32_t));
    Buffer d_meta(32 * sizeof(int32_t));
    Buffer d_acc(4 * sizeof(int32_t));

    // Test partial reject at right = 0, 1, 3 and full accept at right = 7!
    for (int expect_right : {0, 1, 3, 7}) {
        const int64_t pos0 = 100 + expect_right * 17;
        const int32_t epoch = 5 + expect_right;
        std::vector<int32_t> w = {10, 20, 30, 40, 50, 60, 70, 80};
        std::vector<p::Likeliest> picks((size_t) t);
        for (int i = 0; i < t; ++i) {
            if (i < expect_right) {
                picks[size_t(i)] = {w[size_t(i + 1)], 0.9f};
            } else if (i == expect_right) {
                picks[size_t(i)] = {900 + expect_right, 0.8f};  // mismatch (or bonus token when expect_right == t - 1)
            } else {
                // Intentionally match later slots to prove greedy acceptance stops at FIRST mismatch!
                picks[size_t(i)] = {(i + 1 < t) ? w[size_t(i + 1)] : 999, 0.7f};
            }
        }
        d_picks.put(picks.data(), picks.size() * sizeof(p::Likeliest));
        d_wtok.put(w.data(), w.size() * sizeof(int32_t));

        p::q4_df2_eval_accept(d_picks.as<p::Likeliest>(), d_wtok.as<int32_t>(), d_meta.as<int32_t>(),
                              d_acc.as<int32_t>(), t, pos0, epoch, mask_tok, s);
        ck(g::stream_synchronize(s));

        const auto meta = d_meta.read<int32_t>(32);
        const auto acc = d_acc.read<int32_t>(2);
        const int expect_nacc = expect_right + 1;
        const int expect_next_s = int(pos0) + expect_nacc;
        const int32_t expect_anchor = 900 + expect_right;

        if (acc[0] != expect_right || acc[1] != expect_anchor) {
            std::printf("df2_eval_accept right=%d FAIL acc: got=(%d,%d) expect=(%d,%d)\n",
                        expect_right, acc[0], acc[1], expect_right, expect_anchor);
            ++bad;
        }
        for (int i = 0; i < 8; ++i) {
            const int expect_pos = (i < expect_nacc) ? (int(pos0) + i) : -1;
            if (meta[size_t(i)] != expect_pos) {
                std::printf("df2_eval_accept right=%d FAIL meta[%d]=%d expect=%d\n",
                            expect_right, i, meta[size_t(i)], expect_pos);
                ++bad;
            }
        }
        for (int i = 0; i < 8; ++i) {
            if (meta[size_t(8 + i)] != expect_next_s + i) {
                std::printf("df2_eval_accept right=%d FAIL pos_q[%d]=%d expect=%d\n",
                            expect_right, i, meta[size_t(8 + i)], expect_next_s + i);
                ++bad;
            }
        }
        if (meta[16] != expect_anchor || meta[17] != expect_next_s || meta[18] != epoch ||
            meta[24] != expect_anchor) {
            std::printf("df2_eval_accept right=%d FAIL hdr: (%d,%d,%d,%d)\n",
                        expect_right, meta[16], meta[17], meta[18], meta[24]);
            ++bad;
        }
        for (int i = 1; i < 8; ++i) {
            if (meta[size_t(24 + i)] != mask_tok) {
                std::printf("df2_eval_accept right=%d FAIL mask[%d]=%d\n",
                            expect_right, i, meta[size_t(24 + i)]);
                ++bad;
            }
        }
    }
    if (!bad) std::printf("df2_eval_accept: partial-reject (0,1,3) & full-accept (7) parity OK\n");
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    int bad = 0;
    bad += test_mtp_pick_parity(s);
    bad += test_captured_mtp_chain(s);
    bad += test_df2_fused_accept(s);
    ck(g::stream_destroy(s));
    if (bad) {
        std::printf("FAILED: %d total errors\n", bad);
        return 1;
    }
    std::printf("ALL qwen4_mtp_chain_parity TESTS PASSED\n");
    return 0;
}
