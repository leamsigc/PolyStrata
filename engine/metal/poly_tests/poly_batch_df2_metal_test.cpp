// metal/poly_tests/poly_batch_df2_metal_test.cpp - Parity & isolation unit tests for concurrent batch DFlash2:
//   1) Multi-seq Copy-on-Commit RO-GDN (q4_gdn_decode_fused_ro_seqs + q4_gdn_commit_all_layers_seqs)
//      across 4 sequences with mixed windows (6, 8, 5, 7) and mixed accepted counts (1, 8, 3, 5)
//      + Q8_1 out_xq parity + n_keep=0 skip check + bit-exact read-only past/state guarantee
//   2) Multi-seq Copy-on-Commit RO-PLE (q4_ple_conv_res_ro_seqs + q4_ple_hist_commit_seqs)
//      across 4 sequences with mixed windows (6, 8, 5, 7) and mixed accepted counts (1, 8, 3, 5)
//      + bit-exact read-only hist guarantee
//   3) Multi-slot DFlash2Drafter (copy_slot, reset_slot, context_slot, draft_slot, batch_landing,
//      draft_batch) across BF16, Q8_0, and Q4_0 (device embed & host embed), verifying exact token parity
//      and < 1e-4 probability parity against 4 independent single-slot DFlash2Drafter instances
//   4) draft_batch() Metal graph capture ON vs OFF parity + LRU eviction + reset/copy + rebind/error recovery
//   5) draft_batch() Step C head fusion parity (head_indexed=true curated draft_vocab & full vocab, Q8_0 & Q6_K)
//   6) STRATA_POLY_DF2_KV_FP16=1 vs =0 VRAM accounting + solo & batched parity
//   7) df2_attn_part_batch_f16 + df2_attn_merge_batch_f16 parity vs legacy per-slot FP16 attention
//   8) context_slot_async() + flush_async() parity across epochs & lengths 1..128
//   9) Zero-thrash dynamic max_drafts_override (nd=3,4,7)
//  10) BatchDraftCapTracker state machine
//  11) commit_batch_after() Layer-36 early batch commit + df2_kv_ring_batch_f16 parity (partial accepts, wrap, abort)
//  12) draft_batch_mini_tree() parity vs graph-OFF + BatchGraphKey isolation (mini_tree, tree_m, df2_attn_batch)
//  13) Q6_K compact head (N=2048, non-multiple-of-8 draft_vocab=4099): Planar Q6_K + DF2_A10/Q8_V2 + orig_head_w
//      fallback + TileQ6K_N8 (head_pad_rows=4104) parity for draft_batch() & draft_batch_mini_tree() vs solo draft()
#include "batch_budget.hpp"
#include "dense_a10.hpp"
#include "dflash2_a10_test.hpp"
#include "dflash2_poly.hpp"
#include "ggml.h"
#include "gguf_types.hpp"
#include "hw_topo.hpp"
#include "qwen4_kernels.hpp"
#include "repack.hpp"
#include "runtime.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/types.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace p = strata::poly;

namespace strata::poly::metal_detail {
void df2_test_attn_legacy_f16(const float* q, const void* kring, const void* vring,
                              const float* kblk, const float* vblk,
                              const int32_t* s_dev, const int64_t* tag, const int32_t* ep_dev,
                              float* part, float* ao_out, void* xq_out, float* xd_out, void* xh_out,
                              int ring_slots, int window, int n_heads, int n_kv, int n_blk, int is_causal,
                              void* stream);
bool df2_test_attn_batch_f16(const float* q, const void* const* krings, const void* const* vrings,
                             const float* kblk, const float* vblk,
                             const int32_t* meta, int meta_stride, int s_off, int ep_off, size_t meta_bytes,
                             const int64_t* const* tags,
                             float* part, float* ao_out, void* xq_out, float* xd_out, void* xh_out,
                             int n_reqs, int ring_slots, int window, int n_heads, int n_kv, int n_blk, int is_causal,
                             void* stream);
}  // namespace strata::poly::metal_detail

namespace {

std::vector<float> rand_f32(size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 64u);
    return uint16_t((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

struct ScopedEnv {
    std::string key;
    bool had = false;
    std::string old;
    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had = true;
            old = cur;
        }
        if (v) setenv(k, v, 1);
        else unsetenv(k);
    }
    ~ScopedEnv() {
        if (had) setenv(key.c_str(), old.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

// ============================================================================
// 1. Multi-Seq Copy-on-Commit RO-GDN + Commit Test
// ============================================================================

int test_gdn_ro_seqs(g::Stream s, bool with_xq) {
    int bad = 0;
    constexpr int n_seqs = 4;
    constexpr int n_layers = 2;
    const int seq_rows[n_seqs] = {6, 8, 5, 7};
    const int seq_keep[n_seqs] = {1, 8, 3, 5};
    const int seq_off[n_seqs] = {0, 6, 14, 19};
    constexpr int total_rows = 26;

    const int s_dim = 128;
    const int v_heads = 4;
    const int k_heads = 2;
    const int d_inner = v_heads * s_dim;
    const int qk_dim = k_heads * s_dim;
    const int conv_dim = 2 * qk_dim + d_inner;
    const int qg_cols = conv_dim + d_inner;
    const float eps = 1e-6f;
    // Q8_1 block: 36 bytes per 32 floats
    const size_t xq_row_bytes = size_t(d_inner / 32) * 36u;

    struct LayerData {
        std::vector<float> qg, ba, cw, dt, a, onorm;
        std::vector<float> past0[n_seqs], state0[n_seqs];
        std::unique_ptr<Buffer> d_qg, d_ba, d_cw, d_dt, d_a, d_onorm;
        std::unique_ptr<Buffer> d_past[n_seqs], d_state[n_seqs];
        std::unique_ptr<Buffer> d_ro_raw, d_ro_qkv, d_ro_alpha, d_ro_beta;
        std::unique_ptr<Buffer> d_out, d_out_xq;
    };

    LayerData L[n_layers];
    for (int l = 0; l < n_layers; ++l) {
        const uint32_t base_seed = 1000u + uint32_t(l) * 100u;
        L[l].qg = rand_f32(size_t(total_rows) * qg_cols, base_seed + 1u, 0.5f);
        L[l].ba = rand_f32(size_t(total_rows) * 2 * v_heads, base_seed + 2u, 0.5f);
        L[l].cw = rand_f32(size_t(conv_dim) * 4, base_seed + 3u, 0.4f);
        L[l].dt = rand_f32(size_t(v_heads), base_seed + 4u, 0.2f);
        L[l].a = rand_f32(size_t(v_heads), base_seed + 5u, 0.2f);
        for (float& x : L[l].a) x = -std::fabs(x) - 0.05f;
        L[l].onorm = rand_f32(size_t(s_dim), base_seed + 6u, 0.5f);

        L[l].d_qg = std::make_unique<Buffer>(L[l].qg);
        L[l].d_ba = std::make_unique<Buffer>(L[l].ba);
        L[l].d_cw = std::make_unique<Buffer>(L[l].cw);
        L[l].d_dt = std::make_unique<Buffer>(L[l].dt);
        L[l].d_a = std::make_unique<Buffer>(L[l].a);
        L[l].d_onorm = std::make_unique<Buffer>(L[l].onorm);
        L[l].d_ro_raw = std::make_unique<Buffer>(size_t(total_rows) * conv_dim * 4u);
        L[l].d_ro_qkv = std::make_unique<Buffer>(size_t(total_rows) * conv_dim * 4u);
        L[l].d_ro_alpha = std::make_unique<Buffer>(size_t(total_rows) * v_heads * 4u);
        L[l].d_ro_beta = std::make_unique<Buffer>(size_t(total_rows) * v_heads * 4u);
        L[l].d_out = std::make_unique<Buffer>(size_t(total_rows) * d_inner * 4u);
        if (with_xq) L[l].d_out_xq = std::make_unique<Buffer>(size_t(total_rows) * xq_row_bytes);

        p::Q4GdnRoSeqs segs{};
        segs.n = n_seqs;
        for (int i = 0; i < n_seqs; ++i) {
            L[l].past0[i] = rand_f32(size_t(conv_dim) * 3, base_seed + 20u + uint32_t(i) * 2u, 0.5f);
            L[l].state0[i] = rand_f32(size_t(v_heads) * s_dim * s_dim, base_seed + 21u + uint32_t(i) * 2u, 0.2f);
            L[l].d_past[i] = std::make_unique<Buffer>(L[l].past0[i]);
            L[l].d_state[i] = std::make_unique<Buffer>(L[l].state0[i]);
            segs.first[i] = seq_off[i];
            segs.rows[i] = seq_rows[i];
            segs.past[i] = L[l].d_past[i]->as();
            segs.state[i] = L[l].d_state[i]->as();
        }

        p::q4_gdn_decode_fused_ro_seqs(
            L[l].d_qg->as(), L[l].d_ba->as(), L[l].d_cw->as(), segs,
            L[l].d_ro_raw->as(), L[l].d_ro_qkv->as(), L[l].d_ro_alpha->as(), L[l].d_ro_beta->as(),
            L[l].d_dt->as(), L[l].d_a->as(), L[l].d_onorm->as(),
            L[l].d_out->as(), with_xq ? L[l].d_out_xq->ptr : nullptr,
            s_dim, v_heads, k_heads, total_rows, eps, s);
    }
    ck(g::stream_synchronize(s));

    // Verify READ-ONLY guarantee: live past & state untouched bit-for-bit before commit.
    for (int l = 0; l < n_layers; ++l) {
        for (int i = 0; i < n_seqs; ++i) {
            auto p_ro = L[l].d_past[i]->read<float>(L[l].past0[i].size());
            auto s_ro = L[l].d_state[i]->read<float>(L[l].state0[i].size());
            if (std::memcmp(p_ro.data(), L[l].past0[i].data(), L[l].past0[i].size() * 4u) != 0 ||
                std::memcmp(s_ro.data(), L[l].state0[i].data(), L[l].state0[i].size() * 4u) != 0) {
                std::printf("FAIL test_gdn_ro_seqs(xq=%d): layer %d seq %d mutated live past/state!\n",
                            int(with_xq), l, i);
                return 1;
            }
        }
    }

    // Sentinel n_keep = 0 item must be skipped without touching its buffers.
    std::vector<float> zero_past0 = rand_f32(size_t(conv_dim) * 3, 9991u, 0.5f);
    std::vector<float> zero_state0 = rand_f32(size_t(v_heads) * s_dim * s_dim, 9992u, 0.2f);
    Buffer d_zero_past(zero_past0), d_zero_state(zero_state0);

    std::vector<p::Q4GdnRoCommitItem> items;
    items.reserve(size_t(n_layers * n_seqs + 1));
    for (int l = 0; l < n_layers; ++l) {
        for (int i = 0; i < n_seqs; ++i) {
            items.push_back(p::Q4GdnRoCommitItem{
                L[l].d_past[i]->as(),
                L[l].d_state[i]->as(),
                L[l].d_ro_raw->as() + size_t(seq_off[i]) * conv_dim,
                L[l].d_ro_qkv->as() + size_t(seq_off[i]) * conv_dim,
                L[l].d_ro_alpha->as() + size_t(seq_off[i]) * v_heads,
                L[l].d_ro_beta->as() + size_t(seq_off[i]) * v_heads,
                seq_keep[i],
                0,
            });
        }
    }
    items.push_back(p::Q4GdnRoCommitItem{
        d_zero_past.as(), d_zero_state.as(),
        L[0].d_ro_raw->as(), L[0].d_ro_qkv->as(), L[0].d_ro_alpha->as(), L[0].d_ro_beta->as(),
        0, 0,
    });
    p::q4_gdn_commit_all_layers_seqs(items.data(), int(items.size()), s_dim, v_heads, k_heads, s);
    ck(g::stream_synchronize(s));

    {
        auto zp = d_zero_past.read<float>(zero_past0.size());
        auto zs = d_zero_state.read<float>(zero_state0.size());
        if (std::memcmp(zp.data(), zero_past0.data(), zero_past0.size() * 4u) != 0 ||
            std::memcmp(zs.data(), zero_state0.data(), zero_state0.size() * 4u) != 0) {
            std::printf("FAIL test_gdn_ro_seqs(xq=%d): n_keep=0 item mutated past/state!\n", int(with_xq));
            return 1;
        }
    }

    float max_out_err = 0.0f, max_past_err = 0.0f, max_state_err = 0.0f;
    int xq_byte_diffs = 0;

    Buffer ref_qkv(size_t(8) * conv_dim * 4u), ref_alpha(size_t(8) * v_heads * 4u);
    Buffer ref_beta(size_t(8) * v_heads * 4u), ref_out(size_t(8) * d_inner * 4u);
    Buffer ref_out_xq(size_t(8) * xq_row_bytes);

    for (int l = 0; l < n_layers; ++l) {
        auto got_out = L[l].d_out->read<float>(size_t(total_rows) * d_inner);
        std::vector<uint8_t> got_xq;
        if (with_xq) got_xq = L[l].d_out_xq->read<uint8_t>(size_t(total_rows) * xq_row_bytes);

        for (int i = 0; i < n_seqs; ++i) {
            const int rows = seq_rows[i];
            const int keep = seq_keep[i];
            const int off = seq_off[i];

            std::vector<float> sqg(L[l].qg.begin() + ptrdiff_t(off) * qg_cols,
                                   L[l].qg.begin() + ptrdiff_t(off + rows) * qg_cols);
            std::vector<float> sba(L[l].ba.begin() + ptrdiff_t(off) * 2 * v_heads,
                                   L[l].ba.begin() + ptrdiff_t(off + rows) * 2 * v_heads);
            Buffer d_sqg(sqg), d_sba(sba);

            // Reference 1: ONLY `keep` rows for committed past/state parity.
            Buffer ref_past_keep(L[l].past0[i]), ref_state_keep(L[l].state0[i]);
            p::q4_gdn_decode_fused(
                d_sqg.as(), d_sba.as(), L[l].d_cw->as(), ref_past_keep.as(),
                ref_qkv.as(), ref_alpha.as(), ref_beta.as(),
                L[l].d_dt->as(), L[l].d_a->as(), ref_state_keep.as(), L[l].d_onorm->as(),
                ref_out.as(), nullptr,
                s_dim, v_heads, k_heads, keep, eps, s);

            // Reference 2: full `rows` for output parity.
            Buffer ref_past_full(L[l].past0[i]), ref_state_full(L[l].state0[i]);
            p::q4_gdn_decode_fused(
                d_sqg.as(), d_sba.as(), L[l].d_cw->as(), ref_past_full.as(),
                ref_qkv.as(), ref_alpha.as(), ref_beta.as(),
                L[l].d_dt->as(), L[l].d_a->as(), ref_state_full.as(), L[l].d_onorm->as(),
                ref_out.as(), with_xq ? ref_out_xq.ptr : nullptr,
                s_dim, v_heads, k_heads, rows, eps, s);
            ck(g::stream_synchronize(s));

            auto r_out = ref_out.read<float>(size_t(rows) * d_inner);
            for (int t = 0; t < rows; ++t) {
                for (int j = 0; j < d_inner; ++j) {
                    const float gv = got_out[size_t(off + t) * d_inner + j];
                    const float rv = r_out[size_t(t) * d_inner + j];
                    const float e = std::fabs(gv - rv);
                    max_out_err = std::max(max_out_err, e);
                    if (!std::isfinite(gv) || e > 1e-5f) ++bad;
                }
            }
            if (with_xq) {
                auto r_xq = ref_out_xq.read<uint8_t>(size_t(rows) * xq_row_bytes);
                for (size_t b = 0; b < r_xq.size(); ++b) {
                    if (got_xq[size_t(off) * xq_row_bytes + b] != r_xq[b]) ++xq_byte_diffs;
                }
            }

            auto gp = L[l].d_past[i]->read<float>(L[l].past0[i].size());
            auto gs = L[l].d_state[i]->read<float>(L[l].state0[i].size());
            auto rp = ref_past_keep.read<float>(L[l].past0[i].size());
            auto rs = ref_state_keep.read<float>(L[l].state0[i].size());
            for (size_t k = 0; k < rp.size(); ++k) {
                const float e = std::fabs(gp[k] - rp[k]);
                max_past_err = std::max(max_past_err, e);
                if (!std::isfinite(gp[k]) || e > 1e-5f) ++bad;
            }
            for (size_t k = 0; k < rs.size(); ++k) {
                const float e = std::fabs(gs[k] - rs[k]);
                max_state_err = std::max(max_state_err, e);
                if (!std::isfinite(gs[k]) || e > 1e-5f) ++bad;
            }
        }
    }
    if (with_xq && xq_byte_diffs > 0) bad += xq_byte_diffs;

    std::printf("[%s] Multi-seq RO-GDN + commit (4 seqs, rows=6,8,5,7 keep=1,8,3,5, xq=%d): "
                "out=%.2e past=%.2e state=%.2e xq_diffs=%d bad=%d\n",
                bad ? "FAIL" : "PASS", int(with_xq), max_out_err, max_past_err, max_state_err, xq_byte_diffs, bad);
    return bad;
}

// ============================================================================
// 2. Multi-Seq Copy-on-Commit RO-PLE + Commit Test
// ============================================================================

int test_ple_ro_seqs(g::Stream s) {
    int bad = 0;
    constexpr int n_seqs = 4;
    const int seq_rows[n_seqs] = {6, 8, 5, 7};
    const int seq_keep[n_seqs] = {1, 8, 3, 5};
    const int seq_off[n_seqs] = {0, 6, 14, 19};
    constexpr int total_rows = 26;

    const int channels = 512, conv_k = 4, dil = 3, hlen = (conv_k - 1) * dil;
    auto h_cin = rand_f32(size_t(total_rows) * channels, 2001u, 0.6f);
    auto h_gat = rand_f32(size_t(total_rows) * channels, 2002u, 0.6f);
    auto h_wc = rand_f32(size_t(channels) * conv_k, 2003u, 0.4f);
    auto h_hid0 = rand_f32(size_t(total_rows) * channels, 2004u, 0.5f);

    Buffer d_cin(h_cin), d_gat(h_gat), d_wc(h_wc), d_hid(h_hid0);
    Buffer d_ro_in(size_t(total_rows) * channels * 4u);

    std::vector<float> hist0[n_seqs];
    std::unique_ptr<Buffer> d_hist[n_seqs];
    p::Q4PleRoSeqs segs{};
    segs.n = n_seqs;
    for (int i = 0; i < n_seqs; ++i) {
        hist0[i] = rand_f32(size_t(channels) * hlen, 2100u + uint32_t(i), 0.5f);
        d_hist[i] = std::make_unique<Buffer>(hist0[i]);
        segs.first[i] = seq_off[i];
        segs.rows[i] = seq_rows[i];
        segs.hist[i] = d_hist[i]->as();
    }

    p::q4_ple_conv_res_ro_seqs(d_cin.as(), d_gat.as(), d_wc.as(), segs, d_ro_in.as(), d_hid.as(),
                               channels, conv_k, dil, total_rows, s);
    ck(g::stream_synchronize(s));

    for (int i = 0; i < n_seqs; ++i) {
        auto h_ro = d_hist[i]->read<float>(hist0[i].size());
        if (std::memcmp(h_ro.data(), hist0[i].data(), hist0[i].size() * 4u) != 0) {
            std::printf("FAIL test_ple_ro_seqs: seq %d mutated live hist!\n", i);
            return 1;
        }
    }

    auto got_hid = d_hid.read<float>(h_hid0.size());

    std::vector<float> zero_hist0 = rand_f32(size_t(channels) * hlen, 2999u, 0.5f);
    Buffer d_zero_hist(zero_hist0);
    p::Q4PleCommitItem items[n_seqs + 1]{};
    for (int i = 0; i < n_seqs; ++i) {
        items[i] = {d_hist[i]->as(), d_ro_in.as() + size_t(seq_off[i]) * channels, seq_keep[i], 0};
    }
    items[n_seqs] = {d_zero_hist.as(), d_ro_in.as(), 0, 0};
    p::q4_ple_hist_commit_seqs(items, n_seqs + 1, channels, conv_k, dil, s);
    ck(g::stream_synchronize(s));

    {
        auto zh = d_zero_hist.read<float>(zero_hist0.size());
        if (std::memcmp(zh.data(), zero_hist0.data(), zero_hist0.size() * 4u) != 0) {
            std::printf("FAIL test_ple_ro_seqs: n_keep=0 item mutated hist!\n");
            return 1;
        }
    }

    float max_hid_err = 0.0f, max_hist_err = 0.0f;
    for (int i = 0; i < n_seqs; ++i) {
        const int rows = seq_rows[i];
        const int keep = seq_keep[i];
        const int off = seq_off[i];

        std::vector<float> scin(h_cin.begin() + ptrdiff_t(off) * channels,
                                h_cin.begin() + ptrdiff_t(off + rows) * channels);
        std::vector<float> sgat(h_gat.begin() + ptrdiff_t(off) * channels,
                                h_gat.begin() + ptrdiff_t(off + rows) * channels);
        std::vector<float> shid_full(h_hid0.begin() + ptrdiff_t(off) * channels,
                                     h_hid0.begin() + ptrdiff_t(off + rows) * channels);
        std::vector<float> shid_keep(h_hid0.begin() + ptrdiff_t(off) * channels,
                                     h_hid0.begin() + ptrdiff_t(off + keep) * channels);

        Buffer d_scin(scin), d_sgat(sgat), d_shid_full(shid_full), d_shid_keep(shid_keep);
        Buffer ref_hist_full(hist0[i]), ref_hist_keep(hist0[i]);

        p::q4_ple_conv_res(d_scin.as(), d_sgat.as(), d_wc.as(), ref_hist_full.as(), d_shid_full.as(),
                           channels, conv_k, dil, rows, s);
        p::q4_ple_conv_res(d_scin.as(), d_sgat.as(), d_wc.as(), ref_hist_keep.as(), d_shid_keep.as(),
                           channels, conv_k, dil, keep, s);
        ck(g::stream_synchronize(s));

        auto r_hid = d_shid_full.read<float>(shid_full.size());
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < channels; ++c) {
                const float e = std::fabs(got_hid[size_t(off + t) * channels + c] - r_hid[size_t(t) * channels + c]);
                max_hid_err = std::max(max_hid_err, e);
                if (!std::isfinite(got_hid[size_t(off + t) * channels + c]) || e > 1e-5f) ++bad;
            }
        }

        auto g_hist = d_hist[i]->read<float>(hist0[i].size());
        auto r_hist = ref_hist_keep.read<float>(hist0[i].size());
        for (size_t k = 0; k < r_hist.size(); ++k) {
            const float e = std::fabs(g_hist[k] - r_hist[k]);
            max_hist_err = std::max(max_hist_err, e);
            if (!std::isfinite(g_hist[k]) || e > 1e-6f) ++bad;
        }
    }

    std::printf("[%s] Multi-seq RO-PLE + commit (4 seqs, rows=6,8,5,7 keep=1,8,3,5): "
                "hid=%.2e hist=%.2e bad=%d\n",
                bad ? "FAIL" : "PASS", max_hid_err, max_hist_err, bad);
    return bad;
}

// ============================================================================
// 3. Multi-Slot DFlash2Drafter (copy_slot, reset_slot, context_slot, draft_batch)
// ============================================================================

struct StTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<uint16_t> bf16;
};

void write_synth_dflash2_dir(const std::string& dir, int N, int L, int NH, int NKV, int I, int V, int B,
                             const std::vector<int>& taps) {
    std::filesystem::create_directories(dir);
    std::mt19937 rng(314159u);
    auto make_t = [&](const std::string& name, std::vector<int64_t> shape, float scale, float bias) {
        size_t count = 1;
        for (int64_t d : shape) count *= size_t(d);
        std::uniform_real_distribution<float> dist(-scale, scale);
        StTensor t;
        t.name = name;
        t.shape = std::move(shape);
        t.bf16.resize(count);
        for (size_t i = 0; i < count; ++i) t.bf16[i] = f32_to_bf16(bias + dist(rng));
        return t;
    };

    const int HD = 128;
    const int KS = 2;
    const int GRP = 16;
    const int RANK = 256;
    const int TAP_N = int(taps.size()) * N;
    const int HQ = NH * HD;
    const int KV = NKV * HD;
    const int DYN_R = 2 * KS * (N / GRP);

    std::vector<StTensor> tensors;
    tensors.push_back(make_t("fc.weight", {N, TAP_N}, 0.05f, 0.0f));
    tensors.push_back(make_t("hidden_norm.weight", {N}, 0.1f, 1.0f));
    tensors.push_back(make_t("norm.weight", {N}, 0.1f, 1.0f));
    tensors.push_back(make_t("candidate_selector.hidden_projection.weight", {RANK, N}, 0.05f, 0.0f));
    tensors.push_back(make_t("candidate_selector.predecessor_codebook", {V, RANK}, 0.1f, 0.0f));
    tensors.push_back(make_t("candidate_selector.successor_codebook", {V, RANK}, 0.1f, 0.0f));
    for (int l = 0; l < L; ++l) {
        const std::string pf = "layers." + std::to_string(l) + ".";
        tensors.push_back(make_t(pf + "input_layernorm.weight", {N}, 0.1f, 1.0f));
        tensors.push_back(make_t(pf + "post_attention_layernorm.weight", {N}, 0.1f, 1.0f));
        tensors.push_back(make_t(pf + "self_attn.q_norm.weight", {HD}, 0.1f, 1.0f));
        tensors.push_back(make_t(pf + "self_attn.k_norm.weight", {HD}, 0.1f, 1.0f));
        tensors.push_back(make_t(pf + "attention_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f));
        tensors.push_back(make_t(pf + "mlp_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f));
        tensors.push_back(make_t(pf + "attention_conv.kernel_projection.weight", {DYN_R, N}, 0.05f, 0.0f));
        tensors.push_back(make_t(pf + "mlp_conv.kernel_projection.weight", {DYN_R, N}, 0.05f, 0.0f));
        tensors.push_back(make_t(pf + "self_attn.q_proj.weight", {HQ, N}, 0.05f, 0.0f));
        tensors.push_back(make_t(pf + "self_attn.k_proj.weight", {KV, N}, 0.05f, 0.0f));
        tensors.push_back(make_t(pf + "self_attn.v_proj.weight", {KV, N}, 0.05f, 0.0f));
        tensors.push_back(make_t(pf + "self_attn.o_proj.weight", {N, HQ}, 0.05f, 0.0f));
        tensors.push_back(make_t(pf + "mlp.gate_proj.weight", {I, N}, 0.05f, 0.0f));
        tensors.push_back(make_t(pf + "mlp.up_proj.weight", {I, N}, 0.05f, 0.0f));
        tensors.push_back(make_t(pf + "mlp.down_proj.weight", {N, I}, 0.05f, 0.0f));
    }

    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const uint64_t bytes = uint64_t(t.bf16.size()) * 2u;
        if (i) hdr << ",";
        hdr << "\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) hdr << (d ? "," : "") << t.shape[d];
        hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
        off += bytes;
    }
    hdr << "}";
    std::string hs = hdr.str();
    while ((8 + hs.size()) % 8 != 0) hs.push_back(' ');
    const uint64_t hlen = uint64_t(hs.size());
    {
        std::ofstream f(dir + "/model.safetensors", std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hs.data(), std::streamsize(hs.size()));
        for (const auto& t : tensors) {
            f.write(reinterpret_cast<const char*>(t.bf16.data()), std::streamsize(t.bf16.size() * 2u));
        }
    }

    std::ostringstream cfg;
    cfg << "{\n"
        << "  \"hidden_size\": " << N << ",\n"
        << "  \"vocab_size\": " << V << ",\n"
        << "  \"draft_vocab_size\": " << V << ",\n"
        << "  \"num_hidden_layers\": " << L << ",\n"
        << "  \"intermediate_size\": " << I << ",\n"
        << "  \"rms_norm_eps\": 1e-6,\n"
        << "  \"num_attention_heads\": " << NH << ",\n"
        << "  \"num_key_value_heads\": " << NKV << ",\n"
        << "  \"head_dim\": " << HD << ",\n"
        << "  \"is_causal\": true,\n"
        << "  \"sliding_window\": 2048,\n"
        << "  \"use_sliding_window\": true,\n"
        << "  \"rope_theta\": 10000000.0,\n"
        << "  \"block_size\": " << B << ",\n"
        << "  \"dflash_config\": {\n"
        << "    \"block_size\": " << B << ",\n"
        << "    \"target_layer_ids\": [";
    for (size_t i = 0; i < taps.size(); ++i) cfg << (i ? ", " : "") << taps[i];
    cfg << "],\n"
        << "    \"mask_token_id\": " << (V - 1) << ",\n"
        << "    \"conv_kernel_size\": " << KS << ",\n"
        << "    \"conv_group_size\": " << GRP << ",\n"
        << "    \"selector_rank\": " << RANK << ",\n"
        << "    \"selector_top_k\": 16,\n"
        << "    \"output_multiplier\": 1.0,\n"
        << "    \"final_logit_softcapping\": null\n"
        << "  }\n"
        << "}\n";
    std::ofstream cf(dir + "/config.json");
    cf << cfg.str();
}

int test_dflash2_batch_slots(const std::string& model_dir, p::DFlash2Drafter::WeightQuant quant,
                             bool use_device_embed, const char* tag) {
    using p::DFlash2Drafter;
    int bad = 0;
    const int N = 512, V = 256, B = 8, nd = B - 1, TAP_N = 2 * N;
    constexpr int n_slots = 4;

    auto h_embed = rand_f32(size_t(V) * N, 4001u, 0.4f);
    auto h_head = rand_f32(size_t(V) * N, 4002u, 0.3f);
    Buffer d_embed(h_embed), d_head(h_head);

    auto bind_one = [&](DFlash2Drafter& d) -> bool {
        DFlash2Drafter::LoadOptions opts;
        opts.quant = quant;
        std::string err;
        if (!d.load(model_dir, 0, err, opts)) {
            std::printf("FAIL %s: load: %s\n", tag, err.c_str());
            return false;
        }
        if (use_device_embed) {
            if (!d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err)) {
                std::printf("FAIL %s: bind_device_embed: %s\n", tag, err.c_str());
                return false;
            }
        } else {
            const float* ep = h_embed.data();
            if (!d.bind_host_embed(
                    [ep, N, V](int32_t tok, float* out) {
                        if (tok < 0 || tok >= V) std::memset(out, 0, size_t(N) * 4u);
                        else std::memcpy(out, ep + size_t(tok) * N, size_t(N) * 4u);
                    },
                    err)) {
                std::printf("FAIL %s: bind_host_embed: %s\n", tag, err.c_str());
                return false;
            }
        }
        if (!d.bind_head(d_head.ptr, p::kTypeF32, V, {}, err)) {
            std::printf("FAIL %s: bind_head: %s\n", tag, err.c_str());
            return false;
        }
        return true;
    };

    DFlash2Drafter batched;
    DFlash2Drafter refs[n_slots];
    if (!bind_one(batched)) return 1;
    for (int i = 0; i < n_slots; ++i) {
        if (!bind_one(refs[i])) return 1;
    }

    const size_t vram_before_slots = batched.vram_bytes();
    const int pref_len = 12;
    auto h_pref = rand_f32(size_t(pref_len) * TAP_N, 4100u, 0.5f);
    Buffer d_pref(h_pref);
    std::string err;
    if (!batched.context_slot(0, d_pref.as(), pref_len, 0, err)) {
        std::printf("FAIL %s: context_slot(0): %s\n", tag, err.c_str());
        return 1;
    }
    for (int i = 0; i < n_slots; ++i) {
        if (!refs[i].context(d_pref.as(), pref_len, 0, err)) {
            std::printf("FAIL %s: ref[%d].context: %s\n", tag, i, err.c_str());
            return 1;
        }
    }
    for (int i = 1; i < n_slots; ++i) {
        if (!batched.copy_slot(0, i, err)) {
            std::printf("FAIL %s: copy_slot(0 -> %d): %s\n", tag, i, err.c_str());
            return 1;
        }
    }
    const size_t vram_after_slots = batched.vram_bytes();
    if (vram_after_slots <= vram_before_slots) {
        std::printf("FAIL %s: expected lazy slot VRAM growth (%zu -> %zu)\n", tag, vram_before_slots, vram_after_slots);
        ++bad;
    }

    float* landing = batched.batch_landing(err);
    if (!landing || batched.batch_landing_rows() != 32) {
        std::printf("FAIL %s: batch_landing: %s\n", tag, err.c_str());
        return 1;
    }

    float max_prob_err = 0.0f;
    int tok_mismatches = 0;

    auto run_round = [&](const char* rname, const int n_new[n_slots], const int row_off[n_slots],
                         const int64_t pos0[n_slots], const int32_t anchors[n_slots], uint32_t seed) {
        std::vector<float> h_land(size_t(32) * TAP_N, 0.0f);
        std::vector<float> per_slot_taps[n_slots];
        for (int i = 0; i < n_slots; ++i) {
            if (n_new[i] > 0) {
                per_slot_taps[i] = rand_f32(size_t(n_new[i]) * TAP_N, seed + uint32_t(i) * 17u, 0.5f);
                std::memcpy(h_land.data() + size_t(row_off[i]) * TAP_N, per_slot_taps[i].data(),
                            per_slot_taps[i].size() * 4u);
            }
        }
        ck(g::memcpy_sync(landing, h_land.data(), h_land.size() * 4u, g::kHostToDevice));

        DFlash2Drafter::BatchSlotReq reqs[n_slots]{};
        for (int i = 0; i < n_slots; ++i) {
            reqs[i].slot = i;
            reqs[i].row_off = row_off[i];
            reqs[i].n_new = n_new[i];
            reqs[i].pos0 = pos0[i];
            reqs[i].anchor = anchors[i];
        }
        int32_t b_toks[n_slots * nd]{};
        float b_probs[n_slots * nd]{};
        if (!batched.draft_batch(landing, reqs, n_slots, b_toks, b_probs, nd, err)) {
            std::printf("FAIL %s (%s): draft_batch: %s\n", tag, rname, err.c_str());
            ++bad;
            return;
        }

        for (int i = 0; i < n_slots; ++i) {
            std::unique_ptr<Buffer> d_st;
            if (n_new[i] > 0) d_st = std::make_unique<Buffer>(per_slot_taps[i]);
            int32_t r_toks[nd]{};
            float r_probs[nd]{};
            if (!refs[i].draft(d_st ? d_st->as() : nullptr, n_new[i], pos0[i], anchors[i], r_toks, r_probs, err)) {
                std::printf("FAIL %s (%s): ref[%d].draft: %s\n", tag, rname, i, err.c_str());
                ++bad;
                return;
            }
            for (int j = 0; j < nd; ++j) {
                const int32_t gt = b_toks[i * nd + j];
                const int32_t rt = r_toks[j];
                const float pe = std::fabs(b_probs[i * nd + j] - r_probs[j]);
                max_prob_err = std::max(max_prob_err, pe);
                if (gt != rt) {
                    ++tok_mismatches;
                    ++bad;
                    if (tok_mismatches <= 8) {
                        std::printf("  MISMATCH %s (%s) slot=%d j=%d got=%d (p=%.6f) ref=%d (p=%.6f)\n",
                                    tag, rname, i, j, gt, b_probs[i * nd + j], rt, r_probs[j]);
                    }
                }
                if (!std::isfinite(b_probs[i * nd + j]) || pe > 1e-4f) ++bad;
            }
        }
    };

    {
        const int n_new[n_slots] = {1, 5, 3, 7};
        const int row_off[n_slots] = {10, 0, 12, 16};
        const int64_t pos0[n_slots] = {12, 12, 12, 12};
        const int32_t anchors[n_slots] = {17, 42, 99, 203};
        run_round("r1_mixed_1_5_3_7", n_new, row_off, pos0, anchors, 4200u);
    }
    {
        const int n_new[n_slots] = {4, 0, 6, 2};
        const int row_off[n_slots] = {0, 0, 4, 10};
        const int64_t pos0[n_slots] = {13, 17, 15, 19};
        const int32_t anchors[n_slots] = {55, 81, 134, 22};
        run_round("r2_mixed_4_0_6_2", n_new, row_off, pos0, anchors, 4300u);
    }
    {
        batched.reset_slot(2);
        refs[2].reset();
        auto fresh2 = rand_f32(size_t(5) * TAP_N, 4400u, 0.5f);
        Buffer d_fresh2(fresh2);
        if (!batched.context_slot(2, d_fresh2.as(), 5, 0, err) || !refs[2].context(d_fresh2.as(), 5, 0, err)) {
            std::printf("FAIL %s: slot 2 reset+reseed: %s\n", tag, err.c_str());
            return 1;
        }
        const int n_new[n_slots] = {2, 3, 1, 2};
        const int row_off[n_slots] = {0, 2, 5, 6};
        const int64_t pos0[n_slots] = {17, 17, 5, 21};
        const int32_t anchors[n_slots] = {11, 77, 188, 240};
        run_round("r3_after_reset_slot2", n_new, row_off, pos0, anchors, 4500u);
    }
    {
        auto solo_taps = rand_f32(size_t(3) * TAP_N, 4600u, 0.5f);
        Buffer d_solo(solo_taps);
        int32_t gt[nd]{}, rt[nd]{};
        float gp[nd]{}, rp[nd]{};
        if (!batched.draft_slot(1, d_solo.as(), 3, 20, 63, gt, gp, err) ||
            !refs[1].draft(d_solo.as(), 3, 20, 63, rt, rp, err)) {
            std::printf("FAIL %s: draft_slot(1): %s\n", tag, err.c_str());
            return 1;
        }
        for (int j = 0; j < nd; ++j) {
            const float pe = std::fabs(gp[j] - rp[j]);
            max_prob_err = std::max(max_prob_err, pe);
            if (gt[j] != rt[j]) { ++tok_mismatches; ++bad; }
            if (!std::isfinite(gp[j]) || pe > 1e-4f) ++bad;
        }
    }

    std::printf("[%s] DFlash2 multi-slot %s: tok_mismatches=%d max_prob_err=%.2e bad=%d\n",
                bad ? "FAIL" : "PASS", tag, tok_mismatches, max_prob_err, bad);
    return bad;
}

// ============================================================================
// 4. draft_batch() Metal Graph Capture ON vs OFF Parity + LRU + Reset/Copy
// ============================================================================

int test_dflash2_batch_graphs(const std::string& model_dir, bool use_device_embed, const char* tag) {
    using p::DFlash2Drafter;
    int bad = 0;
    const int N = 512, V = 256, B = 8, nd = B - 1, TAP_N = 2 * N;

    auto h_embed = rand_f32(size_t(V) * N, 5001u, 0.4f);
    auto h_head_f32 = rand_f32(size_t(V) * N, 5002u, 0.3f);
    const size_t q6_bytes = strata::kernels::native_mmvq_weight_bytes(14, N, V);
    std::vector<uint8_t> h_head_q6(q6_bytes);
    ggml_quantize_init(GGML_TYPE_Q6_K);
    std::vector<float> imatrix(size_t(N), 1.0f);
    ggml_quantize_chunk(GGML_TYPE_Q6_K, h_head_f32.data(), h_head_q6.data(), 0, V, N, imatrix.data());

    Buffer d_embed(h_embed);
    Buffer d_head_q6(q6_bytes);
    d_head_q6.put(h_head_q6.data(), q6_bytes);

    auto bind_one = [&](DFlash2Drafter& d, bool graphs_on) -> bool {
        DFlash2Drafter::LoadOptions opts;
        opts.quant = DFlash2Drafter::WeightQuant::kQ4_0;
        std::string err;
        if (!d.load(model_dir, 0, err, opts)) {
            std::printf("FAIL %s: load: %s\n", tag, err.c_str());
            return false;
        }
        d.set_graphs_enabled(graphs_on);
        if (use_device_embed) {
            if (!d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err)) {
                std::printf("FAIL %s: bind_device_embed: %s\n", tag, err.c_str());
                return false;
            }
        } else {
            const float* ep = h_embed.data();
            if (!d.bind_host_embed(
                    [ep, N, V](int32_t tok, float* out) {
                        if (tok < 0 || tok >= V) std::memset(out, 0, size_t(N) * 4u);
                        else std::memcpy(out, ep + size_t(tok) * N, size_t(N) * 4u);
                    },
                    err)) {
                std::printf("FAIL %s: bind_host_embed: %s\n", tag, err.c_str());
                return false;
            }
        }
        if (!d.bind_head(d_head_q6.ptr, 14u, V, {}, err)) {
            std::printf("FAIL %s: bind_head Q6_K: %s\n", tag, err.c_str());
            return false;
        }
        return true;
    };

    DFlash2Drafter g_on, g_off;
    if (!bind_one(g_on, true) || !bind_one(g_off, false)) return 1;

    std::string err;
    const int pref_len = 10;
    auto h_pref = rand_f32(size_t(pref_len) * TAP_N, 5100u, 0.5f);
    Buffer d_pref(h_pref);
    if (!g_on.context_slot(0, d_pref.as(), pref_len, 0, err) ||
        !g_off.context_slot(0, d_pref.as(), pref_len, 0, err)) {
        std::printf("FAIL %s: context_slot(0): %s\n", tag, err.c_str());
        return 1;
    }
    for (int s = 1; s <= 4; ++s) {
        if (!g_on.copy_slot(0, s, err) || !g_off.copy_slot(0, s, err)) {
            std::printf("FAIL %s: copy_slot(0 -> %d): %s\n", tag, s, err.c_str());
            return 1;
        }
    }

    float* land_on = g_on.batch_landing(err);
    float* land_off = g_off.batch_landing(err);
    if (!land_on || !land_off) {
        std::printf("FAIL %s: batch_landing: %s\n", tag, err.c_str());
        return 1;
    }

    int64_t slot_pos[5] = {pref_len, pref_len, pref_len, pref_len, pref_len};
    float max_prob_err = 0.0f;
    int tok_mismatches = 0;

    auto compare_call = [&](const char* rname, const std::vector<int>& slots, const std::vector<int>& n_news,
                            const std::vector<int32_t>& anchors, uint32_t seed) {
        const int nr = int(slots.size());
        std::vector<float> h_land(size_t(32) * TAP_N, 0.0f);
        std::vector<DFlash2Drafter::BatchSlotReq> reqs(static_cast<size_t>(nr));
        int off = 0;
        for (int i = 0; i < nr; ++i) {
            reqs[size_t(i)].slot = slots[size_t(i)];
            reqs[size_t(i)].row_off = off;
            reqs[size_t(i)].n_new = n_news[size_t(i)];
            reqs[size_t(i)].pos0 = slot_pos[slots[size_t(i)]];
            reqs[size_t(i)].anchor = anchors[size_t(i)];
            if (n_news[size_t(i)] > 0) {
                auto t = rand_f32(size_t(n_news[size_t(i)]) * TAP_N, seed + uint32_t(i) * 31u, 0.5f);
                std::memcpy(h_land.data() + size_t(off) * TAP_N, t.data(), t.size() * 4u);
                off += n_news[size_t(i)];
            }
            slot_pos[slots[size_t(i)]] += n_news[size_t(i)];
        }
        ck(g::memcpy_sync(land_on, h_land.data(), h_land.size() * 4u, g::kHostToDevice));
        ck(g::memcpy_sync(land_off, h_land.data(), h_land.size() * 4u, g::kHostToDevice));

        std::vector<int32_t> ton(size_t(nr * nd), 0), toff(size_t(nr * nd), 0);
        std::vector<float> pon(size_t(nr * nd), 0.0f), poff(size_t(nr * nd), 0.0f);
        if (!g_on.draft_batch(land_on, reqs.data(), nr, ton.data(), pon.data(), nd, err)) {
            std::printf("FAIL %s (%s) graph-on: %s\n", tag, rname, err.c_str());
            ++bad;
            return;
        }
        if (!g_off.draft_batch(land_off, reqs.data(), nr, toff.data(), poff.data(), nd, err)) {
            std::printf("FAIL %s (%s) graph-off: %s\n", tag, rname, err.c_str());
            ++bad;
            return;
        }
        for (int i = 0; i < nr * nd; ++i) {
            const float pe = std::fabs(pon[size_t(i)] - poff[size_t(i)]);
            max_prob_err = std::max(max_prob_err, pe);
            if (ton[size_t(i)] != toff[size_t(i)]) {
                ++tok_mismatches;
                ++bad;
                if (tok_mismatches <= 8) {
                    std::printf("  MISMATCH %s (%s) idx=%d on=%d (%.6f) off=%d (%.6f)\n",
                                tag, rname, i, ton[size_t(i)], pon[size_t(i)], toff[size_t(i)], poff[size_t(i)]);
                }
            }
            if (!std::isfinite(pon[size_t(i)]) || pe > 1e-6f) ++bad;
        }
    };

    const double cap_before = g_on.ms_capture;
    compare_call("tuple1234_capture", {1, 2, 3, 4}, {2, 5, 1, 4}, {11, 22, 33, 44}, 5200u);
    const double cap_after1 = g_on.ms_capture;
    compare_call("tuple1234_replay1", {1, 2, 3, 4}, {0, 3, 6, 2}, {55, 66, 77, 88}, 5300u);
    compare_call("tuple1234_replay2", {1, 2, 3, 4}, {4, 1, 0, 3}, {99, 101, 102, 103}, 5400u);
    const double cap_after3 = g_on.ms_capture;
    if (cap_after1 <= cap_before || cap_after3 != cap_after1 || g_off.ms_capture != 0.0) {
        std::printf("FAIL %s: expected capture once then cache hits (on: %.3f -> %.3f -> %.3f, off: %.3f)\n",
                    tag, cap_before, cap_after1, cap_after3, g_off.ms_capture);
        ++bad;
    }

    compare_call("sub_1_2", {1, 2}, {3, 1}, {15, 25}, 5500u);
    compare_call("sub_1_2_3_4_hit", {1, 2, 3, 4}, {1, 2, 3, 1}, {35, 45, 55, 65}, 5510u);
    compare_call("sub_2_4", {2, 4}, {2, 4}, {75, 85}, 5520u);
    compare_call("sub_1_3", {1, 3}, {1, 2}, {95, 105}, 5530u);
    compare_call("sub_3_4", {3, 4}, {0, 3}, {115, 125}, 5540u);
    compare_call("sub_1_2_3", {1, 2, 3}, {2, 1, 2}, {135, 145, 155}, 5550u);
    compare_call("sub_2_3_4", {2, 3, 4}, {1, 0, 2}, {165, 175, 185}, 5560u);
    compare_call("sub_1_2_4", {1, 2, 4}, {3, 2, 1}, {195, 205, 215}, 5570u);
    compare_call("sub_1_3_4", {1, 3, 4}, {1, 1, 1}, {225, 235, 245}, 5580u);
    compare_call("sub_1_2_again", {1, 2}, {2, 0}, {14, 24}, 5590u);
    compare_call("sub_1_2_3_4_again", {1, 2, 3, 4}, {1, 1, 1, 1}, {34, 44, 54, 64}, 5600u);

    g_on.reset_slot(2);
    g_off.reset_slot(2);
    slot_pos[2] = 0;
    {
        auto fresh2 = rand_f32(size_t(4) * TAP_N, 5700u, 0.5f);
        Buffer d_fresh2(fresh2);
        if (!g_on.context_slot(2, d_fresh2.as(), 4, 0, err) ||
            !g_off.context_slot(2, d_fresh2.as(), 4, 0, err)) {
            std::printf("FAIL %s: post-reset context_slot(2): %s\n", tag, err.c_str());
            return 1;
        }
        slot_pos[2] = 4;
    }
    compare_call("after_reset_slot2", {1, 2, 3, 4}, {2, 1, 3, 0}, {19, 29, 39, 49}, 5710u);

    if (!g_on.copy_slot(0, 2, err) || !g_off.copy_slot(0, 2, err)) {
        std::printf("FAIL %s: copy_slot(0, 2): %s\n", tag, err.c_str());
        return 1;
    }
    slot_pos[2] = slot_pos[0];
    compare_call("after_copy_slot0_to_2", {1, 2, 3, 4}, {1, 3, 0, 2}, {59, 69, 79, 89}, 5720u);

    if (use_device_embed) {
        if (!g_on.context_async(d_pref.as(), 2, slot_pos[0], err)) {
            std::printf("FAIL %s: context_async before rebind: %s\n", tag, err.c_str());
            ++bad;
        }
        if (!g_on.bind_embed_fn(
                [](const int32_t*, int, float*, void*) { throw std::runtime_error("injected embed fail"); }, err)) {
            std::printf("FAIL %s: bind_embed_fn: %s\n", tag, err.c_str());
            ++bad;
        }
        DFlash2Drafter::BatchSlotReq fail_reqs[2]{};
        fail_reqs[0] = {1, 0, 2, slot_pos[1], 17};
        fail_reqs[1] = {2, 2, 2, slot_pos[2], 27};
        std::vector<int32_t> ftoks(size_t(2 * nd), 0);
        std::vector<float> fprobs(size_t(2 * nd), 0.0f);
        std::string ferr;
        const bool ok_fail = g_on.draft_batch(land_on, fail_reqs, 2, ftoks.data(), fprobs.data(), nd, ferr);
        if (ok_fail || ferr.find("injected embed fail") == std::string::npos) {
            std::printf("FAIL %s: expected injected Step-B failure, got ok=%d err='%s'\n", tag, int(ok_fail),
                        ferr.c_str());
            ++bad;
        }
        if (!g_on.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) ||
            !g_on.bind_head(d_head_q6.ptr, 14u, V, {}, err)) {
            std::printf("FAIL %s: rebind after error: %s\n", tag, err.c_str());
            ++bad;
        }
        g_on.reset_slot(0);
        g_off.reset_slot(0);
        if (!g_on.context_slot(0, d_pref.as(), pref_len, 0, err) ||
            !g_off.context_slot(0, d_pref.as(), pref_len, 0, err)) {
            std::printf("FAIL %s: post-rebind context_slot(0): %s\n", tag, err.c_str());
            ++bad;
        }
        for (int s = 1; s <= 4; ++s) {
            if (!g_on.copy_slot(0, s, err) || !g_off.copy_slot(0, s, err)) {
                std::printf("FAIL %s: post-rebind copy_slot(0 -> %d): %s\n", tag, s, err.c_str());
                ++bad;
            }
            slot_pos[s] = pref_len;
        }
        slot_pos[0] = pref_len;
        compare_call("after_rebind_and_error_recovery", {1, 2, 3, 4}, {2, 1, 3, 1}, {61, 71, 81, 91}, 5800u);
    }

    std::printf("[%s] DFlash2 batch graphs ON vs OFF (%s, Q6_K head): tok_mismatches=%d max_prob_err=%.2e bad=%d\n",
                bad ? "FAIL" : "PASS", tag, tok_mismatches, max_prob_err, bad);
    return bad;
}

// ============================================================================
// 5. draft_batch() Step C Head Fusion Parity: head_indexed=true (curated draft_vocab)
//    AND head_indexed=false (full vocab) across Q8_0 and Q6_K LM heads
// ============================================================================

int test_dflash2_batch_head_indexed(const std::string& model_dir) {
    using p::DFlash2Drafter;
    int bad = 0;
    const int N = 512, V = 256, B = 8, nd = B - 1, TAP_N = 2 * N;

    auto h_embed = rand_f32(size_t(V) * N, 6001u, 0.4f);
    auto h_head_f32 = rand_f32(size_t(V) * N, 6002u, 0.35f);
    Buffer d_embed(h_embed);

    std::vector<int32_t> curated_vocab;
    curated_vocab.reserve(96);
    for (int i = 0; i < 96; ++i) curated_vocab.push_back((i * 5 + 3) % V);
    std::sort(curated_vocab.begin(), curated_vocab.end());
    curated_vocab.erase(std::unique(curated_vocab.begin(), curated_vocab.end()), curated_vocab.end());

    struct HeadCase {
        const char* name;
        ggml_type gtype;
        uint32_t ptype;
        bool use_dvocab;
    };
    const HeadCase cases[] = {
        {"q8_0_indexed",    GGML_TYPE_Q8_0,  8u, true},
        {"q8_0_full_vocab", GGML_TYPE_Q8_0,  8u, false},
        {"q6_k_indexed",    GGML_TYPE_Q6_K, 14u, true},
        {"q6_k_full_vocab", GGML_TYPE_Q6_K, 14u, false},
    };

    for (const auto& hc : cases) {
        const size_t w_bytes = strata::kernels::native_mmvq_weight_bytes(int(hc.ptype), N, V);
        std::vector<uint8_t> h_w(w_bytes);
        ggml_quantize_init(hc.gtype);
        std::vector<float> imat(size_t(N), 1.0f);
        ggml_quantize_chunk(hc.gtype, h_head_f32.data(), h_w.data(), 0, V, N, imat.data());
        Buffer d_w(w_bytes);
        d_w.put(h_w.data(), w_bytes);

        const std::vector<int32_t> dvocab = hc.use_dvocab ? curated_vocab : std::vector<int32_t>{};
        auto setup_one = [&](DFlash2Drafter& d, bool graphs_on) -> bool {
            DFlash2Drafter::LoadOptions opts;
            opts.quant = DFlash2Drafter::WeightQuant::kQ4_0;
            std::string err;
            if (!d.load(model_dir, 0, err, opts)) {
                std::printf("FAIL %s: load: %s\n", hc.name, err.c_str());
                return false;
            }
            d.set_graphs_enabled(graphs_on);
            if (!d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err)) {
                std::printf("FAIL %s: bind_device_embed: %s\n", hc.name, err.c_str());
                return false;
            }
            if (!d.bind_head(d_w.ptr, hc.ptype, V, dvocab, err)) {
                std::printf("FAIL %s: bind_head: %s\n", hc.name, err.c_str());
                return false;
            }
            return true;
        };

        DFlash2Drafter b_on, b_off;
        std::vector<DFlash2Drafter> refs(3);
        if (!setup_one(b_on, true) || !setup_one(b_off, false)) {
            ++bad;
            continue;
        }
        bool ok_refs = true;
        for (int i = 0; i < 3; ++i) ok_refs = ok_refs && setup_one(refs[size_t(i)], false);
        if (!ok_refs) {
            ++bad;
            continue;
        }

        std::string err;
        const int pref_len = 8;
        auto h_pref = rand_f32(size_t(pref_len) * TAP_N, 6100u, 0.5f);
        Buffer d_pref(h_pref);
        if (!b_on.context_slot(0, d_pref.as(), pref_len, 0, err) ||
            !b_off.context_slot(0, d_pref.as(), pref_len, 0, err)) {
            std::printf("FAIL %s: context_slot(0): %s\n", hc.name, err.c_str());
            ++bad;
            continue;
        }
        for (int i = 0; i < 3; ++i) {
            const int slot = i + 1;
            if (!b_on.copy_slot(0, slot, err) || !b_off.copy_slot(0, slot, err) ||
                !refs[size_t(i)].context(d_pref.as(), pref_len, 0, err)) {
                std::printf("FAIL %s: copy/context slot %d: %s\n", hc.name, slot, err.c_str());
                ++bad;
                ok_refs = false;
                break;
            }
        }
        if (!ok_refs) continue;

        float* land_on = b_on.batch_landing(err);
        float* land_off = b_off.batch_landing(err);
        if (!land_on || !land_off) {
            std::printf("FAIL %s: batch_landing: %s\n", hc.name, err.c_str());
            ++bad;
            continue;
        }

        int64_t pos[3] = {pref_len, pref_len, pref_len};
        int tok_mismatch = 0;
        float max_perr = 0.0f;
        const int rounds_nnew[2][3] = {{2, 4, 1}, {3, 0, 2}};
        const int32_t rounds_anc[2][3] = {{13, 37, 73}, {19, 43, 89}};
        for (int rd = 0; rd < 2; ++rd) {
            std::vector<float> h_land(size_t(32) * TAP_N, 0.0f);
            DFlash2Drafter::BatchSlotReq reqs[3]{};
            int off = 0;
            std::vector<std::vector<float>> ref_taps(3);
            for (int i = 0; i < 3; ++i) {
                const int nn = rounds_nnew[rd][i];
                reqs[i] = {i + 1, off, nn, pos[i], rounds_anc[rd][i]};
                if (nn > 0) {
                    ref_taps[size_t(i)] = rand_f32(size_t(nn) * TAP_N, 6200u + uint32_t(rd * 100 + i * 17), 0.5f);
                    std::memcpy(h_land.data() + size_t(off) * TAP_N, ref_taps[size_t(i)].data(),
                                ref_taps[size_t(i)].size() * 4u);
                    off += nn;
                }
            }
            ck(g::memcpy_sync(land_on, h_land.data(), h_land.size() * 4u, g::kHostToDevice));
            ck(g::memcpy_sync(land_off, h_land.data(), h_land.size() * 4u, g::kHostToDevice));

            std::vector<int32_t> ton(size_t(3 * nd), 0), toff(size_t(3 * nd), 0);
            std::vector<float> pon(size_t(3 * nd), 0.0f), poff(size_t(3 * nd), 0.0f);
            if (!b_on.draft_batch(land_on, reqs, 3, ton.data(), pon.data(), nd, err) ||
                !b_off.draft_batch(land_off, reqs, 3, toff.data(), poff.data(), nd, err)) {
                std::printf("FAIL %s rd=%d draft_batch: %s\n", hc.name, rd, err.c_str());
                ++bad;
                break;
            }
            for (int i = 0; i < 3; ++i) {
                std::vector<int32_t> rt(size_t(nd), 0);
                std::vector<float> rp(size_t(nd), 0.0f);
                Buffer dtap(std::max<size_t>(ref_taps[size_t(i)].size(), 1u) * 4u);
                if (!ref_taps[size_t(i)].empty())
                    dtap.put(ref_taps[size_t(i)].data(), ref_taps[size_t(i)].size() * 4u);
                if (!refs[size_t(i)].draft(ref_taps[size_t(i)].empty() ? nullptr : dtap.as(),
                                           rounds_nnew[rd][i], pos[i], rounds_anc[rd][i],
                                           rt.data(), rp.data(), err)) {
                    std::printf("FAIL %s rd=%d ref[%d] draft: %s\n", hc.name, rd, i, err.c_str());
                    ++bad;
                    break;
                }
                pos[i] += rounds_nnew[rd][i];
                for (int j = 0; j < nd; ++j) {
                    const size_t idx = size_t(i * nd + j);
                    const float pe_g = std::fabs(pon[idx] - poff[idx]);
                    const float pe_r = std::fabs(pon[idx] - rp[size_t(j)]);
                    max_perr = std::max({max_perr, pe_g, pe_r});
                    if (ton[idx] != toff[idx] || ton[idx] != rt[size_t(j)]) {
                        ++tok_mismatch;
                        ++bad;
                        if (tok_mismatch <= 6) {
                            std::printf("  MISMATCH %s rd=%d s=%d j=%d on=%d off=%d ref=%d\n",
                                        hc.name, rd, i + 1, j, ton[idx], toff[idx], rt[size_t(j)]);
                        }
                    }
                    if (!std::isfinite(pon[idx]) || pe_g > 1e-6f || pe_r > 1e-4f) ++bad;
                    if (hc.use_dvocab && !std::binary_search(curated_vocab.begin(), curated_vocab.end(), ton[idx])) {
                        std::printf("  OUT-OF-VOCAB %s tok=%d not in curated draft_vocab\n", hc.name, ton[idx]);
                        ++bad;
                    }
                }
            }
        }
        std::printf("[%s] DFlash2 batch Step C %s: tok_mismatch=%d max_perr=%.2e\n",
                    (tok_mismatch == 0 && max_perr <= 1e-4f) ? "PASS" : "FAIL", hc.name, tok_mismatch, max_perr);
    }
    return bad;
}

// ============================================================================
// 6. STRATA_POLY_DF2_KV_FP16=1 vs =0 VRAM & Parity
// ============================================================================

int test_dflash2_kv_fp16_parity(const std::string& model_dir) {
    using p::DFlash2Drafter;
    int bad = 0;
    const int N = 512, V = 256, TAP_N = 2 * N;
    auto h_embed = rand_f32(size_t(V) * N, 7001u, 0.4f);
    auto h_head = rand_f32(size_t(V) * N, 7002u, 0.3f);
    Buffer d_embed(h_embed), d_head(h_head);

    auto setup = [&](DFlash2Drafter& d, const char* kv_fp16_val) -> bool {
        ScopedEnv e("STRATA_POLY_DF2_KV_FP16", kv_fp16_val);
        DFlash2Drafter::LoadOptions opts;
        opts.quant = DFlash2Drafter::WeightQuant::kBF16;
        std::string err;
        if (!d.load(model_dir, 0, err, opts)) {
            std::printf("FAIL kv_fp16=%s load: %s\n", kv_fp16_val, err.c_str());
            return false;
        }
        d.set_graphs_enabled(true);
        if (!d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) ||
            !d.bind_head(d_head.ptr, p::kTypeF32, V, {}, err) ||
            !d.prepare(nullptr, err)) {
            std::printf("FAIL kv_fp16=%s bind/prepare: %s\n", kv_fp16_val, err.c_str());
            return false;
        }
        return true;
    };

    DFlash2Drafter d_f16, d_f32;
    if (!setup(d_f16, "1") || !setup(d_f32, "0")) return 1;

    const uint64_t vram0_f16 = d_f16.vram_bytes();
    const uint64_t vram0_f32 = d_f32.vram_bytes();
    if (vram0_f16 >= vram0_f32) {
        std::printf("FAIL kv_fp16 vram(slot0): f16=%llu >= f32=%llu\n",
                    (unsigned long long) vram0_f16, (unsigned long long) vram0_f32);
        ++bad;
    }

    std::string err;
    const int pref_len = 24;
    auto h_pref = rand_f32(size_t(pref_len) * TAP_N, 7100u, 0.5f);
    Buffer d_pref(h_pref);
    if (!d_f16.context_slot(0, d_pref.as(), pref_len, 0, err) ||
        !d_f32.context_slot(0, d_pref.as(), pref_len, 0, err)) {
        std::printf("FAIL kv_fp16 context_slot: %s\n", err.c_str());
        return bad + 1;
    }
    for (int slot = 1; slot <= 3; ++slot) {
        if (!d_f16.copy_slot(0, slot, err) || !d_f32.copy_slot(0, slot, err)) {
            std::printf("FAIL kv_fp16 copy_slot(%d): %s\n", slot, err.c_str());
            return bad + 1;
        }
    }
    const uint64_t vram4_f16 = d_f16.vram_bytes();
    const uint64_t vram4_f32 = d_f32.vram_bytes();
    const uint64_t saved_bytes = vram4_f32 > vram4_f16 ? (vram4_f32 - vram4_f16) : 0;
    const uint64_t expect_saved = 4ULL * 2ULL * 2ULL * uint64_t(DFlash2Drafter::kRing) * 1ULL * 128ULL * 2ULL;
    if (saved_bytes != expect_saved) {
        std::printf("FAIL kv_fp16 vram(4 slots): saved=%llu expected=%llu (f16=%llu f32=%llu)\n",
                    (unsigned long long) saved_bytes, (unsigned long long) expect_saved,
                    (unsigned long long) vram4_f16, (unsigned long long) vram4_f32);
        ++bad;
    }

    const int nd = d_f16.block_size() - 1;
    int tok_mismatch = 0;
    float max_perr = 0.0f;
    {
        auto h_t = rand_f32(size_t(4) * TAP_N, 7200u, 0.5f);
        Buffer d_t(h_t);
        std::vector<int32_t> t16(size_t(nd), 0), t32(size_t(nd), 0);
        std::vector<float> p16(size_t(nd), 0.0f), p32(size_t(nd), 0.0f);
        if (!d_f16.draft(d_t.as(), 4, pref_len, 42, t16.data(), p16.data(), err) ||
            !d_f32.draft(d_t.as(), 4, pref_len, 42, t32.data(), p32.data(), err)) {
            std::printf("FAIL kv_fp16 solo draft: %s\n", err.c_str());
            return bad + 1;
        }
        for (int j = 0; j < nd; ++j) {
            const float pe = std::fabs(p16[size_t(j)] - p32[size_t(j)]);
            max_perr = std::max(max_perr, pe);
            if (t16[size_t(j)] != t32[size_t(j)] || pe > 1e-3f) {
                std::printf("  [solo j=%d] t16=%d p16=%.6f vs t32=%d p32=%.6f (diff=%.2e)\n",
                            j, t16[size_t(j)], p16[size_t(j)], t32[size_t(j)], p32[size_t(j)], pe);
            }
            if (t16[size_t(j)] != t32[size_t(j)]) ++tok_mismatch;
        }
    }
    {
        float* land16 = d_f16.batch_landing(err);
        float* land32 = d_f32.batch_landing(err);
        if (!land16 || !land32) {
            std::printf("FAIL kv_fp16 batch_landing: %s\n", err.c_str());
            return bad + 1;
        }
        int64_t pos[3] = {pref_len, pref_len, pref_len};
        const int rounds_nnew[2][3] = {{3, 1, 5}, {2, 4, 0}};
        const int32_t rounds_anc[2][3] = {{11, 29, 61}, {17, 31, 79}};
        for (int rd = 0; rd < 2; ++rd) {
            std::vector<float> h_land(size_t(32) * TAP_N, 0.0f);
            DFlash2Drafter::BatchSlotReq reqs[3]{};
            int off = 0;
            for (int i = 0; i < 3; ++i) {
                const int nn = rounds_nnew[rd][i];
                reqs[i] = {i + 1, off, nn, pos[i], rounds_anc[rd][i]};
                if (nn > 0) {
                    auto ht = rand_f32(size_t(nn) * TAP_N, 7300u + uint32_t(rd * 100 + i * 19), 0.5f);
                    std::memcpy(h_land.data() + size_t(off) * TAP_N, ht.data(), ht.size() * 4u);
                    off += nn;
                }
                pos[i] += nn;
            }
            ck(g::memcpy_sync(land16, h_land.data(), h_land.size() * 4u, g::kHostToDevice));
            ck(g::memcpy_sync(land32, h_land.data(), h_land.size() * 4u, g::kHostToDevice));
            std::vector<int32_t> t16(size_t(3 * nd), 0), t32(size_t(3 * nd), 0);
            std::vector<float> p16(size_t(3 * nd), 0.0f), p32(size_t(3 * nd), 0.0f);
            if (!d_f16.draft_batch(land16, reqs, 3, t16.data(), p16.data(), nd, err) ||
                !d_f32.draft_batch(land32, reqs, 3, t32.data(), p32.data(), nd, err)) {
                std::printf("FAIL kv_fp16 rd=%d draft_batch: %s\n", rd, err.c_str());
                return bad + 1;
            }
            for (size_t idx = 0; idx < t16.size(); ++idx) {
                const float pe = std::fabs(p16[idx] - p32[idx]);
                max_perr = std::max(max_perr, pe);
                if (!std::isfinite(p16[idx]) || pe > 1e-3f) {
                    if (bad < 8) {
                        std::printf("  [batch rd=%d idx=%zu] t16=%d p16=%.6f vs t32=%d p32=%.6f (diff=%.2e)\n",
                                    rd, idx, t16[idx], p16[idx], t32[idx], p32[idx], pe);
                    }
                    ++bad;
                }
                if (t16[idx] != t32[idx]) ++tok_mismatch;
            }
        }
    }
    if (tok_mismatch > 0) ++bad;
    std::printf("[%s] DFlash2 KV FP16 vs FP32 parity: tok_mismatch=%d max_perr=%.2e vram_saved=%llu B\n",
                bad == 0 ? "PASS" : "FAIL", tok_mismatch, max_perr, (unsigned long long) saved_bytes);
    return bad;
}

// ============================================================================
// 7. Batched Block-Tiled FP16 Attention (df2_attn_part_batch_f16 + merge_batch)
// ============================================================================

int test_df2_attn_batch_f16_parity(g::Stream s) {
    namespace md = strata::poly::metal_detail;
    int bad = 0;
    constexpr int kHd = 128;
    constexpr int kRing = p::DFlash2Drafter::kRing;
    constexpr int kMaxAttnChunks = 33;
    constexpr int kWin = 2048;

    const int s_positions[] = {0, 1, 7, 63, 64, 65, 2047, 2048, 2063, 2064, 2065, 4096, 32768};
    constexpr int n_spos = int(std::size(s_positions));

    struct GeomCase {
        const char* name;
        int n_heads;
        int n_kv;
        int n_blk;
    };
    const GeomCase geoms[] = {
        {"gqa4_B8", 4, 1, 8},
        {"gqa8_qwen4_B8", 32, 4, 8},
        {"gqa4_B4", 4, 1, 4},
    };

    float worst_ao_err = 0.0f;
    float worst_xh_err = 0.0f;
    int worst_xq_diffs = 0;
    int total_checks = 0;

    {
        const void* dummy_ptrs[1] = {nullptr};
        if (md::df2_test_attn_batch_f16(nullptr, dummy_ptrs, dummy_ptrs, nullptr, nullptr,
                                        nullptr, 4, 1, 2, 0, nullptr,
                                        nullptr, nullptr, nullptr, nullptr, nullptr,
                                        0, kRing, kWin, 4, 1, 8, 1, s) ||
            md::df2_test_attn_batch_f16(nullptr, dummy_ptrs, dummy_ptrs, nullptr, nullptr,
                                        nullptr, 4, 1, 2, 0, nullptr,
                                        nullptr, nullptr, nullptr, nullptr, nullptr,
                                        9, kRing, kWin, 4, 1, 8, 1, s)) {
            std::printf("FAIL attn_batch bounds guard: expected false for n_reqs=0 and n_reqs=9\n");
            ++bad;
        }
    }

    for (const auto& gm : geoms) {
        const int NH = gm.n_heads;
        const int NKV = gm.n_kv;
        const int B = gm.n_blk;
        const int HQ = NH * kHd;
        const int KV = NKV * kHd;
        const int n_tiles = NKV * ((NH / NKV) / 4);
        const size_t part_per_req = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;
        const size_t ring_elems = size_t(NKV) * size_t(kRing) * size_t(kHd);

        std::unique_ptr<Buffer> d_kring[8], d_vring[8], d_tag[8];
        for (int r = 0; r < 8; ++r) {
            auto kf = rand_f32(ring_elems, 12000u + uint32_t(r * 13 + NH), 0.7f);
            auto vf = rand_f32(ring_elems, 12100u + uint32_t(r * 17 + NH), 0.7f);
            std::vector<uint16_t> kh(ring_elems), vh(ring_elems);
            for (size_t i = 0; i < ring_elems; ++i) {
                kh[i] = ggml_fp32_to_fp16(kf[i]);
                vh[i] = ggml_fp32_to_fp16(vf[i]);
            }
            d_kring[r] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_vring[r] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_kring[r]->put(kh.data(), kh.size() * sizeof(uint16_t));
            d_vring[r]->put(vh.data(), vh.size() * sizeof(uint16_t));
            d_tag[r] = std::make_unique<Buffer>(size_t(kRing) * sizeof(int64_t));
        }

        auto run_sweep = [&](int win_val, int causal, int n_reqs, const int* s_list, int s_cnt, int base_sp) {
            int s_vals[8]{};
            int ep_vals[8]{};
            for (int r = 0; r < n_reqs; ++r) {
                s_vals[r] = s_list[(base_sp + r) % s_cnt];
                ep_vals[r] = 3 + r;
                std::vector<int64_t> htag(size_t(kRing), -1);
                const int s_pos = s_vals[r];
                const int lo = (win_val > 0 && s_pos - (win_val - 1) > 0) ? (s_pos - (win_val - 1)) : 0;
                const int fill_lo = (win_val > 0) ? std::max(0, s_pos - 2056) : 0;
                for (int p = fill_lo; p < s_pos; ++p) {
                    htag[size_t(p % kRing)] = (int64_t(ep_vals[r]) << 32) | int64_t(p);
                }
                if (s_pos - lo >= 5) {
                    const int h0 = lo + 2;
                    htag[size_t(h0 % kRing)] = (int64_t(ep_vals[r] - 1) << 32) | int64_t(h0);
                }
                if (s_pos - lo >= 70) {
                    const int h1 = lo + 64;
                    htag[size_t(h1 % kRing)] = (int64_t(ep_vals[r]) << 32) | int64_t(std::max(0, h1 - kRing));
                }
                if (s_pos - lo >= 12) {
                    const int h2 = s_pos - 4;
                    htag[size_t(h2 % kRing)] = -1;
                }
                d_tag[r]->put(htag.data(), htag.size() * sizeof(int64_t));
            }

            const uint32_t seed = 13000u + uint32_t(base_sp * 97 + n_reqs * 13 + causal * 7 + win_val + NH);
            auto h_q = rand_f32(size_t(n_reqs * B) * size_t(HQ), seed + 1u, 0.8f);
            auto h_kblk = rand_f32(size_t(n_reqs * B) * size_t(KV), seed + 2u, 0.8f);
            auto h_vblk = rand_f32(size_t(n_reqs * B) * size_t(KV), seed + 3u, 0.8f);
            Buffer d_q(h_q), d_kblk(h_kblk), d_vblk(h_vblk);

            std::vector<int32_t> h_meta(size_t(n_reqs) * 4u, 0);
            for (int r = 0; r < n_reqs; ++r) {
                h_meta[size_t(r * 4 + 1)] = s_vals[r];
                h_meta[size_t(r * 4 + 2)] = ep_vals[r];
            }
            Buffer d_meta(h_meta.size() * sizeof(int32_t));
            d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));

            Buffer d_part_batch(size_t(n_reqs) * part_per_req * sizeof(float));
            Buffer d_ao_batch(size_t(n_reqs * B) * size_t(HQ) * sizeof(float));
            Buffer d_xq_batch(size_t(n_reqs * B) * size_t(HQ));
            Buffer d_xd_batch(size_t(n_reqs * B) * size_t(HQ >> 5) * sizeof(float));
            Buffer d_xh_batch(size_t(n_reqs * B) * size_t(HQ) * sizeof(uint16_t));

            Buffer d_part_leg(part_per_req * sizeof(float));
            Buffer d_ao_leg(size_t(n_reqs * B) * size_t(HQ) * sizeof(float));
            Buffer d_xq_leg(size_t(n_reqs * B) * size_t(HQ));
            Buffer d_xd_leg(size_t(n_reqs * B) * size_t(HQ >> 5) * sizeof(float));
            Buffer d_xh_leg(size_t(n_reqs * B) * size_t(HQ) * sizeof(uint16_t));

            const void* krings[8]{};
            const void* vrings[8]{};
            const int64_t* tags[8]{};
            for (int r = 0; r < n_reqs; ++r) {
                krings[r] = d_kring[r]->ptr;
                vrings[r] = d_vring[r]->ptr;
                tags[r] = static_cast<const int64_t*>(d_tag[r]->ptr);
            }

            if (!md::df2_test_attn_batch_f16(
                    d_q.as(), krings, vrings, d_kblk.as(), d_vblk.as(),
                    static_cast<const int32_t*>(d_meta.ptr), 4, 1, 2, h_meta.size() * sizeof(int32_t), tags,
                    d_part_batch.as(), d_ao_batch.as(), d_xq_batch.ptr, d_xd_batch.as(), d_xh_batch.ptr,
                    n_reqs, kRing, win_val, NH, NKV, B, causal, s)) {
                std::printf("  FAIL attn_batch %s win=%d causal=%d n_reqs=%d returned false\n",
                            gm.name, win_val, causal, n_reqs);
                ++bad;
                return;
            }

            for (int r = 0; r < n_reqs; ++r) {
                md::df2_test_attn_legacy_f16(
                    d_q.as() + size_t(r * B) * size_t(HQ),
                    krings[r], vrings[r],
                    d_kblk.as() + size_t(r * B) * size_t(KV),
                    d_vblk.as() + size_t(r * B) * size_t(KV),
                    static_cast<const int32_t*>(d_meta.ptr) + r * 4 + 1,
                    tags[r],
                    static_cast<const int32_t*>(d_meta.ptr) + r * 4 + 2,
                    d_part_leg.as(),
                    d_ao_leg.as() + size_t(r * B) * size_t(HQ),
                    static_cast<uint8_t*>(d_xq_leg.ptr) + size_t(r * B) * size_t(HQ),
                    d_xd_leg.as() + size_t(r * B) * size_t(HQ >> 5),
                    static_cast<uint16_t*>(d_xh_leg.ptr) + size_t(r * B) * size_t(HQ),
                    kRing, win_val, NH, NKV, B, causal, s);
            }
            ck(g::stream_synchronize(s));

            auto got_ao = d_ao_batch.read<float>(size_t(n_reqs * B) * size_t(HQ));
            auto ref_ao = d_ao_leg.read<float>(size_t(n_reqs * B) * size_t(HQ));
            auto got_xh = d_xh_batch.read<uint16_t>(size_t(n_reqs * B) * size_t(HQ));
            auto ref_xh = d_xh_leg.read<uint16_t>(size_t(n_reqs * B) * size_t(HQ));
            auto got_xq = d_xq_batch.read<int8_t>(size_t(n_reqs * B) * size_t(HQ));
            auto ref_xq = d_xq_leg.read<int8_t>(size_t(n_reqs * B) * size_t(HQ));
            auto got_xd = d_xd_batch.read<float>(size_t(n_reqs * B) * size_t(HQ >> 5));
            auto ref_xd = d_xd_leg.read<float>(size_t(n_reqs * B) * size_t(HQ >> 5));

            float case_ao_err = 0.0f;
            float case_xh_err = 0.0f;
            int case_xq_diffs = 0;
            for (size_t i = 0; i < ref_ao.size(); ++i) {
                const float e = std::fabs(got_ao[i] - ref_ao[i]);
                case_ao_err = std::max(case_ao_err, e);
                if (!std::isfinite(got_ao[i]) || e > 1e-3f) ++bad;
                const float eh = std::fabs(ggml_fp16_to_fp32(got_xh[i]) - ggml_fp16_to_fp32(ggml_fp32_to_fp16(ref_ao[i])));
                case_xh_err = std::max(case_xh_err, eh);
                if (eh > 2e-3f) ++bad;
                if (std::abs(int(got_xq[i]) - int(ref_xq[i])) > 1) ++case_xq_diffs;
            }
            for (size_t i = 0; i < ref_xd.size(); ++i) {
                if (!std::isfinite(got_xd[i]) || std::fabs(got_xd[i] - ref_xd[i]) > 1e-3f) ++bad;
            }
            if (case_xq_diffs > 0) bad += case_xq_diffs;
            worst_ao_err = std::max(worst_ao_err, case_ao_err);
            worst_xh_err = std::max(worst_xh_err, case_xh_err);
            worst_xq_diffs = std::max(worst_xq_diffs, case_xq_diffs);
            ++total_checks;
            if (case_ao_err > 1e-3f || case_xq_diffs > 0) {
                std::printf("  FAIL attn_batch %s win=%d causal=%d n_reqs=%d s0=%d: ao=%.2e xh=%.2e xq_diffs=%d\n",
                            gm.name, win_val, causal, n_reqs, s_vals[0], case_ao_err, case_xh_err, case_xq_diffs);
            }
        };

        const int req_counts[] = {1, 2, 4, 8};
        for (int causal : {0, 1}) {
            for (int n_reqs : req_counts) {
                const int stride_sp = (n_reqs == 1) ? 1 : n_reqs;
                for (int base_sp = 0; base_sp < n_spos; base_sp += stride_sp) {
                    run_sweep(kWin, causal, n_reqs, s_positions, n_spos, base_sp);
                }
            }
            const int no_win_spos[] = {0, 7, 64, 129, 2056};
            run_sweep(0, causal, 4, no_win_spos, int(std::size(no_win_spos)), 0);
            run_sweep(0, causal, 8, no_win_spos, int(std::size(no_win_spos)), 1);
        }
    }

    std::printf("[%s] df2_attn_part_batch_f16 + merge_batch parity (%d sweeps, n_reqs=1/2/4/8, win=2048 & 0, "
                "13 s_pos up to 32768, ring wrap + window eviction + tag holes + causal 0/1): ao=%.2e xh=%.2e xq_diffs=%d bad=%d\n",
                bad == 0 ? "PASS" : "FAIL", total_checks, worst_ao_err, worst_xh_err, worst_xq_diffs, bad);
    return bad;
}

// ============================================================================
// 8. context_slot_async + flush_async Parity
// ============================================================================

int test_dflash2_context_slot_async_parity(const std::string& model_dir) {
    using p::DFlash2Drafter;
    int bad = 0;
    const int N = 512, V = 256, B = 8, nd = B - 1;
    const int TAP_N = 2 * N;

    auto h_embed = rand_f32(size_t(V) * N, 16101u, 0.35f);
    auto h_head = rand_f32(size_t(V) * N, 16102u, 0.35f);
    Buffer d_embed(h_embed), d_head(h_head);

    auto run_one_quant = [&](DFlash2Drafter::WeightQuant wq, const char* tag) -> int {
        int qbad = 0;
        std::string err;
        DFlash2Drafter d_sync, d_async;
        DFlash2Drafter::LoadOptions opts;
        opts.quant = wq;
        if (!d_sync.load(model_dir, 0, err, opts) || !d_async.load(model_dir, 0, err, opts) ||
            !d_sync.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) ||
            !d_async.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) ||
            !d_sync.bind_head(d_head.ptr, p::kTypeF32, V, {}, err) ||
            !d_async.bind_head(d_head.ptr, p::kTypeF32, V, {}, err)) {
            std::printf("FAIL context_slot_async(%s) setup: %s\n", tag, err.c_str());
            return 1;
        }
        d_sync.set_graphs_enabled(true);
        d_async.set_graphs_enabled(true);

        auto h_stale = rand_f32(size_t(16) * TAP_N, 16200u, 1.5f);
        Buffer d_stale(h_stale);
        for (int s = 0; s < 4; ++s) {
            if (!d_sync.context_slot(s, d_stale.as(), 16, 0, err) ||
                !d_async.context_slot(s, d_stale.as(), 16, 0, err)) {
                std::printf("FAIL context_slot_async(%s) seed s=%d: %s\n", tag, s, err.c_str());
                return 1;
            }
        }
        const int resets[4] = {1, 2, 3, 0};
        for (int s = 0; s < 4; ++s) {
            for (int r = 0; r < resets[s]; ++r) {
                d_sync.reset_slot(s);
                d_async.reset_slot(s);
            }
        }

        float* l_sync = d_sync.batch_landing(err);
        float* l_async = d_async.batch_landing(err);
        if (!l_sync || !l_async) {
            std::printf("FAIL context_slot_async(%s) batch_landing: %s\n", tag, err.c_str());
            return 1;
        }

        int tok_mm = 0;
        float max_perr = 0.0f;

        {
            const int lens[4] = {1, 8, 32, 64};
            const int64_t pos0[4] = {0, 0, 0, 16};
            size_t total_rows = 0;
            size_t row_off[4] = {};
            for (int s = 0; s < 4; ++s) {
                row_off[s] = total_rows;
                total_rows += size_t(lens[s]);
            }
            auto h_wave = rand_f32(total_rows * TAP_N, 16300u, 0.5f);
            Buffer d_wave(h_wave);

            for (int s = 0; s < 4; ++s) {
                const float* src = d_wave.as() + row_off[s] * size_t(TAP_N);
                if (!d_sync.context_slot(s, src, lens[s], pos0[s], err)) {
                    std::printf("FAIL context_slot_async(%s) w1 sync s=%d: %s\n", tag, s, err.c_str());
                    return 1;
                }
            }
            for (int s = 0; s < 4; ++s) {
                const float* src = d_wave.as() + row_off[s] * size_t(TAP_N);
                if (!d_async.context_slot_async(s, src, lens[s], pos0[s], err)) {
                    std::printf("FAIL context_slot_async(%s) w1 async s=%d: %s\n", tag, s, err.c_str());
                    return 1;
                }
            }
            d_async.flush_async();

            auto h_step = rand_f32(size_t(4) * TAP_N, 16350u, 0.5f);
            ck(g::memcpy_sync(l_sync, h_step.data(), h_step.size() * sizeof(float), g::kHostToDevice));
            ck(g::memcpy_sync(l_async, h_step.data(), h_step.size() * sizeof(float), g::kHostToDevice));
            DFlash2Drafter::BatchSlotReq reqs[4]{};
            for (int s = 0; s < 4; ++s) {
                reqs[s] = {s, s, 1, pos0[s] + lens[s], 13 + s * 37};
            }
            std::vector<int32_t> t_sync(static_cast<size_t>(4 * nd), 0), t_async(static_cast<size_t>(4 * nd), 0);
            std::vector<float> p_sync(static_cast<size_t>(4 * nd), 0.0f), p_async(static_cast<size_t>(4 * nd), 0.0f);
            if (!d_sync.draft_batch(l_sync, reqs, 4, t_sync.data(), p_sync.data(), nd, err) ||
                !d_async.draft_batch(l_async, reqs, 4, t_async.data(), p_async.data(), nd, err)) {
                std::printf("FAIL context_slot_async(%s) w1 draft_batch: %s\n", tag, err.c_str());
                return 1;
            }
            for (size_t k = 0; k < t_sync.size(); ++k) {
                const float pe = std::fabs(p_async[k] - p_sync[k]);
                max_perr = std::max(max_perr, pe);
                if (t_async[k] != t_sync[k] || !std::isfinite(p_async[k]) || pe != 0.0f) {
                    if (t_async[k] != t_sync[k]) ++tok_mm;
                    ++qbad;
                }
            }
        }

        {
            if (!d_sync.copy_slot(0, 2, err) || !d_async.copy_slot(0, 2, err)) {
                std::printf("FAIL context_slot_async(%s) w2 copy_slot: %s\n", tag, err.c_str());
                return 1;
            }
            d_sync.reset_slot(1);
            d_async.reset_slot(1);
            const int lens[4] = {4, 16, 64, 128};
            const int64_t pos0[4] = {2, 0, 2, 81};
            size_t total_rows = 0;
            size_t row_off[4] = {};
            for (int s = 0; s < 4; ++s) {
                row_off[s] = total_rows;
                total_rows += size_t(lens[s]);
            }
            auto h_wave = rand_f32(total_rows * TAP_N, 16400u, 0.5f);
            Buffer d_wave(h_wave);

            for (int s = 0; s < 4; ++s) {
                const float* src = d_wave.as() + row_off[s] * size_t(TAP_N);
                if (!d_sync.context_slot(s, src, lens[s], pos0[s], err)) {
                    std::printf("FAIL context_slot_async(%s) w2 sync s=%d: %s\n", tag, s, err.c_str());
                    return 1;
                }
            }
            for (int s = 0; s < 4; ++s) {
                const float* src = d_wave.as() + row_off[s] * size_t(TAP_N);
                if (!d_async.context_slot_async(s, src, lens[s], pos0[s], err)) {
                    std::printf("FAIL context_slot_async(%s) w2 async s=%d: %s\n", tag, s, err.c_str());
                    return 1;
                }
            }
            d_async.flush_async();

            const int nnew[4] = {2, 0, 3, 1};
            auto h_step = rand_f32(size_t(6) * TAP_N, 16450u, 0.5f);
            ck(g::memcpy_sync(l_sync, h_step.data(), h_step.size() * sizeof(float), g::kHostToDevice));
            ck(g::memcpy_sync(l_async, h_step.data(), h_step.size() * sizeof(float), g::kHostToDevice));
            DFlash2Drafter::BatchSlotReq reqs[4]{};
            int off = 0;
            for (int s = 0; s < 4; ++s) {
                reqs[s] = {s, off, nnew[s], pos0[s] + lens[s], 29 + s * 41};
                off += nnew[s];
            }
            std::vector<int32_t> t_sync(static_cast<size_t>(4 * nd), 0), t_async(static_cast<size_t>(4 * nd), 0);
            std::vector<float> p_sync(static_cast<size_t>(4 * nd), 0.0f), p_async(static_cast<size_t>(4 * nd), 0.0f);
            if (!d_sync.draft_batch(l_sync, reqs, 4, t_sync.data(), p_sync.data(), nd, err) ||
                !d_async.draft_batch(l_async, reqs, 4, t_async.data(), p_async.data(), nd, err)) {
                std::printf("FAIL context_slot_async(%s) w2 draft_batch: %s\n", tag, err.c_str());
                return 1;
            }
            for (size_t k = 0; k < t_sync.size(); ++k) {
                const float pe = std::fabs(p_async[k] - p_sync[k]);
                max_perr = std::max(max_perr, pe);
                if (t_async[k] != t_sync[k] || !std::isfinite(p_async[k]) || pe != 0.0f) {
                    if (t_async[k] != t_sync[k]) ++tok_mm;
                    ++qbad;
                }
            }
        }

        std::printf("[%s] DFlash2 context_slot_async + d_slot_epochs parity (%s, 4 slots, epochs 0..3, n=1..128): "
                    "tok_mm=%d max_perr=%.2e bad=%d\n",
                    qbad == 0 ? "PASS" : "FAIL", tag, tok_mm, max_perr, qbad);
        return qbad;
    };

    bad += run_one_quant(DFlash2Drafter::WeightQuant::kQ8_0, "q8_0");
    bad += run_one_quant(DFlash2Drafter::WeightQuant::kQ4_0, "q4_0");
    return bad;
}

// ============================================================================
// 9. Zero-Thrash Dynamic max_drafts_override (nd=3,4,7)
// ============================================================================

int test_dflash2_dynamic_nd_override_no_thrash(const std::string& model_dir) {
    using p::DFlash2Drafter;
    int bad = 0;
    const int N = 512, V = 256, B = 8, max_d = B - 1, TAP_N = 2 * N;
    constexpr int n_slots = 4;

    auto h_embed = rand_f32(size_t(V) * N, 17101u, 0.4f);
    auto h_head = rand_f32(size_t(V) * N, 17102u, 0.3f);
    Buffer d_embed(h_embed), d_head(h_head);

    auto run_quant = [&](DFlash2Drafter::WeightQuant wq, bool use_opt, const char* qtag) -> int {
        const bool prev_opt = g::metal::optimize();
        g::metal::set_optimize(use_opt);
        struct OptRestore {
            bool prev;
            ~OptRestore() { g::metal::set_optimize(prev); }
        } opt_restore{prev_opt};

        int qbad = 0;
        auto bind_one = [&](DFlash2Drafter& d) -> bool {
            DFlash2Drafter::LoadOptions opts;
            opts.quant = wq;
            std::string err;
            if (!d.load(model_dir, 0, err, opts)) return false;
            d.set_graphs_enabled(true);
            return d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) &&
                   d.bind_head(d_head.ptr, p::kTypeF32, V, {}, err);
        };

        DFlash2Drafter batched, ref_batched;
        DFlash2Drafter refs[n_slots];
        if (!bind_one(batched) || !bind_one(ref_batched)) return 1;
        for (int i = 0; i < n_slots; ++i) {
            if (!bind_one(refs[i])) return 1;
        }

        std::string err;
        const int pref_len = 16;
        auto h_pref = rand_f32(size_t(pref_len) * TAP_N, 17110u, 0.5f);
        Buffer d_pref(h_pref);
        if (!batched.context_slot(0, d_pref.as(), pref_len, 0, err) ||
            !ref_batched.context_slot(0, d_pref.as(), pref_len, 0, err)) {
            return 1;
        }
        for (int i = 0; i < n_slots; ++i) {
            if (!refs[i].context(d_pref.as(), pref_len, 0, err)) return 1;
            if (i > 0 && (!batched.copy_slot(0, i, err) || !ref_batched.copy_slot(0, i, err))) return 1;
        }

        float* landing = batched.batch_landing(err);
        float* ref_landing = ref_batched.batch_landing(err);
        if (!landing || !ref_landing) return 1;

        const int nd_seq[6] = {3, 4, 7, 3, 4, 7};
        int64_t pos[n_slots] = {pref_len, pref_len, pref_len, pref_len};
        int tok_mm = 0;
        float max_perr = 0.0f;
        double cap_after_first_cycle = 0.0;

        for (int rd = 0; rd < 6; ++rd) {
            const int nd_ov = nd_seq[rd];
            const int n_new[n_slots] = {1 + (rd % 2), 2, 1, 2 - (rd % 2)};
            std::vector<float> h_land(size_t(32) * TAP_N, 0.0f);
            std::vector<float> slot_taps[n_slots];
            DFlash2Drafter::BatchSlotReq reqs[n_slots]{};
            int off = 0;
            for (int i = 0; i < n_slots; ++i) {
                slot_taps[i] = rand_f32(size_t(n_new[i]) * TAP_N, 17200u + uint32_t(rd * 31 + i * 7), 0.5f);
                std::memcpy(h_land.data() + size_t(off) * TAP_N, slot_taps[i].data(), slot_taps[i].size() * 4u);
                reqs[i] = {i, off, n_new[i], pos[i], 19 + rd * 13 + i * 29};
                off += n_new[i];
            }
            ck(g::memcpy_sync(landing, h_land.data(), h_land.size() * 4u, g::kHostToDevice));
            ck(g::memcpy_sync(ref_landing, h_land.data(), h_land.size() * 4u, g::kHostToDevice));

            std::vector<int32_t> b_toks(size_t(n_slots * max_d), -1), rb_toks(size_t(n_slots * max_d), -1);
            std::vector<float> b_probs(size_t(n_slots * max_d), -1.0f), rb_probs(size_t(n_slots * max_d), -1.0f);
            const double cap_before = batched.ms_capture;
            if (!batched.draft_batch(landing, reqs, n_slots, b_toks.data(), b_probs.data(), max_d, err, nd_ov) ||
                !ref_batched.draft_batch(ref_landing, reqs, n_slots, rb_toks.data(), rb_probs.data(), max_d, err)) {
                std::printf("FAIL dynamic_nd(%s) rd=%d nd=%d: %s\n", qtag, rd, nd_ov, err.c_str());
                return qbad + 1;
            }
            if (rd < 3) {
                if (batched.ms_capture <= cap_before) {
                    std::printf("FAIL dynamic_nd(%s) rd=%d nd=%d: expected initial capture\n", qtag, rd, nd_ov);
                    ++qbad;
                }
                if (rd == 2) cap_after_first_cycle = batched.ms_capture;
            } else if (batched.ms_capture != cap_after_first_cycle) {
                std::printf("FAIL dynamic_nd(%s) rd=%d nd=%d: unexpected recapture (%.3f -> %.3f)\n",
                            qtag, rd, nd_ov, cap_after_first_cycle, batched.ms_capture);
                ++qbad;
            }

            const bool check_solo_refs = !(wq == DFlash2Drafter::WeightQuant::kQ8_0 && use_opt);
            for (int i = 0; i < n_slots; ++i) {
                for (int j = 0; j < nd_ov; ++j) {
                    const int32_t gt = b_toks[size_t(i * max_d + j)];
                    const float gp = b_probs[size_t(i * max_d + j)];
                    const float pe_b = std::fabs(gp - rb_probs[size_t(i * max_d + j)]);
                    max_perr = std::max(max_perr, pe_b);
                    if (gt != rb_toks[size_t(i * max_d + j)]) { ++tok_mm; ++qbad; }
                    if (!std::isfinite(gp) || pe_b > 1e-4f) ++qbad;
                }
                if (check_solo_refs) {
                    Buffer d_st(slot_taps[i]);
                    int32_t r_toks[max_d]{};
                    float r_probs[max_d]{};
                    if (!refs[i].draft(d_st.as(), n_new[i], pos[i], reqs[i].anchor, r_toks, r_probs, err)) {
                        std::printf("FAIL dynamic_nd(%s) rd=%d ref[%d]: %s\n", qtag, rd, i, err.c_str());
                        return qbad + 1;
                    }
                    for (int j = 0; j < nd_ov; ++j) {
                        const int32_t gt = b_toks[size_t(i * max_d + j)];
                        const float gp = b_probs[size_t(i * max_d + j)];
                        const float pe = std::fabs(gp - r_probs[j]);
                        max_perr = std::max(max_perr, pe);
                        if (gt != r_toks[j]) { ++tok_mm; ++qbad; }
                        if (!std::isfinite(gp) || pe > 1e-4f) ++qbad;
                    }
                }
                pos[i] += n_new[i];
            }
        }

        std::printf("[%s] dynamic max_drafts_override (%s, nd=3,4,7 x2 cycles, 0 recaptures): "
                    "tok_mm=%d max_perr=%.2e bad=%d\n",
                    qbad == 0 ? "PASS" : "FAIL", qtag, tok_mm, max_perr, qbad);
        return qbad;
    };

    bad += run_quant(DFlash2Drafter::WeightQuant::kQ8_0, /*use_opt=*/true, "q8_0_opt1");
    bad += run_quant(DFlash2Drafter::WeightQuant::kBF16, /*use_opt=*/true, "bf16_opt1_vs_solo");
    bad += run_quant(DFlash2Drafter::WeightQuant::kQ8_0, /*use_opt=*/false, "q8_0_opt0_vs_solo");
    return bad;
}

// ============================================================================
// 10. BatchDraftCapTracker State Machine Unit Tests
// ============================================================================

int test_batch_draft_cap_tracker_state_machine() {
    using p::BatchDraftCapTracker;
    using p::LaneDraftInput;
    using p::MultiLaneDepthCalibrator;
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL BatchDraftCapTracker: %s\n", msg);
            ++bad;
        }
    };

    BatchDraftCapTracker tr;
    MultiLaneDepthCalibrator cal;
    const float mid_probs[7] = {0.75f, 0.65f, 0.55f, 0.45f, 0.35f, 0.25f, 0.15f};
    const float high_probs[7] = {0.98f, 0.96f, 0.94f, 0.92f, 0.90f, 0.88f, 0.86f};
    LaneDraftInput lanes[4]{};
    for (int i = 0; i < 4; ++i) {
        lanes[i] = {mid_probs, 7, 100, 1000, 8, false};
    }

    expect(tr.next_cap(4, 4, 7, /*fitted=*/false, false, false) == 7, "unfitted must return max_d");
    const int w_4x4[4] = {4, 4, 4, 4};
    tr.observe_plan(lanes, 4, w_4x4, 16, 7, 7, /*fitted=*/false, false, false, cal);
    expect(tr.settled_steps() == 0 && tr.active_cap() == 0, "unfitted observe must not settle");

    expect(tr.next_cap(4, 4, 7, true, false, false) == 7, "step 1 before settle -> 7");
    tr.observe_plan(lanes, 4, w_4x4, 16, 7, 7, true, false, false, cal);
    expect(tr.settled_steps() == 1 && tr.next_cap(4, 4, 7, true, false, false) == 7, "1 settled step -> still 7");
    tr.observe_plan(lanes, 4, w_4x4, 16, 7, 7, true, false, false, cal);
    expect(tr.settled_steps() == 2 && tr.active_cap() == 3, "2 settled steps -> active_cap=3");
    expect(tr.next_cap(4, 4, 7, true, false, false) == 3, "settled nd=3 -> returns 3");

    expect(tr.next_cap(4, 4, 7, true, false, /*alt_probe=*/true) == 7, "alt_probe_active -> 7");
    expect(tr.next_cap(4, 1, 7, true, false, false) == 7, "n_elig<=1 -> 7");

    for (int step = 0; step < BatchDraftCapTracker::kReprobeInterval; ++step) {
        const int c = tr.next_cap(4, 4, 7, true, false, false);
        expect(c == 3, "capped step before reprobe interval must return 3");
        tr.observe_plan(lanes, 4, w_4x4, 16, c, 7, true, false, false, cal);
    }
    expect(tr.capped_steps_since_probe() == BatchDraftCapTracker::kReprobeInterval, "counter at reprobe interval=32");
    expect(tr.next_cap(4, 4, 7, true, false, false) == 7, "reprobe step at interval=32 must return 7");
    expect(tr.next_cap(4, 4, 7, true, false, false) == 7, "retry_step const next_cap must stay 7 at interval=32");
    expect(tr.capped_steps_since_probe() == BatchDraftCapTracker::kReprobeInterval,
           "next_cap must not consume reprobe counter before observe_plan");
    const int w_waterfill[4] = {5, 5, 3, 3};
    tr.observe_plan(lanes, 4, w_waterfill, 16, 7, 7, true, false, false, cal);
    expect(tr.capped_steps_since_probe() == 0, "uncapped observe_plan consumes reprobe counter");
    expect(tr.next_cap(4, 4, 7, true, false, false) == 4, "waterfill max_drafts=4 -> cap=4 (D=16)");

    LaneDraftInput asym_maj[4] = {
        {high_probs, 4, 100, 1000, 8, false},
        {high_probs, 4, 100, 1000, 8, false},
        {high_probs, 4, 100, 1000, 8, false},
        {mid_probs,  4, 100, 1000, 8, false},
    };
    const int w_asym_maj[4] = {5, 5, 5, 2};
    tr.observe_plan(asym_maj, 4, w_asym_maj, 17, 4, 7, true, false, false, cal);
    expect(tr.force_next_probe(), "3/4 saturated high-prob lanes must arm escape probe despite 1 hard lane");
    expect(tr.next_cap(4, 4, 7, true, false, false) == 7, "escape probe must return 7 (call 1)");
    expect(tr.next_cap(4, 4, 7, true, false, false) == 7, "escape probe must stay 7 on KvFull retry (call 2)");
    expect(tr.force_next_probe(), "const next_cap must not clear force_next_probe before observe_plan");
    tr.observe_plan(lanes, 4, w_4x4, 16, 7, 7, true, false, false, cal);
    expect(!tr.force_next_probe(), "uncapped observe_plan must consume force_next_probe");
    expect(tr.next_cap(4, 4, 7, true, false, false) == 3, "re-settled to 3 after escape probe saw 4x4");

    LaneDraftInput asym_spare[4] = {
        {high_probs, 3, 100, 1000, 8, false},
        {mid_probs,  3, 100, 1000, 8, false},
        {mid_probs,  3, 100, 1000, 8, false},
        {mid_probs,  3, 100, 1000, 8, false},
    };
    const int w_asym_spare[4] = {4, 2, 2, 2};
    tr.observe_plan(asym_spare, 4, w_asym_spare, 10, 3, 7, true, false, false, cal);
    expect(tr.force_next_probe(), "1 saturated high-prob lane with spare tile room (10+1<=16) must arm escape probe");
    expect(tr.next_cap(4, 4, 7, true, false, false) == 7, "spare-room escape probe must return 7");
    tr.observe_plan(lanes, 4, w_waterfill, 16, 7, 7, true, false, false, cal);
    expect(!tr.force_next_probe() && tr.next_cap(4, 4, 7, true, false, false) == 4, "settled to cap=4 after spare-room escape");

    LaneDraftInput asym_full[4] = {
        {high_probs, 4, 100, 1000, 8, false},
        {mid_probs,  4, 100, 1000, 8, false},
        {mid_probs,  4, 100, 1000, 8, false},
        {mid_probs,  4, 100, 1000, 8, false},
    };
    const int w_asym_full[4] = {5, 4, 4, 3};
    tr.observe_plan(asym_full, 4, w_asym_full, 16, 4, 7, true, false, false, cal);
    expect(!tr.force_next_probe() && tr.next_cap(4, 4, 7, true, false, false) == 4,
           "1/4 saturated at full 16-row tile must stay capped at 4");

    expect(tr.next_cap(4, 2, 7, true, false, false) == 7, "n_elig 4->2 with n_act=4 must immediately return 7");
    LaneDraftInput two_elig[4] = {
        {mid_probs, 7, 100, 1000, 8, false},
        {mid_probs, 7, 100, 1000, 8, false},
        {mid_probs, 0, 1,   1000, 8, true},
        {mid_probs, 0, 1,   1000, 8, true},
    };
    const int w_two_elig[4] = {6, 6, 1, 1};
    tr.observe_plan(two_elig, 4, w_two_elig, 14, 7, 7, true, false, false, cal);
    expect(tr.settled_steps() == 1 && tr.active_cap() == 0, "n_elig change resets & starts settling for (4, 2)");
    tr.observe_plan(two_elig, 4, w_two_elig, 14, 7, 7, true, false, false, cal);
    expect(tr.settled_steps() == 2 && tr.active_cap() == 5, "n_elig=2 settles to max_elig_drafts=5 (not stuck at 3/4)");
    expect(tr.next_cap(4, 2, 7, true, false, false) == 5, "n_elig=2 returns cap=5");

    expect(tr.next_cap(3, 3, 7, true, false, false) == 7, "4->3 straggler must immediately restore 7");
    tr.observe_plan(lanes, 3, w_4x4, 12, 7, 7, true, false, false, cal);
    expect(tr.settled_steps() == 1 && tr.active_cap() == 0, "4->3 observe_plan resets & counts step 1 for 3 lanes");
    tr.observe_plan(lanes, 3, w_4x4, 12, 7, 7, true, false, false, cal);
    expect(tr.next_cap(3, 3, 7, true, false, false) == 3, "3 lanes settled to 3");

    expect(tr.next_cap(3, 3, 7, true, /*dcut_force_max=*/true, false) == 7, "dcut_force_max -> 7");
    expect(tr.active_cap() == 3, "const next_cap must not mutate active_cap on dcut_force_max");
    tr.observe_plan(lanes, 3, w_4x4, 12, 7, 7, true, /*dcut_force_max=*/true, false, cal);
    expect(tr.active_cap() == 0 && tr.settled_steps() == 0, "dcut_force_max observe_plan clears settled state");

    std::printf("[%s] BatchDraftCapTracker state machine (settle/waterfill/reprobe/asym-escape/retry/n_elig/straggler/force_max): bad=%d\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// ============================================================================
// 11. Layer-36 Early Batch Commit (commit_batch_after + df2_kv_ring_batch_f16)
// ============================================================================

int test_dflash2_batch_early_commit_parity(g::Stream s, const std::string& model_dir) {
    using p::DFlash2Drafter;
    namespace md = strata::poly::metal_detail;
    int bad = 0;
    const int N = 512, V = 256, B = 8, nd = B - 1, TAP_N = 2 * N;
    constexpr int n_slots = 4;

    auto h_embed = rand_f32(size_t(V) * N, 18101u, 0.4f);
    auto h_head = rand_f32(size_t(V) * N, 18102u, 0.3f);
    Buffer d_embed(h_embed), d_head(h_head);

    auto run_early_suite = [&](DFlash2Drafter::WeightQuant wq, bool use_opt, bool kv_f16, const char* qtag) -> int {
        ScopedEnv kv_env("STRATA_POLY_DF2_KV_FP16", kv_f16 ? "1" : "0");
        const bool prev_opt = g::metal::optimize();
        g::metal::set_optimize(use_opt);
        struct OptRestore {
            bool prev;
            ~OptRestore() { g::metal::set_optimize(prev); }
        } opt_restore{prev_opt};

        int qbad = 0;
        auto bind_one = [&](DFlash2Drafter& d) -> bool {
            DFlash2Drafter::LoadOptions opts;
            opts.quant = wq;
            std::string err;
            if (!d.load(model_dir, 0, err, opts)) return false;
            d.set_graphs_enabled(true);
            return d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) &&
                   d.bind_head(d_head.ptr, p::kTypeF32, V, {}, err);
        };

        DFlash2Drafter d_early, d_ref_batch;
        DFlash2Drafter refs[n_slots];
        if (!bind_one(d_early) || !bind_one(d_ref_batch)) return 1;
        for (int i = 0; i < n_slots; ++i) {
            if (!bind_one(refs[i])) return 1;
        }

        const bool is_a10 = md::hw_topo().is_apple10;
        if (!is_a10 && d_early.vram_bytes() != d_ref_batch.vram_bytes()) {
            std::printf("FAIL early_commit(%s) init VRAM mismatch: %llu vs %llu\n",
                        qtag, (unsigned long long) d_early.vram_bytes(), (unsigned long long) d_ref_batch.vram_bytes());
            ++qbad;
        }

        std::string err;
        const int pref_len = 16;
        auto h_pref = rand_f32(size_t(pref_len) * TAP_N, 18110u, 0.5f);
        Buffer d_pref(h_pref);
        if (!d_early.context_slot(0, d_pref.as(), pref_len, 0, err) ||
            !d_ref_batch.context_slot(0, d_pref.as(), pref_len, 0, err)) {
            return 1;
        }
        for (int i = 0; i < n_slots; ++i) {
            if (!refs[i].context(d_pref.as(), pref_len, 0, err)) return 1;
            if (i > 0 && (!d_early.copy_slot(0, i, err) || !d_ref_batch.copy_slot(0, i, err))) return 1;
        }

        float* landing = d_early.batch_landing(err);
        float* ref_landing = d_ref_batch.batch_landing(err);
        if (!landing || !ref_landing) return 1;

        g::Event ev_tap = nullptr;
        ck(g::event_create(&ev_tap));

        int tok_mm = 0;
        float max_perr = 0.0f;
        const bool check_solo_refs = !(wq == DFlash2Drafter::WeightQuant::kQ8_0 && use_opt);

        auto run_spec_round = [&](const char* rname, int64_t pos[n_slots], const int counts[n_slots],
                                  const int kept[n_slots], uint32_t seed) {
            int total_ctx = 0;
            for (int i = 0; i < n_slots; ++i) total_ctx += counts[i];
            std::vector<float> h_spec(size_t(total_ctx) * TAP_N);
            std::vector<float> slot_spec[n_slots];
            DFlash2Drafter::BatchSlotReq spec_reqs[n_slots]{};
            int off = 0;
            for (int i = 0; i < n_slots; ++i) {
                slot_spec[i] = rand_f32(size_t(counts[i]) * TAP_N, seed + uint32_t(i * 19), 0.5f);
                std::memcpy(h_spec.data() + size_t(off) * TAP_N, slot_spec[i].data(), slot_spec[i].size() * 4u);
                spec_reqs[i] = {i, off, counts[i], pos[i], 0};
                off += counts[i];
            }
            Buffer d_src(h_spec);
            ck(g::memcpy_async(landing, d_src.ptr, h_spec.size() * sizeof(float), g::kDeviceToDevice, s));
            ck(g::metal::submit(s));
            ck(g::event_record(ev_tap, s));

            if (!d_early.commit_batch_after(ev_tap, landing, spec_reqs, n_slots, err)) {
                std::printf("FAIL early_commit(%s/%s): commit_batch_after: %s\n", qtag, rname, err.c_str());
                ++qbad;
                return;
            }
            ck(g::stream_synchronize(s));

            DFlash2Drafter::BatchSlotReq draft_reqs[n_slots]{};
            DFlash2Drafter::BatchSlotReq ref_b_reqs[n_slots]{};
            std::vector<float> h_kept_batch(size_t(32) * TAP_N, 0.0f);
            int koff = 0;
            for (int i = 0; i < n_slots; ++i) {
                const int32_t anc = 23 + int(seed % 50) + i * 31;
                draft_reqs[i] = {i, 0, 0, pos[i] + kept[i], anc};
                std::memcpy(h_kept_batch.data() + size_t(koff) * TAP_N, slot_spec[i].data(),
                            size_t(kept[i]) * size_t(TAP_N) * sizeof(float));
                ref_b_reqs[i] = {i, koff, kept[i], pos[i], anc};
                koff += kept[i];
            }
            ck(g::memcpy_sync(ref_landing, h_kept_batch.data(), h_kept_batch.size() * sizeof(float), g::kHostToDevice));

            std::vector<int32_t> b_toks(size_t(n_slots * nd), -1), rb_toks(size_t(n_slots * nd), -1);
            std::vector<float> b_probs(size_t(n_slots * nd), -1.0f), rb_probs(size_t(n_slots * nd), -1.0f);
            if (!d_early.draft_batch(landing, draft_reqs, n_slots, b_toks.data(), b_probs.data(), nd, err) ||
                !d_ref_batch.draft_batch(ref_landing, ref_b_reqs, n_slots, rb_toks.data(), rb_probs.data(), nd, err)) {
                std::printf("FAIL early_commit(%s/%s): draft_batch: %s\n", qtag, rname, err.c_str());
                ++qbad;
                return;
            }

            for (int i = 0; i < n_slots; ++i) {
                for (int j = 0; j < nd; ++j) {
                    const float pe_b = std::fabs(b_probs[size_t(i * nd + j)] - rb_probs[size_t(i * nd + j)]);
                    max_perr = std::max(max_perr, pe_b);
                    if (b_toks[size_t(i * nd + j)] != rb_toks[size_t(i * nd + j)]) {
                        ++tok_mm;
                        ++qbad;
                        if (tok_mm <= 6) {
                            std::printf("  MISMATCH early_commit(%s/%s vs batch_ref) slot=%d j=%d got=%d (%.6f) ref=%d (%.6f)\n",
                                        qtag, rname, i, j, b_toks[size_t(i * nd + j)], b_probs[size_t(i * nd + j)],
                                        rb_toks[size_t(i * nd + j)], rb_probs[size_t(i * nd + j)]);
                        }
                    }
                    if (!std::isfinite(b_probs[size_t(i * nd + j)]) || pe_b > 1e-4f) ++qbad;
                }
                if (check_solo_refs) {
                    std::vector<float> kept_taps(slot_spec[i].begin(), slot_spec[i].begin() + ptrdiff_t(kept[i]) * TAP_N);
                    Buffer d_kept(kept_taps);
                    int32_t r_toks[nd]{};
                    float r_probs[nd]{};
                    if (!refs[i].draft(d_kept.as(), kept[i], pos[i], draft_reqs[i].anchor, r_toks, r_probs, err)) {
                        std::printf("FAIL early_commit(%s/%s): ref[%d].draft: %s\n", qtag, rname, i, err.c_str());
                        ++qbad;
                        return;
                    }
                    for (int j = 0; j < nd; ++j) {
                        const float pe = std::fabs(b_probs[size_t(i * nd + j)] - r_probs[j]);
                        max_perr = std::max(max_perr, pe);
                        if (b_toks[size_t(i * nd + j)] != r_toks[j]) {
                            ++tok_mm;
                            ++qbad;
                        }
                        if (!std::isfinite(b_probs[size_t(i * nd + j)]) || pe > 1e-4f) ++qbad;
                    }
                }
                pos[i] += kept[i];
            }
        };

        int64_t pos[n_slots] = {pref_len, pref_len, pref_len, pref_len};
        const int c4[n_slots] = {4, 4, 4, 4};
        const int k1[n_slots] = {1, 2, 3, 4};
        const int k2[n_slots] = {3, 1, 2, 4};
        run_spec_round("partial_1_2_3_4", pos, c4, k1, 18200u);
        const double cap_after_r1 = d_early.ms_capture;
        run_spec_round("overwrite_3_1_2_4", pos, c4, k2, 18300u);
        if (d_early.ms_capture != cap_after_r1) {
            std::printf("FAIL early_commit(%s): unexpected commit/draft graph recapture on identical shape (%.3f -> %.3f)\n",
                        qtag, cap_after_r1, d_early.ms_capture);
            ++qbad;
        }
        if (!is_a10 && d_early.vram_bytes() != d_ref_batch.vram_bytes()) {
            std::printf("FAIL early_commit(%s) post-commit VRAM mismatch: %llu vs %llu\n",
                        qtag, (unsigned long long) d_early.vram_bytes(), (unsigned long long) d_ref_batch.vram_bytes());
            ++qbad;
        }

        // Ring wrap stress near pos = 2048..2070 (kRing = 2064, sliding_window = 2048).
        {
            for (int i = 0; i < n_slots; ++i) {
                d_early.reset_slot(i);
                d_ref_batch.reset_slot(i);
                refs[i].reset();
            }
            const int64_t wrap_base = 2044;
            const int seed_len = 16;
            auto h_wrap_seed = rand_f32(size_t(seed_len) * TAP_N, 18400u, 0.5f);
            Buffer d_wrap_seed(h_wrap_seed);
            for (int i = 0; i < n_slots; ++i) {
                if (!d_early.context_slot(i, d_wrap_seed.as(), seed_len, wrap_base, err) ||
                    !d_ref_batch.context_slot(i, d_wrap_seed.as(), seed_len, wrap_base, err) ||
                    !refs[i].context(d_wrap_seed.as(), seed_len, wrap_base, err)) {
                    std::printf("FAIL early_commit(%s) wrap seed slot=%d: %s\n", qtag, i, err.c_str());
                    ++qbad;
                }
                pos[i] = wrap_base + seed_len;
            }
            const int kw1[n_slots] = {1, 2, 3, 4};
            const int kw2[n_slots] = {4, 3, 2, 1};
            const int kw3[n_slots] = {2, 4, 1, 3};
            run_spec_round("wrap_r1_2060", pos, c4, kw1, 18500u);
            run_spec_round("wrap_r2_cross_2064", pos, c4, kw2, 18600u);
            run_spec_round("wrap_r3_past_2064", pos, c4, kw3, 18700u);
        }

        // Abort / reset_slot invalidation while commit_batch_after is inflight.
        {
            std::vector<float> h_spec(size_t(16) * TAP_N);
            DFlash2Drafter::BatchSlotReq spec_reqs[n_slots]{};
            for (int i = 0; i < n_slots; ++i) {
                auto st = rand_f32(size_t(4) * TAP_N, 18800u + uint32_t(i * 13), 0.5f);
                std::memcpy(h_spec.data() + size_t(i * 4) * TAP_N, st.data(), st.size() * 4u);
                spec_reqs[i] = {i, i * 4, 4, pos[i], 0};
            }
            Buffer d_src(h_spec);
            ck(g::memcpy_async(landing, d_src.ptr, h_spec.size() * sizeof(float), g::kDeviceToDevice, s));
            ck(g::metal::submit(s));
            ck(g::event_record(ev_tap, s));
            if (!d_early.commit_batch_after(ev_tap, landing, spec_reqs, n_slots, err)) {
                std::printf("FAIL early_commit(%s) abort setup: %s\n", qtag, err.c_str());
                ++qbad;
            }
            ck(g::stream_synchronize(s));

            d_early.reset_slot(2);
            d_ref_batch.reset_slot(2);
            refs[2].reset();
            auto h_fresh2 = rand_f32(size_t(6) * TAP_N, 18900u, 0.5f);
            Buffer d_fresh2(h_fresh2);
            if (!d_early.context_slot(2, d_fresh2.as(), 6, 0, err) ||
                !d_ref_batch.context_slot(2, d_fresh2.as(), 6, 0, err) ||
                !refs[2].context(d_fresh2.as(), 6, 0, err)) {
                std::printf("FAIL early_commit(%s) reset_slot(2) reseed: %s\n", qtag, err.c_str());
                ++qbad;
            }
            pos[2] = 6;
            DFlash2Drafter::BatchSlotReq check_reqs[n_slots]{};
            for (int i = 0; i < n_slots; ++i) check_reqs[i] = {i, 0, 0, pos[i], 37 + i * 23};
            std::vector<int32_t> b_toks(size_t(n_slots * nd), -1), rb_toks(size_t(n_slots * nd), -1);
            std::vector<float> b_probs(size_t(n_slots * nd), -1.0f), rb_probs(size_t(n_slots * nd), -1.0f);
            if (!d_early.draft_batch(landing, check_reqs, n_slots, b_toks.data(), b_probs.data(), nd, err) ||
                !d_ref_batch.draft_batch(ref_landing, check_reqs, n_slots, rb_toks.data(), rb_probs.data(), nd, err)) {
                std::printf("FAIL early_commit(%s) post-reset draft_batch: %s\n", qtag, err.c_str());
                ++qbad;
            }
            for (int i = 0; i < n_slots; ++i) {
                for (int j = 0; j < nd; ++j) {
                    const float pe_b = std::fabs(b_probs[size_t(i * nd + j)] - rb_probs[size_t(i * nd + j)]);
                    max_perr = std::max(max_perr, pe_b);
                    if (b_toks[size_t(i * nd + j)] != rb_toks[size_t(i * nd + j)]) { ++tok_mm; ++qbad; }
                    if (!std::isfinite(b_probs[size_t(i * nd + j)]) || pe_b > 1e-4f) ++qbad;
                }
                if (check_solo_refs) {
                    int32_t r_toks[nd]{};
                    float r_probs[nd]{};
                    if (!refs[i].draft(nullptr, 0, pos[i], check_reqs[i].anchor, r_toks, r_probs, err)) {
                        std::printf("FAIL early_commit(%s) post-reset ref[%d]: %s\n", qtag, i, err.c_str());
                        ++qbad;
                    }
                    for (int j = 0; j < nd; ++j) {
                        const float pe = std::fabs(b_probs[size_t(i * nd + j)] - r_probs[j]);
                        max_perr = std::max(max_perr, pe);
                        if (b_toks[size_t(i * nd + j)] != r_toks[j]) { ++tok_mm; ++qbad; }
                        if (!std::isfinite(b_probs[size_t(i * nd + j)]) || pe > 1e-4f) ++qbad;
                    }
                }
            }
        }

        // Direct draft_batch() Step A with STRATA_METAL_DF2_BATCH_EARLY_COMMIT=1 vs =0.
        {
            const int c_direct[n_slots] = {2, 3, 1, 4};
            int tot = 0;
            for (int i = 0; i < n_slots; ++i) tot += c_direct[i];
            std::vector<float> h_dir(size_t(tot) * TAP_N);
            DFlash2Drafter::BatchSlotReq dir_reqs[n_slots]{};
            int doff = 0;
            for (int i = 0; i < n_slots; ++i) {
                auto st = rand_f32(size_t(c_direct[i]) * TAP_N, 19100u + uint32_t(i * 29), 0.5f);
                std::memcpy(h_dir.data() + size_t(doff) * TAP_N, st.data(), st.size() * sizeof(float));
                dir_reqs[i] = {i, doff, c_direct[i], pos[i], 51 + i * 19};
                doff += c_direct[i];
            }
            ck(g::memcpy_sync(landing, h_dir.data(), h_dir.size() * sizeof(float), g::kHostToDevice));
            ck(g::memcpy_sync(ref_landing, h_dir.data(), h_dir.size() * sizeof(float), g::kHostToDevice));
            std::vector<int32_t> e1_toks(size_t(n_slots * nd), -1), e0_toks(size_t(n_slots * nd), -1);
            std::vector<float> e1_probs(size_t(n_slots * nd), -1.0f), e0_probs(size_t(n_slots * nd), -1.0f);
            {
                ScopedEnv ec1("STRATA_METAL_DF2_BATCH_EARLY_COMMIT", "1");
                if (!d_early.draft_batch(landing, dir_reqs, n_slots, e1_toks.data(), e1_probs.data(), nd, err)) {
                    std::printf("FAIL early_commit(%s) direct EARLY_COMMIT=1 draft_batch: %s\n", qtag, err.c_str());
                    ++qbad;
                }
            }
            {
                ScopedEnv ec0("STRATA_METAL_DF2_BATCH_EARLY_COMMIT", "0");
                if (!d_ref_batch.draft_batch(ref_landing, dir_reqs, n_slots, e0_toks.data(), e0_probs.data(), nd, err)) {
                    std::printf("FAIL early_commit(%s) direct EARLY_COMMIT=0 draft_batch: %s\n", qtag, err.c_str());
                    ++qbad;
                }
            }
            for (size_t k = 0; k < e1_toks.size(); ++k) {
                const float pe = std::fabs(e1_probs[k] - e0_probs[k]);
                max_perr = std::max(max_perr, pe);
                if (e1_toks[k] != e0_toks[k]) { ++tok_mm; ++qbad; }
                if (!std::isfinite(e1_probs[k]) || pe > 1e-4f) ++qbad;
            }
        }

        ck(g::event_destroy(ev_tap));
        std::printf("[%s] commit_batch_after parity (%s, partial accepts, wrap 2048..2070, reset/abort): "
                    "tok_mm=%d max_perr=%.2e bad=%d\n",
                    qbad == 0 ? "PASS" : "FAIL", qtag, tok_mm, max_perr, qbad);
        return qbad;
    };

    bad += run_early_suite(DFlash2Drafter::WeightQuant::kQ8_0, /*use_opt=*/true, /*kv_f16=*/false, "q8_0_opt1_f32kv");
    bad += run_early_suite(DFlash2Drafter::WeightQuant::kQ8_0, /*use_opt=*/true, /*kv_f16=*/true,  "q8_0_opt1_f16kv");
    bad += run_early_suite(DFlash2Drafter::WeightQuant::kBF16, /*use_opt=*/true, /*kv_f16=*/true,  "bf16_opt1_f16kv_vs_solo");
    bad += run_early_suite(DFlash2Drafter::WeightQuant::kQ8_0, /*use_opt=*/false, /*kv_f16=*/false, "q8_0_opt0_f32kv_vs_solo");
    return bad;
}

// ============================================================================
// 12. draft_batch_mini_tree() Parity vs Graph-OFF + BatchGraphKey Isolation
//     (df2_mini_tree, tree_m, df2_attn_batch)
// ============================================================================

int test_df2_mini_tree_and_graph_key_isolation(const std::string& model_dir) {
    using p::DFlash2Drafter;
    int bad = 0;
    const int N = 512, V = 256, B = 8, nd = B - 1, TAP_N = 2 * N;
    auto h_embed = rand_f32(size_t(V) * N, 24001u, 0.4f);
    auto h_head = rand_f32(size_t(V) * N, 24002u, 0.3f);
    Buffer d_embed(h_embed), d_head(h_head);

    ScopedEnv kv_env("STRATA_POLY_DF2_KV_FP16", "1");
    ScopedEnv ab_env("STRATA_METAL_DF2_ATTN_BATCH", "0");

    DFlash2Drafter d_on, d_off;
    DFlash2Drafter::LoadOptions opts;
    opts.quant = DFlash2Drafter::WeightQuant::kQ8_0;
    std::string err;
    if (!d_on.load(model_dir, 0, err, opts) || !d_off.load(model_dir, 0, err, opts) ||
        !d_on.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) ||
        !d_off.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) ||
        !d_on.bind_head(d_head.ptr, p::kTypeF32, V, {}, err) ||
        !d_off.bind_head(d_head.ptr, p::kTypeF32, V, {}, err)) {
        std::printf("FAIL mini_tree_graph_key setup: %s\n", err.c_str());
        return 1;
    }
    d_on.set_graphs_enabled(true);
    d_off.set_graphs_enabled(false);

    auto h_pref = rand_f32(size_t(12) * TAP_N, 24010u, 0.5f);
    Buffer d_pref(h_pref);
    if (!d_on.context_slot(0, d_pref.as(), 12, 0, err) || !d_off.context_slot(0, d_pref.as(), 12, 0, err)) return 1;
    for (int sl = 1; sl < 4; ++sl) {
        if (!d_on.copy_slot(0, sl, err) || !d_off.copy_slot(0, sl, err)) return 1;
    }
    DFlash2Drafter::BatchSlotReq reqs[4] = {
        {0, 0, 0, 12, 17}, {1, 0, 0, 12, 43}, {2, 0, 0, 12, 91}, {3, 0, 0, 12, 155}};

    const size_t out_n = size_t(4 * nd);
    std::vector<int32_t> t_lin(out_n), t_m5(out_n), t_m5_hit(out_n), t_m5_off(out_n),
        t_m6(out_n), t_m6_off(out_n), t_m5_ab1(out_n), t_m5_ab1_hit(out_n);
    std::vector<float> p_lin(out_n), p_m5(out_n), p_m5_hit(out_n), p_m5_off(out_n),
        p_m6(out_n), p_m6_off(out_n), p_m5_ab1(out_n), p_m5_ab1_hit(out_n);
    int c_m5[4]{}, c_m5_hit[4]{}, c_m5_off[4]{}, c_m6[4]{}, c_m6_off[4]{}, c_m5_ab1[4]{}, c_m5_ab1_hit[4]{};
    p::PolyTreeSpec tr_m5[4]{}, tr_m5_hit[4]{}, tr_m5_off[4]{}, tr_m6[4]{}, tr_m6_off[4]{},
        tr_m5_ab1[4]{}, tr_m5_ab1_hit[4]{};

    auto check_trees = [&](const char* label, const p::PolyTreeSpec* trs, const int* cnts,
                           const std::vector<float>& probs, int max_m) {
        for (int i = 0; i < 4; ++i) {
            if (trs[i].n < 1 || trs[i].n > max_m || cnts[i] != int(trs[i].n) ||
                trs[i].parent[0] != -1 || trs[i].depth[0] != 0) {
                std::printf("FAIL mini_tree_graph_key(%s): invalid tree req=%d n=%d cnt=%d\n",
                            label, i, int(trs[i].n), cnts[i]);
                ++bad;
            }
            for (int j = 0; j < trs[i].n - 1; ++j) {
                const float pv = probs[size_t(i * nd + j)];
                if (!std::isfinite(pv) || pv < 0.0f) {
                    std::printf("FAIL mini_tree_graph_key(%s): bad prob req=%d j=%d p=%g\n", label, i, j, pv);
                    ++bad;
                }
            }
        }
    };

    // 1) Baseline linear draft_batch -> capture 0
    if (!d_on.draft_batch(nullptr, reqs, 4, t_lin.data(), p_lin.data(), nd, err)) {
        std::printf("FAIL mini_tree_graph_key linear: %s\n", err.c_str());
        return 1;
    }
    const double cap0 = d_on.ms_capture;

    // 2) mini_tree tree_m=5, ATTN_BATCH=0 -> recapture (df2_mini_tree isolation)
    if (!d_on.draft_batch_mini_tree(nullptr, reqs, 4, 5, 2, 1.0f, 0.9f, t_m5.data(), p_m5.data(),
                                    nd, c_m5, tr_m5, err) ||
        !d_off.draft_batch_mini_tree(nullptr, reqs, 4, 5, 2, 1.0f, 0.9f, t_m5_off.data(), p_m5_off.data(),
                                     nd, c_m5_off, tr_m5_off, err)) {
        std::printf("FAIL mini_tree_graph_key m5: %s\n", err.c_str());
        return 1;
    }
    const double cap1 = d_on.ms_capture;
    check_trees("m5", tr_m5, c_m5, p_m5, 5);

    // 3) Replay mini_tree tree_m=5, ATTN_BATCH=0 -> cache hit
    if (!d_on.draft_batch_mini_tree(nullptr, reqs, 4, 5, 2, 1.0f, 0.9f, t_m5_hit.data(), p_m5_hit.data(),
                                    nd, c_m5_hit, tr_m5_hit, err)) {
        std::printf("FAIL mini_tree_graph_key m5_hit: %s\n", err.c_str());
        return 1;
    }
    const double cap2 = d_on.ms_capture;

    // 4) mini_tree tree_m=6 -> recapture (tree_m isolation)
    if (!d_on.draft_batch_mini_tree(nullptr, reqs, 4, 6, 2, 1.0f, 0.9f, t_m6.data(), p_m6.data(),
                                    nd, c_m6, tr_m6, err) ||
        !d_off.draft_batch_mini_tree(nullptr, reqs, 4, 6, 2, 1.0f, 0.9f, t_m6_off.data(), p_m6_off.data(),
                                     nd, c_m6_off, tr_m6_off, err)) {
        std::printf("FAIL mini_tree_graph_key m6: %s\n", err.c_str());
        return 1;
    }
    const double cap3 = d_on.ms_capture;
    check_trees("m6", tr_m6, c_m6, p_m6, 6);

    // 5) Enable STRATA_METAL_DF2_ATTN_BATCH=1 -> recapture (df2_attn_batch isolation) + replay hit
    {
        ScopedEnv ab1("STRATA_METAL_DF2_ATTN_BATCH", "1");
        if (!d_on.draft_batch_mini_tree(nullptr, reqs, 4, 5, 2, 1.0f, 0.9f, t_m5_ab1.data(), p_m5_ab1.data(),
                                        nd, c_m5_ab1, tr_m5_ab1, err)) {
            std::printf("FAIL mini_tree_graph_key m5_ab1: %s\n", err.c_str());
            return 1;
        }
        const double cap4 = d_on.ms_capture;
        if (!d_on.draft_batch_mini_tree(nullptr, reqs, 4, 5, 2, 1.0f, 0.9f, t_m5_ab1_hit.data(), p_m5_ab1_hit.data(),
                                        nd, c_m5_ab1_hit, tr_m5_ab1_hit, err)) {
            std::printf("FAIL mini_tree_graph_key m5_ab1_hit: %s\n", err.c_str());
            return 1;
        }
        const double cap5 = d_on.ms_capture;
        if (!(cap1 > cap0) || !(cap3 > cap2) || !(cap4 > cap3)) {
            std::printf("FAIL mini_tree_graph_key: expected recaptures (cap=%.3f %.3f %.3f %.3f %.3f %.3f)\n",
                        cap0, cap1, cap2, cap3, cap4, cap5);
            ++bad;
        }
        if (cap2 != cap1 || cap5 != cap4) {
            std::printf("FAIL mini_tree_graph_key: expected cache hits (cap1=%.3f cap2=%.3f cap4=%.3f cap5=%.3f)\n",
                        cap1, cap2, cap4, cap5);
            ++bad;
        }
    }

    float max_perr = 0.0f;
    for (int i = 0; i < 4; ++i) {
        if (std::memcmp(&tr_m5[i], &tr_m5_off[i], sizeof(p::PolyTreeSpec)) != 0 ||
            std::memcmp(&tr_m5[i], &tr_m5_hit[i], sizeof(p::PolyTreeSpec)) != 0 ||
            std::memcmp(&tr_m6[i], &tr_m6_off[i], sizeof(p::PolyTreeSpec)) != 0 ||
            std::memcmp(&tr_m5_ab1[i], &tr_m5_ab1_hit[i], sizeof(p::PolyTreeSpec)) != 0 ||
            std::memcmp(&tr_m5_ab1[i], &tr_m5_off[i], sizeof(p::PolyTreeSpec)) != 0) {
            std::printf("FAIL mini_tree_graph_key: tree mismatch req=%d\n", i);
            ++bad;
        }
    }
    for (size_t k = 0; k < out_n; ++k) {
        max_perr = std::max(max_perr, std::fabs(p_m5[k] - p_m5_off[k]));
        max_perr = std::max(max_perr, std::fabs(p_m5_ab1[k] - p_m5_off[k]));
        max_perr = std::max(max_perr, std::fabs(p_m6[k] - p_m6_off[k]));
        if (t_m5[k] != t_m5_off[k] || t_m5_hit[k] != t_m5[k] || p_m5_hit[k] != p_m5[k] ||
            t_m6[k] != t_m6_off[k] || t_m5_ab1[k] != t_m5_off[k] ||
            t_m5_ab1_hit[k] != t_m5_ab1[k] || p_m5_ab1_hit[k] != p_m5_ab1[k] ||
            std::fabs(p_m5[k] - p_m5_off[k]) > 1e-5f ||
            std::fabs(p_m5_ab1[k] - p_m5_off[k]) > 2e-3f ||
            std::fabs(p_m6[k] - p_m6_off[k]) > 1e-5f) {
            std::printf("FAIL mini_tree_graph_key: parity mismatch k=%zu\n", k);
            ++bad;
        }
    }

    std::printf("[%s] draft_batch_mini_tree parity + BatchGraphKey isolation (mini_tree/tree_m/df2_attn_batch, max_perr=%.2e): bad=%d\n",
                bad == 0 ? "PASS" : "FAIL", max_perr, bad);
    return bad;
}

// ============================================================================
// 13. Q6_K Compact Head (N=2048, draft_vocab=4099) Batch Parity:
//     Case 1: STRATA_METAL_DENSE_A10=1 (head_planar_q6k=true) + DF2_A10=1 + DF2_Q8_V2=1
//             (n_reqs=4, nd=4 + D=2 + dense_a10=0 orig_head_w fallback + mini-tree)
//     Case 2: STRATA_METAL_DF2_HEAD_TILE_Q6K_N8=1 (head_tile_q6k_n8=true, head_pad_rows=4104)
//             (non-multiple-of-8 padding, df2_topk_part stride, draft_batch + mini-tree)
// ============================================================================

int test_dflash2_batch_q6k_compact_head_a10() {
    using p::DFlash2Drafter;
    namespace md = p::metal_detail;

    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);
    struct RestoreGuard {
        bool prev_opt;
        ~RestoreGuard() {
            p::metal_dense_a10_set_override(-1);
            md::df2_a10_set_override(-1);
            md::df2_q8_v2_set_override(-1);
            g::metal::set_optimize(prev_opt);
        }
    } restore_guard{prev_opt};

    p::metal_dense_a10_set_override(1);
    const bool has_dense_a10 = p::metal_dense_a10_enabled();
    p::metal_dense_a10_set_override(-1);
    const bool has_tile_q6k_n8 =
        p::metal_planar_pack_a10_available() ||
        (g::metal::optimize() && md::hw_topo().gpu_gen >= 16 && p::metal_planar_q6_n8_msl_ready());
    if (!has_dense_a10 && !has_tile_q6k_n8) {
        std::printf("[SKIP] Q6_K compact head batch parity (dense_a10=0, tile_q6k_n8=0 on this GPU)\n");
        return 0;
    }

    int bad = 0;
    const int N = 2048, L = 1, NH = 16, NKV = 4, I = 2048, V = 4200, B = 8, TAP_N = 2 * N;
    const int n_dvocab = 4099;  // non-multiple of 8 -> head_pad_rows == 4104 under TileQ6K_N8

    const std::string tmp_dir =
        (std::filesystem::temp_directory_path() / "poly_batch_df2_q6k_compact_model").string();
    struct DirGuard {
        std::string dir;
        ~DirGuard() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } dir_guard{tmp_dir};
    write_synth_dflash2_dir(tmp_dir, N, L, NH, NKV, I, V, B, {0, 1});

    std::vector<int32_t> curated_vocab;
    curated_vocab.reserve(size_t(n_dvocab));
    for (int i = 0; i < V; ++i) {
        if ((i % 41) == 7 && int(curated_vocab.size()) + (V - i) > n_dvocab) continue;
        if (int(curated_vocab.size()) < n_dvocab) curated_vocab.push_back(i);
    }
    if (int(curated_vocab.size()) != n_dvocab) {
        std::printf("FAIL q6k_compact_head: curated_vocab size=%zu != %d\n", curated_vocab.size(), n_dvocab);
        return 1;
    }

    auto h_embed = rand_f32(size_t(V) * N, 9001u, 0.35f);
    // Realistic Zipf-like LM head scale: 16 spaced rows spanning curated_vocab[0..4098] (including the
    // non-multiple-of-8 tail row 4098) have moderate ~1.4-2.6x norm boost over the 0.25-0.60x background so
    // argmax has a clean margin over ~1e-3 FP16 accumulation delta while keeping non-trivial top-2 probs for mini-tree.
    auto h_head_f32 = rand_f32(size_t(V) * N, 9002u, 0.05f);
    std::vector<float> row_scales(size_t(V), 0.25f);
    for (int r = 0; r < V; ++r) {
        row_scales[size_t(r)] = 0.25f + 0.35f * float((r * 131 + 17) % 1000) / 1000.0f;
    }
    for (int k = 0; k < 16; ++k) {
        const int dv_idx = (k * (n_dvocab - 1)) / 15;
        const int r = curated_vocab[size_t(dv_idx)];
        row_scales[size_t(r)] = 1.40f + 0.08f * float(k);
    }
    for (int r = 0; r < V; ++r) {
        const float rs = row_scales[size_t(r)];
        float* row = h_head_f32.data() + size_t(r) * size_t(N);
        for (int c = 0; c < N; ++c) row[c] *= rs;
    }
    const size_t q6_bytes = strata::kernels::native_mmvq_weight_bytes(14, N, V);
    std::vector<uint8_t> h_head_q6(q6_bytes);
    ggml_quantize_init(GGML_TYPE_Q6_K);
    std::vector<float> imat(size_t(N), 1.0f);
    ggml_quantize_chunk(GGML_TYPE_Q6_K, h_head_f32.data(), h_head_q6.data(), 0, V, N, imat.data());

    Buffer d_embed(h_embed);
    Buffer d_head_q6(q6_bytes);
    d_head_q6.put(h_head_q6.data(), q6_bytes);

    const int pref_len = 8;
    auto h_pref = rand_f32(size_t(pref_len) * TAP_N, 9100u, 0.4f);
    Buffer d_pref(h_pref);

    auto setup_drafter = [&](DFlash2Drafter& d, DFlash2Drafter::WeightQuant wq, bool graphs_on, const char* tag) -> bool {
        DFlash2Drafter::LoadOptions opts;
        opts.quant = wq;
        std::string err;
        if (!d.load(tmp_dir, 0, err, opts)) {
            std::printf("FAIL %s: load: %s\n", tag, err.c_str());
            return false;
        }
        d.set_graphs_enabled(graphs_on);
        if (!d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err)) {
            std::printf("FAIL %s: bind_device_embed: %s\n", tag, err.c_str());
            return false;
        }
        if (!d.bind_head(d_head_q6.ptr, 14u, V, curated_vocab, err)) {
            std::printf("FAIL %s: bind_head Q6_K(4099): %s\n", tag, err.c_str());
            return false;
        }
        return true;
    };

    auto verify_batch_vs_solo = [&](const char* cname, DFlash2Drafter::WeightQuant wq,
                                    bool enable_dense_a10, bool enable_df2_a10,
                                    bool enable_tile_q6k_n8, bool test_dense_fallback) -> int {
        int cbad = 0;
        ScopedEnv e_tile("STRATA_METAL_DF2_HEAD_TILE_Q6K_N8", enable_tile_q6k_n8 ? "1" : "0");
        ScopedEnv e_plan("STRATA_METAL_DF2_PLANAR_HEAD", "1");
        ScopedEnv e_solo("STRATA_METAL_DF2_A10_SOLO_HEAD", "1");
        ScopedEnv e_kv16("STRATA_POLY_DF2_KV_FP16", "1");
        ScopedEnv e_ab("STRATA_METAL_DF2_ATTN_BATCH", "1");
        p::metal_dense_a10_set_override(enable_dense_a10 ? 1 : 0);
        md::df2_a10_set_override(enable_df2_a10 ? 1 : 0);
        md::df2_q8_v2_set_override(enable_df2_a10 ? 1 : 0);

        DFlash2Drafter b_on, b_off;
        std::vector<DFlash2Drafter> refs(4);
        if (!setup_drafter(b_on, wq, true, cname) || !setup_drafter(b_off, wq, false, cname)) return 1;
        for (int i = 0; i < 4; ++i) {
            if (!setup_drafter(refs[size_t(i)], wq, false, cname)) return 1;
        }

        std::string err;
        if (!b_on.context_slot(0, d_pref.as(), pref_len, 0, err) ||
            !b_off.context_slot(0, d_pref.as(), pref_len, 0, err)) {
            std::printf("FAIL %s: context_slot(0): %s\n", cname, err.c_str());
            return 1;
        }
        for (int i = 0; i < 4; ++i) {
            if (!b_on.copy_slot(0, i + 1, err) || !b_off.copy_slot(0, i + 1, err) ||
                !refs[size_t(i)].context(d_pref.as(), pref_len, 0, err)) {
                std::printf("FAIL %s: copy/context slot %d: %s\n", cname, i + 1, err.c_str());
                return 1;
            }
        }
        float* land_on = b_on.batch_landing(err);
        float* land_off = b_off.batch_landing(err);
        if (!land_on || !land_off) {
            std::printf("FAIL %s: batch_landing: %s\n", cname, err.c_str());
            return 1;
        }

        const int nd4 = 4;
        const int nd_solo = B - 1;
        int64_t pos[4] = {pref_len, pref_len, pref_len, pref_len};
        int tok_mismatch = 0;
        float max_perr = 0.0f;

        // Two rounds of n_reqs=4, nd=4 (D=16: capture + graph replay).
        // Every non-zero n_new >= 4 so solo refs[i] and draft_batch both take the same FP16 a10_fc/a10_kv path.
        const int r_nnew[2][4] = {{4, 4, 4, 4}, {4, 0, 4, 4}};
        const int32_t r_anc[2][4] = {{17, 513, 2041, 3999}, {23, 701, 1888, 3511}};
        for (int rd = 0; rd < 2; ++rd) {
            std::vector<float> h_land(size_t(32) * TAP_N, 0.0f);
            DFlash2Drafter::BatchSlotReq reqs[4]{};
            int off = 0;
            std::vector<std::vector<float>> ref_taps(4);
            for (int i = 0; i < 4; ++i) {
                const int nn = r_nnew[rd][i];
                reqs[i] = {i + 1, off, nn, pos[i], r_anc[rd][i]};
                if (nn > 0) {
                    ref_taps[size_t(i)] = rand_f32(size_t(nn) * TAP_N, 9200u + uint32_t(rd * 100 + i * 19), 0.4f);
                    std::memcpy(h_land.data() + size_t(off) * TAP_N, ref_taps[size_t(i)].data(),
                                ref_taps[size_t(i)].size() * 4u);
                    off += nn;
                }
            }
            ck(g::memcpy_sync(land_on, h_land.data(), h_land.size() * 4u, g::kHostToDevice));
            ck(g::memcpy_sync(land_off, h_land.data(), h_land.size() * 4u, g::kHostToDevice));

            std::vector<int32_t> ton(size_t(4 * nd4), 0), toff(size_t(4 * nd4), 0);
            std::vector<float> pon(size_t(4 * nd4), 0.0f), poff(size_t(4 * nd4), 0.0f);
            if (!b_on.draft_batch(land_on, reqs, 4, ton.data(), pon.data(), nd4, err, nd4) ||
                !b_off.draft_batch(land_off, reqs, 4, toff.data(), poff.data(), nd4, err, nd4)) {
                std::printf("FAIL %s rd=%d draft_batch(4x4): %s\n", cname, rd, err.c_str());
                return cbad + 1;
            }
            for (int i = 0; i < 4; ++i) {
                std::vector<int32_t> rt(size_t(nd_solo), 0);
                std::vector<float> rp(size_t(nd_solo), 0.0f);
                Buffer dtap(std::max<size_t>(ref_taps[size_t(i)].size(), 1u) * 4u);
                if (!ref_taps[size_t(i)].empty())
                    dtap.put(ref_taps[size_t(i)].data(), ref_taps[size_t(i)].size() * 4u);
                if (!refs[size_t(i)].draft(ref_taps[size_t(i)].empty() ? nullptr : dtap.as(),
                                           r_nnew[rd][i], pos[i], r_anc[rd][i],
                                           rt.data(), rp.data(), err)) {
                    std::printf("FAIL %s rd=%d ref[%d].draft: %s\n", cname, rd, i, err.c_str());
                    return cbad + 1;
                }
                pos[i] += r_nnew[rd][i];
                for (int j = 0; j < nd4; ++j) {
                    const size_t idx = size_t(i * nd4 + j);
                    const float pe_g = std::fabs(pon[idx] - poff[idx]);
                    const float pe_r = std::fabs(pon[idx] - rp[size_t(j)]);
                    max_perr = std::max({max_perr, pe_g, pe_r});
                    if (ton[idx] != toff[idx] || ton[idx] != rt[size_t(j)]) {
                        ++tok_mismatch;
                        ++cbad;
                        if (tok_mismatch <= 8) {
                            std::printf("  MISMATCH %s rd=%d req=%d j=%d on=%d off=%d ref=%d (p=%.5f/%.5f/%.5f)\n",
                                        cname, rd, i, j, ton[idx], toff[idx], rt[size_t(j)],
                                        pon[idx], poff[idx], rp[size_t(j)]);
                        }
                    }
                    if (!std::isfinite(pon[idx]) || pe_g > 1e-5f || pe_r > 2e-3f) ++cbad;
                    if (!std::binary_search(curated_vocab.begin(), curated_vocab.end(), ton[idx])) {
                        std::printf("  OOV %s rd=%d tok=%d\n", cname, rd, ton[idx]);
                        ++cbad;
                    }
                }
            }
        }

        // Mini-tree parity (4 reqs, tree_m=5, max_width=2, graph ON vs OFF)
        {
            DFlash2Drafter::BatchSlotReq mt_reqs[4]{};
            for (int i = 0; i < 4; ++i) mt_reqs[i] = {i + 1, 0, 0, pos[i], r_anc[1][i]};
            std::vector<int32_t> mt_on(size_t(4 * nd4), 0), mt_off(size_t(4 * nd4), 0);
            std::vector<float> mp_on(size_t(4 * nd4), 0.0f), mp_off(size_t(4 * nd4), 0.0f);
            int cnt_on[4]{}, cnt_off[4]{};
            p::PolyTreeSpec tr_on[4]{}, tr_off[4]{};
            if (!b_on.draft_batch_mini_tree(nullptr, mt_reqs, 4, 5, 2, 1.0f, 0.9f,
                                            mt_on.data(), mp_on.data(), nd4, cnt_on, tr_on, err, nd4) ||
                !b_off.draft_batch_mini_tree(nullptr, mt_reqs, 4, 5, 2, 1.0f, 0.9f,
                                             mt_off.data(), mp_off.data(), nd4, cnt_off, tr_off, err, nd4)) {
                std::printf("FAIL %s draft_batch_mini_tree: %s\n", cname, err.c_str());
                ++cbad;
            } else {
                for (int i = 0; i < 4; ++i) {
                    if (cnt_on[i] != cnt_off[i] || tr_on[i].n < 2 || tr_on[i].n > 5 ||
                        std::memcmp(&tr_on[i], &tr_off[i], sizeof(p::PolyTreeSpec)) != 0) {
                        std::printf("FAIL %s mini_tree spec mismatch req=%d\n", cname, i);
                        ++cbad;
                    }
                    for (int j = 0; j < tr_on[i].n - 1; ++j) {
                        const size_t idx = size_t(i * nd4 + j);
                        const float pe = std::fabs(mp_on[idx] - mp_off[idx]);
                        max_perr = std::max(max_perr, pe);
                        if (mt_on[idx] != mt_off[idx] || !std::isfinite(mp_on[idx]) || pe > 1e-5f ||
                            !std::binary_search(curated_vocab.begin(), curated_vocab.end(), mt_on[idx])) {
                            std::printf("FAIL %s mini_tree tok/prob mismatch req=%d j=%d\n", cname, i, j);
                            ++cbad;
                        }
                    }
                }
            }
        }

        // Small-D check (n_reqs=1, nd=2 -> D=2 < 4) + dense_a10=0 fallback on planar-repacked head (orig_head_w!)
        {
            DFlash2Drafter::BatchSlotReq r1{1, 0, 0, pos[0], 311};
            std::vector<int32_t> t1_on(2, 0), t1_off(2, 0), rt_solo(size_t(nd_solo), 0);
            std::vector<float> p1_on(2, 0.0f), p1_off(2, 0.0f), rp_solo(size_t(nd_solo), 0.0f);
            if (!b_on.draft_batch(nullptr, &r1, 1, t1_on.data(), p1_on.data(), 2, err, 2) ||
                !b_off.draft_batch(nullptr, &r1, 1, t1_off.data(), p1_off.data(), 2, err, 2) ||
                !refs[0].draft(nullptr, 0, pos[0], 311, rt_solo.data(), rp_solo.data(), err)) {
                std::printf("FAIL %s small-D(1x2): %s\n", cname, err.c_str());
                ++cbad;
            } else {
                for (int j = 0; j < 2; ++j) {
                    const float pe_g = std::fabs(p1_on[size_t(j)] - p1_off[size_t(j)]);
                    const float pe_r = std::fabs(p1_on[size_t(j)] - rp_solo[size_t(j)]);
                    max_perr = std::max({max_perr, pe_g, pe_r});
                    if (t1_on[size_t(j)] != t1_off[size_t(j)] || t1_on[size_t(j)] != rt_solo[size_t(j)] ||
                        pe_g > 1e-5f || pe_r > 5e-3f) {
                        ++tok_mismatch;
                        ++cbad;
                    }
                }
            }

            if (test_dense_fallback) {
                // Disable dense_a10 AFTER bind_head(head_planar_q6k=true): forces !a10_head fallback onto orig_head_w
                // via mmvq_rows_indexed (must NOT feed planar head_w to native_mmvq) and verifies BatchGraphKey::dense_a10!
                p::metal_dense_a10_set_override(0);
                DFlash2Drafter ref_fb;
                if (!setup_drafter(ref_fb, wq, false, "q6k_planar_fallback_ref") ||
                    !ref_fb.context(d_pref.as(), pref_len, 0, err)) {
                    ++cbad;
                } else {
                    // Sync ref_fb slot to slot 1's exact context via fresh reset on slot 1 + pref_len
                    b_on.reset_slot(1);
                    if (!b_on.copy_slot(0, 1, err)) {
                        ++cbad;
                    } else {
                        DFlash2Drafter::BatchSlotReq rfb{1, 0, 0, pref_len, 409};
                        const double cap_before = b_on.ms_capture;
                        std::vector<int32_t> tfb(2, 0), rtf(size_t(nd_solo), 0);
                        std::vector<float> pfb(2, 0.0f), rpf(size_t(nd_solo), 0.0f);
                        if (!b_on.draft_batch(nullptr, &rfb, 1, tfb.data(), pfb.data(), 2, err, 2) ||
                            !ref_fb.draft(nullptr, 0, pref_len, 409, rtf.data(), rpf.data(), err)) {
                            std::printf("FAIL %s orig_head_w fallback: %s\n", cname, err.c_str());
                            ++cbad;
                        } else {
                            if (b_on.ms_capture <= cap_before) {
                                std::printf("FAIL %s expected BatchGraphKey::dense_a10 recapture\n", cname);
                                ++cbad;
                            }
                            for (int j = 0; j < 2; ++j) {
                                const float pe = std::fabs(pfb[size_t(j)] - rpf[size_t(j)]);
                                max_perr = std::max(max_perr, pe);
                                if (tfb[size_t(j)] != rtf[size_t(j)] || !std::isfinite(pfb[size_t(j)]) || pe > 5e-3f) {
                                    std::printf("FAIL %s orig_head_w fallback j=%d got=%d(%.5f) ref=%d(%.5f)\n",
                                                cname, j, tfb[size_t(j)], pfb[size_t(j)], rtf[size_t(j)], rpf[size_t(j)]);
                                    ++cbad;
                                }
                            }
                        }
                    }
                }
                p::metal_dense_a10_set_override(enable_dense_a10 ? 1 : 0);
            }
        }

        std::printf("[%s] Q6_K compact head (N=%d, dvocab=%d) %s: tok_mismatch=%d max_perr=%.2e bad=%d\n",
                    cbad == 0 ? "PASS" : "FAIL", N, n_dvocab, cname, tok_mismatch, max_perr, cbad);
        return cbad;
    };

    if (has_dense_a10) {
        bad += verify_batch_vs_solo("planar_q6k_head_only", DFlash2Drafter::WeightQuant::kBF16,
                                    /*dense_a10=*/true, /*df2_a10=*/false,
                                    /*tile_q6k_n8=*/false, /*test_dense_fallback=*/false);
        bad += verify_batch_vs_solo("planar_q6k_a10_v2", DFlash2Drafter::WeightQuant::kQ8_0,
                                    /*dense_a10=*/true, /*df2_a10=*/true,
                                    /*tile_q6k_n8=*/false, /*test_dense_fallback=*/true);
    } else {
        std::printf("[SKIP] Q6_K compact head Case 1 (planar_q6k requires Apple10 dense_a10)\n");
    }
    if (has_tile_q6k_n8) {
        bad += verify_batch_vs_solo("tile_q6k_n8_head_only", DFlash2Drafter::WeightQuant::kBF16,
                                    /*dense_a10=*/has_dense_a10, /*df2_a10=*/false,
                                    /*tile_q6k_n8=*/true, /*test_dense_fallback=*/false);
        bad += verify_batch_vs_solo("tile_q6k_n8_pad4104", DFlash2Drafter::WeightQuant::kQ8_0,
                                    /*dense_a10=*/has_dense_a10, /*df2_a10=*/has_dense_a10,
                                    /*tile_q6k_n8=*/true, /*test_dense_fallback=*/false);
    } else {
        std::printf("[SKIP] Q6_K compact head Case 2 (tile_q6k_n8_pad4104 requires Apple9+ TileQ6K_N8)\n");
    }

    return bad;
}

}  // namespace

int main() {
    int ndev = 0;
    if (g::device_count(&ndev) != g::kSuccess || ndev <= 0) {
        std::printf("SKIP poly_batch_df2_metal_test: no Metal device\n");
        return 77;
    }
    ck(g::set_device(0));
    g::Stream s = nullptr;
    ck(g::stream_create(&s));

    int bad = 0;
    bad += test_gdn_ro_seqs(s, false);
    bad += test_gdn_ro_seqs(s, true);
    bad += test_ple_ro_seqs(s);

    const std::string tmp_dir =
        (std::filesystem::temp_directory_path() / "poly_batch_df2_metal_test_model").string();
    write_synth_dflash2_dir(tmp_dir, /*N=*/512, /*L=*/2, /*NH=*/4, /*NKV=*/1, /*I=*/512, /*V=*/256, /*B=*/8, {0, 1});

    bad += test_dflash2_batch_slots(tmp_dir, p::DFlash2Drafter::WeightQuant::kBF16, true, "bf16_dev_embed");
    bad += test_dflash2_batch_slots(tmp_dir, p::DFlash2Drafter::WeightQuant::kQ4_0, true, "q4_0_dev_embed");
    bad += test_dflash2_batch_slots(tmp_dir, p::DFlash2Drafter::WeightQuant::kQ8_0, true, "q8_0_dev_embed");
    bad += test_dflash2_batch_slots(tmp_dir, p::DFlash2Drafter::WeightQuant::kQ4_0, false, "q4_0_host_embed");
    bad += test_dflash2_batch_graphs(tmp_dir, true, "dev_embed");
    bad += test_dflash2_batch_graphs(tmp_dir, false, "host_embed");
    bad += test_dflash2_batch_head_indexed(tmp_dir);
    bad += test_dflash2_kv_fp16_parity(tmp_dir);
    bad += test_df2_attn_batch_f16_parity(s);
    bad += test_dflash2_context_slot_async_parity(tmp_dir);
    bad += test_dflash2_dynamic_nd_override_no_thrash(tmp_dir);
    bad += test_batch_draft_cap_tracker_state_machine();
    bad += test_dflash2_batch_early_commit_parity(s, tmp_dir);
    bad += test_df2_mini_tree_and_graph_key_isolation(tmp_dir);
    bad += test_dflash2_batch_q6k_compact_head_a10();

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    ck(g::stream_destroy(s));

    if (bad) {
        std::printf("poly_batch_df2_metal_test: FAILED (%d errors)\n", bad);
        return 1;
    }
    std::printf("poly_batch_df2_metal_test: ALL PASSED\n");
    return 0;
}
