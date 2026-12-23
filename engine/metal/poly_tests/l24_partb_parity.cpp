// metal/poly_tests/l24_partb_parity.cpp - Unit parity tests for 64-way Metal concurrency:
// 64-slot GDN/PLE/Idx/DFlash2 descriptor expansion, 64-seq mutable GDN, RO-GDN, RO-PLE,
// 64-row FP32 & FP16 idx_pool store, and chunked 64-row KV+QSA attend parity.
#include "test_utils.hpp"
#include "dflash2_poly.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace p = strata::poly;

static_assert(p::DFlash2Drafter::kMaxBatchSlots == 65, "DFlash2Drafter::kMaxBatchSlots must be 65 (slot 0 + lazy 1..64)");
static_assert(p::Q4GdnRoSeqs::kMaxSeqs == 64, "Q4GdnRoSeqs::kMaxSeqs must be 64");
static_assert(p::Q4PleRoSeqs::kMaxSeqs == 64, "Q4PleRoSeqs::kMaxSeqs must be 64");
static_assert(p::Q4TreeSeqsDesc::kMaxSeqs == 64, "Q4TreeSeqsDesc::kMaxSeqs must be 64");
static_assert(p::Q4IdxSeqs::kMax == 64, "Q4IdxSeqs::kMax must be 64");
static_assert(p::Q4IdxSeqsF16::kMax == 64, "Q4IdxSeqsF16::kMax must be 64");
static_assert(p::Q4GdnMutSeqs::kMaxSeqs == 64, "Q4GdnMutSeqs::kMaxSeqs must be 64");
static_assert(p::Q4MetalKvSeqs::kMax == 32, "Q4MetalKvSeqs::kMax stays 32 (< 4096 B setBytes)");

namespace {

constexpr int kDim = 128;
constexpr int kIdxRawRing = 128;

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

int compare_exact_or_tol(const std::vector<float>& got, const std::vector<float>& ref,
                         const char* label, float eps) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    return compare(got, ref, label, eps);
}

int test_gdn_mut_seqs_64(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    constexpr int vh = 4, kh = 2, n_seqs = 64;
    const int ch = 2 * kh + vh;
    const int cdim = ch * kDim;
    const int dinner = vh * kDim;
    const float eps = 1e-5f;
    const size_t past_n = size_t(cdim) * 3;
    const size_t st_n = size_t(vh) * kDim * kDim;

    for (bool mixed : {false, true}) {
        std::vector<int> firsts(n_seqs), srows(n_seqs);
        int total_rows = 0;
        for (int si = 0; si < n_seqs; ++si) {
            firsts[si] = total_rows;
            srows[si] = (mixed && (si & 1)) ? 2 : 1;
            total_rows += srows[si];
        }

        const auto qg = rand_vec(size_t(total_rows) * (cdim + dinner), rng, -0.5f, 0.5f);
        const auto ba = rand_vec(size_t(total_rows) * (2 * vh), rng, -0.5f, 0.5f);
        const auto cw = rand_vec(size_t(cdim) * 4, rng, -0.3f, 0.3f);
        const auto dt = rand_vec(vh, rng, -0.2f, 0.2f);
        const auto av = rand_vec(vh, rng, -0.8f, -0.1f);
        const auto on = rand_vec(kDim, rng, 0.5f, 1.5f);

        Buffer d_qg(qg), d_ba(ba), d_cw(cw), d_dt(dt), d_av(av), d_on(on);
        Buffer d_qkv(size_t(total_rows) * cdim * 4), d_al(size_t(total_rows) * vh * 4),
            d_be(size_t(total_rows) * vh * 4), d_out(size_t(total_rows) * dinner * 4);
        const size_t q8_row_b = size_t(dinner >> 5) * 36ULL;
        Buffer d_xq(size_t(total_rows) * q8_row_b);

        std::vector<std::unique_ptr<Buffer>> past_mut, st_mut, past_ref, st_ref;
        past_mut.reserve(n_seqs);
        st_mut.reserve(n_seqs);
        past_ref.reserve(n_seqs);
        st_ref.reserve(n_seqs);

        p::Q4GdnMutSeqs segs{};
        segs.n = n_seqs;
        for (int si = 0; si < n_seqs; ++si) {
            const auto p0 = rand_vec(past_n, rng, -0.4f, 0.4f);
            const auto st0 = rand_vec(st_n, rng, -0.15f, 0.15f);
            past_mut.push_back(std::make_unique<Buffer>(p0));
            past_ref.push_back(std::make_unique<Buffer>(p0));
            st_mut.push_back(std::make_unique<Buffer>(st0));
            st_ref.push_back(std::make_unique<Buffer>(st0));
            segs.first[si] = firsts[si];
            segs.rows[si] = srows[si];
            segs.past[si] = past_mut[si]->as();
            segs.state[si] = st_mut[si]->as();
        }

        p::q4_gdn_decode_fused_seqs_64(d_qg.as(), d_ba.as(), d_cw.as(), segs,
                                       d_qkv.as(), d_al.as(), d_be.as(),
                                       d_dt.as(), d_av.as(), d_on.as(),
                                       d_out.as(), d_xq.ptr, kDim, vh, kh, total_rows,
                                       eps, s, 0);
        ck(g::stream_synchronize(s));
        const auto got_out = d_out.read(size_t(total_rows) * dinner);
        const auto got_xq = d_xq.read<uint8_t>(size_t(total_rows) * q8_row_b);

        Buffer d_out_ref(size_t(total_rows) * dinner * 4);
        Buffer d_xq_ref(size_t(total_rows) * q8_row_b);
        Buffer d_qkv_r(size_t(total_rows) * cdim * 4), d_al_r(size_t(total_rows) * vh * 4),
            d_be_r(size_t(total_rows) * vh * 4);
        for (int si = 0; si < n_seqs; ++si) {
            const int f = firsts[si];
            const int m = srows[si];
            p::q4_gdn_decode_fused(
                d_qg.as() + size_t(f) * (cdim + dinner),
                d_ba.as() + size_t(f) * (2 * vh),
                d_cw.as(), past_ref[si]->as(),
                d_qkv_r.as() + size_t(f) * cdim,
                d_al_r.as() + size_t(f) * vh,
                d_be_r.as() + size_t(f) * vh,
                d_dt.as(), d_av.as(), st_ref[si]->as(), d_on.as(),
                d_out_ref.as() + size_t(f) * dinner,
                d_xq_ref.as<uint8_t>() + size_t(f) * q8_row_b,
                kDim, vh, kh, m, eps, s, nullptr, nullptr, 0, 0, 0, nullptr);
        }
        ck(g::stream_synchronize(s));
        const auto ref_out = d_out_ref.read(size_t(total_rows) * dinner);
        const auto ref_xq = d_xq_ref.read<uint8_t>(size_t(total_rows) * q8_row_b);

        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "gdn_mut_seqs_64(rows=%d).out", total_rows);
        bad += compare_exact_or_tol(got_out, ref_out, lbl, 1e-5f);
        int xq_bad = 0;
        for (size_t i = 0; i < ref_xq.size(); ++i) xq_bad += (got_xq[i] != ref_xq[i]);
        std::printf("%s.xq: %d byte mismatches\n", lbl, xq_bad);
        bad += xq_bad;

        int past_bad = 0, st_bad = 0;
        for (int si = 0; si < n_seqs; ++si) {
            const auto pm = past_mut[si]->read(past_n);
            const auto pr = past_ref[si]->read(past_n);
            for (size_t i = 0; i < past_n; ++i) past_bad += (std::abs(pm[i] - pr[i]) > 1e-6f);
            const auto sm = st_mut[si]->read(st_n);
            const auto sr = st_ref[si]->read(st_n);
            for (size_t i = 0; i < st_n; ++i) st_bad += (std::abs(sm[i] - sr[i]) > 1e-6f);
        }
        std::printf("%s.state: past_bad=%d st_bad=%d\n", lbl, past_bad, st_bad);
        bad += past_bad + st_bad;
    }
    return bad;
}

int test_gdn_ro_seqs_64(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    constexpr int vh = 4, kh = 2, n_seqs = 64, total_rows = 64;
    const int ch = 2 * kh + vh;
    const int cdim = ch * kDim;
    const int dinner = vh * kDim;
    const float eps = 1e-5f;
    const size_t past_n = size_t(cdim) * 3;
    const size_t st_n = size_t(vh) * kDim * kDim;

    const auto qg = rand_vec(size_t(total_rows) * (cdim + dinner), rng, -0.5f, 0.5f);
    const auto ba = rand_vec(size_t(total_rows) * (2 * vh), rng, -0.5f, 0.5f);
    const auto cw = rand_vec(size_t(cdim) * 4, rng, -0.3f, 0.3f);
    const auto dt = rand_vec(vh, rng, -0.2f, 0.2f);
    const auto av = rand_vec(vh, rng, -0.8f, -0.1f);
    const auto on = rand_vec(kDim, rng, 0.5f, 1.5f);

    Buffer d_qg(qg), d_ba(ba), d_cw(cw), d_dt(dt), d_av(av), d_on(on);
    Buffer d_raw(size_t(total_rows) * cdim * 4), d_qkv(size_t(total_rows) * cdim * 4);
    Buffer d_al(size_t(total_rows) * vh * 4), d_be(size_t(total_rows) * vh * 4);
    Buffer d_out(size_t(total_rows) * dinner * 4);

    Buffer d_raw_r(size_t(total_rows) * cdim * 4), d_qkv_r(size_t(total_rows) * cdim * 4);
    Buffer d_al_r(size_t(total_rows) * vh * 4), d_be_r(size_t(total_rows) * vh * 4);
    Buffer d_out_r(size_t(total_rows) * dinner * 4);

    std::vector<std::unique_ptr<Buffer>> pasts, states;
    std::vector<std::vector<float>> p_orig(n_seqs), st_orig_f(n_seqs);
    p::Q4GdnRoSeqs segs{};
    segs.n = n_seqs;
    for (int si = 0; si < n_seqs; ++si) {
        p_orig[si] = rand_vec(past_n, rng, -0.4f, 0.4f);
        st_orig_f[si] = rand_vec(st_n, rng, -0.15f, 0.15f);
        pasts.push_back(std::make_unique<Buffer>(p_orig[si]));
        states.push_back(std::make_unique<Buffer>(st_orig_f[si]));
        segs.first[si] = si;
        segs.rows[si] = 1;
        segs.past[si] = pasts[si]->as();
        segs.state[si] = states[si]->as();
    }

    p::q4_gdn_decode_fused_ro_seqs(d_qg.as(), d_ba.as(), d_cw.as(), segs,
                                   d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                                   d_dt.as(), d_av.as(), d_on.as(), d_out.as(), nullptr,
                                   kDim, vh, kh, total_rows, eps, s);
    for (int si = 0; si < n_seqs; ++si) {
        p::q4_gdn_decode_fused_ro(
            d_qg.as() + size_t(si) * (cdim + dinner),
            d_ba.as() + size_t(si) * (2 * vh),
            d_cw.as(), pasts[si]->as(),
            d_raw_r.as() + size_t(si) * cdim,
            d_qkv_r.as() + size_t(si) * cdim,
            d_al_r.as() + size_t(si) * vh,
            d_be_r.as() + size_t(si) * vh,
            d_dt.as(), d_av.as(), states[si]->as(), d_on.as(),
            d_out_r.as() + size_t(si) * dinner, nullptr,
            kDim, vh, kh, 1, eps, s);
    }
    ck(g::stream_synchronize(s));

    bad += compare_exact_or_tol(d_out.read(size_t(total_rows) * dinner),
                                d_out_r.read(size_t(total_rows) * dinner), "gdn_ro_seqs_64.out", 1e-5f);
    bad += compare_exact_or_tol(d_qkv.read(size_t(total_rows) * cdim),
                                d_qkv_r.read(size_t(total_rows) * cdim), "gdn_ro_seqs_64.qkv", 1e-5f);

    int ro_bad = 0;
    for (int si = 0; si < n_seqs; ++si) {
        const auto pa = pasts[si]->read(past_n);
        for (size_t i = 0; i < past_n; ++i) ro_bad += (pa[i] != p_orig[si][i]);
        const auto sa = states[si]->read(st_n);
        for (size_t i = 0; i < st_n; ++i) ro_bad += (sa[i] != st_orig_f[si][i]);
    }
    std::printf("gdn_ro_seqs_64.ro_untouched: %d mismatches\n", ro_bad);
    bad += ro_bad;
    return bad;
}

int test_ple_ro_seqs_64(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    constexpr int channels = 256, conv_k = 4, dil = 1, n_seqs = 64;
    const int hlen = (conv_k - 1) * dil;
    int total_rows = 0;
    std::vector<int> firsts(n_seqs), srows(n_seqs);
    for (int si = 0; si < n_seqs; ++si) {
        firsts[si] = total_rows;
        srows[si] = (si & 1) ? 2 : 1;
        total_rows += srows[si];
    }

    const auto cin = rand_vec(size_t(total_rows) * channels, rng, -0.5f, 0.5f);
    const auto gtd = rand_vec(size_t(total_rows) * channels, rng, -0.5f, 0.5f);
    const auto wc = rand_vec(size_t(channels) * conv_k, rng, -0.3f, 0.3f);
    const auto hid0 = rand_vec(size_t(total_rows) * channels, rng, -0.5f, 0.5f);

    Buffer d_cin(cin), d_gtd(gtd), d_wc(wc);
    Buffer d_ro(size_t(total_rows) * channels * 4), d_hid(hid0);
    Buffer d_ro_r(size_t(total_rows) * channels * 4), d_hid_r(hid0);

    std::vector<std::unique_ptr<Buffer>> hists;
    std::vector<std::vector<float>> h_orig(n_seqs);
    p::Q4PleRoSeqs segs{};
    segs.n = n_seqs;
    for (int si = 0; si < n_seqs; ++si) {
        h_orig[si] = rand_vec(size_t(channels) * hlen, rng, -0.4f, 0.4f);
        hists.push_back(std::make_unique<Buffer>(h_orig[si]));
        segs.first[si] = firsts[si];
        segs.rows[si] = srows[si];
        segs.hist[si] = hists[si]->as();
    }

    p::q4_ple_conv_res_ro_seqs(d_cin.as(), d_gtd.as(), d_wc.as(), segs, d_ro.as(), d_hid.as(),
                               channels, conv_k, dil, total_rows, s);
    for (int si = 0; si < n_seqs; ++si) {
        const size_t off = size_t(firsts[si]) * channels;
        p::q4_ple_conv_res_ro(d_cin.as() + off, d_gtd.as() + off, d_wc.as(), hists[si]->as(),
                              d_ro_r.as() + off, d_hid_r.as() + off, channels, conv_k, dil, srows[si], s);
    }
    ck(g::stream_synchronize(s));

    bad += compare_exact_or_tol(d_hid.read(size_t(total_rows) * channels),
                                d_hid_r.read(size_t(total_rows) * channels), "ple_ro_seqs_64.hidden", 1e-5f);
    bad += compare_exact_or_tol(d_ro.read(size_t(total_rows) * channels),
                                d_ro_r.read(size_t(total_rows) * channels), "ple_ro_seqs_64.ro_in", 1e-6f);
    int ro_bad = 0;
    for (int si = 0; si < n_seqs; ++si) {
        const auto ha = hists[si]->read(size_t(channels) * hlen);
        for (size_t i = 0; i < ha.size(); ++i) ro_bad += (ha[i] != h_orig[si][i]);
    }
    std::printf("ple_ro_seqs_64.ro_untouched: %d mismatches\n", ro_bad);
    bad += ro_bad;
    return bad;
}

int test_idx_store_pool_seqs_64(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    constexpr int idx_dim = 128, idx_block = 4, n_rot = 64, sections = 0, rows = 64;
    constexpr int max_blocks = 8;
    const float theta_scale = 0.8f, eps = 1e-5f;
    const size_t ring_n = size_t(kIdxRawRing) * idx_dim;
    const size_t pool_n = size_t(max_blocks) * idx_dim;

    for (bool pool_f16 : {false, true}) {
        const auto kraw = rand_vec(size_t(rows) * idx_dim, rng, -0.5f, 0.5f);
        const auto wn = rand_vec(idx_dim, rng, 0.5f, 1.5f);
        std::vector<long long> at(size_t(rows) * 2);
        for (int r = 0; r < rows; ++r) {
            at[2 * r] = (r % 2 == 0) ? 7 : 10;   // half complete a block (7 % 4 == 3), half don't
            at[2 * r + 1] = 3 + (r % 5);
        }

        Buffer d_kraw(kraw), d_wn(wn), d_at(at.size() * sizeof(long long));
        d_at.put(at.data(), at.size() * sizeof(long long));

        std::vector<std::unique_ptr<Buffer>> rings_b, pools_b, rings_r, pools_r;
        if (pool_f16) {
            p::Q4IdxSeqsF16 seqs{};
            for (int r = 0; r < rows; ++r) {
                const auto r0 = rand_vec(ring_n, rng, -0.4f, 0.4f);
                std::vector<uint16_t> p0(pool_n, 0);
                rings_b.push_back(std::make_unique<Buffer>(r0));
                rings_r.push_back(std::make_unique<Buffer>(r0));
                auto pb = std::make_unique<Buffer>(pool_n * 2ULL);
                auto pr = std::make_unique<Buffer>(pool_n * 2ULL);
                pb->put(p0.data(), pool_n * 2ULL);
                pr->put(p0.data(), pool_n * 2ULL);
                pools_b.push_back(std::move(pb));
                pools_r.push_back(std::move(pr));
                seqs.raw_ring[r] = rings_b[r]->as();
                seqs.pool[r] = pools_b[r]->as<uint16_t>();
            }
            p::q4_idx_store_pool_seqs_f16(d_kraw.as(), d_wn.as(), seqs, d_at.as<long long>(),
                                          idx_dim, idx_block, n_rot, theta_scale, sections, rows, eps, s);
            for (int r = 0; r < rows; ++r) {
                p::q4_idx_store_pool_f16(d_kraw.as() + size_t(r) * idx_dim, d_wn.as(),
                                         rings_r[r]->as(), pools_r[r]->as<uint16_t>(),
                                         idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 1, eps, s,
                                         d_at.as<long long>() + 2 * r);
            }
        } else {
            p::Q4IdxSeqs seqs{};
            for (int r = 0; r < rows; ++r) {
                const auto r0 = rand_vec(ring_n, rng, -0.4f, 0.4f);
                std::vector<float> p0(pool_n, 0.0f);
                rings_b.push_back(std::make_unique<Buffer>(r0));
                rings_r.push_back(std::make_unique<Buffer>(r0));
                pools_b.push_back(std::make_unique<Buffer>(p0));
                pools_r.push_back(std::make_unique<Buffer>(p0));
                seqs.raw_ring[r] = rings_b[r]->as();
                seqs.pool[r] = pools_b[r]->as<float>();
            }
            p::q4_idx_store_pool_seqs(d_kraw.as(), d_wn.as(), seqs, d_at.as<long long>(),
                                      idx_dim, idx_block, n_rot, theta_scale, sections, rows, eps, s);
            for (int r = 0; r < rows; ++r) {
                p::q4_idx_store_pool(d_kraw.as() + size_t(r) * idx_dim, d_wn.as(),
                                     rings_r[r]->as(), pools_r[r]->as<float>(),
                                     idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 1, eps, s,
                                     d_at.as<long long>() + 2 * r);
            }
        }
        ck(g::stream_synchronize(s));

        int r_bad = 0, p_bad = 0;
        for (int r = 0; r < rows; ++r) {
            const auto rb = rings_b[r]->read(ring_n), rr = rings_r[r]->read(ring_n);
            for (size_t i = 0; i < ring_n; ++i) r_bad += (std::abs(rb[i] - rr[i]) > 1e-6f);
            if (pool_f16) {
                const auto pb = pools_b[r]->read<uint16_t>(pool_n), pr = pools_r[r]->read<uint16_t>(pool_n);
                for (size_t i = 0; i < pool_n; ++i) p_bad += (pb[i] != pr[i]);
            } else {
                const auto pb = pools_b[r]->read(pool_n), pr = pools_r[r]->read(pool_n);
                for (size_t i = 0; i < pool_n; ++i) p_bad += (std::abs(pb[i] - pr[i]) > 1e-5f);
            }
        }
        std::printf("idx_store_pool_seqs_64(%s): ring_bad=%d pool_bad=%d\n",
                    pool_f16 ? "f16" : "f32", r_bad, p_bad);
        bad += r_bad + p_bad;
    }
    return bad;
}

int test_kv_qsa_chunked_64(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    constexpr int rows = 64, dim = 256, n_head = 8, n_kv = 2, sel_cap = 128, max_cells = 160;
    const float scale = 1.0f / std::sqrt(float(dim));
    const int kv_elems = n_kv * dim;
    const int hq = n_head * dim;
    const int q8_blk = kv_elems / 32;

    for (bool is_q8 : {false, true}) {
        const auto q = rand_vec(size_t(rows) * hq, rng, -0.5f, 0.5f);
        const auto k = rand_vec(size_t(rows) * kv_elems, rng, -0.5f, 0.5f);
        const auto v = rand_vec(size_t(rows) * kv_elems, rng, -0.5f, 0.5f);
        const auto qg = rand_vec(size_t(rows) * 2 * hq, rng, -0.5f, 0.5f);

        std::vector<long long> at(size_t(rows) * 2);
        std::vector<int32_t> sel_ids(size_t(rows) * sel_cap, 0);
        std::vector<int32_t> sel_cnt(rows, 0);
        for (int r = 0; r < rows; ++r) {
            const int pos = 16 + (r % 96);
            at[2 * r] = pos;
            at[2 * r + 1] = 0;
            const int cnt = std::min(sel_cap, pos + 1);
            sel_cnt[r] = cnt;
            for (int j = 0; j < cnt; ++j) sel_ids[size_t(r) * sel_cap + j] = j;
        }

        Buffer d_q(q), d_k(k), d_v(v), d_qg(qg);
        Buffer d_at(at.size() * sizeof(long long));
        d_at.put(at.data(), at.size() * sizeof(long long));
        Buffer d_ids(sel_ids.size() * 4);
        d_ids.put(sel_ids.data(), sel_ids.size() * 4);
        Buffer d_cnt(sel_cnt.size() * 4);
        d_cnt.put(sel_cnt.data(), sel_cnt.size() * 4);

        const size_t part_floats = 32ULL * n_head * ((sel_cap + 63) / 64) * (dim + 2);
        Buffer d_part(part_floats * 4);
        Buffer d_out(size_t(rows) * hq * 4);
        Buffer d_out_ref(size_t(rows) * hq * 4);

        std::vector<std::unique_ptr<Buffer>> kd, ks, vd, vs;
        kd.reserve(rows); ks.reserve(rows); vd.reserve(rows); vs.reserve(rows);
        for (int r = 0; r < rows; ++r) {
            if (is_q8) {
                std::vector<int8_t> kc(size_t(max_cells) * kv_elems), vc(size_t(max_cells) * kv_elems);
                std::vector<uint16_t> ksc(size_t(max_cells) * q8_blk), vsc(size_t(max_cells) * q8_blk);
                for (size_t i = 0; i < kc.size(); ++i) {
                    kc[i] = int8_t((int(i + r * 7) % 25) - 12);
                    vc[i] = int8_t((int(i + r * 11) % 25) - 12);
                }
                const uint16_t sc = ggml_fp32_to_fp16(0.05f);
                std::fill(ksc.begin(), ksc.end(), sc);
                std::fill(vsc.begin(), vsc.end(), sc);
                auto bk = std::make_unique<Buffer>(kc.size()); bk->put(kc.data(), kc.size());
                auto bks = std::make_unique<Buffer>(ksc.size() * 2); bks->put(ksc.data(), ksc.size() * 2);
                auto bv = std::make_unique<Buffer>(vc.size()); bv->put(vc.data(), vc.size());
                auto bvs = std::make_unique<Buffer>(vsc.size() * 2); bvs->put(vsc.data(), vsc.size() * 2);
                kd.push_back(std::move(bk)); ks.push_back(std::move(bks));
                vd.push_back(std::move(bv)); vs.push_back(std::move(bvs));
            } else {
                std::vector<uint16_t> kh(size_t(max_cells) * kv_elems), vh(size_t(max_cells) * kv_elems);
                const auto kf = rand_vec(kh.size(), rng, -0.3f, 0.3f);
                const auto vf = rand_vec(vh.size(), rng, -0.3f, 0.3f);
                for (size_t i = 0; i < kh.size(); ++i) {
                    kh[i] = ggml_fp32_to_fp16(kf[i]);
                    vh[i] = ggml_fp32_to_fp16(vf[i]);
                }
                auto bk = std::make_unique<Buffer>(kh.size() * 2); bk->put(kh.data(), kh.size() * 2);
                auto bv = std::make_unique<Buffer>(vh.size() * 2); bv->put(vh.data(), vh.size() * 2);
                kd.push_back(std::move(bk)); ks.push_back(nullptr);
                vd.push_back(std::move(bv)); vs.push_back(nullptr);
            }
        }

        // Chunked 2 x 32 rows KV store + generic q4_attend_seqs_256_qsa_metal with fused gate
        for (int off = 0; off < rows; off += 32) {
            p::Q4MetalKvSeqs kv_seqs{};
            kv_seqs.n_rows = 32;
            kv_seqs.is_q8 = is_q8 ? 1 : 0;
            for (int r = 0; r < 32; ++r) {
                const int g_r = off + r;
                kv_seqs.k_data[r] = kd[g_r]->ptr;
                kv_seqs.v_data[r] = vd[g_r]->ptr;
                kv_seqs.k_scales[r] = is_q8 ? ks[g_r]->ptr : nullptr;
                kv_seqs.v_scales[r] = is_q8 ? vs[g_r]->ptr : nullptr;
            }
            p::q4_kv_store_seqs_metal(d_k.as() + size_t(off) * kv_elems, d_v.as() + size_t(off) * kv_elems,
                                      kv_seqs, d_at.as<long long>() + 2 * off, kv_elems, s);
            const bool ok = p::q4_attend_seqs_256_qsa_metal(
                d_q.as() + size_t(off) * hq, kv_seqs,
                d_ids.as<int32_t>() + size_t(off) * sel_cap, sel_cap, d_cnt.as<int32_t>() + off,
                sel_cap, d_out.as() + size_t(off) * hq,
                d_qg.as() + size_t(off) * 2 * hq, nullptr, n_head, n_kv, scale, s);
            if (!ok) {
                std::printf("FAIL kv_qsa_chunked_64(%s) returned false at off=%d\n", is_q8 ? "q8_0" : "fp16", off);
                return 1;
            }
        }
        // Per-row reference over the same updated KV planes
        for (int r = 0; r < rows; ++r) {
            const p::Kvq8 kq = is_q8 ? p::Kvq8{kd[r]->as<int8_t>(), ks[r]->as<uint16_t>(), size_t(kv_elems)} : p::Kvq8{};
            const p::Kvq8 vq = is_q8 ? p::Kvq8{vd[r]->as<int8_t>(), vs[r]->as<uint16_t>(), size_t(kv_elems)} : p::Kvq8{};
            p::q4_qsa_attend(d_q.as() + size_t(r) * hq,
                             is_q8 ? nullptr : kd[r]->as<uint16_t>(),
                             is_q8 ? nullptr : vd[r]->as<uint16_t>(),
                             kq, vq,
                             d_ids.as<int32_t>() + size_t(r) * sel_cap, sel_cap, d_cnt.as<int32_t>() + r,
                             d_out_ref.as() + size_t(r) * hq, d_part.as(), part_floats,
                             dim, n_head, n_kv, 1, scale, 0, s);
        }
        ck(g::stream_synchronize(s));
        const auto ref_f32 = d_out_ref.read(size_t(rows) * hq);
        std::vector<float> ref_gated(size_t(rows) * hq);
        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < n_head; ++h) {
                for (int d = 0; d < dim; ++d) {
                    const size_t oi = size_t(r) * hq + size_t(h) * dim + d;
                    const float z = qg[size_t(r) * 2 * hq + size_t(h) * 2 * dim + dim + d];
                    ref_gated[oi] = ref_f32[oi] * (1.0f / (1.0f + std::exp(-z)));
                }
            }
        }
        const auto got_f32 = d_out.read(size_t(rows) * hq);
        bad += compare_exact_or_tol(got_f32, ref_gated, is_q8 ? "kv_qsa_chunked_64(q8_0)" : "kv_qsa_chunked_64(fp16)", 1e-4f);
    }
    return bad;
}

}  // namespace

int main() {
    setenv("STRATA_METAL_BATCH_IDX_SEQS", "1", 1);
    std::printf("l24_partb_parity: kMaxBatchSlots=%d GdnRo=%d PleRo=%d Tree=%d Idx=%d IdxF16=%d GdnMut=%d KvSeqs=%d\n",
                p::DFlash2Drafter::kMaxBatchSlots, p::Q4GdnRoSeqs::kMaxSeqs, p::Q4PleRoSeqs::kMaxSeqs,
                p::Q4TreeSeqsDesc::kMaxSeqs, p::Q4IdxSeqs::kMax, p::Q4IdxSeqsF16::kMax,
                p::Q4GdnMutSeqs::kMaxSeqs, p::Q4MetalKvSeqs::kMax);
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    std::mt19937 rng(0x24C64u);
    int bad = 0;
    bad += test_gdn_mut_seqs_64(s, rng);
    bad += test_gdn_ro_seqs_64(s, rng);
    bad += test_ple_ro_seqs_64(s, rng);
    bad += test_idx_store_pool_seqs_64(s, rng);
    bad += test_kv_qsa_chunked_64(s, rng);
    ck(g::stream_destroy(s));
    if (bad != 0) {
        std::printf("FAIL l24_partb_parity: total bad = %d\n", bad);
        return 1;
    }
    std::printf("PASS l24_partb_parity\n");
    return 0;
}
