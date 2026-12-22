// engine/sycl/poly_tests/pattn_test.cpp - the prompt's sparse attention on the fp16 dpas (attend_prompt_tile(),
// STRATA_SYCL_Q4_PATTN=1) against the float batch kernel and a double host reference: Qwen4's heads (16 of 256, 2 KV
// heads), an fp16 cache of 4,096 rows, 46 rows (not a multiple of the kernel's 4-row tiles) each with its own sorted
// selection of up to 2,050 cells (whole blocks of 4 and its last cells, as q4_qsa_topk gives them; independent random
// blocks, so the 4-row unions are wide), queries of two magnitudes.  Fails when the dpas kernel's
// largest error against the host is past 2e-4 of the values' magnitude (its p are fp16: 2^-11 of each weight, ~5e-5 of
// the output measured) or the float kernel's past 1e-5.  Then times both kernels at the prompt's shape (1,024 rows of
// 2,050 cells, selections that overlap as the model's do).
#include "poly/qwen4_kernels.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }
namespace strata::poly { void q4_sycl_pattn_force(int v); void q4_attn_vahead_force(int v); }

using strata::poly::Kvq8;

int main() {
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    const int dim = 256, n_head = 16, n_kv = 2, cells = 4096, sel_cap = 2051, blk = 4, top_blocks = 512;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> kc(size_t(cells) * n_kv * dim), vc(kc.size());
    std::vector<float> kf(kc.size()), vf(kc.size());
    for (size_t i = 0; i < kc.size(); ++i) {   // rows of different magnitudes (not uniform rows)
        const float rk = 0.5f + float((i / dim) % 7) * 0.25f;
        sycl::half a(nd(rng) * rk), b(nd(rng));
        kc[i] = sycl::bit_cast<uint16_t>(a), vc[i] = sycl::bit_cast<uint16_t>(b);
        kf[i] = float(a), vf[i] = float(b);
    }
    auto* dk = sycl::malloc_device<uint16_t>(kc.size(), q);
    auto* dv = sycl::malloc_device<uint16_t>(vc.size(), q);
    q.memcpy(dk, kc.data(), kc.size() * 2).wait();
    q.memcpy(dv, vc.data(), vc.size() * 2).wait();
    const float scale = 1.0f / 16.0f;

    // a row at position p: every cell when there are no more than top_blocks blocks, else top_blocks random whole
    // blocks below its last full block and the cells of its last partial block, ascending
    auto select = [&](int p, std::vector<int32_t>& ids) {
        ids.clear();
        const int nv = (p + 1) / blk, tail = (p + 1) % blk;
        if (nv <= top_blocks) {
            for (int c = 0; c <= p; ++c) ids.push_back(c);
            return;
        }
        std::vector<int> b(nv);
        for (int i = 0; i < nv; ++i) b[i] = i;
        std::shuffle(b.begin(), b.end(), rng);
        b.resize(top_blocks);
        std::sort(b.begin(), b.end());
        for (int x : b)
            for (int c = 0; c < blk; ++c) ids.push_back(x * blk + c);
        for (int c = 0; c < tail; ++c) ids.push_back(nv * blk + c);
    };

    int bad = 0;
    for (float qmag : {1.0f, 4.0f}) {
        const int rows = 46;   // not a multiple of the 4-row tiles
        std::vector<float> qh(size_t(rows) * n_head * dim);
        for (auto& v : qh) v = nd(rng) * qmag;
        std::vector<int32_t> sel(size_t(rows) * sel_cap, -1), cnt(rows);
        std::vector<int32_t> ids;
        for (int r = 0; r < rows; ++r) {
            const int p = r < 8 ? 100 + 37 * r : 2047 + (r * 41) % 2040;   // a few short rows, then full selections
            select(p, ids);
            cnt[r] = int(ids.size());
            std::copy(ids.begin(), ids.end(), sel.begin() + size_t(r) * sel_cap);
        }
        auto* dq = sycl::malloc_device<float>(qh.size(), q);
        auto* dout = sycl::malloc_device<float>(qh.size(), q);
        auto* dsel = sycl::malloc_device<int32_t>(sel.size(), q);
        auto* dcnt = sycl::malloc_device<int32_t>(rows, q);
        q.memcpy(dq, qh.data(), qh.size() * 4).wait();
        q.memcpy(dsel, sel.data(), sel.size() * 4).wait();
        q.memcpy(dcnt, cnt.data(), rows * 4).wait();
        std::vector<float> o_f32(qh.size()), o_xmx(qh.size()), o_vah(qh.size());
        for (int x : {0, 1, 3}) {   // 0: the float kernel, 1: dpas, 3: the float kernel with its values read ahead
            strata::poly::q4_sycl_pattn_force(x == 1);
            strata::poly::q4_attn_vahead_force(x == 3 ? 1 : 0);
            q.memset(dout, 0xff, qh.size() * 4).wait();
            strata::poly::q4_qsa_attend(dq, dk, dv, Kvq8{}, Kvq8{}, dsel, sel_cap, dcnt, dout, nullptr, 0, dim, n_head,
                                        n_kv, rows, scale, 0, nullptr);
            q.wait();
            q.memcpy((x == 1 ? o_xmx : x == 3 ? o_vah : o_f32).data(), dout, qh.size() * 4).wait();
        }
        strata::poly::q4_attn_vahead_force(-1);
        size_t v_diff = 0;
        for (size_t i = 0; i < o_f32.size(); ++i) v_diff += std::memcmp(&o_f32[i], &o_vah[i], 4) != 0;
        std::printf("pattn q x%.0f: float kernel with values read ahead: %zu of %zu outputs differ %s\n", qmag, v_diff,
                    o_f32.size(), v_diff ? "FAIL" : "ok");
        bad += v_diff != 0;
        double e_f32 = 0, e_xmx = 0, mag = 0;
        for (int r = 0; r < rows; ++r)
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / (n_head / n_kv);
                std::vector<double> s(cnt[r]);
                double mx = -1e300;
                for (int i = 0; i < cnt[r]; ++i) {
                    const int c = sel[size_t(r) * sel_cap + i];
                    double d = 0;
                    for (int j = 0; j < dim; ++j)
                        d += double(qh[(size_t(r) * n_head + h) * dim + j]) * kf[(size_t(c) * n_kv + kvh) * dim + j];
                    s[i] = d * scale;
                    mx = std::max(mx, s[i]);
                }
                double l = 0;
                for (auto& v : s) l += (v = std::exp(v - mx));
                for (int j = 0; j < dim; ++j) {
                    double o = 0;
                    for (int i = 0; i < cnt[r]; ++i)
                        o += s[i] * vf[(size_t(sel[size_t(r) * sel_cap + i]) * n_kv + kvh) * dim + j];
                    o /= l;
                    const size_t at = (size_t(r) * n_head + h) * dim + j;
                    mag = std::max(mag, std::fabs(o));
                    e_f32 = std::max(e_f32, std::fabs(o - o_f32[at]));
                    const double ex = std::fabs(o - o_xmx[at]);
                    e_xmx = std::isfinite(o_xmx[at]) ? std::max(e_xmx, ex) : 1e30;
                }
            }
        const bool ok = e_xmx <= 2e-4 * mag && e_f32 <= 1e-5 * mag;
        std::printf("pattn q x%.0f: max |out| %.4f, float kernel err %.3e, dpas kernel err %.3e (%.2e of max) %s\n", qmag,
                    mag, e_f32, e_xmx, e_xmx / mag, ok ? "ok" : "FAIL");
        bad += !ok;
        sycl::free(dq, q), sycl::free(dout, q), sycl::free(dsel, q), sycl::free(dcnt, q);
    }

    {   // timing at the prompt's shape: 1,024 rows of 2,050 cells
        const int rows = 1024;
        std::vector<float> qh(size_t(rows) * n_head * dim);
        for (auto& v : qh) v = nd(rng);
        // selections as the model's overlap (4-row union 1.10-1.29 times a row at 4K): 448 blocks every row keeps and
        // 64 a row draws from a pool of 160 (union of 4 rows ~1.14 here); STRATA_PATTN_TEST_SEL=random: independent
        const bool indep = std::getenv("STRATA_PATTN_TEST_SEL") && std::string(std::getenv("STRATA_PATTN_TEST_SEL")) == "random";
        std::vector<int> core, pool;
        {
            std::vector<int> b(767);   // the blocks below row 3072's last full block
            for (int i = 0; i < 767; ++i) b[i] = i;
            std::shuffle(b.begin(), b.end(), rng);
            core.assign(b.begin(), b.begin() + 448);
            pool.assign(b.begin() + 448, b.begin() + 608);
        }
        std::vector<int32_t> sel(size_t(rows) * sel_cap, -1), cnt(rows), ids;
        for (int r = 0; r < rows; ++r) {
            const int p = 3072 + r;
            if (indep) select(p, ids);
            else {
                std::vector<int> bl = core, pl = pool;
                std::shuffle(pl.begin(), pl.end(), rng);
                bl.insert(bl.end(), pl.begin(), pl.begin() + 64);
                std::sort(bl.begin(), bl.end());
                ids.clear();
                for (int x : bl)
                    for (int c = 0; c < blk; ++c) ids.push_back(x * blk + c);
                const int nv = (p + 1) / blk;
                for (int c = 0; c < (p + 1) % blk; ++c) ids.push_back(nv * blk + c);
            }
            cnt[r] = int(ids.size());
            std::copy(ids.begin(), ids.end(), sel.begin() + size_t(r) * sel_cap);
        }
        {
            double u4 = 0, k4 = 0;
            for (int r0 = 0; r0 < rows; r0 += 4) {
                std::vector<int32_t> u;
                for (int r = r0; r < r0 + 4; ++r) u.insert(u.end(), sel.begin() + size_t(r) * sel_cap, sel.begin() + size_t(r) * sel_cap + cnt[r]);
                std::sort(u.begin(), u.end());
                u4 += 4.0 * double(std::unique(u.begin(), u.end()) - u.begin());
                for (int r = r0; r < r0 + 4; ++r) k4 += cnt[r];
            }
            std::printf("pattn timing selections (%s): 4-row union %.3f times a row's cells\n", indep ? "random" : "model-like", u4 / k4);
        }
        auto* dq = sycl::malloc_device<float>(qh.size(), q);
        auto* dout = sycl::malloc_device<float>(qh.size(), q);
        auto* dsel = sycl::malloc_device<int32_t>(sel.size(), q);
        auto* dcnt = sycl::malloc_device<int32_t>(rows, q);
        q.memcpy(dq, qh.data(), qh.size() * 4).wait();
        q.memcpy(dsel, sel.data(), sel.size() * 4).wait();
        q.memcpy(dcnt, cnt.data(), rows * 4).wait();
        double keys = 0;
        for (int c : cnt) keys += c;
        for (int x : {0, 3, 1, 0, 3, 1}) {   // float, float with its values read ahead, dpas
            strata::poly::q4_sycl_pattn_force(x == 1);
            strata::poly::q4_attn_vahead_force(x == 3 ? 1 : 0);
            for (int w = 0; w < 2; ++w)
                strata::poly::q4_qsa_attend(dq, dk, dv, Kvq8{}, Kvq8{}, dsel, sel_cap, dcnt, dout, nullptr, 0, dim,
                                            n_head, n_kv, rows, scale, 0, nullptr);
            q.wait();
            const int reps = 5;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i)
                strata::poly::q4_qsa_attend(dq, dk, dv, Kvq8{}, Kvq8{}, dsel, sel_cap, dcnt, dout, nullptr, 0, dim,
                                            n_head, n_kv, rows, scale, 0, nullptr);
            q.wait();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
            const double tf = 4.0 * keys * n_head * dim / (ms * 1e-3) / 1e12;
            std::printf("pattn timing %s: %d rows, %.0f cells a row: %.3f ms a launch, %.2f TFLOP/s\n",
                        x == 1 ? "dpas       " : x == 3 ? "float ahead" : "float      ", rows, keys / rows, ms, tf);
        }

        strata::poly::q4_sycl_pattn_force(-1);
        strata::poly::q4_attn_vahead_force(-1);
        sycl::free(dq, q), sycl::free(dout, q), sycl::free(dsel, q), sycl::free(dcnt, q);
    }
    sycl::free(dk, q), sycl::free(dv, q);
    std::printf(bad ? "pattn_test: FAIL\n" : "pattn_test: PASS\n");
    return bad ? 1 : 0;
}
