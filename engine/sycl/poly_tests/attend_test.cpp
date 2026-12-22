// engine/sycl/poly_tests/attend_test.cpp - attend() on SYCL against the host: random queries and an fp16 cache, Qwen3.6's heads (16 of
// 256 values, groups of 8), one run of keys (score null) and several (a score buffer), 1 and 3 tokens, with and
// without a window.  Fails past an error of 1e-4 of the values' magnitude.  Then a decode step at 16K and 32K keys
// through both decode kernels against the host over 4 random draws (see there).  Then each row of a call against
// itself alone, bit for bit (windows of guesses and a recording's room).
#include "strata/poly/kernels.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }

int main() {
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    const int dim = 256, n_head = 16, kv = 2, per = n_head / kv, rows_max = 3;
    const long long pos = 3000;
    const int keys = int(pos) + rows_max;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> kc(size_t(keys) * kv * dim), vc(kc.size());
    std::vector<float> kf(kc.size()), vf(kc.size());
    for (size_t i = 0; i < kc.size(); ++i) {
        sycl::half a(nd(rng)), b(nd(rng));
        kc[i] = sycl::bit_cast<uint16_t>(a), vc[i] = sycl::bit_cast<uint16_t>(b);
        kf[i] = float(a), vf[i] = float(b);
    }
    std::vector<float> qh(size_t(rows_max) * n_head * dim);
    for (auto& v : qh) v = nd(rng);
    auto* dk = sycl::malloc_device<uint16_t>(kc.size(), q);
    auto* dv = sycl::malloc_device<uint16_t>(vc.size(), q);
    auto* dq = sycl::malloc_device<float>(qh.size(), q);
    auto* dout = sycl::malloc_device<float>(qh.size(), q);
    const size_t score_n = size_t(rows_max) * n_head * keys;
    auto* dscore = sycl::malloc_device<float>(score_n, q);
    q.memcpy(dk, kc.data(), kc.size() * 2).wait();
    q.memcpy(dv, vc.data(), vc.size() * 2).wait();
    q.memcpy(dq, qh.data(), qh.size() * 4).wait();
    const float scale = 1.0f / 16.0f;
    int bad = 0;
    for (int rows : {1, 3})
        for (int window : {0, 700})
            for (bool split : {false, true}) {
                strata::poly::attend(dq, dk, dv, pos, rows, split ? dscore : nullptr, rows, dout, dim, n_head, kv, scale,
                                     nullptr, window);
                std::vector<float> out(size_t(rows) * n_head * dim);
                q.memcpy(out.data(), dout, out.size() * 4).wait();
                double worst = 0;
                for (int t = 0; t < rows; ++t)
                    for (int h = 0; h < n_head; ++h) {
                        const long long p = pos + t, lo = window > 0 && p >= window ? p - window + 1 : 0;
                        std::vector<double> s;
                        double mx = -1e300;
                        for (long long k = lo; k <= p; ++k) {
                            double d = 0;
                            for (int i = 0; i < dim; ++i)
                                d += double(qh[(size_t(t) * n_head + h) * dim + i]) * kf[(size_t(k) * kv + h / per) * dim + i];
                            s.push_back(d * scale);
                            mx = std::max(mx, d * scale);
                        }
                        double sum = 0;
                        for (double& v : s) sum += v = std::exp(v - mx);
                        for (int i = 0; i < dim; ++i) {
                            double o = 0;
                            for (size_t j = 0; j < s.size(); ++j) o += s[j] * vf[(size_t(lo + j) * kv + h / per) * dim + i];
                            worst = std::max(worst, std::fabs(o / sum - out[(size_t(t) * n_head + h) * dim + i]));
                        }
                    }
                const bool ok = worst < 1e-4;
                bad += !ok;
                std::printf("rows %d window %4d %-6s: worst error %.2e %s\n", rows, window, split ? "split" : "one", worst, ok ? "ok" : "FAIL");
            }
    // a decode step at a long context, attend_kernel() (STRATA_SYCL_ATTN_DEC=0) and attend_dec_kernel() (the default)
    // each against the host, over 4 random draws: 1, 2 and 4 tokens, each seeing up to itself or all of the call's
    // (whole), runs in `score`.  Both pass at a worst error (of all draws) under 1e-4, as above; attend_dec_kernel()
    // also at a mean RMS error of at most twice attend_kernel()'s (1.3 to 1.5 times on an Arc B390). The worst error
    // of a few draws is too noisy to hold one kernel against the other.
    for (long long lp : {16384LL, 32767LL}) {
        const int lkeys = int(lp) + 4, draws = 4;
        double rms[3][2][2] = {}, worst[3][2][2] = {};   // [rows 1/2/4][whole][kernel]
        for (int d = 0; d < draws; ++d) {
            std::mt19937 lr(100 + d);
            std::vector<uint16_t> lk(size_t(lkeys) * kv * dim), lv(lk.size());
            std::vector<float> lkf(lk.size()), lvf(lk.size());
            for (size_t i = 0; i < lk.size(); ++i) {
                sycl::half a(nd(lr)), b(nd(lr));
                lk[i] = sycl::bit_cast<uint16_t>(a), lv[i] = sycl::bit_cast<uint16_t>(b);
                lkf[i] = float(a), lvf[i] = float(b);
            }
            std::vector<float> lq(size_t(4) * n_head * dim);
            for (auto& v : lq) v = 2.0f * nd(lr);
            auto* ek = sycl::malloc_device<uint16_t>(lk.size(), q);
            auto* ev = sycl::malloc_device<uint16_t>(lv.size(), q);
            auto* eq = sycl::malloc_device<float>(lq.size(), q);
            auto* eo = sycl::malloc_device<float>(lq.size(), q);
            const size_t ls_n = size_t(4) * n_head * lkeys;
            auto* es = sycl::malloc_device<float>(ls_n, q);
            q.memcpy(ek, lk.data(), lk.size() * 2).wait();
            q.memcpy(ev, lv.data(), lv.size() * 2).wait();
            q.memcpy(eq, lq.data(), lq.size() * 4).wait();
            const int row_n[3] = {1, 2, 4};
            for (int ri = 0; ri < 3; ++ri)
                for (int whole = 0; whole < 2; ++whole) {
                    const int rows = row_n[ri];
                    std::vector<double> ref(size_t(rows) * n_head * dim);
                    for (int t = 0; t < rows; ++t)
                        for (int h = 0; h < n_head; ++h) {
                            const long long p = whole ? lp + rows - 1 : lp + t;
                            std::vector<double> s(size_t(p) + 1);
                            double mx = -1e300;
                            for (long long k = 0; k <= p; ++k) {
                                double dd = 0;
                                for (int i = 0; i < dim; ++i)
                                    dd += double(lq[(size_t(t) * n_head + h) * dim + i]) * lkf[(size_t(k) * kv + h / per) * dim + i];
                                s[k] = dd * scale;
                                mx = std::max(mx, s[k]);
                            }
                            double sum = 0;
                            for (double& v : s) sum += v = std::exp(v - mx);
                            for (int i = 0; i < dim; ++i) {
                                double o2 = 0;
                                for (long long k = 0; k <= p; ++k) o2 += s[k] * lvf[(size_t(k) * kv + h / per) * dim + i];
                                ref[(size_t(t) * n_head + h) * dim + i] = o2 / sum;
                            }
                        }
                    for (int dec = 0; dec < 2; ++dec) {
                        setenv("STRATA_SYCL_ATTN_DEC", dec ? "1" : "0", 1);
                        strata::poly::attend(eq, ek, ev, lp, rows, es, rows, eo, dim, n_head, kv, scale, nullptr, 0, 0, whole, nullptr, 0, ls_n);
                        std::vector<float> o(ref.size());
                        q.memcpy(o.data(), eo, o.size() * 4).wait();
                        double e2 = 0, w = 0;
                        for (size_t i = 0; i < o.size(); ++i) {
                            const double e = std::fabs(o[i] - ref[i]);
                            e2 += e * e, w = std::max(w, e);
                        }
                        rms[ri][whole][dec] += std::sqrt(e2 / o.size()) / draws;
                        worst[ri][whole][dec] = std::max(worst[ri][whole][dec], w);
                    }
                }
            sycl::free(ek, q), sycl::free(ev, q), sycl::free(eq, q), sycl::free(eo, q), sycl::free(es, q);
        }
        for (int ri = 0; ri < 3; ++ri)
            for (int whole = 0; whole < 2; ++whole) {
                const double* r = rms[ri][whole];
                const double* w = worst[ri][whole];
                const bool ok = w[0] < 1e-4 && w[1] < 1e-4 && r[1] <= 2 * r[0];
                bad += !ok;
                std::printf("%lld keys, rows %d whole %d, %d draws: RMS attend_kernel %.2e, attend_dec_kernel %.2e; worst %.2e, %.2e %s\n",
                            lp + 1, ri == 2 ? 4 : ri + 1, whole, draws, r[0], r[1], w[0], w[1], ok ? "ok" : "FAIL");
            }
    }
    // A row comes out with the same bits alone and among a call's other rows: windows of guesses of 2 to 8 rows, and a
    // recording's room (`at`, keys past the rows), against each row's call alone, bit for bit, at places where the
    // runs of keys of a call and of its rows alone used to part (ATT_DEC_FROM, run boundaries), through both decode
    // kernels and with a sliding window.  (A recording below ATT_DEC_FROM keys takes the kernel its room chooses.)
    {
        const int wkeys = 4500, wrows_max = 8, chunk = 8;
        std::mt19937 wr(7);
        std::vector<uint16_t> wk(size_t(wkeys) * kv * dim), wv(wk.size());
        for (size_t i = 0; i < wk.size(); ++i) {
            wk[i] = sycl::bit_cast<uint16_t>(sycl::half(nd(wr)));
            wv[i] = sycl::bit_cast<uint16_t>(sycl::half(nd(wr)));
        }
        std::vector<float> wq(size_t(wrows_max) * n_head * dim);
        for (auto& v : wq) v = 2.0f * nd(wr);
        auto* fk = sycl::malloc_device<uint16_t>(wk.size(), q);
        auto* fv = sycl::malloc_device<uint16_t>(wv.size(), q);
        auto* fq = sycl::malloc_device<float>(wq.size(), q);
        auto* fo = sycl::malloc_device<float>(wq.size(), q);
        auto* fs = sycl::malloc_device<float>(size_t(chunk) * n_head * wkeys, q);
        auto* fat = sycl::malloc_device<long long>(1, q);
        q.memcpy(fk, wk.data(), wk.size() * 2).wait();
        q.memcpy(fv, wv.data(), wv.size() * 2).wait();
        q.memcpy(fq, wq.data(), wq.size() * 4).wait();
        const size_t hrow = size_t(n_head) * dim;
        int checked = 0, parted = 0;
        for (int dec = 0; dec < 2; ++dec) {
            setenv("STRATA_SYCL_ATTN_DEC", dec ? "1" : "0", 1);
            for (int window : {0, 700})
                for (long long wp : {250LL, 2040LL, 2300LL, 4090LL, 4350LL})
                    for (int rows : {2, 3, 5, 8})
                        for (int rec = 0; rec < 2; ++rec) {
                            if (rec && wp + 1 < 2048) continue;
                            const int room = rec ? int(wp) + rows + 120 : 0;
                            if (rec) q.memcpy(fat, &wp, sizeof(wp)).wait();
                            strata::poly::attend(fq, fk, fv, wp, rows, fs, chunk, fo, dim, n_head, kv, scale, nullptr,
                                                 window, 0, false, rec ? fat : nullptr, room);
                            std::vector<float> all(size_t(rows) * hrow), one(hrow);
                            q.memcpy(all.data(), fo, all.size() * 4).wait();
                            for (int t = 0; t < rows; ++t) {
                                strata::poly::attend(fq + size_t(t) * hrow, fk, fv, wp + t, 1, fs, chunk, fo, dim, n_head,
                                                     kv, scale, nullptr, window);
                                q.memcpy(one.data(), fo, one.size() * 4).wait();
                                ++checked;
                                if (std::memcmp(one.data(), all.data() + size_t(t) * hrow, hrow * 4)) {
                                    ++parted;
                                    if (parted <= 8)
                                        std::printf("row %d of %d at %lld (window %d, dec %d, room %d) parts from it alone\n",
                                                    t, rows, wp, window, dec, room);
                                }
                            }
                        }
        }
        std::printf("rows in company against alone: %d of %d the same bits %s\n", checked - parted, checked,
                    parted ? "FAIL" : "ok");
        bad += parted > 0;
        sycl::free(fk, q), sycl::free(fv, q), sycl::free(fq, q), sycl::free(fo, q), sycl::free(fs, q), sycl::free(fat, q);
    }
    unsetenv("STRATA_SYCL_ATTN_DEC");
    return bad ? 1 : 0;
}
