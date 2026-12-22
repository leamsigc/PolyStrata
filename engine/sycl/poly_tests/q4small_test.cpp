// engine/sycl/poly_tests/q4small_test.cpp - Qwen4's hyper-connection norm (q4_gr_norm_quant) and gated stream mean
// (q4_gr_gate_mean_quant) on SYCL against the host in double, for a decode step's rows (1, 3, 8: the norm sliced over
// work-groups) and a prompt's (9, 64, 300: one work-group a row), hidden 2048 and 4 streams, with and without the Q8_1
// copy.  Every output is checked, so one the card never writes (set to NaN first) fails; the Q8_1 blocks are held
// against the float outputs they quantize.  Fails past 1e-5 of the values' magnitude.
#include "poly/qwen4_kernels.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }

namespace {
struct QB {
    sycl::half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "q8_1 block");

// the Q8_1 blocks of x: each code within half a step of x / d, d = amax / 127 of the block, and ds's d that as a half
int q8_bad(const std::vector<QB>& q, const std::vector<float>& x) {
    int bad = 0;
    for (size_t b = 0; b < q.size(); ++b) {
        float amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[b * 32 + i]));
        const float d = amax / 127.0f;   // the quantizer rounds with this; ds keeps it as a half
        if (std::fabs((float) q[b].ds[0] - d) > 1e-3f * d + 1e-7f) { ++bad; continue; }
        for (int i = 0; i < 32 && d > 0; ++i)
            if (std::fabs(q[b].qs[i] - x[b * 32 + i] / d) > 0.5f + 1e-3f) { ++bad; break; }
    }
    return bad;
}
}  // namespace

int main() {
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    const int n_embd = 2048, hc = 4;
    const float eps = 1e-6f, nan = std::numeric_limits<float>::quiet_NaN();
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    int failed = 0, cases = 0;
    for (int rows : {1, 3, 8, 9, 64, 300})
        for (bool quant : {true, false}) {
            const size_t n = size_t(rows) * hc * n_embd;
            std::vector<float> r(n), w(size_t(hc) * n_embd), gate(n);
            for (auto& v : r) v = nd(rng);
            for (auto& v : w) v = 1.0f + 0.1f * nd(rng);
            for (auto& v : gate) v = nd(rng);
            auto* dr = sycl::malloc_device<float>(n, q);
            auto* dw = sycl::malloc_device<float>(w.size(), q);
            auto* dxn = sycl::malloc_device<float>(n, q);
            auto* dg = sycl::malloc_device<float>(n, q);
            auto* dm = sycl::malloc_device<float>(size_t(rows) * n_embd, q);
            auto* dxq = sycl::malloc_device<QB>(n / 32, q);
            auto* dmq = sycl::malloc_device<QB>(size_t(rows) * n_embd / 32, q);
            q.memcpy(dr, r.data(), n * 4).wait();
            q.memcpy(dw, w.data(), w.size() * 4).wait();
            q.memcpy(dg, gate.data(), n * 4).wait();
            q.fill(dxn, nan, n).wait();
            q.fill(dm, nan, size_t(rows) * n_embd).wait();
            strata::poly::q4_gr_norm_quant(dr, dw, dxn, quant ? (void*) dxq : nullptr, n_embd, hc, rows, eps, nullptr);
            q.wait();
            std::vector<float> xn(n);
            q.memcpy(xn.data(), dxn, n * 4).wait();
            // the host's norm, and the gate mean on the card's normalized values (each kernel alone)
            double worst_n = 0;
            int unwritten = 0;
            for (int s = 0; s < rows * hc; ++s) {
                const int c = s % hc;
                double ss = 0;
                for (int i = 0; i < n_embd; ++i) ss += double(r[size_t(s) * n_embd + i]) * r[size_t(s) * n_embd + i];
                const double inv = 1.0 / std::sqrt(ss / n_embd + eps);
                for (int i = 0; i < n_embd; ++i) {
                    const float got = xn[size_t(s) * n_embd + i];
                    if (std::isnan(got)) { ++unwritten; continue; }
                    const double want = r[size_t(s) * n_embd + i] * inv * w[size_t(c) * n_embd + i];
                    worst_n = std::fmax(worst_n, std::fabs(got - want) / (std::fabs(want) + 1.0));
                }
            }
            int qbad = 0;
            if (quant) {
                std::vector<QB> xq(n / 32);
                q.memcpy(xq.data(), dxq, xq.size() * sizeof(QB)).wait();
                qbad = q8_bad(xq, xn);
            }
            const bool ok_n = unwritten == 0 && worst_n < 1e-5 && qbad == 0;
            std::printf("%s q4_gr_norm_quant      rows %3d quant %d: %d unwritten, worst %.2e, %d bad q8_1 blocks\n",
                        ok_n ? "ok  " : "FAIL", rows, quant, unwritten, worst_n, qbad);
            strata::poly::q4_gr_gate_mean_quant(dxn, dg, dm, quant ? (void*) dmq : nullptr, n_embd, hc, rows, nullptr);
            q.wait();
            std::vector<float> m(size_t(rows) * n_embd);
            q.memcpy(m.data(), dm, m.size() * 4).wait();
            double worst_m = 0;
            int unwritten_m = 0;
            for (int t = 0; t < rows; ++t)
                for (int d = 0; d < n_embd; ++d) {
                    const float got = m[size_t(t) * n_embd + d];
                    if (std::isnan(got)) { ++unwritten_m; continue; }
                    double acc = 0, mag = 0;
                    for (int c = 0; c < hc; ++c) {
                        const size_t i = (size_t(t) * hc + c) * n_embd + d;
                        const double v = xn[i] / (1.0 + std::exp(-double(gate[i])));
                        acc += v, mag += std::fabs(v);
                    }
                    worst_m = std::fmax(worst_m, std::fabs(got - acc / hc) / (mag / hc + 1e-6));
                }
            int mbad = 0;
            if (quant) {
                std::vector<QB> mq(m.size() / 32);
                q.memcpy(mq.data(), dmq, mq.size() * sizeof(QB)).wait();
                mbad = q8_bad(mq, m);
            }
            const bool ok_m = unwritten_m == 0 && worst_m < 1e-5 && mbad == 0;
            std::printf("%s q4_gr_gate_mean_quant rows %3d quant %d: %d unwritten, worst %.2e, %d bad q8_1 blocks\n",
                        ok_m ? "ok  " : "FAIL", rows, quant, unwritten_m, worst_m, mbad);
            failed += !ok_n + !ok_m, cases += 2;
            sycl::free(dr, q), sycl::free(dw, q), sycl::free(dxn, q), sycl::free(dg, q), sycl::free(dm, q);
            sycl::free(dxq, q), sycl::free(dmq, q);
        }
    std::printf("%s: %d of %d cases failed\n", failed ? "FAIL" : "PASS", failed, cases);
    return failed ? 1 : 0;
}
