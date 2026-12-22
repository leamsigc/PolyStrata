// engine/sycl/poly_tests/gemv_test.cpp - one token's gemv_bf16(), gemv_f32() and gemv_pair() with a sub-group an
// output (the default) against the work-group kernel (STRATA_SYCL_GEMV_SG=0): the same bits for every output, on
// Qwen4's shapes (router, shared-expert gate, indexer, PLE key and value) and on inputs of each thread count gemv()
// picks (32 to 1,024), lengths that are no multiple of it and several outputs a token's input (rows_per_x < n_out).
// Then against the host in double, within 1e-5 of the sum of magnitudes.
#include "strata/poly/kernels.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }

namespace {
uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float from_bf16(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
}  // namespace

int main() {
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    struct Case { int n_in, n1, n2, per; };   // n2 > 0: a pair; per: outputs a token's input of n_in (gemv only)
    const Case cases[] = {{2048, 256, 1, 0},   {2048, 512, 128, 0}, {2048, 8192, 0, 0}, {2048, 2048, 0, 0},
                          {2048, 256, 0, 0},   {100, 37, 0, 0},     {127, 64, 5, 0},    {300, 96, 0, 0},
                          {777, 33, 0, 0},     {1500, 70, 0, 0},    {5000, 40, 3, 0},   {9000, 17, 0, 0},
                          {256, 64, 0, 8},     {2048, 96, 0, 32}};
    int bad = 0, checked = 0;
    for (const Case& c : cases)
        for (int type : {1, 0}) {
            const int per = c.per ? c.per : c.n1, groups = c.n1 / per;
            std::vector<float> wf1(size_t(c.n1) * c.n_in), wf2(size_t(c.n2) * c.n_in), x(size_t(groups) * c.n_in);
            std::vector<uint16_t> wb1(wf1.size()), wb2(wf2.size());
            for (size_t i = 0; i < wf1.size(); ++i) wb1[i] = to_bf16(nd(rng)), wf1[i] = type ? from_bf16(wb1[i]) : nd(rng);
            for (size_t i = 0; i < wf2.size(); ++i) wb2[i] = to_bf16(nd(rng)), wf2[i] = type ? from_bf16(wb2[i]) : nd(rng);
            for (auto& v : x) v = nd(rng);
            const size_t wbytes1 = type ? wb1.size() * 2 : wf1.size() * 4, wbytes2 = type ? wb2.size() * 2 : wf2.size() * 4;
            void* d1 = sycl::malloc_device(wbytes1 + 4, q);
            void* d2 = sycl::malloc_device(wbytes2 + 4, q);
            auto* dx = sycl::malloc_device<float>(x.size(), q);
            auto* dy1 = sycl::malloc_device<float>(c.n1, q);
            auto* dy2 = sycl::malloc_device<float>(c.n2 + 1, q);
            q.memcpy(d1, type ? (const void*) wb1.data() : (const void*) wf1.data(), wbytes1).wait();
            if (c.n2) q.memcpy(d2, type ? (const void*) wb2.data() : (const void*) wf2.data(), wbytes2).wait();
            q.memcpy(dx, x.data(), x.size() * 4).wait();
            std::vector<float> y[2][2];
            for (int sg : {1, 0}) {
                setenv("STRATA_SYCL_GEMV_SG", sg ? "1" : "0", 1);
                q.fill(dy1, -1.0f, c.n1).wait();
                q.fill(dy2, -1.0f, c.n2 + 1).wait();
                if (c.n2)
                    strata::poly::gemv_pair(type, d1, d2, dx, dy1, dy2, c.n_in, c.n1, c.n2, 1, nullptr);
                else if (type)
                    strata::poly::gemv_bf16((const uint16_t*) d1, dx, dy1, c.n_in, c.n1, per, 1, nullptr);
                else
                    strata::poly::gemv_f32((const float*) d1, dx, dy1, c.n_in, c.n1, per, 1, nullptr);
                q.wait();
                y[sg][0].resize(c.n1), y[sg][1].resize(c.n2);
                q.memcpy(y[sg][0].data(), dy1, size_t(c.n1) * 4).wait();
                if (c.n2) q.memcpy(y[sg][1].data(), dy2, size_t(c.n2) * 4).wait();
            }
            int diff = 0;
            double worst = 0;
            for (int m = 0; m < 2; ++m) {
                const int n = m ? c.n2 : c.n1;
                const std::vector<float>& wf = m ? wf2 : wf1;
                for (int o = 0; o < n; ++o) {
                    if (std::memcmp(&y[1][m][o], &y[0][m][o], 4) != 0) ++diff;
                    const float* xr = x.data() + size_t(m ? 0 : o / per) * c.n_in;
                    double s = 0, mag = 0;
                    for (int i = 0; i < c.n_in; ++i) {
                        s += double(wf[size_t(o) * c.n_in + i]) * xr[i];
                        mag += std::fabs(double(wf[size_t(o) * c.n_in + i]) * xr[i]);
                    }
                    worst = std::fmax(worst, std::fabs(y[1][m][o] - s) / (mag + 1e-30));
                    ++checked;
                }
            }
            const bool ok = diff == 0 && worst < 1e-5;
            if (!ok) ++bad;
            std::printf("%s %s n_in %d outputs %d+%d per %d: %d outputs differ from the work-group kernel, worst %.2e\n",
                        ok ? "ok  " : "FAIL", type ? "bf16" : "f32 ", c.n_in, c.n1, c.n2, per, diff, worst);
            sycl::free(d1, q), sycl::free(d2, q), sycl::free(dx, q), sycl::free(dy1, q), sycl::free(dy2, q);
        }
    unsetenv("STRATA_SYCL_GEMV_SG");
    std::printf("%s: %d outputs, %d of %d cases failed\n", bad ? "FAIL" : "PASS", checked, bad,
                int(sizeof(cases) / sizeof(cases[0])) * 2);
    return bad ? 1 : 0;
}
