// engine/sycl/poly_tests/mmvq_test.cpp - native_mmvq on SYCL against the host: random blocks of every format the port takes (their
// fp16 scales, or NVFP4's UE4M3 scale bytes, set to small finite values), dequantized by strata_quant, times the Q8_1 input the card quantized,
// summed in double.  Fails past a relative error of 1e-5 of the row's sum of magnitudes.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/dequant.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }

struct Fmt { int type, qk, bytes; std::vector<int> half_at; const char* name; int ue4m3 = 0; int e8m0 = 0; };

int main() {
    using namespace strata::kernels;
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    const Fmt fmts[] = {
        {8, 32, 34, {0}, "Q8_0"},       {11, 256, 110, {108}, "Q3_K"}, {12, 256, 144, {0, 2}, "Q4_K"},
        {13, 256, 176, {0, 2}, "Q5_K"}, {14, 256, 210, {208}, "Q6_K"}, {18, 256, 98, {0}, "IQ3_XXS"},
        {23, 256, 136, {0}, "IQ4_XS"},  {10, 256, 84, {80, 82}, "Q2_K"}, {17, 256, 74, {0}, "IQ2_XS"},
        {40, 64, 36, {}, "NVFP4", 4},   {16, 256, 66, {0}, "IQ2_XXS"}, {22, 256, 82, {0}, "IQ2_S"},
        {21, 256, 110, {0}, "IQ3_S"},  {19, 256, 50, {0}, "IQ1_S"},  {20, 32, 18, {0}, "IQ4_NL"},
        {39, 32, 17, {}, "MXFP4", 0, 1}, {42, 64, 18, {0}, "Q2_0"},
    };
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    int bad = 0;
    for (const Fmt& f : fmts)
        for (int cols : {1, 3}) {
            const int n_in = 2048, n_out = 515;
            const size_t rb = size_t(n_in / f.qk) * f.bytes;
            std::vector<uint8_t> w(rb * n_out);
            for (auto& b : w) b = uint8_t(rng());
            for (size_t blk = 0; blk < w.size() / f.bytes; ++blk)
                for (int at : f.half_at) {
                    const sycl::half h(0.001f + 0.01f * std::fabs(u(rng)));
                    std::memcpy(&w[blk * f.bytes + at], &h, 2);
                }
            for (size_t blk = 0; blk < w.size() / f.bytes; ++blk)   // UE4M3 scale bytes (NVFP4's four): 2^-3 to about 2^-1
                for (int k = 0; k < f.ue4m3; ++k) w[blk * f.bytes + k] = uint8_t(0x28 + rng() % 0x10);
            for (size_t blk = 0; f.e8m0 && blk < w.size() / f.bytes; ++blk)   // MXFP4's E8M0 exponent: 2^-9 to 2^-2
                w[blk * f.bytes] = uint8_t(118 + rng() % 8);
            std::vector<float> x(size_t(n_in) * cols);
            for (auto& v : x) v = u(rng) * 3.f;
            const size_t qb = native_q8_1_bytes(n_in, cols);
            auto* dw = sycl::malloc_device<uint8_t>(w.size(), q);
            auto* dx = sycl::malloc_device<float>(x.size(), q);
            auto* dq = sycl::malloc_device<uint8_t>(qb, q);
            auto* dy = sycl::malloc_device<float>(size_t(n_out) * cols, q);
            q.memcpy(dw, w.data(), w.size()).wait();
            q.memcpy(dx, x.data(), x.size() * 4).wait();
            native_quantize_q8_1(dx, dq, n_in, cols, nullptr);
            native_mmvq(f.type, dw, dq, dy, n_in, n_out, cols, nullptr);
            std::vector<uint8_t> xq(qb);
            std::vector<float> y(size_t(n_out) * cols);
            q.memcpy(xq.data(), dq, qb).wait();
            q.memcpy(y.data(), dy, y.size() * 4).wait();
            // the Q8_1 input as floats: d * q, d the block's first half
            std::vector<float> xd(x.size());
            for (size_t b = 0; b < x.size() / 32; ++b) {
                sycl::half d;
                std::memcpy(&d, &xq[b * 36], 2);
                for (int k = 0; k < 32; ++k) xd[b * 32 + k] = float(d) * float(int8_t(xq[b * 36 + 4 + k]));
            }
            std::vector<float> wr(n_in);
            double worst = 0;
            for (int r = 0; r < n_out; ++r) {
                if (!strata::quant::dequant_row((strata::quant::Type) f.type, &w[r * rb], wr.data(), n_in)) {
                    std::printf("%s: no host dequant\n", f.name);
                    return 2;
                }
                for (int c = 0; c < cols; ++c) {
                    double s = 0, m = 0;
                    for (int i = 0; i < n_in; ++i) {
                        s += double(wr[i]) * xd[size_t(c) * n_in + i];
                        m += std::fabs(double(wr[i]) * xd[size_t(c) * n_in + i]);
                    }
                    const double e = std::fabs(s - y[size_t(c) * n_out + r]) / (m + 1e-30);
                    worst = std::max(worst, e);
                }
            }
            const bool ok = worst < 1e-5;
            bad += !ok;
            std::printf("%-8s cols %d: worst relative error %.2e %s\n", f.name, cols, worst, ok ? "ok" : "FAIL");
            sycl::free(dw, q); sycl::free(dx, q); sycl::free(dq, q); sycl::free(dy, q);
        }
    return bad ? 1 : 0;
}
