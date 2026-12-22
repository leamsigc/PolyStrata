// engine/sycl/poly_tests/mmq_test.cpp - Mmq's experts' products (the XMX kernels) against the host: random blocks of IQ3_XXS, IQ4_XS and
// Q6_K and the other formats the port takes (their fp16 scales, or NVFP4's UE4M3 scale bytes, small and finite), dequantized by strata_quant, times the rows in floats, summed in double.
// 6 matrices of uneven rows (0, 3, 37, 70, 9 and 300: one tile, part tiles, more than a work-group's 64 or 128), the rows' products
// written by ids.  Fails past a relative error of the row's sum of magnitudes of 2e-3 (the rows rounded to halves).  With
// STRATA_SYCL_MMQ_XMX=0 (the integer kernel) the rows are int8, a scale for 32 values: against the rows rounded the same
// way on the host, past 5e-3; against the floats it prints the error.
#include "poly/mmq.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/dequant.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }

struct Fmt { int type, bytes; std::vector<int> half_at; const char* name; int qk = 256; int ue4m3 = 0; int e8m0 = 0; };

int main() {
    using strata::poly::Mmq;
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    const char* xmxv = std::getenv("STRATA_SYCL_MMQ_XMX");
    const bool q8 = xmxv && xmxv[0] == '0';   // the integer kernel: every format's rows as Q8_1 (int8, a scale a block)
    const Fmt fmts[] = {{18, 98, {0}, "IQ3_XXS"}, {23, 136, {0}, "IQ4_XS"}, {14, 210, {208}, "Q6_K"},
                       {10, 84, {80, 82}, "Q2_K"},  {17, 74, {0}, "IQ2_XS"},
                       {11, 110, {108}, "Q3_K"},    {12, 144, {0, 2}, "Q4_K"},  {13, 176, {0, 2}, "Q5_K"},
                       {8, 34, {0}, "Q8_0", 32}, {40, 36, {}, "NVFP4", 64, 4},
                       {16, 66, {0}, "IQ2_XXS"}, {22, 82, {0}, "IQ2_S"}, {21, 110, {0}, "IQ3_S"}, {19, 50, {0}, "IQ1_S"},
                       {20, 18, {0}, "IQ4_NL", 32}, {39, 17, {}, "MXFP4", 32, 0, 1}, {42, 18, {0}, "Q2_0", 64}};
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    const std::vector<int> each = {0, 3, 37, 70, 9, 300};   // 300: more than 128, the work-groups of 2 or 4 sub-groups a tile
    const int n = int(each.size());
    std::vector<int32_t> bounds(n + 1, 0);
    for (int e = 0; e < n; ++e) bounds[e + 1] = bounds[e] + each[e];
    const int rows = bounds[n];
    std::vector<int32_t> ids(rows + Mmq::kIdsTail);
    std::iota(ids.begin(), ids.begin() + rows, 0);
    std::shuffle(ids.begin(), ids.begin() + rows, rng);
    for (int i = rows; i < int(ids.size()); ++i) ids[i] = 0;
    int bad = 0;
    for (const Fmt& f : fmts)
        for (int w_cols : {2048, 512}) {
            const int w_rows = 256;
            const size_t rb = size_t(w_cols / f.qk) * f.bytes, mb = rb * w_rows;
            std::vector<uint8_t> w(mb * n);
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
            std::vector<float> x(size_t(rows) * w_cols);
            for (auto& v : x) v = u(rng) * 3.f * (u(rng) > 0.98f ? 20.f : 1.f);   // a few large values, as activations have
            auto* dw = sycl::malloc_device<uint8_t>(w.size(), q);
            auto* dx = sycl::malloc_device<float>(x.size(), q);
            auto* dq = sycl::malloc_device<uint8_t>(Mmq::q8_bytes(rows, w_cols), q);
            auto* db = sycl::malloc_device<int32_t>(bounds.size(), q);
            auto* di = sycl::malloc_device<int32_t>(ids.size(), q);
            auto* dy = sycl::malloc_device<float>(size_t(rows) * w_rows, q);
            q.memcpy(dw, w.data(), w.size()).wait();
            q.memcpy(dx, x.data(), x.size() * 4).wait();
            q.memcpy(db, bounds.data(), bounds.size() * 4).wait();
            q.memcpy(di, ids.data(), ids.size() * 4).wait();
            q.fill(dy, 0.0f, size_t(rows) * w_rows).wait();
            Mmq mmq;
            Mmq::quantize(dx, nullptr, dq, f.type, w_cols, w_cols, rows, nullptr);
            mmq.mul(dw, f.type, w_rows, w_cols, mb, n, dq, db, di, rows, *std::max_element(each.begin(), each.end()), dy, w_rows, nullptr);
            std::vector<float> y(size_t(rows) * w_rows);
            q.memcpy(y.data(), dy, y.size() * 4).wait();
            std::vector<float> xr = x;   // the rows the product takes: int8, d = largest magnitude / 127, a 32-value block
            // the rows as int8 where the product takes them so: every format with STRATA_SYCL_MMQ_XMX=0
            const bool as_i8 = q8;
            if (as_i8)
                for (size_t b = 0; b < x.size() / 32; ++b) {
                    float a = 0;
                    for (int k = 0; k < 32; ++k) a = std::max(a, std::fabs(x[b * 32 + k]));
                    const float d = a / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
                    for (int k = 0; k < 32; ++k) xr[b * 32 + k] = d * float(int8_t(std::round(x[b * 32 + k] * id)));
                }
            if (q8)   // Q8_1 from the rows' halves (q8_1_from_halves): q = round(h / d), d kept as a half
                for (size_t b = 0; b < x.size() / 32; ++b) {
                    float h[32], a = 0;
                    for (int k = 0; k < 32; ++k) a = std::max(a, std::fabs(h[k] = float(sycl::half(x[b * 32 + k]))));
                    const float d = a / 127.0f, dh = float(sycl::half(d));
                    for (int k = 0; k < 32; ++k) xr[b * 32 + k] = a != 0.0f ? dh * std::round(h[k] / d) : 0.0f;
                }
            std::vector<float> wr(w_cols);
            double worst = 0, worst_f = 0;
            for (int e = 0; e < n; ++e)
                for (int r = 0; r < w_rows; ++r) {
                    strata::quant::dequant_row((strata::quant::Type) f.type, &w[e * mb + r * rb], wr.data(), w_cols);
                    for (int t = bounds[e]; t < bounds[e + 1]; ++t) {
                        double s = 0, m = 0, sf = 0;
                        for (int i = 0; i < w_cols; ++i) {
                            s += double(wr[i]) * xr[size_t(t) * w_cols + i];
                            sf += double(wr[i]) * x[size_t(t) * w_cols + i];
                            m += std::fabs(double(wr[i]) * x[size_t(t) * w_cols + i]);
                        }
                        const double yy = y[size_t(ids[t]) * w_rows + r];
                        worst = std::max(worst, std::fabs(s - yy) / (m + 1e-30));
                        worst_f = std::max(worst_f, std::fabs(sf - yy) / (m + 1e-30));
                    }
                }
            // STRATA_SYCL_MMQ_XMX=0: the card's h / d is not IEEE-exact, so a code next to a tie may round the other
            // way (one of the large values: about 1e-3 of the row, every format alike)
            const double tol = q8 ? 5e-3 : 2e-3;
            const bool ok = worst < tol;
            bad += !ok;
            std::printf("%-8s %4d x %4d, %d rows%s: worst relative error %.2e %s", f.name, w_rows, w_cols, rows,
                        as_i8 ? " as int8" : "", worst, ok ? "ok" : "FAIL");
            if (as_i8) std::printf(" (%.2e against the floats)", worst_f);
            std::printf("\n");
            {   // the dense path (one matrix, no ids: its halves, then a product of halves) with expert 0's rows
                q.fill(dy, 0.0f, size_t(rows) * w_rows).wait();
                if (!q8) Mmq::quantize(dx, nullptr, dq, f.type, w_cols, w_cols, rows, nullptr);
                mmq.mul(dw, f.type, w_rows, w_cols, mb, 1, dq, nullptr, nullptr, rows, rows, dy, w_rows, nullptr);
                q.memcpy(y.data(), dy, y.size() * 4).wait();
                double wd = 0;
                for (int r = 0; r < w_rows; ++r) {
                    strata::quant::dequant_row((strata::quant::Type) f.type, &w[r * rb], wr.data(), w_cols);
                    for (int t = 0; t < rows; ++t) {
                        double sd = 0, m = 0;
                        for (int i = 0; i < w_cols; ++i) {
                            sd += double(wr[i]) * x[size_t(t) * w_cols + i];
                            m += std::fabs(double(wr[i]) * x[size_t(t) * w_cols + i]);
                        }
                        wd = std::max(wd, std::fabs(sd - y[size_t(t) * w_rows + r]) / (m + 1e-30));
                    }
                }
                const bool okd = wd < 2e-3;
                bad += !okd;
                std::printf("%-8s %4d x %4d, %d rows, dense: worst relative error %.2e %s\n", f.name, w_rows, w_cols, rows,
                            wd, okd ? "ok" : "FAIL");
            }
            // dw stays: the dense path keeps a matrix's halves by its address, which a new allocation could take again
            sycl::free(dx, q); sycl::free(dq, q); sycl::free(db, q); sycl::free(di, q); sycl::free(dy, q);
        }
    return bad ? 1 : 0;
}
