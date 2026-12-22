// engine/sycl/poly_tests/mmvq_bench.cpp - DIAGNOSTIC: native_mmvq time per call on Qwen4's dense Q8_0 shapes, 1..8 columns.
// Not a ctest.  Prints us/call (median of 5 batches of 200 calls) and the GB/s of the weight bytes.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }

int main(int argc, char** argv) {
    using namespace strata::kernels;
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    struct S { int n_in, n_out; const char* name; };
    const S shapes[] = {{2048, 12288, "attn_qkv_gate"}, {2048, 8192, "attn_q"},  {4096, 2048, "ssm_out/attn_output"},
                        {2048, 512, "shexp gate/up, attn_k/v"}, {512, 2048, "shexp down"}, {8192, 260, "hc_down_inject"},
                        {256, 8192, "hc_up"}};
    const int type = argc > 1 ? std::atoi(argv[1]) : 8;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (const S& s : shapes) {
        const size_t rb = size_t(s.n_in / 32) * 34, wbytes = rb * s.n_out;
        std::vector<uint8_t> w(wbytes);
        for (auto& b : w) b = uint8_t(rng());
        for (size_t blk = 0; blk < wbytes / 34; ++blk) {
            const sycl::half h(0.001f + 0.01f * std::fabs(u(rng)));
            std::memcpy(&w[blk * 34], &h, 2);
        }
        std::vector<float> x(size_t(s.n_in) * 8);
        for (auto& v : x) v = u(rng);
        // copies of the matrix cycled through, at least 512 MB in all, so the weights come from DRAM as in decode (not the cache)
        const int ncopy = std::max(2, int((512u << 20) / wbytes));
        auto* dw = sycl::malloc_device<uint8_t>(wbytes * ncopy, q);
        auto* dx = sycl::malloc_device<float>(x.size(), q);
        auto* dq = sycl::malloc_device<uint8_t>(native_q8_1_bytes(s.n_in, 8), q);
        auto* dy = sycl::malloc_device<float>(size_t(s.n_out) * 8, q);
        for (int c = 0; c < ncopy; ++c) q.memcpy(dw + size_t(c) * wbytes, w.data(), wbytes).wait();
        q.memcpy(dx, x.data(), x.size() * 4).wait();
        native_quantize_q8_1(dx, dq, s.n_in, 8, nullptr);
        q.wait();
        std::printf("%-26s %5d x %5d (%6.2f MB):", s.name, s.n_in, s.n_out, wbytes / 1e6);
        for (int cols : {1, 2, 3, 4, 6, 8}) {
            std::vector<double> us;
            for (int rep = 0; rep < 6; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 200; ++i) native_mmvq(type, dw + size_t(i % ncopy) * wbytes, dq, dy, s.n_in, s.n_out, cols, nullptr);
                q.wait();
                us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200);
            }
            us.erase(us.begin());   // the first batch warms up
            std::sort(us.begin(), us.end());
            std::printf("  c%d %6.1f us (%3.0f GB/s)", cols, us[2], wbytes / us[2] / 1e3);
        }
        // every column of a multi-column call bitwise the single-column call's (native_mmvq_multi_exact)
        int bad = 0;
        const size_t col_q = native_q8_1_bytes(s.n_in, 1);
        std::vector<float> ym(size_t(s.n_out) * 8), y1(s.n_out);
        for (int cols = 2; cols <= 8; ++cols) {
            native_mmvq(type, dw, dq, dy, s.n_in, s.n_out, cols, nullptr);
            q.memcpy(ym.data(), dy, ym.size() * 4).wait();
            for (int j = 0; j < cols; ++j) {
                native_mmvq(type, dw, dq + j * col_q, dy, s.n_in, s.n_out, 1, nullptr);
                q.memcpy(y1.data(), dy, y1.size() * 4).wait();
                if (std::memcmp(y1.data(), ym.data() + size_t(j) * s.n_out, y1.size() * 4) != 0) ++bad;
            }
        }
        std::printf("  bits %s\n", bad ? "DIFFER" : "same");
        sycl::free(dw, q); sycl::free(dx, q); sycl::free(dq, q); sycl::free(dy, q);
    }
    // gemv_f32 / gemv_bf16 (the router, the indexer's projections, the shared expert's gate): rows 1..8, and each row of a
    // multi-row call bitwise the one-row call's
    struct G { int n_in, n_out; bool bf16; const char* name; };
    const G gs[] = {{2048, 256, false, "router f32"}, {2048, 1, false, "shexp gate f32"}, {2048, 512, true, "idx q_proj bf16"},
                    {2048, 128, true, "idx k_proj bf16"}, {2048, 8192, true, "8192-row bf16"}, {8192, 256, true, "8192-in bf16"}};
    for (const G& g : gs) {
        const size_t wn = size_t(g.n_in) * g.n_out, wbytes = wn * (g.bf16 ? 2 : 4);
        const int ncopy = std::max(2, int((512u << 20) / wbytes));
        auto* dw = sycl::malloc_device<uint8_t>(wbytes * ncopy, q);
        std::vector<uint8_t> w(wbytes);
        if (g.bf16) { auto* p = reinterpret_cast<uint16_t*>(w.data()); for (size_t i = 0; i < wn; ++i) { float f = u(rng); uint32_t b; std::memcpy(&b, &f, 4); p[i] = uint16_t(b >> 16); } }
        else { auto* p = reinterpret_cast<float*>(w.data()); for (size_t i = 0; i < wn; ++i) p[i] = u(rng); }
        for (int c = 0; c < ncopy; ++c) q.memcpy(dw + size_t(c) * wbytes, w.data(), wbytes).wait();
        std::vector<float> x(size_t(g.n_in) * 8);
        for (auto& v : x) v = u(rng);
        auto* dx = sycl::malloc_device<float>(x.size(), q);
        auto* dy = sycl::malloc_device<float>(size_t(g.n_out) * 8, q);
        q.memcpy(dx, x.data(), x.size() * 4).wait();
        auto call = [&](const uint8_t* wp, const float* xp, int rows) {
            if (g.bf16) strata::poly::gemv_bf16(reinterpret_cast<const uint16_t*>(wp), xp, dy, g.n_in, g.n_out, g.n_out, rows, nullptr);
            else strata::poly::gemv_f32(reinterpret_cast<const float*>(wp), xp, dy, g.n_in, g.n_out, g.n_out, rows, nullptr);
        };
        std::printf("%-26s %5d x %5d (%6.2f MB):", g.name, g.n_in, g.n_out, wbytes / 1e6);
        for (int rows : {1, 2, 3, 4, 6, 8}) {
            std::vector<double> us;
            for (int rep = 0; rep < 6; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 200; ++i) call(dw + size_t(i % ncopy) * wbytes, dx, rows);
                q.wait();
                us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200);
            }
            us.erase(us.begin());
            std::sort(us.begin(), us.end());
            std::printf("  r%d %6.1f us", rows, us[2]);
        }
        int bad = 0;
        std::vector<float> ym(size_t(g.n_out) * 8), y1(g.n_out);
        for (int rows = 2; rows <= 8; ++rows) {
            call(dw, dx, rows);
            q.memcpy(ym.data(), dy, ym.size() * 4).wait();
            for (int t = 0; t < rows; ++t) {
                call(dw, dx + size_t(t) * g.n_in, 1);
                q.memcpy(y1.data(), dy, y1.size() * 4).wait();
                if (std::memcmp(y1.data(), ym.data() + size_t(t) * g.n_out, y1.size() * 4) != 0) ++bad;
            }
        }
        std::printf("  bits %s\n", bad ? "DIFFER" : "same");
        sycl::free(dw, q); sycl::free(dx, q); sycl::free(dy, q);
    }
    return 0;
}
