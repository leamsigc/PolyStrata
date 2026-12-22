// engine/sycl/poly_tests/qsa_score_test.cpp - q4_qsa_score() of a prompt batch: the batched kernel (a sub-group a block
// and 8 tokens, warp_sums<32>()) gives the bits of a sub-group a block and token (STRATA_SYCL_Q4_IDX_BATCH=0), for
// Qwen4's indexer (4 heads of 128), at batch sizes that fill 8 tokens or not, before and after the blocks run out.
// Prints each kernel's time over 8,192 blocks (a 32K prompt's last batch) for 1,024 tokens and for a verify window's
// 8, 5 and 2 (q4_qsa_score() takes the 8-token kernel from 8 rows).
#include "poly/qwen4_kernels.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }
namespace strata::poly { void q4_qsa_score_batch_force(int v); }

int main() {
    using namespace strata::poly;
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    constexpr int heads = 4, dim = 128, block = 4, max_blocks = 8192, max_rows = 1024;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hq(size_t(max_rows) * heads * dim), hp(size_t(max_blocks) * dim);
    for (auto& v : hq) v = nd(rng);
    for (auto& v : hp) v = nd(rng);
    hq[5] = -0.0f;   // signed zeros, as well
    auto* dq = sycl::malloc_device<float>(hq.size(), q);
    auto* dp = sycl::malloc_device<float>(hp.size(), q);
    auto* ds = sycl::malloc_device<float>(size_t(max_rows) * max_blocks, q);
    q.memcpy(dq, hq.data(), hq.size() * 4);
    q.memcpy(dp, hp.data(), hp.size() * 4).wait();
    std::vector<float> s0(size_t(max_rows) * max_blocks), s1(s0.size());
    auto run = [&](int batch, int rows, int64_t pos, std::vector<float>& out) {
        q4_qsa_score_batch_force(batch);
        q.fill(ds, 7.0f, out.size()).wait();
        q4_qsa_score(dq, dp, ds, max_blocks, max_blocks, heads, dim, block, pos, rows, nullptr, nullptr);
        q.wait();
        q.memcpy(out.data(), ds, out.size() * 4).wait();
    };
    int bad = 0, cases = 0;
    for (int rows : {1024, 1000, 37, 2})
        for (int64_t pos : {int64_t(0), int64_t(4000), int64_t(31743)}) {
            run(0, rows, pos, s0);
            run(1, rows, pos, s1);
            ++cases;
            if (std::memcmp(s0.data(), s1.data(), s0.size() * 4) != 0) {
                ++bad;
                size_t i = 0;
                while (std::memcmp(&s0[i], &s1[i], 4) == 0) ++i;
                std::printf("DIFFER rows=%d pos=%lld at row %zu block %zu: %.9g vs %.9g\n", rows, (long long) pos,
                            i / max_blocks, i % max_blocks, s0[i], s1[i]);
            }
        }
    for (int rows : {max_rows, 8, 5, 2})
        for (int batch : {0, 1, 0, 1}) {
            q4_qsa_score_batch_force(batch);
            std::vector<double> t;
            const int calls = rows == max_rows ? 10 : 200;
            for (int rep = 0; rep < 6; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < calls; ++i)
                    q4_qsa_score(dq, dp, ds, max_blocks, max_blocks, heads, dim, block, 31743, rows, nullptr, nullptr);
                q.wait();
                t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
                            calls);
            }
            std::sort(t.begin() + 1, t.end());
            std::printf("%s: %.1f us a call (%d tokens, 8,192 blocks)\n", batch ? "batched" : "a block and token", t[3],
                        rows);
        }
    q4_qsa_score_batch_force(-1);
    std::printf("%d of %d cases differ\n", bad, cases);
    sycl::free(dq, q); sycl::free(dp, q); sycl::free(ds, q);
    return bad ? 1 : 0;
}
