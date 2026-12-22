// engine/sycl/poly_tests/df2_attn_test.cpp - the DFlash2 drafter's XMX attention (dflash2_kernels.cpp's attn_part_xmx)
// with both query tiles of a KV head in one work-group (pair 1) gives the bits of a work-group a tile (pair 0): every
// part[] row, for bf16 and float rings, with and without the ring's tags, causal or not, at anchors before the window
// fills, at its edge and with the ring wrapped.  Prints each path's time a call at the drafter's shape (Qwen4's
// DFlash2: 16 heads, 2 KV heads, blocks of 8, a sliding window of 2048).  Exit 77 (skipped) without bf16 dpas.
#include "dflash2_kernels.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }

int main() {
    namespace df2k = strata::poly::df2k;
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    if (!df2k::xmx_bf16(nullptr)) { std::printf("no bf16 dpas of 8 x 16 x 16: skipped\n"); return 77; }
    constexpr int kHd = 128, n_heads = 16, n_kv = 2, q_tiles = 2, n_tiles = n_kv * q_tiles, window = 2048;
    constexpr int slots = 2064, chunks = 33, B = 8;
    const size_t part_n = size_t(chunks) * n_tiles * 32 * 130;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hq(size_t(B) * n_heads * kHd), hkf(size_t(n_kv) * slots * kHd), hvf(hkf.size()),
        hkb(size_t(B) * n_kv * kHd), hvb(hkb.size());
    for (auto* v : {&hq, &hkf, &hvf, &hkb, &hvb}) for (auto& x : *v) x = nd(rng);
    std::vector<uint16_t> hk16(hkf.size()), hv16(hvf.size());
    for (size_t i = 0; i < hkf.size(); ++i) {
        uint32_t a, b;
        std::memcpy(&a, &hkf[i], 4); std::memcpy(&b, &hvf[i], 4);
        hk16[i] = uint16_t(a >> 16); hv16[i] = uint16_t(b >> 16);
    }
    auto* q_d = sycl::malloc_device<float>(hq.size(), q);
    auto* kf = sycl::malloc_device<float>(hkf.size(), q);
    auto* vf = sycl::malloc_device<float>(hvf.size(), q);
    auto* k16 = sycl::malloc_device<uint16_t>(hk16.size(), q);
    auto* v16 = sycl::malloc_device<uint16_t>(hv16.size(), q);
    auto* kb = sycl::malloc_device<float>(hkb.size(), q);
    auto* vb = sycl::malloc_device<float>(hvb.size(), q);
    auto* tag = sycl::malloc_device<int64_t>(slots, q);
    auto* meta = sycl::malloc_device<int32_t>(2, q);   // anchor, epoch
    auto* part = sycl::malloc_device<float>(part_n, q);
    q.memcpy(q_d, hq.data(), hq.size() * 4); q.memcpy(kf, hkf.data(), hkf.size() * 4);
    q.memcpy(vf, hvf.data(), hvf.size() * 4); q.memcpy(k16, hk16.data(), hk16.size() * 2);
    q.memcpy(v16, hv16.data(), hv16.size() * 2); q.memcpy(kb, hkb.data(), hkb.size() * 4);
    q.memcpy(vb, hvb.data(), hvb.size() * 4).wait();

    std::vector<float> p0(part_n), p1(part_n);
    auto run = [&](int pair, bool bf16, bool tagged, int causal, int nblk, std::vector<float>& out) {
        q.fill(part, -12345.f, part_n).wait();
        df2k::attn_part_xmx(bf16, n_tiles, chunks, nullptr, q_d, bf16 ? (const void*) k16 : (const void*) kf,
                            bf16 ? (const void*) v16 : (const void*) vf, kb, vb, meta, slots, window, n_heads, n_kv,
                            q_tiles, nblk, causal, part, tagged ? tag : nullptr, meta + 1, pair);
        q.wait();
        q.memcpy(out.data(), part, part_n * 4).wait();
    };
    int bad = 0, cases = 0;
    for (int s : {5, 100, 2047, 2050, 3000, 7777}) {
        // tags: the slot's position at epoch 3, a few slots stale (another position), as the ring after a rollback
        std::vector<int64_t> ht(slots);
        for (int k = 0; k < slots; ++k) ht[k] = -1;
        const int lo = std::max(0, s - (window - 1));
        for (int pos = lo; pos < s; ++pos) ht[pos % slots] = (int64_t(3) << 32) | ((pos % 97 == 13) ? pos + 1 : pos);
        q.memcpy(tag, ht.data(), slots * 8);
        const int32_t m[2] = {s, 3};
        q.memcpy(meta, m, 8).wait();
        for (bool bf16 : {true, false})
            for (bool tagged : {false, true})
                for (int causal : {0, 1})
                    for (int nblk : {8, 5}) {
                        run(0, bf16, tagged, causal, nblk, p0);
                        run(1, bf16, tagged, causal, nblk, p1);
                        ++cases;
                        if (std::memcmp(p0.data(), p1.data(), part_n * 4) != 0) {
                            ++bad;
                            size_t i = 0;
                            while (std::memcmp(&p0[i], &p1[i], 4) == 0) ++i;
                            std::printf("DIFFER s=%d bf16=%d tag=%d causal=%d nblk=%d at %zu: %g vs %g\n", s, bf16, tagged,
                                        causal, nblk, i, p0[i], p1[i]);
                        }
                    }
    }
    // time a call, the window full (33 chunks), bf16 ring, tags on (as the drafter runs)
    double us[2];
    for (int pair : {0, 1, 0, 1}) {
        std::vector<double> t;
        for (int rep = 0; rep < 6; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 200; ++i)
                df2k::attn_part_xmx(true, n_tiles, chunks, nullptr, q_d, k16, v16, kb, vb, meta, slots, window, n_heads,
                                    n_kv, q_tiles, B, 0, part, tag, meta + 1, pair);
            q.wait();
            t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200);
        }
        std::sort(t.begin() + 1, t.end());
        us[pair] = t[3];
        std::printf("pair %d: %.1f us a call\n", pair, us[pair]);
    }
    std::printf("%d of %d cases differ\n", bad, cases);
    for (void* p : {(void*) q_d, (void*) kf, (void*) vf, (void*) k16, (void*) v16, (void*) kb, (void*) vb, (void*) tag,
                    (void*) meta, (void*) part})
        sycl::free(p, q);
    return bad ? 1 : 0;
}
