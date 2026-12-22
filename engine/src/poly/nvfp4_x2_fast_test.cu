// src/poly/nvfp4_x2_fast_test.cu - Bit-exact GPU parity test and microbenchmark for STRATA_POLY_NVFP4_FAST=1
// (32-byte sector-coalesced activation cp.async producer + 64-bit mul_at pointer-table dispatch on Blackwell sm_120).
//
// Compares stock nvfp4_x2_mul against:
//   1) fast 32B-coalesced nvfp4_x2_mul (must be 0-ULP bit-exact across 0-mod-32 and 16-mod-32 x_row strides),
//   2) stock and fast nvfp4_x2_mul_at / Mmq::mul_at with non-contiguous scattered expert slots (64-bit offsets).
//
// usage: poly_nvfp4_x2_fast_test [--bench]   (exit 0: PASS; 77: no sm_120 NVFP4 x2 support)
#include "mmq.hpp"
#include "nvfp4_x2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::poly;

namespace {

bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("CUDA error (%s): %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}

template <typename T>
T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    if (!ck(cudaMalloc(&d, v.size() * sizeof(T)), "cudaMalloc")) return nullptr;
    if (!ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D")) {
        cudaFree(d);
        return nullptr;
    }
    return d;
}

// Fill synthetic NVFP4 blocks (36 bytes = 4 UE4M3 scales + 32 code bytes) with valid finite UE4M3 scales (no NaN/Inf).
void fill_nvfp4_weights(std::vector<uint8_t>& buf, std::mt19937& rng) {
    for (size_t off = 0; off + x2::kBlockBytes <= buf.size(); off += x2::kBlockBytes) {
        for (int s = 0; s < 4; ++s) {
            // UE4M3 bytes in [0x08..0x70] are clean normal finite positive values (no NaN/Inf/subnormal corner)
            buf[off + s] = (uint8_t) (0x10u + (rng() % 0x58u));
        }
        for (int c = 4; c < x2::kBlockBytes; ++c) {
            buf[off + c] = (uint8_t) (rng() & 0xFFu);
        }
    }
}

bool check_shape(int64_t w_rows, int64_t w_cols, std::mt19937& rng) {
    constexpr int kExperts = 8;
    const int32_t bounds_h[kExperts + 1] = {0, 73, 73, 80, 145, 146, 210, 211, 275};
    const int64_t total_routed = bounds_h[kExperts];
    const int64_t max_rows = 73;
    const int64_t unique_toks = 67;

    const size_t w_row = (size_t) (w_cols / x2::kBlock) * x2::kBlockBytes;
    const size_t mat_bytes = (size_t) w_rows * w_row;
    // Pad stride to 16B boundary as Engine slots do
    const size_t stride = (mat_bytes + 15) / 16 * 16;

    std::vector<uint8_t> w_contig(stride * kExperts, 0);
    for (int e = 0; e < kExperts; ++e) {
        std::vector<uint8_t> one(mat_bytes, 0);
        fill_nvfp4_weights(one, rng);
        std::memcpy(&w_contig[e * stride], one.data(), mat_bytes);
    }

    // Build non-contiguous permuted slot buffer with varying gaps (16B-aligned) to exercise 64-bit mul_at offsets
    const int perm_e[kExperts] = {5, 1, 7, 0, 3, 6, 2, 4};
    std::vector<int64_t> at_h(kExperts, 0);
    size_t cursor = 0;
    for (int slot = 0; slot < kExperts; ++slot) {
        const int e = perm_e[slot];
        at_h[e] = (int64_t) cursor;
        cursor += stride + (size_t) ((slot % 3) * 256);   // non-uniform gaps
    }
    std::vector<uint8_t> w_scat(cursor, 0);
    for (int e = 0; e < kExperts; ++e) {
        std::memcpy(&w_scat[(size_t) at_h[e]], &w_contig[e * stride], mat_bytes);
    }

    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> x((size_t) (unique_toks * w_cols));
    for (int64_t r = 0; r < unique_toks; ++r) {
        const float s = 0.25f + std::fabs(normal(rng));
        for (int64_t c = 0; c < w_cols; ++c) x[(size_t) (r * w_cols + c)] = normal(rng) * s;
    }
    std::vector<int32_t> from_h((size_t) total_routed), ids_h((size_t) total_routed);
    for (int64_t i = 0; i < total_routed; ++i) {
        from_h[(size_t) i] = (int32_t) ((i * 13 + 5) % unique_toks);
        ids_h[(size_t) i] = (int32_t) ((i * 37 + 11) % total_routed);
    }

    uint8_t* dw_c = upload(w_contig);
    uint8_t* dw_s = upload(w_scat);
    int64_t* dat = upload(at_h);
    float* dx = upload(x);
    int32_t* dbounds = upload(std::vector<int32_t>(bounds_h, bounds_h + kExperts + 1));
    int32_t* dfrom = upload(from_h);
    int32_t* dids = upload(ids_h);
    void* xq = nullptr;
    float* dy = nullptr;
    bool ok = dw_c && dw_s && dat && dx && dbounds && dfrom && dids &&
              ck(cudaMalloc(&xq, x2::rows_bytes(unique_toks, w_cols)), "malloc xq") &&
              ck(cudaMalloc(&dy, (size_t) (total_routed * w_rows) * sizeof(float)), "malloc dy");

    if (ok) {
        nvfp4_x2_quantize(dx, nullptr, xq, w_cols, w_cols, unique_toks, nullptr);

        auto run_and_fetch = [&](bool fast, bool use_at, bool use_from, bool dense) -> std::vector<float> {
            nvfp4_x2_set_fast_override(fast ? 1 : 0);
            const int64_t out_rows = dense ? unique_toks : total_routed;
            std::vector<float> y((size_t) (out_rows * w_rows), 0.f);
            cudaMemset(dy, 0, y.size() * sizeof(float));
            if (dense) {
                nvfp4_x2_mul(dw_c, w_rows, w_cols, 0, 1, xq, nullptr, nullptr, unique_toks, unique_toks, dy, w_rows,
                             nullptr, nullptr);
            } else if (use_at) {
                if (Mmq::nvfp4(40 /* NVFP4 */, w_cols)) {
                    Mmq mmq;
                    mmq.mul_at(dw_s, dat, 40 /* NVFP4 */, w_rows, w_cols, kExperts, xq, dbounds, dids, unique_toks,
                               max_rows, dy, w_rows, nullptr, use_from ? dfrom : nullptr);
                } else {
                    nvfp4_x2_mul_at(dw_s, dat, w_rows, w_cols, kExperts, xq, dbounds, dids, unique_toks, max_rows, dy,
                                    w_rows, nullptr, use_from ? dfrom : nullptr);
                }
            } else {
                nvfp4_x2_mul(dw_c, w_rows, w_cols, stride, kExperts, xq, dbounds, dids, unique_toks, max_rows, dy,
                             w_rows, nullptr, use_from ? dfrom : nullptr);
            }
            cudaDeviceSynchronize();
            cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost);
            return y;
        };

        // 1) Dense parity: stock vs fast
        const auto d_stock = run_and_fetch(false, false, false, true);
        const auto d_fast = run_and_fetch(true, false, false, true);
        const bool dense_exact = std::memcmp(d_stock.data(), d_fast.data(), d_stock.size() * sizeof(float)) == 0;

        // 2) Grouped + from scatter: stock mul vs fast mul vs stock mul_at vs fast mul_at
        const auto g_stock = run_and_fetch(false, false, true, false);
        const auto g_fast = run_and_fetch(true, false, true, false);
        const auto at_stock = run_and_fetch(false, true, true, false);
        const auto at_fast = run_and_fetch(true, true, true, false);

        const bool g_fast_exact = std::memcmp(g_stock.data(), g_fast.data(), g_stock.size() * sizeof(float)) == 0;
        const bool at_stock_exact = std::memcmp(g_stock.data(), at_stock.data(), g_stock.size() * sizeof(float)) == 0;
        const bool at_fast_exact = std::memcmp(g_stock.data(), at_fast.data(), g_stock.size() * sizeof(float)) == 0;

        // Ensure outputs are non-trivial (not all zeros)
        double sum_abs = 0.0;
        for (float v : g_stock) sum_abs += std::fabs(v);
        const bool non_zero = sum_abs > 1.0;

        std::printf("shape [%lld x %lld] (x_row=%zu, mod32=%zu): dense=%s grouped_fast=%s mul_at_stock=%s mul_at_fast=%s non_zero=%s\n",
                    (long long) w_rows, (long long) w_cols, x2::row_bytes(w_cols), x2::row_bytes(w_cols) % 32,
                    dense_exact ? "0-ULP" : "DIFF", g_fast_exact ? "0-ULP" : "DIFF",
                    at_stock_exact ? "0-ULP" : "DIFF", at_fast_exact ? "0-ULP" : "DIFF",
                    non_zero ? "ok" : "ZERO");
        ok = dense_exact && g_fast_exact && at_stock_exact && at_fast_exact && non_zero;
        nvfp4_x2_set_fast_override(-1);
    }

    for (void* p : {(void*) dw_c, (void*) dw_s, (void*) dat, (void*) dx, (void*) dbounds, (void*) dfrom, (void*) dids,
                    xq, (void*) dy})
        if (p) cudaFree(p);
    return ok;
}

void run_bench(std::mt19937& rng) {
    // Realistic MoE prefill layer: 32 cached experts (fragmented slots), 256 unique tokens, 2048 routed rows,
    // gate+up [1536, 2048] (768x2 FFN) and [1024, 1152] (16-mod-32 stride)
    for (const auto [w_rows, w_cols] : std::vector<std::pair<int64_t, int64_t>>{{1536, 2048}, {2048, 1152}}) {
        constexpr int kExperts = 32;
        constexpr int64_t kUnique = 256;
        constexpr int64_t kRouted = 2048;
        const size_t w_row = (size_t) (w_cols / x2::kBlock) * x2::kBlockBytes;
        const size_t mat = (size_t) w_rows * w_row;
        const size_t stride = (mat + 15) / 16 * 16;

        std::vector<uint8_t> w(stride * kExperts, 0);
        fill_nvfp4_weights(w, rng);
        std::vector<int64_t> at_h(kExperts);
        for (int e = 0; e < kExperts; ++e) at_h[e] = (int64_t) ((kExperts - 1 - e) * stride);

        std::vector<int32_t> bounds_h(kExperts + 1, 0);
        for (int e = 0; e < kExperts; ++e) bounds_h[e + 1] = (e + 1) * (int) (kRouted / kExperts);
        std::vector<int32_t> from_h(kRouted), ids_h(kRouted);
        for (int64_t i = 0; i < kRouted; ++i) {
            from_h[i] = (int32_t) ((i * 29 + 7) % kUnique);
            ids_h[i] = (int32_t) i;
        }
        std::vector<float> x((size_t) (kUnique * w_cols), 0.5f);

        uint8_t* dw = upload(w);
        int64_t* dat = upload(at_h);
        float* dx = upload(x);
        int32_t* dbounds = upload(bounds_h);
        int32_t* dfrom = upload(from_h);
        int32_t* dids = upload(ids_h);
        void* xq = nullptr;
        float* dy = nullptr;
        cudaMalloc(&xq, x2::rows_bytes(kUnique, w_cols));
        cudaMalloc(&dy, (size_t) (kRouted * w_rows) * sizeof(float));
        nvfp4_x2_quantize(dx, nullptr, xq, w_cols, w_cols, kUnique, nullptr);
        cudaDeviceSynchronize();

        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        constexpr int kWarm = 10, kIters = 40;

        auto bench_mode = [&](bool fast, bool fragmented_per_expert) -> float {
            nvfp4_x2_set_fast_override(fast ? 1 : 0);
            auto invoke = [&] {
                if (fragmented_per_expert) {
                    // Simulates fragmented cache slots without mul_at: 1 launch per non-adjacent expert
                    for (int e = 0; e < kExperts; ++e)
                        nvfp4_x2_mul(dw + (size_t) at_h[e], w_rows, w_cols, stride, 1, xq, dbounds + e, dids, kUnique,
                                     64, dy, w_rows, nullptr, dfrom);
                } else {
                    nvfp4_x2_mul_at(dw, dat, w_rows, w_cols, kExperts, xq, dbounds, dids, kUnique, 64, dy, w_rows,
                                    nullptr, dfrom);
                }
            };
            for (int i = 0; i < kWarm; ++i) invoke();
            cudaEventRecord(ev0);
            for (int i = 0; i < kIters; ++i) invoke();
            cudaEventRecord(ev1);
            cudaEventSynchronize(ev1);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            return ms / kIters;
        };

        const float ms_stock_grouped = bench_mode(false, false);
        const float ms_fast_grouped = bench_mode(true, false);
        const float ms_stock_frag = bench_mode(false, true);
        std::printf("BENCH [%lld x %lld] 32 experts x 64 tok (2048 routed): stock_mul=%.3f ms | fast_mul_at=%.3f ms (%.2fx) | stock_frag_32launches=%.3f ms -> fast_mul_at=%.3f ms (%.2fx)\n",
                    (long long) w_rows, (long long) w_cols,
                    ms_stock_grouped, ms_fast_grouped, ms_stock_grouped / ms_fast_grouped,
                    ms_stock_frag, ms_fast_grouped, ms_stock_frag / ms_fast_grouped);

        nvfp4_x2_set_fast_override(-1);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        for (void* p : {(void*) dw, (void*) dat, (void*) dx, (void*) dbounds, (void*) dfrom, (void*) dids, xq, (void*) dy})
            if (p) cudaFree(p);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0 || !nvfp4_x2_built()) {
        std::puts("poly_nvfp4_x2_fast_test: no Blackwell sm_120 NVFP4 x2 support, skipped");
        return 77;
    }
    std::mt19937 rng(20261207);
    bool all_ok = true;
    all_ok = check_shape(512, 2048, rng) && all_ok;    // x_row % 32 == 0
    all_ok = check_shape(300, 2048, rng) && all_ok;    // non-tile w_rows
    all_ok = check_shape(512, 1152, rng) && all_ok;    // x_row % 32 == 16 (tests shift4 == 0 and 1!)
    all_ok = check_shape(256, 128, rng) && all_ok;     // single K-step, x_row == 144 (mod 32 == 16)
    if (do_bench) run_bench(rng);
    std::puts(all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
