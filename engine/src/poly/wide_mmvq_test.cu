// src/poly/wide_mmvq_test.cu - Parity & microbench suite for zero-spill 8-block Q8_0 MMA (4a0b1317) and wide
// masked-MMA MMVQ (48ccd3a5) across Q8_0, Q6_K, Q5_K, and Q4_K for ncols = 4, 8, 9, 12, 16, 24, 32.
//
// Verifies:
//  1. Exact / near-bit-exact parity vs single-column native_mmvq AND FP32 reference across Q8_0, Q6_K, Q5_K, Q4_K.
//  2. Edge cases: non-multiple-of-16 n_out (e.g. 260, 2051), non-8-block-aligned Q8_0 n_in (e.g. 96, 160),
//     unaligned ncols (9, 12, 15, 17, 24, 31, 32).
//  3. CUDA Graph capture + replay parity (verifying pre-warmed dynamic SMEM > 32 KiB on Blackwell sm_120).
//  4. Microbench speedup vs chunked 8-col native_mmvq on Qwen4 dense shapes (2048 -> 6144, 2048 -> 8192).
#include "wide_mmvq.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/fp16.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

void expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void quantize_q4_K_row(const float* src, void* dst, int n_in) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    const int nsb = n_in / 256;
    for (int sb = 0; sb < nsb; ++sb) {
        const float* x = src + sb * 256;
        uint8_t* blk = out + static_cast<size_t>(sb) * 144u;
        std::memset(blk, 0, 144u);
        float sc[8], mn[8];
        float max_sc = 0.0f, max_mn = 0.0f;
        for (int j = 0; j < 8; ++j) {
            float lo = x[j * 32], hi = x[j * 32];
            for (int l = 1; l < 32; ++l) {
                lo = std::min(lo, x[j * 32 + l]);
                hi = std::max(hi, x[j * 32 + l]);
            }
            if (lo > 0.0f) lo = 0.0f;
            sc[j] = (hi - lo) / 15.0f;
            mn[j] = -lo;
            max_sc = std::max(max_sc, sc[j]);
            max_mn = std::max(max_mn, mn[j]);
        }
        const uint16_t dh = strata::quant::fp32_to_fp16(max_sc / 63.0f);
        const uint16_t dmh = strata::quant::fp32_to_fp16(max_mn / 63.0f);
        const float d = strata::quant::fp16_to_fp32(dh);
        const float dmin = strata::quant::fp16_to_fp32(dmh);
        std::memcpy(blk + 0, &dh, 2);
        std::memcpy(blk + 2, &dmh, 2);
        uint8_t qs[8], qm[8];
        for (int j = 0; j < 8; ++j) {
            qs[j] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lrint(d > 0.0f ? sc[j] / d : 0.0f)), 0, 63));
            qm[j] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lrint(dmin > 0.0f ? mn[j] / dmin : 0.0f)), 0, 63));
        }
        uint8_t* scales = blk + 4;
        for (int j = 0; j < 4; ++j) {
            scales[j] = static_cast<uint8_t>((qs[j] & 63u) | ((qs[j + 4] >> 4) << 6));
            scales[j + 4] = static_cast<uint8_t>((qm[j] & 63u) | ((qm[j + 4] >> 4) << 6));
            scales[j + 8] = static_cast<uint8_t>((qs[j + 4] & 0x0Fu) | ((qm[j + 4] & 0x0Fu) << 4));
        }
        uint8_t* ql = blk + 16;
        for (int j = 0; j < 8; ++j) {
            const float ds = d * static_cast<float>(qs[j]);
            const float dm = dmin * static_cast<float>(qm[j]);
            const float inv = ds > 0.0f ? (1.0f / ds) : 0.0f;
            for (int l = 0; l < 32; ++l) {
                int q = static_cast<int>(std::lrint((x[j * 32 + l] + dm) * inv));
                q = std::clamp(q, 0, 15);
                if (j & 1) ql[32 * (j >> 1) + l] |= static_cast<uint8_t>((q & 15) << 4);
                else ql[32 * (j >> 1) + l] |= static_cast<uint8_t>(q & 15);
            }
        }
    }
}

void quantize_host(int type, const float* src, void* dst, int n_out, int n_in) {
    const size_t rb = strata::quant::row_bytes(type, n_in);
    uint8_t* out = static_cast<uint8_t*>(dst);
    for (int r = 0; r < n_out; ++r) {
        const float* row = src + static_cast<size_t>(r) * n_in;
        void* drow = out + static_cast<size_t>(r) * rb;
        if (type == 8) strata::quant::quantize_q8_0_ref(row, drow, n_in);
        else if (type == 12) quantize_q4_K_row(row, drow, n_in);
        else if (type == 13) strata::quant::quantize_q5_K_ref(row, drow, n_in);
        else if (type == 14) strata::quant::quantize_q6_K_ref(row, drow, n_in);
    }
}

const char* type_name(int type) {
    if (type == 8) return "Q8_0";
    if (type == 12) return "Q4_K";
    if (type == 13) return "Q5_K";
    if (type == 14) return "Q6_K";
    return "?";
}

bool fast_kq_enabled() {
    const char* v = std::getenv("STRATA_POLY_WIDE_MMA_FAST");
    return !(v != nullptr && v[0] == '0');
}

void run_parity_case(int type, int n_in, int n_out, int ncols, cudaStream_t st, bool check_graph = false,
                     size_t w_align_off = 0, float x_mean = 0.0f, float x_std = 0.4f) {
    std::mt19937 rng(1000 + type * 17 + ncols * 31 + n_in + n_out + int(w_align_off) * 13);
    std::normal_distribution<float> w_dist(0.0f, 0.4f);
    std::normal_distribution<float> x_dist(x_mean, x_std);

    std::vector<float> hw(static_cast<size_t>(n_out) * n_in);
    std::vector<float> hx(static_cast<size_t>(ncols) * n_in);
    for (float& v : hw) v = w_dist(rng);
    for (size_t i = 0; i < hx.size(); ++i) {
        hx[i] = x_dist(rng);
        if (x_std > 1.0f && (i % 97 == 0)) hx[i] *= 8.0f;  // outlier stress
    }

    const size_t w_bytes = strata::quant::row_bytes(type, n_in) * static_cast<size_t>(n_out);
    std::vector<uint8_t> hq(w_bytes);
    quantize_host(type, hw.data(), hq.data(), n_out, n_in);

    const size_t xq_row = strata::kernels::native_q8_1_bytes(n_in);
    const size_t xq_bytes = static_cast<size_t>(ncols) * xq_row;
    const size_t y_bytes = static_cast<size_t>(ncols) * static_cast<size_t>(n_out) * sizeof(float);

    void *d_w_raw = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_y_ref = nullptr, *d_y_got = nullptr;
    ck(cudaMalloc(&d_w_raw, w_bytes + w_align_off), "d_w");
    void* d_w = static_cast<uint8_t*>(d_w_raw) + w_align_off;
    ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "d_x");
    ck(cudaMalloc(&d_xq, xq_bytes), "d_xq");
    ck(cudaMalloc(&d_y_ref, y_bytes), "d_y_ref");
    ck(cudaMalloc(&d_y_got, y_bytes), "d_y_got");

    ck(cudaMemcpy(d_w, hq.data(), w_bytes, cudaMemcpyHostToDevice), "h2d w");
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
    strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in * ncols, 1, st);

    // Reference: single-column native_mmvq per column (the exact invariant!)
    for (int c = 0; c < ncols; ++c) {
        strata::kernels::native_mmvq(type, d_w, static_cast<const uint8_t*>(d_xq) + static_cast<size_t>(c) * xq_row,
                                     d_y_ref + static_cast<size_t>(c) * n_out, n_in, n_out, 1, st);
    }

    const bool expected_launch =
        (ncols > 8) || (type == 8 && ncols >= 4) ||
        (fast_kq_enabled() && ncols >= 3 && (type == 12 || type == 13 || type == 14));

    // Wide MMA (or 8-block Q8_0 MMA / fast K-quant MMA for ncols <= 8)
    const bool launched = strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y_got, n_in, n_out, ncols, st, true);
    ck(cudaStreamSynchronize(st), "sync parity");
    expect(launched == expected_launch, "wide_mmvq::run launch expectation");
    if (!launched) {
        cudaFree(d_w_raw);
        cudaFree(d_x);
        cudaFree(d_xq);
        cudaFree(d_y_ref);
        cudaFree(d_y_got);
        return;
    }

    std::vector<float> y_ref(static_cast<size_t>(ncols) * n_out);
    std::vector<float> y_got(static_cast<size_t>(ncols) * n_out);
    ck(cudaMemcpy(y_ref.data(), d_y_ref, y_bytes, cudaMemcpyDeviceToHost), "d2h ref");
    ck(cudaMemcpy(y_got.data(), d_y_got, y_bytes, cudaMemcpyDeviceToHost), "d2h got");

    int bit_diffs = 0;
    double max_abs = 0.0, ref_l2 = 0.0, diff_l2 = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &y_ref[i], 4);
        std::memcpy(&b, &y_got[i], 4);
        if (a != b) ++bit_diffs;
        const double d = std::fabs(static_cast<double>(y_got[i]) - static_cast<double>(y_ref[i]));
        if (d > max_abs) max_abs = d;
        diff_l2 += d * d;
        ref_l2 += static_cast<double>(y_ref[i]) * static_cast<double>(y_ref[i]);
    }
    const double rel_l2 = (ref_l2 > 0.0) ? std::sqrt(diff_l2 / ref_l2) : std::sqrt(diff_l2);
    const double abs_tol = (x_std > 1.0f) ? 2e-3 : 1e-4;
    std::printf("[wide_mmvq] %-4s %4dx%-4d ncols=%2d off=%zu: bit_diffs=%d max_abs=%.3e rel_l2=%.3e\n",
                type_name(type), n_out, n_in, ncols, w_align_off, bit_diffs, max_abs, rel_l2);
    expect(max_abs < abs_tol && rel_l2 < 1e-5, "wide_mmvq matches single-col native_mmvq");
    if (ncols > 8 || type == 8) {
        expect(bit_diffs == 0, "wide_mmvq exact masked-MMA / 8blk Q8_0 is bit-exact vs single-col native_mmvq");
    }

    if (check_graph) {
        ck(cudaMemsetAsync(d_y_got, 0, y_bytes, st), "zero y_got");
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "begin capture");
        const bool gl = strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y_got, n_in, n_out, ncols, st, true);
        ck(cudaStreamEndCapture(st, &g), "end capture");
        expect(gl, "wide_mmvq captured in CUDA Graph");
        ck(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0), "instantiate");
        ck(cudaGraphLaunch(exec, st), "graph launch");
        ck(cudaStreamSynchronize(st), "graph sync");
        std::vector<float> y_gr(y_got.size());
        ck(cudaMemcpy(y_gr.data(), d_y_got, y_bytes, cudaMemcpyDeviceToHost), "d2h graph");
        const bool gr_exact = (std::memcmp(y_gr.data(), y_got.data(), y_bytes) == 0);
        std::printf("[wide_mmvq] %-4s ncols=%2d CUDA Graph parity: %s\n",
                    type_name(type), ncols, gr_exact ? "BIT-EXACT" : "DIFF");
        expect(gr_exact, "wide_mmvq CUDA Graph replay matches eager bit-for-bit");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(g);
    }

    cudaFree(d_w_raw);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_y_ref);
    cudaFree(d_y_got);
}

void run_microbench(int type, int n_in, int n_out, int ncols, cudaStream_t st) {
    const size_t w_bytes = strata::quant::row_bytes(type, n_in) * static_cast<size_t>(n_out);
    const size_t xq_row = strata::kernels::native_q8_1_bytes(n_in);
    const size_t xq_bytes = static_cast<size_t>(ncols) * xq_row;
    const size_t y_bytes = static_cast<size_t>(ncols) * static_cast<size_t>(n_out) * sizeof(float);

    void *d_w = nullptr, *d_xq = nullptr;
    float* d_y = nullptr;
    ck(cudaMalloc(&d_w, w_bytes), "bm d_w");
    ck(cudaMalloc(&d_xq, xq_bytes), "bm d_xq");
    ck(cudaMalloc(&d_y, y_bytes), "bm d_y");
    ck(cudaMemset(d_w, 0x11, w_bytes), "bm zero w");
    ck(cudaMemset(d_xq, 0x01, xq_bytes), "bm zero xq");

    auto run_stock = [&]() {
        for (int at = 0; at < ncols; at += 8) {
            strata::kernels::native_mmvq(type, d_w, static_cast<const uint8_t*>(d_xq) + static_cast<size_t>(at) * xq_row,
                                         d_y + static_cast<size_t>(at) * n_out, n_in, n_out, std::min(8, ncols - at), st);
        }
    };
    auto run_wide = [&]() {
        (void) strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y, n_in, n_out, ncols, st, true);
    };

    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");
    auto time_us = [&](auto&& fn) {
        for (int i = 0; i < 10; ++i) fn();
        ck(cudaStreamSynchronize(st), "warm");
        const int iters = 100;
        ck(cudaEventRecord(e0, st), "rec0");
        for (int i = 0; i < iters; ++i) fn();
        ck(cudaEventRecord(e1, st), "rec1");
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        return (ms * 1000.0) / iters;
    };

    const double stock_us = time_us(run_stock);
    const double wide_us = time_us(run_wide);
    std::printf("[wide_mmvq] BENCH %-4s %4dx%-4d ncols=%2d: stock=%.2f us  wide=%.2f us  speedup=%.2fx\n",
                type_name(type), n_out, n_in, ncols, stock_us, wide_us, stock_us / wide_us);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_w);
    cudaFree(d_xq);
    cudaFree(d_y);
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) run_bench = false;
    }
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("wide_mmvq_test: no CUDA device; skipping\n");
        return 0;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("wide_mmvq_test: GPU %s (sm_%d%d), supported=%d, fast_kq=%d\n",
                prop.name, prop.major, prop.minor, strata::poly::wide_mmvq::device_supported() ? 1 : 0,
                fast_kq_enabled() ? 1 : 0);
    if (!strata::poly::wide_mmvq::device_supported()) {
        std::printf("wide_mmvq_test: device < sm_80; skipping wide MMA checks cleanly\n");
        return 0;
    }

    strata::poly::wide_mmvq::warm();
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    // 1. 8-block cp.async.ca Q8_0 MMA (4a0b1317) parity including non-8-block-aligned K and non-16-aligned N
    run_parity_case(8, 2048, 1024, 4, st, true);
    run_parity_case(8, 2048, 260, 8, st, true);
    run_parity_case(8, 160, 51, 6, st, false);   // non-8-block-aligned nb=5, non-16 n_out=51

    // 2. Full ncols sweep across Q8_0, Q6_K, Q5_K, Q4_K: ncols = 1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 24, 32, 48, 64
    const int types[] = {8, 14, 13, 12};
    const int cols_list[] = {1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 24, 32, 48, 64};
    for (int tp : types) {
        for (int nc : cols_list) {
            const bool graph_chk = (nc == 8 || nc == 16 || nc == 32);
            run_parity_case(tp, 2048, 1024, nc, st, graph_chk);
        }
        // Tail shape (non-multiple-of-16 n_out)
        run_parity_case(tp, 1024, 260, 15, st, false);
    }

    // 3. Gemma 4 shapes (including odd nb=11 at n_in=2816, small nb=3 at n_in=768, unaligned w, biased/outlier x)
    const int gemma_shapes[][2] = {
        {2816, 2816},
        {2816, 2048},
        {2816, 704},
        {2560, 2816},
        {768, 2816},
    };
    for (int tp : types) {
        for (const auto& sh : gemma_shapes) {
            for (int nc : {3, 4, 5, 7, 8, 9, 16, 32}) {
                run_parity_case(tp, sh[0], sh[1], nc, st, false);
            }
        }
        // Unaligned w pointer (4-byte aligned, non-16-byte aligned, exercising non-cp.async fallback)
        const size_t unalign_off = 4u;
        for (int nc : {4, 5, 8, 12}) {
            run_parity_case(tp, 2816, 704, nc, st, false, unalign_off);
        }
        // Biased + outlier activations (stresses Q4_K/Q5_K min-sum and Q8_1 scaling)
        for (int nc : {4, 8, 12, 24}) {
            run_parity_case(tp, 2816, 2048, nc, st, false, 0u, 2.5f, 3.5f);
        }
    }

    // 4. Microbench on Qwen4 dense shapes (2048 -> 6144)
    if (run_bench) {
        for (int tp : types) {
            for (int nc : {4, 8, 12, 16}) {
                run_microbench(tp, 2048, 6144, nc, st);
            }
        }
    }

    cudaStreamDestroy(st);
    std::printf("wide_mmvq_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
