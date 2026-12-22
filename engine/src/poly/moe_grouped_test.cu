// src/poly/moe_grouped_test.cu - Standalone GPU parity (and optional microbench) for poly_moe_fused_run()
// against the default moe_card() sequence (native_mmvq_ids + swiglu_clamp_q8_rows + native_mmvq_ids).
//
// Verifies:
//   - Strict 0-ULP bit-exact parity for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M
//   - Tight FP32 parity for IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 (4-warp vs 1-warp addition order)
//   - Strict 0-ULP bit-exact parity between NT=256 and NT=512 (CUDA), and between ungrouped and grouped dedup
//   - Shapes 2048x512 across n in {1, 2, 4, 8} with n_used=8 (including groups of >4 entries), plus finite clamp
//
// Usage: poly_moe_grouped_test [--bench]   (exit 0: pass; 77: no GPU; 1: failure)
#include "moe_grouped.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

namespace k = strata::kernels;
namespace p = strata::poly;

int g_failures = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <typename T>
T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    ck(cudaMalloc(&d, std::max<size_t>(1, v.size()) * sizeof(T)), "malloc");
    if (!v.empty()) ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
    return d;
}

std::vector<float> download(const float* d, size_t n) {
    std::vector<float> h(n);
    ck(cudaDeviceSynchronize(), "sync");
    ck(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
    return h;
}

// Fill random quantized weight matrix with valid small FP16 scales so outputs stay well-conditioned and finite.
std::vector<uint8_t> make_random_weights(int type, int n_in, int n_out, std::mt19937& rng) {
    const int qk = (type == 8) ? 32 : 256;
    const size_t blk = k::native_mmvq_weight_bytes(type, qk, 1);
    const size_t total = k::native_mmvq_weight_bytes(type, n_in, n_out);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> scale_dist(1e-3f, 8e-3f);
    std::vector<uint8_t> buf(total);
    for (uint8_t& c : buf) c = static_cast<uint8_t>(byte_dist(rng));

    auto put_half = [&](uint8_t* dst, float v) {
        const __half h = __float2half(v);
        std::memcpy(dst, &h, 2);
    };

    const size_t n_blocks = total / blk;
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* ptr = buf.data() + b * blk;
        switch (type) {
            case 8:   // Q8_0: d at 0
            case 16:  // IQ2_XXS: d at 0
            case 17:  // IQ2_XS: d at 0
            case 18:  // IQ3_XXS: d at 0
            case 19:  // IQ1_S: d at 0
            case 21:  // IQ3_S: d at 0
            case 22:  // IQ2_S: d at 0
            case 23:  // IQ4_XS: d at 0
                put_half(ptr, scale_dist(rng));
                break;
            case 10:  // Q2_K: dm (half2) at offset 80 (scales[16] + qs[64])
                put_half(ptr + 80, scale_dist(rng));
                put_half(ptr + 82, scale_dist(rng));
                break;
            case 11:  // Q3_K: d at offset 108 (hmask[32] + qs[64] + scales[12])
                put_half(ptr + 108, scale_dist(rng));
                break;
            case 12:  // Q4_K: dm (half2) at offset 0
            case 13:  // Q5_K: dm (half2) at offset 0
                put_half(ptr + 0, scale_dist(rng));
                put_half(ptr + 2, scale_dist(rng));
                break;
            case 14:  // Q6_K: d at offset 208 (ql[128] + qh[64] + scales[16])
                put_half(ptr + 208, scale_dist(rng));
                break;
            case 29: {  // IQ1_M: f16 scale split across top nibbles of scales[0..3] at offset 48
                const __half d = __float2half(scale_dist(rng));
                uint16_t u = 0;
                std::memcpy(&u, &d, 2);
                uint16_t* sc = reinterpret_cast<uint16_t*>(ptr + 48);
                for (int i = 0; i < 4; ++i) {
                    sc[i] = static_cast<uint16_t>((sc[i] & 0x0FFFu) | (((u >> (4 * i)) & 0xFu) << 12));
                }
                break;
            }
            default:
                std::fprintf(stderr, "unknown type %d\n", type);
                std::exit(1);
        }
    }
    return buf;
}

bool is_iq_exact_type(int t) {
    return t == 12 || t == 13 || t == 16 || t == 17 || t == 18 || t == 19 || t == 21 || t == 22 || t == 23 || t == 29;
}

void check_compare(const std::string& label, const std::vector<float>& ref, const std::vector<float>& got,
                   bool require_bit_exact) {
    size_t bit_diff = 0;
    size_t non_finite = 0;
    double max_abs = 0.0;
    double max_ref = 0.0;
    double sq_diff = 0.0;
    double sq_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            ++non_finite;
            continue;
        }
        if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) ++bit_diff;
        const double r = static_cast<double>(ref[i]);
        const double g = static_cast<double>(got[i]);
        const double ad = std::fabs(r - g);
        max_abs = std::max(max_abs, ad);
        max_ref = std::max(max_ref, std::fabs(r));
        sq_diff += ad * ad;
        sq_ref += r * r;
    }
    const double l2_rel = (sq_ref > 0.0) ? std::sqrt(sq_diff / sq_ref) : std::sqrt(sq_diff);
    const double max_norm = (max_ref > 1e-6) ? (max_abs / max_ref) : max_abs;
    bool bad = non_finite > 0;
    if (require_bit_exact) {
        bad = bad || (bit_diff > 0);
    } else {
        // K-quant/Q8_0: 1-warp vs 4-warp FP32 reduction order difference (plus rare Q8_1 0.5-tie flip).
        bad = bad || (l2_rel > 2e-3) || (max_norm > 5e-2 && max_abs > 5e-3);
    }
    std::printf("%-58s bit_diff=%-6zu max_abs=%.3e l2_rel=%.3e  %s\n",
                label.c_str(), bit_diff, max_abs, l2_rel, bad ? "FAIL" : "ok");
    if (bad) ++g_failures;
}

struct FormatCase {
    int gu_type;
    int d_type;
    const char* name;
};

void run_case(const FormatCase& fc, int n_embd, int n_ff, int n_expert, int n_used,
              const std::vector<int>& ns, float clamp_limit, bool with_scales,
              std::mt19937& rng, cudaStream_t st) {
    const size_t gu_bytes = k::native_mmvq_weight_bytes(fc.gu_type, n_embd, n_ff);
    const size_t gu2 = 2 * gu_bytes;
    const size_t d_bytes = k::native_mmvq_weight_bytes(fc.d_type, n_ff, n_embd);

    std::vector<void*> d_blobs(static_cast<size_t>(n_expert), nullptr);
    for (int e = 0; e < n_expert; ++e) {
        auto w_gate = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
        auto w_up = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
        auto w_down = make_random_weights(fc.d_type, n_ff, n_embd, rng);
        std::vector<uint8_t> blob(gu2 + d_bytes);
        std::memcpy(blob.data(), w_gate.data(), gu_bytes);
        std::memcpy(blob.data() + gu_bytes, w_up.data(), gu_bytes);
        std::memcpy(blob.data() + gu2, w_down.data(), d_bytes);
        d_blobs[static_cast<size_t>(e)] = upload(blob);
    }
    const void* const* d_table = reinterpret_cast<const void* const*>(upload(d_blobs));

    std::vector<float> h_gs, h_us;
    float* d_gs = nullptr;
    float* d_us = nullptr;
    if (with_scales) {
        std::uniform_real_distribution<float> sd(0.5f, 1.5f);
        h_gs.resize(static_cast<size_t>(n_expert));
        h_us.resize(static_cast<size_t>(n_expert));
        for (int e = 0; e < n_expert; ++e) {
            h_gs[static_cast<size_t>(e)] = sd(rng);
            h_us[static_cast<size_t>(e)] = sd(rng);
        }
        d_gs = upload(h_gs);
        d_us = upload(h_us);
    }

    const int max_n = *std::max_element(ns.begin(), ns.end());
    const int max_rr = max_n * n_used;
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_x(static_cast<size_t>(max_n) * n_embd);
    for (float& v : h_x) v = nd(rng);
    float* d_x = upload(h_x);

    const size_t xq_row = k::native_q8_1_bytes(n_embd);
    const size_t hq_row = k::native_q8_1_bytes(n_ff);
    void* d_xq = nullptr;
    void* d_hq_ref = nullptr;
    void* d_hq_got = nullptr;
    void* d_grp = nullptr;
    float* d_g = nullptr;
    float* d_out_ref = nullptr;
    float* d_out_got = nullptr;
    ck(cudaMalloc(&d_xq, static_cast<size_t>(max_n) * xq_row), "xq");
    ck(cudaMalloc(&d_hq_ref, static_cast<size_t>(max_rr) * hq_row), "hq_ref");
    ck(cudaMalloc(&d_hq_got, static_cast<size_t>(max_rr) * hq_row), "hq_got");
    ck(cudaMalloc(&d_grp, std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes)), "grp");
    ck(cudaMalloc(&d_g, static_cast<size_t>(max_rr) * 2 * n_ff * sizeof(float)), "g");
    ck(cudaMalloc(&d_out_ref, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "out_ref");
    ck(cudaMalloc(&d_out_got, static_cast<size_t>(max_rr) * n_embd * sizeof(float)), "out_got");

    k::native_quantize_q8_1(d_x, d_xq, n_embd, max_n, st);

    for (int n : ns) {
        const int rr = n * n_used;
        std::vector<int32_t> h_ids(static_cast<size_t>(rr));
        // Create realistic duplicates across tokens (including >4 hits on expert 0 when n == 8).
        for (int t = 0; t < n; ++t) {
            for (int u = 0; u < n_used; ++u) {
                if (u == 0 && t < 6) h_ids[static_cast<size_t>(t * n_used + u)] = 0;
                else h_ids[static_cast<size_t>(t * n_used + u)] = static_cast<int32_t>((t * 3 + u) % n_expert);
            }
        }
        int32_t* d_ids = upload(h_ids);

        // Reference: existing moe_card() sequence (native_mmvq_ids -> swiglu_clamp_q8_rows -> native_mmvq_ids).
        k::MmvqIds gu_ref{d_table, d_ids, 0, d_xq, xq_row, n_used, d_g, static_cast<size_t>(2 * n_ff),
                          false, nullptr, false};
        k::native_mmvq_ids(fc.gu_type, gu_ref, rr, n_embd, 2 * n_ff, st);
        p::ExpertScales es{d_gs, d_us, d_ids};
        p::swiglu_clamp_q8_rows(d_g, d_hq_ref, n_ff, rr, clamp_limit, st, &es);
        k::MmvqIds dn_ref{d_table, d_ids, gu2, d_hq_ref, hq_row, 1, d_out_ref, static_cast<size_t>(n_embd),
                          false, nullptr, false};
        k::native_mmvq_ids(fc.d_type, dn_ref, rr, n_ff, n_embd, st);
        const auto ref = download(d_out_ref, static_cast<size_t>(rr) * n_embd);

        p::PolyMoeFusedArgs fa;
        fa.table = d_table;
        fa.ids = d_ids;
        fa.up_off = gu_bytes;
        fa.down_off = gu2;
        fa.xq = d_xq;
        fa.hq = d_hq_got;
        fa.out = d_out_got;
        fa.grp_buf = d_grp;
        fa.grp_bytes = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
        fa.gate_scale = d_gs;
        fa.up_scale = d_us;
        fa.clamp_limit = clamp_limit;
        fa.n_tok = n;
        fa.n_used = n_used;
        fa.n_embd = n_embd;
        fa.n_ff = n_ff;

        const bool exact_vs_ref = is_iq_exact_type(fc.gu_type) && is_iq_exact_type(fc.d_type);

        // 1) NT=256 auto-grouping vs reference
        p::poly_moe_fused_set_nt512(0);
        p::poly_moe_fused_set_force_group(-1);
        ck(cudaMemsetAsync(d_out_got, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "zero");
        if (!p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st)) {
            std::fprintf(stderr, "poly_moe_fused_run returned false for %s\n", fc.name);
            ++g_failures;
        }
        const auto got256 = download(d_out_got, static_cast<size_t>(rr) * n_embd);
        check_compare(std::string(fc.name) + " " + std::to_string(n_embd) + "x" + std::to_string(n_ff) +
                      " n=" + std::to_string(n) + " NT=256 vs ref",
                      ref, got256, exact_vs_ref);

        // 2) Ungrouped vs grouped bit-exactness check
        if (n > 1) {
            p::poly_moe_fused_set_force_group(0);
            ck(cudaMemsetAsync(d_out_got, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "zero");
            p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
            const auto got_ungrp = download(d_out_got, static_cast<size_t>(rr) * n_embd);
            check_compare(std::string(fc.name) + " n=" + std::to_string(n) + " grp vs ungrp (0-ULP)",
                          got_ungrp, got256, true);
        }

#if !defined(__HIPCC__)
        // 3) NT=512 vs NT=256 strict 0-ULP bit-exactness
        p::poly_moe_fused_set_nt512(1);
        p::poly_moe_fused_set_force_group(-1);
        ck(cudaMemsetAsync(d_out_got, 0, static_cast<size_t>(rr) * n_embd * sizeof(float), st), "zero");
        p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st);
        const auto got512 = download(d_out_got, static_cast<size_t>(rr) * n_embd);
        check_compare(std::string(fc.name) + " n=" + std::to_string(n) + " NT=512 vs NT=256 (0-ULP)",
                      got256, got512, true);
#endif
        cudaFree(d_ids);
    }

    p::poly_moe_fused_set_nt512(-1);
    p::poly_moe_fused_set_force_group(-1);
    cudaFree(const_cast<void**>(d_table));
    for (void* b : d_blobs) cudaFree(b);
    if (d_gs) cudaFree(d_gs);
    if (d_us) cudaFree(d_us);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_hq_ref);
    cudaFree(d_hq_got);
    cudaFree(d_grp);
    cudaFree(d_g);
    cudaFree(d_out_ref);
    cudaFree(d_out_got);
}

void run_bench(const FormatCase& fc, int n_tok, std::mt19937& rng, cudaStream_t st) {
    const int n_embd = 2048, n_ff = 512, n_used = 8, n_expert = 16;
    const int rr = n_tok * n_used;
    const size_t gu_bytes = k::native_mmvq_weight_bytes(fc.gu_type, n_embd, n_ff);
    const size_t gu2 = 2 * gu_bytes;
    const size_t d_bytes = k::native_mmvq_weight_bytes(fc.d_type, n_ff, n_embd);
    std::vector<void*> d_blobs(n_expert);
    for (int e = 0; e < n_expert; ++e) {
        auto wg = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
        auto wu = make_random_weights(fc.gu_type, n_embd, n_ff, rng);
        auto wd = make_random_weights(fc.d_type, n_ff, n_embd, rng);
        std::vector<uint8_t> blob(gu2 + d_bytes);
        std::memcpy(blob.data(), wg.data(), gu_bytes);
        std::memcpy(blob.data() + gu_bytes, wu.data(), gu_bytes);
        std::memcpy(blob.data() + gu2, wd.data(), d_bytes);
        d_blobs[static_cast<size_t>(e)] = upload(blob);
    }
    const void* const* d_table = reinterpret_cast<const void* const*>(upload(d_blobs));
    std::vector<int32_t> h_ids(static_cast<size_t>(rr));
    for (int i = 0; i < rr; ++i) h_ids[static_cast<size_t>(i)] = i % n_expert;
    int32_t* d_ids = upload(h_ids);

    std::vector<float> h_x(static_cast<size_t>(n_tok) * n_embd, 0.25f);
    float* d_x = upload(h_x);
    const size_t xq_row = k::native_q8_1_bytes(n_embd);
    const size_t hq_row = k::native_q8_1_bytes(n_ff);
    void *d_xq = nullptr, *d_hq = nullptr, *d_grp = nullptr;
    float *d_g = nullptr, *d_out = nullptr;
    ck(cudaMalloc(&d_xq, static_cast<size_t>(n_tok) * xq_row), "xq");
    ck(cudaMalloc(&d_hq, static_cast<size_t>(rr) * hq_row), "hq");
    ck(cudaMalloc(&d_grp, std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes)), "grp");
    ck(cudaMalloc(&d_g, static_cast<size_t>(rr) * 2 * n_ff * sizeof(float)), "g");
    ck(cudaMalloc(&d_out, static_cast<size_t>(rr) * n_embd * sizeof(float)), "out");
    k::native_quantize_q8_1(d_x, d_xq, n_embd, n_tok, st);

    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "ev0");
    ck(cudaEventCreate(&t1), "ev1");
    const int warmup = 20, iters = 100;
    const float inf = std::numeric_limits<float>::infinity();

    auto time_fn = [&](auto&& fn) {
        for (int i = 0; i < warmup; ++i) fn();
        ck(cudaEventRecord(t0, st), "rec0");
        for (int i = 0; i < iters; ++i) fn();
        ck(cudaEventRecord(t1, st), "rec1");
        ck(cudaEventSynchronize(t1), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
        return (ms * 1000.0f) / static_cast<float>(iters);
    };

    const float us_ref = time_fn([&] {
        void* grp = (n_tok > 1 && rr <= 64) ? d_grp : nullptr;
        if (grp) k::native_mmvq_ids_group(d_ids, rr, grp, st);
        k::MmvqIds gu{d_table, d_ids, 0, d_xq, xq_row, n_used, d_g, static_cast<size_t>(2 * n_ff),
                      true, grp, grp != nullptr};
        k::native_mmvq_ids(fc.gu_type, gu, rr, n_embd, 2 * n_ff, st);
        p::ExpertScales es{nullptr, nullptr, d_ids};
        p::swiglu_clamp_q8_rows(d_g, d_hq, n_ff, rr, inf, st, &es);
        k::MmvqIds dn{d_table, d_ids, gu2, d_hq, hq_row, 1, d_out, static_cast<size_t>(n_embd),
                      true, grp, grp != nullptr};
        k::native_mmvq_ids(fc.d_type, dn, rr, n_ff, n_embd, st);
    });

    p::PolyMoeFusedArgs fa;
    fa.table = d_table; fa.ids = d_ids; fa.up_off = gu_bytes; fa.down_off = gu2;
    fa.xq = d_xq; fa.hq = d_hq; fa.out = d_out; fa.grp_buf = d_grp;
    fa.grp_bytes = std::max(k::kMmvqIdsGroupBytes, p::kPolyMoeGroupBytes);
    fa.clamp_limit = inf; fa.n_tok = n_tok; fa.n_used = n_used; fa.n_embd = n_embd; fa.n_ff = n_ff;

    p::poly_moe_fused_set_nt512(0);
    const float us_256 = time_fn([&] { p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st); });
    p::poly_moe_fused_set_nt512(1);
    const float us_512 = time_fn([&] { p::poly_moe_fused_run(fc.gu_type, fc.d_type, fa, st); });
    p::poly_moe_fused_set_nt512(-1);

    std::printf("BENCH %-18s n=%d  ref=%6.1f us  fused256=%6.1f us (%.2fx)  fused512=%6.1f us (%.2fx)\n",
                fc.name, n_tok, us_ref, us_256, us_ref / us_256, us_512, us_ref / us_512);

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(const_cast<void**>(d_table));
    for (void* b : d_blobs) cudaFree(b);
    cudaFree(d_ids); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_hq); cudaFree(d_grp); cudaFree(d_g); cudaFree(d_out);
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("poly_moe_grouped_test: no GPU (skip)\n");
        return 77;
    }
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(0x5011u);
    const float inf = std::numeric_limits<float>::infinity();

    const FormatCase kCases[] = {
        {16, 16, "IQ2_XXS"},
        {17, 17, "IQ2_XS"},
        {22, 22, "IQ2_S"},
        {18, 18, "IQ3_XXS"},
        {21, 21, "IQ3_S"},
        {19, 19, "IQ1_S"},
        {29, 29, "IQ1_M"},
        {23, 23, "IQ4_XS"},
        {10, 10, "Q2_K"},
        {11, 11, "Q3_K"},
        {12, 12, "Q4_K"},
        {13, 13, "Q5_K"},
        {14, 14, "Q6_K"},
        {8,  8,  "Q8_0"},
        {17, 11, "IQ2_XS+Q3_K"},
        {12, 14, "Q4_K+Q6_K"},
    };

    for (const FormatCase& fc : kCases) {
        run_case(fc, 2048, 512, 10, 8, {1, 2, 4, 8}, inf, false, rng, st);
    }
    // Finite clamp + per-expert gate/up scales check on IQ2_XS and Q4_K.
    run_case({17, 17, "IQ2_XS(clamp+sc)"}, 512, 256, 6, 4, {1, 4}, 7.0f, true, rng, st);
    run_case({12, 12, "Q4_K(clamp+sc)"},   512, 256, 6, 4, {1, 4}, 7.0f, true, rng, st);
    // Wide batch grouping check: rr=96 (NTH=128) and rr=144 (NTH=256).
    run_case({17, 17, "IQ2_XS(grp256)"},   512, 256, 16, 8, {12, 18}, inf, false, rng, st);
    // Small Q8_0 shape hitting use_sub16 (n_items == 16) in poly_down_lds_kernel.
    run_case({8,  8,  "Q8_0(sub16)"},      256, 128, 12, 2, {1, 2, 4, 8}, inf, false, rng, st);
    // High-concurrency dedup test (rr = 128 and 256 -> poly_moe_group_kernel<256> and kLdsNt=8).
    run_case({12, 14, "Q4_K+Q6_K(hi-conc)"}, 2048, 512, 16, 8, {16, 32}, inf, false, rng, st);
    run_case({13, 13, "Q5_K(hi-conc)"},      2048, 512, 16, 8, {16, 32}, inf, false, rng, st);

    if (bench) {
        const FormatCase kBench[] = {
            {17, 17, "IQ2_XS"},
            {17, 11, "IQ2_XS+Q3_K"},
            {23, 23, "IQ4_XS"},
            {12, 12, "Q4_K"},
            {13, 13, "Q5_K"},
            {14, 14, "Q6_K"},
            {12, 14, "Q4_K+Q6_K"},
            {8,  8,  "Q8_0"},
        };
        for (const FormatCase& fc : kBench) {
            run_bench(fc, 1, rng, st);
            run_bench(fc, 4, rng, st);
            run_bench(fc, 8, rng, st);
            run_bench(fc, 16, rng, st);
        }
    }

    ck(cudaStreamDestroy(st), "destroy");
    std::printf("poly_moe_grouped_test: %s (%d failures)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
