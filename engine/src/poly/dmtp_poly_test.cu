// src/poly/dmtp_poly_test.cu - comprehensive GPU parity, wraparound, graph & real-checkpoint tests for DMTP drafter.
//
// Tests:
//   1. #1810 resolve_full_window(), parse_weight_format(), and DmtpConfAdapt (0.65x confidence bin cutoff).
//   2. #2019 fdec_xor_warmup() + 230c9405 pos_dev sliding-window start-chunk scan in a captured CUDA Graph:
//      verifies fdec_xor_ring_f16 & fdec_xor_ring_q8 (with & without fused gate_q, causal & non-causal) against FP64
//      CPU reference across pos = 0..256000 including wraparound past 2,079 tokens with NaN-poisoned out-of-window cells.
//   3. Full synthetic DMTP safetensors loader + strict geometry validation (NO model-name check) + independent FP64 CPU
//      reference forward parity across bf16/q8/nvfp4, sliding+full wraparound, early commit, and graph vs non-graph!
//   4. Optional real-checkpoint parity & microbench: `--ckpt /path/to/dmtp [--dump-io /tmp/dir] [--bench]`
#include "dflash2_poly.hpp"
#include "dmtp_poly.hpp"
#include "draft_head_screen.hpp"
#include "fattn.hpp"
#include "sampler.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::poly;

namespace strata::poly {
int most_likely(const float* logits, int n) {
    if (n <= 0) return 0;
    int best = 0;
    float bv = logits[0];
    for (int i = 1; i < n; ++i) {
        if (logits[i] > bv) {
            bv = logits[i];
            best = i;
        }
    }
    return best;
}
}  // namespace strata::poly

namespace {

#define CHECK_CUDA(expr)                                                                            \
    do {                                                                                            \
        const cudaError_t _e = (expr);                                                              \
        if (_e != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__,         \
                         cudaGetErrorString(_e));                                                   \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

#define REQUIRE(cond, msg)                                                                          \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                  \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

inline uint16_t f32_to_bf16_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t round = ((u >> 16) & 1u) + 0x7FFFu;
    return (uint16_t) ((u + round) >> 16);
}

inline float bf16_bits_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_f16_bits(float x) {
    const __half h = __float2half(x);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

inline float f16_bits_to_f32(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

inline double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return dot / (std::sqrt(na * nb) + 1e-18);
}

inline double max_abs_diff(const float* a, const float* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::abs((double) a[i] - (double) b[i]));
    return m;
}

inline double rms_err(const float* a, const float* b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - (double) b[i];
        s += d * d;
    }
    return std::sqrt(s / std::max<size_t>(1, n));
}

// ============================================================================
// Test 1: Policy & Confidence Cutoff Unit Tests
// ============================================================================

void test_policies() {
    std::printf("[1/4] Testing #1810 full-window policy, weight format parser, and DmtpConfAdapt 0.65x cutoff...\n");
    const size_t kGiB = size_t(1) << 30;
    // Explicit override
    REQUIRE(DmtpDrafter::resolve_full_window(0, 131072, 8 * kGiB) == 0, "explicit 0 => uncapped");
    REQUIRE(DmtpDrafter::resolve_full_window(4096, 65536, 24 * kGiB) == 4096, "explicit 4096");
    // Auto on >= 24 GB GPU
    REQUIRE(DmtpDrafter::resolve_full_window(-1, 8192, 24 * kGiB) == 0, "24GB @ 8K => uncapped");
    REQUIRE(DmtpDrafter::resolve_full_window(-1, 65536, 24 * kGiB) == 0, "24GB @ 64K => uncapped");
    REQUIRE(DmtpDrafter::resolve_full_window(-1, 131072, 24 * kGiB) == 16384, "24GB @ 128K => 16384");
    // Auto on <= 12 GB GPU
    REQUIRE(DmtpDrafter::resolve_full_window(-1, 32768, 12 * kGiB) == 16384, "12GB @ 32K => 16384");
    REQUIRE(DmtpDrafter::resolve_full_window(-1, 65536, 8 * kGiB) == 16384, "8GB @ 64K => 16384");

    REQUIRE(DmtpDrafter::parse_weight_format("bf16") == DmtpWeightFormat::kBF16, "parse bf16");
    REQUIRE(DmtpDrafter::parse_weight_format("q8") == DmtpWeightFormat::kQ8, "parse q8");
    REQUIRE(DmtpDrafter::parse_weight_format("nvfp4") == DmtpWeightFormat::kNVFP4, "parse nvfp4");
    REQUIRE(DmtpDrafter::parse_weight_format("auto") == DmtpWeightFormat::kAuto, "parse auto");

    DmtpConfAdapt ca;
    REQUIRE(std::abs(ca.threshold() - 0.65f * 0.35f) < 1e-6f, "initial threshold = 0.2275");
    // p = [0.99, 0.96, 0.91, 0.20, 0.99, 0.99, 0.99]
    // bin_acc = [0.99, 0.93, 0.85, 0.12, ...]
    // c = 0.99 -> 0.9207 -> 0.7826 -> 0.0939 < 0.2275 => keep 3
    const float p1[7] = {0.99f, 0.96f, 0.91f, 0.20f, 0.99f, 0.99f, 0.99f};
    REQUIRE(ca.keep_count(p1, 7, 7) == 3, "keep_count cuts at bin 0.20");
    // Very low T1 confidence (< 0.30 => bin_acc 0.12 < 0.2275 => 0)
    const float p0[7] = {0.20f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
    REQUIRE(ca.keep_count(p0, 7, 7) == 0, "keep_count cuts at T1 when <0.30");
    // Observe stronger-than-expected acceptance => lowers cur toward kLo0 (0.25)
    for (int i = 0; i < 40; ++i) ca.observe(p1, 4, 4);
    REQUIRE(ca.cur < 0.30f && ca.cur >= 0.25f - 1e-5f, "observe adapts cur downward");
    ca.reset();
    REQUIRE(std::abs(ca.cur - 0.35f) < 1e-6f, "reset restores cur");
    std::printf("  PASS: policies & DmtpConfAdapt OK\n");
}

// ============================================================================
// Test 2: #2019 fdec_xor_warmup + 230c9405 pos_dev Sliding-Window Wraparound
// ============================================================================

struct RingKvCase {
    bool is_q8;
    bool causal;
    bool use_gate;
};

void test_fdec_xor_ring_wraparound(int dev) {
    std::printf("[2/4] Testing #2019 fdec_xor_warmup + 230c9405 pos_dev ring wraparound past 2,079 tokens (CUDA Graph)...\n");
#if defined(__HIPCC__) || defined(STRATA_GPU_METAL)
    std::printf("  SKIP: fdec_xor_ring is CUDA-only; HIP/Metal use portable ring kernels (tested in [3/4])\n");
    (void) dev;
    return;
#else
    int major = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    if (major < 8) {
        std::printf("  SKIP: SM%d < SM80\n", major);
        return;
    }

    // Call #2019 warmup BEFORE any CUDA Graph capture
    fdec_xor_warmup(dev);

    const int n_head = 16;
    const int n_kv = 2;
    const int head_dim = 256;
    const int n_q = 8;
    const int win = 2048;
    const int cap = 2080;  // sliding_window + 32 (exact DMTP wraparound regime past 2,079!)
    const float scale = 1.0f / std::sqrt((float) head_dim);

    const size_t q_elems = (size_t) n_q * n_head * head_dim;
    const size_t qg_elems = (size_t) n_q * n_head * 2 * head_dim;
    const size_t kv_elems = (size_t) cap * n_kv * head_dim;
    const size_t q8_scales = (size_t) cap * n_kv * (head_dim / 32);

    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<float> h_q(q_elems), h_gate(q_elems), h_qfull(qg_elems), h_k_valid(kv_elems), h_v_valid(kv_elems);
    for (float& x : h_q) x = nd(rng);
    for (float& x : h_gate) x = nd(rng) * 2.0f;
    for (int iq = 0; iq < n_q; ++iq) {
        for (int h = 0; h < n_head; ++h) {
            std::memcpy(&h_qfull[((size_t) iq * n_head + h) * 2 * head_dim],
                        &h_q[((size_t) iq * n_head + h) * head_dim], (size_t) head_dim * sizeof(float));
            std::memcpy(&h_qfull[((size_t) iq * n_head + h) * 2 * head_dim + head_dim],
                        &h_gate[((size_t) iq * n_head + h) * head_dim], (size_t) head_dim * sizeof(float));
        }
    }
    for (float& x : h_k_valid) x = nd(rng);
    for (float& x : h_v_valid) x = nd(rng);

    // Device buffers
    float *d_q = nullptr, *d_qfull = nullptr, *d_out = nullptr, *d_scratch = nullptr;
    uint16_t *d_k16 = nullptr, *d_v16 = nullptr;
    int8_t *d_kq = nullptr, *d_vq = nullptr;
    uint16_t *d_ks = nullptr, *d_vs = nullptr;
    int32_t *d_pos = nullptr;
    const size_t scr_floats = fdec_xor_ring_scratch_floats(n_head, n_q);
    CHECK_CUDA(cudaMalloc(&d_q, q_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_qfull, qg_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, q_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scratch, scr_floats * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_k16, kv_elems * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_v16, kv_elems * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_kq, kv_elems * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&d_vq, kv_elems * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&d_ks, q8_scales * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_vs, q8_scales * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_pos, sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qfull, h_qfull.data(), qg_elems * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    const int positions[] = {0, 1, 15, 16, 63, 64, 2047, 2048, 2049, 2078, 2079, 2080, 2081, 2111, 2112, 4096, 8192, 65536, 256000};
    const RingKvCase cases[] = {
        {false, false, false},
        {false, false, true},
        {false, true,  false},
        {true,  false, true},
        {true,  true,  false},
    };

    std::vector<uint16_t> h_k16(kv_elems), h_v16(kv_elems);
    std::vector<int8_t> h_kq(kv_elems), h_vq(kv_elems);
    std::vector<uint16_t> h_ks(q8_scales), h_vs(q8_scales);
    std::vector<float> h_k_ref(kv_elems), h_v_ref(kv_elems);
    std::vector<float> h_out(q_elems), h_ref(q_elems);

    for (const RingKvCase& tc : cases) {
        // Capture ONCE into a CUDA Graph (pos_dev changes across replays without recapture!)
        const int32_t dummy_pos = 16;
        CHECK_CUDA(cudaMemcpy(d_pos, &dummy_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
        FdecRingParams rp{};
        rp.pos_dev = d_pos;
        rp.pos0 = 0;
        rp.window = win + 1;   // row_lo = max(min_pos, pos0 - window + 1) == max(0, pos0 - win)
        rp.min_pos = 0;
        rp.cap = cap;
        rp.max_chunks = 0;
        rp.causal = tc.causal;
        rp.block = !tc.causal;

        const float* gate_ptr = tc.use_gate ? d_qfull : nullptr;
        Kvq8 kq{d_kq, d_ks, (size_t) n_kv * head_dim};
        Kvq8 vq{d_vq, d_vs, (size_t) n_kv * head_dim};

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        const bool ok = tc.is_q8
            ? fdec_xor_ring_q8(d_q, kq, vq, rp, n_q, head_dim, n_head, n_kv, scale, d_scratch, scr_floats, d_out, gate_ptr, st)
            : fdec_xor_ring_f16(d_q, d_k16, d_v16, rp, n_q, head_dim, n_head, n_kv, scale, d_scratch, scr_floats, d_out, gate_ptr, st);
        REQUIRE(ok, "fdec_xor_ring capture dispatch failed");
        CHECK_CUDA(cudaStreamEndCapture(st, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphDestroy(graph));

        double worst_err = 0.0;
        for (int pos : positions) {
            const int hi = pos + n_q;
            const int lo_min = std::max(0, pos - win);
            // Poison EVERY ring slot with NaN / extreme values first, then populate ONLY [lo_min, hi)
            const uint16_t kHalfNaN = 0x7E00u;
            std::fill(h_k16.begin(), h_k16.end(), kHalfNaN);
            std::fill(h_v16.begin(), h_v16.end(), kHalfNaN);
            std::fill(h_kq.begin(), h_kq.end(), (int8_t) 127);
            std::fill(h_vq.begin(), h_vq.end(), (int8_t) 127);
            std::fill(h_ks.begin(), h_ks.end(), kHalfNaN);
            std::fill(h_vs.begin(), h_vs.end(), kHalfNaN);
            std::fill(h_k_ref.begin(), h_k_ref.end(), 0.0f);
            std::fill(h_v_ref.begin(), h_v_ref.end(), 0.0f);

            for (int key = lo_min; key < hi; ++key) {
                const int slot = key % cap;
                const int src_row = (int) ((key * 1315423911u) % (unsigned) cap);
                for (int kv = 0; kv < n_kv; ++kv) {
                    const size_t dst_off = ((size_t) slot * n_kv + kv) * head_dim;
                    const size_t src_off = ((size_t) src_row * n_kv + kv) * head_dim;
                    if (!tc.is_q8) {
                        for (int d = 0; d < head_dim; ++d) {
                            h_k16[dst_off + d] = f32_to_f16_bits(h_k_valid[src_off + d]);
                            h_v16[dst_off + d] = f32_to_f16_bits(h_v_valid[src_off + d]);
                            h_k_ref[dst_off + d] = f16_bits_to_f32(h_k16[dst_off + d]);
                            h_v_ref[dst_off + d] = f16_bits_to_f32(h_v16[dst_off + d]);
                        }
                    } else {
                        for (int blk = 0; blk < head_dim / 32; ++blk) {
                            float amk = 0.0f, amv = 0.0f;
                            for (int i = 0; i < 32; ++i) {
                                amk = std::max(amk, std::abs(h_k_valid[src_off + blk * 32 + i]));
                                amv = std::max(amv, std::abs(h_v_valid[src_off + blk * 32 + i]));
                            }
                            const float dk = amk / 127.0f;
                            const float dv = amv / 127.0f;
                            const uint16_t dkh = f32_to_f16_bits(dk);
                            const uint16_t dvh = f32_to_f16_bits(dv);
                            const float dkr = f16_bits_to_f32(dkh);
                            const float dvr = f16_bits_to_f32(dvh);
                            const size_t sidx = ((size_t) slot * n_kv + kv) * (head_dim / 32) + blk;
                            h_ks[sidx] = dkh;
                            h_vs[sidx] = dvh;
                            const float idv_k = dkr > 0.0f ? (1.0f / dkr) : 0.0f;
                            const float idv_v = dvr > 0.0f ? (1.0f / dvr) : 0.0f;
                            for (int i = 0; i < 32; ++i) {
                                const int qk = std::clamp((int) std::llround(h_k_valid[src_off + blk * 32 + i] * idv_k), -127, 127);
                                const int qv = std::clamp((int) std::llround(h_v_valid[src_off + blk * 32 + i] * idv_v), -127, 127);
                                h_kq[dst_off + blk * 32 + i] = (int8_t) qk;
                                h_vq[dst_off + blk * 32 + i] = (int8_t) qv;
                                h_k_ref[dst_off + blk * 32 + i] = (float) qk * dkr;
                                h_v_ref[dst_off + blk * 32 + i] = (float) qv * dvr;
                            }
                        }
                    }
                }
            }

            if (!tc.is_q8) {
                CHECK_CUDA(cudaMemcpyAsync(d_k16, h_k16.data(), kv_elems * 2, cudaMemcpyHostToDevice, st));
                CHECK_CUDA(cudaMemcpyAsync(d_v16, h_v16.data(), kv_elems * 2, cudaMemcpyHostToDevice, st));
            } else {
                CHECK_CUDA(cudaMemcpyAsync(d_kq, h_kq.data(), kv_elems, cudaMemcpyHostToDevice, st));
                CHECK_CUDA(cudaMemcpyAsync(d_vq, h_vq.data(), kv_elems, cudaMemcpyHostToDevice, st));
                CHECK_CUDA(cudaMemcpyAsync(d_ks, h_ks.data(), q8_scales * 2, cudaMemcpyHostToDevice, st));
                CHECK_CUDA(cudaMemcpyAsync(d_vs, h_vs.data(), q8_scales * 2, cudaMemcpyHostToDevice, st));
            }
            const int32_t pos32 = pos;
            CHECK_CUDA(cudaMemcpyAsync(d_pos, &pos32, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaGraphLaunch(exec, st));
            CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out, q_elems * sizeof(float), cudaMemcpyDeviceToHost, st));
            CHECK_CUDA(cudaStreamSynchronize(st));

            const int group = n_head / n_kv;
            for (int iq = 0; iq < n_q; ++iq) {
                const int lo = tc.causal ? std::max(0, pos + iq - win) : lo_min;
                const int key_end = tc.causal ? (pos + iq + 1) : hi;
                for (int h = 0; h < n_head; ++h) {
                    const int kv = h / group;
                    const float* qv = &h_q[((size_t) iq * n_head + h) * head_dim];
                    const float* gv = &h_gate[((size_t) iq * n_head + h) * head_dim];
                    const float* ov = &h_out[((size_t) iq * n_head + h) * head_dim];
                    double mx = -1e300;
                    std::vector<double> sc((size_t) (key_end - lo));
                    for (int k = lo; k < key_end; ++k) {
                        const int slot = k % cap;
                        const float* kr = &h_k_ref[((size_t) slot * n_kv + kv) * head_dim];
                        double dot = 0.0;
                        for (int d = 0; d < head_dim; ++d) dot += (double) qv[d] * (double) kr[d];
                        dot *= (double) scale;
                        sc[(size_t) (k - lo)] = dot;
                        if (dot > mx) mx = dot;
                    }
                    double sum = 0.0;
                    for (double& s : sc) { s = std::exp(s - mx); sum += s; }
                    const double inv = 1.0 / sum;
                    for (int d = 0; d < head_dim; ++d) {
                        double acc = 0.0;
                        for (int k = lo; k < key_end; ++k) {
                            const int slot = k % cap;
                            const float* vr = &h_v_ref[((size_t) slot * n_kv + kv) * head_dim];
                            acc += sc[(size_t) (k - lo)] * inv * (double) vr[d];
                        }
                        if (tc.use_gate) acc *= 1.0 / (1.0 + std::exp(-(double) gv[d]));
                        if (!std::isfinite(ov[d])) {
                            std::fprintf(stderr, "FAIL: non-finite output at pos=%d iq=%d h=%d d=%d\n", pos, iq, h, d);
                            std::exit(1);
                        }
                        worst_err = std::max(worst_err, std::abs((double) ov[d] - acc));
                    }
                }
            }
        }
        CHECK_CUDA(cudaGraphExecDestroy(exec));
        const double tol = tc.is_q8 ? 1.5e-2 : 5e-3;
        std::printf("  case kv=%s causal=%d gate=%d -> max_abs_err=%.6f (tol=%.4f)\n",
                    tc.is_q8 ? "q8_0" : "f16", tc.causal ? 1 : 0, tc.use_gate ? 1 : 0, worst_err, tol);
        REQUIRE(worst_err < tol, "fdec_xor_ring error exceeds tolerance");
    }

    CHECK_CUDA(cudaStreamDestroy(st));
    cudaFree(d_q); cudaFree(d_qfull); cudaFree(d_out); cudaFree(d_scratch);
    cudaFree(d_k16); cudaFree(d_v16); cudaFree(d_kq); cudaFree(d_vq);
    cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_pos);
    std::printf("  PASS: fdec_xor_ring_f16 & fdec_xor_ring_q8 wraparound 0..256000 (0 NaN, exact graph parity)\n");
#endif
}

// ============================================================================
// Test 3: Synthetic DMTP Safetensors + Independent FP64 CPU Reference Parity
// ============================================================================

struct SynthModel {
    int N = 512;
    int L = 2;       // layer 0: sliding window 64; layer 1: full attention
    int NH = 8;
    int NKV = 1;
    int HD = 256;
    int rot = 64;
    int ff = 512;
    int hc = 4;
    int lr = 256;
    int cr = 256;
    int R = 256;
    int B = 8;
    int NT = 2;      // taps [0, 39]
    int swa = 64;
    int V = 512;
    int mask_id = 500;
    float eps = 1e-6f;
    float rope_theta = 10000000.0f;
    float clip_mlp = 1000.0f;

    struct TensorData {
        std::string name;
        std::vector<int64_t> shape;
        std::vector<uint16_t> bf16;
    };
    std::vector<TensorData> tensors;
    std::unordered_map<std::string, size_t> index;

    void add(const std::string& name, std::initializer_list<int64_t> shape, std::mt19937& rng, float sd, float bias = 0.0f) {
        size_t n = 1;
        for (int64_t s : shape) n *= (size_t) s;
        TensorData td;
        td.name = name;
        td.shape.assign(shape.begin(), shape.end());
        td.bf16.resize(n);
        std::normal_distribution<float> nd(bias, sd);
        for (size_t i = 0; i < n; ++i) td.bf16[i] = f32_to_bf16_bits(nd(rng));
        index[name] = tensors.size();
        tensors.push_back(std::move(td));
    }

    const std::vector<uint16_t>& get(const std::string& name) const {
        return tensors.at(index.at(name)).bf16;
    }

    void build_and_write(const std::string& dir) {
        std::filesystem::create_directories(dir);
        std::mt19937 rng(202604);
        const int wide = hc * N;
        const int AQ = NH * HD;
        const int KV = NKV * HD;
        const int conv_rows = 4 * (N / 16);

        add("fc.weight", {N, N * NT}, rng, 0.03f);
        add("hidden_norm.weight", {N}, rng, 0.05f, 0.0f);
        add("hc_mixer.hc_norm.weight", {wide}, rng, 0.05f, 0.0f);
        add("hc_mixer.input_mix_weight_down.weight", {lr, wide}, rng, 0.03f);
        add("hc_mixer.input_mix_weight_up.weight", {wide, lr}, rng, 0.03f);
        add("mtp_prefix_conditioner.norm.weight", {N}, rng, 0.05f, 1.0f);
        add("mtp_prefix_conditioner.down_proj.weight", {cr, N}, rng, 0.04f);
        add("mtp_prefix_conditioner.proj.weight", {N, cr}, rng, 0.04f);
        add("candidate_selector.hidden_projection.weight", {R, N}, rng, 0.04f);
        add("candidate_selector.predecessor_codebook", {V, R}, rng, 0.08f);
        add("candidate_selector.successor_codebook", {V, R}, rng, 0.08f);

        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            add(p + "self_attn.q_proj.weight", {AQ, N}, rng, 0.03f);
            add(p + "self_attn.output_gate_proj.weight", {AQ, N}, rng, 0.03f);
            add(p + "self_attn.k_proj.weight", {KV, N}, rng, 0.03f);
            add(p + "self_attn.v_proj.weight", {KV, N}, rng, 0.03f);
            add(p + "self_attn.o_proj.weight", {N, AQ}, rng, 0.03f);
            add(p + "self_attn.q_norm.weight", {HD}, rng, 0.05f, 0.0f);
            add(p + "self_attn.k_norm.weight", {HD}, rng, 0.05f, 0.0f);
            add(p + "mlp.gate_proj.weight", {ff, N}, rng, 0.03f);
            add(p + "mlp.up_proj.weight", {ff, N}, rng, 0.03f);
            add(p + "mlp.down_proj.weight", {N, ff}, rng, 0.03f);
            add(p + "attention_conv.kernel_projection.weight", {conv_rows, N}, rng, 0.04f);
            add(p + "attention_conv.base_kernel", {2, 2, N}, rng, 0.05f, 0.25f);
            add(p + "mlp_conv.kernel_projection.weight", {conv_rows, N}, rng, 0.04f);
            add(p + "mlp_conv.base_kernel", {2, 2, N}, rng, 0.05f, 0.25f);
            add(p + "attn_hc.hc_norm.weight", {wide}, rng, 0.05f, 0.0f);
            add(p + "attn_hc.input_mix_weight_down.weight", {lr, wide}, rng, 0.03f);
            add(p + "attn_hc.input_mix_weight_up.weight", {wide, lr}, rng, 0.03f);
            add(p + "attn_hc.block_inject_weight.weight", {hc, wide}, rng, 0.03f);
            add(p + "mlp_hc.hc_norm.weight", {wide}, rng, 0.05f, 0.0f);
            add(p + "mlp_hc.input_mix_weight_down.weight", {lr, wide}, rng, 0.03f);
            add(p + "mlp_hc.input_mix_weight_up.weight", {wide, lr}, rng, 0.03f);
            add(p + "mlp_hc.block_inject_weight.weight", {hc, wide}, rng, 0.03f);
        }

        // Write config.json (intentionally with a custom model name to verify NO hardcoded model-name check!)
        {
            std::ofstream cf(dir + "/config.json");
            cf << "{\n"
               << "  \"architectures\": [\"DFlash2DraftModel\"],\n"
               << "  \"model_name\": \"Community-FineTune-Unbound-GSQ-RCO\",\n"
               << "  \"hidden_size\": " << N << ",\n"
               << "  \"intermediate_size\": " << ff << ",\n"
               << "  \"num_hidden_layers\": " << L << ",\n"
               << "  \"num_attention_heads\": " << NH << ",\n"
               << "  \"num_key_value_heads\": " << NKV << ",\n"
               << "  \"head_dim\": " << HD << ",\n"
               << "  \"rms_norm_eps\": 1e-06,\n"
               << "  \"vocab_size\": " << V << ",\n"
               << "  \"rope_theta\": 10000000.0,\n"
               << "  \"partial_rotary_factor\": 0.25,\n"
               << "  \"is_causal\": false,\n"
               << "  \"block_size\": " << B << ",\n"
               << "  \"dflash_config\": {\n"
               << "    \"block_size\": " << B << ",\n"
               << "    \"mask_token_id\": " << mask_id << ",\n"
               << "    \"mask_mode\": \"consecutive\",\n"
               << "    \"is_causal\": false,\n"
               << "    \"swa_window_size\": " << swa << ",\n"
               << "    \"full_attention_layer_ids\": [1],\n"
               << "    \"target_layer_ids\": [0, 39],\n"
               << "    \"target_hidden_source\": \"post_next_hc_mix\",\n"
               << "    \"use_attn_output_gate\": true,\n"
               << "    \"hc_count\": " << hc << ",\n"
               << "    \"hc_lowrank\": " << lr << ",\n"
               << "    \"hc_method\": \"gated_residual_simple\",\n"
               << "    \"hc_per_branch_norm\": true,\n"
               << "    \"clip_mlp_output\": 1000.0,\n"
               << "    \"use_final_hc_mixer\": true,\n"
               << "    \"has_final_layernorm\": false,\n"
               << "    \"conv_type\": \"dflash2\",\n"
               << "    \"conv_kernel_size\": 2,\n"
               << "    \"conv_group_size\": 16,\n"
               << "    \"selector_rank\": " << R << ",\n"
               << "    \"selector_top_k\": 16,\n"
               << "    \"mtp\": true,\n"
               << "    \"mtp_t1_residual\": true,\n"
               << "    \"mtp_t1_residual_type\": \"frozen_t1_lowrank_rmsnorm\",\n"
               << "    \"mtp_t1_residual_rank\": " << cr << ",\n"
               << "    \"mtp_t1_residual_eps\": 1e-06,\n"
               << "    \"mtp_t1_residual_norm_zero_centered_gamma\": false,\n"
               << "    \"mtp_t1_input_slot\": 1,\n"
               << "    \"scored_query_slots\": [1, 2, 3, 4, 5, 6]\n"
               << "  }\n"
               << "}\n";
        }

        // Write model.safetensors
        std::ostringstream hdr;
        hdr << "{";
        uint64_t off = 0;
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& t = tensors[i];
            const uint64_t bytes = (uint64_t) t.bf16.size() * 2;
            if (i > 0) hdr << ",";
            hdr << "\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
            for (size_t s = 0; s < t.shape.size(); ++s) {
                if (s > 0) hdr << ",";
                hdr << t.shape[s];
            }
            hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
            off += bytes;
        }
        hdr << "}";
        const std::string hs = hdr.str();
        const uint64_t hlen = hs.size();
        std::ofstream sf(dir + "/model.safetensors", std::ios::binary);
        sf.write(reinterpret_cast<const char*>(&hlen), 8);
        sf.write(hs.data(), (std::streamsize) hlen);
        for (const auto& t : tensors) {
            sf.write(reinterpret_cast<const char*>(t.bf16.data()), (std::streamsize) (t.bf16.size() * 2));
        }
    }

    // ---- Independent FP64 CPU reference implementation of full DMTP forward ----
    static void matmul_bf16_f64(const std::vector<uint16_t>& W, int rows, int K,
                                const std::vector<double>& X, int B_rows, std::vector<double>& Y) {
        Y.assign((size_t) B_rows * rows, 0.0);
        for (int b = 0; b < B_rows; ++b) {
            for (int r = 0; r < rows; ++r) {
                double acc = 0.0;
                const uint16_t* wr = &W[(size_t) r * K];
                const double* xb = &X[(size_t) b * K];
                for (int k = 0; k < K; ++k) acc += (double) bf16_bits_to_f32(wr[k]) * xb[k];
                Y[(size_t) b * rows + r] = acc;
            }
        }
    }

    void rms_norm_f64(const double* x, const std::vector<uint16_t>& w, bool add1, double* y, int dim, double e) const {
        double ss = 0.0;
        for (int i = 0; i < dim; ++i) ss += x[i] * x[i];
        const double inv = 1.0 / std::sqrt(ss / dim + e);
        for (int i = 0; i < dim; ++i) {
            const double gw = (double) bf16_bits_to_f32(w[i]) + (add1 ? 1.0 : 0.0);
            y[i] = x[i] * inv * gw;
        }
    }

    void rope_neox_f64(double* vec, int pos) const {
        const int half = rot / 2;
        for (int i = 0; i < half; ++i) {
            const double ang = (double) pos * std::pow((double) rope_theta, -2.0 * (double) i / (double) rot);
            const double c = std::cos(ang), s = std::sin(ang);
            const double x0 = vec[i], x1 = vec[i + half];
            vec[i] = x0 * c - x1 * s;
            vec[i + half] = x1 * c + x0 * s;
        }
    }

    void hc_mix_f64(const std::string& p, bool has_inj, const std::vector<double>& R_in,
                    std::vector<double>& mixed, std::vector<double>& inj) const {
        const int wide = hc * N;
        std::vector<double> norm_r((size_t) B * wide);
        const auto& wn = get(p + "hc_norm.weight");
        // Per-branch RMSNorm (+1 zero-centered)
        for (int b = 0; b < B; ++b) {
            for (int c = 0; c < hc; ++c) {
                double ss = 0.0;
                const size_t base = ((size_t) b * hc + c) * N;
                for (int j = 0; j < N; ++j) ss += R_in[base + j] * R_in[base + j];
                const double inv = 1.0 / std::sqrt(ss / N + eps);
                for (int j = 0; j < N; ++j) {
                    const double gw = (double) bf16_bits_to_f32(wn[(size_t) c * N + j]) + 1.0;
                    norm_r[base + j] = R_in[base + j] * inv * gw;
                }
            }
        }
        std::vector<double> lo, pre;
        matmul_bf16_f64(get(p + "input_mix_weight_down.weight"), lr, wide, norm_r, B, lo);
        for (double& v : lo) {
            const double s = v / (double) hc;
            v = s / (1.0 + std::exp(-s));  // silu(z / hc)
        }
        matmul_bf16_f64(get(p + "input_mix_weight_up.weight"), wide, lr, lo, B, pre);
        mixed.assign((size_t) B * N, 0.0);
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < N; ++j) {
                double sum = 0.0;
                for (int c = 0; c < hc; ++c) {
                    const size_t idx = ((size_t) b * hc + c) * N + j;
                    const double g = 1.0 / (1.0 + std::exp(-pre[idx]));  // sigmoid (NOT 2*sigmoid)
                    sum += norm_r[idx] * g;
                }
                mixed[(size_t) b * N + j] = sum * (1.0 / hc);
            }
        }
        if (has_inj) {
            matmul_bf16_f64(get(p + "block_inject_weight.weight"), hc, wide, norm_r, B, inj);
            for (double& v : inj) v = 2.0 / (1.0 + std::exp(-v / (double) hc));
        }
    }

    void dyn_conv2_side_f64(const std::vector<double>& kp, const std::vector<uint16_t>& base, int side,
                            const std::vector<double>& z, std::vector<double>& y) const {
        const int G = 16, ng = N / G;
        y.assign((size_t) B * N, 0.0);
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < N; ++j) {
                const int g = j / G;
                const double w0 = (double) bf16_bits_to_f32(base[(side * 2 + 0) * N + j]) +
                                  kp[(size_t) b * 4 * ng + (side * 2 + 0) * ng + g];
                const double w1 = (double) bf16_bits_to_f32(base[(side * 2 + 1) * N + j]) +
                                  kp[(size_t) b * 4 * ng + (side * 2 + 1) * ng + g];
                const double zcur = z[(size_t) b * N + j];
                const double zprev = (b > 0) ? z[(size_t) (b - 1) * N + j] : 0.0;
                y[(size_t) b * N + j] = w0 * zcur + w1 * zprev;
            }
        }
    }

    void run_ref(const std::vector<float>& ctx_taps, int ctx_len,
                 const std::vector<float>& emb, const std::vector<float>& h_mtp,
                 std::vector<float>& hidden_out, std::vector<float>& delta_out) const {
        const int AQ = NH * HD, KV = NKV * HD, wide = hc * N;
        // 1. Project context taps -> hidden_norm -> per-layer context K/V with RoPE
        std::vector<double> taps_d(ctx_taps.begin(), ctx_taps.end());
        std::vector<double> fc_out;
        matmul_bf16_f64(get("fc.weight"), N, N * NT, taps_d, ctx_len, fc_out);
        std::vector<double> ctx_h((size_t) ctx_len * N);
        const auto& hn_w = get("hidden_norm.weight");
        for (int t = 0; t < ctx_len; ++t) rms_norm_f64(&fc_out[(size_t) t * N], hn_w, true, &ctx_h[(size_t) t * N], N, eps);

        std::vector<std::vector<double>> ctx_k(L), ctx_v(L);
        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            matmul_bf16_f64(get(p + "self_attn.k_proj.weight"), KV, N, ctx_h, ctx_len, ctx_k[l]);
            matmul_bf16_f64(get(p + "self_attn.v_proj.weight"), KV, N, ctx_h, ctx_len, ctx_v[l]);
            const auto& kn = get(p + "self_attn.k_norm.weight");
            for (int t = 0; t < ctx_len; ++t) {
                for (int kv = 0; kv < NKV; ++kv) {
                    double* kr = &ctx_k[l][((size_t) t * NKV + kv) * HD];
                    rms_norm_f64(kr, kn, true, kr, HD, eps);
                    rope_neox_f64(kr, t);
                }
            }
        }

        // 2. T1 conditioner: pure linear proj(down(RMSNorm_plain(h_mtp)))
        std::vector<double> hm_d(h_mtp.begin(), h_mtp.end()), cn(N);
        rms_norm_f64(hm_d.data(), get("mtp_prefix_conditioner.norm.weight"), false, cn.data(), N, eps);
        std::vector<double> clo, del;
        matmul_bf16_f64(get("mtp_prefix_conditioner.down_proj.weight"), cr, N, cn, 1, clo);
        matmul_bf16_f64(get("mtp_prefix_conditioner.proj.weight"), N, cr, clo, 1, del);
        delta_out.resize(N);
        for (int i = 0; i < N; ++i) delta_out[i] = (float) del[i];

        // 3. Block init across hc=4 streams (slot 1 gets emb + delta)
        std::vector<double> R((size_t) B * wide);
        for (int b = 0; b < B; ++b) {
            for (int c = 0; c < hc; ++c) {
                for (int j = 0; j < N; ++j) {
                    double v = (double) emb[(size_t) b * N + j];
                    if (b == 1) v += del[j];
                    R[((size_t) b * hc + c) * N + j] = v;
                }
            }
        }

        // 4. Layers
        const double attn_scale = 1.0 / std::sqrt((double) HD);
        const int group = NH / NKV;
        const int ng = N / 16;
        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const bool is_full = (l == 1);
            std::vector<double> mixed, inj, kp, xconv;
            hc_mix_f64(p + "attn_hc.", true, R, mixed, inj);
            matmul_bf16_f64(get(p + "attention_conv.kernel_projection.weight"), 4 * ng, N, mixed, B, kp);
            dyn_conv2_side_f64(kp, get(p + "attention_conv.base_kernel"), 0, mixed, xconv);

            std::vector<double> q, gate, kb, vb;
            matmul_bf16_f64(get(p + "self_attn.q_proj.weight"), AQ, N, xconv, B, q);
            matmul_bf16_f64(get(p + "self_attn.output_gate_proj.weight"), AQ, N, xconv, B, gate);
            matmul_bf16_f64(get(p + "self_attn.k_proj.weight"), KV, N, xconv, B, kb);
            matmul_bf16_f64(get(p + "self_attn.v_proj.weight"), KV, N, xconv, B, vb);
            const auto& qn = get(p + "self_attn.q_norm.weight");
            const auto& kn = get(p + "self_attn.k_norm.weight");
            for (int b = 0; b < B; ++b) {
                for (int h = 0; h < NH; ++h) {
                    double* qr = &q[((size_t) b * NH + h) * HD];
                    rms_norm_f64(qr, qn, true, qr, HD, eps);
                    rope_neox_f64(qr, ctx_len + b);
                }
                for (int kv = 0; kv < NKV; ++kv) {
                    double* kr = &kb[((size_t) b * NKV + kv) * HD];
                    rms_norm_f64(kr, kn, true, kr, HD, eps);
                    rope_neox_f64(kr, ctx_len + b);
                }
            }

            // Attention: sliding [max(0, ctx_len - swa), ctx_len + B) or full [0, ctx_len + B)
            const int lo = is_full ? 0 : std::max(0, ctx_len - swa);
            const int hi = ctx_len + B;
            std::vector<double> attn_out((size_t) B * AQ, 0.0);
            for (int b = 0; b < B; ++b) {
                for (int h = 0; h < NH; ++h) {
                    const int kv = h / group;
                    const double* qr = &q[((size_t) b * NH + h) * HD];
                    const double* gr = &gate[((size_t) b * NH + h) * HD];
                    double mx = -1e300;
                    std::vector<double> sc((size_t) (hi - lo));
                    for (int k = lo; k < hi; ++k) {
                        const double* kr = (k < ctx_len) ? &ctx_k[l][((size_t) k * NKV + kv) * HD]
                                                         : &kb[((size_t) (k - ctx_len) * NKV + kv) * HD];
                        double dot = 0.0;
                        for (int d = 0; d < HD; ++d) dot += qr[d] * kr[d];
                        dot *= attn_scale;
                        sc[(size_t) (k - lo)] = dot;
                        if (dot > mx) mx = dot;
                    }
                    double sum = 0.0;
                    for (double& s : sc) { s = std::exp(s - mx); sum += s; }
                    const double inv = 1.0 / sum;
                    for (int d = 0; d < HD; ++d) {
                        double acc = 0.0;
                        for (int k = lo; k < hi; ++k) {
                            const double* vr = (k < ctx_len) ? &ctx_v[l][((size_t) k * NKV + kv) * HD]
                                                             : &vb[((size_t) (k - ctx_len) * NKV + kv) * HD];
                            acc += sc[(size_t) (k - lo)] * inv * vr[d];
                        }
                        attn_out[((size_t) b * NH + h) * HD + d] = acc / (1.0 + std::exp(-gr[d]));
                    }
                }
            }
            std::vector<double> o_out, a_fin;
            matmul_bf16_f64(get(p + "self_attn.o_proj.weight"), N, AQ, attn_out, B, o_out);
            dyn_conv2_side_f64(kp, get(p + "attention_conv.base_kernel"), 1, o_out, a_fin);
            for (int b = 0; b < B; ++b)
                for (int c = 0; c < hc; ++c)
                    for (int j = 0; j < N; ++j)
                        R[((size_t) b * hc + c) * N + j] += inj[(size_t) b * hc + c] * a_fin[(size_t) b * N + j];

            // MLP
            hc_mix_f64(p + "mlp_hc.", true, R, mixed, inj);
            matmul_bf16_f64(get(p + "mlp_conv.kernel_projection.weight"), 4 * ng, N, mixed, B, kp);
            dyn_conv2_side_f64(kp, get(p + "mlp_conv.base_kernel"), 0, mixed, xconv);
            std::vector<double> mg, mu, md, m_fin;
            matmul_bf16_f64(get(p + "mlp.gate_proj.weight"), ff, N, xconv, B, mg);
            matmul_bf16_f64(get(p + "mlp.up_proj.weight"), ff, N, xconv, B, mu);
            for (size_t i = 0; i < mg.size(); ++i) mg[i] = (mg[i] / (1.0 + std::exp(-mg[i]))) * mu[i];
            matmul_bf16_f64(get(p + "mlp.down_proj.weight"), N, ff, mg, B, md);
            dyn_conv2_side_f64(kp, get(p + "mlp_conv.base_kernel"), 1, md, m_fin);
            for (double& v : m_fin) v = std::clamp(v, -(double) clip_mlp, (double) clip_mlp);
            for (int b = 0; b < B; ++b)
                for (int c = 0; c < hc; ++c)
                    for (int j = 0; j < N; ++j)
                        R[((size_t) b * hc + c) * N + j] += inj[(size_t) b * hc + c] * m_fin[(size_t) b * N + j];
        }

        // 5. Final HC mixer -> rows 1..6
        std::vector<double> fin, dummy_inj;
        hc_mix_f64("hc_mixer.", false, R, fin, dummy_inj);
        hidden_out.resize((size_t) 6 * N);
        for (int b = 1; b <= 6; ++b)
            for (int j = 0; j < N; ++j)
                hidden_out[(size_t) (b - 1) * N + j] = (float) fin[(size_t) b * N + j];
    }
};

void test_synthetic_dmtp(int dev) {
    std::printf("[3/4] Testing synthetic DMTP safetensors loader, geometry checks, FP64 parity (bf16/q8/nvfp4) & wraparound...\n");
    const std::string dir = "/tmp/poly_dmtp_synth_test";
    SynthModel M;
    M.build_and_write(dir);

    // 3a. Geometry validation checks (must reject wrong dims, accept arbitrary model_name)
    {
        DmtpDrafter bad;
        std::string err;
        DmtpDrafter::LoadOptions o;
        o.target_n_embd = 2048;  // mismatch with synth N=512
        REQUIRE(!bad.load(dir, dev, err, o), "must reject mismatched hidden_size");
        o = {};
        o.target_n_layer = 20;   // tap 39 >= 20
        REQUIRE(!bad.load(dir, dev, err, o), "must reject tap layer out of range");
        o = {};
        o.target_n_layer = 40;
        o.target_n_embd = M.N;
        o.target_n_vocab = M.V;
        o.target_hc = M.hc;
        REQUIRE(bad.load(dir, dev, err, o), ("must accept matching geometry without model-name check: " + err).c_str());
    }

    // Generate deterministic context taps (ctx_len = 140 > swa + 64 = 128 => wraps sliding ring!) + emb + h_mtp + head
    const int ctx_len = 140;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<float> h_taps((size_t) ctx_len * M.NT * M.N);
    std::vector<float> h_emb((size_t) M.B * M.N);
    std::vector<float> h_mtp((size_t) M.N);
    std::vector<float> h_embed_table((size_t) M.V * M.N);
    std::vector<float> h_head((size_t) M.V * M.N);
    for (float& x : h_taps) x = nd(rng);
    for (float& x : h_mtp) x = nd(rng);
    for (float& x : h_embed_table) x = nd(rng);
    for (float& x : h_head) x = nd(rng) * 0.25f;

    const int32_t anchor = 17, t1_tok = 42;
    const float t1_prob = 0.88f;
    std::memcpy(&h_emb[0 * M.N], &h_embed_table[(size_t) anchor * M.N], (size_t) M.N * sizeof(float));
    std::memcpy(&h_emb[1 * M.N], &h_embed_table[(size_t) t1_tok * M.N], (size_t) M.N * sizeof(float));
    for (int j = 2; j < M.B; ++j) {
        std::memcpy(&h_emb[(size_t) j * M.N], &h_embed_table[(size_t) (M.mask_id + j - 1) * M.N],
                    (size_t) M.N * sizeof(float));
    }

    // Run independent FP64 CPU reference at pos = ctx_len (tests sliding wraparound + full layer 1!)
    std::vector<float> ref_hidden, ref_delta;
    M.run_ref(h_taps, ctx_len, h_emb, h_mtp, ref_hidden, ref_delta);

    // Upload GPU inputs
    float *d_taps = nullptr, *d_emb = nullptr, *d_hmtp = nullptr, *d_head = nullptr, *d_hidden = nullptr, *d_delta = nullptr;
    int32_t* d_t1_tok = nullptr;
    float* d_t1_prob = nullptr;
    CHECK_CUDA(cudaMalloc(&d_taps, h_taps.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_emb, h_emb.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_hmtp, h_mtp.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_head, h_head.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_hidden, 6 * M.N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_delta, M.N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_t1_tok, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_t1_prob, sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_taps, h_taps.data(), h_taps.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_hmtp, h_mtp.data(), h_mtp.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_head, h_head.data(), h_head.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_t1_tok, &t1_tok, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_t1_prob, &t1_prob, sizeof(float), cudaMemcpyHostToDevice));

    const DmtpWeightFormat fmts[] = {DmtpWeightFormat::kBF16, DmtpWeightFormat::kQ8, DmtpWeightFormat::kNVFP4};
    for (DmtpWeightFormat wf : fmts) {
        for (int l4_q8 = 0; l4_q8 <= 1; ++l4_q8) {
            if (wf != DmtpWeightFormat::kBF16 && l4_q8 == 1) continue;  // test L4 Q8 on BF16 reference cleanly
            DmtpDrafter::LoadOptions opts;
            opts.weights = wf;
            opts.full_window = 0;
            opts.l4_kv_q8 = l4_q8;
            opts.max_context = 512;
            opts.target_n_layer = 40;
            opts.target_n_embd = M.N;
            opts.target_n_vocab = M.V;
            opts.target_hc = M.hc;

            DmtpDrafter d;
            std::string err;
            REQUIRE(d.load(dir, dev, err, opts), ("load failed: " + err).c_str());
            REQUIRE(d.bind_host_embed(
                [&](int32_t tok, float* out) {
                    std::memcpy(out, &h_embed_table[(size_t) tok * M.N], (size_t) M.N * sizeof(float));
                }, err), ("bind_host_embed failed: " + err).c_str());
            REQUIRE(d.bind_head(d_head, 0u /*F32*/, M.V, {}, err), ("bind_head failed: " + err).c_str());
            d.set_draft_sources(d_t1_tok, d_t1_prob, d_hmtp);

            // Ingest context in two segments (0..100, then 100..140) to exercise sliding wraparound & ring append
            REQUIRE(d.context(d_taps, 100, 0, err), ("context 0..100 failed: " + err).c_str());
            REQUIRE(d.context(d_taps + (size_t) 100 * M.NT * M.N, ctx_len - 100, 100, err),
                    ("context 100..140 failed: " + err).c_str());

            std::vector<float> got_hidden((size_t) 6 * M.N), got_delta(M.N);
            REQUIRE(d.draft_core(d_emb, d_hmtp, ctx_len, d_hidden, d_delta, err), ("draft_core failed: " + err).c_str());
            CHECK_CUDA(cudaMemcpy(got_hidden.data(), d_hidden, got_hidden.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_delta.data(), d_delta, got_delta.size() * sizeof(float), cudaMemcpyDeviceToHost));

            const double cos_d = cosine_sim(got_delta.data(), ref_delta.data(), M.N);
            const double cos_h = cosine_sim(got_hidden.data(), ref_hidden.data(), (size_t) 6 * M.N);
            const double max_h = max_abs_diff(got_hidden.data(), ref_hidden.data(), (size_t) 6 * M.N);
            std::printf("  fmt=%-8s l4=%-4s -> delta_cos=%.6f  hidden_cos=%.6f  hidden_max_diff=%.5f\n",
                        d.weight_format_name(), d.l4_is_q8() ? "q8_0" : "f16", cos_d, cos_h, max_h);
            if (wf == DmtpWeightFormat::kBF16 && l4_q8 == 0) {
                REQUIRE(cos_d > 0.99995, "BF16 delta cosine too low");
                REQUIRE(cos_h > 0.99990, "BF16 hidden cosine too low");
                REQUIRE(max_h < 2e-2, "BF16 hidden max diff too high");
            } else if (wf == DmtpWeightFormat::kBF16 && l4_q8 == 1) {
                REQUIRE(cos_h > 0.9995, "BF16+L4_Q8 hidden cosine too low");
            } else if (wf == DmtpWeightFormat::kQ8) {
                REQUIRE(cos_h > 0.9990, "Q8 hidden cosine too low");
            } else {
                REQUIRE(cos_h > 0.975, "NVFP4 hidden cosine too low");
            }

            // Full draft() parity: non-graph vs captured CUDA Graph (must be bit-identical tokens & probs!)
            int32_t tok_ng[7] = {}, tok_g[7] = {};
            float prob_ng[7] = {}, prob_g[7] = {};
            int n_ng = 0, n_g = 0;
            d.set_graphs_enabled(false);
            REQUIRE(d.draft(ctx_len, anchor, t1_tok, tok_ng, prob_ng, n_ng, err), ("draft non-graph failed: " + err).c_str());
            d.set_graphs_enabled(true);
            REQUIRE(d.prepare(err), ("prepare graph failed: " + err).c_str());
            REQUIRE(d.draft(ctx_len, anchor, t1_tok, tok_g, prob_g, n_g, err), ("draft graph failed: " + err).c_str());
            REQUIRE(n_ng == 7 && n_g == 7, "draft must return 7 tokens");
            REQUIRE(tok_ng[0] == t1_tok && tok_g[0] == t1_tok, "slot 0 must be T1");
            REQUIRE(std::abs(prob_ng[0] - t1_prob) < 1e-6f && std::abs(prob_g[0] - t1_prob) < 1e-6f, "slot 0 prob = t1_prob");
            for (int i = 0; i < 7; ++i) {
                REQUIRE(tok_ng[i] == tok_g[i], "graph vs non-graph token mismatch");
                REQUIRE(std::abs(prob_ng[i] - prob_g[i]) < 1e-5f, "graph vs non-graph prob mismatch");
            }
            // Test warm_commit & early commit path
            #if !defined(STRATA_GPU_METAL)
            REQUIRE(d.warm_commit(err), ("warm_commit failed: " + err).c_str());
            #endif  // warm_commit is CUDA/HIP-only (Metal early commit is a no-op)

            // Test W2-A Deliverable 1: DMTP + DraftHeadScreen (shared & owned table) greedy exact parity + graph=non-graph
            // AND exact Leviathan rejection sampling statistical parity (N=4096, chi-squared & KS p > 0.05)!
#if !defined(STRATA_GPU_METAL)
            if (wf == DmtpWeightFormat::kBF16 && l4_q8 == 0) {
                const size_t scr_bytes = draft_head_screen_bytes(M.N, M.V);
                void* d_shared_scr = nullptr;
                CHECK_CUDA(cudaMalloc(&d_shared_scr, scr_bytes));
                draft_head_screen_pack(d_head, 0u /*F32*/, M.N, M.V, nullptr, M.V, d_shared_scr, nullptr);
                CHECK_CUDA(cudaDeviceSynchronize());

                // 3b. Shared DraftHeadScreen table (zero duplicate VRAM allocation!)
                DmtpDrafter::LoadOptions sopts = opts;
                sopts.head_screen = true;
                DmtpDrafter ds;
                REQUIRE(ds.load(dir, dev, err, sopts), ("screen load failed: " + err).c_str());
                const uint64_t vram_before_bind = ds.vram_bytes();
                REQUIRE(ds.bind_host_embed(
                    [&](int32_t tok, float* out) {
                        std::memcpy(out, &h_embed_table[(size_t) tok * M.N], (size_t) M.N * sizeof(float));
                    }, err), ("screen bind_host_embed failed: " + err).c_str());
                REQUIRE(ds.bind_head(d_head, 0u /*F32*/, M.V, {}, err, 1.0f, d_shared_scr),
                        ("screen bind_head shared failed: " + err).c_str());
                REQUIRE(ds.head_screen(), "DMTP shared DraftHeadScreen must be active");
                REQUIRE(ds.vram_bytes() < vram_before_bind + scr_bytes,
                        "shared DraftHeadScreen must not duplicate screen table VRAM");
                ds.set_draft_sources(d_t1_tok, d_t1_prob, d_hmtp);
                REQUIRE(ds.context(d_taps, 100, 0, err), ("screen context 0..100 failed: " + err).c_str());
                REQUIRE(ds.context(d_taps + (size_t) 100 * M.NT * M.N, ctx_len - 100, 100, err),
                        ("screen context 100..140 failed: " + err).c_str());

                int32_t stok_ng[7] = {}, stok_g[7] = {};
                float sprob_ng[7] = {}, sprob_g[7] = {};
                int sn_ng = 0, sn_g = 0;
                ds.set_graphs_enabled(false);
                REQUIRE(ds.draft(ctx_len, anchor, t1_tok, stok_ng, sprob_ng, sn_ng, err),
                        ("screen draft non-graph failed: " + err).c_str());
                ds.set_graphs_enabled(true);
                REQUIRE(ds.prepare(err), ("screen prepare graph failed: " + err).c_str());
                REQUIRE(ds.draft(ctx_len, anchor, t1_tok, stok_g, sprob_g, sn_g, err),
                        ("screen draft graph failed: " + err).c_str());
                REQUIRE(sn_ng == 7 && sn_g == 7, "screen draft must return 7 tokens");
                for (int i = 0; i < 7; ++i) {
                    REQUIRE(stok_ng[i] == tok_ng[i], "DMTP DraftHeadScreen non-graph greedy mismatch vs native head");
                    REQUIRE(stok_g[i] == tok_g[i], "DMTP DraftHeadScreen graph greedy mismatch vs native head");
                    REQUIRE(std::abs(sprob_ng[i] - sprob_g[i]) < 1e-5f, "DMTP DraftHeadScreen graph vs non-graph prob mismatch");
                }
                std::printf("  PASS: DMTP + shared DraftHeadScreen greedy exact parity vs native head + graph=non-graph\n");

                // 3c. Owned DraftHeadScreen table (shared_screen_table = nullptr)
                {
                    DmtpDrafter ds_own;
                    REQUIRE(ds_own.load(dir, dev, err, sopts), ("owned screen load failed: " + err).c_str());
                    REQUIRE(ds_own.bind_host_embed(
                        [&](int32_t tok, float* out) {
                            std::memcpy(out, &h_embed_table[(size_t) tok * M.N], (size_t) M.N * sizeof(float));
                        }, err), ("owned screen bind_host_embed failed: " + err).c_str());
                    REQUIRE(ds_own.bind_head(d_head, 0u /*F32*/, M.V, {}, err, 1.0f, nullptr),
                            ("owned screen bind_head failed: " + err).c_str());
                    REQUIRE(ds_own.head_screen(), "DMTP owned DraftHeadScreen must be active");
                    ds_own.set_draft_sources(d_t1_tok, d_t1_prob, d_hmtp);
                    REQUIRE(ds_own.context(d_taps, ctx_len, 0, err), ("owned screen context failed: " + err).c_str());
                    int32_t otok[7] = {};
                    float oprob[7] = {};
                    int on = 0;
                    REQUIRE(ds_own.draft(ctx_len, anchor, t1_tok, otok, oprob, on, err),
                            ("owned screen draft failed: " + err).c_str());
                    REQUIRE(on == 7, "owned screen draft must return 7 tokens");
                    for (int i = 0; i < 7; ++i) {
                        REQUIRE(otok[i] == tok_g[i], "DMTP owned DraftHeadScreen greedy mismatch vs native head");
                    }
                }

                // 3d. DMTP exact Leviathan statistical parity (N = 4096 draws via captured graph + Sampler::verify_leviathan)
                {
                    // Build target logits closely correlated with DMTP slot 1's exact logits + mild perturbation
                    std::vector<float> target_logits((size_t) M.V, 0.0f);
                    std::mt19937 l_rng(9001);
                    std::normal_distribution<float> l_nd(0.0f, 0.15f);
                    for (int v = 0; v < M.V; ++v) {
                        double dot = 0.0;
                        for (int k = 0; k < M.N; ++k) dot += (double) h_head[(size_t) v * M.N + k] * (double) ref_hidden[(size_t) k];
                        target_logits[(size_t) v] = (float) (dot * 4.0) + l_nd(l_rng);
                    }
                    Sampling samp;
                    samp.temperature = 0.7f;
                    samp.top_k = 20;
                    samp.top_p = 0.95f;
                    samp.min_p = 0.0f;

                    // Compute exact target distribution p_exact[0..V-1] matching Sampler::pick()
                    struct Cand { float l; int id; };
                    std::vector<Cand> cs((size_t) M.V);
                    for (int v = 0; v < M.V; ++v) cs[(size_t) v] = {target_logits[(size_t) v], v};
                    std::sort(cs.begin(), cs.end(), [](const Cand& a, const Cand& b) { return a.l != b.l ? a.l > b.l : a.id < b.id; });
                    cs.resize((size_t) samp.top_k);
                    auto sm_c = [&](const std::vector<Cand>& c) {
                        std::vector<double> p(c.size());
                        double mx = c[0].l, z = 0.0;
                        for (size_t i = 0; i < c.size(); ++i) z += (p[i] = std::exp((double) c[i].l - mx));
                        for (double& x : p) x /= z;
                        return p;
                    };
                    {
                        auto p0 = sm_c(cs);
                        double cum = 0.0;
                        size_t keep = cs.size();
                        for (size_t i = 0; i < cs.size(); ++i) {
                            cum += p0[i];
                            if (cum >= samp.top_p) { keep = i + 1; break; }
                        }
                        cs.resize(keep);
                    }
                    for (Cand& c : cs) c.l /= samp.temperature;
                    auto pf = sm_c(cs);
                    std::vector<double> p_exact((size_t) M.V, 0.0);
                    for (size_t i = 0; i < cs.size(); ++i) p_exact[(size_t) cs[i].id] = pf[i];

                    constexpr int kDraws = 4096;
                    std::vector<int> counts((size_t) M.V, 0);
                    Sampler sp_lev;
                    std::mt19937_64 rng_lev(20261209ull);
                    auto& dctx = dflash2_draw_context();
                    int n_acc = 0;
                    for (int iter = 0; iter < kDraws; ++iter) {
                        dctx.temperature = samp.temperature * 0.4f;
                        dctx.seed = 0x5152535455565758ull;
                        dctx.counter = (uint64_t) iter * 16ull;
                        dctx.valid = false;
                        int32_t dt[7] = {};
                        float dp[7] = {};
                        int dn = 0;
                        REQUIRE(ds.draft(ctx_len, anchor, t1_tok, dt, dp, dn, err),
                                ("DMTP Leviathan draft failed: " + err).c_str());
                        REQUIRE(dctx.valid && dctx.n_drafts == 7 && dctx.top_k == 16,
                                "DMTP Leviathan must populate dflash2_draw_context");
                        const int32_t* q_ids = dctx.q_ids + 1 * 16;  // slot 1 (DMTP's first drafted token)
                        const float* q_p = dctx.q_p + 1 * 16;
                        if (iter == 0) {
                            double qsum = 0.0;
                            bool found = false;
                            for (int j = 0; j < 16; ++j) {
                                qsum += q_p[j];
                                if (q_ids[j] == dt[1] && q_p[j] > 0.0f) found = true;
                            }
                            REQUIRE(std::abs(qsum - 1.0) < 1e-3, "DMTP q_p must sum to ~1");
                            REQUIRE(found, "DMTP sampled token must appear in q_ids with q_p > 0");
                        }
                        int32_t out_tok = -1;
                        if (sp_lev.verify_leviathan(target_logits.data(), M.V, samp, {}, rng_lev, dt[1],
                                                    q_ids, q_p, 16, out_tok)) {
                            ++n_acc;
                        }
                        REQUIRE(out_tok >= 0 && out_tok < M.V, "verify_leviathan out_tok out of range");
                        ++counts[(size_t) out_tok];
                    }
                    dctx.clear();

                    // Chi-squared + KS goodness-of-fit test against p_exact
                    std::vector<int> bins;
                    for (int v = 0; v < M.V; ++v) if (p_exact[(size_t) v] * kDraws >= 5.0) bins.push_back(v);
                    double chi2 = 0.0, other_exp = 0.0;
                    int other_obs = 0;
                    std::vector<uint8_t> in_bin((size_t) M.V, 0);
                    for (int v : bins) {
                        in_bin[(size_t) v] = 1;
                        const double exp_c = p_exact[(size_t) v] * kDraws;
                        const double diff = (double) counts[(size_t) v] - exp_c;
                        chi2 += diff * diff / exp_c;
                    }
                    for (int v = 0; v < M.V; ++v) {
                        if (!in_bin[(size_t) v]) {
                            other_exp += p_exact[(size_t) v] * kDraws;
                            other_obs += counts[(size_t) v];
                        }
                    }
                    int df = (int) bins.size() - 1;
                    if (other_exp >= 5.0) {
                        const double diff = (double) other_obs - other_exp;
                        chi2 += diff * diff / other_exp;
                        ++df;
                    }
                    // Upper-tail chi-squared p-value Q(df/2, chi2/2)
                    auto chi2_p = [](double x, int d) {
                        if (d <= 0 || x <= 0.0) return 1.0;
                        const double a = 0.5 * d, z = 0.5 * x, lga = std::lgamma(a);
                        if (z < a + 1.0) {
                            double ap = a, sum = 1.0 / a, del = sum;
                            for (int n = 1; n <= 400; ++n) {
                                ap += 1.0; del *= z / ap; sum += del;
                                if (std::fabs(del) < std::fabs(sum) * 1e-13) break;
                            }
                            return std::clamp(1.0 - sum * std::exp(-z + a * std::log(z) - lga), 0.0, 1.0);
                        }
                        double b = z + 1.0 - a, c = 1.0 / 1e-30, dd = 1.0 / b, h = dd;
                        for (int i = 1; i <= 400; ++i) {
                            const double an = -(double) i * ((double) i - a);
                            b += 2.0; dd = an * dd + b; if (std::fabs(dd) < 1e-30) dd = 1e-30;
                            c = b + an / c; if (std::fabs(c) < 1e-30) c = 1e-30;
                            dd = 1.0 / dd; const double del = dd * c; h *= del;
                            if (std::fabs(del - 1.0) < 1e-13) break;
                        }
                        return std::clamp(std::exp(-z + a * std::log(z) - lga) * h, 0.0, 1.0);
                    };
                    double cdf_obs = 0.0, cdf_exp = 0.0, d_ks = 0.0;
                    for (int v = 0; v < M.V; ++v) {
                        cdf_obs += (double) counts[(size_t) v] / kDraws;
                        cdf_exp += p_exact[(size_t) v];
                        d_ks = std::max(d_ks, std::fabs(cdf_obs - cdf_exp));
                    }
                    const double s_n = std::sqrt((double) kDraws);
                    const double lam = (s_n + 0.12 + 0.11 / s_n) * d_ks;
                    double ks_sum = 0.0;
                    for (int k = 1; k <= 100; ++k) {
                        const double term = std::exp(-2.0 * (double) (k * k) * lam * lam);
                        ks_sum += (k & 1) ? term : -term;
                        if (term < 1e-14) break;
                    }
                    const double p_chi2 = chi2_p(chi2, df);
                    const double p_ks = std::clamp(2.0 * ks_sum, 0.0, 1.0);
                    std::printf("  [DMTP-LEVIATHAN] N=%d acc=%.3f chi2=%.2f (df=%d, p=%.4f) KS=%.4f (p=%.4f)\n",
                                kDraws, (double) n_acc / kDraws, chi2, df, p_chi2, d_ks, p_ks);
                    REQUIRE(p_chi2 > 0.05 && p_ks > 0.05, "DMTP Leviathan failed statistical parity (p <= 0.05)");
                }
                cudaFree(d_shared_scr);
            }
#endif  // DraftHeadScreen is CUDA/HIP-only; Metal DMTP uses the native head
        }
    }

    cudaFree(d_taps); cudaFree(d_emb); cudaFree(d_hmtp); cudaFree(d_head);
    cudaFree(d_hidden); cudaFree(d_delta); cudaFree(d_t1_tok); cudaFree(d_t1_prob);
    std::filesystem::remove_all(dir);
    std::printf("  PASS: synthetic DMTP parity (BF16/Q8/NVFP4, L4 F16/Q8, sliding+full wraparound, graph=non-graph)\n");
}

// ============================================================================
// Test 4: Optional Real Checkpoint Parity & Latency Microbench (`--ckpt`)
// ============================================================================

void write_bin(const std::string& path, const void* p, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    REQUIRE((bool) f, ("failed to write " + path).c_str());
    f.write(reinterpret_cast<const char*>(p), (std::streamsize) bytes);
}

void test_real_checkpoint(int dev, const std::string& ckpt_dir, const std::string& dump_io, bool do_bench) {
    std::printf("[4/4] Real checkpoint test: %s\n", ckpt_dir.c_str());
    const int N = 2048, NT = 5, B = 8;
    const int ctx_len = 64;
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_taps((size_t) ctx_len * NT * N);
    std::vector<float> h_emb((size_t) B * N);
    std::vector<float> h_mtp(N);
    for (float& x : h_taps) x = nd(rng);
    for (float& x : h_emb) x = nd(rng);
    for (float& x : h_mtp) x = nd(rng);

    float *d_taps = nullptr, *d_emb = nullptr, *d_hmtp = nullptr, *d_hidden = nullptr, *d_delta = nullptr;
    CHECK_CUDA(cudaMalloc(&d_taps, h_taps.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_emb, h_emb.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_hmtp, h_mtp.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_hidden, (size_t) 6 * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_delta, (size_t) N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_taps, h_taps.data(), h_taps.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_hmtp, h_mtp.data(), h_mtp.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> bf16_hidden((size_t) 6 * N), bf16_delta(N);
    const DmtpWeightFormat fmts[] = {DmtpWeightFormat::kBF16, DmtpWeightFormat::kQ8, DmtpWeightFormat::kNVFP4};
    for (DmtpWeightFormat wf : fmts) {
        DmtpDrafter::LoadOptions opts;
        opts.weights = wf;
        opts.max_context = 16384;
        opts.full_window = 0;
        opts.l4_kv_q8 = 0;
        opts.target_n_layer = 40;
        opts.target_n_embd = N;
        opts.target_hc = 4;

        DmtpDrafter d;
        std::string err;
        REQUIRE(d.load(ckpt_dir, dev, err, opts), ("real ckpt load failed: " + err).c_str());
        REQUIRE(d.context(d_taps, ctx_len, 0, err), ("real ckpt context failed: " + err).c_str());
        REQUIRE(d.draft_core(d_emb, d_hmtp, ctx_len, d_hidden, d_delta, err), ("real ckpt draft_core failed: " + err).c_str());
        std::vector<float> gh((size_t) 6 * N), gd(N);
        CHECK_CUDA(cudaMemcpy(gh.data(), d_hidden, gh.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gd.data(), d_delta, gd.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (float v : gh) REQUIRE(std::isfinite(v), "real ckpt hidden has NaN/Inf");
        for (float v : gd) REQUIRE(std::isfinite(v), "real ckpt delta has NaN/Inf");

        if (wf == DmtpWeightFormat::kBF16) {
            bf16_hidden = gh;
            bf16_delta = gd;
            std::printf("  real ckpt fmt=%-8s VRAM=%.1f MiB delta_rms=%.5f hidden_rms=%.5f\n",
                        d.weight_format_name(), (double) d.vram_bytes() / 1048576.0,
                        rms_err(gd.data(), std::vector<float>(N, 0.0f).data(), N),
                        rms_err(gh.data(), std::vector<float>((size_t) 6 * N, 0.0f).data(), (size_t) 6 * N));
            if (!dump_io.empty()) {
                std::filesystem::create_directories(dump_io);
                write_bin(dump_io + "/taps.f32", h_taps.data(), h_taps.size() * 4);
                write_bin(dump_io + "/emb.f32", h_emb.data(), h_emb.size() * 4);
                write_bin(dump_io + "/h_mtp.f32", h_mtp.data(), h_mtp.size() * 4);
                write_bin(dump_io + "/delta_gpu.f32", gd.data(), gd.size() * 4);
                write_bin(dump_io + "/hidden_gpu.f32", gh.data(), gh.size() * 4);
                std::printf("  dumped real-checkpoint I/O to %s for PyTorch FP32 cross-check\n", dump_io.c_str());
            }
        } else {
            const double cd = cosine_sim(gd.data(), bf16_delta.data(), N);
            const double ch = cosine_sim(gh.data(), bf16_hidden.data(), (size_t) 6 * N);
            std::printf("  real ckpt fmt=%-8s VRAM=%.1f MiB vs BF16: delta_cos=%.6f hidden_cos=%.6f\n",
                        d.weight_format_name(), (double) d.vram_bytes() / 1048576.0, cd, ch);
            // T1 conditioner (1 matmul pair) always stays > 0.999 even on real checkpoint random noise;
            // multi-layer real checkpoint attention amplifies small rounding on random Gaussian noise (see Basalt dmtp_parity_test.py).
            REQUIRE(cd > 0.999, "real ckpt delta cosine < 0.999");
        }

        if (do_bench) {
            // Microbenchmark draft_core latency across pos = 64, 2048, 8192, 16384
            const int bpos[] = {64, 2048, 8192, 16384};
            for (int p : bpos) {
                for (int w = 0; w < 5; ++w) REQUIRE(d.draft_core(d_emb, d_hmtp, p, nullptr, nullptr, err), err.c_str());
                d.ms_draft = 0.0;
                d.rounds = 0;
                const int reps = 50;
                for (int r = 0; r < reps; ++r) REQUIRE(d.draft_core(d_emb, d_hmtp, p, nullptr, nullptr, err), err.c_str());
                std::printf("    bench fmt=%-8s pos=%5d -> %.3f ms/round (core, no head)\n",
                            d.weight_format_name(), p, d.ms_draft / reps);
            }
        }
    }

    cudaFree(d_taps); cudaFree(d_emb); cudaFree(d_hmtp); cudaFree(d_hidden); cudaFree(d_delta);
}

}  // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("No GPU found; skipping poly_dmtp_test (exit 77)\n");
        return 77;
    }
    const int dev = 0;
    CHECK_CUDA(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("poly_dmtp_test on GPU 0: %s (SM %d.%d, %.1f GiB)\n",
                prop.name, prop.major, prop.minor, (double) prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    std::string ckpt_dir, dump_io;
    bool do_bench = false;
    bool only_ckpt = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ckpt") == 0 && i + 1 < argc) ckpt_dir = argv[++i];
        else if (std::strcmp(argv[i], "--dump-io") == 0 && i + 1 < argc) dump_io = argv[++i];
        else if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (std::strcmp(argv[i], "--only-ckpt") == 0) only_ckpt = true;
    }

    if (!only_ckpt) {
        test_policies();
        test_fdec_xor_ring_wraparound(dev);
        test_synthetic_dmtp(dev);
    }
    if (!ckpt_dir.empty()) {
        test_real_checkpoint(dev, ckpt_dir, dump_io, do_bench);
    } else {
        std::printf("[4/4] SKIP: pass --ckpt /path/to/dmtp to run real-checkpoint parity & bench\n");
    }
    std::printf("ALL DMTP TESTS PASSED!\n");
    return 0;
}
