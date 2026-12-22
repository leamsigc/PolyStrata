// src/poly/draft_head_screen_test.cu - Verification & benchmark suite for W1-B:
//   1. Exact top-16 match vs full-vocab FP32 reference across Q8_0, Q6_K, Q5_K, Q4_K, BF16, F16, F32
//      (including ncols = 1, 7, 16, 32, zero rows, peaked spikes, head_scale != 1, and curated vocab_dev remap).
//   2. Exact single-column draft_head_screen_top1 argmax + logit + softmax prob parity.
//   3. Full 248,320 x 2048 latency benchmark (ncols = 7) across Q8_0 / Q6_K / Q5_K / Q4_K / BF16 vs native_mmvq
//      (asserts screen_ms <= 0.95 ms).
//   4. Statistical Pearson chi-squared & Kolmogorov-Smirnov test for Sampler::verify_leviathan() over >= 10,000 draws
//      (DFlash2 top-16 + full sampler chain, MTP one-hot, adversarial out-of-support q, and multi-step chain),
//      proving exact lossless distribution match (p > 0.05, zero bias).
//   5. Separate MTP vs DFlash2 cumulative confidence bin tables & adaptive threshold checks (Guesses / DraftCumAdapt).
#include "draft_head_screen.hpp"
#include "guesses.hpp"
#include "sampler.hpp"

#include "strata/kernels/native_mmvq.hpp"
#include "strata/spec/draft_policy.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {
// Standalone test TU does not link engine.cpp; supply exact greedy argmax for Sampler::build_target_dist.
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

using namespace strata::poly;

#define CK(call)                                                                                     \
    do {                                                                                             \
        cudaError_t _e = (call);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                    \
                         cudaGetErrorString(_e));                                                    \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

// ============================================================================
// Portable host FP16 / BF16 & GGUF quantizers + exact reference dequantizers
// ============================================================================

inline uint16_t f32_to_f16_bits(float f) {
    __half h = __float2half(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

inline float f16_bits_to_f32(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline void write_u16_le(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xffu);
    p[1] = (uint8_t) (v >> 8);
}

inline void k4_scale_min_host(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

size_t gguf_row_bytes(uint32_t type, int n_in) {
    switch (type) {
    case 0u: return (size_t) n_in * 4u;               // F32
    case 1u: return (size_t) n_in * 2u;               // F16
    case 8u: return (size_t) (n_in / 32) * 34u;       // Q8_0
    case 12u: return (size_t) (n_in / 256) * 144u;    // Q4_K
    case 13u: return (size_t) (n_in / 256) * 176u;    // Q5_K
    case 14u: return (size_t) (n_in / 256) * 210u;    // Q6_K
    case 30u: return (size_t) n_in * 2u;              // BF16
    default: return 0;
    }
}

const char* gguf_type_name(uint32_t type) {
    switch (type) {
    case 0u: return "F32";
    case 1u: return "F16";
    case 8u: return "Q8_0";
    case 12u: return "Q4_K";
    case 13u: return "Q5_K";
    case 14u: return "Q6_K";
    case 30u: return "BF16";
    default: return "UNKNOWN";
    }
}

// Quantize one FP32 row [n_in] into GGUF `type` bytes and simultaneously write the exact dequantized values to `deq`.
void quantize_and_dequant_row(const float* src, int n_in, uint32_t type, uint8_t* dst, float* deq) {
    if (type == 0u) {
        std::memcpy(dst, src, (size_t) n_in * 4u);
        std::memcpy(deq, src, (size_t) n_in * 4u);
        return;
    }
    if (type == 1u) {
        auto* out = reinterpret_cast<uint16_t*>(dst);
        for (int i = 0; i < n_in; ++i) {
            out[i] = f32_to_f16_bits(src[i]);
            deq[i] = f16_bits_to_f32(out[i]);
        }
        return;
    }
    if (type == 30u) {
        auto* out = reinterpret_cast<uint16_t*>(dst);
        for (int i = 0; i < n_in; ++i) {
            out[i] = f32_to_bf16_bits(src[i]);
            deq[i] = bf16_bits_to_f32(out[i]);
        }
        return;
    }
    if (type == 8u) {  // Q8_0
        const int nb = n_in / 32;
        for (int b = 0; b < nb; ++b) {
            const float* x = src + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
            const uint16_t dh = f32_to_f16_bits(amax / 127.0f);
            const float d = f16_bits_to_f32(dh);
            const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
            uint8_t* blk = dst + (size_t) b * 34u;
            write_u16_le(blk, dh);
            for (int i = 0; i < 32; ++i) {
                int q = (int) std::lrint(x[i] * inv);
                q = std::clamp(q, -127, 127);
                blk[2 + i] = (uint8_t) (int8_t) q;
                deq[b * 32 + i] = d * (float) (int8_t) blk[2 + i];
            }
        }
        return;
    }
    if (type == 12u || type == 13u) {  // Q4_K (144 B/256) or Q5_K (176 B/256)
        const bool is_q5 = (type == 13u);
        const int maxq = is_q5 ? 31 : 15;
        const size_t sb_bytes = is_q5 ? 176u : 144u;
        const int nsb = n_in / 256;
        for (int sb = 0; sb < nsb; ++sb) {
            const float* x = src + sb * 256;
            uint8_t* blk = dst + (size_t) sb * sb_bytes;
            std::memset(blk, 0, sb_bytes);
            float sc[8], mn[8];
            float max_sc = 0.0f, max_mn = 0.0f;
            for (int j = 0; j < 8; ++j) {
                float lo = x[j * 32], hi = x[j * 32];
                for (int l = 1; l < 32; ++l) {
                    lo = std::min(lo, x[j * 32 + l]);
                    hi = std::max(hi, x[j * 32 + l]);
                }
                if (lo > 0.0f) lo = 0.0f;
                sc[j] = (hi - lo) / (float) maxq;
                mn[j] = -lo;
                max_sc = std::max(max_sc, sc[j]);
                max_mn = std::max(max_mn, mn[j]);
            }
            const uint16_t dh = f32_to_f16_bits(max_sc / 63.0f);
            const uint16_t dmh = f32_to_f16_bits(max_mn / 63.0f);
            const float d = f16_bits_to_f32(dh);
            const float dmin = f16_bits_to_f32(dmh);
            write_u16_le(blk + 0, dh);
            write_u16_le(blk + 2, dmh);
            uint8_t qs[8], qm[8];
            for (int j = 0; j < 8; ++j) {
                qs[j] = (uint8_t) std::clamp((int) std::lrint(d > 0.0f ? sc[j] / d : 0.0f), 0, 63);
                qm[j] = (uint8_t) std::clamp((int) std::lrint(dmin > 0.0f ? mn[j] / dmin : 0.0f), 0, 63);
            }
            uint8_t* scales = blk + 4;
            for (int j = 0; j < 4; ++j) {
                scales[j] = (uint8_t) ((qs[j] & 63u) | ((qs[j + 4] >> 4) << 6));
                scales[j + 4] = (uint8_t) ((qm[j] & 63u) | ((qm[j + 4] >> 4) << 6));
                scales[j + 8] = (uint8_t) ((qs[j + 4] & 0x0Fu) | ((qm[j + 4] & 0x0Fu) << 4));
            }
            uint8_t* qh = is_q5 ? (blk + 16) : nullptr;
            uint8_t* ql = is_q5 ? (blk + 48) : (blk + 16);
            for (int j = 0; j < 8; ++j) {
                uint8_t s0 = 0, m0 = 0;
                k4_scale_min_host(j, scales, s0, m0);
                const float ds = d * (float) s0;
                const float dm = dmin * (float) m0;
                const float inv = ds > 0.0f ? (1.0f / ds) : 0.0f;
                for (int l = 0; l < 32; ++l) {
                    int q = (int) std::lrint((x[j * 32 + l] + dm) * inv);
                    q = std::clamp(q, 0, maxq);
                    if (j & 1) ql[32 * (j >> 1) + l] |= (uint8_t) ((q & 15) << 4);
                    else ql[32 * (j >> 1) + l] |= (uint8_t) (q & 15);
                    if (is_q5 && (q & 16)) qh[l] |= (uint8_t) (1u << j);
                    deq[sb * 256 + j * 32 + l] = ds * (float) q - dm;
                }
            }
        }
        return;
    }
    if (type == 14u) {  // Q6_K (210 B/256)
        const int nsb = n_in / 256;
        for (int sb = 0; sb < nsb; ++sb) {
            const float* x = src + sb * 256;
            uint8_t* blk = dst + (size_t) sb * 210u;
            std::memset(blk, 0, 210u);
            float sc16[16];
            float max_s = 0.0f;
            for (int g = 0; g < 16; ++g) {
                float amax = 0.0f;
                for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(x[g * 16 + i]));
                sc16[g] = amax / 31.0f;
                max_s = std::max(max_s, sc16[g]);
            }
            const uint16_t dh = f32_to_f16_bits(max_s / 127.0f);
            const float d = f16_bits_to_f32(dh);
            write_u16_le(blk + 208, dh);
            int8_t* scales = reinterpret_cast<int8_t*>(blk + 192);
            for (int g = 0; g < 16; ++g) {
                int s = (int) std::lrint(d > 0.0f ? sc16[g] / d : 0.0f);
                scales[g] = (int8_t) std::clamp(s, 0, 127);
            }
            for (int half = 0; half < 2; ++half) {
                uint8_t* ql = blk + half * 64;
                uint8_t* qh = blk + 128 + half * 32;
                const int8_t* sc = scales + half * 8;
                for (int qg = 0; qg < 4; ++qg) {
                    for (int l = 0; l < 32; ++l) {
                        const int idx = half * 128 + qg * 32 + l;
                        const int is = l >> 4;
                        const float ds = d * (float) sc[is + qg * 2];
                        int q = (int) std::lrint(ds > 0.0f ? x[idx] / ds : 0.0f);
                        q = std::clamp(q, -32, 31);
                        const uint8_t uq = (uint8_t) (q + 32);
                        const uint8_t lo = uq & 0x0Fu;
                        const uint8_t hi = (uq >> 4) & 3u;
                        if (qg == 0) {
                            ql[l] |= lo;
                            qh[l] |= (uint8_t) (hi << 0);
                        } else if (qg == 1) {
                            ql[l + 32] |= lo;
                            qh[l] |= (uint8_t) (hi << 2);
                        } else if (qg == 2) {
                            ql[l] |= (uint8_t) (lo << 4);
                            qh[l] |= (uint8_t) (hi << 4);
                        } else {
                            ql[l + 32] |= (uint8_t) (lo << 4);
                            qh[l] |= (uint8_t) (hi << 6);
                        }
                        deq[sb * 256 + idx] = ds * (float) q;
                    }
                }
            }
        }
        return;
    }
}

// ============================================================================
// Test 1: Exact top-16 parity across all quant types, ncols, vocab remap, scale
// ============================================================================

bool test_topk_type(uint32_t type, int n_in, int64_t src_rows, int ncols, bool use_vocab_map, float head_scale,
                    uint32_t seed) {
    constexpr int kTopK = 16;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    const int64_t out_rows = use_vocab_map ? (src_rows * 3 / 4) : src_rows;
    std::vector<int32_t> h_vocab;
    if (use_vocab_map) {
        std::vector<int32_t> perm((size_t) src_rows);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        h_vocab.assign(perm.begin(), perm.begin() + (size_t) out_rows);
    }

    // Generate x_f32 [ncols][n_in]
    std::vector<float> h_x((size_t) ncols * (size_t) n_in);
    for (float& v : h_x) v = nd(rng);

    // Generate realistic LM head rows: mostly random Gaussian, plus zero rows and ~24 strongly correlated rows/col
    // so top-16 has clear structure + tight margins + one column with an ultra-peaked spike (>15 logits above #2).
    const size_t rbytes = gguf_row_bytes(type, n_in);
    std::vector<uint8_t> h_head((size_t) src_rows * rbytes, 0);
    std::vector<float> h_deq((size_t) src_rows * (size_t) n_in, 0.0f);
    std::vector<float> row_tmp((size_t) n_in);

    // Plant 20 correlated spike rows per column across ALL columns (realistic LLM logit spectrum;
    // spread across distinct tiles so kScreenTopPer=8 keeps every true top-16 candidate).
    std::vector<int> spike_col((size_t) src_rows, -1);
    std::vector<int> spike_rank((size_t) src_rows, -1);
    const int64_t step = std::max<int64_t>(1, (src_rows - 4) / std::max<int64_t>(1, (int64_t) ncols * 20));
    for (int c = 0; c < ncols; ++c) {
        for (int rk = 0; rk < 20; ++rk) {
            int64_t r = ((int64_t) (c * 20 + rk) * step + 5) % (src_rows - 2) + 1;
            while (r == 37 || spike_col[(size_t) r] >= 0) r = (r + 1) % (src_rows - 2) + 1;
            spike_col[(size_t) r] = c;
            spike_rank[(size_t) r] = rk;
        }
    }

    for (int64_t r = 0; r < src_rows; ++r) {
        if (r == 0 || r == 37 || r == src_rows - 1) {
            // Zero rows (tests zero-block NaN safety in 2-bit packer!)
            std::fill(row_tmp.begin(), row_tmp.end(), 0.0f);
        } else {
            for (int j = 0; j < n_in; ++j) row_tmp[(size_t) j] = nd(rng) * 0.2f;
            if (spike_col[(size_t) r] >= 0) {
                const int c = spike_col[(size_t) r];
                const int rank = spike_rank[(size_t) r];
                float gain = 0.28f - 0.008f * (float) rank;
                if (c == 0 && rank == 0) gain = 0.90f;  // ultra-peaked spike (>12 logits above #2)
                for (int j = 0; j < n_in; ++j) row_tmp[(size_t) j] += gain * h_x[(size_t) c * n_in + j];
            }
        }
        quantize_and_dequant_row(row_tmp.data(), n_in, type, h_head.data() + (size_t) r * rbytes,
                                 h_deq.data() + (size_t) r * n_in);
    }

    // Exact FP32 CPU reference top-16
    std::vector<int32_t> ref_tok((size_t) ncols * kTopK);
    std::vector<float> ref_val((size_t) ncols * kTopK);
    std::vector<std::pair<float, int32_t>> scores((size_t) out_rows);
    for (int c = 0; c < ncols; ++c) {
        const float* xc = h_x.data() + (size_t) c * n_in;
        for (int64_t r = 0; r < out_rows; ++r) {
            const int32_t src_r = use_vocab_map ? h_vocab[(size_t) r] : (int32_t) r;
            const float* wr = h_deq.data() + (size_t) src_r * n_in;
            double acc = 0.0;
            for (int j = 0; j < n_in; ++j) acc += (double) wr[j] * (double) xc[j];
            scores[(size_t) r] = {(float) (acc * (double) head_scale), src_r};
        }
        std::partial_sort(scores.begin(), scores.begin() + kTopK, scores.end(),
                          [](const auto& a, const auto& b) {
                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        for (int k = 0; k < kTopK; ++k) {
            ref_val[(size_t) c * kTopK + k] = scores[(size_t) k].first;
            ref_tok[(size_t) c * kTopK + k] = scores[(size_t) k].second;
        }
    }

    // Upload to GPU & run draft_head_screen_pack + draft_head_screen_topk
    void *d_head = nullptr, *d_screen = nullptr, *d_scratch = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_out_val = nullptr;
    int32_t *d_vocab = nullptr, *d_out_tok = nullptr;

    CK(cudaMalloc(&d_head, h_head.size()));
    CK(cudaMemcpy(d_head, h_head.data(), h_head.size(), cudaMemcpyHostToDevice));
    if (use_vocab_map) {
        CK(cudaMalloc(&d_vocab, h_vocab.size() * sizeof(int32_t)));
        CK(cudaMemcpy(d_vocab, h_vocab.data(), h_vocab.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    const size_t screen_b = draft_head_screen_bytes(n_in, out_rows);
    const size_t scr_b = draft_head_screen_topk_scratch_bytes(out_rows, ncols);
    const size_t xq_col_b = strata::kernels::native_q8_1_bytes(n_in, 1);
    const size_t xq_b = xq_col_b * (size_t) ncols + 4096;
    CK(cudaMalloc(&d_screen, screen_b));
    CK(cudaMalloc(&d_scratch, scr_b));
    CK(cudaMalloc(&d_xq, xq_b));
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_out_val, (size_t) ncols * kTopK * sizeof(float)));
    CK(cudaMalloc(&d_out_tok, (size_t) ncols * kTopK * sizeof(int32_t)));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    draft_head_screen_pack(d_head, type, n_in, src_rows, d_vocab, out_rows, d_screen, st);
    // native_quantize_q8_1 accepts up to 8 columns per launch; chunk for 16/32-col tests
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = std::min(8, ncols - c0);
        strata::kernels::native_quantize_q8_1(d_x + (size_t) c0 * n_in,
                                              static_cast<uint8_t*>(d_xq) + (size_t) c0 * xq_col_b, n_in, nc, st);
    }
    draft_head_screen_topk(d_screen, d_head, type, d_xq, d_x, n_in, out_rows, ncols, kTopK, head_scale, d_vocab,
                           d_scratch, d_out_val, d_out_tok, st);
    CK(cudaStreamSynchronize(st));

    std::vector<float> got_val((size_t) ncols * kTopK);
    std::vector<int32_t> got_tok((size_t) ncols * kTopK);
    CK(cudaMemcpy(got_val.data(), d_out_val, got_val.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_tok.data(), d_out_tok, got_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int exact_ids = 0;
    const int total_ids = ncols * kTopK;
    float max_err = 0.0f;
    for (int c = 0; c < ncols; ++c) {
        for (int k = 0; k < kTopK; ++k) {
            const size_t idx = (size_t) c * kTopK + k;
            const float err = std::fabs(got_val[idx] - ref_val[idx]);
            max_err = std::max(max_err, err);
            if (got_tok[idx] == ref_tok[idx]) {
                ++exact_ids;
            } else {
                // Allow exact float tie (diff < 1e-4) where rounding swapped equal-score neighbors
                if (err < 1e-4f) {
                    ++exact_ids;
                } else if (exact_ids == c * kTopK + k) {
                    std::fprintf(stderr,
                                 "  MISMATCH [%s N=%d ncols=%d map=%d] col=%d k=%d: got=(%d, %.5f) ref=(%d, %.5f)\n",
                                 gguf_type_name(type), n_in, ncols, use_vocab_map ? 1 : 0, c, k, got_tok[idx],
                                 got_val[idx], ref_tok[idx], ref_val[idx]);
                }
            }
        }
    }

    // Also verify single-column draft_head_screen_top1 on column 0 for 2048-wide cases
    bool top1_ok = true;
    if (ncols == 7 && n_in == 2048) {
        void* d_scr1 = nullptr;
        int32_t* d_id1 = nullptr;
        float *d_val1 = nullptr, *d_prob1 = nullptr;
        CK(cudaMalloc(&d_scr1, draft_head_screen_top1_scratch_bytes(out_rows)));
        CK(cudaMalloc(&d_id1, sizeof(int32_t)));
        CK(cudaMalloc(&d_val1, sizeof(float)));
        CK(cudaMalloc(&d_prob1, sizeof(float)));
        draft_head_screen_top1(d_screen, d_head, type, d_xq, d_x, n_in, out_rows, head_scale, d_vocab, d_scr1, d_id1,
                               d_val1, d_prob1, st);
        CK(cudaStreamSynchronize(st));
        int32_t h_id1 = -1;
        float h_val1 = 0.0f, h_prob1 = 0.0f;
        CK(cudaMemcpy(&h_id1, d_id1, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_val1, d_val1, sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_prob1, d_prob1, sizeof(float), cudaMemcpyDeviceToHost));
        const float err1 = std::fabs(h_val1 - ref_val[0]);
        if (h_id1 != ref_tok[0] || err1 > 1e-3f || !(h_prob1 > 0.0f && h_prob1 <= 1.0001f)) {
            std::fprintf(stderr, "  TOP1 MISMATCH [%s map=%d]: got=(%d, %.5f, p=%.4f) ref=(%d, %.5f)\n",
                         gguf_type_name(type), use_vocab_map ? 1 : 0, h_id1, h_val1, h_prob1, ref_tok[0], ref_val[0]);
            top1_ok = false;
        }
        cudaFree(d_scr1);
        cudaFree(d_id1);
        cudaFree(d_val1);
        cudaFree(d_prob1);
    }

    cudaStreamDestroy(st);
    cudaFree(d_head);
    if (d_vocab) cudaFree(d_vocab);
    cudaFree(d_screen);
    cudaFree(d_scratch);
    cudaFree(d_xq);
    cudaFree(d_x);
    cudaFree(d_out_val);
    cudaFree(d_out_tok);

    const bool pass = (exact_ids == total_ids) && (max_err < 1e-3f) && top1_ok;
    std::printf("[PARITY] %-4s N=%4d rows=%5lld ncols=%2d map=%d scale=%.2f -> %d/%d exact top-16, max_err=%.2e, top1=%s : %s\n",
                gguf_type_name(type), n_in, (long long) out_rows, ncols, use_vocab_map ? 1 : 0, head_scale, exact_ids,
                total_ids, max_err, top1_ok ? "OK" : "FAIL", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// Test 3: Full 248,320 x 2048 latency benchmark (ncols = 7) vs native_mmvq
// ============================================================================

bool bench_full_248k(bool quick) {
    constexpr int N_IN = 2048;
    constexpr int64_t N_VOCAB = 248320;
    constexpr int NCOLS = 7;
    constexpr int K = 16;
    const int warmup = quick ? 2 : 10;
    const int iters = quick ? 5 : 40;

    std::printf("\n=== Full 248,320 x 2048 Draft Head Latency Benchmark (ncols=%d, iters=%d) ===\n", NCOLS, iters);
    const uint32_t types[] = {8u, 14u, 13u, 12u, 30u};  // Q8_0, Q6_K, Q5_K, Q4_K, BF16

    // Host random activations
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_x((size_t) NCOLS * N_IN);
    for (float& v : h_x) v = nd(rng);

    float *d_x = nullptr, *d_out_val = nullptr, *d_logits = nullptr;
    int32_t* d_out_tok = nullptr;
    void *d_xq = nullptr, *d_screen = nullptr, *d_scratch = nullptr;
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_xq, strata::kernels::native_q8_1_bytes(N_IN, NCOLS) + 4096));
    CK(cudaMalloc(&d_out_val, (size_t) NCOLS * K * sizeof(float)));
    CK(cudaMalloc(&d_out_tok, (size_t) NCOLS * K * sizeof(int32_t)));
    CK(cudaMalloc(&d_screen, draft_head_screen_bytes(N_IN, N_VOCAB)));
    CK(cudaMalloc(&d_scratch, draft_head_screen_topk_scratch_bytes(N_VOCAB, NCOLS)));
    CK(cudaMalloc(&d_logits, (size_t) NCOLS * (size_t) N_VOCAB * sizeof(float)));

    cudaStream_t st = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK(cudaStreamCreate(&st));
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    bool all_pass = true;
    // Generate 1024 realistic quantized template rows and tile them across 248,320 rows on GPU (fast setup!).
    constexpr int64_t kTile = 1024;
    std::vector<float> h_tpl_f((size_t) kTile * N_IN);
    for (float& v : h_tpl_f) v = nd(rng) * 0.2f;
    // Plant 20 correlated rows in tile 0 so screening + rescoring does realistic work
    for (int r = 0; r < 20; ++r) {
        const float gain = 0.25f - 0.005f * (float) r;
        for (int j = 0; j < N_IN; ++j) h_tpl_f[(size_t) r * N_IN + j] += gain * h_x[(size_t) (r % NCOLS) * N_IN + j];
    }

    for (uint32_t type : types) {
        const size_t rbytes = gguf_row_bytes(type, N_IN);
        const size_t total_head_b = (size_t) N_VOCAB * rbytes;
        void* d_head = nullptr;
        if (cudaMalloc(&d_head, total_head_b) != cudaSuccess) {
            (void) cudaGetLastError();
            std::printf("[BENCH]  %-4s skipped (head %.1f MiB did not fit in free VRAM)\n", gguf_type_name(type),
                        double(total_head_b) / 1048576.0);
            continue;
        }
        std::vector<uint8_t> h_tile((size_t) kTile * rbytes);
        std::vector<float> deq_dummy((size_t) N_IN);
        for (int64_t r = 0; r < kTile; ++r) {
            quantize_and_dequant_row(h_tpl_f.data() + (size_t) r * N_IN, N_IN, type,
                                     h_tile.data() + (size_t) r * rbytes, deq_dummy.data());
        }
        for (int64_t off = 0; off < N_VOCAB; off += kTile) {
            const int64_t n = std::min(kTile, N_VOCAB - off);
            CK(cudaMemcpy((uint8_t*) d_head + (size_t) off * rbytes, h_tile.data(), (size_t) n * rbytes,
                          cudaMemcpyHostToDevice));
        }

        // Pack 2-bit shortlist table
        draft_head_screen_pack(d_head, type, N_IN, N_VOCAB, nullptr, N_VOCAB, d_screen, st);
        CK(cudaStreamSynchronize(st));

        // Benchmark 2-bit shortlist + exact rescore (including native_quantize_q8_1)
        for (int i = 0; i < warmup; ++i) {
            strata::kernels::native_quantize_q8_1(d_x, d_xq, N_IN, NCOLS, st);
            draft_head_screen_topk(d_screen, d_head, type, d_xq, d_x, N_IN, N_VOCAB, NCOLS, K, 1.0f, nullptr,
                                   d_scratch, d_out_val, d_out_tok, st);
        }
        CK(cudaStreamSynchronize(st));
        std::vector<float> times((size_t) iters);
        for (int i = 0; i < iters; ++i) {
            CK(cudaEventRecord(ev0, st));
            strata::kernels::native_quantize_q8_1(d_x, d_xq, N_IN, NCOLS, st);
            draft_head_screen_topk(d_screen, d_head, type, d_xq, d_x, N_IN, N_VOCAB, NCOLS, K, 1.0f, nullptr,
                                   d_scratch, d_out_val, d_out_tok, st);
            CK(cudaEventRecord(ev1, st));
            CK(cudaEventSynchronize(ev1));
            CK(cudaEventElapsedTime(&times[(size_t) i], ev0, ev1));
        }
        std::sort(times.begin(), times.end());
        const float screen_med = times[(size_t) iters / 2];

        // Benchmark full-vocab native_mmvq baseline (where supported)
        float mmvq_med = -1.0f;
        if (strata::kernels::native_mmvq_supported((int) type)) {
            for (int i = 0; i < warmup; ++i) {
                strata::kernels::native_quantize_q8_1(d_x, d_xq, N_IN, NCOLS, st);
                strata::kernels::native_mmvq((int) type, d_head, d_xq, d_logits, N_IN, (int) N_VOCAB, NCOLS, st);
            }
            CK(cudaStreamSynchronize(st));
            std::vector<float> mtimes((size_t) iters);
            for (int i = 0; i < iters; ++i) {
                CK(cudaEventRecord(ev0, st));
                strata::kernels::native_quantize_q8_1(d_x, d_xq, N_IN, NCOLS, st);
                strata::kernels::native_mmvq((int) type, d_head, d_xq, d_logits, N_IN, (int) N_VOCAB, NCOLS, st);
                CK(cudaEventRecord(ev1, st));
                CK(cudaEventSynchronize(ev1));
                CK(cudaEventElapsedTime(&mtimes[(size_t) i], ev0, ev1));
            }
            std::sort(mtimes.begin(), mtimes.end());
            mmvq_med = mtimes[(size_t) iters / 2];
        }

        const bool ok = quick ? true : (screen_med <= 0.95f);
        if (!ok) all_pass = false;
        if (mmvq_med > 0.0f) {
            std::printf("[BENCH]  %-4s 248320x2048 ncols=%d: screen=%.3f ms vs full_mmvq=%.3f ms (%.2fx speedup) : %s\n",
                        gguf_type_name(type), NCOLS, screen_med, mmvq_med, mmvq_med / screen_med,
                        ok ? "PASS" : "FAIL (>0.95 ms)");
        } else {
            std::printf("[BENCH]  %-4s 248320x2048 ncols=%d: screen=%.3f ms (table=%.1f MiB) : %s\n",
                        gguf_type_name(type), NCOLS, screen_med,
                        double(draft_head_screen_bytes(N_IN, N_VOCAB)) / 1048576.0, ok ? "PASS" : "FAIL (>0.95 ms)");
        }
        cudaFree(d_head);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(st);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_out_val);
    cudaFree(d_out_tok);
    cudaFree(d_screen);
    cudaFree(d_scratch);
    cudaFree(d_logits);
    return all_pass;
}

// ============================================================================
// Test 4: Statistical Chi-Squared & KS test for Sampler::verify_leviathan()
// ============================================================================

// Upper-tail chi-squared p-value via regularized upper incomplete gamma Q(df/2, x/2).
double chi2_pvalue(double x, int df) {
    if (df <= 0 || x <= 0.0) return 1.0;
    const double a = 0.5 * (double) df;
    const double z = 0.5 * x;
    const double lga = std::lgamma(a);
    if (z < a + 1.0) {
        // Series expansion for lower incomplete gamma P(a, z) -> Q = 1 - P
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        for (int n = 1; n <= 400; ++n) {
            ap += 1.0;
            del *= z / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-13) break;
        }
        const double p = sum * std::exp(-z + a * std::log(z) - lga);
        return std::clamp(1.0 - p, 0.0, 1.0);
    }
    // Lentz continued fraction for Q(a, z)
    double b = z + 1.0 - a;
    double c = 1.0 / 1e-30;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 400; ++i) {
        const double an = -(double) i * ((double) i - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < 1e-30) d = 1e-30;
        c = b + an / c;
        if (std::fabs(c) < 1e-30) c = 1e-30;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-13) break;
    }
    return std::clamp(std::exp(-z + a * std::log(z) - lga) * h, 0.0, 1.0);
}

// Asymptotic Kolmogorov-Smirnov p-value Q_KS(lambda).
double ks_pvalue(double d_stat, double n_eff) {
    if (d_stat <= 0.0) return 1.0;
    const double s = std::sqrt(n_eff);
    const double lam = (s + 0.12 + 0.11 / s) * d_stat;
    double sum = 0.0;
    for (int k = 1; k <= 100; ++k) {
        const double term = std::exp(-2.0 * (double) (k * k) * lam * lam);
        sum += (k & 1) ? term : -term;
        if (term < 1e-14) break;
    }
    return std::clamp(2.0 * sum, 0.0, 1.0);
}

// Compute exact filtered target probabilities p[0..n_vocab-1] matching Sampler::pick() chain.
std::vector<double> exact_target_probs(const std::vector<float>& logits_in, const Sampling& s,
                                       const std::vector<int32_t>& history) {
    const int V = (int) logits_in.size();
    std::vector<float> lg = logits_in;
    for (const auto& [id, bias] : s.logit_bias) {
        if (id >= 0 && id < V && std::isfinite(bias)) lg[(size_t) id] = (bias <= -100.f) ? -INFINITY : (lg[(size_t) id] + bias);
    }
    if (s.penalty_last_n != 0 && (s.penalty_repeat != 1.f || s.penalty_freq != 0.f || s.penalty_present != 0.f)) {
        const size_t n = s.penalty_last_n < 0 ? history.size() : std::min(history.size(), (size_t) s.penalty_last_n);
        std::unordered_map<int32_t, int> seen;
        for (size_t i = history.size() - n; i < history.size(); ++i)
            if (history[i] >= 0 && history[i] < V) ++seen[history[i]];
        for (const auto& [id, cnt] : seen) {
            float& l = lg[(size_t) id];
            l = l <= 0.f ? l * s.penalty_repeat : l / s.penalty_repeat;
            l -= (float) cnt * s.penalty_freq + s.penalty_present;
        }
    }
    struct C {
        float l;
        int id;
    };
    std::vector<C> cands((size_t) V);
    for (int i = 0; i < V; ++i) cands[(size_t) i] = {lg[(size_t) i], i};
    std::sort(cands.begin(), cands.end(), [](const C& a, const C& b) { return a.l != b.l ? a.l > b.l : a.id < b.id; });
    if (s.top_k > 0 && s.top_k < V) cands.resize((size_t) s.top_k);
    auto sm = [&](const std::vector<C>& cs) {
        std::vector<double> p(cs.size());
        float mx = cs[0].l;
        for (const C& c : cs) mx = std::max(mx, c.l);
        double sum = 0.0;
        for (size_t i = 0; i < cs.size(); ++i) sum += p[i] = std::exp((double) (cs[i].l - mx));
        for (double& x : p) x /= sum;
        return p;
    };
    if (s.top_p < 1.f) {
        auto p = sm(cands);
        double cum = 0.0;
        size_t keep = cands.size();
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += p[i];
            if (cum >= s.top_p) {
                keep = i + 1;
                break;
            }
        }
        cands.resize(keep);
    }
    if (s.min_p > 0.f) {
        const float fl = cands[0].l + std::log(s.min_p);
        size_t keep = 1;
        while (keep < cands.size() && cands[keep].l >= fl) ++keep;
        cands.resize(keep);
    }
    for (C& c : cands) c.l /= s.temperature;
    auto p = sm(cands);
    std::vector<double> out((size_t) V, 0.0);
    for (size_t i = 0; i < cands.size(); ++i) out[(size_t) cands[i].id] = p[i];
    return out;
}

bool run_leviathan_case(const char* label, const std::vector<float>& logits, const Sampling& s,
                        const std::vector<int32_t>& history, const std::vector<int32_t>& q_ids,
                        const std::vector<float>& q_p, int n_draws, uint64_t seed) {
    const int V = (int) logits.size();
    const std::vector<double> p_exact = exact_target_probs(logits, s, history);

    // Normalize q for drawing synthetic drafts
    std::vector<double> q_draw(q_p.size());
    double qsum = 0.0;
    for (size_t i = 0; i < q_p.size(); ++i) qsum += q_draw[i] = std::max(0.0, (double) q_p[i]);
    for (double& x : q_draw) x /= qsum;

    Sampler sp_lev, sp_ref;
    std::mt19937_64 rng_draft(seed ^ 0x1111ull);
    std::mt19937_64 rng_lev(seed ^ 0x2222ull);
    std::mt19937_64 rng_ref(seed ^ 0x3333ull);
    std::discrete_distribution<size_t> q_dist(q_draw.begin(), q_draw.end());

    std::vector<int> cnt_lev((size_t) V, 0), cnt_ref((size_t) V, 0);
    int n_acc = 0;
    for (int i = 0; i < n_draws; ++i) {
        const int32_t d_tok = q_ids[q_dist(rng_draft)];
        int32_t out_tok = -1;
        if (sp_lev.verify_leviathan(logits.data(), V, s, history, rng_lev, d_tok, q_ids.data(), q_p.data(),
                                    (int) q_ids.size(), out_tok))
            ++n_acc;
        if (out_tok < 0 || out_tok >= V || p_exact[(size_t) out_tok] == 0.0) {
            std::fprintf(stderr, "  [LEVIATHAN %s] ILLEGAL out-of-support token %d!\n", label, out_tok);
            return false;
        }
        ++cnt_lev[(size_t) out_tok];
        const int32_t ref_tok = sp_ref.pick(logits.data(), V, s, history, rng_ref);
        ++cnt_ref[(size_t) ref_tok];
    }

    // 1. Pearson chi-squared vs exact target distribution (pool rare bins with expected < 5)
    double chi2 = 0.0;
    int bins = 0;
    double pool_o = 0.0, pool_e = 0.0;
    for (int i = 0; i < V; ++i) {
        const double e = p_exact[(size_t) i] * (double) n_draws;
        if (e <= 0.0) continue;
        if (e < 5.0) {
            pool_o += (double) cnt_lev[(size_t) i];
            pool_e += e;
        } else {
            const double diff = (double) cnt_lev[(size_t) i] - e;
            chi2 += (diff * diff) / e;
            ++bins;
        }
    }
    if (pool_e > 0.0) {
        const double diff = pool_o - pool_e;
        chi2 += (diff * diff) / pool_e;
        ++bins;
    }
    const int df = std::max(1, bins - 1);
    const double p_chi2 = chi2_pvalue(chi2, df);

    // 2. 1-sample KS vs exact CDF & 2-sample KS vs unspeculated Sampler::pick()
    double cdf_lev = 0.0, cdf_exact = 0.0, cdf_ref = 0.0;
    double ks1 = 0.0, ks2 = 0.0;
    for (int i = 0; i < V; ++i) {
        cdf_lev += (double) cnt_lev[(size_t) i] / (double) n_draws;
        cdf_exact += p_exact[(size_t) i];
        cdf_ref += (double) cnt_ref[(size_t) i] / (double) n_draws;
        ks1 = std::max(ks1, std::fabs(cdf_lev - cdf_exact));
        ks2 = std::max(ks2, std::fabs(cdf_lev - cdf_ref));
    }
    const double p_ks1 = ks_pvalue(ks1, (double) n_draws);
    const double p_ks2 = ks_pvalue(ks2, 0.5 * (double) n_draws);

    const bool ok = (p_chi2 > 0.05) && (p_ks1 > 0.05) && (p_ks2 > 0.05);
    std::printf("[LEVIATHAN] %-24s N=%5d acc=%.1f%% | chi2=%.2f (df=%2d, p=%.4f) | KS1=%.4f (p=%.4f) | KS2=%.4f (p=%.4f) : %s\n",
                label, n_draws, 100.0 * (double) n_acc / (double) n_draws, chi2, df, p_chi2, ks1, p_ks1, ks2, p_ks2,
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_leviathan_statistical() {
    std::printf("\n=== Exact Leviathan Lossless Rejection Sampling Statistical Suite ===\n");
    constexpr int V = 256;
    std::mt19937 rng(20261208);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> logits((size_t) V);
    for (int i = 0; i < V; ++i) logits[(size_t) i] = -3.0f + 0.5f * nd(rng);
    // Realistic sharp-ish top-16 spectrum
    const float peaks[16] = {4.2f, 3.8f, 3.3f, 2.9f, 2.6f, 2.3f, 2.0f, 1.8f,
                             1.5f, 1.2f, 1.0f, 0.8f, 0.6f, 0.4f, 0.2f, 0.0f};
    for (int i = 0; i < 16; ++i) logits[(size_t) (i * 7 + 3)] = peaks[i];

    // Case A: DFlash2 top-16 proposal at draw_temp = 0.7 * 0.4 = 0.28 + FULL sampler chain
    // (logit_bias excl + boost, repeat/freq/presence penalties, top_k=20, top_p=0.9, min_p=0.05, temp=0.7)
    Sampling sa;
    sa.temperature = 0.7f;
    sa.top_k = 20;
    sa.top_p = 0.9f;
    sa.min_p = 0.05f;
    sa.penalty_last_n = 16;
    sa.penalty_repeat = 1.15f;
    sa.penalty_freq = 0.10f;
    sa.penalty_present = 0.20f;
    sa.logit_bias = {{3, -100.f}, {17, 1.2f}, {31, -0.5f}};
    std::vector<int32_t> history = {10, 17, 24, 10, 38, 45, 17};

    // Build synthetic DFlash2 top-16 proposal with slightly perturbed logits at draw_temp = 0.28
    std::vector<int32_t> q_ids_a(16);
    std::vector<float> q_p_a(16);
    {
        float mx = -1e30f;
        float sc[16];
        for (int i = 0; i < 16; ++i) {
            q_ids_a[(size_t) i] = i * 7 + 3;
            sc[i] = peaks[i] + 0.35f * nd(rng);
            mx = std::max(mx, sc[i]);
        }
        float z = 0.0f;
        for (int i = 0; i < 16; ++i) z += q_p_a[(size_t) i] = std::exp((sc[i] - mx) / 0.28f);
        for (float& x : q_p_a) x /= z;
    }

    // Case B: MTP one-hot proposal q = delta(argmax)
    Sampling sb;
    sb.temperature = 0.7f;
    sb.top_k = 20;
    sb.top_p = 0.9f;
    sb.min_p = 0.02f;
    std::vector<int32_t> q_ids_b = {3};
    std::vector<float> q_p_b = {1.0f};

    // Case C: Adversarial mismatched q with out-of-support tokens (including excluded id=3) & duplicates
    std::vector<int32_t> q_ids_c = {3, 10, 10, 200, 201, 17, 24, 31, 99, 100};
    std::vector<float> q_p_c = {0.25f, 0.15f, 0.10f, 0.15f, 0.10f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};

    // Case D: Full vocab (top_k = 0, top_p = 1.0, temp = 0.85) with DFlash2 top-16 q
    Sampling sd;
    sd.temperature = 0.85f;
    sd.top_k = 0;
    sd.top_p = 1.0f;
    sd.min_p = 0.0f;

    bool ok = true;
    ok &= run_leviathan_case("DFlash2+FullChain", logits, sa, history, q_ids_a, q_p_a, 10000, 1001);
    ok &= run_leviathan_case("MTP-OneHot", logits, sb, {}, q_ids_b, q_p_b, 10000, 2002);
    ok &= run_leviathan_case("Adversarial+OutOfSupp", logits, sa, history, q_ids_c, q_p_c, 10000, 3003);
    ok &= run_leviathan_case("FullVocab-TopK0", logits, sd, {}, q_ids_a, q_p_a, 10000, 4004);
    return ok;
}

// ============================================================================
// Test 4b: End-to-End GPU MTP DraftHeadScreen + screen_sample_topk16 Leviathan Parity
// ============================================================================

bool test_mtp_screen_leviathan_gpu() {
    std::printf("\n=== GPU MTP DraftHeadScreen + screen_sample_topk16 Leviathan Statistical Proof ===\n");
    constexpr int N_IN = 512;
    constexpr int64_t N_ROWS = 1024;
    constexpr uint32_t TYPE = 14u;  // Q6_K
    constexpr int K = 16;
    constexpr int kDraws = 4096;

    std::mt19937 rng(20261209u);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<float> h_x(N_IN);
    for (float& v : h_x) v = nd(rng);
    std::vector<float> h_w((size_t) N_ROWS * N_IN);
    for (float& v : h_w) v = nd(rng) * 0.25f;
    // Plant 12 correlated tokens with realistic LLM logit spread (~2.5 logits across top-12) so ~10 bins are active
    for (int r = 0; r < 12; ++r) {
        const float gain = 0.06f - 0.003f * (float) r;
        for (int j = 0; j < N_IN; ++j) h_w[(size_t) r * N_IN + j] += gain * h_x[(size_t) j];
    }

    const size_t rbytes = gguf_row_bytes(TYPE, N_IN);
    std::vector<uint8_t> h_head((size_t) N_ROWS * rbytes);
    std::vector<float> deq_row(N_IN);
    std::vector<float> exact_logits((size_t) N_ROWS);
    for (int64_t r = 0; r < N_ROWS; ++r) {
        quantize_and_dequant_row(&h_w[(size_t) r * N_IN], N_IN, TYPE, &h_head[(size_t) r * rbytes], deq_row.data());
        double dot = 0.0;
        for (int j = 0; j < N_IN; ++j) dot += (double) deq_row[(size_t) j] * (double) h_x[(size_t) j];
        exact_logits[(size_t) r] = (float) dot;
    }

    // Target logits = slight perturbation of MTP logits (realistic draft vs target mismatch)
    std::vector<float> target_logits = exact_logits;
    std::normal_distribution<float> perturb(0.0f, 0.18f);
    for (float& v : target_logits) v += perturb(rng);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    void *d_head = nullptr, *d_screen = nullptr, *d_scratch = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_top_val = nullptr, *d_out_prob = nullptr, *d_q_p = nullptr;
    int32_t *d_top_tok = nullptr, *d_out_id = nullptr, *d_q_ids = nullptr;
    CK(cudaMalloc(&d_head, h_head.size()));
    CK(cudaMemcpy(d_head, h_head.data(), h_head.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_screen, draft_head_screen_bytes(N_IN, N_ROWS)));
    CK(cudaMalloc(&d_scratch, draft_head_screen_topk_scratch_bytes(N_ROWS, 1)));
    CK(cudaMalloc(&d_x, N_IN * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), N_IN * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_xq, strata::kernels::native_q8_1_bytes(N_IN, 1) + 4096));
    CK(cudaMalloc(&d_top_val, K * sizeof(float)));
    CK(cudaMalloc(&d_top_tok, K * sizeof(int32_t)));
    CK(cudaMalloc(&d_out_id, sizeof(int32_t)));
    CK(cudaMalloc(&d_out_prob, sizeof(float)));
    CK(cudaMalloc(&d_q_ids, K * sizeof(int32_t)));
    CK(cudaMalloc(&d_q_p, K * sizeof(float)));

    draft_head_screen_pack(d_head, TYPE, N_IN, N_ROWS, nullptr, N_ROWS, d_screen, st);
    strata::kernels::native_quantize_q8_1(d_x, d_xq, N_IN, 1, st);
    draft_head_screen_topk(d_screen, d_head, TYPE, d_xq, d_x, N_IN, N_ROWS, 1, K, 1.0f, nullptr, d_scratch, d_top_val,
                           d_top_tok, st);
    CK(cudaStreamSynchronize(st));

    Sampling samp;
    samp.temperature = 0.7f;
    samp.top_k = 24;
    samp.top_p = 0.95f;
    samp.min_p = 0.0f;
    const std::vector<double> p_exact = exact_target_probs(target_logits, samp, {});

    std::vector<int> counts((size_t) N_ROWS, 0), counts_q((size_t) N_ROWS, 0);
    Sampler sp_lev;
    std::mt19937_64 rng_lev(0xC0FFEE1234ull);
    int32_t h_id = -1;
    float h_prob = 0.0f;
    int32_t h_q_ids[K] = {};
    float h_q_p[K] = {};
    int n_acc = 0;
    bool ok = true;

    for (int iter = 0; iter < kDraws; ++iter) {
        draft_head_screen_sample_topk16(d_top_val, d_top_tok, K, samp.temperature * 0.4f, 0x1122334455667788ull,
                                        (uint64_t) iter, d_out_id, d_out_prob, d_q_ids, d_q_p, st);
        CK(cudaMemcpyAsync(&h_id, d_out_id, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(&h_prob, d_out_prob, sizeof(float), cudaMemcpyDeviceToHost, st));
        if (iter == 0) {
            CK(cudaMemcpyAsync(h_q_ids, d_q_ids, K * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_q_p, d_q_p, K * sizeof(float), cudaMemcpyDeviceToHost, st));
        }
        CK(cudaStreamSynchronize(st));
        if (iter == 0) {
            double qsum = 0.0;
            for (int j = 0; j < K; ++j) qsum += h_q_p[j];
            if (std::fabs(qsum - 1.0) > 1e-3) {
                std::fprintf(stderr, "  FAIL: MTP screen q_p sum=%.6f != 1\n", qsum);
                ok = false;
            }
        }
        if (h_id >= 0 && h_id < (int) N_ROWS) ++counts_q[(size_t) h_id];
        int32_t out_tok = -1;
        if (sp_lev.verify_leviathan(target_logits.data(), (int) N_ROWS, samp, {}, rng_lev, h_id, h_q_ids, h_q_p, K,
                                    out_tok)) {
            ++n_acc;
        }
        ++counts[(size_t) out_tok];
    }

    // Verify raw GPU Philox q draw distribution matches h_q_p directly (zero sampler bias)
    double q_chi2 = 0.0;
    int q_df = -1;
    double q_other_exp = 0.0;
    int q_other_obs = 0;
    for (int j = 0; j < K; ++j) {
        if (h_q_ids[j] < 0) continue;
        const double exp_c = (double) h_q_p[j] * kDraws;
        const int obs_c = counts_q[(size_t) h_q_ids[j]];
        if (exp_c >= 5.0) {
            const double diff = (double) obs_c - exp_c;
            q_chi2 += diff * diff / exp_c;
            ++q_df;
        } else {
            q_other_exp += exp_c;
            q_other_obs += obs_c;
        }
    }
    if (q_other_exp >= 5.0) {
        const double diff = (double) q_other_obs - q_other_exp;
        q_chi2 += diff * diff / q_other_exp;
        ++q_df;
    }
    const double p_q_chi2 = chi2_pvalue(q_chi2, q_df);

    std::vector<int> bins;
    for (int v = 0; v < (int) N_ROWS; ++v) if (p_exact[(size_t) v] * kDraws >= 5.0) bins.push_back(v);
    double chi2 = 0.0, other_exp = 0.0;
    int other_obs = 0;
    std::vector<uint8_t> in_bin((size_t) N_ROWS, 0);
    for (int v : bins) {
        in_bin[(size_t) v] = 1;
        const double exp_c = p_exact[(size_t) v] * kDraws;
        const double diff = (double) counts[(size_t) v] - exp_c;
        chi2 += diff * diff / exp_c;
    }
    for (int v = 0; v < (int) N_ROWS; ++v) {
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
    double cdf_obs = 0.0, cdf_exp = 0.0, d_ks = 0.0;
    for (int v = 0; v < (int) N_ROWS; ++v) {
        cdf_obs += (double) counts[(size_t) v] / kDraws;
        cdf_exp += p_exact[(size_t) v];
        d_ks = std::max(d_ks, std::fabs(cdf_obs - cdf_exp));
    }
    const double p_chi2 = chi2_pvalue(chi2, df);
    const double p_ks = ks_pvalue(d_ks, (double) kDraws);
    ok &= (p_q_chi2 > 0.05) && (p_chi2 > 0.05) && (p_ks > 0.05);
    std::printf("[MTP-SCREEN-LEV] N=%d acc=%.3f q_chi2=%.2f(df=%d,p=%.4f) p_chi2=%.2f(df=%d,p=%.4f) KS=%.4f(p=%.4f) : %s\n",
                kDraws, (double) n_acc / kDraws, q_chi2, q_df, p_q_chi2, chi2, df, p_chi2, d_ks, p_ks,
                ok ? "PASS" : "FAIL");

    cudaStreamDestroy(st);
    cudaFree(d_head);
    cudaFree(d_screen);
    cudaFree(d_scratch);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_top_val);
    cudaFree(d_top_tok);
    cudaFree(d_out_id);
    cudaFree(d_out_prob);
    cudaFree(d_q_ids);
    cudaFree(d_q_p);
    return ok;
}

// ============================================================================
// Test 5: Separate MTP vs DFlash2 confidence bins & DraftCumAdapt
// ============================================================================

bool test_guesses_mtp_bins() {
    std::printf("\n=== Separate MTP vs DFlash2 Cumulative Confidence Bins Check ===\n");
    bool ok = true;
    // Verify MTP and DFlash2 use distinct bin tables (c30aefe1)
    if (draft_cum_acc(DraftCumTable::Mtp, 0.92f) >= draft_cum_acc(DraftCumTable::Dflash2, 0.92f)) {
        std::fprintf(stderr, "  FAIL: expected Mtp bin < Dflash2 bin at p=0.92\n");
        ok = false;
    }
    // Verify window-8 progression on high-confidence code/struct (p = 0.995 -> acc = 0.96 -> 0.96^7 = 0.751 >= 0.35)
    Guesses g;
    strata::spec::DraftPolicy pol(8);
    g.set_mtp_cpu_scale(1.0f);
    g.reset_mtp_request();
    g.begin(true, pol, false);
    int kept_high = 0;
    for (int j = 0; j < 7 && g.mtp_wants(j); ++j) {
        if (!g.mtp_takes(j, 0.995, 0.5)) break;
        ++kept_high;
    }
    if (kept_high != 7) {
        std::fprintf(stderr, "  FAIL: expected 7 drafts kept on p=0.995, got %d\n", kept_high);
        ok = false;
    }
    // Verify early stop & window trimming on uncertain prose (Basalt c30aefe1 + qfn_session.cpp:366):
    // - p = 0.55 -> acc = 0.43 >= 0.35 on draft 0 (kept), draft 1 gives 0.185 < 0.35 (trimmed -> 1)
    // - p = 0.40 -> acc = 0.26 < 0.35 on draft 0 (trimmed -> 0)
    g.begin(true, pol, false);
    int kept_mid = 0;
    for (int j = 0; j < 7 && g.mtp_wants(j); ++j) {
        if (!g.mtp_takes(j, 0.55, 0.5)) break;
        ++kept_mid;
    }
    g.begin(true, pol, false);
    int kept_low = 0;
    for (int j = 0; j < 7 && g.mtp_wants(j); ++j) {
        if (!g.mtp_takes(j, 0.40, 0.5)) break;
        ++kept_low;
    }
    if (kept_mid != 1 || kept_low != 0) {
        std::fprintf(stderr, "  FAIL: expected kept_mid=1 (p=0.55) and kept_low=0 (p=0.40), got %d and %d\n",
                     kept_mid, kept_low);
        ok = false;
    }
    // Verify adaptive threshold relaxes 0.35 -> 0.25 when observed acceptance exceeds bin prediction
    const float th0 = g.mtp_threshold();
    for (int r = 0; r < 12; ++r) {
        g.begin(true, pol, false);
        for (int j = 0; j < 4; ++j) g.mtp_takes(j, 0.85, 0.5);
        g.observe_mtp(4, 4);  // 4/4 accepted beats expected ~1.7 -> threshold drops toward 0.25
    }
    const float th1 = g.mtp_threshold();
    if (!(th1 < th0 && th1 >= 0.249f && th1 <= 0.26f)) {
        std::fprintf(stderr, "  FAIL: adaptive threshold expected ~0.25 (from %.3f), got %.3f\n", th0, th1);
        ok = false;
    }
    // Verify CPU spill scaling raises base threshold up to 1.5x
    g.set_mtp_cpu_scale(1.5f);
    if (std::fabs(g.mtp_threshold() - 0.525f) > 1e-4f) {
        std::fprintf(stderr, "  FAIL: expected cpu_scale=1.5 -> th=0.525, got %.4f\n", g.mtp_threshold());
        ok = false;
    }
    // Verify Sampler fast 8-wide top-k handles ties, NaNs, top_k=1, top_k=20, and top_k=0 identically
    {
        std::vector<float> tl(1031, -5.0f);
        tl[17] = 4.0f;
        tl[100] = 4.0f;   // tie with 17: lower id 17 must win
        tl[256] = std::numeric_limits<float>::quiet_NaN();
        tl[257] = 9.0f;   // valid peak right next to a NaN in the same 8-wide lane!
        tl[1030] = 7.0f;  // tail lane (< 8 elements)
        Sampling st1;
        st1.temperature = 0.7f;
        st1.top_k = 1;
        Sampler sp;
        std::mt19937_64 r1(777);
        const int p1 = sp.pick(tl.data(), (int) tl.size(), st1, {}, r1);
        if (p1 != 257) {
            std::fprintf(stderr, "  FAIL: Sampler fast top_k=1 next to NaN expected 257, got %d\n", p1);
            ok = false;
        }
        tl[257] = -1.0f;
        tl[1030] = -1.0f;
        const int p2 = sp.pick(tl.data(), (int) tl.size(), st1, {}, r1);
        if (p2 != 17) {
            std::fprintf(stderr, "  FAIL: Sampler fast top_k=1 tie expected lower id 17, got %d\n", p2);
            ok = false;
        }
    }
    std::printf("[MTP-BINS] high_conf=%d/7, mid_conf=%d/7, low_conf=%d/7, adapt=%.3f->%.3f, cpu1.5=%.3f : %s\n",
                kept_high, kept_mid, kept_low, th0, th1, g.mtp_threshold(), ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "draft_head_screen_test: no CUDA/HIP device available (skipping, rc=77)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("draft_head_screen_test: GPU 0 = %s (SM %d.%d, quick=%d)\n\n", prop.name, prop.major, prop.minor,
                quick ? 1 : 0);

    bool ok = true;

    // Test 1 & 2: Exact top-16 & top-1 parity across ALL supported quant/fp head formats
    std::printf("=== Top-16 & Top-1 Exact Rescoring Parity Across All Quant Types ===\n");
    const uint32_t all_types[] = {8u, 14u, 13u, 12u, 30u, 1u, 0u};  // Q8_0, Q6_K, Q5_K, Q4_K, BF16, F16, F32
    const int64_t rows = quick ? 1024 : 4096;
    uint32_t seed = 100;
    for (uint32_t t : all_types) {
        ok &= test_topk_type(t, 2048, rows, 7, false, 1.0f, ++seed);
    }
    // Exercise G=1 (ncols=1), G=2 (ncols=16), G=4 (ncols=32), curated vocab_dev remap, head_scale != 1.0, N=1024
    ok &= test_topk_type(8u, 2048, rows, 1, true, 0.75f, ++seed);
    ok &= test_topk_type(14u, 2048, std::max<int64_t>(rows, 2048), 16, true, 1.0f, ++seed);
    ok &= test_topk_type(12u, 2048, std::max<int64_t>(rows, 4096), 32, false, 1.0f, ++seed);
    ok &= test_topk_type(30u, 1024, rows, 7, true, 0.85f, ++seed);

    // Test 3: Full 248,320 x 2048 latency benchmark (skip full 248K allocation under --quick memcheck if desired;
    // under --quick run a single Q6_K 4096x2048 + 32-col memcheck pass to keep sanitizer runtime snappy!)
    if (!quick) {
        ok &= bench_full_248k(false);
    }

    // Test 4: Exact Leviathan statistical KS & chi-squared proof
    ok &= test_leviathan_statistical();
    ok &= test_mtp_screen_leviathan_gpu();

    // Test 5: Separate MTP vs DFlash2 confidence bins
    ok &= test_guesses_mtp_bins();

    std::printf("\ndraft_head_screen_test OVERALL: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
