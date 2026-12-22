// src/poly/draft_head_screen.cu - Universal Multi-Column m16n8k32 INT8 TC 2-Bit Shortlist + Exact Rescoring Draft Head.
//
// Zero edits to upstream Strata core: lives strictly in engine/src/poly/ and links only strata_kernels + GPU runtime.
// Supports CUDA sm_75-sm_120 (m16n8k32 INT8 TC on sm_80+, bit-exact DP4A fallback on sm_75 and AMD HIP).
#include "draft_head_screen.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {
namespace {

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

constexpr int kWarp = 32;
constexpr uint32_t kTypeF32 = 0u;
constexpr uint32_t kTypeF16 = 1u;
constexpr uint32_t kTypeQ8_0 = 8u;
constexpr uint32_t kTypeQ4_K = 12u;
constexpr uint32_t kTypeQ5_K = 13u;
constexpr uint32_t kTypeQ6_K = 14u;
constexpr uint32_t kTypeBF16 = 30u;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

__host__ __device__ inline int64_t screen_tiles(int64_t n_rows) { return (n_rows + 31) / 32; }
__host__ __device__ constexpr int screen_nw4(int n_in) { return n_in / 64; }

inline uint16_t* screen_scales_ptr(void* screen, int64_t n_rows, int n_in) {
    return reinterpret_cast<uint16_t*>(static_cast<char*>(screen) +
                                       (size_t) screen_tiles(n_rows) * (size_t) screen_nw4(n_in) * 32u * 16u);
}

inline const uint32_t* screen_scales_u32(const void* screen, int64_t n_rows, int n_in) {
    return reinterpret_cast<const uint32_t*>(static_cast<const char*>(screen) +
                                             (size_t) screen_tiles(n_rows) * (size_t) screen_nw4(n_in) * 32u * 16u);
}

template <typename T>
__device__ __forceinline__ T sc_ldg(const T* p) {
#if defined(__HIPCC__)
    return *p;
#else
    return __ldg(p);
#endif
}

template <typename T>
__device__ __forceinline__ T sc_ldcs(const T* p) {
#if defined(__HIPCC__)
    return *p;
#else
    return __ldcs(p);
#endif
}

template <typename T>
__device__ __forceinline__ T sc_ldcg(const T* p) {
#if defined(__HIPCC__)
    return *p;
#else
    return __ldcg(p);
#endif
}

__device__ __forceinline__ float sc_bf16f(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }

__device__ __forceinline__ float sc_warp_sum(float x) {
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}

__device__ __forceinline__ float sc_warp_max(float x) {
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, offset));
    return x;
}

__device__ __forceinline__ void sc_k4_scale_min(int sub, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (sub < 4) {
        d = q[sub] & 63u;
        m = q[sub + 4] & 63u;
    } else {
        d = (q[sub + 4] & 0x0Fu) | ((q[sub - 4] >> 6) << 4);
        m = (q[sub + 4] >> 4) | ((q[sub] >> 6) << 4);
    }
}

__device__ __forceinline__ float sc_load_f16_unaligned(const uint8_t* p) {
    const uint16_t bits = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
    return __half2float(__ushort_as_half(bits));
}

// ============================================================================
// Dequantize one 32-weight group `g` of `src_row` for packing (all head types)
// ============================================================================

template <int N_IN, uint32_t TYPE>
__device__ __forceinline__ void dequant_group32(const uint8_t* __restrict__ head, int64_t src_row, int g, float* w) {
    if constexpr (TYPE == kTypeF32) {
        const float* p = reinterpret_cast<const float*>(head) + src_row * N_IN + g * 32;
#pragma unroll
        for (int l = 0; l < 32; ++l) w[l] = p[l];
    } else if constexpr (TYPE == kTypeF16) {
        const __half* p = reinterpret_cast<const __half*>(head) + src_row * N_IN + g * 32;
#pragma unroll
        for (int l = 0; l < 32; ++l) w[l] = __half2float(p[l]);
    } else if constexpr (TYPE == kTypeBF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(head) + src_row * N_IN + g * 32;
#pragma unroll
        for (int l = 0; l < 32; ++l) w[l] = sc_bf16f(p[l]);
    } else if constexpr (TYPE == kTypeQ8_0) {
        constexpr int NB = N_IN / 32;
        const uint8_t* blk = head + ((size_t) src_row * NB + (size_t) g) * 34u;
        const float d = sc_load_f16_unaligned(blk);
#pragma unroll
        for (int l = 0; l < 32; ++l) w[l] = d * (float) (int8_t) blk[2 + l];
    } else if constexpr (TYPE == kTypeQ4_K) {
        constexpr int NSB = N_IN / 256;
        const int sb = g >> 3, sub = g & 7;
        const uint8_t* blk = head + ((size_t) src_row * NSB + (size_t) sb) * 144u;
        const float d = sc_load_f16_unaligned(blk);
        const float dmin = sc_load_f16_unaligned(blk + 2);
        uint8_t s0, m0;
        sc_k4_scale_min(sub, blk + 4, s0, m0);
        const float ds = d * (float) s0;
        const float dm = dmin * (float) m0;
        const uint8_t* qs = blk + 16 + 32 * (sub >> 1);
        const int shift = (sub & 1) ? 4 : 0;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int qv = (qs[l] >> shift) & 15;
            w[l] = ds * (float) qv - dm;
        }
    } else if constexpr (TYPE == kTypeQ5_K) {
        constexpr int NSB = N_IN / 256;
        const int sb = g >> 3, sub = g & 7;
        const uint8_t* blk = head + ((size_t) src_row * NSB + (size_t) sb) * 176u;
        const float d = sc_load_f16_unaligned(blk);
        const float dmin = sc_load_f16_unaligned(blk + 2);
        uint8_t s0, m0;
        sc_k4_scale_min(sub, blk + 4, s0, m0);
        const float ds = d * (float) s0;
        const float dm = dmin * (float) m0;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48 + 32 * (sub >> 1);
        const int shift = (sub & 1) ? 4 : 0;
        const uint8_t hmask = (uint8_t) (1u << sub);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int qv = ((qs[l] >> shift) & 15) + ((qh[l] & hmask) ? 16 : 0);
            w[l] = ds * (float) qv - dm;
        }
    } else if constexpr (TYPE == kTypeQ6_K) {
        constexpr int NSB = N_IN / 256;
        const int sb = g >> 3, sub = g & 7;
        const int half = sub >> 2, quad = sub & 3;
        const uint8_t* blk = head + ((size_t) src_row * NSB + (size_t) sb) * 210u;
        const float d = sc_load_f16_unaligned(blk + 208);
        const uint8_t* ql = blk + half * 64 + ((quad & 1) ? 32 : 0);
        const uint8_t* qh = blk + 128 + half * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
        const int lshift = (quad & 2) ? 4 : 0;
        const int hshift = 2 * quad;
        const float d0 = d * (float) sc[2 * quad + 0];
        const float d1 = d * (float) sc[2 * quad + 1];
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int q = (((ql[l] >> lshift) & 0xF) | (((qh[l] >> hshift) & 3) << 4)) - 32;
            w[l] = (l < 16 ? d0 : d1) * (float) q;
        }
    }
}

// ============================================================================
// 2-bit bit-plane packing (exact layout of Basalt head_proxy.cuh + zero-block guard)
// ============================================================================

__device__ __forceinline__ int px_level(float w, float sh) {
    if (!(sh > 0.0f)) return 0;
    return min(3, max(0, (int) floorf(w / sh + 2.0f)));
}

template <bool UNSHRINK = true>
__device__ __forceinline__ __half px_fit_group(const float* w, float& sh_out) {
    float amax = 0.0f;
#pragma unroll
    for (int l = 0; l < 32; ++l) amax = fmaxf(amax, fabsf(w[l]));
    if (!(amax > 1e-7f) || !isfinite(amax)) {
        sh_out = 0.0f;
        return __float2half(0.0f);
    }
    float best_s = amax / 1.5f;
    float best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float s = amax / 1.5f * (1.0f - 0.1f * (float) t);
        const float sh = __half2float(__float2half(s));
        if (!(sh > 0.0f)) continue;
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) px_level(w[l], sh) - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }
    __half hs = __float2half(best_s);
    const float sh = __half2float(hs);
    if (!(sh > 0.0f)) {
        sh_out = 0.0f;
        return __float2half(0.0f);
    }
    sh_out = sh;
    if constexpr (UNSHRINK) {
        float ww = 0.0f, wr = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) px_level(w[l], sh) - 1.5f) * sh;
            ww += w[l] * w[l];
            wr += w[l] * r;
        }
        if (wr > 0.0f) {
            const float ratio = ww / wr;
            if (isfinite(ratio) && ratio > 0.0f) {
                const float stretched = fminf(sh * sqrtf(ratio), 65504.0f);
                hs = __float2half(stretched);
            }
        }
    }
    return hs;
}

template <int N_IN>
__device__ __forceinline__ void px_pack_group(const float* w, int64_t row, int g, uint4* __restrict__ wq,
                                              uint16_t* __restrict__ sc) {
    constexpr int kNw4 = screen_nw4(N_IN);
    float sh = 0.0f;
    const __half hs = px_fit_group<true>(w, sh);
    const int tile = (int) (row >> 5), lane = (int) (row & 31), w4 = g >> 1, h = g & 1;
    uint32_t words[2] = {0u, 0u};
    if (sh > 0.0f) {
        for (int c = 0; c < 2; ++c)
            for (int ii = 0; ii < 4; ++ii)
                for (int bb = 0; bb < 4; ++bb)
                    words[c] |= (uint32_t) px_level(w[c * 16 + 4 * ii + bb], sh) << (8 * bb + 2 * ii);
    }
    uint32_t* wd = reinterpret_cast<uint32_t*>(wq) + (((size_t) tile * kNw4 + w4) * 32 + lane) * 4 + 2 * h;
    wd[0] = words[0];
    wd[1] = words[1];
    sc[(((size_t) tile * kNw4 + w4) * 32 + lane) * 2 + h] = __half_as_ushort(hs);
}

template <int N_IN, uint32_t TYPE>
__global__ void screen_pack_kernel(const uint8_t* __restrict__ head, int64_t src_rows,
                                   const int32_t* __restrict__ vocab_dev, int64_t out_rows, uint4* __restrict__ wq,
                                   uint16_t* __restrict__ sc) {
    constexpr int NB = N_IN / 32;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= out_rows * NB) return;
    const int64_t row = i / NB;
    const int g = (int) (i % NB);
    int64_t src_row = vocab_dev ? (int64_t) vocab_dev[row] : row;
    if (src_row < 0 || src_row >= src_rows) src_row = 0;
    float w[32];
    dequant_group32<N_IN, TYPE>(head, src_row, g, w);
    px_pack_group<N_IN>(w, row, g, wq, sc);
}

// ============================================================================
// Exact FP32 row dot product for rescoring top-128 candidates against native head
// ============================================================================

template <int N_IN, uint32_t TYPE>
__device__ __forceinline__ float rescore_row_f32(const uint8_t* __restrict__ head, int64_t src_row,
                                                 const float* __restrict__ xs, int lane) {
    float acc = 0.0f;
    if constexpr (TYPE == kTypeF32) {
        const float4* wp = reinterpret_cast<const float4*>(head + (size_t) src_row * (size_t) N_IN * 4u);
        const float4* xp = reinterpret_cast<const float4*>(xs);
        constexpr int N4 = N_IN / 4;
        for (int i = lane; i < N4; i += 32) {
            const float4 w = sc_ldg(wp + i);
            const float4 x = xp[i];
            acc = fmaf(w.x, x.x, acc);
            acc = fmaf(w.y, x.y, acc);
            acc = fmaf(w.z, x.z, acc);
            acc = fmaf(w.w, x.w, acc);
        }
    } else if constexpr (TYPE == kTypeF16) {
        const uint4* wp = reinterpret_cast<const uint4*>(head + (size_t) src_row * (size_t) N_IN * 2u);
        const float4* xp = reinterpret_cast<const float4*>(xs);
        constexpr int N8 = N_IN / 8;
        for (int i = lane; i < N8; i += 32) {
            const uint4 raw = sc_ldg(wp + i);
            const float4 xa = xp[2 * i];
            const float4 xb = xp[2 * i + 1];
            const float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            const float2 h2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
            const float2 h3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
            acc = fmaf(h0.x, xa.x, acc);
            acc = fmaf(h0.y, xa.y, acc);
            acc = fmaf(h1.x, xa.z, acc);
            acc = fmaf(h1.y, xa.w, acc);
            acc = fmaf(h2.x, xb.x, acc);
            acc = fmaf(h2.y, xb.y, acc);
            acc = fmaf(h3.x, xb.z, acc);
            acc = fmaf(h3.y, xb.w, acc);
        }
    } else if constexpr (TYPE == kTypeBF16) {
        const uint4* wp = reinterpret_cast<const uint4*>(head + (size_t) src_row * (size_t) N_IN * 2u);
        const float4* xp = reinterpret_cast<const float4*>(xs);
        constexpr int N8 = N_IN / 8;
        for (int i = lane; i < N8; i += 32) {
            const uint4 raw = sc_ldg(wp + i);
            const float4 xa = xp[2 * i];
            const float4 xb = xp[2 * i + 1];
            acc = fmaf(sc_bf16f((uint16_t) (raw.x & 0xffffu)), xa.x, acc);
            acc = fmaf(sc_bf16f((uint16_t) (raw.x >> 16)), xa.y, acc);
            acc = fmaf(sc_bf16f((uint16_t) (raw.y & 0xffffu)), xa.z, acc);
            acc = fmaf(sc_bf16f((uint16_t) (raw.y >> 16)), xa.w, acc);
            acc = fmaf(sc_bf16f((uint16_t) (raw.z & 0xffffu)), xb.x, acc);
            acc = fmaf(sc_bf16f((uint16_t) (raw.z >> 16)), xb.y, acc);
            acc = fmaf(sc_bf16f((uint16_t) (raw.w & 0xffffu)), xb.z, acc);
            acc = fmaf(sc_bf16f((uint16_t) (raw.w >> 16)), xb.w, acc);
        }
    } else if constexpr (TYPE == kTypeQ8_0) {
        constexpr int NB = N_IN / 32;
        const uint8_t* rowp = head + (size_t) src_row * (size_t) NB * 34u;
#pragma unroll 4
        for (int b = 0; b < NB; ++b) {
            const uint8_t* blk = rowp + (size_t) b * 34u;
            const float d = sc_load_f16_unaligned(blk);
            const int8_t q = (int8_t) sc_ldg(blk + 2 + lane);
            acc = fmaf(d * (float) q, xs[b * 32 + lane], acc);
        }
    } else if constexpr (TYPE == kTypeQ4_K) {
        constexpr int NSB = N_IN / 256;
        const uint8_t* rowp = head + (size_t) src_row * (size_t) NSB * 144u;
        for (int sb = 0; sb < NSB; ++sb) {
            const uint8_t* blk = rowp + (size_t) sb * 144u;
            const float d = sc_load_f16_unaligned(blk);
            const float dmin = sc_load_f16_unaligned(blk + 2);
            const float* xb = xs + sb * 256;
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                uint8_t s0, m0, s1, m1;
                sc_k4_scale_min(2 * pair, blk + 4, s0, m0);
                sc_k4_scale_min(2 * pair + 1, blk + 4, s1, m1);
                const uint8_t b = sc_ldg(blk + 16 + pair * 32 + lane);
                const float w0 = d * (float) s0 * (float) (b & 15) - dmin * (float) m0;
                const float w1 = d * (float) s1 * (float) (b >> 4) - dmin * (float) m1;
                acc = fmaf(w0, xb[(2 * pair) * 32 + lane], acc);
                acc = fmaf(w1, xb[(2 * pair + 1) * 32 + lane], acc);
            }
        }
    } else if constexpr (TYPE == kTypeQ5_K) {
        constexpr int NSB = N_IN / 256;
        const uint8_t* rowp = head + (size_t) src_row * (size_t) NSB * 176u;
        for (int sb = 0; sb < NSB; ++sb) {
            const uint8_t* blk = rowp + (size_t) sb * 176u;
            const float d = sc_load_f16_unaligned(blk);
            const float dmin = sc_load_f16_unaligned(blk + 2);
            const uint8_t qh = sc_ldg(blk + 16 + lane);
            const float* xb = xs + sb * 256;
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                uint8_t s0, m0, s1, m1;
                sc_k4_scale_min(2 * pair, blk + 4, s0, m0);
                sc_k4_scale_min(2 * pair + 1, blk + 4, s1, m1);
                const uint8_t b = sc_ldg(blk + 48 + pair * 32 + lane);
                const int q0 = (b & 15) + ((qh & (1u << (2 * pair))) ? 16 : 0);
                const int q1 = (b >> 4) + ((qh & (1u << (2 * pair + 1))) ? 16 : 0);
                const float w0 = d * (float) s0 * (float) q0 - dmin * (float) m0;
                const float w1 = d * (float) s1 * (float) q1 - dmin * (float) m1;
                acc = fmaf(w0, xb[(2 * pair) * 32 + lane], acc);
                acc = fmaf(w1, xb[(2 * pair + 1) * 32 + lane], acc);
            }
        }
    } else if constexpr (TYPE == kTypeQ6_K) {
        constexpr int NSB = N_IN / 256;
        const uint8_t* rowp = head + (size_t) src_row * (size_t) NSB * 210u;
        const int is = lane >> 4;
        for (int sb = 0; sb < NSB; ++sb) {
            const uint8_t* blk = rowp + (size_t) sb * 210u;
            const float d = sc_load_f16_unaligned(blk + 208);
            const float* xb = xs + sb * 256;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = blk + half * 64;
                const uint8_t* qh = blk + 128 + half * 32;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
                const uint8_t ql0 = sc_ldg(ql + lane);
                const uint8_t ql1 = sc_ldg(ql + 32 + lane);
                const uint8_t qhv = sc_ldg(qh + lane);
                const int q0 = ((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32;
                const int q1 = ((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32;
                const int q2 = ((ql0 >> 4) | (((qhv >> 4) & 3) << 4)) - 32;
                const int q3 = ((ql1 >> 4) | (((qhv >> 6) & 3) << 4)) - 32;
                const float* xh = xb + half * 128;
                acc = fmaf(d * (float) sc[is + 0] * (float) q0, xh[0 + lane], acc);
                acc = fmaf(d * (float) sc[is + 2] * (float) q1, xh[32 + lane], acc);
                acc = fmaf(d * (float) sc[is + 4] * (float) q2, xh[64 + lane], acc);
                acc = fmaf(d * (float) sc[is + 6] * (float) q3, xh[96 + lane], acc);
            }
        }
    }
    return sc_warp_sum(acc);
}

// ============================================================================
// Candidate selection key & MSB-first 64-bit radix select
// ============================================================================

__device__ __forceinline__ unsigned long long px_cand_key(float2 c) {
    const unsigned u = __float_as_uint(c.x);
    const unsigned o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) o << 32) | (unsigned) (0xffffffffu - (unsigned) __float_as_int(c.y));
}

template <int MAX_CAND>
struct TopShared {
    float wmax[16];
    int wcnt[16];
    int list[MAX_CAND];
    float lp[MAX_CAND];
    float ex[MAX_CAND];
    int cnt;
    int hist[256];
    unsigned long long want;
    int need;
};

template <int MAX_CAND>
__device__ __forceinline__ unsigned long long px_radix_kth(TopShared<MAX_CAND>& f, int nc, const float2* cand, float lo,
                                                           int want_k) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);
    if (tid == 0) {
        f.want = 0ull;
        f.need = want_k;
    }
    __syncthreads();
    unsigned long long mask = 0ull;
    for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < 256) f.hist[tid] = 0;
        __syncthreads();
        const unsigned long long want = f.want;
        for (int i = tid; i < nc; i += 512) {
            const float2 c = sc_ldcg(&cand[i]);
            if (!(c.x > ninf && c.x >= lo)) continue;
            const unsigned long long key = px_cand_key(c);
            if ((key & mask) == want) atomicAdd(&f.hist[(int) ((key >> shift) & 255u)], 1);
        }
        __syncthreads();
        if (warp == 0) {
            int b[8], sum = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                b[j] = f.hist[255 - 8 * lane - j];
                sum += b[j];
            }
            int incl = sum;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += v;
            }
            const int need = f.need, excl = incl - sum;
            if (excl < need && incl >= need) {
                int a = excl, j = 0;
                while (j < 7 && a + b[j] < need) a += b[j++];
                f.want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
                f.need = need - a;
            }
        }
        mask |= 255ull << shift;
        __syncthreads();
    }
    return f.want;
}

// ============================================================================
// Multi-Column 2-Bit Screening Kernel (m16n8k32 INT8 TC on sm_80+, DP4A on sm_75/HIP)
// Templated on G = 1 (<=8 cols), G = 2 (<=16 cols), G = 4 (<=32 cols) for minimal register & SMEM footprint.
// ============================================================================

template <int N_IN, int G>
__global__ void __launch_bounds__(128) screen_score_cols_kernel(const uint4* __restrict__ wq,
                                                                const uint32_t* __restrict__ sc, const Q81Block* x,
                                                                int nc, int n_rows, int64_t n_tiles, float head_scale,
                                                                float2* cand) {
    constexpr int kCols = 8 * G;
    constexpr int kNw4 = screen_nw4(N_IN), NW = kNw4 / 4, NB = N_IN / 32;
    static_assert(N_IN % 256 == 0 && NB <= 96, "rows of whole uint4 quarters, NB <= 96");
    __shared__ __align__(16) float xs[NB][kCols], xdd[NB][kCols];
    __shared__ float red[4][kCols][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float ninf = __int_as_float(0xff800000);

    int tile = (int) blockIdx.x;
    uint4 w[NW];
    uint32_t s[NW];
    if (tile < n_tiles) {
        const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
#pragma unroll
        for (int j = 0; j < NW; ++j) {  // constant weights: preload before pdl_wait()
            w[j] = sc_ldcs(wq + base + (size_t) j * 32);
            s[j] = sc_ldcs(sc + base + (size_t) j * 32);
        }
    }
    pdl_wait();
    for (int i = tid; i < nc * NB; i += 128) {
        const int c = i / NB, b = i % NB;
        const int* q = reinterpret_cast<const int*>(x[(size_t) c * NB + b].qs);
        int sum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum = STRATA_DP4A(0x01010101, q[k], sum);
        const float d8 = __low2float(x[(size_t) c * NB + b].ds);
        xdd[b][c] = d8;
        xs[b][c] = d8 * (float) sum;
    }
    for (int i = tid + nc * NB; i < kCols * NB; i += 128) {
        const int c = i / NB, b = i % NB;
        xdd[b][c] = 0.0f;
        xs[b][c] = 0.0f;
    }
    __syncthreads();

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int r = lane >> 2, t = lane & 3;
    for (; tile < n_tiles; tile += (int) gridDim.x) {
        uint4 wn[NW];
        uint32_t sn[NW];
        const bool more = tile + (int) gridDim.x < n_tiles;
        if (more) {
            const size_t base = ((size_t) (tile + (int) gridDim.x) * kNw4 + warp * NW) * 32 + lane;
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                wn[j] = sc_ldcs(wq + base + (size_t) j * 32);
                sn[j] = sc_ldcs(sc + base + (size_t) j * 32);
            }
        }
        float acc[G][2][2][2];  // [cg][mi][row r / r+8][col 2t / 2t+1]
#pragma unroll
        for (int cg = 0; cg < G; ++cg)
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int i = 0; i < 2; ++i) acc[cg][mi][i][0] = acc[cg][mi][i][1] = 0.0f;

#pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int w4 = warp * NW + j;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int g = 2 * w4 + h;
                const uint32_t wa = h ? w[j].z : w[j].x;
                const uint32_t wb = h ? w[j].w : w[j].y;
                uint32_t a[2][4];
                float sg[2][2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int src = 16 * mi + 8 * i + r;
                        const uint32_t v0 = __shfl_sync(0xffffffffu, wa, src);
                        const uint32_t v1 = __shfl_sync(0xffffffffu, wb, src);
                        a[mi][i] = (v0 >> (2 * t)) & 0x03030303u;
                        a[mi][2 + i] = (v1 >> (2 * t)) & 0x03030303u;
                        const uint32_t sw = __shfl_sync(0xffffffffu, s[j], src);
                        sg[mi][i] = __half2float(__ushort_as_half((unsigned short) (h ? (sw >> 16) : (sw & 0xffffu))));
                    }
#pragma unroll
                for (int cg = 0; cg < G; ++cg) {
                    const int col = cg * 8 + r;
                    int bw0 = 0, bw1 = 0;
                    if (col < nc) {
                        const int* q = reinterpret_cast<const int*>(x[(size_t) col * NB + g].qs);
                        bw0 = sc_ldg(q + t);
                        bw1 = sc_ldg(q + 4 + t);
                    }
                    const float2 dd = *reinterpret_cast<const float2*>(&xdd[g][cg * 8 + 2 * t]);
                    const float2 xx = *reinterpret_cast<const float2*>(&xs[g][cg * 8 + 2 * t]);
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                            : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(bw0), "r"(bw1));
                        acc[cg][mi][0][0] += sg[mi][0] * (dd.x * (float) d0 - 1.5f * xx.x);
                        acc[cg][mi][0][1] += sg[mi][0] * (dd.y * (float) d1 - 1.5f * xx.y);
                        acc[cg][mi][1][0] += sg[mi][1] * (dd.x * (float) d2 - 1.5f * xx.x);
                        acc[cg][mi][1][1] += sg[mi][1] * (dd.y * (float) d3 - 1.5f * xx.y);
                    }
                }
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc)
#pragma unroll
                    for (int cg = 0; cg < G; ++cg)
                        red[warp][cg * 8 + 2 * t + cc][16 * mi + 8 * i + r] = acc[cg][mi][i][cc];
        __syncthreads();
        const int row = tile * 32 + lane;
        for (int c = warp; c < nc; c += 4) {
            float v = (red[0][c][lane] + red[1][c][lane] + red[2][c][lane] + red[3][c][lane]) * head_scale;
            if (row >= n_rows || !isfinite(v)) v = ninf;
            float2* out = cand + ((size_t) c * (size_t) n_tiles + (size_t) tile) * kScreenTopPer;
            int rank = 0;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float vj = __shfl_sync(0xffffffffu, v, j);
                rank += (vj > v) || (vj == v && j < lane);
            }
            const int nf = __popc(__ballot_sync(0xffffffffu, v > ninf));
            if (v > ninf && rank < kScreenTopPer) out[rank] = make_float2(v, __int_as_float(row));
            if (lane < kScreenTopPer && lane >= nf) out[lane] = make_float2(ninf, __int_as_float(tile * 32));
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            w[j] = more ? wn[j] : w[j];
            s[j] = more ? sn[j] : s[j];
        }
    }
#else
    // Bit-exact DP4A fallback for sm_75 (Turing), experimental sm_60/70, and AMD HIP Wave32.
    for (; tile < n_tiles; tile += (int) gridDim.x) {
        uint4 wn[NW];
        uint32_t sn[NW];
        const bool more = tile + (int) gridDim.x < n_tiles;
        if (more) {
            const size_t base = ((size_t) (tile + (int) gridDim.x) * kNw4 + warp * NW) * 32 + lane;
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                wn[j] = sc_ldcs(wq + base + (size_t) j * 32);
                sn[j] = sc_ldcs(sc + base + (size_t) j * 32);
            }
        }
        float acc[kCols];
#pragma unroll
        for (int c = 0; c < kCols; ++c) acc[c] = 0.0f;
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int w4 = warp * NW + j;
            const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int g = 2 * w4 + h;
                const float sg = __half2float(__ushort_as_half((unsigned short) (h ? (s[j] >> 16) : (s[j] & 0xffffu))));
                const uint32_t v0 = ww[2 * h + 0];
                const uint32_t v1 = ww[2 * h + 1];
                for (int c = 0; c < nc; ++c) {
                    const int* q = reinterpret_cast<const int*>(x[(size_t) c * NB + g].qs);
                    int P = 0;
                    P = STRATA_DP4A((int) (v0 & 0x03030303u), sc_ldg(q + 0), P);
                    P = STRATA_DP4A((int) ((v0 >> 2) & 0x03030303u), sc_ldg(q + 1), P);
                    P = STRATA_DP4A((int) ((v0 >> 4) & 0x03030303u), sc_ldg(q + 2), P);
                    P = STRATA_DP4A((int) ((v0 >> 6) & 0x03030303u), sc_ldg(q + 3), P);
                    P = STRATA_DP4A((int) (v1 & 0x03030303u), sc_ldg(q + 4), P);
                    P = STRATA_DP4A((int) ((v1 >> 2) & 0x03030303u), sc_ldg(q + 5), P);
                    P = STRATA_DP4A((int) ((v1 >> 4) & 0x03030303u), sc_ldg(q + 6), P);
                    P = STRATA_DP4A((int) ((v1 >> 6) & 0x03030303u), sc_ldg(q + 7), P);
                    acc[c] += sg * (xdd[g][c] * (float) P - 1.5f * xs[g][c]);
                }
            }
        }
        for (int c = 0; c < nc; ++c) red[warp][c][lane] = acc[c];
        __syncthreads();
        const int row = tile * 32 + lane;
        for (int c = warp; c < nc; c += 4) {
            float v = (red[0][c][lane] + red[1][c][lane] + red[2][c][lane] + red[3][c][lane]) * head_scale;
            if (row >= n_rows || !isfinite(v)) v = ninf;
            float2* out = cand + ((size_t) c * (size_t) n_tiles + (size_t) tile) * kScreenTopPer;
            int rank = 0;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float vj = __shfl_sync(0xffffffffu, v, j);
                rank += (vj > v) || (vj == v && j < lane);
            }
            const int nf = __popc(__ballot_sync(0xffffffffu, v > ninf));
            if (v > ninf && rank < kScreenTopPer) out[rank] = make_float2(v, __int_as_float(row));
            if (lane < kScreenTopPer && lane >= nf) out[lane] = make_float2(ninf, __int_as_float(tile * 32));
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            w[j] = more ? wn[j] : w[j];
            s[j] = more ? sn[j] : s[j];
        }
    }
#endif
    pdl_trigger();
}

// ============================================================================
// Multi-Column Exact Rescoring + Top-K Selection Kernel (512 threads = 16 warps/col)
// ============================================================================

template <int N_IN, uint32_t TYPE>
__global__ void __launch_bounds__(512) screen_topk_rescore_kernel(
    const uint8_t* __restrict__ head, const float* x_f32, int64_t n_tiles, const float2* cand_all, int k,
    float head_scale, const int32_t* __restrict__ vocab_dev, float* out_val_all, int32_t* out_tok_all) {
    __shared__ __align__(16) float xs[N_IN];
    __shared__ TopShared<kScreenTopCand> f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, col = (int) blockIdx.x;
    const float2* cand = cand_all + (size_t) col * (size_t) n_tiles * kScreenTopPer;
    const float* xc = x_f32 + (size_t) col * N_IN;
    float* out_val = out_val_all + (size_t) col * k;
    int32_t* out_tok = out_tok_all + (size_t) col * k;
    const float ninf = __int_as_float(0xff800000);

    pdl_wait();
    if (tid == 0) f.cnt = 0;
    for (int i = tid; i < N_IN; i += 512) xs[i] = xc[i];

    const int nc = (int) (n_tiles * kScreenTopPer);
    float m = ninf;
    int vcnt = 0;
    for (int i = tid; i < nc; i += 512) {
        const float cx = sc_ldcg(&cand[i].x);
        if (cx > ninf) {
            m = fmaxf(m, cx);
            ++vcnt;
        }
    }
    m = sc_warp_max(m);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) vcnt += __shfl_xor_sync(0xffffffffu, vcnt, o);
    if (lane == 0) {
        f.wmax[warp] = m;
        f.wcnt[warp] = vcnt;
    }
    __syncthreads();
    m = f.wmax[0];
    int valid_cnt = f.wcnt[0];
    for (int i = 1; i < 16; ++i) {
        m = fmaxf(m, f.wmax[i]);
        valid_cnt += f.wcnt[i];
    }

    float lo = m - kScreenTopWide;
    int total = 0;
    if (m > ninf && valid_cnt > 0) {
        for (int i = tid; i < nc; i += 512) {
            const float2 c = sc_ldcg(&cand[i]);
            if (c.x > ninf && c.x >= lo) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < kScreenTopCand) f.list[p] = __float_as_int(c.y);
            }
        }
        __syncthreads();
        total = f.cnt;

        // Peaked-distribution guard: ensure we always rescore at least min(max(2*k, 32), kScreenTopCand, valid_cnt)
        // candidates even when top-1 logit sits > kScreenTopWide above #2..#k.
        const int min_want = min(max(k * 2, 32), min(kScreenTopCand, valid_cnt));
        if (total < min_want) {
            lo = ninf;
            total = valid_cnt;
            if (valid_cnt <= kScreenTopCand) {
                if (tid == 0) f.cnt = 0;
                __syncthreads();
                for (int i = tid; i < nc; i += 512) {
                    const float2 c = sc_ldcg(&cand[i]);
                    if (c.x > ninf) {
                        const int p = atomicAdd(&f.cnt, 1);
                        if (p < kScreenTopCand) f.list[p] = __float_as_int(c.y);
                    }
                }
                __syncthreads();
                total = f.cnt;
            }
        }

        if (total > kScreenTopCand) {
            const unsigned long long kth = px_radix_kth<kScreenTopCand>(f, nc, cand, lo, kScreenTopCand);
            if (tid == 0) f.cnt = 0;
            __syncthreads();
            for (int i = tid; i < nc; i += 512) {
                const float2 c = sc_ldcg(&cand[i]);
                if (c.x > ninf && c.x >= lo && px_cand_key(c) >= kth) {
                    const int p = atomicAdd(&f.cnt, 1);
                    if (p < kScreenTopCand) f.list[p] = __float_as_int(c.y);
                }
            }
            __syncthreads();
        }
    }

    const int n = min(total, kScreenTopCand);
    for (int c = warp; c < n; c += 16) {
        const int r = f.list[c];
        const int64_t src_row = vocab_dev ? (int64_t) vocab_dev[r] : (int64_t) r;
        const float y = rescore_row_f32<N_IN, TYPE>(head, src_row, xs, lane) * head_scale;
        if (lane == 0) f.ex[c] = isfinite(y) ? y : ninf;
    }
    __syncthreads();

    if (tid < n) {
        const float v = f.ex[tid];
        const int r = f.list[tid];
        int rank = 0;
        for (int j = 0; j < n; ++j) rank += (f.ex[j] > v) || (f.ex[j] == v && f.list[j] < r);
        if (rank < k) {
            out_val[rank] = v;
            out_tok[rank] = vocab_dev ? vocab_dev[r] : r;
        }
    }
    for (int j = n + tid; j < k; j += 512) {
        out_val[j] = ninf;
        out_tok[j] = -1;
    }
    pdl_trigger();
}

// ============================================================================
// Single-Column Top-1 + Full-Vocab Softmax Probability (ready for MTP & DMTP)
// ============================================================================

template <int N_IN>
__global__ void __launch_bounds__(128) screen_score_top1_kernel(const uint4* __restrict__ wq,
                                                                const uint32_t* __restrict__ sc, const Q81Block* x,
                                                                int n_rows, float head_scale, float2* cand,
                                                                float2* part) {
    constexpr int kNw4 = screen_nw4(N_IN), NW = kNw4 / 4, NB = N_IN / 32;
    __shared__ __align__(16) int xi[N_IN / 4];
    __shared__ float xs[NB], xdd[NB];
    __shared__ float red[4][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tile = (int) blockIdx.x;
    const float ninf = __int_as_float(0xff800000);
    const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;

    uint4 w[NW];
    uint32_t s[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        w[j] = sc_ldcs(wq + base + (size_t) j * 32);
        s[j] = sc_ldcs(sc + base + (size_t) j * 32);
    }
    pdl_wait();
    for (int i = tid; i < N_IN / 4; i += 128) xi[i] = reinterpret_cast<const int*>(x[i / 8].qs)[i % 8];
    if (tid < NB) {
        const int* q = reinterpret_cast<const int*>(x[tid].qs);
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum = STRATA_DP4A(0x01010101, q[i], sum);
        const float d8 = __low2float(x[tid].ds);
        xdd[tid] = d8;
        xs[tid] = d8 * (float) sum;
    }
    __syncthreads();

    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int w4 = warp * NW + j;
        const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * w4 + h;
            int P = 0;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint32_t v = ww[2 * h + c];
                const int4 x0 = *reinterpret_cast<const int4*>(&xi[g * 8 + c * 4]);
                P = STRATA_DP4A((int) (v & 0x03030303u), x0.x, P);
                P = STRATA_DP4A((int) ((v >> 2) & 0x03030303u), x0.y, P);
                P = STRATA_DP4A((int) ((v >> 4) & 0x03030303u), x0.z, P);
                P = STRATA_DP4A((int) ((v >> 6) & 0x03030303u), x0.w, P);
            }
            const float sg = __half2float(__ushort_as_half((unsigned short) (h ? (s[j] >> 16) : (s[j] & 0xffffu))));
            acc += sg * (xdd[g] * (float) P - 1.5f * xs[g]);
        }
    }
    red[warp][lane] = acc;
    __syncthreads();
    if (warp != 0) return;

    const int row = tile * 32 + lane;
    float v = (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]) * head_scale;
    if (row >= n_rows || !isfinite(v)) v = ninf;
    const float m = sc_warp_max(v);
    const float e = v > ninf ? __expf(v - m) : 0.0f;
    const float esum = sc_warp_sum(e);
    if (lane == 0) part[tile] = make_float2(m, esum);
    for (int k = 0; k < kScreenTop1Per; ++k) {
        float bv = v;
        int bi = lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) cand[(size_t) tile * kScreenTop1Per + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
        if (lane == bi) v = ninf;
    }
    pdl_trigger();
}

template <int N_IN, uint32_t TYPE>
__global__ void __launch_bounds__(512) screen_final_top1_kernel(
    const uint8_t* __restrict__ head, const float* x_f32, int n_tiles, const float2* cand, const float2* part,
    float head_scale, const int32_t* __restrict__ vocab_dev, int32_t* out_id, float* out_logit, float* out_prob) {
    __shared__ __align__(16) float xs[N_IN];
    __shared__ TopShared<kScreenTop1Cand> f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);

    pdl_wait();
    if (tid == 0) f.cnt = 0;
    for (int i = tid; i < N_IN; i += 512) xs[i] = x_f32[i];

    const int nc = n_tiles * kScreenTop1Per;
    float m = ninf;
    for (int i = tid; i < nc; i += 512) m = fmaxf(m, sc_ldcg(&cand[i].x));
    m = sc_warp_max(m);
    if (lane == 0) f.wmax[warp] = m;
    __syncthreads();
    m = f.wmax[0];
    for (int i = 1; i < 16; ++i) m = fmaxf(m, f.wmax[i]);
    if (m == ninf) {
        if (tid == 0) {
            if (out_id) *out_id = vocab_dev ? vocab_dev[0] : 0;
            if (out_logit) *out_logit = ninf;
            if (out_prob) *out_prob = 1.0f;
        }
        return;
    }

    const float lo = m - kScreenTop1Delta;
    for (int i = tid; i < nc; i += 512) {
        const float2 c = sc_ldcg(&cand[i]);
        if (c.x > ninf && c.x >= lo) {
            const int p = atomicAdd(&f.cnt, 1);
            if (p < kScreenTop1Cand) {
                f.list[p] = __float_as_int(c.y);
                f.lp[p] = c.x;
            }
        }
    }
    __syncthreads();
    const int total = f.cnt;
    if (total > kScreenTop1Cand) {
        const unsigned long long kth = px_radix_kth<kScreenTop1Cand>(f, nc, cand, lo, kScreenTop1Cand);
        if (tid == 0) f.cnt = 0;
        __syncthreads();
        for (int i = tid; i < nc; i += 512) {
            const float2 c = sc_ldcg(&cand[i]);
            if (c.x > ninf && c.x >= lo && px_cand_key(c) >= kth) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < kScreenTop1Cand) {
                    f.list[p] = __float_as_int(c.y);
                    f.lp[p] = c.x;
                }
            }
        }
        __syncthreads();
    }

    const int n = min(total, kScreenTop1Cand);
    for (int c = warp; c < n; c += 16) {
        const int r = f.list[c];
        const int64_t src_row = vocab_dev ? (int64_t) vocab_dev[r] : (int64_t) r;
        const float y = rescore_row_f32<N_IN, TYPE>(head, src_row, xs, lane) * head_scale;
        if (lane == 0) f.ex[c] = isfinite(y) ? y : ninf;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = ninf;
        int bi = 0x7fffffff;
        for (int c = lane; c < n; c += 32) {
            if (f.ex[c] > bv || (f.ex[c] == bv && f.list[c] < bi)) {
                bv = f.ex[c];
                bi = f.list[c];
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            f.wmax[0] = bv;
            f.cnt = bi;
        }
    }
    __syncthreads();

    const float bv = f.wmax[0];
    const int bi = f.cnt;
    if (!out_prob) {
        if (tid == 0) {
            const int row_pick = bi < 0x7fffffff ? bi : 0;
            if (out_id) *out_id = vocab_dev ? vocab_dev[row_pick] : row_pick;
            if (out_logit) *out_logit = bv;
        }
        return;
    }

    float sum = 0.0f;
    for (int t = tid; t < n_tiles; t += 512) {
        const float2 p = sc_ldcg(&part[t]);
        if (p.y > 0.0f) sum += p.y * __expf(p.x - bv);
    }
    for (int c = tid; c < n; c += 512) sum += __expf(f.ex[c] - bv) - __expf(f.lp[c] - bv);
    sum = sc_warp_sum(sum);
    __syncthreads();
    if (lane == 0) f.wmax[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 16; ++w) tot += f.wmax[w];
        tot = fmaxf(tot, 1.0f);
        const int row_pick = bi < 0x7fffffff ? bi : 0;
        if (out_id) *out_id = vocab_dev ? vocab_dev[row_pick] : row_pick;
        if (out_logit) *out_logit = bv;
        *out_prob = (bi < 0x7fffffff && tot > 0.0f) ? (1.0f / tot) : 1.0f;
    }
}

// ============================================================================
// Launch helpers (graph-capture-safe cached persistent grid sizing)
// ============================================================================

inline void check_screen_err(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("draft_head_screen ") + what + ": " + cudaGetErrorString(e));
    }
}

template <class Kernel>
dim3 persistent_score_grid(Kernel kernel, int64_t tiles) {
    static std::mutex mu;
    static std::vector<std::pair<int, int64_t>> cache;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return dim3((unsigned) std::min<int64_t>(tiles, 256));
    }
    int64_t fit = 0;
    {
        std::lock_guard<std::mutex> lk(mu);
        for (const auto& kv : cache) {
            if (kv.first == dev) {
                fit = kv.second;
                break;
            }
        }
    }
    if (fit <= 0) {
        int sms = 0, occ = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
#if defined(__HIP__)
        hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, (const void*) kernel, 128, 0);
#else
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, 128, 0);
#endif
        (void) cudaGetLastError();
        fit = (int64_t) std::max(1, sms) * (int64_t) std::max(1, occ);
        std::lock_guard<std::mutex> lk(mu);
        cache.push_back({dev, fit});
    }
    return dim3((unsigned) std::min<int64_t>(tiles, fit));
}

template <int N_IN>
void dispatch_pack_width(const uint8_t* head, uint32_t src_type, int64_t src_rows, const int32_t* vocab_dev,
                         int64_t out_rows, uint4* wq, uint16_t* sc, cudaStream_t s) {
    const int64_t total = out_rows * (N_IN / 32);
    const unsigned blocks = (unsigned) ((total + 127) / 128);
    switch (src_type) {
    case kTypeF32:
        screen_pack_kernel<N_IN, kTypeF32><<<blocks, 128, 0, s>>>(head, src_rows, vocab_dev, out_rows, wq, sc);
        break;
    case kTypeF16:
        screen_pack_kernel<N_IN, kTypeF16><<<blocks, 128, 0, s>>>(head, src_rows, vocab_dev, out_rows, wq, sc);
        break;
    case kTypeBF16:
        screen_pack_kernel<N_IN, kTypeBF16><<<blocks, 128, 0, s>>>(head, src_rows, vocab_dev, out_rows, wq, sc);
        break;
    case kTypeQ8_0:
        screen_pack_kernel<N_IN, kTypeQ8_0><<<blocks, 128, 0, s>>>(head, src_rows, vocab_dev, out_rows, wq, sc);
        break;
    case kTypeQ4_K:
        screen_pack_kernel<N_IN, kTypeQ4_K><<<blocks, 128, 0, s>>>(head, src_rows, vocab_dev, out_rows, wq, sc);
        break;
    case kTypeQ5_K:
        screen_pack_kernel<N_IN, kTypeQ5_K><<<blocks, 128, 0, s>>>(head, src_rows, vocab_dev, out_rows, wq, sc);
        break;
    case kTypeQ6_K:
        screen_pack_kernel<N_IN, kTypeQ6_K><<<blocks, 128, 0, s>>>(head, src_rows, vocab_dev, out_rows, wq, sc);
        break;
    default:
        throw std::invalid_argument("draft_head_screen_pack: unsupported GGUF type " + std::to_string(src_type));
    }
}

template <int N_IN>
void dispatch_score_cols(const uint4* wq, const uint32_t* sc, const Q81Block* xc, int nc, int n_rows, int64_t tiles,
                         float head_scale, float2* cc, cudaStream_t s) {
    if (nc <= 8) {
        const dim3 grid = persistent_score_grid(screen_score_cols_kernel<N_IN, 1>, tiles);
        launch_pdl(screen_score_cols_kernel<N_IN, 1>, grid, dim3(128), 0, s, wq, sc, xc, nc, n_rows, tiles, head_scale,
                   cc);
    } else if (nc <= 16) {
        const dim3 grid = persistent_score_grid(screen_score_cols_kernel<N_IN, 2>, tiles);
        launch_pdl(screen_score_cols_kernel<N_IN, 2>, grid, dim3(128), 0, s, wq, sc, xc, nc, n_rows, tiles, head_scale,
                   cc);
    } else {
        const dim3 grid = persistent_score_grid(screen_score_cols_kernel<N_IN, 4>, tiles);
        launch_pdl(screen_score_cols_kernel<N_IN, 4>, grid, dim3(128), 0, s, wq, sc, xc, nc, n_rows, tiles, head_scale,
                   cc);
    }
}

template <int N_IN>
void dispatch_topk_rescore(const uint8_t* head, uint32_t src_type, const float* x_f32, int64_t tiles,
                           const float2* cand, int ncols, int k, float head_scale, const int32_t* vocab_dev,
                           float* out_val, int32_t* out_tok, cudaStream_t s) {
    const dim3 grid((unsigned) ncols);
    switch (src_type) {
    case kTypeF32:
        launch_pdl(screen_topk_rescore_kernel<N_IN, kTypeF32>, grid, dim3(512), 0, s, head, x_f32, tiles, cand, k,
                   head_scale, vocab_dev, out_val, out_tok);
        break;
    case kTypeF16:
        launch_pdl(screen_topk_rescore_kernel<N_IN, kTypeF16>, grid, dim3(512), 0, s, head, x_f32, tiles, cand, k,
                   head_scale, vocab_dev, out_val, out_tok);
        break;
    case kTypeBF16:
        launch_pdl(screen_topk_rescore_kernel<N_IN, kTypeBF16>, grid, dim3(512), 0, s, head, x_f32, tiles, cand, k,
                   head_scale, vocab_dev, out_val, out_tok);
        break;
    case kTypeQ8_0:
        launch_pdl(screen_topk_rescore_kernel<N_IN, kTypeQ8_0>, grid, dim3(512), 0, s, head, x_f32, tiles, cand, k,
                   head_scale, vocab_dev, out_val, out_tok);
        break;
    case kTypeQ4_K:
        launch_pdl(screen_topk_rescore_kernel<N_IN, kTypeQ4_K>, grid, dim3(512), 0, s, head, x_f32, tiles, cand, k,
                   head_scale, vocab_dev, out_val, out_tok);
        break;
    case kTypeQ5_K:
        launch_pdl(screen_topk_rescore_kernel<N_IN, kTypeQ5_K>, grid, dim3(512), 0, s, head, x_f32, tiles, cand, k,
                   head_scale, vocab_dev, out_val, out_tok);
        break;
    case kTypeQ6_K:
        launch_pdl(screen_topk_rescore_kernel<N_IN, kTypeQ6_K>, grid, dim3(512), 0, s, head, x_f32, tiles, cand, k,
                   head_scale, vocab_dev, out_val, out_tok);
        break;
    default:
        throw std::invalid_argument("draft_head_screen_topk: unsupported GGUF type " + std::to_string(src_type));
    }
}

template <int N_IN>
void dispatch_top1(const void* screen, const uint8_t* head, uint32_t src_type, const Q81Block* x_q8_1,
                   const float* x_f32, int64_t n_rows, float head_scale, const int32_t* vocab_dev, void* scratch,
                   int32_t* out_id, float* out_logit, float* out_prob, cudaStream_t s) {
    const int tiles = (int) screen_tiles(n_rows);
    float2* cand = static_cast<float2*>(scratch);
    float2* part = cand + (size_t) tiles * kScreenTop1Per;
    launch_pdl(screen_score_top1_kernel<N_IN>, dim3((unsigned) tiles), dim3(128), 0, s,
               static_cast<const uint4*>(screen), screen_scales_u32(screen, n_rows, N_IN), x_q8_1, (int) n_rows,
               head_scale, cand, part);
    switch (src_type) {
    case kTypeF32:
        launch_pdl(screen_final_top1_kernel<N_IN, kTypeF32>, dim3(1), dim3(512), 0, s, head, x_f32, tiles, cand, part,
                   head_scale, vocab_dev, out_id, out_logit, out_prob);
        break;
    case kTypeF16:
        launch_pdl(screen_final_top1_kernel<N_IN, kTypeF16>, dim3(1), dim3(512), 0, s, head, x_f32, tiles, cand, part,
                   head_scale, vocab_dev, out_id, out_logit, out_prob);
        break;
    case kTypeBF16:
        launch_pdl(screen_final_top1_kernel<N_IN, kTypeBF16>, dim3(1), dim3(512), 0, s, head, x_f32, tiles, cand, part,
                   head_scale, vocab_dev, out_id, out_logit, out_prob);
        break;
    case kTypeQ8_0:
        launch_pdl(screen_final_top1_kernel<N_IN, kTypeQ8_0>, dim3(1), dim3(512), 0, s, head, x_f32, tiles, cand, part,
                   head_scale, vocab_dev, out_id, out_logit, out_prob);
        break;
    case kTypeQ4_K:
        launch_pdl(screen_final_top1_kernel<N_IN, kTypeQ4_K>, dim3(1), dim3(512), 0, s, head, x_f32, tiles, cand, part,
                   head_scale, vocab_dev, out_id, out_logit, out_prob);
        break;
    case kTypeQ5_K:
        launch_pdl(screen_final_top1_kernel<N_IN, kTypeQ5_K>, dim3(1), dim3(512), 0, s, head, x_f32, tiles, cand, part,
                   head_scale, vocab_dev, out_id, out_logit, out_prob);
        break;
    case kTypeQ6_K:
        launch_pdl(screen_final_top1_kernel<N_IN, kTypeQ6_K>, dim3(1), dim3(512), 0, s, head, x_f32, tiles, cand, part,
                   head_scale, vocab_dev, out_id, out_logit, out_prob);
        break;
    default:
        throw std::invalid_argument("draft_head_screen_top1: unsupported GGUF type " + std::to_string(src_type));
    }
}

}  // namespace

void draft_head_screen_pack(const void* head_src, uint32_t src_type, int n_in, int64_t src_rows,
                            const int32_t* vocab_dev, int64_t out_rows, void* screen_dst, void* stream) {
    if (!draft_head_screen_supported(src_type, n_in)) {
        throw std::invalid_argument("draft_head_screen_pack: unsupported type/width");
    }
    if (!head_src || !screen_dst || src_rows <= 0 || out_rows <= 0) {
        throw std::invalid_argument("draft_head_screen_pack: invalid pointers or row counts");
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t total_bytes = draft_head_screen_bytes(n_in, out_rows);
    if (cudaMemsetAsync(screen_dst, 0, total_bytes, s) != cudaSuccess) {
        check_screen_err("pack memset");
    }
    const uint8_t* h = static_cast<const uint8_t*>(head_src);
    uint4* wq = static_cast<uint4*>(screen_dst);
    uint16_t* sc = screen_scales_ptr(screen_dst, out_rows, n_in);
    switch (n_in) {
    case 512: dispatch_pack_width<512>(h, src_type, src_rows, vocab_dev, out_rows, wq, sc, s); break;
    case 1024: dispatch_pack_width<1024>(h, src_type, src_rows, vocab_dev, out_rows, wq, sc, s); break;
    case 2048: dispatch_pack_width<2048>(h, src_type, src_rows, vocab_dev, out_rows, wq, sc, s); break;
    case 3072: dispatch_pack_width<3072>(h, src_type, src_rows, vocab_dev, out_rows, wq, sc, s); break;
    default: throw std::invalid_argument("draft_head_screen_pack: unsupported n_in");
    }
    check_screen_err("pack");
}

void draft_head_screen_topk(const void* screen, const void* head_src, uint32_t src_type, const void* x_q8_1,
                            const float* x_f32, int n_in, int64_t n_rows, int ncols, int k, float head_scale,
                            const int32_t* vocab_dev, void* scratch, float* out_val, int32_t* out_tok, void* stream) {
    if (ncols <= 0) return;
    if (!draft_head_screen_supported(src_type, n_in)) {
        throw std::invalid_argument("draft_head_screen_topk: unsupported type/width");
    }
    if (k < 1 || k > kScreenTopCand || n_rows <= 0) {
        throw std::invalid_argument("draft_head_screen_topk: invalid k or n_rows");
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int64_t tiles = screen_tiles(n_rows);
    const uint4* wq = static_cast<const uint4*>(screen);
    const uint32_t* sc = screen_scales_u32(screen, n_rows, n_in);
    float2* cand = static_cast<float2*>(scratch);
    const size_t x_col_bytes = (size_t) (n_in / 32) * sizeof(Q81Block);

    for (int c0 = 0; c0 < ncols; c0 += kScreenTopCols) {
        const int nc = std::min(kScreenTopCols, ncols - c0);
        const Q81Block* xc =
            reinterpret_cast<const Q81Block*>(static_cast<const char*>(x_q8_1) + (size_t) c0 * x_col_bytes);
        float2* cc = cand + (size_t) c0 * (size_t) tiles * kScreenTopPer;
        switch (n_in) {
        case 512: dispatch_score_cols<512>(wq, sc, xc, nc, (int) n_rows, tiles, head_scale, cc, s); break;
        case 1024: dispatch_score_cols<1024>(wq, sc, xc, nc, (int) n_rows, tiles, head_scale, cc, s); break;
        case 2048: dispatch_score_cols<2048>(wq, sc, xc, nc, (int) n_rows, tiles, head_scale, cc, s); break;
        case 3072: dispatch_score_cols<3072>(wq, sc, xc, nc, (int) n_rows, tiles, head_scale, cc, s); break;
        default: throw std::invalid_argument("draft_head_screen_topk: unsupported n_in");
        }
    }

    const uint8_t* h = static_cast<const uint8_t*>(head_src);
    switch (n_in) {
    case 512: dispatch_topk_rescore<512>(h, src_type, x_f32, tiles, cand, ncols, k, head_scale, vocab_dev, out_val, out_tok, s); break;
    case 1024: dispatch_topk_rescore<1024>(h, src_type, x_f32, tiles, cand, ncols, k, head_scale, vocab_dev, out_val, out_tok, s); break;
    case 2048: dispatch_topk_rescore<2048>(h, src_type, x_f32, tiles, cand, ncols, k, head_scale, vocab_dev, out_val, out_tok, s); break;
    case 3072: dispatch_topk_rescore<3072>(h, src_type, x_f32, tiles, cand, ncols, k, head_scale, vocab_dev, out_val, out_tok, s); break;
    default: throw std::invalid_argument("draft_head_screen_topk: unsupported n_in");
    }
    check_screen_err("topk");
}

void draft_head_screen_top1(const void* screen, const void* head_src, uint32_t src_type, const void* x_q8_1,
                            const float* x_f32, int n_in, int64_t n_rows, float head_scale, const int32_t* vocab_dev,
                            void* scratch, int32_t* out_id, float* out_logit, float* out_prob, void* stream) {
    if (!draft_head_screen_supported(src_type, n_in) || n_rows <= 0) {
        throw std::invalid_argument("draft_head_screen_top1: unsupported type/width/rows");
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const uint8_t* h = static_cast<const uint8_t*>(head_src);
    const Q81Block* xq = static_cast<const Q81Block*>(x_q8_1);
    switch (n_in) {
    case 512: dispatch_top1<512>(screen, h, src_type, xq, x_f32, n_rows, head_scale, vocab_dev, scratch, out_id, out_logit, out_prob, s); break;
    case 1024: dispatch_top1<1024>(screen, h, src_type, xq, x_f32, n_rows, head_scale, vocab_dev, scratch, out_id, out_logit, out_prob, s); break;
    case 2048: dispatch_top1<2048>(screen, h, src_type, xq, x_f32, n_rows, head_scale, vocab_dev, scratch, out_id, out_logit, out_prob, s); break;
    case 3072: dispatch_top1<3072>(screen, h, src_type, xq, x_f32, n_rows, head_scale, vocab_dev, scratch, out_id, out_logit, out_prob, s); break;
    default: throw std::invalid_argument("draft_head_screen_top1: unsupported n_in");
    }
    check_screen_err("top1");
}

namespace {

__device__ __forceinline__ float sc_mtp_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) (counter & 0xffffffffull);
    uint32_t c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = 0x4D545051u;  // "MTPQ" stream tag
    uint32_t c3 = 0u;
    uint32_t k0 = (uint32_t) (seed & 0xffffffffull);
    uint32_t k1 = (uint32_t) (seed >> 32);
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t) c0 * 0xD2511F53ull;
        const uint64_t p1 = (uint64_t) c2 * 0xCD9E8D57ull;
        const uint32_t lo0 = (uint32_t) p0;
        const uint32_t hi0 = (uint32_t) (p0 >> 32);
        const uint32_t lo1 = (uint32_t) p1;
        const uint32_t hi1 = (uint32_t) (p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

__global__ void __launch_bounds__(32) screen_sample_topk16_kernel(
        const float* __restrict__ top_val, const int32_t* __restrict__ top_tok, int k, float draw_temp,
        uint64_t seed, uint64_t counter, int32_t* __restrict__ out_id, float* __restrict__ out_prob,
        int32_t* __restrict__ out_q_ids, float* __restrict__ out_q_p) {
    pdl_wait();
    __shared__ float sv[16];
    __shared__ int32_t st[16];
    __shared__ float sp[16];
    const int tid = threadIdx.x;
    const float ninf = __int_as_float(0xff800000);
    if (tid < 16) {
        const bool ok = (tid < k) && (top_tok[tid] >= 0) && isfinite(top_val[tid]);
        sv[tid] = ok ? top_val[tid] : ninf;
        st[tid] = ok ? top_tok[tid] : -1;
        sp[tid] = 0.0f;
    }
    __syncwarp();
    if (tid == 0) {
        int bj = 0;
        float bv = sv[0];
        for (int j = 1; j < 16; ++j) {
            if (sv[j] > bv || (sv[j] == bv && st[j] >= 0 && (st[bj] < 0 || st[j] < st[bj]))) {
                bv = sv[j];
                bj = j;
            }
        }
        int pick = bj;
        float pick_p = 1.0f;
        if (draw_temp > 0.0f && bv > ninf) {
            const float inv_t = 1.0f / draw_temp;
            float zt = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const float e = (sv[j] > ninf) ? ((sv[j] == bv) ? 1.0f : __expf((sv[j] - bv) * inv_t)) : 0.0f;
                sp[j] = e;
                zt += e;
            }
            if (zt > 0.0f) {
                const float inv_zt = 1.0f / zt;
                const float u = sc_mtp_philox_uniform(seed, counter);
                float cum = 0.0f;
                int chosen = -1;
                int last_pos = bj;
                for (int j = 0; j < 16; ++j) {
                    const float pj = sp[j] * inv_zt;
                    sp[j] = pj;
                    if (pj > 0.0f) {
                        last_pos = j;
                        cum += pj;
                        if (chosen < 0 && u < cum) chosen = j;
                    }
                }
                pick = (chosen >= 0) ? chosen : last_pos;
                pick_p = sp[pick];
            } else {
                sp[bj] = 1.0f;
            }
        } else if (bv > ninf) {
            float z = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const float e = (sv[j] > ninf) ? __expf(sv[j] - bv) : 0.0f;
                sp[j] = e;
                z += e;
            }
            const float inv_z = (z > 0.0f) ? (1.0f / z) : 1.0f;
            for (int j = 0; j < 16; ++j) sp[j] *= inv_z;
            pick_p = sp[bj];
        }
        if (out_id) *out_id = (st[pick] >= 0) ? st[pick] : 0;
        if (out_prob) *out_prob = pick_p;
        if (out_q_ids && out_q_p) {
            for (int j = 0; j < 16; ++j) {
                out_q_ids[j] = st[j];
                out_q_p[j] = sp[j];
            }
        }
    }
    pdl_trigger();
}

}  // namespace

void draft_head_screen_sample_topk16(const float* top_val, const int32_t* top_tok, int k, float draw_temp,
                                     uint64_t seed, uint64_t counter, int32_t* out_id, float* out_prob,
                                     int32_t* out_q_ids, float* out_q_p, void* stream) {
    if (k < 1 || k > 16 || !top_val || !top_tok) {
        throw std::invalid_argument("draft_head_screen_sample_topk16: invalid k or pointers");
    }
    launch_pdl(screen_sample_topk16_kernel, dim3(1), dim3(32), 0, static_cast<cudaStream_t>(stream),
               top_val, top_tok, k, draw_temp, seed, counter, out_id, out_prob, out_q_ids, out_q_p);
    check_screen_err("sample_topk16");
}

}  // namespace strata::poly
