// src/poly/qwen4_lm_head_sm120.cu - Opt-in Blackwell sm_120 (and sm_80+) 0-ULP 4-bit bit-plane LM head
// (Q8_0, Q4_K, Q5_K, Q6_K) for strata-poly Qwen4.
//
// Ported cleanly from upstream Strata 0.1.77 commit 8c9f9c0cf (vhead_bitplane.cu) into engine/src/poly/ so
// upstream Strata core keeps a 0-byte diff.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "qwen4_lm_head_sm120.hpp"

#include <cstdlib>

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)

namespace strata::poly {
struct Q4BitplaneHead {};
bool q4_lm_head_sm120_supported() { return false; }
bool q4_lm_head_sm120_enabled() { return false; }
size_t q4_lm_head_sm120_estimate_bytes(int, int, int) { return 0; }
Q4BitplaneHead* q4_lm_head_sm120_create(int, const void*, int, int) { return nullptr; }
void q4_lm_head_sm120_destroy(Q4BitplaneHead*) {}
size_t q4_lm_head_sm120_bytes(const Q4BitplaneHead*) { return 0; }
bool q4_lm_head_sm120_argmax(Q4BitplaneHead*, const void*, int, int32_t*, void*) { return false; }
bool q4_lm_head_sm120_pick_likeliest(Q4BitplaneHead*, const void*, int, Likeliest*, void*) { return false; }
}  // namespace strata::poly

#else

#include "strata/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace strata::poly {

struct Q4BitplaneHead {
    int type = 0;            // 8 = Q8_0, 12 = Q4_K, 13 = Q5_K, 14 = Q6_K
    int n_in = 0;
    int n_out = 0;
    int n_tiles = 0;         // (n_out + 15) / 16
    int nb32 = 0;            // n_in / 32
    static constexpr int kMaxT = 16;
    static constexpr int kRhoGroups = 8;
    const void* raw_w = nullptr;
    uint2* hi_tiled = nullptr;      // ALL types: uint2[n_tiles * nb32 * 32] (4-bit nibbles, m16n8k32, ~254 MiB @ 248K x 2048)
    uint16_t* d_tiled = nullptr;    // ALL types: uint16_t[n_tiles * nb32 * 16] (~31.8 MiB @ 248K x 2048)
    uint16_t* m_tiled = nullptr;    // Q4_K/Q5_K only: uint16_t[n_tiles * nb32 * 16] combined offset
    uint16_t* rho_sb = nullptr;     // uint16_t[n_out * kRhoGroups] fp16 rounded UP exact per-group residual L2 norm (~3.8 MiB)
    float* d_x_norm = nullptr;      // [16] total L2 norm
    float* d_x_norm_sb = nullptr;   // [16][kRhoGroups] per-group L2 norms
    float* d_x_sum = nullptr;       // [16][nb32]
    int32_t* d_max_lo = nullptr;    // [16] ordered-int32 for atomicMax
    float* d_tile_hi = nullptr;     // [16][n_tiles] (~993 KiB for 248K vocab x 16 tokens)
    unsigned long long* d_seed_best = nullptr; // [16] packed (ordered_u32(approx) << 32) | (~row)
    unsigned long long* d_best = nullptr;      // [16] packed (ordered_u32(exact_val) << 32) | (~row)
    size_t total_bytes = 0;
};

namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;
constexpr float kBoundSafety = 1.005f;
constexpr int kRhoGroups = Q4BitplaneHead::kRhoGroups;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_Q4_BP_SM80 1
#else
#define STRATA_Q4_BP_SM80 0
#endif

// Mathematically bit-exact IEEE-754 int32 -> float for all x in [-2^22, +2^22], bypassing GeForce Blackwell's
// quarter-rate I2F.F32.S32 pipe (worst-case m16n8k32 sum is 8 * 127 * 32 = 32,512 << 2^22).
__device__ __forceinline__ float i32_to_f32_fast_0x4B400000(int32_t x) {
    return __int_as_float(x + 0x4B400000) - 12582912.0f;
}

__device__ __forceinline__ int32_t float_to_ordered(float f) {
    if (f == 0.0f) f = 0.0f;  // canonicalize -0.0f -> +0.0f for symmetric tie-breaking
    const int32_t i = __float_as_int(f);
    return i >= 0 ? i : (i ^ 0x7fffffff);
}

__device__ __forceinline__ float ordered_to_float(int32_t o) {
    return __int_as_float(o >= 0 ? o : (o ^ 0x7fffffff));
}

__device__ __forceinline__ uint32_t float_to_u32_ordered(float f) {
    return (uint32_t) float_to_ordered(f) ^ 0x80000000u;
}

__device__ __forceinline__ unsigned long long pack_val_row(float val, int32_t row) {
    return ((unsigned long long) float_to_u32_ordered(val) << 32) | (unsigned long long) (0xFFFFFFFFu - (uint32_t) row);
}

__device__ __forceinline__ void atomic_max_float(int32_t* addr, float val) {
    atomicMax(addr, float_to_ordered(val));
}

__device__ __forceinline__ uint16_t f32_to_f16_round_up(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 65504.0f) return 0x7C00u;
    uint16_t h = __half_as_ushort(__float2half_rn(v));
    if (__half2float(__ushort_as_half(h)) < v && h < 0x7BFFu) ++h;
    return h;
}

__device__ __forceinline__ uint32_t unpack_s4x4(uint16_t p) {
    const uint32_t v = (uint32_t) (p & 0x000Fu) |
                       ((uint32_t) (p & 0x00F0u) << 4) |
                       ((uint32_t) (p & 0x0F00u) << 8) |
                       ((uint32_t) (p & 0xF000u) << 12);
    return v | ((v & 0x08080808u) * 0x1Eu);
}

#if STRATA_Q4_BP_SM80
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// ---- Load-time lossless tiled repack kernels (ALL types -> 4-bit uint2 hi_tiled + 8-group fp16 rho_sb) ----

__device__ __forceinline__ uint16_t pack_q8_hi4(const int8_t* qs, int k0) {
    const uint16_t h0 = (uint16_t) ((qs[k0 + 0] >> 4) & 0xF);
    const uint16_t h1 = (uint16_t) ((qs[k0 + 1] >> 4) & 0xF);
    const uint16_t h2 = (uint16_t) ((qs[k0 + 2] >> 4) & 0xF);
    const uint16_t h3 = (uint16_t) ((qs[k0 + 3] >> 4) & 0xF);
    return (uint16_t) (h0 | (h1 << 4) | (h2 << 8) | (h3 << 12));
}

__global__ void repack_q8_0_tiled_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                         uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                                         int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int bpg = nb / kRhoGroups;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nb * 34u;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nb * 34u;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;
            if (v0) {
                const uint8_t* blk = src0 + (size_t) b * 34u;
                const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                p00 = pack_q8_hi4(qs, tig * 4);
                p01 = pack_q8_hi4(qs, 16 + tig * 4);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + g] = d_bits;
                const float d = __half2float(__ushort_as_half(d_bits));
                int lsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = ((int) qs[tig * 4 + j] & 15) - 8;
                    const int c1 = ((int) qs[16 + tig * 4 + j] & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                }
                err_sq0 += (double) d * (double) d * (double) lsq;
            } else if (tig == 0) {
                d_tiled[((size_t) tile * nb + b) * 16 + g] = 0;
            }
            if (v1) {
                const uint8_t* blk = src1 + (size_t) b * 34u;
                const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                p10 = pack_q8_hi4(qs, tig * 4);
                p11 = pack_q8_hi4(qs, 16 + tig * 4);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + 8 + g] = d_bits;
                const float d = __half2float(__ushort_as_half(d_bits));
                int lsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = ((int) qs[tig * 4 + j] & 15) - 8;
                    const int c1 = ((int) qs[16 + tig * 4 + j] & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                }
                err_sq1 += (double) d * (double) d * (double) lsq;
            } else if (tig == 0) {
                d_tiled[((size_t) tile * nb + b) * 16 + 8 + g] = 0;
            }
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq0) * kBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq1) * kBoundSafety);
        }
    }
}

__device__ __forceinline__ int decode_q6k_elem(const uint8_t* blk, int sub, int j) {
    const int n = sub >> 3;
    const int rem = sub & 7;
    const int l = (rem & 1) * 16 + j;
    const int qid = rem >> 1;
    const uint8_t* ql_n = blk + 64 * n;
    const uint8_t* qh_n = blk + 128 + 32 * n;
    uint8_t low4 = 0;
    if (qid == 0) low4 = ql_n[l] & 0x0Fu;
    else if (qid == 1) low4 = ql_n[l + 32] & 0x0Fu;
    else if (qid == 2) low4 = ql_n[l] >> 4;
    else low4 = ql_n[l + 32] >> 4;
    const uint8_t hi2 = (qh_n[l] >> (2 * qid)) & 0x03u;
    return (int) (low4 | (hi2 << 4)) - 32;
}

__global__ void repack_q6_k_tiled_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                         uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                                         int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kRhoGroups;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nsb * 210u;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nsb * 210u;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const int sb = b >> 3;
            const int g32 = b & 7;
            const int sub0 = 2 * g32;
            const int sub1 = sub0 + 1;
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;

            auto do_row = [&](bool valid, const uint8_t* rsrc, int row_slot, uint16_t& plo, uint16_t& phi, double& esq) {
                float w0[4] = {0.f, 0.f, 0.f, 0.f};
                float w1[4] = {0.f, 0.f, 0.f, 0.f};
                float mn = 0.0f, mx = 0.0f;
                if (valid) {
                    const uint8_t* blk = rsrc + (size_t) sb * 210u;
                    const float d_all = __half2float(__ushort_as_half((uint16_t) blk[208] | ((uint16_t) blk[209] << 8)));
                    const int8_t sc0 = reinterpret_cast<const int8_t*>(blk + 192)[sub0];
                    const int8_t sc1 = reinterpret_cast<const int8_t*>(blk + 192)[sub1];
                    const float ds0 = d_all * (float) sc0;
                    const float ds1 = d_all * (float) sc1;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        w0[j] = ds0 * (float) decode_q6k_elem(blk, sub0, tig * 4 + j);
                        w1[j] = ds1 * (float) decode_q6k_elem(blk, sub1, tig * 4 + j);
                        mn = fminf(mn, fminf(w0[j], w1[j]));
                        mx = fmaxf(mx, fmaxf(w0[j], w1[j]));
                    }
                }
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 1));
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                if (!valid) {
                    if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                    plo = 0;
                    phi = 0;
                    return;
                }
                const float d32 = fmaxf(-mn / 8.0f, mx / 7.0f);
                const __half d_h = __float2half_rn(d32);
                const float d_q = __half2float(d_h);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(d_h);
                const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
                uint16_t o0 = 0, o1 = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q0 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w0[j] * inv_d))) : 0;
                    const int q1 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w1[j] * inv_d))) : 0;
                    o0 |= (uint16_t) ((q0 & 0xF) << (4 * j));
                    o1 |= (uint16_t) ((q1 & 0xF) << (4 * j));
                    const double e0 = (double) w0[j] - (double) d_q * (double) q0;
                    const double e1 = (double) w1[j] - (double) d_q * (double) q1;
                    esq += e0 * e0 + e1 * e1;
                }
                plo = o0;
                phi = o1;
            };

            do_row(v0, src0, g, p00, p01, err_sq0);
            do_row(v1, src1, 8 + g, p10, p11, err_sq1);
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }

        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq0) * kBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq1) * kBoundSafety);
        }
    }
}

__device__ __forceinline__ void get_scale_min_k4_u8(int sub, const uint8_t* scales, uint8_t& sc, uint8_t& m) {
    if (sub < 4) {
        sc = scales[sub] & 63u;
        m = scales[sub + 4] & 63u;
    } else {
        sc = (scales[sub + 4] & 0x0Fu) | ((scales[sub - 4] >> 6) << 4);
        m = (scales[sub + 4] >> 4) | ((scales[sub] >> 6) << 4);
    }
}

template <bool IS_Q5K>
__global__ void repack_q45_k_tiled_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                          uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ m_tiled,
                                          uint16_t* __restrict__ rho_sb, int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kRhoGroups;
    constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nsb * kBlkBytes;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nsb * kBlkBytes;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const int sb = b >> 3;
            const int sub = b & 7;
            const int pair = sub >> 1;
            const int sh = 4 * (sub & 1);
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;

            auto do_row = [&](bool valid, const uint8_t* rsrc, int row_slot, uint16_t& plo, uint16_t& phi, double& esq) {
                if (!valid) {
                    if (tig == 0) {
                        d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                        m_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                    }
                    return;
                }
                const uint8_t* blk = rsrc + (size_t) sb * kBlkBytes;
                const float d_all = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
                const float m_all = __half2float(__ushort_as_half((uint16_t) blk[2] | ((uint16_t) blk[3] << 8)));
                uint8_t sc_u, mn_u;
                get_scale_min_k4_u8(sub, blk + 4, sc_u, mn_u);
                const double d_sub = (double) d_all * (double) sc_u;
                const double m_sub = (double) m_all * (double) mn_u;
                const double d_eff = IS_Q5K ? (2.0 * d_sub) : d_sub;
                const double off_eff = (IS_Q5K ? 16.5 : 8.0) * d_sub - m_sub;
                const __half d_h = __float2half_rn((float) d_eff);
                const __half m_h = __float2half_rn((float) off_eff);
                const double d_q = (double) __half2float(d_h);
                const double off_q = (double) __half2float(m_h);
                if (tig == 0) {
                    d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(d_h);
                    m_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(m_h);
                }
                const uint8_t* qs = blk + (IS_Q5K ? 48 : 16) + 32 * pair;
                const uint8_t* qh = blk + 16;
                auto pack4 = [&](int base_k) -> uint16_t {
                    uint16_t out_p = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int k = base_k + j;
                        int q = (qs[k] >> sh) & 0x0F;
                        if constexpr (IS_Q5K) {
                            q |= ((qh[k] >> sub) & 1) << 4;
                            const int v = q - 16;
                            const int hi4 = v >> 1;
                            const double lo = (v & 1) ? 0.5 : -0.5;
                            out_p |= (uint16_t) ((hi4 & 0xF) << (4 * j));
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q) + d_sub * lo;
                            esq += e * e;
                        } else {
                            const int hi4 = q - 8;
                            out_p |= (uint16_t) ((hi4 & 0xF) << (4 * j));
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q);
                            esq += e * e;
                        }
                    }
                    return out_p;
                };
                plo = pack4(tig * 4);
                phi = pack4(16 + tig * 4);
            };

            do_row(v0, src0, g, p00, p01, err_sq0);
            do_row(v1, src1, 8 + g, p10, p11, err_sq1);
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }

        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq0) * kBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq1) * kBoundSafety);
        }
    }
}

__global__ void vhead_prep_kernel(const Q81Block* __restrict__ xq, int n_in, int T,
                                  float* __restrict__ x_norm, float* __restrict__ x_norm_sb,
                                  float* __restrict__ x_sum, int32_t* __restrict__ d_max_lo,
                                  unsigned long long* __restrict__ d_seed_best,
                                  unsigned long long* __restrict__ d_best) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = (int) threadIdx.x;
    const int nb32 = n_in >> 5;
    const int bpg = nb32 / kRhoGroups;
    const Q81Block* xt = xq + (size_t) t * (size_t) nb32;

    if (tid == 0) {
        d_max_lo[t] = float_to_ordered(-1e30f);
        d_seed_best[t] = 0ull;
        d_best[t] = 0ull;
    }

    __shared__ double s_blk_sq[256];
    for (int b = tid; b < nb32; b += blockDim.x) {
        const float dx = __low2float(xt[b].ds);
        const int8_t* q = xt[b].qs;
        int s = 0, q_sq = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int v = (int) q[j];
            s += v;
            q_sq += v * v;
        }
        x_sum[(size_t) t * nb32 + b] = (float) s * dx;
        if (nb32 <= 256) {
            s_blk_sq[b] = (double) dx * (double) dx * (double) q_sq;
        }
    }
    __syncthreads();
    if (nb32 <= 256) {
        if (tid == 0) {
            double tot = 0.0;
            for (int g = 0; g < kRhoGroups; ++g) {
                double gs = 0.0;
                const int b0 = g * bpg;
                const int b1 = b0 + bpg;
                for (int b = b0; b < b1; ++b) gs += s_blk_sq[b];
                tot += gs;
                x_norm_sb[(size_t) t * kRhoGroups + g] = (float) sqrt(gs);
            }
            x_norm[t] = (float) sqrt(tot);
        }
    } else {
        __shared__ double s_grp[kRhoGroups];
        if (tid < kRhoGroups) s_grp[tid] = 0.0;
        __syncthreads();
        for (int b = tid; b < nb32; b += blockDim.x) {
            const float dx = __low2float(xt[b].ds);
            const int8_t* q = xt[b].qs;
            int q_sq = 0;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int v = (int) q[j];
                q_sq += v * v;
            }
            const int grp = b / bpg;
            atomicAdd(&s_grp[grp], (double) dx * (double) dx * (double) q_sq);
        }
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
#pragma unroll
            for (int g = 0; g < kRhoGroups; ++g) {
                tot += s_grp[g];
                x_norm_sb[(size_t) t * kRhoGroups + g] = (float) sqrt(s_grp[g]);
            }
            x_norm[t] = (float) sqrt(tot);
        }
    }
}

// ---- Stage 1 Screen: High-occupancy K-chunked INT8 m16n8k32 streaming over 4-bit hi_tiled ----
// MODE: 0 = Q8_0 (k32 + 8*x_sum), 1 = Q6_K (k32, zero-offset), 2 = Q4_K / Q5_K (k32 + m_tiled * x_sum).
// Note: all 128 threads stay active across __syncthreads() in the K-loop (safe for any n_out, even n_tiles % 4 != 0).
template <int MODE, int MAX_NTILES>
__global__ void __launch_bounds__(128) vhead_stage1_tc_kernel(
    const uint2* __restrict__ hi_tiled, const uint16_t* __restrict__ d_tiled, const uint16_t* __restrict__ m_tiled,
    const uint16_t* __restrict__ rho_sb, const Q81Block* __restrict__ xq, const float* __restrict__ x_norm_sb,
    const float* __restrict__ x_sum, int n_in, int n_out, int T,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_seed_best) {
#if STRATA_Q4_BP_SM80
    constexpr bool IS_Q6K = (MODE == 1);
    constexpr bool HAS_OFF = (MODE == 2);
    constexpr int WARPS = 4;
    constexpr int MAX_T = MAX_NTILES * 8;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb32 = n_in >> 5;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = (int) blockIdx.x * WARPS + warp;
    const bool tile_valid = (tile < n_tiles);

    __shared__ alignas(16) int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xsum[IS_Q6K ? 1 : (MAX_T * 8)];
    __shared__ float s_xnorm_sb[MAX_T][kRhoGroups];

    for (int idx = tid; idx < MAX_T * kRhoGroups; idx += 128) {
        const int t = idx / kRhoGroups;
        const int gg = idx - t * kRhoGroups;
        s_xnorm_sb[t][gg] = t < T ? x_norm_sb[(size_t) t * kRhoGroups + gg] : 0.0f;
    }

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = tile_valid && r0 < n_out;
    const bool v1 = tile_valid && r1 < n_out;

    float acc[MAX_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint2* hi2_base = tile_valid ? (hi_tiled + (size_t) tile * nb32 * 32u + lane) : nullptr;
    const uint16_t* dt_base = tile_valid ? (d_tiled + (size_t) tile * nb32 * 16u) : nullptr;
    const uint16_t* mt_base = (tile_valid && HAS_OFF) ? (m_tiled + (size_t) tile * nb32 * 16u) : nullptr;

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        for (int idx = tid; idx < MAX_T * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            if (t < T) {
                const Q81Block& blk = xq[(size_t) t * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[idx] = (MODE == 0) ? (16.0f * dx) : dx;
                if constexpr (HAS_OFF) {
                    s_xsum[idx] = x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                } else if constexpr (!IS_Q6K) {
                    s_xsum[idx] = 8.0f * x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                }
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(src32[0], src32[1], src32[2], src32[3]);
                dst4[1] = make_uint4(src32[4], src32[5], src32[6], src32[7]);
            } else {
                s_dx[idx] = 0.0f;
                if constexpr (!IS_Q6K) s_xsum[idx] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tile_valid) {
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const uint2 pk = __ldg(hi2_base + (size_t) (k_blk0 + b) * 32u);
                const uint32_t a0 = unpack_s4x4((uint16_t) (pk.x & 0xFFFFu));
                const uint32_t a1 = unpack_s4x4((uint16_t) (pk.x >> 16));
                const uint32_t a2 = unpack_s4x4((uint16_t) (pk.y & 0xFFFFu));
                const uint32_t a3 = unpack_s4x4((uint16_t) (pk.y >> 16));
                const uint16_t* db = dt_base + (size_t) (k_blk0 + b) * 16u;
                const float dw0 = __half2float(__ushort_as_half(__ldg(db + g)));
                const float dw1 = __half2float(__ushort_as_half(__ldg(db + 8 + g)));
                float off0 = 0.0f, off1 = 0.0f;
                if constexpr (HAS_OFF) {
                    const uint16_t* mb = mt_base + (size_t) (k_blk0 + b) * 16u;
                    off0 = __half2float(__ushort_as_half(__ldg(mb + g)));
                    off1 = __half2float(__ushort_as_half(__ldg(mb + 8 + g)));
                }

#pragma unroll
                for (int nt = 0; nt < MAX_NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const float f0 = i32_to_f32_fast_0x4B400000(d[0]);
                    const float f1 = i32_to_f32_fast_0x4B400000(d[1]);
                    const float f2 = i32_to_f32_fast_0x4B400000(d[2]);
                    const float f3 = i32_to_f32_fast_0x4B400000(d[3]);
                    if constexpr (IS_Q6K) {
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], f0, acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], f1, acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], f2, acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], f3, acc[nt][3]);
                    } else if constexpr (HAS_OFF) {
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], f0, fmaf(off0, s_xsum[t0 * 8 + b], acc[nt][0]));
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], f1, fmaf(off0, s_xsum[t1 * 8 + b], acc[nt][1]));
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], f2, fmaf(off1, s_xsum[t0 * 8 + b], acc[nt][2]));
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], f3, fmaf(off1, s_xsum[t1 * 8 + b], acc[nt][3]));
                    } else {
                        acc[nt][0] = fmaf(dw0, fmaf(s_dx[t0 * 8 + b], f0, s_xsum[t0 * 8 + b]), acc[nt][0]);
                        acc[nt][1] = fmaf(dw0, fmaf(s_dx[t1 * 8 + b], f1, s_xsum[t1 * 8 + b]), acc[nt][1]);
                        acc[nt][2] = fmaf(dw1, fmaf(s_dx[t0 * 8 + b], f2, s_xsum[t0 * 8 + b]), acc[nt][2]);
                        acc[nt][3] = fmaf(dw1, fmaf(s_dx[t1 * 8 + b], f3, s_xsum[t1 * 8 + b]), acc[nt][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!tile_valid) return;

    // Load 8 fp16 per-group residual norms in a single 16B coalesced transaction per row
    float r0_g[kRhoGroups], r1_g[kRhoGroups];
    {
        const uint4 pk0 = v0 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + (size_t) r0 * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pk1 = v1 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + (size_t) r1 * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const __half2* h0 = reinterpret_cast<const __half2*>(&pk0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&pk1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __half22float2(h0[j]);
            const float2 f1 = __half22float2(h1[j]);
            r0_g[2 * j + 0] = f0.x; r0_g[2 * j + 1] = f0.y;
            r1_g[2 * j + 0] = f1.x; r1_g[2 * j + 1] = f1.y;
        }
    }

#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        const int ts[2] = {t0, t1};
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int tc = ts[c];
            const bool active = tc < T;
            const float ap0 = acc[nt][c];
            const float ap1 = acc[nt][2 + c];
            float rad0 = 0.0f, rad1 = 0.0f;
            if (active) {
#pragma unroll
                for (int gg = 0; gg < kRhoGroups; ++gg) {
                    const float xn = s_xnorm_sb[tc][gg];
                    if (xn > 0.0f) {
                        if (r0_g[gg] > 0.0f) rad0 = fmaf(r0_g[gg], xn, rad0);
                        if (r1_g[gg] > 0.0f) rad1 = fmaf(r1_g[gg], xn, rad1);
                    }
                }
                // Guard FP32 accumulation differences across all 4 quant formats
                rad0 += 1e-3f * fabsf(ap0) + 1e-4f;
                rad1 += 1e-3f * fabsf(ap1) + 1e-4f;
            }
            const float lo0 = (active && v0) ? (ap0 - rad0) : -1e30f;
            const float hi0 = (active && v0) ? (ap0 + rad0) : -1e38f;
            const float lo1 = (active && v1) ? (ap1 - rad1) : -1e30f;
            const float hi1 = (active && v1) ? (ap1 + rad1) : -1e38f;

            float tile_lo = fmaxf(lo0, lo1);
            float tile_hi = fmaxf(hi0, hi1);

            const float my_ap0 = (active && v0) ? ap0 : -1e38f;
            const float my_ap1 = (active && v1) ? ap1 : -1e38f;
            float best_ap = (my_ap1 > my_ap0) ? my_ap1 : my_ap0;
            int32_t best_r = (my_ap1 > my_ap0) ? r1 : r0;
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                tile_lo = fmaxf(tile_lo, __shfl_xor_sync(0xffffffffu, tile_lo, o));
                tile_hi = fmaxf(tile_hi, __shfl_xor_sync(0xffffffffu, tile_hi, o));
                const float o_ap = __shfl_xor_sync(0xffffffffu, best_ap, o);
                const int32_t o_r = __shfl_xor_sync(0xffffffffu, best_r, o);
                if (o_ap > best_ap || (o_ap == best_ap && o_r < best_r)) {
                    best_ap = o_ap;
                    best_r = o_r;
                }
            }
            if (active && g == 0) {
                d_tile_hi[(size_t) tc * (size_t) n_tiles + (size_t) tile] = tile_hi;
                if (tile_lo > ordered_to_float(*reinterpret_cast<volatile int32_t*>(d_max_lo + tc))) {
                    atomic_max_float(d_max_lo + tc, tile_lo);
                }
                const unsigned long long seed_cand = pack_val_row(best_ap, best_r);
                if (seed_cand > *reinterpret_cast<volatile unsigned long long*>(d_seed_best + tc)) {
                    atomicMax(d_seed_best + tc, seed_cand);
                }
            }
        }
    }
#else
    (void) hi_tiled; (void) d_tiled; (void) m_tiled; (void) rho_sb; (void) xq; (void) x_norm_sb; (void) x_sum;
    (void) n_in; (void) n_out; (void) T; (void) d_max_lo; (void) d_tile_hi; (void) d_seed_best;
#endif
}

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
__device__ __forceinline__ int vh_dpp_xor_i(int bits, int offset) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    if (offset == 1) return __builtin_amdgcn_mov_dpp(bits, 0xB1, 0xF, 0xF, false);
    if (offset == 2) return __builtin_amdgcn_mov_dpp(bits, 0x4E, 0xF, 0xF, false);
    if (offset == 4) return __builtin_amdgcn_update_dpp(bits, bits, 0x164, 0xF, 0xF, false);
    if (offset == 8) return __builtin_amdgcn_update_dpp(bits, bits, 0x168, 0xF, 0xF, false);
    if (offset == 16) return __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xFEDCBA98u, false, false);
#endif
    return __shfl_xor_sync(0xffffffffu, bits, offset);
}

__device__ __forceinline__ float vh_dpp_xor_f(float v, int offset) {
    return __int_as_float(vh_dpp_xor_i(__float_as_int(v), offset));
}

// Wave32 HIP Stage 1 Screen: streams 4-bit hi_tiled with 100% coalesced uint2 loads and STRATA_DP4A (v_dot4_i32_iu8).
// Uses the exact same hi_tiled / d_tiled / m_tiled / rho_sb layout as the CUDA SM80+ kernel:
//   g = lane >> 2 (row 0..7 and row 8..15), tig = lane & 3 (4 lanes cover all 32 elements of each Q8_1 block).
template <int MODE, int MAX_T>
__global__ void __launch_bounds__(256) vhead_stage1_hip_kernel(
    const uint2* __restrict__ hi_tiled, const uint16_t* __restrict__ d_tiled, const uint16_t* __restrict__ m_tiled,
    const uint16_t* __restrict__ rho_sb, const Q81Block* __restrict__ xq, const float* __restrict__ x_norm_sb,
    const float* __restrict__ x_sum, int n_in, int n_out, int T,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_seed_best) {
    constexpr bool IS_Q6K = (MODE == 1);
    constexpr bool HAS_OFF = (MODE == 2);
    constexpr int WARPS = 8;
    constexpr int kPreloadMaxNb = (MAX_T <= 4) ? 64 : 8;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb32 = n_in >> 5;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = (int) blockIdx.x * WARPS + warp;
    const bool tile_valid = (tile < n_tiles);

    __shared__ alignas(16) uint32_t s_xq[MAX_T * kPreloadMaxNb * 8];
    __shared__ float s_dx[MAX_T * kPreloadMaxNb];
    __shared__ float s_xsum[IS_Q6K ? 1 : (MAX_T * kPreloadMaxNb)];
    __shared__ float s_xnorm_sb[MAX_T][kRhoGroups];
    __shared__ float s_blk_lo[WARPS];
    __shared__ unsigned long long s_blk_seed[WARPS];

    for (int idx = tid; idx < MAX_T * kRhoGroups; idx += 256) {
        const int t = idx / kRhoGroups;
        const int gg = idx - t * kRhoGroups;
        s_xnorm_sb[t][gg] = t < T ? x_norm_sb[(size_t) t * kRhoGroups + gg] : 0.0f;
    }

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = tile_valid && r0 < n_out;
    const bool v1 = tile_valid && r1 < n_out;

    float acc0[MAX_T], acc1[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    const uint2* hi2_base = tile_valid ? (hi_tiled + (size_t) tile * nb32 * 32u + lane) : nullptr;
    const uint16_t* dt_base = tile_valid ? (d_tiled + (size_t) tile * nb32 * 16u) : nullptr;
    const uint16_t* mt_base = (tile_valid && HAS_OFF) ? (m_tiled + (size_t) tile * nb32 * 16u) : nullptr;

    const int k_step = (nb32 <= kPreloadMaxNb) ? nb32 : kPreloadMaxNb;

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += k_step) {
        const int chunk_nb = min(k_step, nb32 - k_blk0);
        const int total_blks = T * chunk_nb;
        for (int idx = tid; idx < total_blks; idx += 256) {
            const int t = idx / chunk_nb;
            const int b = idx - t * chunk_nb;
            const int slot = t * k_step + b;
            const Q81Block& blk = xq[(size_t) t * nb32 + k_blk0 + b];
            const float dx = __low2float(blk.ds);
            s_dx[slot] = (MODE == 0) ? (16.0f * dx) : dx;
            if constexpr (HAS_OFF) {
                s_xsum[slot] = x_sum[(size_t) t * nb32 + (k_blk0 + b)];
            } else if constexpr (!IS_Q6K) {
                s_xsum[slot] = 8.0f * x_sum[(size_t) t * nb32 + (k_blk0 + b)];
            }
            const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
            uint32_t* dst32 = s_xq + slot * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) dst32[j] = src32[j];
        }
        __syncthreads();

        if (tile_valid) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
            __builtin_amdgcn_s_setprio(3);
#endif
            int b = 0;
            // 2-block load-ahead with direct L1-broadcast d_tiled[g]/d_tiled[8+g] (eliminates 128 ds_bpermute/tile!)
            for (; b + 1 < chunk_nb; b += 2) {
                const int kb0 = k_blk0 + b;
                const int kb1 = kb0 + 1;
                const uint2 pk0 = __ldg(hi2_base + (size_t) kb0 * 32u);
                const uint2 pk1 = __ldg(hi2_base + (size_t) kb1 * 32u);
                const float dw0_0 = __half2float(__ushort_as_half(__ldg(dt_base + (size_t) kb0 * 16u + g)));
                const float dw1_0 = __half2float(__ushort_as_half(__ldg(dt_base + (size_t) kb0 * 16u + 8 + g)));
                const float dw0_1 = __half2float(__ushort_as_half(__ldg(dt_base + (size_t) kb1 * 16u + g)));
                const float dw1_1 = __half2float(__ushort_as_half(__ldg(dt_base + (size_t) kb1 * 16u + 8 + g)));
                float off0_0 = 0.0f, off1_0 = 0.0f, off0_1 = 0.0f, off1_1 = 0.0f;
                if constexpr (HAS_OFF) {
                    off0_0 = __half2float(__ushort_as_half(__ldg(mt_base + (size_t) kb0 * 16u + g)));
                    off1_0 = __half2float(__ushort_as_half(__ldg(mt_base + (size_t) kb0 * 16u + 8 + g)));
                    off0_1 = __half2float(__ushort_as_half(__ldg(mt_base + (size_t) kb1 * 16u + g)));
                    off1_1 = __half2float(__ushort_as_half(__ldg(mt_base + (size_t) kb1 * 16u + 8 + g)));
                }
                const uint32_t a0_0 = unpack_s4x4((uint16_t) (pk0.x & 0xFFFFu));
                const uint32_t a1_0 = unpack_s4x4((uint16_t) (pk0.x >> 16));
                const uint32_t a2_0 = unpack_s4x4((uint16_t) (pk0.y & 0xFFFFu));
                const uint32_t a3_0 = unpack_s4x4((uint16_t) (pk0.y >> 16));
                const uint32_t a0_1 = unpack_s4x4((uint16_t) (pk1.x & 0xFFFFu));
                const uint32_t a1_1 = unpack_s4x4((uint16_t) (pk1.x >> 16));
                const uint32_t a2_1 = unpack_s4x4((uint16_t) (pk1.y & 0xFFFFu));
                const uint32_t a3_1 = unpack_s4x4((uint16_t) (pk1.y >> 16));
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < T) {
                        const int tb0 = t * k_step + b;
                        const int tb1 = tb0 + 1;
                        const uint32_t u0_0 = s_xq[tb0 * 8 + tig];
                        const uint32_t u1_0 = s_xq[tb0 * 8 + 4 + tig];
                        const uint32_t u0_1 = s_xq[tb1 * 8 + tig];
                        const uint32_t u1_1 = s_xq[tb1 * 8 + 4 + tig];
                        const int32_t d0_0 = STRATA_DP4A((int) a0_0, (int) u0_0, STRATA_DP4A((int) a2_0, (int) u1_0, 0));
                        const int32_t d1_0 = STRATA_DP4A((int) a1_0, (int) u0_0, STRATA_DP4A((int) a3_0, (int) u1_0, 0));
                        const int32_t d0_1 = STRATA_DP4A((int) a0_1, (int) u0_1, STRATA_DP4A((int) a2_1, (int) u1_1, 0));
                        const int32_t d1_1 = STRATA_DP4A((int) a1_1, (int) u0_1, STRATA_DP4A((int) a3_1, (int) u1_1, 0));
                        const float dx0 = s_dx[tb0];
                        const float dx1 = s_dx[tb1];
                        if constexpr (IS_Q6K) {
                            acc0[t] = fmaf(dw0_0 * dx0, (float) d0_0, acc0[t]);
                            acc1[t] = fmaf(dw1_0 * dx0, (float) d1_0, acc1[t]);
                            acc0[t] = fmaf(dw0_1 * dx1, (float) d0_1, acc0[t]);
                            acc1[t] = fmaf(dw1_1 * dx1, (float) d1_1, acc1[t]);
                        } else if constexpr (HAS_OFF) {
                            const float xs0 = (tig == 0) ? s_xsum[tb0] : 0.0f;
                            const float xs1 = (tig == 0) ? s_xsum[tb1] : 0.0f;
                            acc0[t] = fmaf(dw0_0 * dx0, (float) d0_0, fmaf(off0_0, xs0, acc0[t]));
                            acc1[t] = fmaf(dw1_0 * dx0, (float) d1_0, fmaf(off1_0, xs0, acc1[t]));
                            acc0[t] = fmaf(dw0_1 * dx1, (float) d0_1, fmaf(off0_1, xs1, acc0[t]));
                            acc1[t] = fmaf(dw1_1 * dx1, (float) d1_1, fmaf(off1_1, xs1, acc1[t]));
                        } else {
                            const float xs0 = (tig == 0) ? s_xsum[tb0] : 0.0f;
                            const float xs1 = (tig == 0) ? s_xsum[tb1] : 0.0f;
                            acc0[t] = fmaf(dw0_0, fmaf(dx0, (float) d0_0, xs0), acc0[t]);
                            acc1[t] = fmaf(dw1_0, fmaf(dx0, (float) d1_0, xs0), acc1[t]);
                            acc0[t] = fmaf(dw0_1, fmaf(dx1, (float) d0_1, xs1), acc0[t]);
                            acc1[t] = fmaf(dw1_1, fmaf(dx1, (float) d1_1, xs1), acc1[t]);
                        }
                    }
                }
            }
            for (; b < chunk_nb; ++b) {
                const int kb = k_blk0 + b;
                const uint2 pk = __ldg(hi2_base + (size_t) kb * 32u);
                const float dw0 = __half2float(__ushort_as_half(__ldg(dt_base + (size_t) kb * 16u + g)));
                const float dw1 = __half2float(__ushort_as_half(__ldg(dt_base + (size_t) kb * 16u + 8 + g)));
                float off0 = 0.0f, off1 = 0.0f;
                if constexpr (HAS_OFF) {
                    off0 = __half2float(__ushort_as_half(__ldg(mt_base + (size_t) kb * 16u + g)));
                    off1 = __half2float(__ushort_as_half(__ldg(mt_base + (size_t) kb * 16u + 8 + g)));
                }
                const uint32_t a0 = unpack_s4x4((uint16_t) (pk.x & 0xFFFFu));
                const uint32_t a1 = unpack_s4x4((uint16_t) (pk.x >> 16));
                const uint32_t a2 = unpack_s4x4((uint16_t) (pk.y & 0xFFFFu));
                const uint32_t a3 = unpack_s4x4((uint16_t) (pk.y >> 16));
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < T) {
                        const int tb = t * k_step + b;
                        const uint32_t u0 = s_xq[tb * 8 + tig];
                        const uint32_t u1 = s_xq[tb * 8 + 4 + tig];
                        const int32_t d0 = STRATA_DP4A((int) a0, (int) u0, STRATA_DP4A((int) a2, (int) u1, 0));
                        const int32_t d1 = STRATA_DP4A((int) a1, (int) u0, STRATA_DP4A((int) a3, (int) u1, 0));
                        const float dx = s_dx[tb];
                        if constexpr (IS_Q6K) {
                            acc0[t] = fmaf(dw0 * dx, (float) d0, acc0[t]);
                            acc1[t] = fmaf(dw1 * dx, (float) d1, acc1[t]);
                        } else if constexpr (HAS_OFF) {
                            const float xs = (tig == 0) ? s_xsum[tb] : 0.0f;
                            acc0[t] = fmaf(dw0 * dx, (float) d0, fmaf(off0, xs, acc0[t]));
                            acc1[t] = fmaf(dw1 * dx, (float) d1, fmaf(off1, xs, acc1[t]));
                        } else {
                            const float xs = (tig == 0) ? s_xsum[tb] : 0.0f;
                            acc0[t] = fmaf(dw0, fmaf(dx, (float) d0, xs), acc0[t]);
                            acc1[t] = fmaf(dw1, fmaf(dx, (float) d1, xs), acc1[t]);
                        }
                    }
                }
            }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
            __builtin_amdgcn_s_setprio(0);
#endif
        }
        if (k_blk0 + k_step < nb32) __syncthreads();
    }

    float r0_g[kRhoGroups], r1_g[kRhoGroups];
    if (tile_valid && tig == 0) {
        const uint4 pk0 = v0 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + (size_t) r0 * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pk1 = v1 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + (size_t) r1 * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const __half2* h0 = reinterpret_cast<const __half2*>(&pk0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&pk1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __half22float2(h0[j]);
            const float2 f1 = __half22float2(h1[j]);
            r0_g[2 * j + 0] = f0.x; r0_g[2 * j + 1] = f0.y;
            r1_g[2 * j + 0] = f1.x; r1_g[2 * j + 1] = f1.y;
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t >= T) break;
        float tile_lo = -1e30f;
        float tile_hi = -1e38f;
        float best_ap = -1e38f;
        int32_t best_r = r0;
        if (tile_valid) {
            float ap0 = acc0[t];
            float ap1 = acc1[t];
            ap0 += vh_dpp_xor_f(ap0, 1);
            ap0 += vh_dpp_xor_f(ap0, 2);
            ap1 += vh_dpp_xor_f(ap1, 1);
            ap1 += vh_dpp_xor_f(ap1, 2);
            if (tig == 0) {
                float rad0 = 0.0f, rad1 = 0.0f;
#pragma unroll
                for (int gg = 0; gg < kRhoGroups; ++gg) {
                    const float xn = s_xnorm_sb[t][gg];
                    if (xn > 0.0f) {
                        if (r0_g[gg] > 0.0f) rad0 = fmaf(r0_g[gg], xn, rad0);
                        if (r1_g[gg] > 0.0f) rad1 = fmaf(r1_g[gg], xn, rad1);
                    }
                }
                rad0 += 1e-3f * fabsf(ap0) + 1e-4f;
                rad1 += 1e-3f * fabsf(ap1) + 1e-4f;
                const float lo0 = v0 ? (ap0 - rad0) : -1e30f;
                const float hi0 = v0 ? (ap0 + rad0) : -1e38f;
                const float lo1 = v1 ? (ap1 - rad1) : -1e30f;
                const float hi1 = v1 ? (ap1 + rad1) : -1e38f;
                tile_lo = fmaxf(lo0, lo1);
                tile_hi = fmaxf(hi0, hi1);
                const float my_ap0 = v0 ? ap0 : -1e38f;
                const float my_ap1 = v1 ? ap1 : -1e38f;
                best_ap = (my_ap1 > my_ap0) ? my_ap1 : my_ap0;
                best_r = (my_ap1 > my_ap0) ? r1 : r0;
            }
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                tile_lo = fmaxf(tile_lo, vh_dpp_xor_f(tile_lo, o));
                tile_hi = fmaxf(tile_hi, vh_dpp_xor_f(tile_hi, o));
                const float o_ap = vh_dpp_xor_f(best_ap, o);
                const int32_t o_r = (int32_t) vh_dpp_xor_i((int) best_r, o);
                if (o_ap > best_ap || (o_ap == best_ap && o_r < best_r)) {
                    best_ap = o_ap;
                    best_r = o_r;
                }
            }
        }
        if (lane == 0) {
            if (tile_valid) d_tile_hi[(size_t) t * (size_t) n_tiles + (size_t) tile] = tile_hi;
            s_blk_lo[warp] = tile_valid ? tile_lo : -1e30f;
            s_blk_seed[warp] = tile_valid ? pack_val_row(best_ap, best_r) : 0ull;
        }
        __syncthreads();
        if (tid == 0) {
            float blo = s_blk_lo[0];
            unsigned long long bseed = s_blk_seed[0];
#pragma unroll
            for (int w = 1; w < WARPS; ++w) {
                if (s_blk_lo[w] > blo) blo = s_blk_lo[w];
                if (s_blk_seed[w] > bseed) bseed = s_blk_seed[w];
            }
            if (blo > ordered_to_float(*reinterpret_cast<volatile int32_t*>(d_max_lo + t))) {
                atomic_max_float(d_max_lo + t, blo);
            }
            if (bseed > *reinterpret_cast<volatile unsigned long long*>(d_seed_best + t)) {
                atomicMax(d_seed_best + t, bseed);
            }
        }
        if (t + 1 < T) __syncthreads();
    }
}
#endif

// ---- Exact dot helpers for Seed & Stage 2 (bit-exact with native_mmvq.cu) ----

__device__ __forceinline__ uint32_t lm_load_u32_b2(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) __ldg(h) | ((uint32_t) __ldg(h + 1) << 16);
}

__device__ __forceinline__ float exact_dot_q8_0_warp(const uint8_t* __restrict__ raw_w, int row,
                                                     const Q81Block* __restrict__ xt, int nb32, int lane) {
    const uint8_t* rsrc = raw_w + (size_t) row * (size_t) nb32 * 34u;
    float sum = 0.0f;
    for (int b = lane; b < nb32; b += 32) {
        const uint8_t* blk = rsrc + (size_t) b * 34u;
        const float dw = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const float dx = __low2float(xt[b].ds);
        const int* x4 = reinterpret_cast<const int*>(xt[b].qs);
        int dot = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int wv = (int) lm_load_u32_b2(blk + 2 + j * 4);
            dot = STRATA_DP4A(wv, x4[j], dot);
        }
        sum = fmaf(dw * dx, (float) dot, sum);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    return sum;
}

__device__ __forceinline__ float exact_dot_q6_k_warp(const uint8_t* __restrict__ raw_w, int row,
                                                     const Q81Block* __restrict__ xt, int n_in, int lane) {
    const int nsb = n_in >> 8;
    const uint8_t* rsrc = raw_w + (size_t) row * (size_t) nsb * 210u;
    float sum = 0.0f;
    const int total_items = nsb * 32;
    for (int item = lane; item < total_items; item += 32) {
        const int sb = item >> 5;
        const int iqs = item & 31;
        const uint8_t* blk = rsrc + (size_t) sb * 210u;
        const int half32 = iqs >> 4;
        const int rem16 = iqs & 15;
        const int bq8_offset = 4 * half32 + (rem16 >> 3);
        const int scale_offset = 8 * half32 + (rem16 >> 2);
        const int vh_shift = 2 * (rem16 >> 3);
        const uint32_t vl = lm_load_u32_b2(blk + iqs * 4);
        const uint32_t vh_raw = lm_load_u32_b2(blk + 128 + (8 * half32 + (rem16 & 7)) * 4);
        const uint32_t vh = vh_raw >> vh_shift;
        const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192) + scale_offset;
        const float d_all = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 208))));
        const int u_idx = iqs & 7;
        const Q81Block* xb = xt + sb * 8;
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int sc = (int) __ldg(scales + 4 * i);
            const uint32_t vil = (vl >> (4 * i)) & 0x0F0F0F0Fu;
            const uint32_t vih = ((vh >> (4 * i)) << 4) & 0x30303030u;
            const uint32_t u4 = vil | vih;
            const uint32_t vi = ((u4 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            const int u = reinterpret_cast<const int*>(xb[bq8_offset + 2 * i].qs)[u_idx];
            const float d8 = __low2float(xb[bq8_offset + 2 * i].ds);
            sumf += d8 * (float) (STRATA_DP4A((int) vi, u, 0) * sc);
        }
        sum += d_all * sumf;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    return sum;
}

template <bool IS_Q5K>
__device__ __forceinline__ float exact_dot_q45_k_warp(const uint8_t* __restrict__ raw_w, int row,
                                                      const Q81Block* __restrict__ xt, int n_in, int lane) {
    const int nb32 = n_in >> 5;
    const int nsb = n_in >> 8;
    constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
    const uint8_t* rsrc = raw_w + (size_t) row * (size_t) nsb * kBlkBytes;
    float sum = 0.0f;
    for (int b = lane; b < nb32; b += 32) {
        const int sb = b >> 3;
        const int sub = b & 7;
        const int pair = sub >> 1;
        const int sh = 4 * (sub & 1);
        const uint8_t* blk = rsrc + (size_t) sb * kBlkBytes;
        const float d_all = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const float m_all = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 2))));
        uint8_t sc_u, mn_u;
        get_scale_min_k4_u8(sub, blk + 4, sc_u, mn_u);
        const float d_sub = d_all * (float) sc_u;
        const float m_sub = m_all * (float) mn_u;
        const float dx = __low2float(xt[b].ds);
        const int* x4 = reinterpret_cast<const int*>(xt[b].qs);
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk + (IS_Q5K ? 48 : 16) + 32 * pair);
        const uint32_t* qh32 = reinterpret_cast<const uint32_t*>(blk + 16);
        int dot1 = 0, sumq = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t ql = __ldg(qs32 + j);
            uint32_t wv = (ql >> sh) & 0x0F0F0F0Fu;
            if constexpr (IS_Q5K) {
                const uint32_t h4 = __ldg(qh32 + j);
                wv |= ((h4 >> sub) & 0x01010101u) << 4;
            }
            dot1 = STRATA_DP4A((int) wv, x4[j], dot1);
            sumq = STRATA_DP4A(0x01010101, x4[j], sumq);
        }
        sum = fmaf(d_sub * dx, (float) dot1, fmaf(-m_sub * dx, (float) sumq, sum));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    return sum;
}

template <int TYPE>
__device__ __forceinline__ float exact_dot_dispatch(const uint8_t* __restrict__ raw_w, int row,
                                                    const Q81Block* __restrict__ xt, int n_in, int lane) {
    if constexpr (TYPE == kTypeQ6_K) return exact_dot_q6_k_warp(raw_w, row, xt, n_in, lane);
    else if constexpr (TYPE == kTypeQ4_K) return exact_dot_q45_k_warp<false>(raw_w, row, xt, n_in, lane);
    else if constexpr (TYPE == kTypeQ5_K) return exact_dot_q45_k_warp<true>(raw_w, row, xt, n_in, lane);
    else return exact_dot_q8_0_warp(raw_w, row, xt, n_in >> 5, lane);
}

template <int TYPE>
__global__ void __launch_bounds__(32) vhead_eval_seed_kernel(
    const uint8_t* __restrict__ raw_w, const Q81Block* __restrict__ xq, int n_in, int n_out,
    const unsigned long long* __restrict__ d_seed_best,
    int32_t* __restrict__ d_max_lo, unsigned long long* __restrict__ d_best) {
    const int t = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const unsigned long long seed_pk = d_seed_best[t];
    if (seed_pk == 0ull) return;
    const int row = (int) (0xFFFFFFFFu - (uint32_t) (seed_pk & 0xFFFFFFFFull));
    if (row < 0 || row >= n_out) return;
    const int nb32 = n_in >> 5;
    const Q81Block* xt = xq + (size_t) t * (size_t) nb32;
    const float val = exact_dot_dispatch<TYPE>(raw_w, row, xt, n_in, lane);
    if (lane == 0 && isfinite(val)) {
        atomic_max_float(d_max_lo + t, val);
        atomicMax(d_best + t, pack_val_row(val, row));
    }
}

template <int TYPE>
__global__ void __launch_bounds__(128) vhead_stage2_tiles_kernel(
    const uint8_t* __restrict__ raw_w, const Q81Block* __restrict__ xq, int n_in, int n_out, int n_tiles,
    int32_t* __restrict__ d_max_lo, const float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_best) {
    constexpr int kSmemBlocks = 256;
    __shared__ Q81Block s_xt[kSmemBlocks];
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb32 = n_in >> 5;
    const Q81Block* g_xt = xq + (size_t) t * (size_t) nb32;
    const Q81Block* xt = g_xt;
    if (nb32 <= kSmemBlocks) {
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(g_xt);
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(s_xt);
        const int n_words = nb32 * (int) (sizeof(Q81Block) / 4u);
        for (int i = tid; i < n_words; i += 128) dst32[i] = src32[i];
        __syncthreads();
        xt = s_xt;
    }

    float cur_lo = 0.0f;
    if (lane == 0) cur_lo = ordered_to_float(*reinterpret_cast<const volatile int32_t*>(d_max_lo + t));
    cur_lo = __shfl_sync(0xffffffffu, cur_lo, 0);
    const float* th = d_tile_hi + (size_t) t * (size_t) n_tiles;

    unsigned long long best = 0ull;

    // All 4 warps cooperate on each surviving 16-row tile (4 rows/warp instead of 16 rows/warp),
    // dynamically tightening d_max_lo[t] with verified exact logits for lossless mid-scan pruning.
    // Broadcast cur_lo across all 32 lanes of the warp so branch decisions are strictly warp-uniform.
    for (int tile = (int) blockIdx.x; tile < n_tiles; tile += (int) gridDim.x) {
        const float hi_t = th[tile];
        if (hi_t < cur_lo) continue;
        if (lane == 0) cur_lo = ordered_to_float(*reinterpret_cast<const volatile int32_t*>(d_max_lo + t));
        cur_lo = __shfl_sync(0xffffffffu, cur_lo, 0);
        if (hi_t < cur_lo) continue;
        const int r0 = tile << 4;
        const int r_end = min(r0 + 16, n_out);
        for (int row = r0 + warp; row < r_end; row += 4) {
            const float val = exact_dot_dispatch<TYPE>(raw_w, row, xt, n_in, lane);
            if (lane == 0 && isfinite(val)) {
                const unsigned long long cand = pack_val_row(val, row);
                if (cand > best) best = cand;
                if (val > cur_lo) {
                    atomic_max_float(d_max_lo + t, val);
                    cur_lo = val;
                }
            }
        }
        cur_lo = __shfl_sync(0xffffffffu, cur_lo, 0);
    }
    if (lane == 0 && best != 0ull) {
        atomicMax(d_best + t, best);
    }
}

__global__ void vhead_extract_tokens_kernel(const unsigned long long* __restrict__ d_best, int T,
                                            int32_t* __restrict__ out_tokens) {
    const int t = (int) threadIdx.x;
    if (t < T) {
        const unsigned long long packed = d_best[t];
        out_tokens[t] = (packed != 0ull) ? (int32_t) (0xFFFFFFFFu - (uint32_t) (packed & 0xFFFFFFFFull)) : 0;
    }
}

__global__ void vhead_extract_likeliest_kernel(const unsigned long long* __restrict__ d_best, int T,
                                               Likeliest* __restrict__ out_picks) {
    const int t = (int) threadIdx.x;
    if (t < T) {
        const unsigned long long packed = d_best[t];
        const bool valid =
            (packed != 0ull) && isfinite(ordered_to_float((int32_t) ((uint32_t) (packed >> 32) ^ 0x80000000u)));
        out_picks[t].token = valid ? (int32_t) (0xFFFFFFFFu - (uint32_t) (packed & 0xFFFFFFFFull)) : 0;
        out_picks[t].prob = valid ? 1.0f : 0.0f;
    }
}

bool launch_stages(Q4BitplaneHead* h, const void* x_q8_1, int T, cudaStream_t s) {
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const bool is_q6k = (h->type == kTypeQ6_K);
    const bool has_off = (h->type == kTypeQ4_K || h->type == kTypeQ5_K);

    vhead_prep_kernel<<<(unsigned) T, 128, 0, s>>>(xq, h->n_in, T, h->d_x_norm, h->d_x_norm_sb,
                                                   h->d_x_sum, h->d_max_lo, h->d_seed_best, h->d_best);

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    const unsigned grid_s1 = (unsigned) ((h->n_tiles + 7) / 8);
    auto launch_hip_s1 = [&](auto mode_tag) {
        constexpr int M = decltype(mode_tag)::value;
        const uint16_t* mt = (M == 2) ? h->m_tiled : nullptr;
        if (T == 1)
            vhead_stage1_hip_kernel<M, 1><<<grid_s1, 256, 0, s>>>(h->hi_tiled, h->d_tiled, mt, h->rho_sb, xq,
                                                                  h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                  h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        else if (T <= 4)
            vhead_stage1_hip_kernel<M, 4><<<grid_s1, 256, 0, s>>>(h->hi_tiled, h->d_tiled, mt, h->rho_sb, xq,
                                                                  h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                  h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        else if (T <= 8)
            vhead_stage1_hip_kernel<M, 8><<<grid_s1, 256, 0, s>>>(h->hi_tiled, h->d_tiled, mt, h->rho_sb, xq,
                                                                  h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                  h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        else
            vhead_stage1_hip_kernel<M, 16><<<grid_s1, 256, 0, s>>>(h->hi_tiled, h->d_tiled, mt, h->rho_sb, xq,
                                                                   h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                   h->d_max_lo, h->d_tile_hi, h->d_seed_best);
    };
    if (is_q6k) launch_hip_s1(std::integral_constant<int, 1>{});
    else if (has_off) launch_hip_s1(std::integral_constant<int, 2>{});
    else launch_hip_s1(std::integral_constant<int, 0>{});
#else
    const unsigned grid_s1 = (unsigned) ((h->n_tiles + 3) / 4);
    const int ntiles = T <= 8 ? 1 : 2;

    if (is_q6k) {
        if (ntiles == 1)
            vhead_stage1_tc_kernel<1, 1><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        else
            vhead_stage1_tc_kernel<1, 2><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
    } else if (has_off) {
        if (ntiles == 1)
            vhead_stage1_tc_kernel<2, 1><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        else
            vhead_stage1_tc_kernel<2, 2><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
    } else {
        if (ntiles == 1)
            vhead_stage1_tc_kernel<0, 1><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        else
            vhead_stage1_tc_kernel<0, 2><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
    }
#endif

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    const dim3 grid_s2(80u, (unsigned) T);
#else
    const dim3 grid_s2(64u, (unsigned) T);
#endif
    if (h->type == kTypeQ6_K) {
        vhead_eval_seed_kernel<kTypeQ6_K><<<(unsigned) T, 32, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vhead_stage2_tiles_kernel<kTypeQ6_K><<<grid_s2, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    } else if (h->type == kTypeQ4_K) {
        vhead_eval_seed_kernel<kTypeQ4_K><<<(unsigned) T, 32, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vhead_stage2_tiles_kernel<kTypeQ4_K><<<grid_s2, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    } else if (h->type == kTypeQ5_K) {
        vhead_eval_seed_kernel<kTypeQ5_K><<<(unsigned) T, 32, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vhead_stage2_tiles_kernel<kTypeQ5_K><<<grid_s2, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    } else {
        vhead_eval_seed_kernel<kTypeQ8_0><<<(unsigned) T, 32, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vhead_stage2_tiles_kernel<kTypeQ8_0><<<grid_s2, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool q4_lm_head_sm120_supported() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return false;
    }
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return p.warpSize == 32;
#else
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return major >= 8;
#endif
}

bool q4_lm_head_sm120_enabled() {
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_POLY_LM_HEAD_SM120");
        return v != nullptr && v[0] == '1';
    }();
    return env_on && q4_lm_head_sm120_supported();
}

size_t q4_lm_head_sm120_estimate_bytes(int ggml_type, int n_in, int n_out) {
    if (n_in <= 0 || n_out <= 0 || (n_in & 255) != 0) return 0;
    if (ggml_type != kTypeQ8_0 && ggml_type != kTypeQ4_K && ggml_type != kTypeQ5_K && ggml_type != kTypeQ6_K) return 0;
    const size_t n_tiles = (size_t) ((n_out + 15) >> 4);
    const size_t nb32 = (size_t) (n_in >> 5);
    const bool has_off = (ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K);
    const size_t hi_bytes = n_tiles * nb32 * 32u * sizeof(uint2);
    const size_t d_bytes = n_tiles * nb32 * 16u * sizeof(uint16_t);
    const size_t m_bytes = has_off ? d_bytes : 0u;
    const size_t rho_bytes = (size_t) n_out * (size_t) kRhoGroups * sizeof(uint16_t);
    const size_t scratch = (size_t) Q4BitplaneHead::kMaxT *
                           (sizeof(float) + (size_t) kRhoGroups * sizeof(float) + nb32 * sizeof(float) +
                            sizeof(int32_t) + n_tiles * sizeof(float) + 2u * sizeof(unsigned long long));
    return hi_bytes + d_bytes + m_bytes + rho_bytes + scratch;
}

Q4BitplaneHead* q4_lm_head_sm120_create(int ggml_type, const void* d_weights, int n_in, int n_out) {
    if (!q4_lm_head_sm120_supported() || d_weights == nullptr || n_in <= 0 || n_out <= 0 || (n_in & 255) != 0)
        return nullptr;
    if (ggml_type != kTypeQ8_0 && ggml_type != kTypeQ4_K && ggml_type != kTypeQ5_K && ggml_type != kTypeQ6_K)
        return nullptr;

    auto* h = new Q4BitplaneHead();
    h->type = ggml_type;
    h->n_in = n_in;
    h->n_out = n_out;
    h->n_tiles = (n_out + 15) >> 4;
    h->nb32 = n_in >> 5;
    h->raw_w = d_weights;

    const bool has_off = (ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K);
    const size_t hi_bytes = (size_t) h->n_tiles * (size_t) h->nb32 * 32u * sizeof(uint2);
    const size_t d_bytes = (size_t) h->n_tiles * (size_t) h->nb32 * 16u * sizeof(uint16_t);
    const size_t m_bytes = has_off ? d_bytes : 0u;
    const size_t rho_bytes = (size_t) n_out * (size_t) kRhoGroups * sizeof(uint16_t);
    const size_t scratch_xnorm = Q4BitplaneHead::kMaxT * sizeof(float);
    const size_t scratch_xnorm_sb = (size_t) Q4BitplaneHead::kMaxT * (size_t) kRhoGroups * sizeof(float);
    const size_t scratch_xsum = (size_t) Q4BitplaneHead::kMaxT * (size_t) h->nb32 * sizeof(float);
    const size_t scratch_maxlo = Q4BitplaneHead::kMaxT * sizeof(int32_t);
    const size_t scratch_tilehi = (size_t) Q4BitplaneHead::kMaxT * (size_t) h->n_tiles * sizeof(float);
    const size_t scratch_seed = Q4BitplaneHead::kMaxT * sizeof(unsigned long long);
    const size_t scratch_best = Q4BitplaneHead::kMaxT * sizeof(unsigned long long);

    bool ok = cudaMalloc(&h->hi_tiled, hi_bytes) == cudaSuccess &&
              cudaMalloc(&h->d_tiled, d_bytes) == cudaSuccess &&
              (!has_off || cudaMalloc(&h->m_tiled, m_bytes) == cudaSuccess) &&
              cudaMalloc(&h->rho_sb, rho_bytes) == cudaSuccess &&
              cudaMalloc(&h->d_x_norm, scratch_xnorm) == cudaSuccess &&
              cudaMalloc(&h->d_x_norm_sb, scratch_xnorm_sb) == cudaSuccess &&
              cudaMalloc(&h->d_x_sum, scratch_xsum) == cudaSuccess &&
              cudaMalloc(&h->d_max_lo, scratch_maxlo) == cudaSuccess &&
              cudaMalloc(&h->d_tile_hi, scratch_tilehi) == cudaSuccess &&
              cudaMalloc(&h->d_seed_best, scratch_seed) == cudaSuccess &&
              cudaMalloc(&h->d_best, scratch_best) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        q4_lm_head_sm120_destroy(h);
        return nullptr;
    }

    h->total_bytes = hi_bytes + d_bytes + m_bytes + rho_bytes + scratch_xnorm + scratch_xnorm_sb +
                     scratch_xsum + scratch_maxlo + scratch_tilehi + scratch_seed + scratch_best;

    const unsigned grid = (unsigned) ((h->n_tiles + 7) / 8);
    if (ggml_type == kTypeQ8_0) {
        repack_q8_0_tiled_kernel<<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                h->hi_tiled, h->d_tiled, h->rho_sb, n_in, n_out);
    } else if (ggml_type == kTypeQ4_K) {
        repack_q45_k_tiled_kernel<false><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                        h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, n_in, n_out);
    } else if (ggml_type == kTypeQ5_K) {
        repack_q45_k_tiled_kernel<true><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                       h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, n_in, n_out);
    } else {
        repack_q6_k_tiled_kernel<<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                h->hi_tiled, h->d_tiled, h->rho_sb, n_in, n_out);
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        q4_lm_head_sm120_destroy(h);
        return nullptr;
    }
    return h;
}

void q4_lm_head_sm120_destroy(Q4BitplaneHead* h) {
    if (h == nullptr) return;
    if (h->hi_tiled) cudaFree(h->hi_tiled);
    if (h->d_tiled) cudaFree(h->d_tiled);
    if (h->m_tiled) cudaFree(h->m_tiled);
    if (h->rho_sb) cudaFree(h->rho_sb);
    if (h->d_x_norm) cudaFree(h->d_x_norm);
    if (h->d_x_norm_sb) cudaFree(h->d_x_norm_sb);
    if (h->d_x_sum) cudaFree(h->d_x_sum);
    if (h->d_max_lo) cudaFree(h->d_max_lo);
    if (h->d_tile_hi) cudaFree(h->d_tile_hi);
    if (h->d_seed_best) cudaFree(h->d_seed_best);
    if (h->d_best) cudaFree(h->d_best);
    delete h;
}

size_t q4_lm_head_sm120_bytes(const Q4BitplaneHead* h) {
    return h ? h->total_bytes : 0;
}

bool q4_lm_head_sm120_argmax(Q4BitplaneHead* h, const void* x_q8_1, int T, int32_t* out_tokens, void* stream) {
    if (h == nullptr || x_q8_1 == nullptr || out_tokens == nullptr || T < 1 || T > Q4BitplaneHead::kMaxT)
        return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (!launch_stages(h, x_q8_1, T, s)) return false;
    vhead_extract_tokens_kernel<<<1, 32, 0, s>>>(h->d_best, T, out_tokens);
    return cudaGetLastError() == cudaSuccess;
}

bool q4_lm_head_sm120_pick_likeliest(Q4BitplaneHead* h, const void* x_q8_1, int T, Likeliest* out_picks, void* stream) {
    if (h == nullptr || x_q8_1 == nullptr || out_picks == nullptr || T < 1 || T > Q4BitplaneHead::kMaxT)
        return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (!launch_stages(h, x_q8_1, T, s)) return false;
    vhead_extract_likeliest_kernel<<<1, 32, 0, s>>>(h->d_best, T, out_picks);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::poly

#endif
