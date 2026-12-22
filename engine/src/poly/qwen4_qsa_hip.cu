// src/poly/qwen4_qsa_hip.cu - AMD RDNA3 / RDNA3.5 / RDNA4 (gfx11 / gfx12) Wave32 WMMA kernels for Qwen4 QSA:
//   1. q4_qsa_score_hip: 3-way BF16 split WMMA block scorer (idx_dim=128, idx_heads=4|8) -> FP32-level accuracy.
//   2. q4_qsa_attend_hip: FP16 WMMA sparse GQA prompt attention (dim=256, G=8) for BOTH FP16 KV and Q8_0 (g32) KV.
//
// Adapted from Strata's proven gfx1151/gfx12 WMMA QSA kernels (qsa_select.cu & qsa_prompt_attn.cu) into
// engine/src/poly/ with 0-byte diff to upstream Strata core. Opt-out via STRATA_QSA_HIP_WMMA=0.
#include "qwen4_kernels.hpp"

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)

#include "strata/kernels/gfx_arch.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

void checked_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

std::atomic<int> g_qsa_hip_override{-1};

// Cached per-device WMMA architecture class: 0 = unknown, 1 = gfx11 (RDNA3/3.5), 2 = gfx12 (RDNA4), 3 = unsupported.
int qsa_hip_wmma_arch() {
    static int arch[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 3;
    }
    if (arch[dev] == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return 3;
        }
        if (strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName)) arch[dev] = 2;
        else if (strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName)) arch[dev] = 1;
        else arch[dev] = 3;
    }
    return arch[dev];
}

bool qsa_hip_wmma_on() {
    const int ov = g_qsa_hip_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_QSA_HIP_WMMA");
        return !(v != nullptr && v[0] == '0');
    }();
    return env_on;
}

bool qsa_hip_fast_fp16() {
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_QSA_HIP_FAST");
        return v != nullptr && v[0] == '1';
    }();
    return env_on;
}

// ============================================================================
// 1. 3-Way BF16 Split WMMA QSA Block Scorer (idx_dim = 128, idx_heads = 4 | 8)
// ============================================================================

#if defined(__gfx1200__) || defined(__gfx1201__)
#define QSA_HIP_GFX12 1
#define QSA_HIP_GFX11 0
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define QSA_HIP_GFX12 0
#define QSA_HIP_GFX11 1
#else
#define QSA_HIP_GFX12 0
#define QSA_HIP_GFX11 0
#endif

#if QSA_HIP_GFX11
constexpr int kWmmaKL = 16;
#define QSA_KOFF(g) 0
#define QSA_ROW(i, g) (2 * (i) + (g))
#else
constexpr int kWmmaKL = 8;
#define QSA_KOFF(g) ((g) * 8)
#define QSA_ROW(i, g) ((g) * 8 + (i))
#endif

typedef short wmma_s16_vec __attribute__((ext_vector_type(kWmmaKL)));
typedef _Float16 wmma_f16_vec __attribute__((ext_vector_type(kWmmaKL)));
typedef float wmma_f32_vec __attribute__((ext_vector_type(8)));
typedef uint32_t wmma_u32_vec __attribute__((ext_vector_type(kWmmaKL / 2)));

__device__ __forceinline__ wmma_f32_vec hip_wmma_bf16(const wmma_s16_vec& a, const wmma_s16_vec& b,
                                                      const wmma_f32_vec& c) {
#if QSA_HIP_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#elif QSA_HIP_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ wmma_f32_vec hip_wmma_f16(const wmma_f16_vec& a, const wmma_f16_vec& b,
                                                     const wmma_f32_vec& c) {
#if QSA_HIP_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif QSA_HIP_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ void split3_bf16(float x, uint32_t& hi, uint32_t& mid, uint32_t& lo) {
    hi = __float_as_uint(x) & 0xffff0000u;
    const float r1 = x - __uint_as_float(hi);
    mid = __float_as_uint(r1) & 0xffff0000u;
    lo = __float_as_uint(r1 - __uint_as_float(mid)) & 0xffff0000u;
}

__device__ __forceinline__ uint32_t pack_bf16x2_hip(uint32_t a, uint32_t b) {
#if QSA_HIP_GFX12 || QSA_HIP_GFX11
    return __builtin_amdgcn_perm(b, a, 0x07060302u);
#else
    return (a >> 16) | (b & 0xffff0000u);
#endif
}

constexpr int kScWQT = 16;          // queries per CTA (WMMA N = 16)
constexpr int kScWIter = 4;         // 16-block key tiles per warp (CTA covers 4 * 4 * 16 = 256 blocks)
constexpr int kScDim = 128;
constexpr int kScQS = kScDim + 8;   // 272 bytes/row -> bank-conflict-free 16B LDS reads

template <int IDX_HEADS>
__global__ void __launch_bounds__(128)
q4_qsa_score_wmma_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                         float* __restrict__ score, int score_stride, int max_blocks, int rows,
                         int idx_block, long long pos, const long long* __restrict__ at) {
    constexpr int kHeadTile = (IDX_HEADS <= 4) ? IDX_HEADS : 4;
    static_assert((IDX_HEADS % kHeadTile) == 0, "IDX_HEADS must be divisible by kHeadTile");
    __shared__ __align__(16) uint16_t sq[3][kHeadTile][kScWQT][kScQS];
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int l16 = lane & 15;
    const int g = lane >> 4;
    const int q0 = (int) blockIdx.y * kScWQT;
    const long long p0 = at ? at[0] : pos;
    const int q_end = min(q0 + kScWQT, rows);
    const long long hi_nv = (p0 + q_end) / idx_block;   // max valid blocks for any query in this CTA

    const int qi = q0 + l16;
    const long long nv_q = (qi < rows) ? ((p0 + qi + 1) / idx_block) : 0;
    const float inv_sqrt_d = rsqrtf(float(kScDim));

    float total_it[kScWIter][8];
#pragma unroll
    for (int it = 0; it < kScWIter; ++it)
#pragma unroll
        for (int i = 0; i < 8; ++i) total_it[it][i] = 0.0f;

    for (int h0 = 0; h0 < IDX_HEADS; h0 += kHeadTile) {
        if (h0 > 0) __syncthreads();
        // Stage and 3-way BF16-split this CTA's 16 queries across kHeadTile heads into LDS (<= 52 KB).
        for (int i = t; i < kScWQT * kHeadTile * (kScDim / 4); i += 128) {
            const int row = i / (kScDim / 4);
            const int c = i - row * (kScDim / 4);
            const int qr = row / kHeadTile;
            const int h = row - qr * kHeadTile;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (q0 + qr < rows) {
                v = reinterpret_cast<const float4*>(
                    idx_q + ((size_t) (q0 + qr) * IDX_HEADS + (h0 + h)) * kScDim)[c];
            }
            const float x[4] = {v.x, v.y, v.z, v.w};
            uint32_t hb[4], mb[4], lb[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) split3_bf16(x[j], hb[j], mb[j], lb[j]);
            *reinterpret_cast<uint2*>(&sq[0][h][qr][c * 4]) =
                make_uint2(pack_bf16x2_hip(hb[0], hb[1]), pack_bf16x2_hip(hb[2], hb[3]));
            *reinterpret_cast<uint2*>(&sq[1][h][qr][c * 4]) =
                make_uint2(pack_bf16x2_hip(mb[0], mb[1]), pack_bf16x2_hip(mb[2], mb[3]));
            *reinterpret_cast<uint2*>(&sq[2][h][qr][c * 4]) =
                make_uint2(pack_bf16x2_hip(lb[0], lb[1]), pack_bf16x2_hip(lb[2], lb[3]));
        }
        __syncthreads();

        for (int it = 0; it < kScWIter; ++it) {
            const int b0 = (((int) blockIdx.x * kScWIter + it) * 4 + warp) * 16;
            if (b0 >= max_blocks || (long long) b0 >= hi_nv) break;

            const int row = b0 + l16;
            const bool rv = ((long long) row < hi_nv) && (row < max_blocks);
            const float* kp = idx_pool + (size_t) (rv ? row : 0) * kScDim + QSA_KOFF(g);

            wmma_f32_vec acc[kHeadTile], cor[kHeadTile];
#pragma unroll
            for (int h = 0; h < kHeadTile; ++h) {
                acc[h] = wmma_f32_vec{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                cor[h] = wmma_f32_vec{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            }

#pragma unroll 2
            for (int kk = 0; kk < kScDim / 16; ++kk) {
                float x[kWmmaKL];
#pragma unroll
                for (int j = 0; j < kWmmaKL / 4; ++j) {
                    float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (rv) kv = *reinterpret_cast<const float4*>(kp + kk * 16 + 4 * j);
                    x[4 * j + 0] = kv.x;
                    x[4 * j + 1] = kv.y;
                    x[4 * j + 2] = kv.z;
                    x[4 * j + 3] = kv.w;
                }
                uint32_t hb[kWmmaKL], mb[kWmmaKL], lb[kWmmaKL];
#pragma unroll
                for (int j = 0; j < kWmmaKL; ++j) split3_bf16(x[j], hb[j], mb[j], lb[j]);
                wmma_u32_vec ah, am, al;
#pragma unroll
                for (int j = 0; j < kWmmaKL / 2; ++j) {
                    ah[j] = pack_bf16x2_hip(hb[2 * j], hb[2 * j + 1]);
                    am[j] = pack_bf16x2_hip(mb[2 * j], mb[2 * j + 1]);
                    al[j] = pack_bf16x2_hip(lb[2 * j], lb[2 * j + 1]);
                }
                const wmma_s16_vec Ah = __builtin_bit_cast(wmma_s16_vec, ah);
                const wmma_s16_vec Am = __builtin_bit_cast(wmma_s16_vec, am);
                const wmma_s16_vec Al = __builtin_bit_cast(wmma_s16_vec, al);
#pragma unroll
                for (int h = 0; h < kHeadTile; ++h) {
                    const wmma_s16_vec Bh =
                        *reinterpret_cast<const wmma_s16_vec*>(&sq[0][h][l16][kk * 16 + QSA_KOFF(g)]);
                    const wmma_s16_vec Bm =
                        *reinterpret_cast<const wmma_s16_vec*>(&sq[1][h][l16][kk * 16 + QSA_KOFF(g)]);
                    const wmma_s16_vec Bl =
                        *reinterpret_cast<const wmma_s16_vec*>(&sq[2][h][l16][kk * 16 + QSA_KOFF(g)]);
                    cor[h] = hip_wmma_bf16(Al, Bh, cor[h]);
                    cor[h] = hip_wmma_bf16(Ah, Bl, cor[h]);
                    cor[h] = hip_wmma_bf16(Am, Bm, cor[h]);
                    cor[h] = hip_wmma_bf16(Ah, Bm, cor[h]);
                    cor[h] = hip_wmma_bf16(Am, Bh, cor[h]);
                    acc[h] = hip_wmma_bf16(Ah, Bh, acc[h]);
                }
            }

            if (qi < rows) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float add = 0.0f;
#pragma unroll
                    for (int h = 0; h < kHeadTile; ++h) {
                        const float d = acc[h][i] + cor[h][i];
                        add += (d > 0.0f ? d : 0.0f);
                    }
                    total_it[it][i] += add;
                }
            }
        }
    }

    if (qi < rows) {
#pragma unroll
        for (int it = 0; it < kScWIter; ++it) {
            const int b0 = (((int) blockIdx.x * kScWIter + it) * 4 + warp) * 16;
            if (b0 >= max_blocks) break;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int b = b0 + QSA_ROW(i, g);
                if (b >= max_blocks) continue;
                score[(size_t) qi * score_stride + b] =
                    ((long long) b >= nv_q) ? -INFINITY : (total_it[it][i] * inv_sqrt_d);
            }
        }
    }
}

// ============================================================================
// 2. FP16 WMMA Sparse GQA Prompt Attention (dim = 256, G = 8; FP16 & Q8_0-g32)
// ============================================================================

constexpr int kAttnHD = 256;
constexpr int kAttnG = 8;
constexpr int kAttnThreads = 128;   // 4 warps, wave w owns dims [64w, 64w + 64)
constexpr int kAttnWCH = 32;        // 32 selected cells per chunk (two 16-cell WMMA tiles)

__device__ __forceinline__ wmma_f16_vec i8_to_f16_vec(const uint32_t* x) {
    wmma_f16_vec h;
#pragma unroll
    for (int i = 0; i < kWmmaKL; ++i) h[i] = (_Float16) (int) (int8_t) (x[i / 4] >> (8 * (i % 4)));
    return h;
}

template <bool IS_Q8>
struct alignas(16) QsaAttnSmem;

template <>
struct alignas(16) QsaAttnSmem<false> {
    float part[4][kAttnG][kAttnWCH + 1];
    float p[kAttnG][kAttnWCH + 1];
    int valid[kAttnWCH];
    uint16_t v_f16[4][kAttnWCH][68];   // 64 halves + 4 pad (136 B/row -> bank-conflict-free)
    float qmax[4];
    float alpha[kAttnG];
    float lsum[kAttnG];
    float mrow[kAttnG];
};

template <>
struct alignas(16) QsaAttnSmem<true> {
    float part[4][kAttnG][kAttnWCH + 1];
    float p[kAttnG][kAttnWCH + 1];
    float vs[4][2][kAttnWCH];          // 2 scale groups of 32 dims per wave
    int valid[kAttnWCH];
    uint8_t v_i8[4][kAttnWCH][72];     // 64 int8 codes + 8 pad
    float qmax[4];
    float alpha[kAttnG];
    float lsum[kAttnG];
    float mrow[kAttnG];
};

// Grid: (rows, n_kv), Block: 128 (4 waves).
template <bool IS_Q8, bool SPLIT>
__global__ void __launch_bounds__(kAttnThreads)
q4_qsa_attend_wmma_g8_kernel(const float* __restrict__ q,
                             const uint16_t* __restrict__ keys, const uint16_t* __restrict__ vals,
                             Kvq8 kq8, Kvq8 vq8,
                             const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                             float* __restrict__ out, int n_kv, float scale_log2, int ring) {
#if QSA_HIP_GFX11 || QSA_HIP_GFX12
    __shared__ QsaAttnSmem<IS_Q8> S;
    const int qi = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int n_head = n_kv * kAttnG;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int col = lane & 15;
    const int half = lane >> 4;
    const int dim0 = warp * 64;

    q += ((size_t) qi * n_head + (size_t) kvh * kAttnG) * kAttnHD;
    out += ((size_t) qi * n_head + (size_t) kvh * kAttnG) * kAttnHD;
    const int32_t* ids = sel_ids + (size_t) qi * sel_cap;
    const int n = sel_count[qi];

    // Dynamic power-of-2 scaling of Q into FP16 normal range (exact exponent shift).
    float qm = 0.0f;
    for (int i = t; i < kAttnG * kAttnHD; i += kAttnThreads) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    if (t < kAttnG) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
    }
    __syncthreads();

    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(scale_log2, qe - 14);

    // Preload Q A-fragments for this wave's 64 dims (rows 0..7 active, 8..15 zero).
    wmma_f16_vec qh[4], ql[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        float x[kWmmaKL];
        if (col < kAttnG) {
            const float4* src =
                reinterpret_cast<const float4*>(q + (size_t) col * kAttnHD + dim0 + kk * 16 + QSA_KOFF(half));
#pragma unroll
            for (int j = 0; j < kWmmaKL / 4; ++j) {
                const float4 a = src[j];
                x[4 * j + 0] = a.x;
                x[4 * j + 1] = a.y;
                x[4 * j + 2] = a.z;
                x[4 * j + 3] = a.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < kWmmaKL; ++i) x[i] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < kWmmaKL; ++i) {
            const float v = x[i] * qup;
            const _Float16 hi = (_Float16) v;
            qh[kk][i] = hi;
            if constexpr (SPLIT) ql[kk][i] = (_Float16) (v - (float) hi);
        }
    }

    wmma_f32_vec acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wmma_f32_vec{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const size_t kv_stride = (size_t) n_kv * kAttnHD;
    const size_t k_cs = IS_Q8 ? (kq8.rs ? kq8.rs : kv_stride) : kv_stride;
    const size_t v_cs = IS_Q8 ? (vq8.rs ? vq8.rs : kv_stride) : kv_stride;
    const size_t k_ss = k_cs >> 5;
    const size_t v_ss = v_cs >> 5;

    const int n_chunks = (n + kAttnWCH - 1) / kAttnWCH;

    auto cell_of = [&](int ci) -> int {
        const int idx = ci * kAttnWCH + lane;
        if (idx >= n) return -1;
        int cell = __ldg(ids + idx);
        if (cell >= 0 && ring > 0) cell %= ring;
        return cell;
    };

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int row = cell_of(ci);
        if (warp == 0) S.valid[lane] = (row >= 0);

        if constexpr (!IS_Q8) {
            // ---- FP16 KV path ----
            // Fetch V slice (64 halves = 128 B = 8 x uint4) into registers, stage to LDS.
            uint4 vreg[8];
            if (row >= 0) {
                const uint4* vsrc =
                    reinterpret_cast<const uint4*>(vals + (size_t) row * kv_stride + (size_t) kvh * kAttnHD + dim0);
#pragma unroll
                for (int j = 0; j < 8; ++j) vreg[j] = __ldg(vsrc + j);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) vreg[j] = make_uint4(0u, 0u, 0u, 0u);
            }
            {
                // 68 halves = 136 bytes -> 8-byte aligned uint2 writes
                uint2* vdst = reinterpret_cast<uint2*>(&S.v_f16[warp][lane][0]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    vdst[2 * j + 0] = make_uint2(vreg[j].x, vreg[j].y);
                    vdst[2 * j + 1] = make_uint2(vreg[j].z, vreg[j].w);
                }
            }

            // Compute Q . K^T over two 16-cell tiles.
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int rr = __shfl(row, nt * 16 + col);
                wmma_f32_vec s = wmma_f32_vec{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    wmma_f16_vec b;
                    if (rr >= 0) {
                        const uint16_t* ksrc = keys + (size_t) rr * kv_stride + (size_t) kvh * kAttnHD +
                                               dim0 + kk * 16 + QSA_KOFF(half);
#if QSA_HIP_GFX11
                        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(ksrc));
                        const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(ksrc + 8));
                        const uint4 ab[2] = {a0, a1};
                        b = __builtin_bit_cast(wmma_f16_vec, ab);
#else
                        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(ksrc));
                        b = __builtin_bit_cast(wmma_f16_vec, a0);
#endif
                    } else {
                        b = wmma_f16_vec{};
                    }
                    s = hip_wmma_f16(qh[kk], b, s);
                    if constexpr (SPLIT) s = hip_wmma_f16(ql[kk], b, s);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = QSA_ROW(i, half);
                    if (r < kAttnG) S.part[warp][r][nt * 16 + col] = s[i];
                }
            }
        } else {
            // ---- Q8_0 (32-dim scale group) KV path ----
            uint4 vreg[4];
            float vsc0 = 0.0f, vsc1 = 0.0f;
            if (row >= 0) {
                const uint4* vsrc =
                    reinterpret_cast<const uint4*>(vq8.codes + (size_t) row * v_cs + (size_t) kvh * kAttnHD + dim0);
                vreg[0] = __ldg(vsrc + 0);
                vreg[1] = __ldg(vsrc + 1);
                vreg[2] = __ldg(vsrc + 2);
                vreg[3] = __ldg(vsrc + 3);
                const size_t vs_off = (size_t) row * v_ss + (size_t) kvh * (kAttnHD >> 5) + warp * 2;
                vsc0 = __half2float(__ushort_as_half(__ldg(vq8.scales + vs_off + 0)));
                vsc1 = __half2float(__ushort_as_half(__ldg(vq8.scales + vs_off + 1)));
            } else {
                vreg[0] = vreg[1] = vreg[2] = vreg[3] = make_uint4(0u, 0u, 0u, 0u);
            }
            {
                uint2* vdst = reinterpret_cast<uint2*>(&S.v_i8[warp][lane][0]);
                vdst[0] = make_uint2(vreg[0].x, vreg[0].y);
                vdst[1] = make_uint2(vreg[0].z, vreg[0].w);
                vdst[2] = make_uint2(vreg[1].x, vreg[1].y);
                vdst[3] = make_uint2(vreg[1].z, vreg[1].w);
                vdst[4] = make_uint2(vreg[2].x, vreg[2].y);
                vdst[5] = make_uint2(vreg[2].z, vreg[2].w);
                vdst[6] = make_uint2(vreg[3].x, vreg[3].y);
                vdst[7] = make_uint2(vreg[3].z, vreg[3].w);
            }
            S.vs[warp][0][lane] = vsc0;
            S.vs[warp][1][lane] = vsc1;

#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int rr = __shfl(row, nt * 16 + col);
                float ksc0 = 0.0f, ksc1 = 0.0f;
                if (rr >= 0) {
                    const size_t ks_off = (size_t) rr * k_ss + (size_t) kvh * (kAttnHD >> 5) + warp * 2;
                    ksc0 = __half2float(__ushort_as_half(__ldg(kq8.scales + ks_off + 0)));
                    ksc1 = __half2float(__ushort_as_half(__ldg(kq8.scales + ks_off + 1)));
                }
                wmma_f32_vec s0 = wmma_f32_vec{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                wmma_f32_vec s1 = wmma_f32_vec{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t kx[kWmmaKL / 4];
                    if (rr >= 0) {
                        const uint32_t* ksrc = reinterpret_cast<const uint32_t*>(
                            kq8.codes + (size_t) rr * k_cs + (size_t) kvh * kAttnHD + dim0 + kk * 16 + QSA_KOFF(half));
#if QSA_HIP_GFX11
                        const uint4 kv = __ldg(reinterpret_cast<const uint4*>(ksrc));
                        kx[0] = kv.x; kx[1] = kv.y; kx[2] = kv.z; kx[3] = kv.w;
#else
                        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(ksrc));
                        kx[0] = kv.x; kx[1] = kv.y;
#endif
                    } else {
#pragma unroll
                        for (int i = 0; i < kWmmaKL / 4; ++i) kx[i] = 0u;
                    }
                    const wmma_f16_vec b = i8_to_f16_vec(kx);
                    if (kk < 2) {
                        s0 = hip_wmma_f16(qh[kk], b, s0);
                        if constexpr (SPLIT) s0 = hip_wmma_f16(ql[kk], b, s0);
                    } else {
                        s1 = hip_wmma_f16(qh[kk], b, s1);
                        if constexpr (SPLIT) s1 = hip_wmma_f16(ql[kk], b, s1);
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = QSA_ROW(i, half);
                    if (r < kAttnG) S.part[warp][r][nt * 16 + col] = fmaf(s0[i], ksc0, s1[i] * ksc1);
                }
            }
        }
        __syncthreads();

        // Online softmax across the 8 query heads (first 2 waves = 64 threads, 8 threads/row, 4 cells/thread).
        if (t < kAttnG * 8) {
            const int r = t >> 3;
            const int sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.valid[c]
                           ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown
                           : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();

        // P . V over this wave's 64 dims (4 tiles of 16 dims, 2 k-steps of 16 cells).
        if constexpr (!IS_Q8) {
            constexpr float kPUp = 16384.0f;
            constexpr float kPDown = 1.0f / 16384.0f;
            wmma_f32_vec tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = wmma_f32_vec{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 16 + QSA_KOFF(half);
                wmma_f16_vec ah, al;
#pragma unroll
                for (int i = 0; i < kWmmaKL; ++i) {
                    const float pv = (col < kAttnG ? S.p[col][cb + i] : 0.0f) * kPUp;
                    const _Float16 hi = (_Float16) pv;
                    ah[i] = hi;
                    if constexpr (SPLIT) al[i] = (_Float16) (pv - (float) hi);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = j * 16 + col;
                    wmma_f16_vec b;
#pragma unroll
                    for (int i = 0; i < kWmmaKL; ++i) {
                        b[i] = __builtin_bit_cast(_Float16, S.v_f16[warp][cb + i][d]);
                    }
                    tmp[j] = hip_wmma_f16(ah, b, tmp[j]);
                    if constexpr (SPLIT) tmp[j] = hip_wmma_f16(al, b, tmp[j]);
                }
            }
            float a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = QSA_ROW(i, half);
                a[i] = (r < kAttnG) ? S.alpha[r] : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i] * kPDown);
        } else {
            // Q8_0: two 32-dim scale groups (g=0 -> j=0,1; g=1 -> j=2,3).
            float vmax0 = S.vs[warp][0][lane];
            float vmax1 = S.vs[warp][1][lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                vmax0 = fmaxf(vmax0, __shfl_xor_sync(0xffffffffu, vmax0, o));
                vmax1 = fmaxf(vmax1, __shfl_xor_sync(0xffffffffu, vmax1, o));
            }
            const float vup0 = vmax0 > 0.0f ? (16384.0f / vmax0) : 0.0f;
            const float vdown0 = vmax0 * (1.0f / 16384.0f);
            const float vup1 = vmax1 > 0.0f ? (16384.0f / vmax1) : 0.0f;
            const float vdown1 = vmax1 * (1.0f / 16384.0f);

            wmma_f32_vec tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = wmma_f32_vec{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 16 + QSA_KOFF(half);
                wmma_f16_vec ah0, al0, ah1, al1;
#pragma unroll
                for (int i = 0; i < kWmmaKL; ++i) {
                    const float pval = (col < kAttnG) ? S.p[col][cb + i] : 0.0f;
                    const float pv0 = pval * (S.vs[warp][0][cb + i] * vup0);
                    const _Float16 hi0 = (_Float16) pv0;
                    ah0[i] = hi0;
                    if constexpr (SPLIT) al0[i] = (_Float16) (pv0 - (float) hi0);

                    const float pv1 = pval * (S.vs[warp][1][cb + i] * vup1);
                    const _Float16 hi1 = (_Float16) pv1;
                    ah1[i] = hi1;
                    if constexpr (SPLIT) al1[i] = (_Float16) (pv1 - (float) hi1);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = j * 16 + col;
                    wmma_f16_vec b;
#pragma unroll
                    for (int i = 0; i < kWmmaKL; ++i) b[i] = (_Float16) (int) (int8_t) S.v_i8[warp][cb + i][d];
                    if (j < 2) {
                        tmp[j] = hip_wmma_f16(ah0, b, tmp[j]);
                        if constexpr (SPLIT) tmp[j] = hip_wmma_f16(al0, b, tmp[j]);
                    } else {
                        tmp[j] = hip_wmma_f16(ah1, b, tmp[j]);
                        if constexpr (SPLIT) tmp[j] = hip_wmma_f16(al1, b, tmp[j]);
                    }
                }
            }
            float a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = QSA_ROW(i, half);
                a[i] = (r < kAttnG) ? S.alpha[r] : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float vd = (j < 2) ? vdown0 : vdown1;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i] * vd);
            }
        }
        // Safe without trailing barrier: S.v/S.vs are per-wave and S.p/S.alpha/S.valid are only rewritten after
        // the next chunk's __syncthreads() (after every wave finishes P.V).
    }

    float inv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = QSA_ROW(i, half);
        const float l = (r < kAttnG) ? S.lsum[r] : 0.0f;
        inv[i] = (l > 0.0f) ? (1.0f / l) : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = QSA_ROW(i, half);
            if (r < kAttnG) {
                out[(size_t) r * kAttnHD + dim0 + j * 16 + col] = acc[j][i] * inv[i];
            }
        }
    }
#else
    (void) q; (void) keys; (void) vals; (void) kq8; (void) vq8; (void) sel_ids; (void) sel_cap;
    (void) sel_count; (void) out; (void) n_kv; (void) scale_log2; (void) ring;
    __builtin_trap();
#endif
}

}  // namespace

bool q4_qsa_hip_wmma_enabled() {
    return qsa_hip_wmma_on() && (qsa_hip_wmma_arch() == 1 || qsa_hip_wmma_arch() == 2);
}

void q4_qsa_hip_wmma_override(int mode) { g_qsa_hip_override.store(mode, std::memory_order_relaxed); }

bool q4_qsa_score_hip(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                      int max_blocks, int idx_heads, int idx_dim, int idx_block,
                      int64_t pos, int rows, void* stream, const long long* at) {
    if (!q4_qsa_hip_wmma_enabled() || rows < 16 || max_blocks <= 0 || idx_dim != kScDim) return false;
    if (idx_heads != 4 && idx_heads != 8) return false;
    if ((reinterpret_cast<uintptr_t>(idx_q) & 15u) != 0 || (reinterpret_cast<uintptr_t>(idx_pool) & 15u) != 0)
        return false;

    const unsigned gx = (unsigned) ((max_blocks + 4 * kScWIter * 16 - 1) / (4 * kScWIter * 16));
    const unsigned gy = (unsigned) ((rows + kScWQT - 1) / kScWQT);
    if (idx_heads == 4) {
        q4_qsa_score_wmma_kernel<4><<<dim3(gx, gy), 128, 0, cs(stream)>>>(
            idx_q, idx_pool, score, score_stride, max_blocks, rows, idx_block, (long long) pos, at);
    } else {
        q4_qsa_score_wmma_kernel<8><<<dim3(gx, gy), 128, 0, cs(stream)>>>(
            idx_q, idx_pool, score, score_stride, max_blocks, rows, idx_block, (long long) pos, at);
    }
    checked_launch("q4_qsa_score_hip");
    return true;
}

bool q4_qsa_attend_hip(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                       const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                       float* out, int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (!q4_qsa_hip_wmma_enabled() || rows <= 16 || dim != kAttnHD) return false;
    if (n_kv <= 0 || n_head != n_kv * kAttnG) return false;
    if ((reinterpret_cast<uintptr_t>(q) & 15u) != 0) return false;

    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    if (!is_q8 && (!keys || !vals)) return false;

    const float scale_log2 = scale * 1.4426950408889634f;
    const dim3 grid((unsigned) rows, (unsigned) n_kv);
    const bool fast = qsa_hip_fast_fp16();
    if (is_q8) {
        if (fast) {
            q4_qsa_attend_wmma_g8_kernel<true, false><<<grid, kAttnThreads, 0, cs(stream)>>>(
                q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count, out, n_kv, scale_log2, ring);
        } else {
            q4_qsa_attend_wmma_g8_kernel<true, true><<<grid, kAttnThreads, 0, cs(stream)>>>(
                q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count, out, n_kv, scale_log2, ring);
        }
    } else {
        if (fast) {
            q4_qsa_attend_wmma_g8_kernel<false, false><<<grid, kAttnThreads, 0, cs(stream)>>>(
                q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count, out, n_kv, scale_log2, ring);
        } else {
            q4_qsa_attend_wmma_g8_kernel<false, true><<<grid, kAttnThreads, 0, cs(stream)>>>(
                q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count, out, n_kv, scale_log2, ring);
        }
    }
    checked_launch("q4_qsa_attend_hip");
    return true;
}

// ============================================================================
// 3. 4-Query x 8-Head Packed FP16 WMMA Attention (Sparse QSA + Dense Causal)
//    - 32 query rows/CTA = 4 consecutive queries x 8 GQA heads (2 WMMA M-tiles)
//    - 256 threads (8 waves, ~100 VGPRs, 29 KiB LDS -> 2 blocks/WGP on gfx1151)
//    - 2-phase pipelined K/V prefetch overlapping QK^T and PV WMMAs
//    - Supports BOTH FP16 KV and Q8_0 (g32) KV + optional fused attn_gate*sigmoid
// ============================================================================

namespace {

__device__ __forceinline__ __attribute__((convergent)) void qsa_sync_lds() {
#if QSA_HIP_GFX11
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float qsa_xor_lane_f(float v, int offset) {
#if QSA_HIP_GFX11
    int bits = __float_as_int(v);
    int res;
    if (offset == 1) res = __builtin_amdgcn_mov_dpp(bits, 0xB1, 0xF, 0xF, false);
    else if (offset == 2) res = __builtin_amdgcn_mov_dpp(bits, 0x4E, 0xF, 0xF, false);
    else res = __shfl_xor_sync(0xffffffffu, bits, offset);
    return __int_as_float(res);
#else
    return __shfl_xor_sync(0xffffffffu, v, offset);
#endif
}

__device__ __forceinline__ void qsa_i8x16_to_f16x16(uint4 codes, uint16_t scale_h, uint4& out0, uint4& out1) {
#if QSA_HIP_GFX11
    constexpr uint32_t kHM = 0x64646464u;
    const __half2 magic = __floats2half2_rn(-1152.0f, -1152.0f);
    const __half2 zero2 = __floats2half2_rn(0.0f, 0.0f);
    const __half2 sc2 = __half2half2(__ushort_as_half(scale_h));
    const uint32_t ws[4] = {codes.x ^ 0x80808080u, codes.y ^ 0x80808080u,
                            codes.z ^ 0x80808080u, codes.w ^ 0x80808080u};
    __half2 h[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t p0 = __builtin_amdgcn_perm(ws[i], kHM, 0x01050004u);
        const uint32_t p1 = __builtin_amdgcn_perm(ws[i], kHM, 0x03070206u);
        h[2 * i + 0] = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), sc2, zero2);
        h[2 * i + 1] = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), sc2, zero2);
    }
    __builtin_memcpy(&out0, &h[0], 16);
    __builtin_memcpy(&out1, &h[4], 16);
#else
    const float sc = __half2float(__ushort_as_half(scale_h));
    const int8_t* b = reinterpret_cast<const int8_t*>(&codes);
    __half h[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) h[i] = __float2half(static_cast<float>(b[i]) * sc);
    __builtin_memcpy(&out0, &h[0], 16);
    __builtin_memcpy(&out1, &h[8], 16);
#endif
}

template <bool IS_Q8, bool DENSE, bool FUSE_GATE>
__global__ void __launch_bounds__(256, 2)
q4_attend_packed4_wmma_kernel(const float* __restrict__ q,
                              const uint16_t* __restrict__ keys, const uint16_t* __restrict__ vals,
                              Kvq8 kq8, Kvq8 vq8,
                              const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                              int idx_block, int blk_shift,
                              int64_t dense_pos, const float* __restrict__ qg_gate,
                              float* __restrict__ out, int n_kv, int rows, float scale_log2) {
#if QSA_HIP_GFX11
    constexpr int kPackQ = 4;
    constexpr int kRows = kPackQ * kAttnG;    // 32 rows = 2 WMMA M-tiles of 16
    constexpr int kKeys = 16;
    constexpr int kKStride = kAttnHD + 8;     // 264 halves (528 B, 16-byte aligned)
    constexpr int kVtStride = kKeys + 8;      // 24 halves (48 B, 16-byte aligned)
    constexpr int kSStride = 16;              // 16 floats -> 8,192 B, bank-conflict-free float4 reads
    constexpr int kBatchSubBlks = 256;        // 64 tiles of 16 keys (4 sub-blocks of 4 tokens per tile)

    __shared__ __attribute__((aligned(16))) __half k_lds[kKeys][kKStride];       // 8,448 B
    __shared__ __attribute__((aligned(16))) __half v_lds[kAttnHD][kVtStride];    // 12,288 B
    __shared__ __attribute__((aligned(16))) float s_lds[4][2][16][kSStride];     // 8,192 B
    __shared__ __attribute__((aligned(16))) __half p_lds[kRows][kVtStride];      // 1,536 B
    __shared__ __attribute__((aligned(16))) float row_scale[2][2][8];            // 128 B
    __shared__ float row_sum[kRows];                                             // 128 B
    __shared__ __attribute__((aligned(16))) uint32_t s_union[DENSE ? 1 : kBatchSubBlks]; // 1,024 B -> 31,816 B (<32 KiB)
    __shared__ int32_t s_nb[4];
    __shared__ int32_t s_p[4];
    __shared__ int32_t s_cur_b[4];
    __shared__ int32_t s_max_tok[4];
    __shared__ int32_t s_n_batch;
    __shared__ int32_t s_max_tok_all;

    // Pair neighboring KV heads of the same query pack in launch order for L2/MALL reuse.
    const int linear = (int) blockIdx.y * (int) gridDim.x + (int) blockIdx.x;
    const int q_grp = linear / n_kv;
    const int kvh = linear - q_grp * n_kv;
    const int q0 = q_grp * kPackQ;
    if (q0 >= rows) return;

    const int tid = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half_id = lane >> 4;
    const int n_head = n_kv * kAttnG;
    const size_t hq_stride = (size_t) n_head * kAttnHD;
    const size_t kv_stride = (size_t) n_kv * kAttnHD;
    const int sub_per_blk = idx_block >> 2;

    // 1. Initialize per-query cursors (Sparse QSA) or causal limits (Dense).
    if constexpr (!DENSE) {
        if (tid < 4) {
            const int qi = q0 + tid;
            if (qi < rows) {
                const int cnt = sel_count[qi];
                const int nb = (cnt + idx_block - 1) >> blk_shift;
                s_nb[tid] = nb;
                s_p[tid] = 0;
                s_cur_b[tid] = (nb > 0) ? (__ldg(sel_ids + (size_t) qi * sel_cap) >> blk_shift) : 0x7fffffff;
                s_max_tok[tid] = (cnt > 0) ? __ldg(sel_ids + (size_t) qi * sel_cap + (cnt - 1)) : -1;
            } else {
                s_nb[tid] = 0;
                s_p[tid] = 0;
                s_cur_b[tid] = 0x7fffffff;
                s_max_tok[tid] = -1;
            }
        }
        qsa_sync_lds();
        if (tid == 0) {
            int mt = -1;
#pragma unroll
            for (int r = 0; r < 4; ++r) mt = max(mt, s_max_tok[r]);
            s_max_tok_all = mt;
        }
        qsa_sync_lds();
    } else {
        if (tid < 4) {
            const int qi = q0 + tid;
            s_max_tok[tid] = (qi < rows) ? static_cast<int32_t>(dense_pos + qi) : -1;
        }
        if (tid == 0) {
            const int last_q = min(rows - 1, q0 + kPackQ - 1);
            s_max_tok_all = static_cast<int32_t>(dense_pos + last_q);
        }
        qsa_sync_lds();
    }

    const int32_t max_tok_all = s_max_tok_all;

    // 2. Dynamic power-of-2 Q scaling (matching q4_qsa_attend_wmma_g8) + load Q fragments into registers.
    const int s_rb = wave & 1;
    const int s_kh = wave >> 1;
    const int row_id = s_rb * 16 + sub;
    const int q_local = q0 + (row_id >> 3);
    const int h_local = kvh * kAttnG + (row_id & 7);
    const bool q_live = (q_local < rows);

    const float* q_ptr = q + (size_t) (q_live ? q_local : 0) * hq_stride + (size_t) h_local * kAttnHD + s_kh * 64;
    float qm = 0.0f;
    if (q_live && half_id == 0) {
        const float4* src4 = reinterpret_cast<const float4*>(q_ptr);
#pragma unroll
        for (int v = 0; v < 16; ++v) {
            const float4 f = src4[v];
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) row_sum[wave] = qm;
    qsa_sync_lds();
    qm = fmaxf(fmaxf(fmaxf(row_sum[0], row_sum[1]), fmaxf(row_sum[2], row_sum[3])),
               fmaxf(fmaxf(row_sum[4], row_sum[5]), fmaxf(row_sum[6], row_sum[7])));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(scale_log2, qe - 14);

    wmma_f16_vec q_frag[4];
    {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const float4* src4 = reinterpret_cast<const float4*>(q_ptr + ks * 16);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const float4 f = q_live ? src4[v] : make_float4(0.f, 0.f, 0.f, 0.f);
                q_frag[ks][v * 4 + 0] = static_cast<_Float16>(f.x * qup);
                q_frag[ks][v * 4 + 1] = static_cast<_Float16>(f.y * qup);
                q_frag[ks][v * 4 + 2] = static_cast<_Float16>(f.z * qup);
                q_frag[ks][v * 4 + 3] = static_cast<_Float16>(f.w * qup);
            }
        }
    }

    // Output accumulators: wave owns dim_tiles {wave, wave + 8} (32 dims) across both row blocks {0, 1}.
    wmma_f32_vec o_acc[2][2];
#pragma unroll
    for (int rb = 0; rb < 2; ++rb)
#pragma unroll
        for (int dt = 0; dt < 2; ++dt)
            o_acc[rb][dt] = wmma_f32_vec{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // Softmax running state in registers for threads 0..127 (32 rows x 4 lanes/row).
    float run_max = -INFINITY;
    float run_sum = 0.0f;
    const int sm_rg = tid >> 2;
    const int sm_seg = tid & 3;
    const int sm_rb = sm_rg >> 4;
    const int sm_row = sm_rg & 15;
    const int sm_q_in_pack = sm_rg >> 3;
    const int sm_q_max_tok = (tid < 128) ? s_max_tok[sm_q_in_pack] : -1;
    const bool sm_live = (tid < 128) && (q0 + sm_q_in_pack < rows);

    const size_t k_cs = IS_Q8 ? (kq8.rs ? kq8.rs : kv_stride) : kv_stride;
    const size_t v_cs = IS_Q8 ? (vq8.rs ? vq8.rs : kv_stride) : kv_stride;
    const size_t k_ss = k_cs >> 5;
    const size_t v_ss = v_cs >> 5;

    // Tile descriptor helper: returns 4 packed 4-token sub-block entries (b4 << 4 | mask4) for tile ti.
    auto tile_entries = [&](int ti) -> uint4 {
        if constexpr (DENSE) {
            const uint32_t b = static_cast<uint32_t>(ti * 4);
            return make_uint4(((b + 0u) << 4) | 0xFu, ((b + 1u) << 4) | 0xFu,
                              ((b + 2u) << 4) | 0xFu, ((b + 3u) << 4) | 0xFu);
        } else {
            return *reinterpret_cast<const uint4*>(&s_union[ti * 4]);
        }
    };

    auto pick_u = [](uint4 u, int idx) -> uint32_t {
        return (idx == 0) ? u.x : (idx == 1) ? u.y : (idx == 2) ? u.z : u.w;
    };

    // K load: 16 keys x 256 dims = 4096 elems -> 256 threads x 16 elems (2 x uint4 for F16, 1 x uint4 + scale for Q8)!
    const int k_row = tid >> 4;         // 0..15 (key in tile)
    const int k_sub = k_row >> 2;       // 0..3 (which 4-token sub-block; wave-uniform!)
    const int k_off = k_row & 3;        // 0..3
    const int k_d16 = (tid & 15) * 16;  // 0, 16, ..., 240
    const int v_key = lane & 15;        // 0..15 (key in tile)
    const int v_sub = v_key >> 2;       // 0..3
    const int v_off = v_key & 3;        // 0..3
    const int v_d16 = (tid >> 4) * 16;  // 0, 16, ..., 240 (16 slices of 16 dims, aligned to Q8_0 32-dim groups!)

    uint4 k_reg0, k_reg1;
    uint4 v_reg0, v_reg1;

    auto load_k = [&](uint4 u) {
        const int b4 = static_cast<int32_t>(pick_u(u, k_sub)) >> 4;
        const int kp = (b4 << 2) + k_off;
        if (kp >= 0 && kp <= max_tok_all) {
            if constexpr (!IS_Q8) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    keys + (size_t) kp * kv_stride + (size_t) kvh * kAttnHD + k_d16);
                k_reg0 = __ldg(src + 0);
                k_reg1 = __ldg(src + 1);
            } else {
                const uint4 qc = __ldg(reinterpret_cast<const uint4*>(
                    kq8.codes + (size_t) kp * k_cs + (size_t) kvh * kAttnHD + k_d16));
                const uint16_t sc = __ldg(kq8.scales + (size_t) kp * k_ss + (size_t) kvh * 8 + (k_d16 >> 5));
                qsa_i8x16_to_f16x16(qc, sc, k_reg0, k_reg1);
            }
        } else {
            k_reg0 = make_uint4(0u, 0u, 0u, 0u);
            k_reg1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto stage_k = [&]() {
        uint4* dst = reinterpret_cast<uint4*>(&k_lds[k_row][k_d16]);
        dst[0] = k_reg0;
        dst[1] = k_reg1;
    };

    auto load_v = [&](uint4 u) {
        const int b4 = static_cast<int32_t>(pick_u(u, v_sub)) >> 4;
        const int vp = (b4 << 2) + v_off;
        if (vp >= 0 && vp <= max_tok_all) {
            if constexpr (!IS_Q8) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    vals + (size_t) vp * kv_stride + (size_t) kvh * kAttnHD + v_d16);
                v_reg0 = __ldg(src + 0);
                v_reg1 = __ldg(src + 1);
            } else {
                const uint4 qc = __ldg(reinterpret_cast<const uint4*>(
                    vq8.codes + (size_t) vp * v_cs + (size_t) kvh * kAttnHD + v_d16));
                const uint16_t sc = __ldg(vq8.scales + (size_t) vp * v_ss + (size_t) kvh * 8 + (v_d16 >> 5));
                qsa_i8x16_to_f16x16(qc, sc, v_reg0, v_reg1);
            }
        } else {
            v_reg0 = make_uint4(0u, 0u, 0u, 0u);
            v_reg1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto stage_v = [&]() {
        const bool odd = (v_key & 1) != 0;
        const uint32_t ws[8] = {v_reg0.x, v_reg0.y, v_reg0.z, v_reg0.w,
                                v_reg1.x, v_reg1.y, v_reg1.z, v_reg1.w};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t own = ws[w];
            const uint32_t partner = static_cast<uint32_t>(
                __builtin_amdgcn_mov_dpp(static_cast<int>(own), 0xB1, 0xF, 0xF, false));
            const uint32_t pair = odd ? __builtin_amdgcn_perm(partner, own, 0x03020706u)
                                      : __builtin_amdgcn_perm(partner, own, 0x05040100u);
            const int dim = v_d16 + 2 * w + (odd ? 1 : 0);
            *reinterpret_cast<uint32_t*>(&v_lds[dim][v_key & ~1]) = pair;
        }
    };

    auto compute_scores = [&]() {
        wmma_f32_vec s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint4* kp = reinterpret_cast<const uint4*>(&k_lds[sub][s_kh * 64 + ks * 16]);
            const uint4 ab[2] = {kp[0], kp[1]};
            const wmma_f16_vec k_frag = __builtin_bit_cast(wmma_f16_vec, ab);
            s_acc = hip_wmma_f16(q_frag[ks], k_frag, s_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_lds[s_kh][s_rb][2 * i + half_id][sub] = s_acc[i];
        }
    };

    constexpr float kPUp = 16384.0f;
    auto compute_softmax = [&](uint4 u) {
        if (tid < 128) {
            const uint32_t u_s = pick_u(u, sm_seg);
            const int b4 = static_cast<int32_t>(u_s) >> 4;
            const uint32_t mask4 = u_s & 0xFu;
            const bool q_sel = sm_live && (((mask4 >> sm_q_in_pack) & 1u) != 0u);
            float vals_k[4];
            float part_max = -INFINITY;
            if (q_sel) {
                const float4 s0 = *reinterpret_cast<const float4*>(&s_lds[0][sm_rb][sm_row][sm_seg * 4]);
                const float4 s1 = *reinterpret_cast<const float4*>(&s_lds[1][sm_rb][sm_row][sm_seg * 4]);
                const float4 s2 = *reinterpret_cast<const float4*>(&s_lds[2][sm_rb][sm_row][sm_seg * 4]);
                const float4 s3 = *reinterpret_cast<const float4*>(&s_lds[3][sm_rb][sm_row][sm_seg * 4]);
                const float raw[4] = {
                    (s0.x + s1.x + s2.x + s3.x) * qdown,
                    (s0.y + s1.y + s2.y + s3.y) * qdown,
                    (s0.z + s1.z + s2.z + s3.z) * qdown,
                    (s0.w + s1.w + s2.w + s3.w) * qdown
                };
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int kp = (b4 << 2) + m;
                    vals_k[m] = (kp <= sm_q_max_tok) ? raw[m] : -INFINITY;
                    part_max = fmaxf(part_max, vals_k[m]);
                }
            } else {
#pragma unroll
                for (int m = 0; m < 4; ++m) vals_k[m] = -INFINITY;
            }
            part_max = fmaxf(part_max, qsa_xor_lane_f(part_max, 1));
            part_max = fmaxf(part_max, qsa_xor_lane_f(part_max, 2));

            const float prev_max = run_max;
            const float next_max = fmaxf(prev_max, part_max);
            const float prior_scale = (prev_max > -INFINITY) ? exp2f(prev_max - next_max) : 0.0f;
            float part_sum = 0.0f;
            __half ph[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float w = (vals_k[m] > -INFINITY) ? exp2f(vals_k[m] - next_max) : 0.0f;
                part_sum += w;
                ph[m] = __float2half(w * kPUp);
            }
            *reinterpret_cast<uint2*>(&p_lds[sm_rg][sm_seg * 4]) = *reinterpret_cast<const uint2*>(ph);
            part_sum += qsa_xor_lane_f(part_sum, 1);
            part_sum += qsa_xor_lane_f(part_sum, 2);
            run_max = next_max;
            run_sum = fmaf(prior_scale, run_sum, part_sum);
            if (sm_seg == 0) {
                row_scale[sm_rb][sm_row & 1][sm_row >> 1] = prior_scale;
            }
        }
    };

    auto compute_pv = [&]() {
#pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
            const float4 f0 = *reinterpret_cast<const float4*>(&row_scale[rb][half_id][0]);
            const float4 f1 = *reinterpret_cast<const float4*>(&row_scale[rb][half_id][4]);
            const float sc[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
#pragma unroll
            for (int dt = 0; dt < 2; ++dt)
#pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[rb][dt][i] *= sc[i];
        }
        wmma_f16_vec p_f[2];
#pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
            const uint4* pp = reinterpret_cast<const uint4*>(&p_lds[rb * 16 + sub][0]);
            const uint4 ab[2] = {pp[0], pp[1]};
            p_f[rb] = __builtin_bit_cast(wmma_f16_vec, ab);
        }
#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            const int dim = (wave + dt * 8) * 16 + sub;
            const uint4* vp = reinterpret_cast<const uint4*>(&v_lds[dim][0]);
            const uint4 ab[2] = {vp[0], vp[1]};
            const wmma_f16_vec v_f = __builtin_bit_cast(wmma_f16_vec, ab);
            o_acc[0][dt] = hip_wmma_f16(p_f[0], v_f, o_acc[0][dt]);
            o_acc[1][dt] = hip_wmma_f16(p_f[1], v_f, o_acc[1][dt]);
        }
    };

    // 3. Main 2-phase pipelined sweep over all tiles (streaming 64-tile batches for Sparse QSA).
    auto run_tile_batch = [&](int n_tiles) {
        if (n_tiles <= 0) return;
        uint4 cur_u = tile_entries(0);
        load_k(cur_u);
        for (int ti = 0; ti < n_tiles; ++ti) {
            stage_k();
            qsa_sync_lds();
            load_v(cur_u);
            compute_scores();
            stage_v();
            qsa_sync_lds();
            compute_softmax(cur_u);
            uint4 next_u = make_uint4(0xFFFFFFF0u, 0xFFFFFFF0u, 0xFFFFFFF0u, 0xFFFFFFF0u);
            if (ti + 1 < n_tiles) {
                next_u = tile_entries(ti + 1);
                load_k(next_u);
            }
            qsa_sync_lds();
            compute_pv();
            qsa_sync_lds();
            cur_u = next_u;
        }
    };

    if constexpr (DENSE) {
        run_tile_batch((max_tok_all + 1 + 15) >> 4);
    } else {
        while (true) {
            if (tid == 0) {
                int n_u = 0;
                while (n_u + sub_per_blk <= kBatchSubBlks) {
                    int mn = 0x7fffffff;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (s_cur_b[r] < mn) mn = s_cur_b[r];
                    }
                    if (mn == 0x7fffffff) break;
                    uint32_t mask = 0u;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (s_cur_b[r] == mn) {
                            mask |= (1u << r);
                            const int np = s_p[r] + 1;
                            s_p[r] = np;
                            s_cur_b[r] = (np < s_nb[r])
                                ? (__ldg(sel_ids + (size_t) (q0 + r) * sel_cap + (size_t) np * idx_block) >> blk_shift)
                                : 0x7fffffff;
                        }
                    }
                    const int base4 = mn * sub_per_blk;
                    for (int s = 0; s < sub_per_blk; ++s) {
                        const int b4 = base4 + s;
                        if ((b4 << 2) <= max_tok_all) {
                            s_union[n_u++] = (static_cast<uint32_t>(b4) << 4) | mask;
                        }
                    }
                }
                const int n_pad = (n_u + 3) & ~3;
                for (int k = n_u; k < n_pad; ++k) s_union[k] = 0xFFFFFFF0u;
                s_n_batch = n_pad >> 2;
            }
            qsa_sync_lds();
            const int n_tiles = s_n_batch;
            if (n_tiles == 0) break;
            run_tile_batch(n_tiles);
        }
    }

    // 4. Epilogue: normalize by (run_sum * kPUp) and optionally fuse attn_gate * sigmoid!
    if (tid < 128 && sm_seg == 0) {
        row_sum[sm_rg] = (run_sum > 0.0f) ? (1.0f / (run_sum * kPUp)) : 0.0f;
    }
    qsa_sync_lds();

#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            const int d = (wave + dt * 8) * 16 + sub;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = rb * 16 + 2 * i + half_id;
                const int ql = q0 + (r >> 3);
                if (ql < rows) {
                    const int hl = kvh * kAttnG + (r & 7);
                    float val = o_acc[rb][dt][i] * row_sum[r];
                    if constexpr (FUSE_GATE) {
                        const float g = qg_gate[((size_t) ql * n_head + hl) * (2 * kAttnHD) + kAttnHD + d];
                        val *= 1.0f / (1.0f + __expf(-g));
                    }
                    out[((size_t) ql * n_head + hl) * kAttnHD + d] = val;
                }
            }
        }
    }
#else
    (void) q; (void) keys; (void) vals; (void) kq8; (void) vq8; (void) sel_ids; (void) sel_cap;
    (void) sel_count; (void) idx_block; (void) blk_shift; (void) dense_pos; (void) qg_gate;
    (void) out; (void) n_kv; (void) rows; (void) scale_log2;
    __builtin_trap();
#endif
}

}  // namespace

static bool qsa_hip_packed_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_HIP_QSA_PACKED");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}

bool q4_qsa_attend_packed_hip(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                              const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                              float* out, int dim, int n_head, int n_kv, int rows, float scale, int idx_block,
                              const float* qg_gate, void* stream) {
    if (!q4_qsa_hip_wmma_enabled() || !qsa_hip_packed_on() || qsa_hip_wmma_arch() != 1) return false;
    if (rows < 4 || dim != kAttnHD || n_kv <= 0 || n_head != n_kv * kAttnG) return false;
    if (idx_block < 4 || idx_block > 32 || (idx_block & (idx_block - 1)) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(q) & 15u) != 0) return false;
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    if (!is_q8 && (!keys || !vals)) return false;

    int blk_shift = 2;
    for (int t = idx_block; t > 4; t >>= 1) ++blk_shift;
    const float scale_log2 = scale * 1.4426950408889634f;
    const dim3 grid((unsigned) n_kv, (unsigned) ((rows + 3) >> 2));
    const bool fg = (qg_gate != nullptr);
    if (is_q8) {
        if (fg) q4_attend_packed4_wmma_kernel<true, false, true><<<grid, 256, 0, cs(stream)>>>(
            q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count, idx_block, blk_shift,
            0, qg_gate, out, n_kv, rows, scale_log2);
        else q4_attend_packed4_wmma_kernel<true, false, false><<<grid, 256, 0, cs(stream)>>>(
            q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count, idx_block, blk_shift,
            0, nullptr, out, n_kv, rows, scale_log2);
    } else {
        if (fg) q4_attend_packed4_wmma_kernel<false, false, true><<<grid, 256, 0, cs(stream)>>>(
            q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count, idx_block, blk_shift,
            0, qg_gate, out, n_kv, rows, scale_log2);
        else q4_attend_packed4_wmma_kernel<false, false, false><<<grid, 256, 0, cs(stream)>>>(
            q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count, idx_block, blk_shift,
            0, nullptr, out, n_kv, rows, scale_log2);
    }
    checked_launch("q4_qsa_attend_packed_hip");
    return true;
}

bool q4_dense_attend_hip(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                         int64_t pos, int rows, float* out, int dim, int n_head, int n_kv, float scale,
                         const float* qg_gate, void* stream) {
    if (!q4_qsa_hip_wmma_enabled() || !qsa_hip_packed_on() || qsa_hip_wmma_arch() != 1) return false;
    if (rows < 16 || dim != kAttnHD || n_kv <= 0 || n_head != n_kv * kAttnG) return false;
    if ((reinterpret_cast<uintptr_t>(q) & 15u) != 0) return false;
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    if (!is_q8 && (!keys || !vals)) return false;

    const float scale_log2 = scale * 1.4426950408889634f;
    const dim3 grid((unsigned) n_kv, (unsigned) ((rows + 3) >> 2));
    const bool fg = (qg_gate != nullptr);
    if (is_q8) {
        if (fg) q4_attend_packed4_wmma_kernel<true, true, true><<<grid, 256, 0, cs(stream)>>>(
            q, nullptr, nullptr, kq8, vq8, nullptr, 0, nullptr, 4, 2,
            pos, qg_gate, out, n_kv, rows, scale_log2);
        else q4_attend_packed4_wmma_kernel<true, true, false><<<grid, 256, 0, cs(stream)>>>(
            q, nullptr, nullptr, kq8, vq8, nullptr, 0, nullptr, 4, 2,
            pos, nullptr, out, n_kv, rows, scale_log2);
    } else {
        if (fg) q4_attend_packed4_wmma_kernel<false, true, true><<<grid, 256, 0, cs(stream)>>>(
            q, keys, vals, Kvq8{}, Kvq8{}, nullptr, 0, nullptr, 4, 2,
            pos, qg_gate, out, n_kv, rows, scale_log2);
        else q4_attend_packed4_wmma_kernel<false, true, false><<<grid, 256, 0, cs(stream)>>>(
            q, keys, vals, Kvq8{}, Kvq8{}, nullptr, 0, nullptr, 4, 2,
            pos, nullptr, out, n_kv, rows, scale_log2);
    }
    checked_launch("q4_dense_attend_hip");
    return true;
}

}  // namespace strata::poly

#endif
