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
    static std::atomic<int> arch[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 3;
    }
    int cached = arch[dev].load(std::memory_order_relaxed);
    if (cached == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return 3;
        }
        if (strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName)) cached = 2;
        else if (strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName)) cached = 1;
        else cached = 3;
        arch[dev].store(cached, std::memory_order_relaxed);
    }
    return cached;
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

typedef _Float16 wmma_f16_vec __attribute__((ext_vector_type(kWmmaKL)));
typedef float wmma_f32_vec __attribute__((ext_vector_type(8)));

[[maybe_unused]] __device__ __forceinline__ wmma_f32_vec hip_wmma_f16(const wmma_f16_vec& a, const wmma_f16_vec& b,
                                                                      const wmma_f32_vec& c) {
#if QSA_HIP_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif QSA_HIP_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

// ============================================================================
// 1. 2-Way FP16 Split WMMA QSA Block Scorer (idx_dim = 128, idx_heads = 4 | 8)
//    - 2-way dynamic-scaled FP16 split: 22-bit mantissa (~2e-7 rel error vs FP32),
//      3 WMMAs/K-step (2x fewer than 3-way BF16's 6 WMMAs/K-step)
//    - 256 threads (8 waves): stages 32 key blocks in LDS (17.4 KiB -> 3 blk/WGP),
//      waves hold 16 query-head rows (4q x 4h or 2q x 8h) in registers,
//      writes score[tok * score_stride + b] 100% coalesced across 16 blocks!
// ============================================================================

constexpr int kScKT = 32;           // key blocks per LDS chunk (2 WMMA N-tiles of 16)
constexpr int kScChunks = 8;        // 8 chunks x 32 = 256 key blocks per CTA
constexpr int kScDim = 128;
[[maybe_unused]] constexpr int kScKS = kScDim + 8;   // 136 halves (272 B/row -> bank-conflict-free 16B LDS reads)

template <int IDX_HEADS>
__global__ void __launch_bounds__(256, 2)
q4_qsa_score_wmma_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                         float* __restrict__ score, int score_stride, int max_blocks, int rows,
                         int idx_block, long long pos, const long long* __restrict__ at) {
#if QSA_HIP_GFX11 || QSA_HIP_GFX12
    static_assert(IDX_HEADS == 4 || IDX_HEADS == 8, "IDX_HEADS must be 4 or 8");
    constexpr int kQPerWave = 16 / IDX_HEADS;     // 4 queries/wave (H=4) or 2 queries/wave (H=8)
    constexpr int kCTAQueries = 8 * kQPerWave;    // 32 queries/CTA (H=4) or 16 queries/CTA (H=8)

    __shared__ __align__(16) uint16_t sk[2][kScKT][kScKS]; // 2 * 32 * 136 * 2 = 17,408 B (< 21.5 KiB -> 3 blk/WGP)
    __shared__ float s_wmax[8];                            // 32 B

    const int t = threadIdx.x;
    const int lane = t & 31;
#if QSA_HIP_GFX11
    const int warp = __builtin_amdgcn_readfirstlane(t >> 5);
#else
    const int warp = t >> 5;
#endif
    const int l16 = lane & 15;
    const int g = lane >> 4;
    const int q0 = (int) blockIdx.y * kCTAQueries;
    const long long p0 = at ? at[0] : pos;
    const int q_end = min(q0 + kCTAQueries, rows);
    const long long hi_nv = (p0 + q_end) / idx_block;      // max valid blocks for any query in this CTA
    const float inv_sqrt_d = rsqrtf(float(kScDim));

    // Wave owns 16 query-head rows: row l16 = (local query l16/IDX_HEADS, head l16%IDX_HEADS).
    const int qt_lane = l16 / IDX_HEADS;
    const int qh_lane = l16 - qt_lane * IDX_HEADS;
    const int tok_lane = q0 + warp * kQPerWave + qt_lane;
    const bool q_live = (tok_lane < rows);
    const float* q_row = idx_q + ((size_t) (q_live ? tok_lane : 0) * IDX_HEADS + qh_lane) * kScDim;

    // Wave-local dynamic power-of-2 scaling of Q into FP16 normal range (exact exponent shift).
    float qm = 0.0f;
    if (q_live) {
        const float4* q4 = reinterpret_cast<const float4*>(q_row + QSA_KOFF(g));
#pragma unroll
        for (int kk = 0; kk < kScDim / 16; ++kk) {
#pragma unroll
            for (int j = 0; j < kWmmaKL / 4; ++j) {
                const float4 v = q4[kk * 4 + j];
                qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    int qe = 0;
    const bool qm_valid = (qm > 0.0f && isfinite(qm));
    if (qm_valid) frexpf(qm, &qe);
#if QSA_HIP_GFX11
    const int qshift = __builtin_amdgcn_readfirstlane(qm_valid ? min(100, max(-100, 12 - qe)) : 0);
#else
    const int qshift = qm_valid ? min(100, max(-100, 12 - qe)) : 0;
#endif
    const float qup = ldexpf(1.0f, qshift);
    const float q_unscale = ldexpf(inv_sqrt_d, -qshift);
#if QSA_HIP_GFX11
    // Prevent LLVM from keeping all 128 FP32 Q values live across the qm scan into Qh/Ql packing (~30 VGPRs).
    asm volatile("" : "+v"(q_row));
#endif

    // Preload 2-way FP16 split Q fragments into registers (packed as __half2 per step to avoid 256 scalar f16 live values!).
    wmma_f16_vec Qh[kScDim / 16], Ql[kScDim / 16];
#pragma unroll
    for (int kk = 0; kk < kScDim / 16; ++kk) {
        __half2 hh[kWmmaKL / 2], hl[kWmmaKL / 2];
        const float4* q4 = reinterpret_cast<const float4*>(q_row + kk * 16 + QSA_KOFF(g));
#pragma unroll
        for (int j = 0; j < kWmmaKL / 4; ++j) {
            const float4 v = q_live ? q4[j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float f0 = v.x * qup, f1 = v.y * qup, f2 = v.z * qup, f3 = v.w * qup;
            const __half2 h01 = __floats2half2_rn(f0, f1);
            const __half2 h23 = __floats2half2_rn(f2, f3);
            const float2 r01 = __half22float2(h01);
            const float2 r23 = __half22float2(h23);
            hh[j * 2 + 0] = h01;
            hh[j * 2 + 1] = h23;
            hl[j * 2 + 0] = __floats2half2_rn(f0 - r01.x, f1 - r01.y);
            hl[j * 2 + 1] = __floats2half2_rn(f2 - r23.x, f3 - r23.y);
        }
        Qh[kk] = __builtin_bit_cast(wmma_f16_vec, hh);
        Ql[kk] = __builtin_bit_cast(wmma_f16_vec, hl);
#if QSA_HIP_GFX11
        __builtin_amdgcn_sched_barrier(0);
#endif
    }

    // Cooperative K-loader coordinates: 8 threads per key block x 4 float4s = 128 floats (512 B coalesced!).
    const int kb_ld = t >> 3;          // 0..31 (key block in 32-block chunk)
    const int d_ld = (t & 7) * 16;     // 0, 16, ..., 112 (16 floats = 4 x float4 per thread)
    const int key_base = (int) blockIdx.x * (kScChunks * kScKT);
    const int key_end = min(key_base + kScChunks * kScKT, max_blocks);

    for (int c = 0; c < kScChunks; ++c) {
        const int k0 = key_base + c * kScKT;
        if (k0 >= key_end) break;

        // Causal early-exit: all remaining blocks in this CTA are >= hi_nv -> write -INFINITY coalesced and exit!
        if ((long long) k0 >= hi_nv) {
            for (int b = k0 + l16; b < key_end; b += 16) {
#pragma unroll
                for (int qt = 0; qt < kQPerWave; ++qt) {
                    const int tok = q0 + warp * kQPerWave + qt;
                    if (g == 0 && tok < rows) {
                        score[(size_t) tok * score_stride + b] = -INFINITY;
                    }
                }
            }
            break;
        }

        // Load 32 key blocks ONCE from idx_pool into registers, find chunk max, 2-way FP16 split into sk[2][32][136].
        const int kb_global = k0 + kb_ld;
        const bool kv_live = (kb_global < key_end) && ((long long) kb_global < hi_nv);
        float4 kv[4];
        float km = 0.0f;
        if (kv_live) {
            const float4* ksrc = reinterpret_cast<const float4*>(idx_pool + (size_t) kb_global * kScDim + d_ld);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                kv[j] = ksrc[j];
                km = fmaxf(km, fmaxf(fmaxf(fabsf(kv[j].x), fabsf(kv[j].y)), fmaxf(fabsf(kv[j].z), fabsf(kv[j].w))));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) kv[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) km = fmaxf(km, __shfl_xor_sync(0xffffffffu, km, o));
        if (lane == 0) s_wmax[warp] = km;
        __syncthreads();  // syncs s_wmax AND guarantees all waves finished reading previous chunk's sk!

        km = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                   fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
        int ke = 0;
        const bool km_valid = (km > 0.0f && isfinite(km));
        if (km_valid) frexpf(km, &ke);
#if QSA_HIP_GFX11
        const int kshift = __builtin_amdgcn_readfirstlane(km_valid ? min(100, max(-100, 12 - ke)) : 0);
#else
        const int kshift = km_valid ? min(100, max(-100, 12 - ke)) : 0;
#endif
        const float kup = ldexpf(1.0f, kshift);
        const float k_unscale = ldexpf(1.0f, -kshift);

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float f[4] = {kv[j].x * kup, kv[j].y * kup, kv[j].z * kup, kv[j].w * kup};
            __half hh[4], hl[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const _Float16 hi = static_cast<_Float16>(f[u]);
                hh[u] = __builtin_bit_cast(__half, hi);
                hl[u] = __builtin_bit_cast(__half, static_cast<_Float16>(f[u] - static_cast<float>(hi)));
            }
            *reinterpret_cast<uint2*>(&sk[0][kb_ld][d_ld + j * 4]) = *reinterpret_cast<const uint2*>(hh);
            *reinterpret_cast<uint2*>(&sk[1][kb_ld][d_ld + j * 4]) = *reinterpret_cast<const uint2*>(hl);
        }
        __syncthreads();

        // Sweep two 16-block WMMA N-tiles (ct = 0, 1) -> coalesced 16-block score stores!
#pragma unroll 1
        for (int ct = 0; ct < kScKT / 16; ++ct) {
            const int b0 = k0 + ct * 16;
            if (b0 >= key_end) break;
            const int b = b0 + l16;
            if ((long long) b0 >= hi_nv) {
                if (b < key_end && g == 0) {
#pragma unroll
                    for (int qt = 0; qt < kQPerWave; ++qt) {
                        const int tok = q0 + warp * kQPerWave + qt;
                        if (tok < rows) score[(size_t) tok * score_stride + b] = -INFINITY;
                    }
                }
                break;
            }

            wmma_f32_vec acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            wmma_f32_vec cor = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const uint16_t* kh_row = &sk[0][ct * 16 + l16][QSA_KOFF(g)];
            const uint16_t* kl_row = &sk[1][ct * 16 + l16][QSA_KOFF(g)];
#pragma unroll
            for (int kk = 0; kk < kScDim / 16; ++kk) {
                const wmma_f16_vec Kh = *reinterpret_cast<const wmma_f16_vec*>(kh_row + kk * 16);
                cor = hip_wmma_f16(Ql[kk], Kh, cor);
                acc = hip_wmma_f16(Qh[kk], Kh, acc);
#if QSA_HIP_GFX11
                __builtin_amdgcn_sched_barrier(0);
#endif
                const wmma_f16_vec Kl = *reinterpret_cast<const wmma_f16_vec*>(kl_row + kk * 16);
                cor = hip_wmma_f16(Qh[kk], Kl, cor);
#if QSA_HIP_GFX11
                __builtin_amdgcn_sched_barrier(0);
#endif
            }

            if (b < key_end) {
#if QSA_HIP_GFX11
                // On gfx11: D[i] is row (2*i + g), col l16.
                // Each query qt owns IDX_HEADS consecutive rows -> IDX_HEADS/2 elems in g=0 + IDX_HEADS/2 in g=1.
#pragma unroll
                for (int qt = 0; qt < kQPerWave; ++qt) {
                    float s = 0.0f;
#pragma unroll
                    for (int h2 = 0; h2 < IDX_HEADS / 2; ++h2) {
                        const int idx = qt * (IDX_HEADS / 2) + h2;
                        const float d = acc[idx] + cor[idx];
                        s += (d > 0.0f ? d : 0.0f);
                    }
                    s += __shfl_xor_sync(0xffffffffu, s, 16);
                    if (g == 0) {
                        const int tok = q0 + warp * kQPerWave + qt;
                        if (tok < rows) {
                            const long long nv_q = (p0 + tok + 1) / idx_block;
                            score[(size_t) tok * score_stride + b] =
                                ((long long) b >= nv_q) ? -INFINITY : ((s * q_unscale) * k_unscale);
                        }
                    }
                }
#else
                // On gfx12: D[i] is row (g*8 + i), col l16 -> each half g holds complete queries!
                constexpr int kQPerHalf = 8 / IDX_HEADS;
#pragma unroll
                for (int qh = 0; qh < kQPerHalf; ++qh) {
                    float s = 0.0f;
#pragma unroll
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        const int idx = qh * IDX_HEADS + h;
                        const float d = acc[idx] + cor[idx];
                        s += (d > 0.0f ? d : 0.0f);
                    }
                    const int tok = q0 + warp * kQPerWave + g * kQPerHalf + qh;
                    if (tok < rows) {
                        const long long nv_q = (p0 + tok + 1) / idx_block;
                        score[(size_t) tok * score_stride + b] =
                            ((long long) b >= nv_q) ? -INFINITY : ((s * q_unscale) * k_unscale);
                    }
                }
#endif
            }
        }
    }
#else
    (void) idx_q; (void) idx_pool; (void) score; (void) score_stride; (void) max_blocks;
    (void) rows; (void) idx_block; (void) pos; (void) at;
    __builtin_trap();
#endif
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
    const bool qm_valid = (qm > 0.0f && isfinite(qm));
    if (qm_valid) frexpf(qm, &qe);
    // Clamp shift to [-120, 120] so both qup = 2^shift and qdown = scale_log2 * 2^-shift remain finite normal
    // float32 even for tiny non-zero queries (0 < qm < 2^-114), preventing 0 * +Inf = NaN on padding lanes.
    const int qshift = qm_valid ? min(120, max(-120, 14 - qe)) : 0;
    const float qup = ldexpf(1.0f, qshift);
    const float qdown = ldexpf(scale_log2, -qshift);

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

    const unsigned gx = (unsigned) ((max_blocks + kScChunks * kScKT - 1) / (kScChunks * kScKT));
    if (idx_heads == 4) {
        const unsigned gy = (unsigned) ((rows + 32 - 1) / 32);
        q4_qsa_score_wmma_kernel<4><<<dim3(gx, gy), 256, 0, cs(stream)>>>(
            idx_q, idx_pool, score, score_stride, max_blocks, rows, idx_block, (long long) pos, at);
    } else {
        const unsigned gy = (unsigned) ((rows + 16 - 1) / 16);
        q4_qsa_score_wmma_kernel<8><<<dim3(gx, gy), 256, 0, cs(stream)>>>(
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
//    - 256 threads (8 waves), <= 21.5 KiB LDS -> 3 blocks/WGP (+50% occupancy on gfx1151!)
//    - Wave-private sv[8] aliases v_lds and s_lds (-8 KiB LDS, wave-local lgkm wait, 2 barriers/tile)
//    - Supports FP16 & Q8_0 KV, direct sel_mask or sel_ids, fused attn_gate*sigmoid, FP32 or FP16 out
// ============================================================================

namespace {

[[maybe_unused]] __device__ __forceinline__ __attribute__((convergent)) void qsa_sync_lds() {
#if QSA_HIP_GFX11
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
#else
    __syncthreads();
#endif
}

[[maybe_unused]] __device__ __forceinline__ void qsa_wait_lgkm() {
#if QSA_HIP_GFX11
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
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

[[maybe_unused]] __device__ __forceinline__ float qsa_fast_exp2f(float x) {
#if QSA_HIP_GFX11
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}

[[maybe_unused]] __device__ __forceinline__ int qsa_uniform_i32(int v) {
#if QSA_HIP_GFX11
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint32_t qsa_uniform_u32(uint32_t v) {
#if QSA_HIP_GFX11
    return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
#else
    return v;
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint4 qsa_i8x8_to_f16x8(uint2 codes, uint16_t scale_h) {
#if QSA_HIP_GFX11
    constexpr uint32_t kHM = 0x64646464u;
    const __half2 magic = __floats2half2_rn(-1152.0f, -1152.0f);
    const __half2 sc2 = __half2half2(__ushort_as_half(scale_h));
    const uint32_t w0 = codes.x ^ 0x80808080u;
    const uint32_t w1 = codes.y ^ 0x80808080u;
    __half2 h[4];
    h[0] = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(w0, kHM, 0x01050004u)), magic), sc2);
    h[1] = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(w0, kHM, 0x03070206u)), magic), sc2);
    h[2] = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(w1, kHM, 0x01050004u)), magic), sc2);
    h[3] = __hmul2(__hadd2(__builtin_bit_cast(__half2, __builtin_amdgcn_perm(w1, kHM, 0x03070206u)), magic), sc2);
    uint4 out;
    __builtin_memcpy(&out, &h[0], 16);
    return out;
#else
    const float sc = __half2float(__ushort_as_half(scale_h));
    const int8_t* b = reinterpret_cast<const int8_t*>(&codes);
    __half h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = __float2half(static_cast<float>(b[i]) * sc);
    uint4 out;
    __builtin_memcpy(&out, &h[0], 16);
    return out;
#endif
}

__device__ __forceinline__ void qsa_i8x16_to_f16x16(uint4 codes, uint16_t scale_h, uint4& out0, uint4& out1) {
#if QSA_HIP_GFX11
    constexpr uint32_t kHM = 0x64646464u;
    const __half2 magic = __floats2half2_rn(-1152.0f, -1152.0f);
    const __half2 sc2 = __half2half2(__ushort_as_half(scale_h));
    const uint32_t ws[4] = {codes.x ^ 0x80808080u, codes.y ^ 0x80808080u,
                            codes.z ^ 0x80808080u, codes.w ^ 0x80808080u};
    __half2 h[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t p0 = __builtin_amdgcn_perm(ws[i], kHM, 0x01050004u);
        const uint32_t p1 = __builtin_amdgcn_perm(ws[i], kHM, 0x03070206u);
        h[2 * i + 0] = __hmul2(__hadd2(__builtin_bit_cast(__half2, p0), magic), sc2);
        h[2 * i + 1] = __hmul2(__hadd2(__builtin_bit_cast(__half2, p1), magic), sc2);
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

// MODE: 0 = Dense Causal, 1 = Sparse via sel_ids, 2 = Sparse via compact uint32_t sel_mask
template <bool IS_Q8, int MODE, bool FUSE_GATE>
__global__ void __launch_bounds__(256, 2)
q4_attend_packed4_wmma_kernel(const float* __restrict__ q,
                              const uint16_t* __restrict__ keys, const uint16_t* __restrict__ vals,
                              Kvq8 kq8, Kvq8 vq8,
                              const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                              const uint32_t* __restrict__ sel_mask, int mask_words,
                              int idx_block, int blk_shift,
                              int64_t pos_base, const float* __restrict__ qg_gate,
                              float* __restrict__ out, __half* __restrict__ out_f16, int out_f16_stride,
                              int n_kv, int rows, float scale_log2) {
#if QSA_HIP_GFX11
    constexpr bool DENSE = (MODE == 0);
    constexpr bool USE_MASK = (MODE == 2);
    constexpr int kPackQ = 4;
    constexpr int kRows = kPackQ * kAttnG;    // 32 rows = 2 WMMA M-tiles of 16
    constexpr int kKeys = 16;
    constexpr int kKStride = kAttnHD + 8;     // 264 halves (528 B, 16-byte aligned, bank-conflict-free)
    constexpr int kVtStride = kKeys;          // 16 halves (32 B, XOR-swizzled: 0 bank conflicts)
    constexpr int kPStride = kKeys;           // 16 halves (32 B, XOR-swizzled: 0 bank conflicts)
    constexpr int kSStride = 16;              // 16 floats (64 B, bank-conflict-free float4 reads)
    constexpr int kWinWords = 1024;           // 32,768 blocks/window (128K ctx @ blk=4, 1M ctx @ blk=32)
    constexpr int kUnionCap = 876;            // 876 raw blocks/batch (3,504 keys @ blk=4, 28,032 @ blk=32)

    // Wave-private 1,024 B slot: wave w owns dims [32w, 32w+32) in v_lds AND writes its (s_kh, s_rb) slice in s_lds.
    // Because no other wave touches wave w's v_lds, v_lds -> compute_pv needs only wave-local lgkmcnt(0) (no s_barrier)
    // and then immediately reuses the exact same 1,024 B slot for s_lds -> saves 8,192 B LDS while keeping 2 barriers/tile!
    union alignas(16) WaveSlot {
        __half v_lds[32][kVtStride];          // 32 dims x 16 keys x 2 B = 1,024 B
        float  s_lds[16][kSStride];           // 16 rows x 16 keys x 4 B = 1,024 B
    };

    // Tile staging buffers and parallel bitmask builder are live in disjoint phases -> alias via union.
    union alignas(16) SharedWork {
        struct {
            __half   k_lds[kKeys][kKStride];  // 8,448 B
            WaveSlot sv[8];                   // 8,192 B (aliases BOTH v_lds and s_lds!)
            __half   p_lds[kRows][kPStride];  // 1,024 B
        } tile;                               // 17,664 B
        struct {
            uint32_t qmask[MODE == 1 ? kWinWords : 1][4]; // 16,384 B (MODE==1 only) or 16 B
            uint32_t wave_cnt[8];                         // 32 B
        } bld;                                            // <= 16,416 B (fits inside 17,664 B!)
    };

    __shared__ SharedWork S;                                                          // 17,664 B
    __shared__ __attribute__((aligned(16))) float row_scale[2][2][8];                 // 128 B
    __shared__ float row_sum[kRows];                                                  // 128 B
    __shared__ __attribute__((aligned(16))) uint32_t s_union[DENSE ? 1 : (kUnionCap + 4)]; // 3,520 B (Sparse)
    __shared__ int32_t s_nb[4];                                                       // 16 B
    __shared__ int32_t s_max_tok[4];                                                  // 16 B
    // Total LDS: 21,472 B (<= 21,504 B -> 3 blocks/64KiB = +50% occupancy!) for Sparse; 17,956 B for Dense!

    // Grid is (n_kv, n_qgrp), so adjacent CTAs pair neighboring KV heads of the same query pack for L2/MALL reuse.
    const int kvh = (int) blockIdx.x;
    const int q_grp = (int) blockIdx.y;
    const int q0 = q_grp * kPackQ;
    if (q0 >= rows) return;

    const int tid = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half_id = lane >> 4;
    const int n_head = n_kv * kAttnG;
    const size_t hq_stride = (size_t) n_head * kAttnHD;
    const uint32_t kv_stride_u32 = static_cast<uint32_t>(n_kv * kAttnHD);
    const int sub_shift = blk_shift - 2;
    const int sub_per_blk = 1 << sub_shift;
    const int sub_mask = sub_per_blk - 1;

    // 1. Initialize per-query metadata AND compute dynamic power-of-2 Q scaling in a SINGLE barrier!
    if constexpr (MODE == 1) {
        if (tid < 4) {
            const int qi = q0 + tid;
            if (qi < rows) {
                const int cnt = sel_count[qi];
                const int nb = (cnt > 0) ? ((cnt + idx_block - 1) >> blk_shift) : 0;
                s_nb[tid] = nb;
                s_max_tok[tid] = (cnt > 0) ? __ldg(sel_ids + (size_t) qi * sel_cap + (cnt - 1)) : -1;
            } else {
                s_nb[tid] = 0;
                s_max_tok[tid] = -1;
            }
        }
    } else {
        if (tid < 4) {
            const int qi = q0 + tid;
            s_max_tok[tid] = (qi < rows) ? static_cast<int32_t>(pos_base + qi) : -1;
        }
    }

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

    const int32_t max_tok_all = qsa_uniform_i32(max(max(s_max_tok[0], s_max_tok[1]), max(s_max_tok[2], s_max_tok[3])));
    qm = fmaxf(fmaxf(fmaxf(row_sum[0], row_sum[1]), fmaxf(row_sum[2], row_sum[3])),
               fmaxf(fmaxf(row_sum[4], row_sum[5]), fmaxf(row_sum[6], row_sum[7])));
    int qe = 0;
    const bool qm_valid = (qm > 0.0f && isfinite(qm));
    if (qm_valid) frexpf(qm, &qe);
    // Clamp shift to [-120, 120] so both qup = 2^shift and qdown = scale_log2 * 2^-shift remain finite normal
    // float32 even for tiny non-zero queries (0 < qm < 2^-114), preventing 0 * +Inf = NaN on padding lanes.
    const int qshift = qsa_uniform_i32(qm_valid ? min(120, max(-120, 14 - qe)) : 0);
    const float qup = ldexpf(1.0f, qshift);
    const float qdown = ldexpf(scale_log2, -qshift);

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

    // Output accumulators: wave w owns consecutive dim tiles {2*w, 2*w + 1} (dims [32w, 32w + 32)) across both row blocks!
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
    const int sm_p_col = (sm_seg * 4) ^ (((sm_rg >> 2) & 1) << 3);

    const uint32_t k_cs_u32 = IS_Q8 ? static_cast<uint32_t>(kq8.rs ? kq8.rs : (size_t) kv_stride_u32) : kv_stride_u32;
    const uint32_t v_cs_u32 = IS_Q8 ? static_cast<uint32_t>(vq8.rs ? vq8.rs : (size_t) kv_stride_u32) : kv_stride_u32;
    const uint32_t k_ss_u32 = k_cs_u32 >> 5;
    const uint32_t v_ss_u32 = v_cs_u32 >> 5;

    // Direct single-entry 4-token sub-block lookup (zero 4-way branching!).
    // Sentinel 0xFFFFFFF0u decodes to b4 < 0, mask4 = 0 for all sub_shift in {0, 1, 2, 3}.
    auto sub_b4 = [&](int sub_idx) -> int {
        if constexpr (DENSE) {
            return sub_idx;
        } else {
            const uint32_t e = s_union[sub_idx >> sub_shift];
            return ((static_cast<int32_t>(e) >> 4) << sub_shift) + (sub_idx & sub_mask);
        }
    };
    auto sub_entry = [&](int sub_idx) -> uint32_t {
        if constexpr (DENSE) {
            return (static_cast<uint32_t>(sub_idx) << 4) | 0xFu;
        } else {
            const uint32_t e = s_union[sub_idx >> sub_shift];
            const int32_t b4 = ((static_cast<int32_t>(e) >> 4) << sub_shift) + (sub_idx & sub_mask);
            return (static_cast<uint32_t>(b4) << 4) | (e & 0xFu);
        }
    };

    // Wave-coalesced K load: wave reads key row `wave` (512 B FP16 or 256 B Q8 contiguous!) then `wave + 8`.
    const int k_row0 = qsa_uniform_i32(wave);
    const int k_row1 = k_row0 + 8;
    const int k_sub0 = k_row0 >> 2;     // 0 or 1 (wave-uniform SGPR)
    const int k_sub1 = k_row1 >> 2;     // 2 or 3 (wave-uniform SGPR)
    const int k_off = k_row0 & 3;       // 0..3   (wave-uniform SGPR)
    const int k_d8 = lane * 8;          // 0, 8, ..., 248 (16 B FP16 or 8 B Q8 per lane)
    const int k_sg = lane >> 2;         // 0..7 (Q8_0 32-dim scale group)

    const int kvh_off_d = kvh * kAttnHD;
    const int kvh_off_s = kvh * 8;
    const uint16_t* k_head_f16 = (!IS_Q8) ? (keys + kvh_off_d) : nullptr;
    const uint16_t* v_head_f16 = (!IS_Q8) ? (vals + kvh_off_d) : nullptr;

    // V load: wave w loads dims [32*w, 32*w + 32) into its OWN private S.tile.sv[w].v_lds[32][16]!
    // Both halves of wave w share Q8_0 scale group `k_row0` (wave-uniform!).
    const int v_key = lane & 15;        // 0..15 (key in tile)
    const int v_sub = v_key >> 2;       // 0..3
    const int v_off = v_key & 3;        // 0..3
    const int v_d16_local = half_id * 16;          // 0 or 16 within S.tile.sv[k_row0].v_lds
    const int v_d16_global = k_row0 * 32 + v_d16_local; // 0, 16, ..., 240
    const bool v_odd = (v_key & 1) != 0;
    const int v_xor2 = half_id << 1;               // 0 for lanes 0..15, 2 for lanes 16..31
    const int v_r0 = v_d16_local + v_xor2 + (v_odd ? 1 : 0);
    const int v_r1 = v_d16_local + (2 ^ v_xor2) + (v_odd ? 1 : 0);
    const int v_col_even = (v_key & ~1);
    const int v_col_odd = v_col_even ^ 8;

    // Loop-invariant swizzled LDS row/col indices inside S.tile.sv[k_row0].v_lds and p_lds for compute_pv.
    const int pv_v_row0 = sub;                     // dt = 0: dims [32w, 32w+16)
    const int pv_v_row1 = 16 + (sub ^ 2);          // dt = 1: dims [32w+16, 32w+32)
    const int pv_v_swiz = ((sub >> 2) & 1) << 3;
    const int pv_p_swiz = ((sub >> 2) & 1) << 3;

    // Prefetch register buffers (for Q8_0, dequantization is deferred to stage_k/stage_v so loads stay in flight!).
    uint4 k_f16_0, k_f16_1;
    uint2 k_q8_c0, k_q8_c1;
    uint16_t k_q8_s0 = 0u, k_q8_s1 = 0u;

    uint4 v_f16_0, v_f16_1;
    uint4 v_q8_c;
    uint16_t v_q8_s = 0u;

    auto load_k = [&](int ti) {
        const int b4_0 = qsa_uniform_i32(sub_b4(ti * 4 + k_sub0));
        const int b4_1 = qsa_uniform_i32(sub_b4(ti * 4 + k_sub1));
        const int kp0 = (b4_0 << 2) + k_off;
        const int kp1 = (b4_1 << 2) + k_off;
        if constexpr (!IS_Q8) {
            if (kp0 >= 0 && kp0 <= max_tok_all) {
                const uint64_t off0 = static_cast<uint64_t>(static_cast<uint32_t>(kp0)) * kv_stride_u32;
                k_f16_0 = __ldg(reinterpret_cast<const uint4*>(k_head_f16 + off0 + k_d8));
            } else {
                k_f16_0 = make_uint4(0u, 0u, 0u, 0u);
            }
            if (kp1 >= 0 && kp1 <= max_tok_all) {
                const uint64_t off1 = static_cast<uint64_t>(static_cast<uint32_t>(kp1)) * kv_stride_u32;
                k_f16_1 = __ldg(reinterpret_cast<const uint4*>(k_head_f16 + off1 + k_d8));
            } else {
                k_f16_1 = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            if (kp0 >= 0 && kp0 <= max_tok_all) {
                const uint32_t uk0 = static_cast<uint32_t>(kp0);
                k_q8_c0 = __ldg(reinterpret_cast<const uint2*>(kq8.codes + static_cast<uint64_t>(uk0) * k_cs_u32 + kvh_off_d + k_d8));
                k_q8_s0 = __ldg(kq8.scales + static_cast<uint64_t>(uk0) * k_ss_u32 + kvh_off_s + k_sg);
            } else {
                k_q8_c0 = make_uint2(0u, 0u);
                k_q8_s0 = 0u;
            }
            if (kp1 >= 0 && kp1 <= max_tok_all) {
                const uint32_t uk1 = static_cast<uint32_t>(kp1);
                k_q8_c1 = __ldg(reinterpret_cast<const uint2*>(kq8.codes + static_cast<uint64_t>(uk1) * k_cs_u32 + kvh_off_d + k_d8));
                k_q8_s1 = __ldg(kq8.scales + static_cast<uint64_t>(uk1) * k_ss_u32 + kvh_off_s + k_sg);
            } else {
                k_q8_c1 = make_uint2(0u, 0u);
                k_q8_s1 = 0u;
            }
        }
    };

    auto stage_k = [&]() {
        if constexpr (!IS_Q8) {
            *reinterpret_cast<uint4*>(&S.tile.k_lds[k_row0][k_d8]) = k_f16_0;
            *reinterpret_cast<uint4*>(&S.tile.k_lds[k_row1][k_d8]) = k_f16_1;
        } else {
            *reinterpret_cast<uint4*>(&S.tile.k_lds[k_row0][k_d8]) = qsa_i8x8_to_f16x8(k_q8_c0, k_q8_s0);
            *reinterpret_cast<uint4*>(&S.tile.k_lds[k_row1][k_d8]) = qsa_i8x8_to_f16x8(k_q8_c1, k_q8_s1);
        }
    };

    auto load_v = [&](int ti) {
        const int b4 = sub_b4(ti * 4 + v_sub);
        const int vp = (b4 << 2) + v_off;
        if constexpr (!IS_Q8) {
            if (vp >= 0 && vp <= max_tok_all) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    v_head_f16 + static_cast<uint64_t>(static_cast<uint32_t>(vp)) * kv_stride_u32 + v_d16_global);
                v_f16_0 = __ldg(src + 0);
                v_f16_1 = __ldg(src + 1);
            } else {
                v_f16_0 = make_uint4(0u, 0u, 0u, 0u);
                v_f16_1 = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            if (vp >= 0 && vp <= max_tok_all) {
                const uint32_t uv = static_cast<uint32_t>(vp);
                v_q8_c = __ldg(reinterpret_cast<const uint4*>(vq8.codes + static_cast<uint64_t>(uv) * v_cs_u32 + kvh_off_d + v_d16_global));
                v_q8_s = __ldg(vq8.scales + static_cast<uint64_t>(uv) * v_ss_u32 + kvh_off_s + k_row0);
            } else {
                v_q8_c = make_uint4(0u, 0u, 0u, 0u);
                v_q8_s = 0u;
            }
        }
    };

    auto stage_v = [&]() {
        uint4 vr0, vr1;
        if constexpr (!IS_Q8) {
            vr0 = v_f16_0;
            vr1 = v_f16_1;
        } else {
            qsa_i8x16_to_f16x16(v_q8_c, v_q8_s, vr0, vr1);
        }
        const uint32_t ws[8] = {vr0.x, vr0.y, vr0.z, vr0.w,
                                vr1.x, vr1.y, vr1.z, vr1.w};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t own = ws[w];
            const uint32_t partner = static_cast<uint32_t>(
                __builtin_amdgcn_mov_dpp(static_cast<int>(own), 0xB1, 0xF, 0xF, false));
            const uint32_t pair = v_odd ? __builtin_amdgcn_perm(partner, own, 0x03020706u)
                                        : __builtin_amdgcn_perm(partner, own, 0x05040100u);
            const int row_s = ((w & 1) == 0 ? v_r0 : v_r1) + ((w & ~1) * 2);
            const int col_s = ((w & 2) == 0) ? v_col_even : v_col_odd;
            *reinterpret_cast<uint32_t*>(&S.tile.sv[k_row0].v_lds[row_s][col_s]) = pair;
        }
    };

    auto compute_scores = [&]() {
        wmma_f32_vec s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint4* kp = reinterpret_cast<const uint4*>(&S.tile.k_lds[sub][s_kh * 64 + ks * 16]);
            const uint4 ab[2] = {kp[0], kp[1]};
            const wmma_f16_vec k_frag = __builtin_bit_cast(wmma_f16_vec, ab);
            s_acc = hip_wmma_f16(q_frag[ks], k_frag, s_acc);
            if (ks == 1) __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            S.tile.sv[k_row0].s_lds[2 * i + half_id][sub] = s_acc[i];
        }
    };

    constexpr float kPUp = 16384.0f;
    auto compute_softmax = [&](int ti) {
        if (tid < 128) {
            const uint32_t u_s = sub_entry(ti * 4 + sm_seg);
            const int b4 = static_cast<int32_t>(u_s) >> 4;
            const bool q_sel = DENSE ? sm_live : (sm_live && (((u_s >> sm_q_in_pack) & 1u) != 0u));
            float vals_k[4];
            float part_max = -INFINITY;
            if (q_sel) {
                const float4 s0 = *reinterpret_cast<const float4*>(&S.tile.sv[0 | sm_rb].s_lds[sm_row][sm_seg * 4]);
                const float4 s1 = *reinterpret_cast<const float4*>(&S.tile.sv[2 | sm_rb].s_lds[sm_row][sm_seg * 4]);
                const float4 s2 = *reinterpret_cast<const float4*>(&S.tile.sv[4 | sm_rb].s_lds[sm_row][sm_seg * 4]);
                const float4 s3 = *reinterpret_cast<const float4*>(&S.tile.sv[6 | sm_rb].s_lds[sm_row][sm_seg * 4]);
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
            const float prior_scale = qsa_fast_exp2f((prev_max > -INFINITY) ? (prev_max - next_max) : -150.0f);
            float part_sum = 0.0f;
            __half ph[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float w = qsa_fast_exp2f((vals_k[m] > -INFINITY) ? (vals_k[m] - next_max) : -150.0f);
                part_sum += w;
                ph[m] = __float2half(w * kPUp);
            }
            *reinterpret_cast<uint2*>(&S.tile.p_lds[sm_rg][sm_p_col]) = *reinterpret_cast<const uint2*>(ph);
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
        __builtin_amdgcn_sched_barrier(0);
        wmma_f16_vec p_f[2];
#pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
            const int r = rb * 16 + sub;
            const uint4 ab[2] = {
                *reinterpret_cast<const uint4*>(&S.tile.p_lds[r][pv_p_swiz]),
                *reinterpret_cast<const uint4*>(&S.tile.p_lds[r][pv_p_swiz ^ 8])
            };
            p_f[rb] = __builtin_bit_cast(wmma_f16_vec, ab);
        }
        {
            const uint4 ab0[2] = {
                *reinterpret_cast<const uint4*>(&S.tile.sv[k_row0].v_lds[pv_v_row0][pv_v_swiz]),
                *reinterpret_cast<const uint4*>(&S.tile.sv[k_row0].v_lds[pv_v_row0][pv_v_swiz ^ 8])
            };
            const wmma_f16_vec v_f0 = __builtin_bit_cast(wmma_f16_vec, ab0);
            o_acc[0][0] = hip_wmma_f16(p_f[0], v_f0, o_acc[0][0]);
            o_acc[1][0] = hip_wmma_f16(p_f[1], v_f0, o_acc[1][0]);
        }
        __builtin_amdgcn_sched_barrier(0);
        {
            const uint4 ab1[2] = {
                *reinterpret_cast<const uint4*>(&S.tile.sv[k_row0].v_lds[pv_v_row1][pv_v_swiz]),
                *reinterpret_cast<const uint4*>(&S.tile.sv[k_row0].v_lds[pv_v_row1][pv_v_swiz ^ 8])
            };
            const wmma_f16_vec v_f1 = __builtin_bit_cast(wmma_f16_vec, ab1);
            o_acc[0][1] = hip_wmma_f16(p_f[0], v_f1, o_acc[0][1]);
            o_acc[1][1] = hip_wmma_f16(p_f[1], v_f1, o_acc[1][1]);
        }
    };

    // 3. True 2-phase software-pipelined tile sweep (2 barriers/tile, wave-private sv[8] aliasing, full K & V prefetch hiding).
    auto run_tile_batch = [&](int n_tiles) {
        if (n_tiles <= 0) return;
        load_k(0);
        load_v(0);
        stage_k();
        if (n_tiles > 1) load_k(1);
        qsa_sync_lds();
        compute_scores();
        qsa_sync_lds();
        compute_softmax(0);
        if (n_tiles > 1) {
            stage_k();
            if (n_tiles > 2) load_k(2);
        }
        qsa_sync_lds();

        for (int ti = 0; ti < n_tiles; ++ti) {
            // Phase A: wave w stages V(ti) -> sv[w].v_lds, prefetches V(ti+1), computes PV(ti) (wave-local wait, NO barrier!),
            // then immediately reuses sv[w].s_lds to compute S(ti+1)!
            const bool has_next = (ti + 1 < n_tiles);
            stage_v();
            if (has_next) load_v(ti + 1);
            qsa_wait_lgkm();
            compute_pv();
#pragma unroll
            for (int rb = 0; rb < 2; ++rb)
#pragma unroll
                for (int dt = 0; dt < 2; ++dt)
                    asm volatile("" : "+v"(o_acc[rb][dt]));
            if (!has_next) break;
            asm volatile("" ::: "memory");
            compute_scores();
            qsa_sync_lds();

            // Phase B: softmax(ti+1) (waves 0..3) overlapped with stage K(ti+2) and prefetch K(ti+3).
            compute_softmax(ti + 1);
            if (ti + 2 < n_tiles) {
                stage_k();
                if (ti + 3 < n_tiles) load_k(ti + 3);
            }
            qsa_sync_lds();
        }
    };

    if constexpr (DENSE) {
        if (max_tok_all >= 0) {
            run_tile_batch((max_tok_all + 1 + 15) >> 4);
        }
    } else if constexpr (USE_MASK) {
        if (max_tok_all >= 0) {
            const int max_blk = (max_tok_all >> blk_shift) + 1;
            const int end_word = min((max_blk + 31) >> 5, mask_words);
            int cur_blk = 0;
            while (cur_blk < max_blk) {
                const int cur_word = cur_blk >> 5;
                if (cur_word >= end_word) break;
                const int win_words = min(end_word - cur_word, kWinWords);
                if (cur_blk > 0) qsa_sync_lds();

                const int live_q = min(4, rows - q0);
                const uint32_t* mask_q0 = sel_mask + (size_t) q0 * mask_words;
                const size_t mw = (size_t) mask_words;
                auto load_mask4 = [&](int w) -> uint4 {
                    const uint32_t* mp = mask_q0 + w;
                    uint4 m = make_uint4(0u, 0u, 0u, 0u);
                    if (live_q > 0) m.x = __ldg(mp);
                    if (live_q > 1) m.y = __ldg(mp + mw);
                    if (live_q > 2) m.z = __ldg(mp + mw * 2);
                    if (live_q > 3) m.w = __ldg(mp + mw * 3);
                    if (w == cur_word && (cur_blk & 31) != 0) {
                        const uint32_t lo = ~0u << (cur_blk & 31);
                        m.x &= lo; m.y &= lo; m.z &= lo; m.w &= lo;
                    }
                    if (((w + 1) << 5) > max_blk) {
                        const uint32_t hi = (1u << (max_blk & 31)) - 1u;
                        m.x &= hi; m.y &= hi; m.z &= hi; m.w &= hi;
                    }
                    return m;
                };

                const int wpt = (win_words + 255) >> 8;
                uint4 m_first = make_uint4(0u, 0u, 0u, 0u);
                uint32_t cnt = 0u;
                for (int j = 0; j < wpt; ++j) {
                    const int off_w = tid * wpt + j;
                    if (off_w < win_words) {
                        const uint4 m = load_mask4(cur_word + off_w);
                        if (j == 0) m_first = m;
                        cnt += static_cast<uint32_t>(__popc(m.x | m.y | m.z | m.w));
                    }
                }

                uint32_t scan = cnt;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const uint32_t prev = __shfl_up_sync(0xffffffffu, scan, off);
                    if (lane >= off) scan += prev;
                }
                if (lane == 31) S.bld.wave_cnt[wave] = scan;
                qsa_sync_lds();

                uint32_t prefix = scan - cnt;
                uint32_t total_v = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const uint32_t wc = qsa_uniform_u32(S.bld.wave_cnt[w]);
                    if (w < k_row0) prefix += wc;
                    total_v += wc;
                }
                const uint32_t total = qsa_uniform_u32(total_v);

                if (cnt != 0u && prefix < static_cast<uint32_t>(kUnionCap)) {
                    uint32_t out_idx = prefix;
                    for (int j = 0; j < wpt && out_idx < static_cast<uint32_t>(kUnionCap); ++j) {
                        const int off_w = tid * wpt + j;
                        if (off_w < win_words) {
                            const uint4 m = (j == 0) ? m_first : load_mask4(cur_word + off_w);
                            uint32_t bits = m.x | m.y | m.z | m.w;
                            const int blk_base = (cur_word + off_w) << 5;
                            while (bits != 0u && out_idx < static_cast<uint32_t>(kUnionCap)) {
                                const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(bits));
                                const uint32_t m4 =
                                    ((m.x >> bit) & 1u) |
                                    (((m.y >> bit) & 1u) << 1) |
                                    (((m.z >> bit) & 1u) << 2) |
                                    (((m.w >> bit) & 1u) << 3);
                                s_union[out_idx++] = (static_cast<uint32_t>(blk_base + static_cast<int>(bit)) << 4) | m4;
                                bits &= bits - 1u;
                            }
                        }
                    }
                }
                const int n_emit = min(static_cast<int>(total), kUnionCap);
                if (tid < 4) {
                    s_union[n_emit + tid] = 0xFFFFFFF0u;
                }
                qsa_sync_lds();

                if (total > static_cast<uint32_t>(kUnionCap)) {
                    cur_blk = qsa_uniform_i32(static_cast<int>(s_union[kUnionCap - 1] >> 4)) + 1;
                } else {
                    cur_blk = (cur_word + win_words) << 5;
                }

                if (n_emit > 0) {
                    const int last_b = qsa_uniform_i32(static_cast<int>(s_union[n_emit - 1] >> 4));
                    const int last_valid_subs = min(sub_per_blk, ((max_tok_all >> 2) - (last_b << sub_shift)) + 1);
                    const int n_sub = ((n_emit - 1) << sub_shift) + last_valid_subs;
                    const int n_tiles = (n_sub + 3) >> 2;
                    run_tile_batch(n_tiles);
                }
            }
        }
    } else if (max_tok_all >= 0) {
        const int max_blk = (max_tok_all >> blk_shift) + 1;
        int cur_blk = 0;
        while (cur_blk < max_blk) {
            const int win_blks = min(max_blk - cur_blk, kWinWords * 32);
            const int win_words = (win_blks + 31) >> 5;
            if (cur_blk > 0) qsa_sync_lds();

            // 3a. Parallel zero S.bld.qmask[0..win_words-1] (uint4 = 16 B/store).
            for (int w = tid; w < win_words; w += 256) {
                *reinterpret_cast<uint4*>(&S.bld.qmask[w][0]) = make_uint4(0u, 0u, 0u, 0u);
            }
            qsa_sync_lds();

            // 3b. Parallel scatter sel_ids -> S.bld.qmask (64 threads = 2 waves per query, all loads independent).
            {
                const int qr = qsa_uniform_i32(wave >> 1);
                const int t64 = tid & 63;
                const int nb = qsa_uniform_i32(s_nb[qr]);
                if (nb > 0) {
                    const int32_t* row_ids = sel_ids + (size_t) (q0 + qr) * sel_cap;
                    for (int p = t64; p < nb; p += 64) {
                        const int b = __ldg(row_ids + (size_t) p * idx_block) >> blk_shift;
                        const int rel = b - cur_blk;
                        if (static_cast<unsigned>(rel) < static_cast<unsigned>(win_blks)) {
                            atomicOr(&S.bld.qmask[rel >> 5][qr], 1u << (rel & 31));
                        }
                    }
                }
            }
            qsa_sync_lds();

            // 3c. Parallel OR + __popc + block-wide exclusive prefix scan + sorted emission into s_union!
            const int wpt = (win_words + 255) >> 8;
            uint32_t cnt = 0u;
            for (int j = 0; j < wpt; ++j) {
                const int w = tid * wpt + j;
                if (w < win_words) {
                    const uint4 m = *reinterpret_cast<const uint4*>(&S.bld.qmask[w][0]);
                    cnt += static_cast<uint32_t>(__popc(m.x | m.y | m.z | m.w));
                }
            }
            uint32_t scan = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) scan += prev;
            }
            if (lane == 31) S.bld.wave_cnt[wave] = scan;
            qsa_sync_lds();

            uint32_t prefix = scan - cnt;
            uint32_t total_v = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t wc = qsa_uniform_u32(S.bld.wave_cnt[w]);
                if (w < k_row0) prefix += wc;
                total_v += wc;
            }
            const uint32_t total = qsa_uniform_u32(total_v);

            if (cnt != 0u && prefix < static_cast<uint32_t>(kUnionCap)) {
                uint32_t out_idx = prefix;
                for (int j = 0; j < wpt && out_idx < static_cast<uint32_t>(kUnionCap); ++j) {
                    const int w = tid * wpt + j;
                    if (w < win_words) {
                        const uint4 m = *reinterpret_cast<const uint4*>(&S.bld.qmask[w][0]);
                        uint32_t bits = m.x | m.y | m.z | m.w;
                        const int blk_base = cur_blk + (w << 5);
                        while (bits != 0u && out_idx < static_cast<uint32_t>(kUnionCap)) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(bits));
                            const uint32_t m4 =
                                ((m.x >> bit) & 1u) |
                                (((m.y >> bit) & 1u) << 1) |
                                (((m.z >> bit) & 1u) << 2) |
                                (((m.w >> bit) & 1u) << 3);
                            s_union[out_idx++] = (static_cast<uint32_t>(blk_base + static_cast<int>(bit)) << 4) | m4;
                            bits &= bits - 1u;
                        }
                    }
                }
            }
            const int n_emit = min(static_cast<int>(total), kUnionCap);
            if (tid < 4) {
                s_union[n_emit + tid] = 0xFFFFFFF0u;
            }
            qsa_sync_lds();

            if (total > static_cast<uint32_t>(kUnionCap)) {
                cur_blk = qsa_uniform_i32(static_cast<int>(s_union[kUnionCap - 1] >> 4)) + 1;
            } else {
                cur_blk += win_blks;
            }

            if (n_emit > 0) {
                const int last_b = qsa_uniform_i32(static_cast<int>(s_union[n_emit - 1] >> 4));
                const int last_valid_subs = min(sub_per_blk, ((max_tok_all >> 2) - (last_b << sub_shift)) + 1);
                const int n_sub = ((n_emit - 1) << sub_shift) + last_valid_subs;
                const int n_tiles = (n_sub + 3) >> 2;
                run_tile_batch(n_tiles);
            }
        }
    }

    // 4. Epilogue: normalize by (run_sum * kPUp), optionally fuse attn_gate * sigmoid, write FP32 out or clamped RNE FP16!
    if (tid < 128 && sm_seg == 0) {
        row_sum[sm_rg] = (run_sum > 0.0f) ? (1.0f / (run_sum * kPUp)) : 0.0f;
    }
    qsa_sync_lds();

#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
        float inv_s[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            inv_s[i] = row_sum[rb * 16 + 2 * i + half_id];
        }
#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            const int d = (k_row0 * 2 + dt) * 16 + sub;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = rb * 16 + 2 * i + half_id;
                const int ql = q0 + (r >> 3);
                if (ql < rows) {
                    const int hl = kvh * kAttnG + (r & 7);
                    float val = o_acc[rb][dt][i] * inv_s[i];
                    if constexpr (FUSE_GATE) {
                        const float g = qg_gate[((size_t) ql * n_head + hl) * (2 * kAttnHD) + kAttnHD + d];
                        val *= 1.0f / (1.0f + __expf(-g));
                    }
                    if (out_f16 != nullptr) {
                        val = fminf(fmaxf(val, -65504.0f), 65504.0f);
                        out_f16[(size_t) ql * (size_t) out_f16_stride + (size_t) hl * kAttnHD + d] = __float2half_rn(val);
                    } else {
                        out[((size_t) ql * n_head + hl) * kAttnHD + d] = val;
                    }
                }
            }
        }
    }
#else
    (void) q; (void) keys; (void) vals; (void) kq8; (void) vq8; (void) sel_ids; (void) sel_cap;
    (void) sel_count; (void) sel_mask; (void) mask_words; (void) idx_block; (void) blk_shift;
    (void) pos_base; (void) qg_gate; (void) out; (void) out_f16; (void) out_f16_stride;
    (void) n_kv; (void) rows; (void) scale_log2;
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
                              const float* qg_gate, void* stream,
                              const uint32_t* sel_mask, int mask_words, int64_t pos,
                              void* out_f16, int out_f16_stride) {
    if (!q4_qsa_hip_wmma_enabled() || !qsa_hip_packed_on() || qsa_hip_wmma_arch() != 1) return false;
    if (rows < 4 || ((rows + 3) >> 2) > 65535 || dim != kAttnHD || n_kv <= 0 || n_head != n_kv * kAttnG) return false;
    if (idx_block < 4 || idx_block > 32 || (idx_block & (idx_block - 1)) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(q) & 15u) != 0) return false;
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    if (!is_q8 && (!keys || !vals)) return false;

    int blk_shift = 2;
    for (int t = idx_block; t > 4; t >>= 1) ++blk_shift;

    const bool use_mask = (sel_mask != nullptr && mask_words > 0);
    if (use_mask) {
        if (pos < 0) return false;
        const int64_t live_blocks = ((pos + rows - 1) >> blk_shift) + 1;
        if (((live_blocks + 31) >> 5) > mask_words) return false;
    } else {
        if (!sel_ids || !sel_count || sel_cap <= 0) return false;
    }

    __half* dst_f16 = static_cast<__half*>(out_f16);
    int eff_f16_stride = 0;
    if (dst_f16 != nullptr) {
        eff_f16_stride = (out_f16_stride > 0) ? out_f16_stride : (n_head * dim);
        if (eff_f16_stride < n_head * dim || (eff_f16_stride & 7) != 0 ||
            (reinterpret_cast<uintptr_t>(dst_f16) & 15u) != 0) {
            return false;
        }
    } else if (!out) {
        return false;
    }

    const float scale_log2 = scale * 1.4426950408889634f;
    const dim3 grid((unsigned) n_kv, (unsigned) ((rows + 3) >> 2));
    const bool fg = (qg_gate != nullptr);
    auto launch = [&]<bool Q8, int M, bool FG>() {
        q4_attend_packed4_wmma_kernel<Q8, M, FG><<<grid, 256, 0, cs(stream)>>>(
            q, Q8 ? nullptr : keys, Q8 ? nullptr : vals, Q8 ? kq8 : Kvq8{}, Q8 ? vq8 : Kvq8{},
            M == 1 ? sel_ids : nullptr, M == 1 ? sel_cap : 0, M == 1 ? sel_count : nullptr,
            M == 2 ? sel_mask : nullptr, M == 2 ? mask_words : 0,
            idx_block, blk_shift, M == 2 ? pos : 0, FG ? qg_gate : nullptr,
            out, dst_f16, eff_f16_stride, n_kv, rows, scale_log2);
    };
    if (is_q8) {
        if (use_mask) {
            if (fg) launch.template operator()<true, 2, true>();
            else launch.template operator()<true, 2, false>();
        } else {
            if (fg) launch.template operator()<true, 1, true>();
            else launch.template operator()<true, 1, false>();
        }
    } else {
        if (use_mask) {
            if (fg) launch.template operator()<false, 2, true>();
            else launch.template operator()<false, 2, false>();
        } else {
            if (fg) launch.template operator()<false, 1, true>();
            else launch.template operator()<false, 1, false>();
        }
    }
    checked_launch("q4_qsa_attend_packed_hip");
    return true;
}

bool q4_dense_attend_hip(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                         int64_t pos, int rows, float* out, int dim, int n_head, int n_kv, float scale,
                         const float* qg_gate, void* stream,
                         void* out_f16, int out_f16_stride) {
    if (!q4_qsa_hip_wmma_enabled() || !qsa_hip_packed_on() || qsa_hip_wmma_arch() != 1) return false;
    if (pos < 0 || rows < 16 || ((rows + 3) >> 2) > 65535 || dim != kAttnHD || n_kv <= 0 || n_head != n_kv * kAttnG)
        return false;
    if ((reinterpret_cast<uintptr_t>(q) & 15u) != 0) return false;
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    if (!is_q8 && (!keys || !vals)) return false;

    __half* dst_f16 = static_cast<__half*>(out_f16);
    int eff_f16_stride = 0;
    if (dst_f16 != nullptr) {
        eff_f16_stride = (out_f16_stride > 0) ? out_f16_stride : (n_head * dim);
        if (eff_f16_stride < n_head * dim || (eff_f16_stride & 7) != 0 ||
            (reinterpret_cast<uintptr_t>(dst_f16) & 15u) != 0) {
            return false;
        }
    } else if (!out) {
        return false;
    }

    const float scale_log2 = scale * 1.4426950408889634f;
    const dim3 grid((unsigned) n_kv, (unsigned) ((rows + 3) >> 2));
    const bool fg = (qg_gate != nullptr);
    if (is_q8) {
        if (fg) q4_attend_packed4_wmma_kernel<true, 0, true><<<grid, 256, 0, cs(stream)>>>(
            q, nullptr, nullptr, kq8, vq8, nullptr, 0, nullptr, nullptr, 0, 4, 2,
            pos, qg_gate, out, dst_f16, eff_f16_stride, n_kv, rows, scale_log2);
        else q4_attend_packed4_wmma_kernel<true, 0, false><<<grid, 256, 0, cs(stream)>>>(
            q, nullptr, nullptr, kq8, vq8, nullptr, 0, nullptr, nullptr, 0, 4, 2,
            pos, nullptr, out, dst_f16, eff_f16_stride, n_kv, rows, scale_log2);
    } else {
        if (fg) q4_attend_packed4_wmma_kernel<false, 0, true><<<grid, 256, 0, cs(stream)>>>(
            q, keys, vals, Kvq8{}, Kvq8{}, nullptr, 0, nullptr, nullptr, 0, 4, 2,
            pos, qg_gate, out, dst_f16, eff_f16_stride, n_kv, rows, scale_log2);
        else q4_attend_packed4_wmma_kernel<false, 0, false><<<grid, 256, 0, cs(stream)>>>(
            q, keys, vals, Kvq8{}, Kvq8{}, nullptr, 0, nullptr, nullptr, 0, 4, 2,
            pos, nullptr, out, dst_f16, eff_f16_stride, n_kv, rows, scale_log2);
    }
    checked_launch("q4_dense_attend_hip");
    return true;
}

}  // namespace strata::poly

#endif
