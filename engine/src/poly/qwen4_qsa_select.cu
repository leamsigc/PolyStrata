// src/poly/qwen4_qsa_select.cu - Opt-in (STRATA_QSA_SELECT_V2=1/2) QSA Indexer TC Scoring (BF16 / 3xTF32),
// Register-Resident Decode Scoring, Partitioned 4096-Block Prompt Top-K, sm_90+ 8-CTA Cluster Decode Top-K,
// and sm_89 1024-Thread Per-Warp Histogram Register/Wide Decode Top-K.
//
// Adapted from Infernix / NInfer (Ian Ranson, Neroued, and contributors) and Basalt under the Apache-2.0 license.
#include "qwen4_kernels.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }

void checked_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// STRATA_QSA_SELECT_V2 (default ON = 1 on CUDA SM80+; set =0 to roll back):
//   0 = OFF
//   1 = ON: BF16 TC prompt scorer + register decode scorer + partitioned prompt top-k + cluster/reg decode top-k
//   2 = ON: 3xTF32 TC prompt scorer + register decode scorer + partitioned prompt top-k + cluster/reg decode top-k
//   3 = test-only: like 1, but disables sm_90+ cluster top-k so reg/wide decode top-k can be tested on sm_120
std::atomic<int> g_qsa_select_v2_override{-1};

int select_v2_mode() {
    const int ov = g_qsa_select_v2_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int env_mode = []() {
        const char* s = std::getenv("STRATA_QSA_SELECT_V2");
        if (!s || !s[0]) return 1;
        if (s[0] == '0') return 0;
        const int v = std::atoi(s);
        return v > 0 ? v : 1;
    }();
    return env_mode;
}

bool device_sm_info(int& dev_out, int& major_out, int& sms_out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    dev_out = dev;
    static std::atomic<int> sm_major[64];
    static std::atomic<int> sm_count[64];
    int maj = sm_major[dev].load(std::memory_order_relaxed);
    int sms = sm_count[dev].load(std::memory_order_relaxed);
    if (maj == 0 || sms == 0) {
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
            cudaGetLastError();
            sms = 64;
        }
        sm_major[dev].store(maj, std::memory_order_relaxed);
        sm_count[dev].store(sms, std::memory_order_relaxed);
    }
    major_out = maj;
    sms_out = sms;
    return true;
}

constexpr int IDX_DIM = 128;
constexpr int IDX_HEADS = 4;
constexpr int SCORE_WARPS = 8;

__device__ __forceinline__ float sel_neg_inf() { return -__int_as_float(0x7f800000); }

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ uint64_t block_key(float s, int b) {
    return ((uint64_t) order_key(s) << 32) | (uint32_t) (0xffffffffu - (uint32_t) b);
}

__device__ __forceinline__ int key_id(uint64_t k) { return (int) (0xffffffffu - (uint32_t) k); }

// ============================================================================
// 1. QSA Indexer Scorers: Register Decode (rows<=8), BF16 TC (mode=1), 3xTF32 TC (mode=2)
// ============================================================================

// Transposed 4-head butterfly sum: bit-for-bit identical pairing to stock q4_qsa_score_kernel.
__device__ __forceinline__ float heads_score(float a0, float a1, float a2, float a3, int lane) {
    const bool hi = (lane & 16) != 0, b = (lane & 8) != 0;
    const float r0 = __shfl_xor_sync(0xffffffffu, hi ? a0 : a2, 16);
    const float r1 = __shfl_xor_sync(0xffffffffu, hi ? a1 : a3, 16);
    const float e0 = (hi ? a2 : a0) + r0, e1 = (hi ? a3 : a1) + r1;
    const float r2 = __shfl_xor_sync(0xffffffffu, b ? e0 : e1, 8);
    float f = (b ? e1 : e0) + r2;
    f += __shfl_xor_sync(0xffffffffu, f, 4);
    f += __shfl_xor_sync(0xffffffffu, f, 2);
    f += __shfl_xor_sync(0xffffffffu, f, 1);
    const float r = f > 0.0f ? f : 0.0f;
    const float g1 = __shfl_sync(0xffffffffu, r, 8);
    const float g2 = __shfl_sync(0xffffffffu, r, 16);
    const float g3 = __shfl_sync(0xffffffffu, r, 24);
    return ((r + g1) + g2) + g3;
}

template <int NQ>
__global__ void __launch_bounds__(SCORE_WARPS * 32)
block_scores_rg_kernel(const float* idx_q, const float* idx_pool, float* score,
                       int score_stride, int max_blocks, int idx_block,
                       long long pos, const long long* at, int rows) {
    pdl_trigger();
    pdl_wait();
    const int q0 = (int) blockIdx.y * NQ;
    if (q0 >= rows) return;
    const int nq = min(NQ, rows - q0);
    const long long p_base = (at ? at[0] : pos) + q0;
    idx_q += (size_t) q0 * IDX_HEADS * IDX_DIM;
    score += (size_t) q0 * score_stride;

    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
    if (b >= max_blocks) return;

    long long nv[NQ];
    long long top_nv = 0;
    float4 qr[NQ][IDX_HEADS];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        const int qc = qi < nq ? qi : nq - 1;
        nv[qi] = (qi < nq) ? ((p_base + qi + 1) / idx_block) : 0LL;
        if (nv[qi] > top_nv) top_nv = nv[qi];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            qr[qi][h] = *reinterpret_cast<const float4*>(idx_q + (size_t) (qc * IDX_HEADS + h) * IDX_DIM + lane * 4);
        }
    }

    const int64_t lim = min((int64_t) max_blocks, (int64_t) top_nv);
    const float inv_sqrt_d = rsqrtf((float) IDX_DIM);
    const float NEG = sel_neg_inf();

    float4 kp = (b < lim) ? __ldg(reinterpret_cast<const float4*>(idx_pool + (size_t) b * IDX_DIM + lane * 4))
                          : make_float4(0.f, 0.f, 0.f, 0.f);
    for (; b < max_blocks; b += wstride) {
        const float4 cur = kp;
        if (b + wstride < lim) {
            kp = __ldg(reinterpret_cast<const float4*>(idx_pool + (size_t) (b + wstride) * IDX_DIM + lane * 4));
        }
        if (b >= lim) {
            if (lane == 0) {
#pragma unroll
                for (int qi = 0; qi < NQ; ++qi) {
                    if (qi < nq) score[(size_t) qi * score_stride + b] = NEG;
                }
            }
            continue;
        }
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            if (qi >= nq) break;
            if (b >= nv[qi]) {
                if (lane == 0) score[(size_t) qi * score_stride + b] = NEG;
                continue;
            }
            float dd[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = qr[qi][h];
                dd[h] = cur.x * q4.x + cur.y * q4.y + cur.z * q4.z + cur.w * q4.w;
            }
            const float s = heads_score(dd[0], dd[1], dd[2], dd[3], lane);
            if (lane == 0) score[(size_t) qi * score_stride + b] = s * inv_sqrt_d;
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t bf2_cvt(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ void mma_bf16_sel(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t tf32_hi(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void mma_tf32_sel(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

constexpr int BF_QT = 32;
constexpr int BF_NB = 64;
constexpr int BF_KS = IDX_DIM + 8;
constexpr int BF_SMEM = 2 * BF_NB * BF_KS * (int) sizeof(uint16_t);

__global__ void __launch_bounds__(256, 2)
block_scores_bf16_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                         float* __restrict__ score, int score_stride, int max_blocks,
                         int idx_block, long long pos, const long long* __restrict__ at, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint16_t ksm[];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int q0 = (int) blockIdx.y * BF_QT;
    if (q0 >= rows) return;
    const long long p0 = at ? at[0] : pos;
    const int q_end = min(q0 + BF_QT, rows);
    const long long hi_nv = (p0 + q_end) / idx_block;
    const int64_t hi = min((int64_t) max_blocks, (int64_t) hi_nv);
    const int64_t first = (int64_t) blockIdx.x * BF_NB;
    const int64_t stride = (int64_t) gridDim.x * BF_NB;
    const float inv_sqrt_d = rsqrtf((float) IDX_DIM);
    const float NEG = sel_neg_inf();

    uint32_t qa[IDX_DIM / 16][4];
    long long nbid[2];
    int qrow[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = warp * 16 + gid + half * 8;
        qrow[half] = q0 + (r >> 2);
        nbid[half] = qrow[half] < rows ? ((p0 + qrow[half] + 1) / idx_block) : 0LL;
        const float* qp = idx_q + (size_t) (qrow[half] < rows ? qrow[half] : 0) * IDX_HEADS * IDX_DIM +
                          (size_t) (r & 3) * IDX_DIM;
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k)
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                float2 v = make_float2(0.f, 0.f);
                if (qrow[half] < rows) v = *reinterpret_cast<const float2*>(qp + k * 16 + lid * 2 + col * 8);
                qa[k][half + 2 * col] = bf2_cvt(v.x, v.y);
            }
    }

    constexpr int PF = (BF_NB * IDX_DIM / 4) / 256;
    float4 pf[PF];
    auto load = [&](int64_t b0) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int e = i * 256 + t;
            const int row = e / (IDX_DIM / 4);
            const int c = (e % (IDX_DIM / 4)) * 4;
            pf[i] = (b0 + row < hi) ? __ldg(reinterpret_cast<const float4*>(idx_pool + (size_t) (b0 + row) * IDX_DIM + c))
                                    : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store = [&](int buf) {
        uint16_t* dst = ksm + buf * BF_NB * BF_KS;
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int e = i * 256 + t;
            const int row = e / (IDX_DIM / 4);
            const int c = (e % (IDX_DIM / 4)) * 4;
            *reinterpret_cast<uint2*>(dst + row * BF_KS + c) =
                make_uint2(bf2_cvt(pf[i].x, pf[i].y), bf2_cvt(pf[i].z, pf[i].w));
        }
    };

    if (first < hi) {
        load(first);
        store(0);
    }
    __syncthreads();

    int buf = 0;
    for (int64_t b0 = first; b0 < max_blocks; b0 += stride) {
        if (b0 >= hi) {
            // Fill masked tail [b0, min(b0 + BF_NB, max_blocks)) with -INF.
            const int nb_here = (int) min((int64_t) BF_NB, (int64_t) max_blocks - b0);
            const int q_cnt = q_end - q0;
            for (int e = t; e < q_cnt * nb_here; e += 256) {
                const int qr = e / nb_here;
                const int bc = e - qr * nb_here;
                score[(size_t) (q0 + qr) * score_stride + b0 + bc] = NEG;
            }
            continue;
        }
        const bool more = (b0 + stride < hi);
        if (more) load(b0 + stride);
        const uint16_t* keys = ksm + buf * BF_NB * BF_KS;
        float acc[BF_NB / 8][4];
#pragma unroll
        for (int n = 0; n < BF_NB / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k) {
#pragma unroll
            for (int n = 0; n < BF_NB / 8; ++n) {
                const uint16_t* kr = keys + (n * 8 + gid) * BF_KS + k * 16 + lid * 2;
                mma_bf16_sel(acc[n], qa[k], *reinterpret_cast<const uint32_t*>(kr),
                             *reinterpret_cast<const uint32_t*>(kr + 8));
            }
        }
#pragma unroll
        for (int n = 0; n < BF_NB / 8; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = fmaxf(acc[n][j], 0.f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int half = j >> 1;
                const int64_t b = b0 + n * 8 + lid * 2 + (j & 1);
                if ((gid & 3) == 0 && qrow[half] < rows && b < max_blocks) {
                    score[(size_t) qrow[half] * score_stride + b] = (b < nbid[half]) ? (v * inv_sqrt_d) : NEG;
                }
            }
        }
        if (more) store(1 - buf);
        __syncthreads();
        buf = 1 - buf;
    }
#endif
}

constexpr int TC_QT = 16;
constexpr int TC_NB = 32;
constexpr int TC_ITER = 4;
constexpr int TC_QS = IDX_HEADS * IDX_DIM + 4;
constexpr int TC_KS = IDX_DIM + 4;
constexpr int TC_SMEM = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);

__global__ void __launch_bounds__(128)
block_scores_tc_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                       float* __restrict__ score, int score_stride, int max_blocks,
                       int idx_block, long long pos, const long long* __restrict__ at, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) float sm[];
    float* sQ = sm;
    float* sK = sm + TC_QT * TC_QS;
    __shared__ long long s_nbid[TC_QT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int q0 = (int) blockIdx.y * TC_QT;
    if (q0 >= rows) return;
    const long long p0 = at ? at[0] : pos;
    const float inv_sqrt_d = rsqrtf((float) IDX_DIM);
    const float NEG = sel_neg_inf();

    for (int i = t; i < TC_QT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int r = i / (IDX_HEADS * IDX_DIM / 4), c = i % (IDX_HEADS * IDX_DIM / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < rows) v = reinterpret_cast<const float4*>(idx_q + (size_t) (q0 + r) * IDX_HEADS * IDX_DIM)[c];
        *reinterpret_cast<float4*>(sQ + r * TC_QS + c * 4) = v;
    }
    if (t < TC_QT) s_nbid[t] = (q0 + t < rows) ? ((p0 + q0 + t + 1) / idx_block) : 0LL;
    __syncthreads();

    long long hi_nbid = 0;
    for (int i = 0; i < TC_QT; ++i) {
        if (q0 + i >= rows) break;
        if (s_nbid[i] > hi_nbid) hi_nbid = s_nbid[i];
    }
    const int64_t hi = min((int64_t) max_blocks, (int64_t) hi_nbid);

    for (int it = 0; it < TC_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.x * TC_ITER + it) * TC_NB;
        if (b0 >= max_blocks) break;
        if (b0 >= hi) {
            const int nb_here = (int) min((int64_t) TC_NB, (int64_t) max_blocks - b0);
            const int q_cnt = min(TC_QT, rows - q0);
            for (int e = t; e < q_cnt * nb_here; e += 128) {
                const int qr = e / nb_here;
                const int bc = e - qr * nb_here;
                score[(size_t) (q0 + qr) * score_stride + b0 + bc] = NEG;
            }
            continue;
        }
        __syncthreads();
        for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
            const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < hi) v = reinterpret_cast<const float4*>(idx_pool + (size_t) (b0 + r) * IDX_DIM)[c];
            *reinterpret_cast<float4*>(sK + r * TC_KS + c * 4) = v;
        }
        __syncthreads();

        float acc[IDX_HEADS][4];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
        const float* kr = sK + (warp * 8 + gid) * TC_KS;
#pragma unroll 4
        for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
            const float kx0 = kr[k0 + tig], kx1 = kr[k0 + tig + 4];
            uint32_t bh[2], bl[2];
            bh[0] = tf32_hi(kx0);
            bh[1] = tf32_hi(kx1);
            bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
            bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float* qa = sQ + h * IDX_DIM + k0 + tig;
                const float x0 = qa[gid * TC_QS], x1 = qa[(gid + 8) * TC_QS];
                const float x2 = qa[gid * TC_QS + 4], x3 = qa[(gid + 8) * TC_QS + 4];
                uint32_t ah[4], al[4];
                ah[0] = tf32_hi(x0);
                ah[1] = tf32_hi(x1);
                ah[2] = tf32_hi(x2);
                ah[3] = tf32_hi(x3);
                al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                mma_tf32_sel(acc[h], al, bh);
                mma_tf32_sel(acc[h], ah, bl);
                mma_tf32_sel(acc[h], ah, bh);
            }
        }
        const int64_t bc = b0 + warp * 8 + 2 * tig;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int qr = gid + half * 8;
            const int qi = q0 + qr;
            if (qi >= rows) continue;
            const long long nb = s_nbid[qr];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int64_t b = bc + j;
                if (b >= max_blocks) continue;
                if (b >= nb) {
                    score[(size_t) qi * score_stride + b] = NEG;
                    continue;
                }
                float s_val = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][half * 2 + j];
                    s_val += d > 0.0f ? d : 0.0f;
                }
                score[(size_t) qi * score_stride + b] = s_val * inv_sqrt_d;
            }
        }
    }
#endif
}

// ============================================================================
// 2. Partitioned 4096-Block Prompt Top-K (CUB-free warp-shuffle scan, FAN=16)
// ============================================================================

constexpr int PT = 256;
constexpr int PART = 4096;
constexpr int PITEMS = PART / PT;   // 16
constexpr int KMAX = 512;
constexpr int FAN = 16;

// Warp-shuffle exclusive scan over 256 threads (8 warps); zero CUB dependency.
__device__ __forceinline__ int block_excl_scan_256(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    // Prevent nvcc 13.0 (sm_120) from CSE-hoisting (tid>>5)*4 as (tid>>3) from a lane==0 branch into lane==31.
    asm("" : "+r"(warp));
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w = (lane < 8) ? s_warp[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        if (lane < 8) s_warp[lane] = z - w;
        if (lane == 7) s_warp[8] = z;
    }
    __syncthreads();
    total = s_warp[8];
    const int res = s_warp[warp] + x - v;
    __syncthreads();
    return res;
}

struct PartStorage {
    union {
        int histogram[4][256];
        unsigned differences[16];
        uint64_t ties[512];
    } temp;
    uint64_t prefix, anchor, mask;
    int shift, remaining, selected_count;
    int scan[16];   // separate from temp union (avoids CUDA 13 sm_120 CSE of (tid>>5)*4 across lane==0 and lane==31)
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int Items, class Store>
__device__ void select_topk_exact(uint64_t (&keys)[Items], int count, int K, PartStorage& s, Store store) {
    constexpr int Bits = 8, Bins = 256, Copies = 4;
    const int tid = threadIdx.x;
    if (count <= K) {
        int kept = 0;
#pragma unroll
        for (int j = 0; j < Items; ++j) kept += (keys[j] != 0ull);
        int total;
        int rank = block_excl_scan_256(kept, s.scan, total);
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (keys[j]) store(rank++, keys[j]);
        return;
    }
    if (tid == 0) {
        uint64_t a = 0;
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (!a) a = keys[j];
        s.anchor = a;
    }
    __syncthreads();
    if (s.anchor == 0) {
        __syncthreads();
        uint64_t mine = 0;
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (!mine && keys[j]) mine = keys[j];
        if (mine) atomicMax(reinterpret_cast<unsigned long long*>(&s.anchor), (unsigned long long) mine);
        __syncthreads();
    }
    const uint64_t anchor = s.anchor;
    uint64_t difference = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j]) difference |= keys[j] ^ anchor;
    const unsigned low = __reduce_or_sync(0xffffffffu, (unsigned) difference);
    const unsigned high = __reduce_or_sync(0xffffffffu, (unsigned) (difference >> 32));
    __syncthreads();
    if ((tid & 31) == 0) {
        s.temp.differences[tid >> 5] = low;
        s.temp.differences[8 + (tid >> 5)] = high;
    }
    __syncthreads();
    if (tid < 32) {
        const unsigned lo = __reduce_or_sync(0xffffffffu, tid < 8 ? s.temp.differences[tid] : 0u);
        const unsigned hi = __reduce_or_sync(0xffffffffu, tid < 8 ? s.temp.differences[8 + tid] : 0u);
        if (tid == 0) {
            const int top_bit = hi ? (63 - __clz(hi)) : (lo ? (31 - __clz(lo)) : 0);
            s.shift = (top_bit / Bits) * Bits;
            s.mask = s.shift >= 64 - Bits ? 0ull : (~uint64_t(0) << (s.shift + Bits));
            s.prefix = anchor & s.mask;
            s.remaining = K;
            s.selected_count = -1;
        }
    }
    __syncthreads();
    for (int shift = s.shift; shift >= 0; shift -= Bits) {
        for (int i = tid; i < Copies * Bins; i += PT) (&s.temp.histogram[0][0])[i] = 0;
        __syncthreads();
        const uint64_t mask = s.mask, prefix = s.prefix;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const uint64_t key = keys[j];
            if (key && (key & mask) == prefix)
                atomicAdd(&s.temp.histogram[(tid >> 5) % Copies][(key >> shift) & (Bins - 1)], 1);
        }
        __syncthreads();
        int histogram = 0;
#pragma unroll
        for (int c = 0; c < Copies; ++c) histogram += s.temp.histogram[c][tid];
        __syncthreads();
        int total;
        const int below = block_excl_scan_256(histogram, s.scan, total);
        const int above = total - below - histogram;
        const int remaining = s.remaining;
        __syncthreads();
        if (above < remaining && above + histogram >= remaining) {
            s.prefix |= (uint64_t) tid << shift;
            s.mask |= (uint64_t) (Bins - 1) << shift;
            s.remaining = remaining - above;
            s.selected_count = histogram;
        }
        __syncthreads();
        if (s.selected_count == s.remaining) break;
    }
    const uint64_t threshold = s.prefix;
    int kept = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) kept += (keys[j] >= threshold && keys[j] != 0ull);
    int total;
    int rank = block_excl_scan_256(kept, s.scan, total);
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j] && keys[j] >= threshold) store(rank++, keys[j]);
}

template <int Items, class Store>
__device__ void select_topk_fast(uint64_t (&keys)[Items], int count, int K, PartStorage& s, Store store) {
    static_assert(Items <= 16);
    if (count <= K) {
        select_topk_exact(keys, count, K, s, store);
        return;
    }
    const int tid = threadIdx.x, lane = tid & 31;
    unsigned highest = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) highest = max(highest, (unsigned) (keys[j] >> 32));
    highest = __reduce_max_sync(0xffffffffu, highest);
    if (lane == 0) s.temp.differences[tid >> 5] = highest;
    __syncthreads();
    if (tid < 32) {
        highest = __reduce_max_sync(0xffffffffu, tid < 8 ? s.temp.differences[tid] : 0u);
        if (tid == 0) s.anchor = highest > (4u << 23) ? (uint64_t) (highest - (4u << 23)) : 0ull;
    }
    __syncthreads();
    const unsigned base = (unsigned) s.anchor;
    auto bin_for = [&](uint64_t key) -> unsigned {
        const unsigned sc = (unsigned) (key >> 32);
        return min(255u, (max(base, sc) - base) >> 17);
    };
    for (int i = tid; i < 4 * 256; i += PT) s.temp.histogram[i >> 8][i & 255] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j]) atomicAdd(&s.temp.histogram[(tid >> 5) & 3][bin_for(keys[j])], 1);
    __syncthreads();
    int n = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) n += s.temp.histogram[i][tid];
    __syncthreads();
    int total;
    const int below = block_excl_scan_256(n, s.scan, total);
    const int above = count - below - n;
    if (above < K && above + n >= K) {
        s.shift = tid;
        s.remaining = K - above;
        s.selected_count = n;
    }
    __syncthreads();
    const unsigned cutoff = (unsigned) s.shift;
    const int boundary = s.selected_count, keep = s.remaining;
    __syncthreads();
    if (boundary > 128 && keep != boundary) {
        select_topk_exact(keys, count, K, s, store);
        return;
    }
    unsigned in_m = 0, eq_m = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (!keys[j]) continue;
        const unsigned bin = bin_for(keys[j]);
        if (bin > cutoff || (keep == boundary && bin == cutoff)) in_m |= (1u << j);
        else if (bin == cutoff) eq_m |= (1u << j);
    }
    const int packed_rank = block_excl_scan_256((__popc(in_m) << 16) + __popc(eq_m), s.scan, total);
    uint64_t* ties = s.temp.ties;
    int i_pos = packed_rank >> 16;
    int t_pos = packed_rank & 65535;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (in_m & (1u << j)) store(i_pos++, keys[j]);
        if (eq_m & (1u << j)) ties[t_pos++] = keys[j];
    }
    if (keep == boundary) return;
    __syncthreads();
    if (tid < boundary) {
        const uint64_t key = ties[tid];
        int better = 0;
        for (int p = 0; p < boundary; ++p) better += (ties[p] > key);
        if (better < keep) store(K - keep + better, key);
    }
}

__device__ void emit_poly_cells(const uint64_t* sel, int nv, int top_blocks, int idx_block, int n_tail,
                                unsigned* bits, PartStorage& s, int32_t* out, int32_t* sel_count_ptr) {
    const int tid = threadIdx.x;
    const int words = (nv + 31) >> 5;
    for (int i = tid; i < words; i += PT) bits[i] = 0u;
    __syncthreads();
    for (int i = tid; i < top_blocks; i += PT) {
        const int b = key_id(sel[i]);
        atomicOr(&bits[b >> 5], 1u << (b & 31));
    }
    __syncthreads();
    const int per = (words + PT - 1) / PT;
    const int w0 = tid * per;
    const int w1 = min(words, w0 + per);
    int c = 0;
    for (int w = w0; w < w1; ++w) c += __popc(bits[w]);
    int total;
    int run = block_excl_scan_256(c, s.scan, total);
    for (int w = w0; w < w1; ++w) {
        unsigned m = bits[w];
        while (m) {
            const int bit = __ffs(m) - 1;
            m &= m - 1;
            const int b = (w << 5) + bit;
            const int base = run * idx_block;
            for (int k = 0; k < idx_block; ++k) out[base + k] = b * idx_block + k;
            ++run;
        }
    }
    const int head = top_blocks * idx_block;
    for (int k = tid; k < n_tail; k += PT) out[head + k] = nv * idx_block + k;
    if (tid == 0) *sel_count_ptr = head + n_tail;
}
#endif

struct PartSelection {
    PartStorage s;
    uint64_t sel[KMAX];
};

__global__ void __launch_bounds__(PT)
q4_topk_part_kernel(const float* __restrict__ score, int score_stride,
                    int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                    int top_blocks, int idx_block, long long pos, const long long* __restrict__ at,
                    int parts, uint64_t* __restrict__ cand) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ PartSelection m;
    __shared__ unsigned bits[PART / 32];
    const int qi = (int) (blockIdx.x / (unsigned) parts);
    const int part = (int) (blockIdx.x % (unsigned) parts);
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * sel_cap;
    const int tid = threadIdx.x;

    if (nv <= top_blocks) {
        if (part == 0) {
            if (tid == 0) sel_count[qi] = n_kv;
            for (int j = tid; j < n_kv; j += PT) out[j] = j;
        }
        return;
    }
    const int first = part * PART;
    if (first >= nv) return;
    const int count = min(PART, nv - first);
    const float* sc = score + (size_t) qi * score_stride + first;
    uint64_t keys[PITEMS];
#pragma unroll
    for (int j = 0; j < PITEMS; ++j) {
        const int i = j * PT + tid;
        keys[j] = (i < count) ? block_key(__ldg(sc + i), first + i) : 0ull;
    }
    if (nv <= PART) {
        select_topk_fast(keys, count, top_blocks, m.s, [&](int r, uint64_t k) { m.sel[r] = k; });
        __syncthreads();
        emit_poly_cells(m.sel, nv, top_blocks, idx_block, n_tail, bits, m.s, out, sel_count + qi);
    } else {
        uint64_t* dst = cand + ((size_t) qi * parts + part) * KMAX;
        select_topk_fast(keys, count, top_blocks, m.s, [&](int r, uint64_t k) { dst[r] = k; });
    }
#endif
}

template <int Items, bool Last>
__global__ void __launch_bounds__(PT)
q4_topk_part_merge_kernel(int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                          int top_blocks, int idx_block, long long pos, const long long* __restrict__ at,
                          int parts, int stride, int groups, uint64_t* __restrict__ cand) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ PartSelection m;
    const int qi = (int) (blockIdx.x / (unsigned) groups);
    const int group = (int) (blockIdx.x % (unsigned) groups);
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    if (nv <= top_blocks || nv <= PART) return;

    const int64_t span = (int64_t) stride * PART;
    const int qlists = (int) ((nv + span - 1) / span);
    const int lists = min(FAN, qlists - group * FAN);
    if (lists < (Last ? 1 : 2)) return;

    const int last_n = (group * FAN + lists == qlists)
                           ? (int) min((int64_t) top_blocks, (int64_t) nv - (int64_t) (qlists - 1) * span)
                           : top_blocks;
    const int count = (lists - 1) * top_blocks + last_n;
    uint64_t* src = cand + ((size_t) qi * parts + (size_t) group * FAN * stride) * KMAX;
    const int tid = threadIdx.x;
    uint64_t keys[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = j * PT + tid;
        const int p_i = i / top_blocks;
        const int r_i = i - p_i * top_blocks;
        keys[j] = (i < count) ? src[(size_t) p_i * stride * KMAX + r_i] : 0ull;
    }
    if constexpr (Last) {
        select_topk_exact(keys, count, top_blocks, m.s, [&](int r, uint64_t k) { m.sel[r] = k; });
        __syncthreads();
        emit_poly_cells(m.sel, nv, top_blocks, idx_block, n_tail,
                        reinterpret_cast<unsigned*>(cand + (size_t) qi * parts * KMAX), m.s,
                        sel_ids + (size_t) qi * sel_cap, sel_count + qi);
    } else {
        select_topk_exact(keys, count, top_blocks, m.s, [&](int r, uint64_t k) { src[r] = k; });
    }
#endif
}

constexpr int kItemsFew = (7 * KMAX + PT - 1) / PT;
constexpr int kItemsFan = (FAN * KMAX + PT - 1) / PT;

// ============================================================================
// 3. sm_89 1024-Thread Per-Warp Histogram Register & Wide Decode Top-K
// ============================================================================

constexpr int TK_T = 1024;
constexpr int TK_PER = 33;

__device__ __forceinline__ int block_excl_scan_1024(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w = s_warp[lane];
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;
        if (lane == 31) s_warp[32] = z;
    }
    __syncthreads();
    total = s_warp[32];
    const int r = s_warp[warp] + x - v;
    __syncthreads();
    return r;
}

__device__ __forceinline__ void choose_topk_digit(const int* bins, int target, int above,
                                                  int& digit, int& above_digit) {
    const int lane = threadIdx.x & 31;
    int h[8], loc = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        h[i] = bins[lane * 8 + i];
        loc += h[i];
    }
    int sfx = loc;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_down_sync(0xffffffffu, sfx, o);
        if (lane + o < 32) sfx += y;
    }
    int cum = above + sfx - loc;
    int d = -1, ca = 0;
#pragma unroll
    for (int i = 7; i >= 0; --i) {
        if (d < 0 && cum + h[i] >= target) {
            d = lane * 8 + i;
            ca = cum;
        }
        cum += h[i];
    }
    const unsigned hit = __ballot_sync(0xffffffffu, d >= 0);
    if (hit) {
        const int src = 31 - __clz(hit);
        d = __shfl_sync(0xffffffffu, d, src);
        ca = __shfl_sync(0xffffffffu, ca, src);
    } else {
        d = 0;
        ca = above + sfx - h[0];
    }
    if (lane == 0) {
        digit = d;
        above_digit = ca;
    }
}

template <int PER>
__global__ void __launch_bounds__(TK_T)
block_topk_reg_kernel(const float* score, int score_stride,
                      int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                      int top_blocks, int idx_block, long long pos, const long long* at) {
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_warp[33];
    __shared__ int s_digit, s_above;
    pdl_trigger();
    pdl_wait();

    const int qi = blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * sel_cap;

    if (nv <= top_blocks) {
        if (t == 0) sel_count[qi] = n_kv;
        for (int j = t; j < n_kv; j += TK_T) out[j] = j;
        return;
    }

    const float* sc = score + (size_t) qi * score_stride;
    const int per = (nv + TK_T - 1) / TK_T;
    const int b0 = t * per;
    const int b1 = min(b0 + per, nv);
    uint32_t key[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) key[j] = (b0 + j < b1) ? order_key(sc[b0 + j]) : 0u;

    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            if (b0 + j >= b1) break;
            if ((key[j] & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(key[j] >> shift) & 255u], 1);
        }
        __syncthreads();
        if (t < 256) {
            int s = 0;
#pragma unroll
            for (int w2 = 0; w2 < TK_T / 32; ++w2) s += hist[w2][t];
            hist[0][t] = s;
        }
        __syncthreads();
        if (warp == 0) choose_topk_digit(hist[0], top_blocks, above, s_digit, s_above);
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (b0 + j >= b1) break;
        if (key[j] > thr) ++gt;
        else if (key[j] == thr) ++eq;
    }
    int tot;
    const int eq_before = block_excl_scan_1024(eq, s_warp, tot);
    int my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + my_eq;
    int wblk = block_excl_scan_1024(sel, s_warp, tot);
    int eq_left = my_eq;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int b = b0 + j;
        if (b >= b1) break;
        bool take = false;
        if (key[j] > thr) take = true;
        else if (key[j] == thr && eq_left > 0) {
            take = true;
            --eq_left;
        }
        if (take) {
            const int base = wblk * idx_block;
            for (int c = 0; c < idx_block; ++c) out[base + c] = b * idx_block + c;
            ++wblk;
        }
    }
    const int head = top_blocks * idx_block;
    for (int c = t; c < n_tail; c += TK_T) out[head + c] = nv * idx_block + c;
    if (t == 0) sel_count[qi] = head + n_tail;
}

__global__ void __launch_bounds__(TK_T)
block_topk_wide_kernel(const float* score, int score_stride,
                       int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                       int top_blocks, int idx_block, long long pos, const long long* at) {
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_gt[TK_T / 32], s_eq[TK_T / 32];
    __shared__ int s_digit, s_above;
    pdl_trigger();
    pdl_wait();

    const int qi = blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * sel_cap;

    if (nv <= top_blocks) {
        if (t == 0) sel_count[qi] = n_kv;
        for (int j = t; j < n_kv; j += TK_T) out[j] = j;
        return;
    }

    const float* sc = score + (size_t) qi * score_stride;
    const int per = (nv + TK_T - 1) / TK_T;
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int b = t; b < nv; b += TK_T) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (t < 256) {
            int sum = 0;
#pragma unroll
            for (int w2 = 0; w2 < TK_T / 32; ++w2) sum += hist[w2][t];
            hist[0][t] = sum;
        }
        __syncthreads();
        if (warp == 0) choose_topk_digit(hist[0], top_blocks, above, s_digit, s_above);
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    const int w0 = warp * 32 * per;
    const int w_end = min(nv, w0 + 32 * per);
    int gt = 0, eq = 0;
    for (int b = w0 + lane; b < w_end; b += 32) {
        const uint32_t k = order_key(sc[b]);
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) {
        s_gt[warp] = gt;
        s_eq[warp] = eq;
    }
    __syncthreads();
    if (t == 0) {
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < TK_T / 32; ++w2) {
            const int g2 = s_gt[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_gt[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_gt[warp], run_eq = s_eq[warp];
    for (int r0 = w0; r0 < w_end; r0 += 32) {
        const int b = r0 + lane;
        const bool ok = b < w_end;
        const uint32_t k = ok ? order_key(sc[b]) : 0u;
        const int my_gt = (ok && k > thr) ? 1 : 0;
        const int my_eq = (ok && k == thr) ? 1 : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;
        int pe = my_eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = (left > 0 && my_eq) ? 1 : 0;
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        if (my_sel) {
            const int base = (run_sel + ps - 1) * idx_block;
            for (int c = 0; c < idx_block; ++c) out[base + c] = b * idx_block + c;
        }
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
    const int head = top_blocks * idx_block;
    for (int c = t; c < n_tail; c += TK_T) out[head + c] = nv * idx_block + c;
    if (t == 0) sel_count[qi] = head + n_tail;
}

// ============================================================================
// 4. sm_90+ 8-CTA Thread-Block Cluster Decode Top-K (DSM reduce-scatter)
// ============================================================================

constexpr int CL_N = 8;
constexpr int CL_T = 1024;
constexpr int CL_MAXQ = 16;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define POLY_SEL_CLUSTER 1
#else
#define POLY_SEL_CLUSTER 0
#endif

#if POLY_SEL_CLUSTER
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ unsigned cl_rank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}
__device__ __forceinline__ uint32_t cl_smem_u32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cl_mbar_init(uint32_t a, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void cl_mbar_expect(uint32_t a, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cl_mbar_wait(uint32_t a) {
    asm volatile("{\n .reg .pred P1;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n @P1 bra DONE;\n bra LAB_WAIT;\n DONE:\n}\n"
                 ::"r"(a)
                 : "memory");
}
__device__ __forceinline__ uint32_t cl_map32(uint32_t a, unsigned rank) {
    uint32_t o;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(o) : "r"(a), "r"(rank));
    return o;
}
__device__ __forceinline__ void cl_st_async4(uint32_t dst, int4 v, uint32_t dst_bar) {
    asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
                 ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(dst_bar)
                 : "memory");
}
__device__ __forceinline__ void cl_st_async1(uint32_t dst, int v, uint32_t dst_bar) {
    asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
                 ::"r"(dst), "r"(v), "r"(dst_bar)
                 : "memory");
}
__device__ __forceinline__ void cl_st_async2(uint32_t dst, unsigned long long v, uint32_t dst_bar) {
    asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
                 ::"r"(dst), "r"((uint32_t) v), "r"((uint32_t) (v >> 32)), "r"(dst_bar)
                 : "memory");
}
__device__ __forceinline__ unsigned long long cl_excl_scan64(unsigned long long v, unsigned long long* s_warp,
                                                             unsigned long long& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned long long x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const unsigned long long w = s_warp[lane];
        unsigned long long z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned long long y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;
        if (lane == 31) s_warp[32] = z;
    }
    __syncthreads();
    total = s_warp[32];
    const unsigned long long r = s_warp[warp] + x - v;
    __syncthreads();
    return r;
}
#endif

__global__ void __launch_bounds__(CL_T)
block_topk_cluster_kernel(const float* score, int score_stride,
                          int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                          int top_blocks, int idx_block, long long pos, const long long* at) {
#if POLY_SEL_CLUSTER
    struct alignas(16) ClSmem {
        int4 hin[4][CL_N][4];
        unsigned long long mbar[13];
        unsigned long long cnt[CL_N];
        unsigned long long s_warp[33];
        unsigned long long sdig[4];
        int hloc[2][256];
        int stot[4][CL_N];
        uint32_t s_prefix;
        int s_above;
    };
    __shared__ ClSmem sm;

    const unsigned rank = cl_rank();
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (t == 0) {
        for (int i = 0; i < 13; ++i) cl_mbar_init(cl_smem_u32(&sm.mbar[i]), 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        for (int i = 0; i < 4; ++i) {
            cl_mbar_expect(cl_smem_u32(&sm.mbar[3 * i]), CL_N * 64);
            cl_mbar_expect(cl_smem_u32(&sm.mbar[3 * i + 1]), CL_N * 4);
            cl_mbar_expect(cl_smem_u32(&sm.mbar[3 * i + 2]), 8);
        }
        cl_mbar_expect(cl_smem_u32(&sm.mbar[12]), CL_N * 8);
    }
    cl_arrive();
    pdl_trigger();
    pdl_wait();

    const int qi = blockIdx.y;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * sel_cap;

    if (nv <= top_blocks) {
        if (rank == 0 && t == 0) sel_count[qi] = n_kv;
        for (int j = (int) rank * CL_T + t; j < n_kv; j += CL_N * CL_T) out[j] = j;
        cl_wait();
        return;
    }

    const int per = (nv + CL_N - 1) / CL_N;
    const int lo = min((int) rank * per, nv);
    const int hi = min(lo + per, nv);
    const int n = hi - lo;
    const float* sc = score + (size_t) qi * score_stride;

    for (int i = t; i < 2 * 256; i += CL_T) (&sm.hloc[0][0])[i] = 0;
    __syncthreads();

    uint32_t prefix = 0;
    int above = 0;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const uint32_t hmask = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
        int* hl = sm.hloc[pass & 1];
        float nx = (t < n) ? sc[lo + t] : 0.0f;
        for (int i0 = 0; i0 < n; i0 += CL_T) {
            const int i = i0 + t;
            const float cur = nx;
            if (i + CL_T < n) nx = sc[lo + i + CL_T];
            int bin = -1;
            if (i < n) {
                const uint32_t k = order_key(cur);
                if ((k & hmask) == prefix) bin = (int) ((k >> shift) & 255u);
            }
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&hl[bin], __popc(same));
        }
        __syncthreads();
        if (pass == 0) cl_wait();
        for (int i = t; i < 256; i += CL_T) sm.hloc[(pass + 1) & 1][i] = 0;

        if (warp == 0) {
            {
                const int dst = lane >> 2, c = lane & 3;
                const int* h = hl + dst * 32 + c * 8;
                int4 v;
                v.x = (int) ((uint32_t) h[0] | ((uint32_t) h[1] << 16));
                v.y = (int) ((uint32_t) h[2] | ((uint32_t) h[3] << 16));
                v.z = (int) ((uint32_t) h[4] | ((uint32_t) h[5] << 16));
                v.w = (int) ((uint32_t) h[6] | ((uint32_t) h[7] << 16));
                cl_st_async4(cl_map32(cl_smem_u32(&sm.hin[pass][rank][c]), (unsigned) dst),
                             v, cl_map32(cl_smem_u32(&sm.mbar[3 * pass]), (unsigned) dst));
            }
            cl_mbar_wait(cl_smem_u32(&sm.mbar[3 * pass]));

            int tj = 0;
#pragma unroll
            for (int r = 0; r < CL_N; ++r) {
                const uint32_t* hu = reinterpret_cast<const uint32_t*>(&sm.hin[pass][r][0]);
                tj += (int) ((hu[lane >> 1] >> ((lane & 1) * 16)) & 0xffffu);
            }
            int stotal = tj;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) stotal += __shfl_xor_sync(0xffffffffu, stotal, o);
            if (lane < CL_N) {
                cl_st_async1(cl_map32(cl_smem_u32(&sm.stot[pass][rank]), (unsigned) lane), stotal,
                             cl_map32(cl_smem_u32(&sm.mbar[3 * pass + 1]), (unsigned) lane));
            }
            cl_mbar_wait(cl_smem_u32(&sm.mbar[3 * pass + 1]));

            const int need = top_blocks - above;
            const int sv = (lane < CL_N) ? sm.stot[pass][CL_N - 1 - lane] : 0;
            int incl = sv;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += y;
            }
            const int excl = incl - sv;
            const unsigned hit = __ballot_sync(0xffffffffu, lane < CL_N && excl < need && incl >= need);
            const int who = hit ? __ffs(hit) - 1 : CL_N - 1;
            const int owner = CL_N - 1 - who;
            const int excl_s = __shfl_sync(0xffffffffu, excl, who);
            if ((int) rank == owner) {
                const int needc = need - excl_s;
                int x = tj;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_down_sync(0xffffffffu, x, o);
                    if (lane + o < 32) x += y;
                }
                const int ex = x - tj;
                const unsigned h2 = __ballot_sync(0xffffffffu, ex < needc && x >= needc);
                const int w2 = h2 ? __ffs(h2) - 1 : 0;
                const int dig = 32 * owner + w2;
                const int add = excl_s + __shfl_sync(0xffffffffu, ex, w2);
                if (lane < CL_N) {
                    cl_st_async2(cl_map32(cl_smem_u32(&sm.sdig[pass]), (unsigned) lane),
                                 (unsigned long long) (uint32_t) dig | ((unsigned long long) (uint32_t) add << 32),
                                 cl_map32(cl_smem_u32(&sm.mbar[3 * pass + 2]), (unsigned) lane));
                }
            }
            cl_mbar_wait(cl_smem_u32(&sm.mbar[3 * pass + 2]));
            if (lane == 0) {
                const unsigned long long dv = sm.sdig[pass];
                sm.s_prefix = prefix | ((uint32_t) (dv & 0xffffffffu) << shift);
                sm.s_above = above + (int) (dv >> 32);
            }
        }
        __syncthreads();
        prefix = sm.s_prefix;
        above = sm.s_above;
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    const int seg = (n + CL_T - 1) / CL_T;
    const int s0 = min(t * seg, n);
    const int s1 = min(s0 + seg, n);
    uint32_t gt = 0, eq = 0;
    unsigned long long m_gt = 0, m_eq = 0;
    for (int i = s0; i < s1; ++i) {
        const uint32_t k = order_key(sc[lo + i]);
        if (k > thr) {
            ++gt;
            m_gt |= 1ull << (i - s0);
        } else if (k == thr) {
            ++eq;
            m_eq |= 1ull << (i - s0);
        }
    }
    unsigned long long cta;
    const unsigned long long before =
        cl_excl_scan64((unsigned long long) gt | ((unsigned long long) eq << 32), sm.s_warp, cta);
    if (t < CL_N) {
        cl_st_async2(cl_map32(cl_smem_u32(&sm.cnt[rank]), (unsigned) t), cta,
                     cl_map32(cl_smem_u32(&sm.mbar[12]), (unsigned) t));
    }
    if (t == 0) cl_mbar_wait(cl_smem_u32(&sm.mbar[12]));
    __syncthreads();

    int gt_off = 0, eq_off = 0;
    for (unsigned r = 0; r < rank; ++r) {
        gt_off += (int) (sm.cnt[r] & 0xffffffffu);
        eq_off += (int) (sm.cnt[r] >> 32);
    }
    const int eq_before = eq_off + (int) (before >> 32);
    int wblk = gt_off + (int) (before & 0xffffffffu) + (eq_before < eq_budget ? eq_before : eq_budget);
    int eq_left = eq_budget - eq_before;
    if (eq_left < 0) eq_left = 0;

    for (unsigned long long m = m_gt | m_eq; m != 0; m &= m - 1) {
        const int j = __ffsll((long long) m) - 1;
        const int b = lo + s0 + j;
        bool take = false;
        if ((m_gt >> j) & 1ull) take = true;
        else if (eq_left > 0) {
            take = true;
            --eq_left;
        }
        if (take) {
            const int base = wblk * idx_block;
            for (int c = 0; c < idx_block; ++c) out[base + c] = b * idx_block + c;
            ++wblk;
        }
    }
    if (rank == 0) {
        const int head = top_blocks * idx_block;
        for (int c = t; c < n_tail; c += CL_T) out[head + c] = nv * idx_block + c;
        if (t == 0) sel_count[qi] = head + n_tail;
    }
    cl_arrive();
    cl_wait();
#else
    (void) score;
    (void) score_stride;
    (void) sel_ids;
    (void) sel_cap;
    (void) sel_count;
    (void) top_blocks;
    (void) idx_block;
    (void) pos;
    (void) at;
    __trap();
#endif
}

// Lazy per-device candidate scratch for partitioned prompt top-k when parts > 1 (> 16,384 tokens).
struct PartScratch {
    std::mutex mu;
    uint64_t* ptr = nullptr;
    size_t bytes = 0;
};
PartScratch g_part_scratch[64];

uint64_t* ensure_part_scratch(int dev, size_t want_bytes, size_t& got_bytes) {
    constexpr size_t kMaxCap = 16ull * 1024 * 1024;   // cap at 16 MB (sub-batch rows above that)
    const size_t target = std::min(want_bytes, kMaxCap);
    PartScratch& ps = g_part_scratch[dev];
    std::lock_guard<std::mutex> lk(ps.mu);
    if (ps.bytes < target) {
        void* next = nullptr;
        if (cudaMalloc(&next, target) != cudaSuccess) {
            cudaGetLastError();
            got_bytes = ps.bytes;
            return ps.ptr;
        }
        if (ps.ptr) cudaFree(ps.ptr);
        ps.ptr = static_cast<uint64_t*>(next);
        ps.bytes = target;
    }
    got_bytes = ps.bytes;
    return ps.ptr;
}

bool launch_cluster_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                         int top_blocks, int idx_block, int64_t pos, int rows, const long long* at,
                         int dev, int major, cudaStream_t st) {
    if (rows <= 0 || rows > CL_MAXQ || major < 9) return false;
    const int64_t bound_blocks = at ? (int64_t) score_stride : ((pos + rows) / idx_block);
    if (bound_blocks <= 0) return false;
    const int64_t per_cta = (bound_blocks + CL_N - 1) / CL_N;
    if (per_cta > 0xffff) return false;   // 16-bit histogram count & 64-bit per-thread mask bound

    static std::atomic<int> ok[64];
    int okv = ok[dev].load(std::memory_order_acquire);
    if (okv == 0) {
        cudaFuncAttributes fa{};
        bool good = cudaFuncGetAttributes(&fa, block_topk_cluster_kernel) == cudaSuccess &&
                    fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
        if (good) {
            cudaLaunchConfig_t probe{};
            cudaLaunchAttribute pattr[1];
            pattr[0].id = cudaLaunchAttributeClusterDimension;
            pattr[0].val.clusterDim.x = CL_N;
            pattr[0].val.clusterDim.y = 1;
            pattr[0].val.clusterDim.z = 1;
            probe.gridDim = dim3(CL_N, 1, 1);
            probe.blockDim = dim3(CL_T, 1, 1);
            probe.attrs = pattr;
            probe.numAttrs = 1;
            int max_clusters = 0;
            good = cudaOccupancyMaxActiveClusters(&max_clusters, block_topk_cluster_kernel, &probe) == cudaSuccess &&
                   max_clusters > 0;
        }
        cudaGetLastError();
        okv = good ? 1 : 2;
        ok[dev].store(okv, std::memory_order_release);
    }
    if (okv != 1) return false;

    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute lattr[2];
    lattr[0].id = cudaLaunchAttributeClusterDimension;
    lattr[0].val.clusterDim.x = CL_N;
    lattr[0].val.clusterDim.y = 1;
    lattr[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(CL_N, (unsigned) rows, 1);
    cfg.blockDim = dim3(CL_T, 1, 1);
    cfg.stream = st;
    cfg.attrs = lattr;
    cfg.numAttrs = 1;
    if (strata::kernels::pdl_scope() && strata::kernels::pdl_launch_ok((const void*) block_topk_cluster_kernel, st)) {
        lattr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        lattr[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs = 2;
    }
    const cudaError_t e = cudaLaunchKernelEx(&cfg, block_topk_cluster_kernel, score, score_stride, sel_ids, sel_cap,
                                             sel_count, top_blocks, idx_block, (long long) pos, at);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

}  // namespace

bool q4_qsa_select_v2_enabled() { return select_v2_mode() > 0; }

void q4_qsa_select_v2_override(int mode) { g_qsa_select_v2_override.store(mode, std::memory_order_relaxed); }

bool q4_qsa_score_v2(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                     int max_blocks, int idx_heads, int idx_dim, int idx_block,
                     int64_t pos, int rows, void* stream, const long long* at) {
    const int mode = select_v2_mode();
    if (mode <= 0 || rows <= 0 || max_blocks <= 0) return false;
    if (idx_dim != IDX_DIM || idx_heads != IDX_HEADS || idx_block <= 0) return false;
    if (((reinterpret_cast<uintptr_t>(idx_q) | reinterpret_cast<uintptr_t>(idx_pool)) & 15u) != 0) return false;

    int dev = 0, major = 0, sms = 0;
    if (!device_sm_info(dev, major, sms)) return false;
    const cudaStream_t st = cs(stream);

    // Decode & small batches (rows <= 16, covering single-token AR, B<=8 DFlash2, and M<=15 RO burst verify):
    // register-resident FP32 scorer, bit-exact with stock q4_qsa_score_kernel, 0 dynamic SMEM, CUDA Graph capturable.
    if (rows <= 16) {
        const int gx = std::max(1, std::min(2 * sms, (max_blocks + SCORE_WARPS - 1) / SCORE_WARPS));
        if (rows <= 2) {
            launch_pdl(block_scores_rg_kernel<2>, dim3((unsigned) gx, 1u), dim3(SCORE_WARPS * 32), 0, st,
                       idx_q, idx_pool, score, score_stride, max_blocks, idx_block, (long long) pos, at, rows);
        } else if (rows <= 4) {
            launch_pdl(block_scores_rg_kernel<4>, dim3((unsigned) gx, 1u), dim3(SCORE_WARPS * 32), 0, st,
                       idx_q, idx_pool, score, score_stride, max_blocks, idx_block, (long long) pos, at, rows);
        } else {
            const unsigned y_rows = (unsigned) ((rows + 3) / 4);
            const unsigned gx_sub = std::max(1u, (unsigned) gx / y_rows);
            launch_pdl(block_scores_rg_kernel<4>, dim3(gx_sub, y_rows), dim3(SCORE_WARPS * 32), 0, st,
                       idx_q, idx_pool, score, score_stride, max_blocks, idx_block, (long long) pos, at, rows);
        }
        checked_launch("q4_qsa_score_v2_rg");
        return true;
    }

    if (major < 8) return false;

    if (mode == 2) {
        // 3xTF32 Tensor Core prompt scorer (near-FP32 exactness).
        static std::atomic<int> tc_ok[64];
        int s = tc_ok[dev].load(std::memory_order_acquire);
        if (s == 0) {
            const bool good = cudaFuncSetAttribute(block_scores_tc_kernel,
                                                   cudaFuncAttributeMaxDynamicSharedMemorySize, TC_SMEM) == cudaSuccess;
            cudaGetLastError();
            s = good ? 1 : -1;
            tc_ok[dev].store(s, std::memory_order_release);
        }
        if (s < 0) return false;
        const int per = TC_NB * TC_ITER;
        const dim3 grid((unsigned) ((max_blocks + per - 1) / per), (unsigned) ((rows + TC_QT - 1) / TC_QT));
        block_scores_tc_kernel<<<grid, 128, TC_SMEM, st>>>(idx_q, idx_pool, score, score_stride, max_blocks,
                                                           idx_block, (long long) pos, at, rows);
        checked_launch("q4_qsa_score_v2_tc");
        return true;
    }

    // Mode 1 / 3: BF16 Tensor Core prompt scorer (NInfer-style).
    const int tiles = (rows + BF_QT - 1) / BF_QT;
    const int stages = (max_blocks + BF_NB - 1) / BF_NB;
    int stripes = (4 * sms + tiles - 1) / tiles;
    if (stripes > std::max(1, stages / 8)) stripes = std::max(1, stages / 8);
    if (stripes < 1) stripes = 1;
    block_scores_bf16_kernel<<<dim3((unsigned) stripes, (unsigned) tiles), 256, BF_SMEM, st>>>(
        idx_q, idx_pool, score, score_stride, max_blocks, idx_block, (long long) pos, at, rows);
    checked_launch("q4_qsa_score_v2_bf16");
    return true;
}

bool q4_qsa_topk_v2(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                    int top_blocks, int idx_block, int64_t pos, int rows, void* stream, const long long* at) {
    const int mode = select_v2_mode();
    if (mode <= 0 || rows <= 0 || top_blocks <= 0 || idx_block <= 0) return false;

    int dev = 0, major = 0, sms = 0;
    if (!device_sm_info(dev, major, sms)) return false;
    const cudaStream_t st = cs(stream);

    // Prompt batches (rows > 16, eager, SM80+, top_blocks <= KMAX): partitioned 4096-block radix select.
    if (rows > 16 && at == nullptr && major >= 8 && top_blocks <= KMAX) {
        const int64_t nv_max = (pos + rows) / idx_block;
        const int parts = (int) std::max<int64_t>(1, (nv_max + PART - 1) / PART);
        uint64_t* cand = nullptr;
        int sub = rows;
        if (parts > 1) {
            const size_t per_q = (size_t) parts * KMAX * sizeof(uint64_t);
            size_t got = 0;
            cand = ensure_part_scratch(dev, (size_t) rows * per_q, got);
            if (!cand || got < per_q) return false;
            sub = (int) std::min<size_t>((size_t) rows, got / per_q);
            sub = std::max(1, std::min(sub, 0x7fffffff / parts));
        }
        for (int q0 = 0; q0 < rows; q0 += sub) {
            const int n = std::min(sub, rows - q0);
            const float* sc0 = score + (size_t) q0 * score_stride;
            int32_t* ids0 = sel_ids + (size_t) q0 * sel_cap;
            int32_t* cnt0 = sel_count + q0;
            q4_topk_part_kernel<<<(unsigned) (n * parts), PT, 0, st>>>(
                sc0, score_stride, ids0, sel_cap, cnt0, top_blocks, idx_block, (long long) (pos + q0), nullptr,
                parts, cand);
            if (parts == 1) continue;
            int stride = 1;
            for (; parts > stride * FAN; stride *= FAN) {
                const int groups = (parts + stride * FAN - 1) / (stride * FAN);
                q4_topk_part_merge_kernel<kItemsFan, false><<<(unsigned) (n * groups), PT, 0, st>>>(
                    nullptr, sel_cap, nullptr, top_blocks, idx_block, (long long) (pos + q0), nullptr,
                    parts, stride, groups, cand);
            }
            if ((parts + stride - 1) / stride <= 7) {
                q4_topk_part_merge_kernel<kItemsFew, true><<<(unsigned) n, PT, 0, st>>>(
                    ids0, sel_cap, cnt0, top_blocks, idx_block, (long long) (pos + q0), nullptr,
                    parts, stride, 1, cand);
            } else {
                q4_topk_part_merge_kernel<kItemsFan, true><<<(unsigned) n, PT, 0, st>>>(
                    ids0, sel_cap, cnt0, top_blocks, idx_block, (long long) (pos + q0), nullptr,
                    parts, stride, 1, cand);
            }
        }
        checked_launch("q4_qsa_topk_v2_part");
        return true;
    }

    // Decode / small batch (rows <= CL_MAXQ): try sm_90+ 8-CTA cluster kernel unless mode == 3 forces reg/wide.
    if (rows <= CL_MAXQ && mode != 3 &&
        launch_cluster_topk(score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, pos, rows, at,
                            dev, major, st)) {
        return true;
    }

    // sm_89 / fallback: 1024-thread per-warp histogram register (<= 33,792 blocks) or wide kernel.
    const int64_t bound_blocks = at ? (int64_t) score_stride : ((pos + rows) / idx_block);
    if (bound_blocks <= (int64_t) TK_T * TK_PER) {
        launch_pdl(block_topk_reg_kernel<TK_PER>, dim3((unsigned) rows), dim3(TK_T), 0, st,
                   score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, (long long) pos, at);
    } else {
        launch_pdl(block_topk_wide_kernel, dim3((unsigned) rows), dim3(TK_T), 0, st,
                   score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, (long long) pos, at);
    }
    checked_launch("q4_qsa_topk_v2_dec");
    return true;
}

}  // namespace strata::poly
