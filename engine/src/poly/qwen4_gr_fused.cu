// src/poly/qwen4_gr_fused.cu - Opt-in fused Hyper-Connections (HC/GR) kernels for Qwen4.
//
// Gated by STRATA_POLY_GR_FUSED=1 (default OFF).
// Pure CUDA/HIP C++ (no CUDA-only inline PTX), zero register spills, PDL-compatible,
// and CUDA-graph capturable.
//
// Architecture (2 launches total per HC/GR read, eliminating standalone q4_gr_norm_kernel):
//   1. q4_gr_fused_down_kernel: grid = (ceil(n_out / 4), hc) -> 65 * 4 = 260 balanced blocks,
//      block = 256 (8 warps = 2 warps per output row, 4 rows/block):
//        - Loads stream c of R (8 floats/thread for n_embd=2048, applying deferred bo_prev *
//          2*sigmoid(prev_inj/hc) on the fly without mutating R), computes exact per-stream
//          RMS scale rs[t,c], multiplies by w_norm, and quantizes directly into SMEM Q8_1
//          (2.3 KB/tok) for Q8_0/Q6_K or FP32 for BF16/F16.
//        - Runs 2-warp-per-row STRATA_DP4A GEMV (only 4 loop iterations/thread for n_embd=2048,
//          full DRAM latency hiding across 260 blocks on 114-SM 4090 D & 24-SM 5060).
//        - Self-resetting atomic tail across the 8*hc blocks sharing each 32-row group reduces
//          across streams ONCE, applies SiLU(/hc), writes compact lo_f32 + lo_xq (Q8_1) and
//          inject_out (zero redundant reduction in the up kernel).
//   2. q4_gr_fused_up_kernel: grid = (n_embd / 4) -> 512 blocks, block = 128 (1 warp/column).
//      Loads compact lo_xq (288 B/tok) or lo_f32 (1 KB/tok) into SMEM, runs STRATA_DP4A Up GEMV
//      (Q6_K/Q8_0) or FP32 (BF16/F16) across all hc streams, applies deferred residual write back
//      to R_io once, computes sigmoid-gated stream mean -> out_mixed, and fuses the optional Q8_1 tail.
#define STRATA_Q81_FASTMATH_DIV 1
#include "qwen4_gr_fused.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int kTypeF16_Id  = 1;
constexpr int kTypeQ8_0_Id = 8;
constexpr int kTypeQ6_K_Id = 14;
constexpr int kTypeBF16_Id = 30;

constexpr int kDownThreads  = 256;
constexpr int kDownWarps    = kDownThreads / 32;  // 8 warps
constexpr int kDownRowsBlk  = 4;                  // 4 rows/block -> 2 warps (64 threads) per row
constexpr int kUpThreads    = 128;
constexpr int kUpWarps      = kUpThreads / 32;    // 4 warps
constexpr int kMaxHc        = 8;

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct QB {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "q8_1 block");

struct Q80B {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q80B) == 34 && alignof(Q80B) == 2 && offsetof(Q80B, qs) == 2, "q8_0 block");

struct Q6KB {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
static_assert(sizeof(Q6KB) == 210 && alignof(Q6KB) == 2 && offsetof(Q6KB, qh) == 128 &&
              offsetof(Q6KB, scales) == 192 && offsetof(Q6KB, d) == 208, "q6_k block");

__device__ __forceinline__ float gr_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* part) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float s = (tid < 8) ? part[tid] : 0.0f;
    if (warp == 0) {
        s = warp_sum(s);
        if (lane == 0) part[0] = s;
    }
    __syncthreads();
    const float tot = part[0];
    __syncthreads();
    return tot;
}

__device__ __forceinline__ int load_int_b2(const void* x, int i32) {
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(x);
    return static_cast<int>(static_cast<uint32_t>(__ldg(x16 + 2 * i32)) |
                            (static_cast<uint32_t>(__ldg(x16 + 2 * i32 + 1)) << 16));
}

__device__ __forceinline__ int sub32_u6x4(int x) {
    const uint32_t u = static_cast<uint32_t>(x) ^ 0x20202020u;
    return static_cast<int>(u | ((u & 0x20202020u) * 6u));
}

__device__ __forceinline__ void q8_put_warp(QB* row_q, int elem_idx, float xi) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    row_q[elem_idx >> 5].qs[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) row_q[elem_idx >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

__device__ __forceinline__ float dot_f4(const float4 a, const float4 b, float acc) {
    acc = fmaf(a.x, b.x, acc);
    acc = fmaf(a.y, b.y, acc);
    acc = fmaf(a.z, b.z, acc);
    acc = fmaf(a.w, b.w, acc);
    return acc;
}

__device__ __forceinline__ void unpack_bf16x8(const uint4 wv, float4& wa, float4& wb) {
    wa = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                     __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
    wb = make_float4(__uint_as_float(wv.z << 16), __uint_as_float(wv.z & 0xffff0000u),
                     __uint_as_float(wv.w << 16), __uint_as_float(wv.w & 0xffff0000u));
}

__device__ __forceinline__ void unpack_f16x8(const uint4 wv, float4& wa, float4& wb) {
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
    wa = make_float4(f0.x, f0.y, f1.x, f1.y);
    wb = make_float4(f2.x, f2.y, f3.x, f3.y);
}

// ---- Kernel 1: Fused Per-Stream RMSNorm + SMEM Q8_1/FP32 + 2-Warp-Per-Row DP4A Down + Atomic Lo-Reduce ----
//
// Grid:  (ceil(n_out / 4), hc) -> 65 * 4 = 260 blocks for Qwen4-35B-A3B.
// Block: 256 threads (8 warps = 4 rows * 2 warps/row).

template <int WT, int MAX_T, bool APPLY, bool QUANT_LO>
__global__ void __launch_bounds__(kDownThreads, 2)
q4_gr_fused_down_kernel(const void* __restrict__ w_down,
                        const void* __restrict__ w_inj,
                        const float* r_io,
                        const float* block_out,
                        const float* prev_inject,
                        const float* __restrict__ w_norm,
                        float* part,
                        float* rs_out,
                        float* lo_f32,
                        QB* lo_xq,
                        float* out_inj,
                        unsigned* down_cnt,
                        int n_embd, int hc, int hc_lr, int n_out,
                        int rows, float eps) {
    pdl_trigger();
    pdl_wait();

    extern __shared__ uint8_t smem_raw[];
    __shared__ float red[8];
    __shared__ float pair_sum[kDownRowsBlk][2][MAX_T];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg   = blockIdx.x;
    const int c    = blockIdx.y;
    const int blk_row0 = rg * kDownRowsBlk;
    const int hc_dim = hc * n_embd;
    const int nb_stream = n_embd >> 5;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float inv_n_embd = 1.0f / static_cast<float>(n_embd);

    constexpr bool kQuantAct = (WT == kTypeQ8_0_Id || WT == kTypeQ6_K_Id);
    int8_t* s_xq_q = kQuantAct ? reinterpret_cast<int8_t*>(smem_raw) : nullptr;
    float*  s_xq_d = kQuantAct ? reinterpret_cast<float*>(smem_raw + static_cast<size_t>(rows) * n_embd) : nullptr;
    float*  s_xn   = kQuantAct ? nullptr : reinterpret_cast<float*>(smem_raw);

    const float* wn_c = w_norm + static_cast<size_t>(c) * n_embd;

    // 1. Per-token RMSNorm of stream c into SMEM (8 floats/thread for n_embd=2048).
    for (int t = 0; t < rows; ++t) {
        const float* r_row = r_io + (static_cast<size_t>(t) * hc + c) * n_embd;
        const float* bo_row = APPLY ? (block_out + static_cast<size_t>(t) * n_embd) : nullptr;
        const float gw = APPLY ? (2.0f * gr_sigmoid(prev_inject[static_cast<size_t>(t) * hc + c] * inv_hc)) : 0.0f;

        if (n_embd <= 2048) {
            float cached[8];
            float ss = 0.0f;
            int g = 0;
            for (int b = warp; b < nb_stream; b += kDownWarps, ++g) {
                const int d = (b << 5) + lane;
                float v = r_row[d];
                if constexpr (APPLY) v = fmaf(bo_row[d], gw, v);
                cached[g] = v;
                ss = fmaf(v, v, ss);
            }
            const float tot_ss = block_sum_256(ss, red);
            const float rs = rsqrtf(tot_ss * inv_n_embd + eps);
            if (rg == 0 && tid == 0) rs_out[static_cast<size_t>(t) * hc + c] = rs;

            g = 0;
            for (int b = warp; b < nb_stream; b += kDownWarps, ++g) {
                const int d = (b << 5) + lane;
                const float xi = cached[g] * rs * __ldg(wn_c + d);
                if constexpr (kQuantAct) {
                    const float amax = warp_max(fabsf(xi));
                    const float dq = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                    const int8_t q = strata::kernels::q8_1_quant(xi, dq, amax);
                    s_xq_q[static_cast<size_t>(t) * n_embd + d] = q;
                    if (lane == 0) s_xq_d[static_cast<size_t>(t) * nb_stream + b] = __half2float(__float2half(dq));
                } else {
                    s_xn[static_cast<size_t>(t) * n_embd + d] = xi;
                }
            }
        } else {
            float ss = 0.0f;
            for (int b = warp; b < nb_stream; b += kDownWarps) {
                const int d = (b << 5) + lane;
                float v = r_row[d];
                if constexpr (APPLY) v = fmaf(bo_row[d], gw, v);
                ss = fmaf(v, v, ss);
            }
            const float tot_ss = block_sum_256(ss, red);
            const float rs = rsqrtf(tot_ss * inv_n_embd + eps);
            if (rg == 0 && tid == 0) rs_out[static_cast<size_t>(t) * hc + c] = rs;

            for (int b = warp; b < nb_stream; b += kDownWarps) {
                const int d = (b << 5) + lane;
                float v = r_row[d];
                if constexpr (APPLY) v = fmaf(bo_row[d], gw, v);
                const float xi = v * rs * __ldg(wn_c + d);
                if constexpr (kQuantAct) {
                    const float amax = warp_max(fabsf(xi));
                    const float dq = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                    const int8_t q = strata::kernels::q8_1_quant(xi, dq, amax);
                    s_xq_q[static_cast<size_t>(t) * n_embd + d] = q;
                    if (lane == 0) s_xq_d[static_cast<size_t>(t) * nb_stream + b] = __half2float(__float2half(dq));
                } else {
                    s_xn[static_cast<size_t>(t) * n_embd + d] = xi;
                }
            }
        }
    }
    __syncthreads();

    // 2. Partial dot product over stream c: 2 warps (64 threads) cooperate on each of 4 rows.
    const int r_loc = warp >> 1;      // 0..3
    const int w_sub = warp & 1;       // 0..1
    const int tid64 = (w_sub << 5) + lane;
    const int row   = blk_row0 + r_loc;

    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    if (row < n_out) {
        if constexpr (WT == kTypeQ8_0_Id) {
            const size_t row_nb = static_cast<size_t>(hc_dim >> 5);
            const Q80B* base = (w_inj != nullptr && row >= hc_lr)
                                   ? (reinterpret_cast<const Q80B*>(w_inj) + static_cast<size_t>(row - hc_lr) * row_nb)
                                   : (reinterpret_cast<const Q80B*>(w_down) + static_cast<size_t>(row) * row_nb);
            const Q80B* crow = base + static_cast<size_t>(c) * nb_stream;
            const int n_pairs = nb_stream << 2;  // 256 pairs for n_embd=2048 -> 4 iterations per thread!
#pragma unroll 4
            for (int p = tid64; p < n_pairs; p += 64) {
                const int b = p >> 2;
                const int iqs = (p & 3) << 1;
                const Q80B* wb = crow + b;
                const int v0 = load_int_b2(wb->qs, iqs);
                const int v1 = load_int_b2(wb->qs, iqs + 1);
                const float dw = __half2float(__ldg(&wb->d));
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        const int* xqs = reinterpret_cast<const int*>(s_xq_q + static_cast<size_t>(t) * n_embd + (b << 5));
                        int sumi = STRATA_DP4A(v0, xqs[iqs], 0);
                        sumi = STRATA_DP4A(v1, xqs[iqs + 1], sumi);
                        acc[t] = fmaf(dw * s_xq_d[static_cast<size_t>(t) * nb_stream + b], static_cast<float>(sumi), acc[t]);
                    }
                }
            }
        } else if constexpr (WT == kTypeQ6_K_Id) {
            const int nb256 = n_embd >> 8;
            const size_t row_nb256 = static_cast<size_t>(hc_dim >> 8);
            const Q6KB* base = (w_inj != nullptr && row >= hc_lr)
                                   ? (reinterpret_cast<const Q6KB*>(w_inj) + static_cast<size_t>(row - hc_lr) * row_nb256)
                                   : (reinterpret_cast<const Q6KB*>(w_down) + static_cast<size_t>(row) * row_nb256);
            const Q6KB* crow = base + static_cast<size_t>(c) * nb256;
            const int bq8_offset   = 4 * (lane >> 4) + ((lane & 15) >> 3);
            const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
            const int vh_shift     = 2 * ((lane & 15) >> 3);
            const int q_lane       = lane & 7;
            const int qh_i         = 8 * (lane >> 4) + q_lane;

            for (int kbx = w_sub; kbx < nb256; kbx += 2) {
                const Q6KB* wb = crow + kbx;
                const int vl = load_int_b2(wb->ql, lane);
                const int vh = load_int_b2(wb->qh, qh_i) >> vh_shift;
                const int sc0 = __ldg(&wb->scales[scale_offset]);
                const int sc1 = __ldg(&wb->scales[scale_offset + 4]);
                const float dw = __half2float(__ldg(&wb->d));
                const int vi0 = sub32_u6x4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
                const int vi1 = sub32_u6x4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
                const int b0 = (kbx << 3) + bq8_offset;
                const int b1 = b0 + 2;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        const int u0 = reinterpret_cast<const int*>(s_xq_q + static_cast<size_t>(t) * n_embd + (b0 << 5))[q_lane];
                        const int u1 = reinterpret_cast<const int*>(s_xq_q + static_cast<size_t>(t) * n_embd + (b1 << 5))[q_lane];
                        const float p0 = s_xq_d[static_cast<size_t>(t) * nb_stream + b0] * static_cast<float>(STRATA_DP4A(vi0, u0, 0) * sc0);
                        const float sumf = fmaf(s_xq_d[static_cast<size_t>(t) * nb_stream + b1], static_cast<float>(STRATA_DP4A(vi1, u1, 0) * sc1), p0);
                        acc[t] = fmaf(dw, sumf, acc[t]);
                    }
                }
            }
        } else {
            const int n8 = n_embd >> 3;
            const size_t row_u4 = static_cast<size_t>(hc_dim >> 3);
            const uint4* base = (w_inj != nullptr && row >= hc_lr)
                                    ? (reinterpret_cast<const uint4*>(w_inj) + static_cast<size_t>(row - hc_lr) * row_u4)
                                    : (reinterpret_cast<const uint4*>(w_down) + static_cast<size_t>(row) * row_u4);
            const uint4* crow = base + static_cast<size_t>(c) * n8;
#pragma unroll 4
            for (int j = tid64; j < n8; j += 64) {
                const uint4 wv = __ldg(crow + j);
                float4 wa, wb;
                if constexpr (WT == kTypeBF16_Id) unpack_bf16x8(wv, wa, wb);
                else unpack_f16x8(wv, wa, wb);
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        const float4* x4 = reinterpret_cast<const float4*>(s_xn + static_cast<size_t>(t) * n_embd + j * 8);
                        acc[t] = dot_f4(wa, x4[0], acc[t]);
                        acc[t] = dot_f4(wb, x4[1], acc[t]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < rows) {
            const float ws = warp_sum(acc[t]);
            if (lane == 0) pair_sum[r_loc][w_sub][t] = ws;
        }
    }
    __syncthreads();

    if (tid < kDownRowsBlk * rows) {
        const int r_i = tid / rows;
        const int t   = tid - r_i * rows;
        const int g_r = blk_row0 + r_i;
        if (g_r < n_out) {
            part[(static_cast<size_t>(t) * hc + c) * n_out + g_r] = pair_sum[r_i][0][t] + pair_sum[r_i][1][t];
        }
    }

    // 3. Atomic tail: last block of each 32-row group (8*hc blocks) or inject group (ceil(hc/4)*hc blocks)
    //    reduces across hc streams ONCE and writes compact lo_f32 / lo_xq (or out_inj) for the up kernel.
    __shared__ int is_last;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        if (blk_row0 < hc_lr) {
            constexpr unsigned kRgPer32 = 32u / static_cast<unsigned>(kDownRowsBlk);  // 8
            const unsigned expect = kRgPer32 * static_cast<unsigned>(hc) - 1u;
            unsigned* cnt = down_cnt + (blk_row0 >> 5);
            is_last = (atomicAdd(cnt, 1u) == expect) ? 1 : 0;
            if (is_last) atomicExch(cnt, 0u);
        } else {
            const unsigned inj_rgs = static_cast<unsigned>((hc + kDownRowsBlk - 1) / kDownRowsBlk);
            const unsigned expect = inj_rgs * static_cast<unsigned>(hc) - 1u;
            unsigned* cnt = down_cnt + (hc_lr >> 5);
            is_last = (atomicAdd(cnt, 1u) == expect) ? 1 : 0;
            if (is_last) atomicExch(cnt, 0u);
        }
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    if (blk_row0 < hc_lr) {
        const int g0 = blk_row0 & ~31;
        for (int t = warp; t < rows; t += kDownWarps) {
            const volatile float* pt = part + static_cast<size_t>(t) * hc * n_out + (g0 + lane);
            float sum = 0.0f;
            for (int s = 0; s < hc; ++s) sum += pt[static_cast<size_t>(s) * n_out];
            const float x = sum * inv_hc;
            const float y = x * gr_sigmoid(x);
            if constexpr (QUANT_LO) {
                q8_put_warp(lo_xq + static_cast<size_t>(t) * (hc_lr >> 5), g0 + lane, y);
            } else {
                lo_f32[static_cast<size_t>(t) * hc_lr + g0 + lane] = y;
            }
        }
    } else if (out_inj != nullptr) {
        const int total_inj = rows * hc;
        if (tid < total_inj) {
            const int t = tid / hc;
            const int j = tid - t * hc;
            const volatile float* pt = part + static_cast<size_t>(t) * hc * n_out + (hc_lr + j);
            float sum = 0.0f;
            for (int s = 0; s < hc; ++s) sum += pt[static_cast<size_t>(s) * n_out];
            out_inj[tid] = sum;
        }
    }
}

// ---- Kernel 2: Fast Up GEMV (reads pre-reduced compact lo_xq / lo_f32) + R_io Write + Mean + Q8_1 ----

template <int WT, int MAX_T, bool APPLY, bool QUANT>
__global__ void __launch_bounds__(kUpThreads, 2)
q4_gr_fused_up_kernel(const void* __restrict__ w_up,
                      const QB* lo_xq,
                      const float* lo_f32,
                      const float* rs_in,
                      float* r_io,
                      const float* block_out,
                      const float* prev_inject,
                      const float* __restrict__ w_norm,
                      float* out_mixed,
                      QB* out_xq,
                      unsigned* q8_cnt,
                      int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();

    extern __shared__ uint8_t smem_raw[];
    __shared__ float s_rs[MAX_T][kMaxHc];
    __shared__ float s_gw[APPLY ? MAX_T : 1][APPLY ? kMaxHc : 1];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = blockIdx.x << 2;
    const int d    = d0 + warp;
    const int hc_dim = hc * n_embd;
    const int nb_q8 = hc_lr >> 5;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    constexpr bool kQuantLo = (WT == kTypeQ6_K_Id || WT == kTypeQ8_0_Id);
    int*   s_u  = kQuantLo ? reinterpret_cast<int*>(smem_raw) : nullptr;
    float* s_d8 = kQuantLo ? reinterpret_cast<float*>(smem_raw + static_cast<size_t>(rows) * hc_lr) : nullptr;
    float* s_lf = kQuantLo ? nullptr : reinterpret_cast<float*>(smem_raw);

    if (tid < rows * hc) {
        const int t = tid / hc;
        const int c = tid - t * hc;
        s_rs[t][c] = rs_in[tid];
        if constexpr (APPLY) {
            s_gw[t][c] = 2.0f * gr_sigmoid(prev_inject[tid] * inv_hc);
        }
    }
    if constexpr (kQuantLo) {
        const int u_per = nb_q8 * 8;
        const int total_u = rows * u_per;
        for (int i = tid; i < total_u; i += kUpThreads) {
            const int t = i / u_per;
            const int rem = i - t * u_per;
            const int b = rem >> 3;
            const int q = rem & 7;
            const QB* xb = lo_xq + static_cast<size_t>(t) * nb_q8 + b;
            s_u[i] = reinterpret_cast<const int*>(xb->qs)[q];
            if (q == 0) s_d8[static_cast<size_t>(t) * nb_q8 + b] = __low2float(xb->ds);
        }
    } else {
        const int total_f = rows * hc_lr;
        for (int i = tid; i < total_f; i += kUpThreads) {
            s_lf[i] = lo_f32[i];
        }
    }
    __syncthreads();

    const int q6_bq8_off  = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int q6_sc_off   = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int q6_vh_shift = 2 * ((lane & 15) >> 3);
    const int q6_qlane    = lane & 7;
    const int q6_qhi      = 8 * (lane >> 4) + q6_qlane;
    const int u_per = nb_q8 * 8;

    const float bo_mine = (APPLY && lane < rows) ? block_out[static_cast<size_t>(lane) * n_embd + d] : 0.0f;
    float mix_lane = 0.0f;

    for (int c = 0; c < hc; ++c) {
        const size_t wrow = static_cast<size_t>(c) * n_embd + static_cast<size_t>(d);

        float rv = 0.0f, wn = 0.0f;
        if (lane < rows) {
            rv = r_io[static_cast<size_t>(lane) * hc_dim + wrow];
            wn = __ldg(w_norm + wrow);
        }

        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

        if constexpr (WT == kTypeQ6_K_Id) {
            const int nb256 = hc_lr >> 8;
            const Q6KB* row_p = reinterpret_cast<const Q6KB*>(w_up) + wrow * nb256;
            for (int kbx = 0; kbx < nb256; ++kbx) {
                const Q6KB* wb = row_p + kbx;
                const int vl = load_int_b2(wb->ql, lane);
                const int vh = load_int_b2(wb->qh, q6_qhi) >> q6_vh_shift;
                const int sc0 = __ldg(&wb->scales[q6_sc_off]);
                const int sc1 = __ldg(&wb->scales[q6_sc_off + 4]);
                const float dw = __half2float(__ldg(&wb->d));
                const int vi0 = sub32_u6x4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
                const int vi1 = sub32_u6x4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
                const int b0 = (kbx << 3) + q6_bq8_off;
                const int b1 = b0 + 2;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        const int u0 = s_u[t * u_per + (b0 << 3) + q6_qlane];
                        const int u1 = s_u[t * u_per + (b1 << 3) + q6_qlane];
                        const float p0 = s_d8[t * nb_q8 + b0] * static_cast<float>(STRATA_DP4A(vi0, u0, 0) * sc0);
                        const float sumf = fmaf(s_d8[t * nb_q8 + b1], static_cast<float>(STRATA_DP4A(vi1, u1, 0) * sc1), p0);
                        acc[t] = fmaf(dw, sumf, acc[t]);
                    }
                }
            }
        } else if constexpr (WT == kTypeQ8_0_Id) {
            const int n_pairs = nb_q8 << 2;
            const Q80B* row_p = reinterpret_cast<const Q80B*>(w_up) + wrow * nb_q8;
            for (int p = lane; p < n_pairs; p += 32) {
                const int b = p >> 2;
                const int iqs = (p & 3) << 1;
                const Q80B* wb = row_p + b;
                const int v0 = load_int_b2(wb->qs, iqs);
                const int v1 = load_int_b2(wb->qs, iqs + 1);
                const float dw = __half2float(__ldg(&wb->d));
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        const int* uqs = s_u + t * u_per + (b << 3);
                        int sumi = STRATA_DP4A(v0, uqs[iqs], 0);
                        sumi = STRATA_DP4A(v1, uqs[iqs + 1], sumi);
                        acc[t] = fmaf(dw * s_d8[t * nb_q8 + b], static_cast<float>(sumi), acc[t]);
                    }
                }
            }
        } else {
            const int n8 = hc_lr >> 3;
            const uint4* row_p = reinterpret_cast<const uint4*>(w_up) + wrow * n8;
            for (int j = lane; j < n8; j += 32) {
                const uint4 wv = __ldg(row_p + j);
                float4 wa, wb;
                if constexpr (WT == kTypeBF16_Id) unpack_bf16x8(wv, wa, wb);
                else unpack_f16x8(wv, wa, wb);
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        const float4* x4 = reinterpret_cast<const float4*>(s_lf + static_cast<size_t>(t) * hc_lr + j * 8);
                        acc[t] = dot_f4(wa, x4[0], acc[t]);
                        acc[t] = dot_f4(wb, x4[1], acc[t]);
                    }
                }
            }
        }

        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float gt = warp_sum(acc[t]);
                if (lane == t) g_mine = gt;
            }
        }

        if (lane < rows) {
            if constexpr (APPLY) {
                rv = fmaf(bo_mine, s_gw[lane][c], rv);
                r_io[static_cast<size_t>(lane) * hc_dim + wrow] = rv;
            }
            const float xv = (rv * s_rs[lane][c]) * wn;
            mix_lane = fmaf(xv, gr_sigmoid(g_mine), mix_lane);
        }
    }

    if (lane < rows) {
        out_mixed[static_cast<size_t>(lane) * n_embd + d] = mix_lane * inv_hc;
    }

    if constexpr (QUANT) {
        __shared__ int is_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned* cnt = q8_cnt + (blockIdx.x >> 3);
            is_last = (atomicAdd(cnt, 1u) == 7u) ? 1 : 0;
            if (is_last) atomicExch(cnt, 0u);
        }
        __syncthreads();
        if (!is_last) return;
        __threadfence();
        const int g0 = d0 & ~31;
        for (int t = warp; t < rows; t += kUpWarps) {
            const float y = *reinterpret_cast<const volatile float*>(
                out_mixed + static_cast<size_t>(t) * n_embd + g0 + lane);
            q8_put_warp(out_xq + static_cast<size_t>(t) * (n_embd >> 5), g0 + lane, y);
        }
    }
}

// ---- Dispatch helpers ----

template <int WT, int MAX_T>
void launch_down_cfg(bool apply, bool quant_lo, const void* w_down, const void* w_inj, const float* r_io,
                     const float* bo, const float* prev_inj, const float* w_norm,
                     float* part, float* rs_out, float* lo_f32, QB* lo_xq, float* out_inj, unsigned* down_cnt,
                     int n_embd, int hc, int hc_lr, int n_out, int rows, float eps, size_t smem, void* stream) {
    const int rgs = (n_out + kDownRowsBlk - 1) / kDownRowsBlk;
    if (apply && quant_lo)
        launch_pdl(q4_gr_fused_down_kernel<WT, MAX_T, true, true>, dim3(rgs, hc), dim3(kDownThreads), smem, cs(stream),
                   w_down, w_inj, r_io, bo, prev_inj, w_norm, part, rs_out, lo_f32, lo_xq, out_inj, down_cnt,
                   n_embd, hc, hc_lr, n_out, rows, eps);
    else if (apply && !quant_lo)
        launch_pdl(q4_gr_fused_down_kernel<WT, MAX_T, true, false>, dim3(rgs, hc), dim3(kDownThreads), smem, cs(stream),
                   w_down, w_inj, r_io, bo, prev_inj, w_norm, part, rs_out, lo_f32, lo_xq, out_inj, down_cnt,
                   n_embd, hc, hc_lr, n_out, rows, eps);
    else if (!apply && quant_lo)
        launch_pdl(q4_gr_fused_down_kernel<WT, MAX_T, false, true>, dim3(rgs, hc), dim3(kDownThreads), smem, cs(stream),
                   w_down, w_inj, r_io, bo, prev_inj, w_norm, part, rs_out, lo_f32, lo_xq, out_inj, down_cnt,
                   n_embd, hc, hc_lr, n_out, rows, eps);
    else
        launch_pdl(q4_gr_fused_down_kernel<WT, MAX_T, false, false>, dim3(rgs, hc), dim3(kDownThreads), smem, cs(stream),
                   w_down, w_inj, r_io, bo, prev_inj, w_norm, part, rs_out, lo_f32, lo_xq, out_inj, down_cnt,
                   n_embd, hc, hc_lr, n_out, rows, eps);
}

template <int WT>
void launch_down_t(int rows, bool apply, bool quant_lo, const void* w_down, const void* w_inj, const float* r_io,
                   const float* bo, const float* prev_inj, const float* w_norm,
                   float* part, float* rs_out, float* lo_f32, QB* lo_xq, float* out_inj, unsigned* down_cnt,
                   int n_embd, int hc, int hc_lr, int n_out, float eps, size_t smem, void* stream) {
    if (rows == 1)
        launch_down_cfg<WT, 1>(apply, quant_lo, w_down, w_inj, r_io, bo, prev_inj, w_norm, part, rs_out, lo_f32, lo_xq, out_inj, down_cnt, n_embd, hc, hc_lr, n_out, rows, eps, smem, stream);
    else if (rows <= 2)
        launch_down_cfg<WT, 2>(apply, quant_lo, w_down, w_inj, r_io, bo, prev_inj, w_norm, part, rs_out, lo_f32, lo_xq, out_inj, down_cnt, n_embd, hc, hc_lr, n_out, rows, eps, smem, stream);
    else if (rows <= 4)
        launch_down_cfg<WT, 4>(apply, quant_lo, w_down, w_inj, r_io, bo, prev_inj, w_norm, part, rs_out, lo_f32, lo_xq, out_inj, down_cnt, n_embd, hc, hc_lr, n_out, rows, eps, smem, stream);
    else
        launch_down_cfg<WT, 8>(apply, quant_lo, w_down, w_inj, r_io, bo, prev_inj, w_norm, part, rs_out, lo_f32, lo_xq, out_inj, down_cnt, n_embd, hc, hc_lr, n_out, rows, eps, smem, stream);
}

template <int WT, int MAX_T>
void launch_up_aq(bool apply, bool quant, const void* w_up, const QB* lo_xq, const float* lo_f32, const float* rs_in,
                  float* r_io, const float* bo, const float* prev_inj, const float* w_norm,
                  float* out_mixed, void* out_xq, unsigned* q8_cnt,
                  int n_embd, int hc, int hc_lr, int rows, size_t smem, void* stream) {
    const int blocks = n_embd >> 2;
    if (apply && quant)
        launch_pdl(q4_gr_fused_up_kernel<WT, MAX_T, true, true>, dim3(blocks), dim3(kUpThreads), smem, cs(stream),
                   w_up, lo_xq, lo_f32, rs_in, r_io, bo, prev_inj, w_norm, out_mixed, reinterpret_cast<QB*>(out_xq), q8_cnt,
                   n_embd, hc, hc_lr, rows);
    else if (apply && !quant)
        launch_pdl(q4_gr_fused_up_kernel<WT, MAX_T, true, false>, dim3(blocks), dim3(kUpThreads), smem, cs(stream),
                   w_up, lo_xq, lo_f32, rs_in, r_io, bo, prev_inj, w_norm, out_mixed, nullptr, nullptr,
                   n_embd, hc, hc_lr, rows);
    else if (!apply && quant)
        launch_pdl(q4_gr_fused_up_kernel<WT, MAX_T, false, true>, dim3(blocks), dim3(kUpThreads), smem, cs(stream),
                   w_up, lo_xq, lo_f32, rs_in, r_io, bo, prev_inj, w_norm, out_mixed, reinterpret_cast<QB*>(out_xq), q8_cnt,
                   n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_fused_up_kernel<WT, MAX_T, false, false>, dim3(blocks), dim3(kUpThreads), smem, cs(stream),
                   w_up, lo_xq, lo_f32, rs_in, r_io, bo, prev_inj, w_norm, out_mixed, nullptr, nullptr,
                   n_embd, hc, hc_lr, rows);
}

template <int WT>
void launch_up_t(int rows, bool apply, bool quant, const void* w_up, const QB* lo_xq, const float* lo_f32,
                 const float* rs_in, float* r_io, const float* bo, const float* prev_inj, const float* w_norm,
                 float* out_mixed, void* out_xq, unsigned* q8_cnt,
                 int n_embd, int hc, int hc_lr, size_t smem, void* stream) {
    if (rows == 1)
        launch_up_aq<WT, 1>(apply, quant, w_up, lo_xq, lo_f32, rs_in, r_io, bo, prev_inj, w_norm, out_mixed, out_xq, q8_cnt, n_embd, hc, hc_lr, rows, smem, stream);
    else if (rows <= 2)
        launch_up_aq<WT, 2>(apply, quant, w_up, lo_xq, lo_f32, rs_in, r_io, bo, prev_inj, w_norm, out_mixed, out_xq, q8_cnt, n_embd, hc, hc_lr, rows, smem, stream);
    else if (rows <= 4)
        launch_up_aq<WT, 4>(apply, quant, w_up, lo_xq, lo_f32, rs_in, r_io, bo, prev_inj, w_norm, out_mixed, out_xq, q8_cnt, n_embd, hc, hc_lr, rows, smem, stream);
    else
        launch_up_aq<WT, 8>(apply, quant, w_up, lo_xq, lo_f32, rs_in, r_io, bo, prev_inj, w_norm, out_mixed, out_xq, q8_cnt, n_embd, hc, hc_lr, rows, smem, stream);
}

bool type_ok_down(int wt, const void* w, const void* w_inj, int w_inj_type, int n_embd) noexcept {
    if (!w) return false;
    if (w_inj && w_inj_type != wt) return false;
    if (wt == kTypeQ8_0_Id) return (n_embd % 32) == 0;
    if (wt == kTypeQ6_K_Id) return (n_embd % 256) == 0;
    if (wt == kTypeBF16_Id || wt == kTypeF16_Id) {
        if ((n_embd % 8) != 0) return false;
        if ((reinterpret_cast<uintptr_t>(w) & 15u) != 0) return false;
        if (w_inj && (reinterpret_cast<uintptr_t>(w_inj) & 15u) != 0) return false;
        return true;
    }
    return false;
}

bool type_ok_up(int wt, const void* w, int hc_lr) noexcept {
    if (!w) return false;
    if (wt == kTypeQ6_K_Id) return (hc_lr % 256) == 0;
    if (wt == kTypeQ8_0_Id) return (hc_lr % 32) == 0;
    if (wt == kTypeBF16_Id || wt == kTypeF16_Id)
        return (hc_lr % 8) == 0 && (reinterpret_cast<uintptr_t>(w) & 15u) == 0;
    return false;
}

size_t down_smem_bytes(int wt, int n_embd, int rows) noexcept {
    if (wt == kTypeQ8_0_Id || wt == kTypeQ6_K_Id) {
        return static_cast<size_t>(rows) * static_cast<size_t>(n_embd) +
               static_cast<size_t>(rows) * static_cast<size_t>(n_embd >> 5) * sizeof(float);
    }
    return static_cast<size_t>(rows) * static_cast<size_t>(n_embd) * sizeof(float);
}

size_t up_smem_bytes(int wt, int hc_lr, int rows) noexcept {
    if (wt == kTypeQ6_K_Id || wt == kTypeQ8_0_Id) {
        return static_cast<size_t>(rows) * static_cast<size_t>(hc_lr) +
               static_cast<size_t>(rows) * static_cast<size_t>(hc_lr >> 5) * sizeof(float);
    }
    return static_cast<size_t>(rows) * static_cast<size_t>(hc_lr) * sizeof(float);
}

size_t align4_floats(size_t f) noexcept { return (f + 3u) & ~size_t(3); }

}  // namespace

bool q4_gr_fused_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_GR_FUSED");
        return v && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

Q4GrFusedScratch q4_gr_fused_scratch_size(int n_embd, int hc, int hc_lr, int max_rows) noexcept {
    Q4GrFusedScratch s{};
    if (n_embd <= 0 || (n_embd % 32) != 0 || hc < 1 || hc > kMaxHc || hc_lr <= 0 || (hc_lr % 32) != 0 || max_rows <= 0)
        return s;
    const size_t pr = static_cast<size_t>(hc_lr + hc);
    const size_t part_f = align4_floats(static_cast<size_t>(max_rows) * static_cast<size_t>(hc) * pr);
    const size_t lo_f   = align4_floats(static_cast<size_t>(max_rows) * static_cast<size_t>(hc_lr));
    const size_t loq_f  = align4_floats((static_cast<size_t>(max_rows) * static_cast<size_t>(hc_lr >> 5) * sizeof(QB) + 3u) / 4u);
    s.part_floats = part_f + lo_f + loq_f;
    s.ssg_floats  = static_cast<size_t>(max_rows) * static_cast<size_t>(hc);
    return s;
}

bool q4_gr_fused_read(int w_down_type, const void* w_down,
                      int w_inj_type, const void* w_inj,
                      bool has_inject,
                      int w_up_type, const void* w_up,
                      float* r_io,
                      const float* block_out,
                      const float* prev_inject,
                      const float* w_norm,
                      float* out_mixed,
                      void* out_xq,
                      float* out_inj,
                      float* part_buf,
                      float* ssg_buf,
                      unsigned* q8_cnt,
                      int n_embd, int hc, int hc_lr, int rows, float eps,
                      void* stream) {
    if (rows < 1 || rows > 8 || hc < 1 || hc > kMaxHc) return false;
    if (n_embd <= 0 || (n_embd % 32) != 0) return false;
    if (hc_lr <= 0 || (hc_lr % 32) != 0) return false;
    if (!r_io || !w_norm || !out_mixed || !part_buf || !ssg_buf || !q8_cnt) return false;

    const bool apply = (block_out != nullptr && prev_inject != nullptr);
    if (apply && has_inject && out_inj == prev_inject) return false;
    if (!type_ok_down(w_down_type, w_down, has_inject ? w_inj : nullptr, w_inj_type, n_embd)) return false;
    if (!type_ok_up(w_up_type, w_up, hc_lr)) return false;

    constexpr size_t kMaxDynSmem = 44u * 1024u;
    const size_t smem_down = down_smem_bytes(w_down_type, n_embd, rows);
    const size_t smem_up   = up_smem_bytes(w_up_type, hc_lr, rows);
    if (smem_down > kMaxDynSmem || smem_up > kMaxDynSmem) return false;

    const int n_out_down = has_inject ? (hc_lr + hc) : hc_lr;
    const size_t part_f = align4_floats(static_cast<size_t>(rows) * static_cast<size_t>(hc) * static_cast<size_t>(n_out_down));
    const size_t lo_f   = align4_floats(static_cast<size_t>(rows) * static_cast<size_t>(hc_lr));
    float* lo_f32 = part_buf + part_f;
    QB*    lo_xq  = reinterpret_cast<QB*>(lo_f32 + lo_f);

    const bool quant_lo = (w_up_type == kTypeQ6_K_Id || w_up_type == kTypeQ8_0_Id);

    if (w_down_type == kTypeQ8_0_Id)
        launch_down_t<kTypeQ8_0_Id>(rows, apply, quant_lo, w_down, has_inject ? w_inj : nullptr, r_io, block_out, prev_inject, w_norm, part_buf, ssg_buf, lo_f32, lo_xq, has_inject ? out_inj : nullptr, q8_cnt, n_embd, hc, hc_lr, n_out_down, eps, smem_down, stream);
    else if (w_down_type == kTypeQ6_K_Id)
        launch_down_t<kTypeQ6_K_Id>(rows, apply, quant_lo, w_down, has_inject ? w_inj : nullptr, r_io, block_out, prev_inject, w_norm, part_buf, ssg_buf, lo_f32, lo_xq, has_inject ? out_inj : nullptr, q8_cnt, n_embd, hc, hc_lr, n_out_down, eps, smem_down, stream);
    else if (w_down_type == kTypeBF16_Id)
        launch_down_t<kTypeBF16_Id>(rows, apply, quant_lo, w_down, has_inject ? w_inj : nullptr, r_io, block_out, prev_inject, w_norm, part_buf, ssg_buf, lo_f32, lo_xq, has_inject ? out_inj : nullptr, q8_cnt, n_embd, hc, hc_lr, n_out_down, eps, smem_down, stream);
    else
        launch_down_t<kTypeF16_Id>(rows, apply, quant_lo, w_down, has_inject ? w_inj : nullptr, r_io, block_out, prev_inject, w_norm, part_buf, ssg_buf, lo_f32, lo_xq, has_inject ? out_inj : nullptr, q8_cnt, n_embd, hc, hc_lr, n_out_down, eps, smem_down, stream);
    launched("q4_gr_fused_down");

    const bool quant = (out_xq != nullptr);
    if (w_up_type == kTypeQ6_K_Id)
        launch_up_t<kTypeQ6_K_Id>(rows, apply, quant, w_up, lo_xq, lo_f32, ssg_buf, r_io, block_out, prev_inject, w_norm, out_mixed, out_xq, q8_cnt, n_embd, hc, hc_lr, smem_up, stream);
    else if (w_up_type == kTypeQ8_0_Id)
        launch_up_t<kTypeQ8_0_Id>(rows, apply, quant, w_up, lo_xq, lo_f32, ssg_buf, r_io, block_out, prev_inject, w_norm, out_mixed, out_xq, q8_cnt, n_embd, hc, hc_lr, smem_up, stream);
    else if (w_up_type == kTypeBF16_Id)
        launch_up_t<kTypeBF16_Id>(rows, apply, quant, w_up, lo_xq, lo_f32, ssg_buf, r_io, block_out, prev_inject, w_norm, out_mixed, out_xq, q8_cnt, n_embd, hc, hc_lr, smem_up, stream);
    else
        launch_up_t<kTypeF16_Id>(rows, apply, quant, w_up, lo_xq, lo_f32, ssg_buf, r_io, block_out, prev_inject, w_norm, out_mixed, out_xq, q8_cnt, n_embd, hc, hc_lr, smem_up, stream);
    launched("q4_gr_fused_up");

    return true;
}

}  // namespace strata::poly
