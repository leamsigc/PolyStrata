// src/poly/dmtp_ops.cuh - CUDA/HIP device kernels for the DMTP block drafter
// (T1 prefix conditioner, hyper-connection stream init/norm/mix/combine, two-tap grouped dynamic conv,
// partial NeoX RoPE with FP16/Q8_0 ring KV store, and portable GQA ring fallback).
//
// Ported from Basalt v0.7.2 (PR #1700, 12932954; arXiv:2611.37561; Piggy12/Qwen4-35B-A3B-dmtp).
// Dual CUDA + HIP Wave32 compatible; zero dependencies on upstream Strata core internals.
#pragma once

#include "poly_pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace strata::poly::dmtp_ops {

constexpr int kThreads = 256;
constexpr int kHeld = 16;   // up to 4096-wide per-stream rows
constexpr int kMaxHc = 64;
constexpr int kHeadDim = 256;

template <typename T>
__device__ __forceinline__ T ldg(const T* p) {
#if defined(__HIPCC__)
    return *p;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ float bf16f(uint16_t u) {
    return __uint_as_float((uint32_t) u << 16);
}

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
template <int O>
__device__ __forceinline__ float xmov(float v) {
    if constexpr (O == 16) {
        return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u,
                                                           0xfedcba98u, false, false));
    } else {
        return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + O, 0xf, 0xf, false));
    }
}
template <int O>
__device__ __forceinline__ int xmov_i32(int v) {
    if constexpr (O == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_update_dpp(0, v, 0x160 + O, 0xf, 0xf, false);
}
#else
template <int O>
__device__ __forceinline__ float xmov(float v) {
    return __shfl_xor_sync(0xffffffffu, v, O);
}
template <int O>
__device__ __forceinline__ int xmov_i32(int v) {
    return __shfl_xor_sync(0xffffffffu, v, O);
}
#endif

__device__ __forceinline__ float wave_sum(float v) {
    v += xmov<16>(v);
    v += xmov<8>(v);
    v += xmov<4>(v);
    v += xmov<2>(v);
    v += xmov<1>(v);
    return v;
}

__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, xmov<16>(v));
    v = fmaxf(v, xmov<8>(v));
    v = fmaxf(v, xmov<4>(v));
    v = fmaxf(v, xmov<2>(v));
    v = fmaxf(v, xmov<1>(v));
    return v;
}

__device__ __forceinline__ void quant_q8_block(float v, int blk, int col, int K, int8_t* xq, float* xd) {
    const int lane = threadIdx.x & 31;
    const float amax = wave_max(fabsf(v));
    const float d = isfinite(amax) ? (amax / 127.0f) : 0.0f;
    const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    xq[(size_t) col * K + blk * 32 + lane] = (int8_t) q;
    if (lane == 0) xd[(size_t) col * (K / 32) + blk] = d;
}

// Per-row sum of squares across kThreads (256), caching thread values in v[kHeld].
__device__ __forceinline__ float row_sum_sq(const float* row, int n, float (&v)[kHeld]) {
    __shared__ float red[kThreads / 32];
    const int tid = threadIdx.x;
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        const int idx = j * kThreads + tid;
        v[j] = idx < n ? row[idx] : 0.0f;
        ss = fmaf(v[j], v[j], ss);
    }
    ss = wave_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) tot += red[w];
    return tot;
}

// ---- 1. T1 Prefix Conditioner RMSNorm (plain gamma, NOT zero-centered) + optional planar Q8 quant ----
__global__ void __launch_bounds__(kThreads)
conditioner_norm_kernel(const float* h, const float* __restrict__ gamma, float eps, int N, float* out,
                        int8_t* xq, float* xd) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    float v[kHeld];
    const float inv = rsqrtf(row_sum_sq(h, N, v) / (float) N + eps);
    if (xq == nullptr) {
#pragma unroll
        for (int j = 0; j < kHeld; ++j) {
            const int i = j * kThreads + tid;
            if (i < N) out[i] = v[j] * inv * gamma[i];
        }
    } else {
        // Quantize in 32-wide blocks (warp-contiguous)
        for (int blk = warp; blk * 32 < N; blk += 8) {
            const int i = blk * 32 + lane;
            const float y = h[i] * inv * gamma[i];
            if (out) out[i] = y;
            quant_q8_block(y, blk, 0, N, xq, xd);
        }
    }
}

// ---- 2. Block init: replicate emb[row] across hc streams, adding delta on row == t1_slot ----
__global__ void __launch_bounds__(kThreads)
block_init_kernel(const float* emb, const float* delta, int t1_slot, int hc, int N, float* x) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int cols = (N + kThreads - 1) / kThreads;
    const int bi = blockIdx.x, ti = threadIdx.x;
    const int row = bi / (hc * cols);
    const int s = (bi / cols) % hc;
    const int c = (bi % cols) * kThreads + ti;
    if (c >= N) return;
    x[((size_t) row * hc + s) * N + c] = emb[(size_t) row * N + c] + (row == t1_slot ? delta[c] : 0.0f);
}

// ---- 3. Per-branch zero-centered Gemma RMSNorm across hc streams + optional planar Q8 quant ----
// gamma is raw BF16-widened FP32 (this kernel adds 1.0f + gamma).
__global__ void __launch_bounds__(kThreads)
hc_norm_kernel(const float* x, const float* __restrict__ gamma, float eps, int hc, int N, float* xhat,
               int8_t* xq, float* xd) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int s = blockIdx.x;   // s = row * hc + stream
    const int row = s / hc, st = s % hc;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t base = (size_t) s * N;
    const size_t gb = (size_t) st * N;
    float v[kHeld];
    const float inv = rsqrtf(row_sum_sq(x + base, N, v) / (float) N + eps);
    if (xq == nullptr) {
#pragma unroll
        for (int j = 0; j < kHeld; ++j) {
            const int i = j * kThreads + tid;
            if (i < N) xhat[base + i] = v[j] * inv * (1.0f + gamma[gb + i]);
        }
    } else {
        const int wide = hc * N;
        const int blk_off = st * (N / 32);
        for (int blk = warp; blk * 32 < N; blk += 8) {
            const int i = blk * 32 + lane;
            const float y = x[base + i] * inv * (1.0f + gamma[gb + i]);
            xhat[base + i] = y;
            quant_q8_block(y, blk_off + blk, row, wide, xq, xd);
        }
    }
}

// ---- 4. BF16 block_inject_weight [hc, hc*N] dot xhat [T, hc*N] -> inj [T, hc] ----
__global__ void __launch_bounds__(kThreads)
inject_bf16_kernel(const float* xhat, const uint16_t* __restrict__ b_inject, int hc, int wide, float* inj) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int i = blockIdx.x;   // stream 0..hc-1
    const int t = blockIdx.y;   // token 0..T-1
    const int tid = threadIdx.x;
    const uint16_t* brow = b_inject + (size_t) i * wide;
    const float* xrow = xhat + (size_t) t * wide;
    float sum = 0.0f;
    const int n8 = wide >> 3;
    for (int k = tid; k < n8; k += kThreads) {
        const uint4 w = ldg(reinterpret_cast<const uint4*>(brow + k * 8));
        const float4 xa = *reinterpret_cast<const float4*>(xrow + k * 8);
        const float4 xb = *reinterpret_cast<const float4*>(xrow + k * 8 + 4);
        sum = fmaf(bf16f((uint16_t) (w.x & 0xffffu)), xa.x, sum);
        sum = fmaf(bf16f((uint16_t) (w.x >> 16)), xa.y, sum);
        sum = fmaf(bf16f((uint16_t) (w.y & 0xffffu)), xa.z, sum);
        sum = fmaf(bf16f((uint16_t) (w.y >> 16)), xa.w, sum);
        sum = fmaf(bf16f((uint16_t) (w.z & 0xffffu)), xb.x, sum);
        sum = fmaf(bf16f((uint16_t) (w.z >> 16)), xb.y, sum);
        sum = fmaf(bf16f((uint16_t) (w.w & 0xffffu)), xb.z, sum);
        sum = fmaf(bf16f((uint16_t) (w.w >> 16)), xb.w, sum);
    }
    sum = wave_sum(sum);
    __shared__ float red[kThreads / 32];
    if ((tid & 31) == 0) red[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) tot += red[w];
        inj[(size_t) t * hc + i] = tot;
    }
}

// ---- 5. gate_pre: silu(z / hc) + optional planar Q8 quant ----
__global__ void __launch_bounds__(kThreads)
gate_pre_kernel(const float* z, int hc, int lowrank, float* out, int8_t* xq, float* xd) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int col = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int c = blk * 32 + lane;
    if (c >= lowrank) return;
    const float v = z[(size_t) col * lowrank + c] / (float) hc;
    const float y = v / (1.0f + expf(-v));
    if (out) out[(size_t) col * lowrank + c] = y;
    if (xq) quant_q8_block(y, blk, col, lowrank, xq, xd);
}

// ---- 6. mix_mean: (1/hc) * sum_k sigmoid(w[t,k,c]) * xhat[t,k,c] + optional planar Q8 quant ----
__global__ void __launch_bounds__(kThreads)
mix_mean_kernel(const float* w, const float* xhat, int hc, int N, float* mixed, int8_t* xq, float* xd) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int t = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int c = blk * 32 + lane;
    if (c >= N) return;
    float s = 0.0f;
    for (int k = 0; k < hc; ++k) {
        const size_t j = ((size_t) t * hc + k) * N + c;
        const float v = w[j];
        s = fmaf(1.0f / (1.0f + expf(-v)), xhat[j], s);
    }
    const float y = s / (float) hc;
    if (mixed) mixed[(size_t) t * N + c] = y;
    if (xq) quant_q8_block(y, blk, t, N, xq, xd);
}

// ---- 7. Two-tap grouped dynamic convolution (prepare side 0) + optional planar Q8 quant ----
__global__ void __launch_bounds__(kThreads)
dyn_conv2_prepare_kernel(const float* x, const float* dyn, int dyn_stride, const float* __restrict__ base,
                         int N, int group, float* out, int8_t* xq, float* xd) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int b = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int c = blk * 32 + lane;
    if (c >= N) return;
    const int groups = N / group;
    const float b0 = base[c];
    const float b1 = base[N + c];
    poly_pdl_trigger();
    poly_pdl_wait();
    float acc = (b0 + dyn[(size_t) b * dyn_stride + c / group]) * x[(size_t) b * N + c];
    if (b >= 1) {
        acc = fmaf(b1 + dyn[(size_t) b * dyn_stride + groups + c / group], x[(size_t) (b - 1) * N + c], acc);
    }
    if (out) out[(size_t) b * N + c] = acc;
    if (xq) quant_q8_block(acc, blk, b, N, xq, xd);
}

// ---- 8. Fused two-tap dynamic conv finish (side 1) + clamp + HC stream combine ----
__global__ void __launch_bounds__(kThreads)
dyn_conv2_finish_combine_kernel(const float* out_sub, const float* dyn_finish, int dyn_stride,
                                const float* __restrict__ base_finish, const float* inj, float* x,
                                int hc, int N, int group, float clamp_abs) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int groups = N / group;
    __shared__ float gate[kMaxHc];
    if (tid < hc) gate[tid] = 2.0f / (1.0f + expf(-inj[(size_t) b * hc + tid] / (float) hc));
    __syncthreads();
    for (int c = tid; c < N; c += kThreads) {
        float yv = (base_finish[c] + dyn_finish[(size_t) b * dyn_stride + c / group]) * out_sub[(size_t) b * N + c];
        if (b >= 1) {
            yv = fmaf(base_finish[N + c] + dyn_finish[(size_t) b * dyn_stride + groups + c / group],
                      out_sub[(size_t) (b - 1) * N + c], yv);
        }
        if (clamp_abs > 0.0f) yv = fminf(fmaxf(yv, -clamp_abs), clamp_abs);
        for (int i = 0; i < hc; ++i) {
            float* p = x + ((size_t) b * hc + i) * N + c;
            *p = fmaf(gate[i], yv, *p);
        }
    }
}

// Standalone HC combine (unit test helper)
__global__ void __launch_bounds__(kThreads)
hc_combine_inj_kernel(float* x, const float* y, const float* inj, int hc, int N, float clamp_abs) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int t = blockIdx.x, ti = threadIdx.x;
    __shared__ float gate[kMaxHc];
    if (ti < hc) gate[ti] = 2.0f / (1.0f + expf(-inj[(size_t) t * hc + ti] / (float) hc));
    __syncthreads();
    for (int c = ti; c < N; c += kThreads) {
        float yv = y[(size_t) t * N + c];
        if (clamp_abs > 0.0f) yv = fminf(fmaxf(yv, -clamp_abs), clamp_abs);
        for (int i = 0; i < hc; ++i) {
            float* p = x + ((size_t) t * hc + i) * N + c;
            *p = fmaf(gate[i], yv, *p);
        }
    }
}

// ---- 9. Partial NeoX RoPE (rot = 64 of HD = 256) + zero-centered Gemma Q/K norm + FP16 / Q8_0 ring store ----
__device__ __forceinline__ void partial_rope_cos_sin(int64_t pos, int pair_idx, int rot, float theta,
                                                     float& cs_out, float& sn_out) {
    const double inv = pow((double) theta, -(double) (2 * pair_idx) / (double) rot);
    double ang = (double) pos * inv;
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    ang -= kTwoPi * rint(ang / kTwoPi);
    sincosf((float) ang, &sn_out, &cs_out);
}

// Block Q/K/V prepare:
// - qfull is interleaved [B, n_head, 2, HD]: Q at (b * n_head + h) * 2 * HD, gate at +HD.
// - kb, vb are [B, n_kv, HD].
// - qo receives normed + partial-RoPE'd Q [B, n_head, HD].
// - K (normed + partial-RoPE'd) and V are written to ring slot ((pos0 + b) % cap) in FP16 or Q8_0.
template <bool KV_Q8>
__global__ void __launch_bounds__(kHeadDim)
block_qk_prepare_ring_kernel(const float* qfull, const float* kb, const float* vb,
                             const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                             float eps, int rot, float theta, const int32_t* pos_dev, int64_t pos0_host,
                             int n_head, int n_kv, int64_t cap, float* qo,
                             uint16_t* k_f16, uint16_t* v_f16,
                             int8_t* k_q8, uint16_t* ks_q8, int8_t* v_q8, uint16_t* vs_q8) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int b = blockIdx.x;
    const int hh = blockIdx.y;   // 0..n_head-1: Q, n_head..n_head+n_kv-1: K+V
    const int d = threadIdx.x;   // 0..255
    const int64_t p0 = pos_dev ? (int64_t) (*pos_dev) : pos0_host;
    const int64_t pos = p0 + b;
    const int half_rot = rot >> 1;

    __shared__ float red[8];
    __shared__ float y[kHeadDim];

    if (hh < n_head) {
        const size_t qoff = (((size_t) b * n_head + hh) * 2) * kHeadDim + d;
        const float x = qfull[qoff];
        float ss = wave_sum(x * x);
        if ((d & 31) == 0) red[d >> 5] = ss;
        __syncthreads();
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += red[w];
        const float v = x * rsqrtf(tot / (float) kHeadDim + eps) * (1.0f + q_norm[d]);
        y[d] = v;
        __syncthreads();
        float out_v = v;
        if (d < rot) {
            const int pi = (d < half_rot) ? d : (d - half_rot);
            float cs, sn;
            partial_rope_cos_sin(pos, pi, rot, theta, cs, sn);
            out_v = (d < half_rot) ? (v * cs - y[d + half_rot] * sn) : (v * cs + y[d - half_rot] * sn);
        }
        qo[((size_t) b * n_head + hh) * kHeadDim + d] = out_v;
    } else {
        const int h = hh - n_head;
        const size_t koff = ((size_t) b * n_kv + h) * kHeadDim + d;
        const float x = kb[koff];
        float ss = wave_sum(x * x);
        if ((d & 31) == 0) red[d >> 5] = ss;
        __syncthreads();
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += red[w];
        const float v = x * rsqrtf(tot / (float) kHeadDim + eps) * (1.0f + k_norm[d]);
        y[d] = v;
        __syncthreads();
        float kv = v;
        if (d < rot) {
            const int pi = (d < half_rot) ? d : (d - half_rot);
            float cs, sn;
            partial_rope_cos_sin(pos, pi, rot, theta, cs, sn);
            kv = (d < half_rot) ? (v * cs - y[d + half_rot] * sn) : (v * cs + y[d - half_rot] * sn);
        }
        const float vv = vb[koff];
        const int64_t slot = pos % cap;
        const size_t dst_off = ((size_t) slot * n_kv + h) * kHeadDim + d;
        if constexpr (!KV_Q8) {
            k_f16[dst_off] = __half_as_ushort(__float2half_rn(kv));
            v_f16[dst_off] = __half_as_ushort(__float2half_rn(vv));
        } else {
            // PolyStrata Kvq8 layout: codes [cap, n_kv * 256], scales [cap, n_kv * 8] (1 FP16 scale per 32 dims)
            const int blk = d >> 5;
            const int lane = d & 31;
            const float amax_k = wave_max(fabsf(kv));
            const float dk = fminf(amax_k / 127.0f, 65504.0f / 127.0f);
            const float ik = dk > 0.0f ? (1.0f / dk) : 0.0f;
            int qk = __float2int_rn(kv * ik);
            qk = qk > 127 ? 127 : (qk < -127 ? -127 : qk);
            k_q8[dst_off] = (int8_t) qk;

            const float amax_v = wave_max(fabsf(vv));
            const float dv = fminf(amax_v / 127.0f, 65504.0f / 127.0f);
            const float iv = dv > 0.0f ? (1.0f / dv) : 0.0f;
            int qv = __float2int_rn(vv * iv);
            qv = qv > 127 ? 127 : (qv < -127 ? -127 : qv);
            v_q8[dst_off] = (int8_t) qv;

            if (lane == 0) {
                const size_t soff = ((size_t) slot * n_kv + h) * 8 + blk;
                ks_q8[soff] = __half_as_ushort(__float2half_rn(dk));
                vs_q8[soff] = __half_as_ushort(__float2half_rn(dv));
            }
        }
    }
}

// Context K/V prepare & ring store (no Q):
template <bool KV_Q8>
__global__ void __launch_bounds__(kHeadDim)
ctx_kv_ring_store_kernel(const float* kb, const float* vb, const float* __restrict__ k_norm,
                         float eps, int rot, float theta, const int32_t* pos_dev, int64_t pos0_host,
                         int n_kv, int64_t cap,
                         uint16_t* k_f16, uint16_t* v_f16,
                         int8_t* k_q8, uint16_t* ks_q8, int8_t* v_q8, uint16_t* vs_q8) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int64_t p0 = pos_dev ? (int64_t) (*pos_dev) : pos0_host;
    const int64_t pos = p0 + r;
    const int half_rot = rot >> 1;

    __shared__ float red[8];
    __shared__ float y[kHeadDim];
    const size_t koff = ((size_t) r * n_kv + h) * kHeadDim + d;
    const float x = kb[koff];
    float ss = wave_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float v = x * rsqrtf(tot / (float) kHeadDim + eps) * (1.0f + k_norm[d]);
    y[d] = v;
    __syncthreads();
    float kv = v;
    if (d < rot) {
        const int pi = (d < half_rot) ? d : (d - half_rot);
        float cs, sn;
        partial_rope_cos_sin(pos, pi, rot, theta, cs, sn);
        kv = (d < half_rot) ? (v * cs - y[d + half_rot] * sn) : (v * cs + y[d - half_rot] * sn);
    }
    const float vv = vb[koff];
    const int64_t slot = pos % cap;
    const size_t dst_off = ((size_t) slot * n_kv + h) * kHeadDim + d;
    if constexpr (!KV_Q8) {
        k_f16[dst_off] = __half_as_ushort(__float2half_rn(kv));
        v_f16[dst_off] = __half_as_ushort(__float2half_rn(vv));
    } else {
        const int blk = d >> 5;
        const int lane = d & 31;
        const float amax_k = wave_max(fabsf(kv));
        const float dk = fminf(amax_k / 127.0f, 65504.0f / 127.0f);
        const float ik = dk > 0.0f ? (1.0f / dk) : 0.0f;
        int qk = __float2int_rn(kv * ik);
        qk = qk > 127 ? 127 : (qk < -127 ? -127 : qk);
        k_q8[dst_off] = (int8_t) qk;

        const float amax_v = wave_max(fabsf(vv));
        const float dv = fminf(amax_v / 127.0f, 65504.0f / 127.0f);
        const float iv = dv > 0.0f ? (1.0f / dv) : 0.0f;
        int qv = __float2int_rn(vv * iv);
        qv = qv > 127 ? 127 : (qv < -127 ? -127 : qv);
        v_q8[dst_off] = (int8_t) qv;

        if (lane == 0) {
            const size_t soff = ((size_t) slot * n_kv + h) * 8 + blk;
            ks_q8[soff] = __half_as_ushort(__float2half_rn(dk));
            vs_q8[soff] = __half_as_ushort(__float2half_rn(dv));
        }
    }
}

// ---- 10. Portable FP32 ring GQA fallback (HIP & pre-SM80 CUDA; uses same pos_dev + window semantics) ----
template <bool KV_Q8>
__global__ void __launch_bounds__(kHeadDim)
portable_ring_attn_kernel(const float* q, const void* kc, const uint16_t* ks, const void* vc, const uint16_t* vs,
                          const int32_t* pos_dev, int64_t pos0_host, int64_t window, int64_t min_pos, int64_t cap,
                          int n_tokens, int n_head, int n_kv, float scale, const float* gate_q, float* out) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int d = threadIdx.x;   // 0..255
    const int group = n_head / n_kv;
    const int kvh = h / group;
    const int64_t p0 = pos_dev ? (int64_t) (*pos_dev) : pos0_host;
    const int64_t lo = (window > 0) ? max(min_pos, p0 - window + 1) : min_pos;
    const int64_t hi = p0 + n_tokens;

    const float qv = q[((size_t) tok * n_head + h) * kHeadDim + d] * scale;
    __shared__ float red[8];
    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int64_t key = lo; key < hi; ++key) {
        const int64_t slot = key % cap;
        const size_t off = ((size_t) slot * n_kv + kvh) * kHeadDim + d;
        float kv = 0.0f, vv = 0.0f;
        if constexpr (!KV_Q8) {
            kv = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(kc)[off]));
            vv = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(vc)[off]));
        } else {
            const size_t soff = ((size_t) slot * n_kv + kvh) * 8 + (d >> 5);
            const float sk = __half2float(__ushort_as_half(ks[soff]));
            const float sv = __half2float(__ushort_as_half(vs[soff]));
            kv = (float) reinterpret_cast<const int8_t*>(kc)[off] * sk;
            vv = (float) reinterpret_cast<const int8_t*>(vc)[off] * sv;
        }
        float dot = wave_sum(qv * kv);
        if ((d & 31) == 0) red[d >> 5] = dot;
        __syncthreads();
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += red[w];
        const float mnew = fmaxf(m, s);
        const float alpha = (m == -1e30f) ? 0.0f : expf(m - mnew);
        const float p = expf(s - mnew);
        l = fmaf(l, alpha, p);
        acc = fmaf(acc, alpha, p * vv);
        m = mnew;
        __syncthreads();
    }
    float o = l > 0.0f ? (acc / l) : 0.0f;
    const size_t out_i = ((size_t) tok * n_head + h) * kHeadDim + d;
    if (gate_q) {
        const float gv = gate_q[(((size_t) tok * n_head + h) * 2 + 1) * kHeadDim + d];
        o = o / (1.0f + expf(-gv));
    }
    out[out_i] = o;
}

}  // namespace strata::poly::dmtp_ops
