// src/poly/qwen4.cu - CUDA/HIP kernels for Qwen4 (general.architecture == "qwen4exp").
//
// Reference: llama.cpp src/models/qwen4exp.cpp and src/llama-memory-hybrid-idx.cpp.
// Pure CUDA/HIP C++ (no CUDA-only inline PTX) so CUDA and wave32 HIP build identically.
#define STRATA_Q81_FASTMATH_DIV 1
#include "bell.cuh"
#include "qwen4_kernels.hpp"
#include "draft_head_q4.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::poly {
namespace {

constexpr int WARP = 32;
constexpr int kQsaChunk = 64;
constexpr int kIdxRawRing = 32;

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }
inline int grid_div(size_t n, int per) { return (int) ((n + (size_t) per - 1) / (size_t) per); }

void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float q4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// FP32 -> BF16, round to nearest even; a NaN stays a (quiet) NaN
__device__ __forceinline__ uint16_t q4_bf16_rne(float v) {
    const uint32_t u = __float_as_uint(v);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) return (uint16_t) ((u >> 16) | 0x0040u);
    return (uint16_t) ((u + 0x00007fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ int q4_xor_lane_i(int v, int offset) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    if (offset == 1) return __builtin_amdgcn_mov_dpp(v, 0xB1, 0xF, 0xF, false);
    if (offset == 2) return __builtin_amdgcn_mov_dpp(v, 0x4E, 0xF, 0xF, false);
    if (offset == 4) return __builtin_amdgcn_update_dpp(v, v, 0x164, 0xF, 0xF, false);
    if (offset == 8) return __builtin_amdgcn_update_dpp(v, v, 0x168, 0xF, 0xF, false);
    if (offset == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, false);
    return __shfl_xor_sync(0xffffffffu, v, offset, WARP);
#else
    return __shfl_xor_sync(0xffffffffu, v, offset, WARP);
#endif
}

__device__ __forceinline__ float q4_xor_lane_f(float v, int offset) {
    return __int_as_float(q4_xor_lane_i(__float_as_int(v), offset));
}

bool q4_hip_is_wave32() {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    static std::atomic<int> w32[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int v = w32[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        v = (p.warpSize == 32) ? 1 : -1;
        w32[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
#else
    return true;
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    v += q4_xor_lane_f(v, 1);
    v += q4_xor_lane_f(v, 2);
    v += q4_xor_lane_f(v, 4);
    v += q4_xor_lane_f(v, 8);
    v += q4_xor_lane_f(v, 16);
    return v;
#else
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, WARP);
    return v;
#endif
}

__device__ __forceinline__ float warp_max(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    v = fmaxf(v, q4_xor_lane_f(v, 1));
    v = fmaxf(v, q4_xor_lane_f(v, 2));
    v = fmaxf(v, q4_xor_lane_f(v, 4));
    v = fmaxf(v, q4_xor_lane_f(v, 8));
    v = fmaxf(v, q4_xor_lane_f(v, 16));
    return v;
#else
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, WARP));
    return v;
#endif
}

__device__ __forceinline__ float block_sum_128(float v, float* part) {
    const int tid = threadIdx.x;
    const int lane = tid & (WARP - 1);
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    const float tot = part[0] + part[1] + part[2] + part[3];
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float block_sum_256(float v, float* part) {
    const int tid = threadIdx.x;
    const int lane = tid & (WARP - 1);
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

struct QB {   // q8_1 block matching native_quantize_q8_1 (36 bytes)
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "q8_1 block");

struct Q80B {  // GGUF Q8_0 block (34 bytes, 2-byte aligned)
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q80B) == 34 && alignof(Q80B) == 2 && offsetof(Q80B, qs) == 2, "q8_0 block");

struct Q6KB {  // GGUF Q6_K block (210 bytes, 2-byte aligned)
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
static_assert(sizeof(Q6KB) == 210 && alignof(Q6KB) == 2 && offsetof(Q6KB, qh) == 128 &&
              offsetof(Q6KB, scales) == 192 && offsetof(Q6KB, d) == 208, "q6_k block");

struct Q4KB {  // GGUF Q4_K block (144 bytes, 2-byte aligned)
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(Q4KB) == 144 && offsetof(Q4KB, scales) == 4 && offsetof(Q4KB, qs) == 16, "q4_k block");

struct Q5KB {  // GGUF Q5_K block (176 bytes, 2-byte aligned)
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(Q5KB) == 176 && offsetof(Q5KB, scales) == 4 &&
              offsetof(Q5KB, qh) == 16 && offsetof(Q5KB, qs) == 48, "q5_k block");

constexpr int kTypeQ8_0_Id = 8;
constexpr int kTypeQ4_K_Id = 12;
constexpr int kTypeQ5_K_Id = 13;
constexpr int kTypeQ6_K_Id = 14;
constexpr int kTypeBF16_Id = 30;

std::atomic<int> g_gr_fast_override{-1};

int q4_device_sm_count() {
    static const int mp = [] {
        int dev = 0, val = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
        if (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
        return val;
    }();
    return mp;
}

bool q4_device_sm80() {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    static const bool ok = [] {
        int dev = 0, major = 0;
        return cudaGetDevice(&dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               major >= 8;
    }();
    return ok;
#else
    return false;
#endif
}

bool q4_gr_fast_active() noexcept {
    const int ov = g_gr_fast_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_POLY_GR_FAST");
        if (v != nullptr && v[0] != '\0') return v[0] != '0';
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        // Low-SM CUDA GPUs (e.g. 26-SM RTX 5060 Laptop) gain +10.9% on AR with 0-ULP parity;
        // high-SM GPUs (SM >= 64, e.g. 114-SM RTX 4090 D) use GR_FUSED instead (-21% MTP if GR_FAST forced).
        const int sm = q4_device_sm_count();
        return sm > 0 && sm < 64;
#else
        // On AMD RDNA HIP GPUs, inline-quant fence-free GR eliminates 160 __threadfence()+atomics
        // and 80 q4_gr_quant_lo_pdl launches per token (opt-out via STRATA_POLY_GR_FAST=0).
        return true;
#endif
    }();
    return env_on;
}

__device__ __forceinline__ int load_int_b2(const void* x, int i32) {
#if defined(__HIPCC__)
    // RDNA2/3/3.5/4 supports native 2-byte-aligned 32-bit global/flat loads in a single instruction.
    int v;
    __builtin_memcpy(&v, reinterpret_cast<const uint16_t*>(x) + 2 * i32, sizeof(v));
    return v;
#else
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(x);
    return (int) ((uint32_t) x16[2 * i32 + 0] | ((uint32_t) x16[2 * i32 + 1] << 16));
#endif
}

__device__ __forceinline__ void q4_k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

__device__ __forceinline__ float q4_vec_dot_q4k_impl(const int* __restrict__ v, const int* __restrict__ u,
                                                     const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m,
                                                     const half2& dm4, const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1], STRATA_DP4A(v0i, u[2 * i + 0], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1], STRATA_DP4A(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float q4_vec_dot_q5k_impl(const int* __restrict__ vl, const int* __restrict__ vh,
                                                     const int* __restrict__ u, const uint8_t* __restrict__ sc,
                                                     const uint8_t* __restrict__ m, const half2& dm5,
                                                     const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = STRATA_DP4A(v0i, u[2 * i + 0], STRATA_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 0], STRATA_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

// For 4 packed unsigned 6-bit values in [0, 63], returns 4 packed signed int8 values (v - 32).
// Pure bitwise, 0 borrows, identical on CUDA and HIP, bit-exact with __vsubss4(x, 0x20202020).
__device__ __forceinline__ int sub32_u6x4(int x) {
    const uint32_t u = (uint32_t) x ^ 0x20202020u;
    return (int) (u | ((u & 0x20202020u) * 6u));
}

// Quantizes 32 consecutive values held by a full warp into one Q8_1 block.
__device__ __forceinline__ void q8_put(QB* row_q, int elem_idx, float xi) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    row_q[elem_idx >> 5].qs[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) row_q[elem_idx >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

__device__ __forceinline__ void* snap_slot_of(void* snap, size_t stride, unsigned snaps, int row, int snap_fmt) {
    if (!snap || row < 0 || row >= 32 || !((snaps >> row) & 1u)) return nullptr;
    const size_t slot_elems = size_t(__popc(snaps & ((1u << row) - 1u))) * stride;
    const size_t eb = (snap_fmt == 0) ? sizeof(float) : sizeof(uint16_t);
    return static_cast<uint8_t*>(snap) + slot_elems * eb;
}

__device__ __forceinline__ uint16_t q4_snap_pack_bf16(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return (uint16_t) (u >> 16u);
}

__device__ __forceinline__ uint16_t q4_snap_pack_f16(float v, bool& ovf) {
    if (!(v >= -65504.0f && v <= 65504.0f)) {
        ovf = true;
        v = isnan(v) ? 0.0f : (v > 0.0f ? 65504.0f : -65504.0f);
    }
    return __half_as_ushort(__float2half(v));
}

// ---- 1. Fused Gated Residual Kernels ----

template <bool WRITE_PREV, bool QUANT, bool XN_F16 = false>
__global__ void __launch_bounds__(256)
q4_gr_norm_kernel(float* r, const float* block_out,
                  const float* prev_inject, const float* __restrict__ w_norm,
                  float* xn, QB* xq, void* i8m_xq,
                  int n_embd, int hc, int rows, float eps, float* rs,
                  int gr_xn_stride = 0) {
    // rs (optional): each row's inverse RMS, for q4_gr_up_mean_tc_kernel, which then recomputes xn from r; xn may
    // then be nullptr (not written).  The quantized rows are the same bits either way.
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t row_off = ((size_t) t * hc + c) * n_embd;
    const size_t w_off = (size_t) c * n_embd;
    float* r_row = r + row_off;
    float* xn_row = xn ? (xn + row_off) : nullptr;
    const float* wn = w_norm + w_off;

    float gw = 0.0f;
    const float* bo = nullptr;
    if constexpr (WRITE_PREV) {
        gw = 2.0f * q4_sigmoid(prev_inject[(size_t) t * hc + c] / float(hc));
        bo = block_out + (size_t) t * n_embd;
    }

    float ss = 0.0f;
#if defined(__HIPCC__)
    // Specialized n_embd == 2048 register fast path (2 scalar float4s -> zero local/LDS array spill, 32 B LDS!)
    // Handles BOTH !QUANT (with optional inline i8m_quantize4 / XN_F16) AND QUANT (inline 8-lane sub-warp Q8_1!),
    // as well as optional rs != nullptr (keeping 0-ULP bitwise parity between q4_gr_norm_quant and q4_gr_norm_rs_quant).
    if (n_embd == 2048 && (xn_row != nullptr || rs != nullptr) &&
        ((reinterpret_cast<uintptr_t>(r_row) & 15u) == 0u) &&
        (xn_row == nullptr || ((reinterpret_cast<uintptr_t>(xn_row) & 15u) == 0u)) &&
        (i8m_xq == nullptr || ((reinterpret_cast<uintptr_t>(i8m_xq) & 15u) == 0u)) &&
        ((reinterpret_cast<uintptr_t>(wn) & 15u) == 0u) &&
        (!WRITE_PREV || ((reinterpret_cast<uintptr_t>(bo) & 15u) == 0u))) {
        float4* r4 = reinterpret_cast<float4*>(r_row);
        float4* xn4 = reinterpret_cast<float4*>(xn_row);
        const float4* wn4 = reinterpret_cast<const float4*>(wn);
        const float4* bo4 = WRITE_PREV ? reinterpret_cast<const float4*>(bo) : nullptr;
        float4 v0 = r4[tid];
        float4 v1 = r4[tid + 256];
        if constexpr (WRITE_PREV) {
            const float4 b0 = bo4[tid];
            const float4 b1 = bo4[tid + 256];
            v0.x = fmaf(b0.x, gw, v0.x); v0.y = fmaf(b0.y, gw, v0.y);
            v0.z = fmaf(b0.z, gw, v0.z); v0.w = fmaf(b0.w, gw, v0.w);
            v1.x = fmaf(b1.x, gw, v1.x); v1.y = fmaf(b1.y, gw, v1.y);
            v1.z = fmaf(b1.z, gw, v1.z); v1.w = fmaf(b1.w, gw, v1.w);
            if (!QUANT && (i8m_xq || XN_F16)) {
                typedef float q4_nt_f4 __attribute__((ext_vector_type(4)));
                q4_nt_f4* rnt = reinterpret_cast<q4_nt_f4*>(r4);
                __builtin_nontemporal_store(q4_nt_f4{v0.x, v0.y, v0.z, v0.w}, rnt + tid);
                __builtin_nontemporal_store(q4_nt_f4{v1.x, v1.y, v1.z, v1.w}, rnt + tid + 256);
            } else {
                r4[tid] = v0;
                r4[tid + 256] = v1;
            }
        }
        ss = fmaf(v0.x, v0.x, ss); ss = fmaf(v0.y, v0.y, ss);
        ss = fmaf(v0.z, v0.z, ss); ss = fmaf(v0.w, v0.w, ss);
        ss = fmaf(v1.x, v1.x, ss); ss = fmaf(v1.y, v1.y, ss);
        ss = fmaf(v1.z, v1.z, ss); ss = fmaf(v1.w, v1.w, ss);
        const float total_ss = block_sum_256(ss, part);
        const float inv = rsqrtf(total_ss / 2048.0f + eps);
        if (rs && tid == 0) rs[b] = inv;
        const float4 w0 = __ldg(wn4 + tid);
        const float4 w1 = __ldg(wn4 + tid + 256);
        const float4 x0 = make_float4(v0.x * inv * w0.x, v0.y * inv * w0.y, v0.z * inv * w0.z, v0.w * inv * w0.w);
        const float4 x1 = make_float4(v1.x * inv * w1.x, v1.y * inv * w1.y, v1.z * inv * w1.z, v1.w * inv * w1.w);
        if constexpr (XN_F16) {
            // Write compact FP16 gr_xn into i8m_xq (reusing first half of gr_xn_); keep cacheable for MALL hit!
            // Optional gr_xn_stride (e.g. 8224 halves vs 8192) breaks 16 KiB MALL/DRAM set aliasing on gfx1151.
            constexpr float kHMax = 65504.0f;
            const size_t xh_tok_stride = (gr_xn_stride > 0) ? (size_t) gr_xn_stride : (size_t) hc * (size_t) n_embd;
            const size_t xh_off = (size_t) t * xh_tok_stride + (size_t) c * (size_t) n_embd;
            uint2* xh4 = reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(i8m_xq) + xh_off);
            auto pack4 = [&](float4 a) -> uint2 {
                const __half2 h0 = __floats2half2_rn(fminf(fmaxf(a.x, -kHMax), kHMax),
                                                     fminf(fmaxf(a.y, -kHMax), kHMax));
                const __half2 h1 = __floats2half2_rn(fminf(fmaxf(a.z, -kHMax), kHMax),
                                                     fminf(fmaxf(a.w, -kHMax), kHMax));
                uint2 u;
                memcpy(&u.x, &h0, 4);
                memcpy(&u.y, &h1, 4);
                return u;
            };
            xh4[tid] = pack4(x0);
            xh4[tid + 256] = pack4(x1);
            return;
        }
        if (xn4 != nullptr) {
            if (!QUANT && i8m_xq) {
                typedef float q4_nt_f4 __attribute__((ext_vector_type(4)));
                q4_nt_f4* xnt = reinterpret_cast<q4_nt_f4*>(xn4);
                __builtin_nontemporal_store(q4_nt_f4{x0.x, x0.y, x0.z, x0.w}, xnt + tid);
                __builtin_nontemporal_store(q4_nt_f4{x1.x, x1.y, x1.z, x1.w}, xnt + tid + 256);
            } else {
                xn4[tid] = x0;
                xn4[tid + 256] = x1;
            }
        }
        if constexpr (QUANT) {
            // 8-lane sub-warp Q8_1 quantization directly from float4 registers (0-ULP identical to q8_put, 4x coalesced!).
            QB* const xq_row = xq + (size_t) b * 64u;
            const int sl = tid & 7;
            auto emit_q8_4 = [&](float4 x, int blk) {
                float amax = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
                amax = fmaxf(amax, q4_xor_lane_f(amax, 4));
                amax = fmaxf(amax, q4_xor_lane_f(amax, 2));
                amax = fmaxf(amax, q4_xor_lane_f(amax, 1));
                // Match 32-lane warp_sum(16,8,4,2,1) exact FP32 reduction tree across the 32 elements:
                float s0 = x.x, s1 = x.y, s2 = x.z, s3 = x.w;
                s0 += q4_xor_lane_f(s0, 4); s1 += q4_xor_lane_f(s1, 4);
                s2 += q4_xor_lane_f(s2, 4); s3 += q4_xor_lane_f(s3, 4);
                s0 += q4_xor_lane_f(s0, 2); s1 += q4_xor_lane_f(s1, 2);
                s2 += q4_xor_lane_f(s2, 2); s3 += q4_xor_lane_f(s3, 2);
                s0 += q4_xor_lane_f(s0, 1); s1 += q4_xor_lane_f(s1, 1);
                s2 += q4_xor_lane_f(s2, 1); s3 += q4_xor_lane_f(s3, 1);
                const float sum = (s0 + s2) + (s1 + s3);
                const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                const uint32_t q0 = (uint8_t) strata::kernels::q8_1_quant(x.x, d, amax);
                const uint32_t q1 = (uint8_t) strata::kernels::q8_1_quant(x.y, d, amax);
                const uint32_t q2 = (uint8_t) strata::kernels::q8_1_quant(x.z, d, amax);
                const uint32_t q3 = (uint8_t) strata::kernels::q8_1_quant(x.w, d, amax);
                QB* dst = xq_row + blk;
                reinterpret_cast<uint32_t*>(dst->qs)[sl] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                if (sl == 0) dst->ds = strata::kernels::q8_1_ds(d, sum);
            };
            emit_q8_4(x0, tid >> 3);
            emit_q8_4(x1, 32 + (tid >> 3));
            return;
        }
        if (i8m_xq) {
            uint32_t* const q_out = reinterpret_cast<uint32_t*>(i8m_xq);
            float* const d_out = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(i8m_xq) +
                                                          (size_t) rows * (size_t) hc * 2048u);
            float* const ds_out = d_out + (size_t) rows * (size_t) hc * 64u;
            const size_t blk_base = (size_t) b;
            auto emit_i8m4 = [&](float4 x, int i4) {
                float amax = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
                amax = fmaxf(amax, q4_xor_lane_f(amax, 1));
                amax = fmaxf(amax, q4_xor_lane_f(amax, 2));
                amax = fmaxf(amax, q4_xor_lane_f(amax, 4));
                const float d_inv = 127.0f / amax;
                const int c0 = amax == 0.0f ? 0 : (int) roundf(x.x * d_inv);
                const int c1 = amax == 0.0f ? 0 : (int) roundf(x.y * d_inv);
                const int c2 = amax == 0.0f ? 0 : (int) roundf(x.z * d_inv);
                const int c3 = amax == 0.0f ? 0 : (int) roundf(x.w * d_inv);
                int sum = c0 + c1 + c2 + c3;
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                q_out[blk_base * 512u + (size_t) i4] = (uint32_t) (c0 & 255) | ((uint32_t) (c1 & 255) << 8) |
                                                       ((uint32_t) (c2 & 255) << 16) | ((uint32_t) (c3 & 255) << 24);
                if ((tid & 7) == 0) {
                    const float scale = amax == 0.0f ? 0.0f : 1.0f / d_inv;
                    const size_t b_idx = blk_base * 64u + (size_t) (i4 >> 3);
                    d_out[b_idx] = scale;
                    ds_out[b_idx] = scale * (float) sum;
                }
            };
            emit_i8m4(x0, tid);
            emit_i8m4(x1, tid + 256);
        }
        return;
    }
#endif
    (void) i8m_xq;
    (void) rows;
    (void) gr_xn_stride;
    if (n_embd <= 2048) {
        // Cache each thread's up-to-8 elements in registers (eliminates the second DRAM read of r_row).
        float cached[8];
        int k = 0;
        for (int i = tid; i < n_embd; i += 256, ++k) {
            float v = r_row[i];
            if constexpr (WRITE_PREV) {
                v = fmaf(bo[i], gw, v);
                r_row[i] = v;
            }
            cached[k] = v;
            ss = fmaf(v, v, ss);
        }
        const float total_ss = block_sum_256(ss, part);
        const float inv = rsqrtf(total_ss / float(n_embd) + eps);
        if (rs && tid == 0) rs[b] = inv;
        QB* q_base = nullptr;
        if constexpr (QUANT) {
            q_base = xq + ((size_t) t * hc + c) * (n_embd >> 5);
        }
        k = 0;
        for (int i = tid; i < n_embd; i += 256, ++k) {
            const float xi = cached[k] * inv * __ldg(wn + i);
            if (xn) xn_row[i] = xi;
            if constexpr (QUANT) q8_put(q_base, i, xi);
        }
        return;
    }

    for (int i = tid; i < n_embd; i += 256) {
        float v = r_row[i];
        if constexpr (WRITE_PREV) {
            v = fmaf(bo[i], gw, v);
            r_row[i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    const float total_ss = block_sum_256(ss, part);
    const float inv = rsqrtf(total_ss / float(n_embd) + eps);
    if (rs && tid == 0) rs[b] = inv;

    QB* q_base = nullptr;
    if constexpr (QUANT) {
        q_base = xq + ((size_t) t * hc + c) * (n_embd >> 5);
    }
    for (int i = tid; i < n_embd; i += 256) {
        const float xi = r_row[i] * inv * __ldg(wn + i);
        if (xn) xn_row[i] = xi;
        if constexpr (QUANT) q8_put(q_base, i, xi);
    }
}

__global__ void __launch_bounds__(256)
q4_gr_write_kernel(float* r, const float* block_out,
                   const float* inject, int n_embd, int hc) {
    pdl_trigger();
    pdl_wait();
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const float gw = 2.0f * q4_sigmoid(inject[(size_t) t * hc + c] / float(hc));
    float* r_row = r + ((size_t) t * hc + c) * n_embd;
    const float* bo = block_out + (size_t) t * n_embd;
    if ((n_embd & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(r_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(bo) & 15u) == 0u)) {
        const int n4 = n_embd >> 2;
        float4* r4 = reinterpret_cast<float4*>(r_row);
        const float4* bo4 = reinterpret_cast<const float4*>(bo);
        for (int i = threadIdx.x; i < n4; i += 256) {
            float4 v = r4[i];
            const float4 b4 = bo4[i];
            v.x = fmaf(b4.x, gw, v.x);
            v.y = fmaf(b4.y, gw, v.y);
            v.z = fmaf(b4.z, gw, v.z);
            v.w = fmaf(b4.w, gw, v.w);
            r4[i] = v;
        }
        return;
    }
    for (int i = threadIdx.x; i < n_embd; i += 256) {
        r_row[i] = fmaf(bo[i], gw, r_row[i]);
    }
}

template <bool SPLIT, bool QUANT>
__global__ void __launch_bounds__(256)
q4_gr_silu_kernel(const float* __restrict__ in, float* __restrict__ lo, QB* __restrict__ lo_xq,
                  float* __restrict__ inject, int hc_lr, int hc, uint16_t* __restrict__ lob) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float inv_hc = 1.0f / float(hc);
    const float* src = SPLIT ? (in + (size_t) t * (hc_lr + hc)) : (lo + (size_t) t * hc_lr);
    float* dst = lo + (size_t) t * hc_lr;
    QB* q_dst = QUANT ? (lo_xq + (size_t) t * (hc_lr >> 5)) : nullptr;

    if constexpr (SPLIT) {
        if (tid < hc && inject != nullptr) {
            inject[(size_t) t * hc + tid] = src[hc_lr + tid];
        }
    }
    for (int k0 = 0; k0 < hc_lr; k0 += 256) {
        const int k = k0 + tid;
        if (k < hc_lr) {
            const float v = src[k] * inv_hc;
            const float y = v * q4_sigmoid(v);
            dst[k] = y;
            if (lob) lob[(size_t) t * hc_lr + k] = q4_bf16_rne(y);
            if constexpr (QUANT) q8_put(q_dst, k, y);
        }
    }
}

#if !defined(__HIPCC__)
// The HC read's up projection and gate_mean in one pass, for a prompt batch (hc 4): a CTA computes the gate of 128
// tokens x 32 positions d of each of the 4 streams (BF16 mma.sync, FP32 accumulate, K = hc_lr in chunks of 32) and
// reduces it at once with xn recomputed from r (r * inv * w_norm, as q4_gr_norm_kernel computes it), so the
// n x hc_dim FP32 gate is never written.  lob: silu's rows in BF16; wup: the whole up matrix in BF16.
//
// Bound by the latency of the epilogue's r reads (64 KiB a CTA; 128 registers leave no room to hoist them), so r goes
// through shared memory: quarter tiles (64 tokens x 2 streams), double buffered with cp.async in the main loop's
// space, the first half prefetched into L2 while the gate is computed.  Each output sums its streams in ascending
// order, as q4_gr_gate_mean_kernel does.
template <bool QUANT>
__global__ void __launch_bounds__(256, 2)
q4_gr_up_mean_tc_kernel(const uint16_t* __restrict__ lob, const uint16_t* __restrict__ wup, const float* __restrict__ r,
                        const float* __restrict__ rs, const float* __restrict__ w_norm, float* __restrict__ mixed,
                        QB* __restrict__ mixed_xq, int n, int n_embd, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int H = 4, BM = 128, BD = 32, NC = H * BD, KC = 32, KS = 40;   // KS: smem row stride (halves)
    constexpr int RQS = 72;                                                     // r quarter: token stride (floats)
    __shared__ __align__(16) unsigned char sm[2 * (BM + NC) * KS * 2];          // 40 KiB: 2 stages, then 2 r quarters
    static_assert(2 * 64 * RQS * 4 <= (int) sizeof(sm), "r quarters fit in the main loop's space");
    uint16_t* xs = reinterpret_cast<uint16_t*>(sm);                // [2][BM * KS]
    uint16_t* ws = reinterpret_cast<uint16_t*>(sm) + 2 * BM * KS;  // [2][NC * KS]
    float* rq = reinterpret_cast<float*>(sm);                       // [2][64 * RQS]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    const int t0 = blockIdx.y * BM, d0 = blockIdx.x * BD;
    auto cp16 = [](void* s, const void* gp, bool ok) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((uint32_t) __cvta_generic_to_shared(s)),
                     "l"(gp), "r"(ok ? 16 : 0));
    };
    // the epilogue's first half (tokens warp*16 + g: one 128-byte line per token and stream) into L2
    {
        const int tl = tid >> 2, c = tid & 3, t = t0 + (tl >> 3) * 16 + (tl & 7);
        if (t < n) asm volatile("prefetch.global.L2 [%0];" ::"l"(r + ((size_t) t * H + c) * n_embd + d0));
    }
    float acc[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    auto issue = [&](int s, int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {   // x: 128 rows x 4 x 16 B (rows past n read as zero)
            const int u = tid + i * 256, row = u >> 2, part = u & 3, t = t0 + row;
            cp16(xs + s * BM * KS + row * KS + part * 8, lob + (size_t) (t < n ? t : 0) * K + k0 + part * 8, t < n);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {   // w: 128 gate columns (stream c, position d0 + dl) x 4 x 16 B
            const int u = tid + i * 256, col = u >> 2, part = u & 3, c = col / BD, dl = col - c * BD;
            cp16(ws + s * NC * KS + col * KS + part * 8, wup + ((size_t) c * n_embd + d0 + dl) * K + k0 + part * 8, true);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    issue(0, 0);
    int s = 0;
    for (int k0 = 0; k0 < K; k0 += KC) {
        if (k0 + KC < K) {
            issue(s ^ 1, k0 + KC);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const uint16_t* X = xs + s * BM * KS;
        const uint16_t* W = ws + s * NC * KS;
#pragma unroll
        for (int kk = 0; kk < KC; kk += 16) {
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"((uint32_t) __cvta_generic_to_shared(X + (warp * 16 + (lane & 15)) * KS + kk + (lane >> 4) * 8)));
#pragma unroll
            for (int nt = 0; nt < 16; nt += 2) {   // two n tiles: matrices (nt, k lo), (nt, k hi), (nt+1, lo), (nt+1, hi)
                uint32_t b00, b01, b10, b11;
                const int m = lane >> 3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                             : "r"((uint32_t) __cvta_generic_to_shared(W + ((nt + (m >> 1)) * 8 + (lane & 7)) * KS + kk + (m & 1) * 8)));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                             "{%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                             "{%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(acc[nt + 1][0]), "+f"(acc[nt + 1][1]), "+f"(acc[nt + 1][2]), "+f"(acc[nt + 1][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
            }
        }
        __syncthreads();
        s ^= 1;
    }

    // acc[c * 4 + dlt][i * 2 + e]: token warp*16 + g + 8i, d = d0 + dlt*8 + 2q + e; a quad (q) holds one q8 block.
    // r quarter qi = (i, stream pair ch): token tl = warp*8 + g at tl * RQS, stream c = 2ch + cc at cc * 32 floats
    auto issue_r = [&](int qi) {
        const int ih = qi >> 1, ch = qi & 1;
        float* buf = rq + (qi & 1) * 64 * RQS;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = tid + j * 256, row = u >> 3, part = u & 7, tl = row >> 1, cc = row & 1;
            const int t = t0 + (tl >> 3) * 16 + 8 * ih + (tl & 7);
            cp16(buf + tl * RQS + cc * 32 + part * 4, r + ((size_t) (t < n ? t : 0) * H + ch * 2 + cc) * n_embd + d0 + part * 4, t < n);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    issue_r(0);
    issue_r(1);
    const float inv_hc = 1.0f / float(H);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int t = t0 + warp * 16 + g + 8 * i;
        const bool ok = t < n;
        float rsv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (ok) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(rs + (size_t) t * H));
            rsv[0] = v.x, rsv[1] = v.y, rsv[2] = v.z, rsv[3] = v.w;
        }
        float a[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = 0.0f;
#pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
            const int qi = i * 2 + ch;
            if (qi < 3) asm volatile("cp.async.wait_group 1;\n" ::);
            else asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
            const float* buf = rq + (qi & 1) * 64 * RQS + (warp * 8 + g) * RQS;
#pragma unroll
            for (int dlt = 0; dlt < 4; ++dlt) {
                const int d = d0 + dlt * 8 + 2 * q;
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int c = ch * 2 + cc;
                    const float2 rv = *reinterpret_cast<const float2*>(buf + cc * 32 + dlt * 8 + 2 * q);
                    const float2 wv = __ldg(reinterpret_cast<const float2*>(w_norm + (size_t) c * n_embd + d));
                    a[dlt * 2] = fmaf(rv.x * rsv[c] * wv.x, q4_sigmoid(acc[c * 4 + dlt][i * 2]), a[dlt * 2]);
                    a[dlt * 2 + 1] = fmaf(rv.y * rsv[c] * wv.y, q4_sigmoid(acc[c * 4 + dlt][i * 2 + 1]), a[dlt * 2 + 1]);
                }
            }
            __syncthreads();
            if (qi + 2 < 4) issue_r(qi + 2);
        }
        float y[8];
        float amax = 0.0f;
#pragma unroll
        for (int dlt = 0; dlt < 4; ++dlt) {
            const float v0 = a[dlt * 2] * inv_hc, v1 = a[dlt * 2 + 1] * inv_hc;
            y[dlt * 2] = v0, y[dlt * 2 + 1] = v1;
            if (ok) *reinterpret_cast<float2*>(mixed + (size_t) t * n_embd + d0 + dlt * 8 + 2 * q) = make_float2(v0, v1);
            amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
        }
        if constexpr (QUANT) {
            // the block sum in warp_sum's order (block element dlt*8 + 2q + e paired across bit 4, 3, 2, 1, then 0),
            // so the block is native_quantize_q8_1's bytes
            float se[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) se[e] = (y[e] + y[4 + e]) + (y[2 + e] + y[6 + e]);
#pragma unroll
            for (int o = 2; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                se[0] += __shfl_xor_sync(0xffffffffu, se[0], o);
                se[1] += __shfl_xor_sync(0xffffffffu, se[1], o);
            }
            const float sum = se[0] + se[1];
            const float dq = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            // this thread's codes are bytes dlt*8 + 2q + {0,1}; 32-bit word dlt*2 + (q >> 1) takes lanes q&~1 and q|1:
            // the even lane stores the words of dlt 0, 1 and the odd lane those of dlt 2, 3
            uint32_t h[4];
#pragma unroll
            for (int dlt = 0; dlt < 4; ++dlt)
                h[dlt] = (uint32_t) (uint8_t) strata::kernels::q8_1_quant(y[dlt * 2], dq, amax) |
                         ((uint32_t) (uint8_t) strata::kernels::q8_1_quant(y[dlt * 2 + 1], dq, amax) << 8);
            const bool odd = q & 1;
            const uint32_t s0 = __shfl_xor_sync(0xffffffffu, odd ? h[0] : h[2], 1);
            const uint32_t s1 = __shfl_xor_sync(0xffffffffu, odd ? h[1] : h[3], 1);
            if (ok) {
                QB* blk = mixed_xq + (size_t) t * (n_embd >> 5) + (d0 >> 5);
                uint32_t* qw = reinterpret_cast<uint32_t*>(blk->qs);
                const int qp = q >> 1;
                if (!odd) qw[qp] = h[0] | (s0 << 16), qw[2 + qp] = h[1] | (s1 << 16);
                else qw[4 + qp] = s0 | (h[2] << 16), qw[6 + qp] = s1 | (h[3] << 16);
                if (q == 0) blk->ds = strata::kernels::q8_1_ds(dq, sum);
            }
        }
    }
#else
    __trap();   // q4_gr_up_mean_tc() launches it only on sm_80+
#endif
}
#endif

__device__ __forceinline__ float q4_sigmoid_fast(float x) {
#if defined(__HIPCC__)
    return 1.0f / (1.0f + __expf(-x));
#else
    return q4_sigmoid(x);
#endif
}

template <bool QUANT, int HC_FIXED = 0>
__global__ void __launch_bounds__(256)
q4_gr_gate_mean_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                       float* __restrict__ mixed, QB* __restrict__ mixed_xq,
                       int n_embd, int hc) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int H = HC_FIXED > 0 ? HC_FIXED : hc;
    const float inv_hc = 1.0f / float(H);
    const size_t base = (size_t) t * H * n_embd;
    float* out = mixed + (size_t) t * n_embd;
    QB* q_out = QUANT ? (mixed_xq + (size_t) t * (n_embd >> 5)) : nullptr;

    if (!QUANT && HC_FIXED == 4 && (n_embd & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(xn) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
        const int n4 = n_embd >> 2;
        const size_t base4 = base >> 2;
        const float4* xn4 = reinterpret_cast<const float4*>(xn);
        const float4* gate4 = reinterpret_cast<const float4*>(gate);
        float4* out4 = reinterpret_cast<float4*>(out);
        for (int d4 = tid; d4 < n4; d4 += 256) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const size_t idx4 = base4 + (size_t) c * n4 + d4;
                const float4 xv = __ldg(xn4 + idx4);
                const float4 gv = __ldg(gate4 + idx4);
                a0 = fmaf(xv.x, q4_sigmoid_fast(gv.x), a0);
                a1 = fmaf(xv.y, q4_sigmoid_fast(gv.y), a1);
                a2 = fmaf(xv.z, q4_sigmoid_fast(gv.z), a2);
                a3 = fmaf(xv.w, q4_sigmoid_fast(gv.w), a3);
            }
            out4[d4] = make_float4(a0 * inv_hc, a1 * inv_hc, a2 * inv_hc, a3 * inv_hc);
        }
        return;
    }

    for (int d = tid; d < n_embd; d += 256) {
        float acc = 0.0f;
        if constexpr (HC_FIXED > 0) {
#pragma unroll
            for (int c = 0; c < HC_FIXED; ++c) {
                const size_t idx = base + (size_t) c * n_embd + d;
                acc = fmaf(__ldg(xn + idx), q4_sigmoid(__ldg(gate + idx)), acc);
            }
        } else {
            for (int c = 0; c < H; ++c) {
                const size_t idx = base + (size_t) c * n_embd + d;
                acc = fmaf(__ldg(xn + idx), q4_sigmoid(__ldg(gate + idx)), acc);
            }
        }
        const float y = acc * inv_hc;
        out[d] = y;
        if constexpr (QUANT) q8_put(q_out, d, y);
    }
}

// ---- 2. PLE N-gram Engram Kernels ----

__global__ void __launch_bounds__(256)
q4_ple_gate_norm_kernel(const float* __restrict__ ple_k, const float* __restrict__ ple_v,
                        const float* __restrict__ hidden,
                        const float* __restrict__ w_nk, const float* __restrict__ w_nq,
                        const float* __restrict__ w_nc,
                        float* __restrict__ gated, float* __restrict__ conv_in,
                        int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t row_off = ((size_t) t * hc + c) * n_embd;
    const size_t w_off = (size_t) c * n_embd;
    const float* kr = ple_k + row_off;
    const float* hr = hidden + row_off;
    const float* vr = ple_v + (size_t) t * n_embd;

    float ssk = 0.0f, ssq = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float kv = kr[d], hv = hr[d];
        ssk = fmaf(kv, kv, ssk);
        ssq = fmaf(hv, hv, ssq);
    }
    const float inv_k = rsqrtf(block_sum_256(ssk, part) / float(n_embd) + eps);
    const float inv_q = rsqrtf(block_sum_256(ssq, part) / float(n_embd) + eps);

    float dot = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float kn = kr[d] * inv_k * w_nk[w_off + d];
        const float qn = hr[d] * inv_q * w_nq[w_off + d];
        dot = fmaf(kn, qn, dot);
    }
    const float s = block_sum_256(dot, part) / sqrtf(float(n_embd));
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float g = q4_sigmoid(sgn * mag);

    float ssg = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float gv = vr[d] * g;
        gated[row_off + d] = gv;
        ssg = fmaf(gv, gv, ssg);
    }
    const float inv_g = rsqrtf(block_sum_256(ssg, part) / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        conv_in[row_off + d] = gated[row_off + d] * inv_g * w_nc[w_off + d];
    }
}

__device__ __forceinline__ void ple_conv_res_body(const float* __restrict__ conv_in, const float* __restrict__ gated,
                                                  const float* __restrict__ w_conv, float* __restrict__ hist,
                                                  float* __restrict__ hidden, int channels, int conv_k, int dil,
                                                  int rows, void* __restrict__ snap, size_t stride, unsigned snaps,
                                                  int snap_fmt, uint32_t* snap_ovf) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int hlen = (conv_k - 1) * dil;   // 9 for conv_k=4, dil=3
    float h[16];
    float* hc_ptr = hist + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];

    const float* wc = w_conv + (size_t) c * conv_k;
    bool ovf = false;
    for (int t = 0; t < rows; ++t) {
        const size_t idx = (size_t) t * channels + c;
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) {
            sum = fmaf(h[k * dil], wc[k], sum);
        }
        sum = fmaf(x_cur, wc[conv_k - 1], sum);
        const float act = sum * q4_sigmoid(sum);
        hidden[idx] += gated[idx] + act;

        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
        if (void* sp = snap_slot_of(snap, stride, snaps, t, snap_fmt)) {
            if (snap_fmt == 0) {
                float* dst = static_cast<float*>(sp) + (size_t) c * hlen;
                for (int r = 0; r < hlen; ++r) dst[r] = h[r];
            } else {
                uint16_t* dst = static_cast<uint16_t*>(sp) + (size_t) c * hlen;
                for (int r = 0; r < hlen; ++r)
                    dst[r] = (snap_fmt == 1) ? q4_snap_pack_f16(h[r], ovf) : q4_snap_pack_bf16(h[r]);
            }
        }
    }
    if (ovf && snap_ovf) atomicOr(snap_ovf, 1u);
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

__global__ void __launch_bounds__(256)
q4_ple_conv_res_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                       const float* __restrict__ w_conv, float* __restrict__ hist,
                       float* __restrict__ hidden, int channels, int conv_k, int dil, int rows,
                       void* __restrict__ snap, size_t stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf) {
    ple_conv_res_body(conv_in, gated, w_conv, hist, hidden, channels, conv_k, dil, rows, snap, stride, snaps,
                      snap_fmt, snap_ovf);
}

__global__ void __launch_bounds__(256)
q4_ple_conv_res_seqs_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                            const float* __restrict__ w_conv, const SeqStates seqs,
                            float* __restrict__ hidden, int channels, int conv_k, int dil) {
    const int k = blockIdx.y;
    const size_t off = (size_t) seqs.first[k] * channels;
    ple_conv_res_body(conv_in + off, gated + off, w_conv, seqs.state[k], hidden + off,
                      channels, conv_k, dil, seqs.rows[k], seqs.snap[k], 0, seqs.snap[k] ? 1u : 0u,
                      seqs.snap_fmt, seqs.snap_ovf);
}

// Parallel prefill variant (rows >= 32, no snapshots): 2D grid (grid(channels, 256), rows).
__global__ void __launch_bounds__(256)
q4_ple_conv_res_batch_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                             const float* __restrict__ w_conv, const float* __restrict__ hist,
                             float* __restrict__ hidden, int channels, int conv_k, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int t = blockIdx.y;
    const int hlen = (conv_k - 1) * dil;
    const float* wc = w_conv + (size_t) c * conv_k;
    const float* hc_ptr = hist + (size_t) c * hlen;
    float sum = 0.0f;
    for (int k = 0; k < conv_k; ++k) {
        const int p = t - (conv_k - 1 - k) * dil;
        const float x = (p >= 0) ? conv_in[(size_t) p * channels + c] : hc_ptr[hlen + p];
        sum = fmaf(x, wc[k], sum);
    }
    const size_t idx = (size_t) t * channels + c;
    const float act = sum * q4_sigmoid(sum);
    hidden[idx] += gated[idx] + act;
}

__global__ void __launch_bounds__(256)
q4_ple_hist_update_kernel(const float* __restrict__ conv_in, float* __restrict__ hist,
                          int channels, int hlen, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float h[16];
    float* hc_ptr = hist + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) {
        const int p = rows - hlen + r;
        h[r] = (p >= 0) ? conv_in[(size_t) p * channels + c] : hc_ptr[rows + r];
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
// Read-only PLE dilated causal conv1d + SiLU + residual add: never mutates `hist`; stashes `conv_in` into `ro_in`.
__global__ void __launch_bounds__(256)
q4_ple_conv_res_ro_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                          const float* __restrict__ w_conv, const float* __restrict__ hist,
                          float* __restrict__ ro_in, float* __restrict__ hidden,
                          int channels, int conv_k, int dil, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int hlen = (conv_k - 1) * dil;
    float h[16];
    const float* hc_ptr = hist + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];

    const float* wc = w_conv + (size_t) c * conv_k;
    for (int t = 0; t < rows; ++t) {
        const size_t idx = (size_t) t * channels + c;
        const float x_cur = conv_in[idx];
        ro_in[idx] = x_cur;
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) {
            sum = fmaf(h[k * dil], wc[k], sum);
        }
        sum = fmaf(x_cur, wc[conv_k - 1], sum);
        const float act = sum * q4_sigmoid(sum);
        hidden[idx] += gated[idx] + act;

        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
    }
}

__global__ void __launch_bounds__(256)
q4_ple_hist_commit_kernel(const float* __restrict__ ro_in, float* __restrict__ hist,
                          int channels, int hlen, int n_keep, Q4CommitPath path, bool use_path) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float h[16];
    float* hc_ptr = hist + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    for (int step = 0; step < n_keep; ++step) {
        const int row = use_path ? (int) path.idx[step] : step;
        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = ro_in[(size_t) row * channels + c];
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

// Tree-aware read-only PLE dilated causal conv1d + SiLU + residual add (B <= 8).
__global__ void __launch_bounds__(256)
q4_ple_conv_res_ro_tree_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                               const float* __restrict__ w_conv, const float* __restrict__ hist,
                               float* __restrict__ ro_in, float* __restrict__ hidden,
                               const PolyTreeSpec* __restrict__ d_tree,
                               int channels, int conv_k, int dil, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int hlen = (conv_k - 1) * dil;
    float h[16];
    float xv[8];
    const float* hc_ptr = hist + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    for (int t = 0; t < rows; ++t) {
        const size_t idx = (size_t) t * channels + c;
        const float x_cur = conv_in[idx];
        xv[t] = x_cur;
        ro_in[idx] = x_cur;
    }
    const float* wc = w_conv + (size_t) c * conv_k;
    for (int t = 0; t < rows; ++t) {
        const int dep = (int) d_tree->depth[t];
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) {
            const int lag = (conv_k - 1 - k) * dil;
            const float tap = (dep >= lag) ? xv[(int) d_tree->anc[t][dep - lag]] : h[hlen + dep - lag];
            sum = fmaf(tap, wc[k], sum);
        }
        sum = fmaf(xv[t], wc[conv_k - 1], sum);
        const size_t idx = (size_t) t * channels + c;
        const float act = sum * q4_sigmoid(sum);
        hidden[idx] += gated[idx] + act;
    }
}

// Dense tree sel_ids / sel_count builder for short/medium context (pos + rows <= sel_cap).
__global__ void __launch_bounds__(256)
q4_tree_build_dense_sel_kernel(const PolyTreeSpec* __restrict__ d_tree, int32_t* __restrict__ sel_ids,
                               int sel_cap, int32_t* __restrict__ sel_count, long long pos,
                               const long long* __restrict__ at) {
    const int b = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int p0 = (int) (at ? at[0] : pos);
    int32_t* dst = sel_ids + (size_t) b * (size_t) sel_cap;
    for (int k = tid; k < p0; k += 256) dst[k] = k;
    const int dep = (int) d_tree->depth[b];
    if (tid <= dep) {
        dst[p0 + tid] = p0 + (int) d_tree->anc[b][tid];
    }
    if (tid == 0) sel_count[b] = p0 + dep + 1;
}

// Single-launch KV compaction across all attention layers for accepted tree branch path.idx[0..n_keep-1].
// Because pre-order DFS guarantees path.idx[step] >= step, forward copy in step = 1..n_keep-1 is race-free in place.
__global__ void __launch_bounds__(256)
q4_kv_compact_all_layers_kernel(const Q4KvCompactLayer* __restrict__ layers, int kv_mode,
                                int n_kv, int head_dim, size_t q8_rs, size_t nvfp4_row_b, long long pos0, int n_keep,
                                Q4CommitPath path) {
    const Q4KvCompactLayer L = layers[blockIdx.y];
    const int tid = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const size_t stride = (size_t) n_kv * (size_t) head_dim;
    if (kv_mode == 0) {
        // FP16: keys/vals [pos, stride] uint16_t
        if ((size_t) tid >= stride) return;
        uint16_t* kp = static_cast<uint16_t*>(L.k_primary);
        uint16_t* vp = static_cast<uint16_t*>(L.v_primary);
        for (int step = 1; step < n_keep; ++step) {
            const int src = (int) path.idx[step];
            if (src == step) continue;
            kp[(size_t) (pos0 + step) * stride + tid] = kp[(size_t) (pos0 + src) * stride + tid];
            vp[(size_t) (pos0 + step) * stride + tid] = vp[(size_t) (pos0 + src) * stride + tid];
        }
    } else if (kv_mode == 1 || kv_mode == 3) {
        // Q8_0 (or Q4_0's Q8 mirror + Q4 blocks): codes [pos, cs] int8_t, scales [pos, ss] uint16_t
        const size_t cs = q8_rs ? q8_rs : stride;
        const size_t ss = cs >> 5;
        const size_t nb = stride >> 5;
        if ((size_t) tid < stride) {
            int8_t* kc = static_cast<int8_t*>(L.k_primary);
            int8_t* vc = static_cast<int8_t*>(L.v_primary);
            for (int step = 1; step < n_keep; ++step) {
                const int src = (int) path.idx[step];
                if (src == step) continue;
                kc[(size_t) (pos0 + step) * cs + tid] = kc[(size_t) (pos0 + src) * cs + tid];
                vc[(size_t) (pos0 + step) * cs + tid] = vc[(size_t) (pos0 + src) * cs + tid];
            }
        }
        if ((size_t) tid < nb) {
            uint16_t* ks = static_cast<uint16_t*>(L.k_aux);
            uint16_t* vs = static_cast<uint16_t*>(L.v_aux);
            for (int step = 1; step < n_keep; ++step) {
                const int src = (int) path.idx[step];
                if (src == step) continue;
                ks[(size_t) (pos0 + step) * ss + tid] = ks[(size_t) (pos0 + src) * ss + tid];
                vs[(size_t) (pos0 + step) * ss + tid] = vs[(size_t) (pos0 + src) * ss + tid];
            }
            if (kv_mode == 3 && L.k_q4 && L.v_q4) {
                block_q4_0* kq = static_cast<block_q4_0*>(L.k_q4);
                block_q4_0* vq = static_cast<block_q4_0*>(L.v_q4);
                for (int step = 1; step < n_keep; ++step) {
                    const int src = (int) path.idx[step];
                    if (src == step) continue;
                    kq[(size_t) (pos0 + step) * nb + tid] = kq[(size_t) (pos0 + src) * nb + tid];
                    vq[(size_t) (pos0 + step) * nb + tid] = vq[(size_t) (pos0 + src) * nb + tid];
                }
            }
        }
    } else if (kv_mode == 2) {
        // NVFP4: bytes per row computed on host
        const size_t row_b = nvfp4_row_b;
        if ((size_t) tid >= row_b) return;
        uint8_t* kp = static_cast<uint8_t*>(L.k_primary);
        uint8_t* vp = static_cast<uint8_t*>(L.v_primary);
        for (int step = 1; step < n_keep; ++step) {
            const int src = (int) path.idx[step];
            if (src == step) continue;
            kp[(size_t) (pos0 + step) * row_b + tid] = kp[(size_t) (pos0 + src) * row_b + tid];
            vp[(size_t) (pos0 + step) * row_b + tid] = vp[(size_t) (pos0 + src) * row_b + tid];
        }
    }
}

__global__ void __launch_bounds__(256)
q4_compact_rows_f32_kernel(float* __restrict__ buf, size_t row_floats, int n_keep, Q4CommitPath path) {
    const size_t i = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    if (i >= row_floats) return;
    for (int step = 1; step < n_keep; ++step) {
        const int src = (int) path.idx[step];
        if (src == step) continue;
        buf[(size_t) step * row_floats + i] = buf[(size_t) src * row_floats + i];
    }
}
#endif

// ---- 3. QSA Indexer & Sparse GQA Attention Kernels ----

__device__ __forceinline__ void pool_and_rope_block(
        const float* __restrict__ raw_cur, const float* __restrict__ raw_ring,
        const float* __restrict__ w_k_norm, float* __restrict__ dst_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long p_end, long long p0, long long turn_first, const int32_t* block_axis3,
        float eps, float* s_vec, float* s_part) {
    const int d = threadIdx.x;
    float sum = 0.0f;
    for (int k = 0; k < idx_block; ++k) {
        const long long pk = p_end - (idx_block - 1 - k);
        const float* src = (pk >= p0)
            ? (raw_cur + (size_t) (pk - p0) * idx_dim)
            : (raw_ring + (size_t) (pk & (kIdxRawRing - 1)) * idx_dim);
        sum += src[d];
    }
    const float m = sum * (1.0f / float(idx_block));
    float ss = m * m;
    const int lane = d & 31, warp = d >> 5;
    ss = warp_sum(ss);
    if (lane == 0) s_part[warp] = ss;
    __syncthreads();
    const int n_warps = idx_dim >> 5;
    float total_ss = 0.0f;
    for (int w = 0; w < n_warps; ++w) total_ss += s_part[w];
    const float inv = rsqrtf(total_ss / float(idx_dim) + eps);
    s_vec[d] = m * inv * w_k_norm[d];
    __syncthreads();

    const int half = n_rot >> 1;
    if (d < half) {
        const float rp = block_axis3 ? float(block_axis3[(d % sections) % 3]) : float(turn_first);
        const float theta = rp * powf(theta_scale, float(d));
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = s_vec[d], x1 = s_vec[d + half];
        dst_pool[d] = x0 * c - x1 * s;
        dst_pool[d + half] = x0 * s + x1 * c;
    } else if (d >= n_rot) {
        dst_pool[d] = s_vec[d];
    }
}

// Small batch (rows <= kIdxRawRing - idx_block): pools completed blocks and writes raw keys to ring in one race-free launch.
__global__ void q4_idx_store_pool_small_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        float* __restrict__ idx_raw_ring, float* __restrict__ idx_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long pos, long long turn0, float eps, const long long* __restrict__ at,
        const int32_t* __restrict__ block_axes) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    const long long p0 = at ? at[0] : pos;
    const long long t0 = at ? at[1] : turn0;
    const long long p = p0 + t;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = t0 + t - (idx_block - 1);
        const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
        pool_and_rope_block(idx_kraw, idx_raw_ring, w_k_norm, idx_pool + (size_t) b * idx_dim,
                            idx_dim, idx_block, n_rot, theta_scale, sections,
                            p, p0, turn_first, ax, eps, s_vec, s_part);
    }
    idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
}

// Large batch (rows > 12): step 1 pools completed blocks without writing ring; step 2 saves tail to ring.
__global__ void q4_idx_pool_only_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const float* __restrict__ idx_raw_ring, float* __restrict__ idx_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long pos, long long turn0, float eps, const int32_t* __restrict__ block_axes) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const long long p = pos + t;
    if (p % idx_block != idx_block - 1) return;
    const long long b = p / idx_block;
    const long long turn_first = turn0 + t - (idx_block - 1);
    const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
    pool_and_rope_block(idx_kraw, idx_raw_ring, w_k_norm, idx_pool + (size_t) b * idx_dim,
                        idx_dim, idx_block, n_rot, theta_scale, sections,
                        p, pos, turn_first, ax, eps, s_vec, s_part);
}

__global__ void q4_idx_save_tail_kernel(
        const float* __restrict__ idx_kraw, float* __restrict__ idx_raw_ring,
        int idx_dim, int idx_block, long long pos, int rows) {
    const int d = threadIdx.x;
    const int keep = rows < (idx_block - 1) ? rows : (idx_block - 1);
    const int first = rows - keep;
    for (int t = first; t < rows; ++t) {
        const long long p = pos + t;
        idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
    }
}

__global__ void q4_idx_store_pool_seqs_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const Q4IdxSeqs seqs, const long long* __restrict__ at,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections, float eps) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int r = blockIdx.x;
    const int d = threadIdx.x;
    const long long p = at[2 * r];
    const long long trn = at[2 * r + 1];
    float* ring = seqs.raw_ring[r];
    // Walk back to the first row of this sequence's contiguous segment so pool_and_rope_block reads all
    // in-flight rows from read-only idx_kraw (zero race with sibling blocks writing raw_ring).
    int r0 = r;
    while (r0 > 0 && seqs.raw_ring[r0 - 1] == ring) --r0;
    const long long p0 = at[2 * r0];
    const float* raw_cur = idx_kraw + (size_t) r0 * idx_dim;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = trn - (idx_block - 1);
        pool_and_rope_block(raw_cur, ring, w_k_norm, seqs.pool[r] + (size_t) b * idx_dim,
                            idx_dim, idx_block, n_rot, theta_scale, sections,
                            p, p0, turn_first, nullptr, eps, s_vec, s_part);
    }
    ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) r * idx_dim + d];
}

// Warp-per-block indexer scoring: score[t, b] = (1/sqrt(idx_dim)) * sum_h relu(q[t, h] . pool[b]).
__global__ void __launch_bounds__(256)
q4_qsa_score_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                    float* __restrict__ score, int score_stride, int max_blocks,
                    int idx_heads, int idx_dim, int idx_block, long long pos,
                    const long long* __restrict__ at) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp;
    const int t = blockIdx.y;
    if (b >= max_blocks) return;

    const long long p = (at ? at[0] : pos) + t;
    const long long nv = (p + 1) / idx_block;
    if (b >= nv) {
        if (lane == 0) score[(size_t) t * score_stride + b] = -INFINITY;
        return;
    }

    const float* kb = idx_pool + (size_t) b * idx_dim;
    const float* qt = idx_q + (size_t) t * idx_heads * idx_dim;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    float total = 0.0f;
    if (idx_dim == 128) {
        const float4 k4 = *reinterpret_cast<const float4*>(kb + lane * 4);
        for (int h = 0; h < idx_heads; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + h * 128 + lane * 4);
            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    } else {
        for (int h = 0; h < idx_heads; ++h) {
            const float* qh = qt + (size_t) h * idx_dim;
            float d = 0.0f;
            for (int i = lane; i < idx_dim; i += WARP) d = fmaf(kb[i], qh[i], d);
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    }
    if (lane == 0) score[(size_t) t * score_stride + b] = total * inv_sqrt_d;
}

// The same scores for a batch of rows, idx_dim 128 (Qwen4's indexer): a CTA scores 32 rows against 64 pooled blocks
// from shared memory, a thread two rows by four blocks, so a block's 512 bytes are read from memory once a CTA instead
// of once a row. A head's dot product is the 32 four-term partials q4_qsa_score_kernel's lanes form, added in the
// order of its warp_sum (the lane 16 apart first, then 8, 4, 2, 1): the partials are taken in bit-reversed lane order
// and merged as a binary counter merges, so each sum pairs the same two values, and the scores have the same bits.
constexpr int kScT = 32, kScB = 64;
__device__ __forceinline__ int sc_swz(int r, int l) { return ((l ^ r) & 31) * 4; }   // a row's quad l in shared memory

__global__ void __launch_bounds__(256)
q4_qsa_score_tiled_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                          float* __restrict__ score, int score_stride, int max_blocks, int rows, int idx_heads,
                          int idx_dim, int idx_block, long long pos, const long long* __restrict__ at) {
    __shared__ __align__(16) float sk[kScB][128];
    __shared__ __align__(16) float sq[kScT][128];
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int b0 = blockIdx.x * kScB, t0 = blockIdx.y * kScT;
    const long long p0 = at ? at[0] : pos;
    // the pooled blocks this CTA can see: none past the last row's
    const long long nv_last = (p0 + min(t0 + kScT, rows)) / idx_block;
    for (int i = tid; i < kScB * 32; i += 256) {
        const int r = i >> 5, l = i & 31;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (b0 + r < max_blocks && b0 + r < nv_last)
            v = *reinterpret_cast<const float4*>(idx_pool + (size_t) (b0 + r) * 128 + l * 4);
        *reinterpret_cast<float4*>(&sk[r][sc_swz(r, l)]) = v;
    }
    float total[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int c = 0; c < 4; ++c) total[a][c] = 0.0f;

    for (int h = 0; h < idx_heads; ++h) {
        __syncthreads();
        for (int i = tid; i < kScT * 32; i += 256) {
            const int r = i >> 5, l = i & 31;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t0 + r < rows)
                v = *reinterpret_cast<const float4*>(idx_q + ((size_t) (t0 + r) * idx_heads + h) * 128 + l * 4);
            *reinterpret_cast<float4*>(&sq[r][sc_swz(r, l)]) = v;
        }
        __syncthreads();
        float st[2][4][5];   // a binary counter's partial sums, by level
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int l = ((j & 1) << 4) | ((j & 2) << 2) | (j & 4) | ((j & 8) >> 2) | ((j & 16) >> 4);
            float4 qv[2], kv[4];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                const int r = ty + 16 * a;
                qv[a] = *reinterpret_cast<const float4*>(&sq[r][sc_swz(r, l)]);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int r = tx + 16 * c;
                kv[c] = *reinterpret_cast<const float4*>(&sk[r][sc_swz(r, l)]);
            }
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float4 k4 = kv[c], q4 = qv[a];
                    float v = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                    int lvl = 0;
#pragma unroll
                    for (; lvl < 5 && ((j >> lvl) & 1); ++lvl) v = st[a][c][lvl] + v;
                    if (lvl < 5) st[a][c][lvl] = v;
                    else total[a][c] += (v > 0.0f ? v : 0.0f);
                }
        }
    }
    const float inv_sqrt_d = rsqrtf(float(idx_dim));   // the argument, not 128.0f: a constant folds to other bits
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int t = t0 + ty + 16 * a;
        if (t >= rows) continue;
        const long long nv = (p0 + t + 1) / idx_block;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int b = b0 + tx + 16 * c;
            if (b >= max_blocks) continue;
            score[(size_t) t * score_stride + b] = b >= nv ? -INFINITY : total[a][c] * inv_sqrt_d;
        }
    }
}

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// 4-pass 8-bit radix top-k over complete blocks [0, nv), emitting selected cells in ascending order + tail cells.
__global__ void __launch_bounds__(256)
q4_qsa_topk_kernel(const float* __restrict__ score, int score_stride,
                   int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                   int top_blocks, int idx_block, long long pos, const long long* __restrict__ at) {
    __shared__ int hist[256];
    __shared__ int s_a[256], s_b[256];
    __shared__ int s_digit, s_above;

    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * sel_cap;

    if (nv <= top_blocks) {
        if (tid == 0) sel_count[qi] = n_kv;
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + (size_t) qi * score_stride;
    const int per = (nv + 255) / 256;
    const int b0 = tid * per;
    const int b1 = (b0 + per < nv) ? (b0 + per) : nv;

    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int b = b0; b < b1; ++b) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= top_blocks) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    int gt = 0, eq = 0;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = order_key(sc[b]);
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
    }
    s_a[tid] = gt;
    s_b[tid] = eq;
    __syncthreads();
    if (tid == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < 256; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag;
            s_b[i] = ae;
            ag += g;
            ae += e;
        }
    }
    __syncthreads();
    int my_eq = eq_budget - s_b[tid];
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel_blocks = gt + my_eq;
    __syncthreads();
    s_a[tid] = sel_blocks;
    __syncthreads();
    if (tid == 0) {
        int a = 0;
        for (int i = 0; i < 256; ++i) {
            const int c = s_a[i];
            s_a[i] = a;
            a += c;
        }
    }
    __syncthreads();
    int wpos = s_a[tid] * idx_block;
    int eq_left = my_eq;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        } else if (k == thr && eq_left > 0) {
            --eq_left;
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        }
    }
    if (tid < n_tail) {
        out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    }
    if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}

// The same selection as q4_qsa_topk_kernel, with coalesced reads: the four histogram passes take the scores 256 apart
// (a count does not depend on the order it is made in), and one pass writes the selection in rounds of 256 consecutive
// blocks, ranked by a prefix count over the CTA (a warp's ballot, then the warps before it). Blocks above the threshold
// are taken, and of those equal to it the lowest-numbered, as the per-thread ranges of the other kernel take them.
__global__ void __launch_bounds__(256)
q4_qsa_topk_coal_kernel(const float* __restrict__ score, int score_stride,
                        int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                        int top_blocks, int idx_block, long long pos, const long long* __restrict__ at,
                        uint32_t* __restrict__ sel_mask, int mask_words) {
    __shared__ int hist[256];
    __shared__ int s_digit, s_above;
    __shared__ int s_wg[8], s_we[8];

    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids ? (sel_ids + (size_t) qi * sel_cap) : nullptr;
    uint32_t* mask = (sel_mask && mask_words > 0) ? (sel_mask + (size_t) qi * (size_t) mask_words) : nullptr;

    if (nv <= top_blocks) {
        if (sel_count && tid == 0) sel_count[qi] = n_kv;
        if (out) {
            for (int j = tid; j < n_kv; j += 256) out[j] = j;
        }
        if (mask) {
            const int total_bits = nv + (n_tail > 0 ? 1 : 0);
            for (int w = tid; w < mask_words; w += 256) {
                const int b0 = w << 5;
                uint32_t v = 0u;
                if (b0 + 32 <= total_bits) {
                    v = 0xffffffffu;
                } else if (b0 < total_bits) {
                    v = (1u << (total_bits - b0)) - 1u;
                }
                mask[w] = v;
            }
        }
        return;
    }

    const float* sc = score + (size_t) qi * score_stride;
    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int b = tid; b < nv; b += 256) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= top_blocks) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    const unsigned lt = (1u << lane) - 1u;
    const int tail_w = nv >> 5;
    const uint32_t tail_bit = (n_tail > 0) ? (1u << (nv & 31)) : 0u;
    int eq_seen = 0, written = 0;
    for (int base = 0; base < nv; base += 256) {
        const int b = base + tid;
        const uint32_t k = b < nv ? order_key(sc[b]) : 0u;
        const bool g = b < nv && k > thr;
        const bool e = b < nv && k == thr;
        const unsigned me = __ballot_sync(0xffffffffu, e);
        if (lane == 0) s_we[warp] = __popc(me);
        __syncthreads();
        int e_before = eq_seen, e_round = 0;
        for (int w = 0; w < 8; ++w) {
            e_before += w < warp ? s_we[w] : 0;
            e_round += s_we[w];
        }
        const bool sel = g || (e && e_before + __popc(me & lt) < eq_budget);
        const unsigned ms = __ballot_sync(0xffffffffu, sel);
        if (mask && lane == 0) {
            const int w = (base >> 5) + warp;
            if (w < mask_words) {
                uint32_t mw = ms;
                if (tail_bit != 0u && w == tail_w) mw |= tail_bit;
                mask[w] = mw;
            }
        }
        if (out) {
            if (lane == 0) s_wg[warp] = __popc(ms);
            __syncthreads();
            int s_before = written, s_round = 0;
            for (int w = 0; w < 8; ++w) {
                s_before += w < warp ? s_wg[w] : 0;
                s_round += s_wg[w];
            }
            if (sel) {
                int wpos = (s_before + __popc(ms & lt)) * idx_block;
                for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
            }
            written += s_round;
        }
        eq_seen += e_round;
        __syncthreads();   // s_we / s_wg are rewritten next round
    }
    if (mask) {
        const int zero_start = ((nv + 255) >> 8) * 8;
        for (int w = zero_start + tid; w < mask_words; w += 256) mask[w] = 0u;
        if (n_tail > 0 && (nv & 255) == 0 && tid == 0 && tail_w < mask_words) {
            mask[tail_w] = 1u;
        }
    }
    if (out && tid < n_tail) {
        out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    }
    if (sel_count && tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}

// Sparse GQA KV loaders (FP16 or Q8_0).
template <bool IS_Q8>
__device__ __forceinline__ void load_k8(const uint16_t* keys, Kvq8 kq8, size_t row, int kvh, int n_kv,
                                        int dim, int d0, float* out8) {
    if constexpr (IS_Q8) {
        const size_t cs = kq8.rs ? kq8.rs : (size_t) n_kv * dim;
        const size_t ss = cs >> 5;
        const int8_t* cp = kq8.codes + row * cs + (size_t) kvh * dim + d0;
        const float sc = __half2float(__ushort_as_half(kq8.scales[row * ss + (size_t) kvh * (dim >> 5) + (d0 >> 5)]));
        const uint2 raw = *reinterpret_cast<const uint2*>(cp);
        const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = float(b[j]) * sc;
    } else {
        const uint16_t* kp = keys + row * (size_t) (n_kv * dim) + (size_t) kvh * dim + d0;
        const uint4 raw = *reinterpret_cast<const uint4*>(kp);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            out8[2 * j] = f.x;
            out8[2 * j + 1] = f.y;
        }
    }
}

template <bool IS_Q8>
__device__ __forceinline__ float load_v1(const uint16_t* vals, Kvq8 vq8, size_t row, int kvh, int n_kv,
                                         int dim, int d) {
    if constexpr (IS_Q8) {
        const size_t cs = vq8.rs ? vq8.rs : (size_t) n_kv * dim;
        const size_t ss = cs >> 5;
        const int8_t code = vq8.codes[row * cs + (size_t) kvh * dim + d];
        const float sc = __half2float(__ushort_as_half(vq8.scales[row * ss + (size_t) kvh * (dim >> 5) + (d >> 5)]));
        return float(code) * sc;
    } else {
        return __half2float(__ushort_as_half(vals[row * (size_t) (n_kv * dim) + (size_t) kvh * dim + d]));
    }
}

// Split-K chunked sparse GQA decode kernel: grid = (n_chunks, n_kv, rows), block = 256.
template <bool IS_Q8, int G_MAX>
__global__ void __launch_bounds__(256)
q4_qsa_attend_split_kernel(const float* __restrict__ q, const uint16_t* __restrict__ keys,
                           const uint16_t* __restrict__ vals, Kvq8 kq8, Kvq8 vq8,
                           const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                           float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
                           int n_chunks, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ int scell[kQsaChunk];

    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi = blockIdx.z;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];
    const int c0 = chunk * kQsaChunk;
    const int n_here = min(kQsaChunk, n_ids - c0);

    const size_t ml_base = ((size_t) qi * n_head + (size_t) kvh * G) * n_chunks + chunk;
    if (n_here <= 0) {
        if (tid < G) {
            part_m[ml_base + (size_t) tid * n_chunks] = -FLT_MAX;
            part_l[ml_base + (size_t) tid * n_chunks] = 0.0f;
        }
        return;
    }

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < kQsaChunk) {
        int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
        if (cell >= 0 && ring > 0) cell %= ring;
        scell[tid] = cell;
    }
    __syncthreads();

    // Phase 1: scores (8 warps across cells; 32 lanes read 8 consecutive dims = 256 dims coalesced).
    for (int c = warp; c < n_here; c += 8) {
        const size_t row = (size_t) scell[c];
        float dot[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
        for (int d0 = lane * 8; d0 < dim; d0 += 256) {
            float k8[8];
            load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            }
        }
        for (int h = 0; h < G; ++h) {
            const float s = warp_sum(dot[h]);
            if (lane == 0) sp[h][c] = s * scale;
        }
    }
    __syncthreads();

    // Phase 2: chunk softmax (1 warp per query head), writing transposed spt[c][h] for float4 broadcast in Phase 3.
    for (int h = warp; h < G; h += 8) {
        const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
        const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
        const float m = warp_max(fmaxf(s0, s1));
        const float w0 = (lane < n_here) ? expf(s0 - m) : 0.0f;
        const float w1 = (lane + 32 < n_here) ? expf(s1 - m) : 0.0f;
        const float l = warp_sum(w0 + w1);
        if (lane < n_here) spt[lane][h] = w0;
        if (lane + 32 < n_here) spt[lane + 32][h] = w1;
        if (lane == 0) {
            part_m[ml_base + (size_t) h * n_chunks] = m;
            part_l[ml_base + (size_t) h * n_chunks] = l;
        }
    }
    __syncthreads();

    // Phase 3: weighted V sum (1 thread per output dim d, float4 broadcast of probabilities across heads).
    if (tid < dim) {
        float acc[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
            if ((G & 3) == 0) {
                const float4* p4 = reinterpret_cast<const float4*>(&spt[c][0]);
#pragma unroll
                for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                    if (g4 * 4 < G) {
                        const float4 w = p4[g4];
                        acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                        acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                        acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                        acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                    }
                }
            } else {
                for (int h = 0; h < G; ++h) acc[h] = fmaf(spt[c][h], v, acc[h]);
            }
        }
        for (int h = 0; h < G; ++h) {
            const size_t slot = ((size_t) qi * n_head + (size_t) kvh * G + h) * n_chunks + chunk;
            part_acc[slot * dim + tid] = acc[h];
        }
    }
}

// Merge partial chunks: grid = (n_head, rows), block = 256.
__global__ void __launch_bounds__(256)
q4_qsa_merge_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                    const float* __restrict__ part_l, float* __restrict__ out,
                    int n_chunks, int dim, int n_head) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= dim) return;
    const size_t base = ((size_t) qi * n_head + h) * n_chunks;

    float m_max = -FLT_MAX;
    for (int k = 0; k < n_chunks; ++k) {
        const float mk = part_m[base + k];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float lk = part_l[base + k];
        if (lk > 0.0f) {
            const float alpha = expf(part_m[base + k] - m_max);
            l_sum = fmaf(lk, alpha, l_sum);
            acc = fmaf(part_acc[(base + k) * dim + d], alpha, acc);
        }
    }
    out[((size_t) qi * n_head + h) * dim + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// Single-pass batched sparse GQA kernel for prefill (rows > 16): grid = (n_kv, rows), block = 256.
// G8: exactly eight query heads a KV head (Qwen4), the instance with the register path below.
template <bool IS_Q8, int G_MAX, bool G8 = false>
__global__ void __launch_bounds__(256)
q4_qsa_attend_batch_kernel(const float* __restrict__ q, const uint16_t* __restrict__ keys,
                           const uint16_t* __restrict__ vals, Kvq8 kq8, Kvq8 vq8,
                           const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                           float* __restrict__ out, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];  // the chunk's weights by key, for float4 reads in the V sum
    __shared__ int scell[kQsaChunk];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int kvh = blockIdx.x;
    const int qi = blockIdx.y;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < G) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    // Eight query heads a KV head (Qwen4): each lane keeps its eight dimensions of the eight queries in registers
    // instead of reading them from shared memory for every key, and the eight dot products are summed across the warp
    // in one transposed reduction (9 shuffles instead of 40). The pairs added are the ones warp_sum() adds (xor 16, 8,
    // 4, 2, 1), so every score has the same bits.
    static_assert(!G8 || G_MAX == 8, "G8 is the eight-head instance");
    constexpr bool g8 = G8;
    float qr[8][8];
    if constexpr (g8) {
        const int d0 = lane * 8;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) qr[h][j] = (d0 < dim) ? sq[h][d0 + j] : 0.0f;
        }
    }

    for (int c0 = 0; c0 < n_ids; c0 += kQsaChunk) {
        const int n_here = min(kQsaChunk, n_ids - c0);
        if (tid < kQsaChunk) {
            int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
            if (cell >= 0 && ring > 0) cell %= ring;
            scell[tid] = cell;
        }
        __syncthreads();

        if constexpr (g8) {
            for (int c = warp; c < n_here; c += 8) {
                const size_t row = (size_t) scell[c];
                float dot[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) dot[h] = 0.0f;
                const int d0 = lane * 8;
                if (d0 < dim) {
                    float k8[8];
                    load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        dot[h] += k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                                  k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
                    }
                }
                const bool b16 = (lane & 16) != 0;
                float r4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float keep = b16 ? dot[j + 4] : dot[j];
                    const float send = b16 ? dot[j] : dot[j + 4];
                    r4[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16, WARP);
                }
                const bool b8 = (lane & 8) != 0;
                float r2[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float keep = b8 ? r4[j + 2] : r4[j];
                    const float send = b8 ? r4[j] : r4[j + 2];
                    r2[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8, WARP);
                }
                const bool b4 = (lane & 4) != 0;
                float t = (b4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, b4 ? r2[0] : r2[1], 4, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 2, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 1, WARP);
                if ((lane & 3) == 0) sp[(b4 ? 1 : 0) + (b8 ? 2 : 0) + (b16 ? 4 : 0)][c] = t * scale;
            }
        } else
        for (int c = warp; c < n_here; c += 8) {
            const size_t row = (size_t) scell[c];
            float dot[G_MAX];
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
            for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                float k8[8];
                load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                    dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
            }
            for (int h = 0; h < G; ++h) {
                const float s = warp_sum(dot[h]);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old > -FLT_MAX * 0.5f) ? expf(m_old - m_new) : 0.0f;
            const float w0 = (lane < n_here) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            __syncwarp();
            if (lane < n_here) sp[h][lane] = w0, spt[lane][h] = w0;
            if (lane + 32 < n_here) sp[h][lane + 32] = w1, spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            if constexpr (g8) {
                for (int c = 0; c < n_here; ++c) {
                    const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
                    const float4 wa = *reinterpret_cast<const float4*>(&spt[c][0]);
                    const float4 wb = *reinterpret_cast<const float4*>(&spt[c][4]);
                    acc[0] = fmaf(wa.x, v, acc[0]);
                    acc[1] = fmaf(wa.y, v, acc[1]);
                    acc[2] = fmaf(wa.z, v, acc[2]);
                    acc[3] = fmaf(wa.w, v, acc[3]);
                    acc[4] = fmaf(wb.x, v, acc[4]);
                    acc[5] = fmaf(wb.y, v, acc[5]);
                    acc[6] = fmaf(wb.z, v, acc[6]);
                    acc[7] = fmaf(wb.w, v, acc[7]);
                }
            } else {
                for (int c = 0; c < n_here; ++c) {
                    const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (tid < dim) {
        float* o_base = out + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            o_base[(size_t) h * dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
        }
    }
}

// ---- 4. MTP (blk.40) Input Fusion Kernel ----

__global__ void __launch_bounds__(256)
q4_mtp_eh_concat_kernel(const float* __restrict__ e, const float* __restrict__ h,
                        const float* __restrict__ w_enorm, const float* __restrict__ w_hnorm,
                        float* __restrict__ eh_in, int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const float* er = e + (size_t) t * n_embd;
    const float* hr = h + ((size_t) t * hc + c) * n_embd;
    const float* wh = w_hnorm + (size_t) c * n_embd;
    float* dst = eh_in + ((size_t) t * hc + c) * (size_t) (2 * n_embd);

    float sse = 0.0f, ssh = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float ev = er[d], hv = hr[d];
        sse = fmaf(ev, ev, sse);
        ssh = fmaf(hv, hv, ssh);
    }
    const float inv_e = rsqrtf(block_sum_256(sse, part) / float(n_embd) + eps);
    const float inv_h = rsqrtf(block_sum_256(ssh, part) / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        dst[d] = er[d] * inv_e * w_enorm[d];
        dst[n_embd + d] = hr[d] * inv_h * wh[d];
    }
}

__global__ void __launch_bounds__(256)
q4_split_2d_kernel(const float* __restrict__ in, float* __restrict__ out_a, float* __restrict__ out_b,
                   int na, int nb, int rows) {
    const int width = na + nb;
    const size_t total = (size_t) rows * width;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = (int) (idx / width);
    const int c = (int) (idx - (size_t) r * width);
    const float v = in[idx];
    if (c < na) out_a[(size_t) r * na + c] = v;
    else out_b[(size_t) r * nb + (c - na)] = v;
}

// ---- 5. Fused GDN Decode Kernels ----

// Fused conv4+SiLU + Q/K L2 norm + alpha/beta gates directly from strided qkv_gate & beta_alpha.
// Grid: (conv_heads + 1[, n_seq]) blocks, Block: s_dim (128) threads.
__device__ __forceinline__ void q4_gdn_conv_l2_gates_body(
        const float* qkv_gate, const float* beta_alpha, const float* __restrict__ conv_w, float* past,
        float* qkv_out, float* alpha_out, float* beta_out, const float* __restrict__ dt, const float* __restrict__ a,
        int s_dim, int k_heads, int v_heads, int rows, float eps,
        void* snap_past, size_t stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf) {
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = blockIdx.x;
    const int d = threadIdx.x;

    if (b == conv_heads) {
        // Compute decay (alpha_out) and update share (beta_out) directly from [rows, 2 * v_heads] beta_alpha.
        const int total = rows * v_heads;
        for (int at = d; at < total; at += blockDim.x) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            const float* ba = beta_alpha + (size_t) t * (size_t) (2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            beta_out[at] = q4_sigmoid(raw_b);
        }
        return;
    }

    __shared__ float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);
    const int c = b * s_dim + d;
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = 1.0f / sqrtf(float(s_dim));

    const float* wc = conv_w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* st = past + (size_t) c * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    bool ovf = false;
    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[(size_t) t * qg_stride + c];
        const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (void* sp = snap_slot_of(snap_past, stride, snaps, t, snap_fmt)) {
            if (snap_fmt == 0) {
                float* dst = static_cast<float*>(sp) + (size_t) c * 3;
                dst[0] = s0;
                dst[1] = s1;
                dst[2] = s2;
            } else {
                uint16_t* dst = static_cast<uint16_t*>(sp) + (size_t) c * 3;
                dst[0] = (snap_fmt == 1) ? q4_snap_pack_f16(s0, ovf) : q4_snap_pack_bf16(s0);
                dst[1] = (snap_fmt == 1) ? q4_snap_pack_f16(s1, ovf) : q4_snap_pack_bf16(s1);
                dst[2] = (snap_fmt == 1) ? q4_snap_pack_f16(s2, ovf) : q4_snap_pack_bf16(s2);
            }
        }
        float y = sum * q4_sigmoid(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part);
            y = y / sqrtf(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[(size_t) t * conv_dim + c] = y;
    }
    if (ovf && snap_ovf) atomicOr(snap_ovf, 1u);
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

__global__ void __launch_bounds__(128)
q4_gdn_conv_l2_gates_kernel(const float* qkv_gate, const float* beta_alpha,
                            const float* __restrict__ conv_w, float* past,
                            float* qkv_out, float* alpha_out, float* beta_out,
                            const float* __restrict__ dt, const float* __restrict__ a,
                            int s_dim, int k_heads, int v_heads, int rows, float eps,
                            void* snap_past, size_t stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf) {
    pdl_trigger();
    pdl_wait();
    q4_gdn_conv_l2_gates_body(qkv_gate, beta_alpha, conv_w, past, qkv_out, alpha_out, beta_out, dt, a,
                              s_dim, k_heads, v_heads, rows, eps, snap_past, stride, snaps, snap_fmt, snap_ovf);
}

__global__ void __launch_bounds__(128)
q4_gdn_conv_l2_gates_seqs_kernel(const float* qkv_gate, const float* beta_alpha,
                                 const float* __restrict__ conv_w, const SeqStates seqs,
                                 float* qkv_out, float* alpha_out, float* beta_out,
                                 const float* __restrict__ dt, const float* __restrict__ a,
                                 int s_dim, int k_heads, int v_heads, float eps) {
    pdl_trigger();
    pdl_wait();
    const int k = blockIdx.y;
    const size_t row0 = (size_t) seqs.first[k];
    const int seq_rows = seqs.rows[k];
    const size_t conv_dim = (size_t) (2 * k_heads + v_heads) * s_dim;
    const size_t qg_stride = conv_dim + (size_t) v_heads * s_dim;
    q4_gdn_conv_l2_gates_body(qkv_gate + row0 * qg_stride, beta_alpha + row0 * (size_t) (2 * v_heads),
                              conv_w, seqs.state[k], qkv_out + row0 * conv_dim,
                              alpha_out + row0 * (size_t) v_heads, beta_out + row0 * (size_t) v_heads,
                              dt, a, s_dim, k_heads, v_heads, seq_rows, eps,
                              seqs.snap[k], 0, seqs.snap[k] ? 1u : 0u, seqs.snap_fmt, seqs.snap_ovf);
}

// Register-resident double-buffered GDN state update (exact same state layout & math as poly gdn_state_reg_kernel).
template <int PER>
__device__ __forceinline__ void q4_gdn_state_reg_body(
        const float* qkv, const float* decay, const float* share, float* s, float* out,
        int dim, int n_head, int k_heads, int rows, void* snap, size_t stride, unsigned snaps,
        int snap_fmt, uint32_t* snap_ovf) {
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = blockIdx.x / per_head, hk = h % k_heads;
    const int j = (blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * k_heads;
    const size_t d_inner = (size_t) dim * n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * dim + j) * dim;
    float* col = s + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + (size_t) row * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[(size_t) hk * dim + lane + k * WARP];
            kk[k] = x[keys + (size_t) hk * dim + lane + k * WARP];
        }
        v = x[2 * keys + (size_t) h * dim + j];
        dc = decay[(size_t) row * n_head + h];
        sh = share[(size_t) row * n_head + h];
    };
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    bool ovf = false;
    for (int row = 0; row < rows; ++row) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
        void* m = snap_slot_of(snap, stride, snaps, row, snap_fmt);
        float* mf = (m && snap_fmt == 0) ? (static_cast<float*>(m) + mine) : nullptr;
        uint16_t* mh = (m && snap_fmt != 0) ? (static_cast<uint16_t*>(m) + mine) : nullptr;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = lane + k * WARP;
            const float nv = fmaf(da, c[k], ka[k] * delta);
            c[k] = nv;
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
            if (mf) __stcs(mf + i, nv);
            else if (mh) __stcs(mh + i, (snap_fmt == 1) ? q4_snap_pack_f16(nv, ovf) : q4_snap_pack_bf16(nv));
#else
            if (mf) mf[i] = nv;
            else if (mh) mh[i] = (snap_fmt == 1) ? q4_snap_pack_f16(nv, ovf) : q4_snap_pack_bf16(nv);
#endif
            o = fmaf(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[(size_t) row * d_inner + (size_t) h * dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb;
        da = db;
        sa = sb;
    }
    if (ovf && snap_ovf) atomicOr(snap_ovf, 1u);
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * WARP] = c[k];
}

template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_kernel(const float* qkv, const float* decay,
                        const float* share, float* s, float* out,
                        int dim, int n_head, int k_heads, int rows,
                        void* snap, size_t stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf) {
    pdl_trigger();
    pdl_wait();
    q4_gdn_state_reg_body<PER>(qkv, decay, share, s, out, dim, n_head, k_heads, rows, snap, stride, snaps,
                               snap_fmt, snap_ovf);
}

template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_seqs_kernel(const float* qkv, const float* decay,
                             const float* share, const SeqStates seqs, float* out,
                             int dim, int n_head, int k_heads) {
    pdl_trigger();
    pdl_wait();
    const int k = blockIdx.y;
    const size_t row0 = (size_t) seqs.first[k];
    const size_t row_n = (2 * (size_t) k_heads + n_head) * dim;
    const size_t d_inner = (size_t) dim * n_head;
    q4_gdn_state_reg_body<PER>(qkv + row0 * row_n, decay + row0 * (size_t) n_head, share + row0 * (size_t) n_head,
                               seqs.state[k], out + row0 * d_inner, dim, n_head, k_heads, seqs.rows[k],
                               seqs.snap[k], 0, seqs.snap[k] ? 1u : 0u, seqs.snap_fmt, seqs.snap_ovf);
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
// Read-only fused GDN conv4+SiLU + Q/K L2 norm + alpha/beta gates: never mutates `past`; stashes raw inputs
// (`ro_raw_qkv`) alongside `qkv_out`/`alpha_out`/`beta_out` for single-launch commit in keep().
__global__ void __launch_bounds__(128)
q4_gdn_conv_l2_gates_ro_kernel(const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
                               const float* __restrict__ conv_w, const float* __restrict__ past,
                               float* __restrict__ ro_raw_qkv, float* __restrict__ qkv_out,
                               float* __restrict__ alpha_out, float* __restrict__ beta_out,
                               const float* __restrict__ dt, const float* __restrict__ a,
                               int s_dim, int k_heads, int v_heads, int rows, float eps) {
    pdl_trigger();
    pdl_wait();
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = (int) blockIdx.x;
    const int d = (int) threadIdx.x;

    if (b == conv_heads) {
        const int total = rows * v_heads;
        for (int at = d; at < total; at += (int) blockDim.x) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            const float* ba = beta_alpha + (size_t) t * (size_t) (2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            beta_out[at] = q4_sigmoid(raw_b);
        }
        return;
    }

    __shared__ float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);
    const int c = b * s_dim + d;
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = 1.0f / sqrtf(float(s_dim));

    const float* wc = conv_w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const float* st = past + (size_t) c * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[(size_t) t * qg_stride + c];
        ro_raw_qkv[(size_t) t * conv_dim + c] = v;
        const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1;
        s1 = s2;
        s2 = v;
        float y = sum * q4_sigmoid(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part);
            y = y / sqrtf(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[(size_t) t * conv_dim + c] = y;
    }
}

// Read-only register-resident GDN state update: 0-ULP identical outputs to q4_gdn_state_reg_kernel,
// but performs zero DRAM writes to live state `s` or snapshots.
template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_ro_kernel(const float* __restrict__ qkv, const float* __restrict__ decay,
                           const float* __restrict__ share, const float* __restrict__ s,
                           float* __restrict__ out, int dim, int n_head, int k_heads, int rows) {
    pdl_trigger();
    pdl_wait();
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = (int) blockIdx.x / per_head, hk = h % k_heads;
    const int j = ((int) blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = (int) threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * k_heads;
    const size_t d_inner = (size_t) dim * n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * dim + j) * dim;
    const float* col = s + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + (size_t) row * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[(size_t) hk * dim + lane + k * WARP];
            kk[k] = x[keys + (size_t) hk * dim + lane + k * WARP];
        }
        v = x[2 * keys + (size_t) h * dim + j];
        dc = decay[(size_t) row * n_head + h];
        sh = share[(size_t) row * n_head + h];
    };
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const float nv = fmaf(da, c[k], ka[k] * delta);
            c[k] = nv;
            o = fmaf(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[(size_t) row * d_inner + (size_t) h * dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb;
        da = db;
        sa = sb;
    }
}

// Single-launch commit of ALL GDN layers' `state` and conv `past` for `n_keep` accepted tokens
// (linear rows 0..n_keep-1 when !use_path, or path.idx[0..n_keep-1] when use_path).
template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_commit_all_layers_kernel(const Q4GdnRoLayer* __restrict__ layers,
                                int dim, int n_head, int k_heads, int n_keep,
                                int state_blocks, Q4CommitPath path, bool use_path) {
    const Q4GdnRoLayer info = layers[blockIdx.y];
    const int bx = (int) blockIdx.x;
    if (bx >= state_blocks) {
        const int conv_heads = 2 * k_heads + n_head;
        const int conv_dim = conv_heads * dim;
        const int cb = bx - state_blocks;
        if (cb >= conv_heads) return;
        const int c = cb * dim + (int) threadIdx.x;
        float* st = info.past + (size_t) c * 3;
        float s0 = st[0], s1 = st[1], s2 = st[2];
        for (int step = 0; step < n_keep; ++step) {
            const int row = use_path ? (int) path.idx[step] : step;
            const float v = info.raw_qkv[(size_t) row * conv_dim + c];
            s0 = s1;
            s1 = s2;
            s2 = v;
        }
        st[0] = s0;
        st[1] = s1;
        st[2] = s2;
        return;
    }
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = bx / per_head, hk = h % k_heads;
    const int j = (bx % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = (int) threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * k_heads;
    const size_t d_inner = (size_t) dim * n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * dim + j) * dim;
    float* col = info.state + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    for (int step = 0; step < n_keep; ++step) {
        const int row = use_path ? (int) path.idx[step] : step;
        const float* x = info.qkv + (size_t) row * row_n;
        float ka[PER];
#pragma unroll
        for (int k = 0; k < PER; ++k) ka[k] = x[keys + (size_t) hk * dim + lane + k * WARP];
        const float va = x[2 * keys + (size_t) h * dim + j];
        const float da = info.alpha[(size_t) row * n_head + h];
        const float sa = info.beta[(size_t) row * n_head + h];
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
#pragma unroll
        for (int k = 0; k < PER; ++k) c[k] = fmaf(da, c[k], ka[k] * delta);
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * WARP] = c[k];
}

// Tree-aware read-only fused GDN conv4+SiLU + Q/K L2 norm + alpha/beta gates (B <= 8).
__global__ void __launch_bounds__(128)
q4_gdn_conv_l2_gates_ro_tree_kernel(const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
                                    const float* __restrict__ conv_w, const float* __restrict__ past,
                                    float* __restrict__ ro_raw_qkv, float* __restrict__ qkv_out,
                                    float* __restrict__ alpha_out, float* __restrict__ beta_out,
                                    const float* __restrict__ dt, const float* __restrict__ a,
                                    const PolyTreeSpec* __restrict__ d_tree,
                                    int s_dim, int k_heads, int v_heads, int rows, float eps) {
    pdl_trigger();
    pdl_wait();
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = (int) blockIdx.x;
    const int d = (int) threadIdx.x;

    if (b == conv_heads) {
        const int total = rows * v_heads;
        for (int at = d; at < total; at += (int) blockDim.x) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            const float* ba = beta_alpha + (size_t) t * (size_t) (2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            beta_out[at] = q4_sigmoid(raw_b);
        }
        return;
    }

    __shared__ float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);
    const int c = b * s_dim + d;
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = 1.0f / sqrtf(float(s_dim));

    const float* wc = conv_w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const float* st = past + (size_t) c * 3;
    const float st0 = st[0], st1 = st[1], st2 = st[2];

    float vr[8];
    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[(size_t) t * qg_stride + c];
        vr[t] = v;
        ro_raw_qkv[(size_t) t * conv_dim + c] = v;
    }

    for (int t = 0; t < rows; ++t) {
        const int8_t a0 = d_tree->gdn_anc[t][0];
        const int8_t a1 = d_tree->gdn_anc[t][1];
        const int8_t a2 = d_tree->gdn_anc[t][2];
        const float x0 = (a0 >= 0) ? vr[a0] : (a0 == -3 ? st0 : (a0 == -2 ? st1 : st2));
        const float x1 = (a1 >= 0) ? vr[a1] : (a1 == -2 ? st1 : st2);
        const float x2 = (a2 >= 0) ? vr[a2] : st2;
        const float sum = x0 * w0 + x1 * w1 + x2 * w2 + vr[t] * w3;
        float y = sum * q4_sigmoid(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part);
            y = y / sqrtf(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[(size_t) t * conv_dim + c] = y;
    }
}

// Tree-aware read-only register-resident GDN state update (B <= 8 pre-order DFS tree).
// Uses 6 KiB static SMEM for thread-private branch checkpoints (up to 3 branching nodes for B<=8; zero barriers!).
template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_ro_tree_kernel(const float* __restrict__ qkv, const float* __restrict__ decay,
                                const float* __restrict__ share, const float* __restrict__ s,
                                float* __restrict__ out, const PolyTreeSpec* __restrict__ d_tree,
                                int dim, int n_head, int k_heads, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ float s_branch_c[3][PER][128];
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = (int) blockIdx.x / per_head, hk = h % k_heads;
    const int j = ((int) blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = (int) threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * k_heads;
    const size_t d_inner = (size_t) dim * n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * dim + j) * dim;
    const float* col = s + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    const bool is_tree = (d_tree != nullptr && !d_tree->is_linear);
    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + (size_t) row * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[(size_t) hk * dim + lane + k * WARP];
            kk[k] = x[keys + (size_t) hk * dim + lane + k * WARP];
        }
        v = x[2 * keys + (size_t) h * dim + j];
        dc = decay[(size_t) row * n_head + h];
        sh = share[(size_t) row * n_head + h];
    };
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {
        if (is_tree && row > 0) {
            const int par = (int) d_tree->parent[row];
            if (par != row - 1) {
                const int slot = (int) d_tree->branch_slot[par];
#pragma unroll
                for (int k = 0; k < PER; ++k) c[k] = s_branch_c[slot][k][threadIdx.x];
            }
        }
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const float nv = fmaf(da, c[k], ka[k] * delta);
            c[k] = nv;
            o = fmaf(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[(size_t) row * d_inner + (size_t) h * dim + j] = o;
        if (is_tree) {
            const int bslot = (int) d_tree->branch_slot[row];
            if (bslot >= 0) {
#pragma unroll
                for (int k = 0; k < PER; ++k) s_branch_c[bslot][k][threadIdx.x] = c[k];
            }
        }
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb;
        da = db;
        sa = sb;
    }
}
#endif

// Fused per-head RMSNorm + strided sigmoid(z) gate + optional Q8_1 quantization directly into out_xq for B.wo.
// Grid: rows * v_heads, Block: s_dim (128 = 4 full warps).
template <bool QUANT>
__global__ void __launch_bounds__(128)
q4_gdn_out_sigmoid_quant_kernel(float* out, const float* qkv_gate,
                                const float* __restrict__ o_norm, QB* out_xq,
                                int s_dim, int v_heads, int conv_dim, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[4];
    const int bh = blockIdx.x;
    const int t = bh / v_heads;
    const int h = bh - t * v_heads;
    const int d = threadIdx.x;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);

    const size_t at = (size_t) bh * s_dim + d;
    const float o = out[at];
    const float os = block_sum_128(o * o, part);
    const float z = qkv_gate[(size_t) t * qg_stride + (size_t) conv_dim + (size_t) h * s_dim + d];
    const float y = o / sqrtf(os / float(s_dim) + eps) * o_norm[d] * q4_sigmoid(z);
    out[at] = y;
    if constexpr (QUANT) {
        QB* q_row = out_xq + (size_t) t * (d_inner >> 5);
        q8_put(q_row, h * s_dim + d, y);
    }
}

// ---- 6. CUDA/HIP Fused MoE & GR Acceleration Kernels ----

__global__ void __launch_bounds__(256)
q4_swiglu_clamp_q8_1_kernel(const float* gate, const float* up,
                            QB* q8, int n, float limit) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t idx = (size_t) blockIdx.y * (size_t) n + (size_t) i;
    const float g = fminf(gate[idx], limit);
    const float u = fminf(fmaxf(up[idx], -limit), limit);
    const float h = g / (1.0f + expf(-g)) * u;
    q8_put(q8 + (size_t) blockIdx.y * (size_t) (n >> 5), i, h);
}

// ---- 6B. Fused GR Down(+Inject) + SiLU(/hc) + Q8_1 Quantization ----

template <int MAX_T, bool QUANT>
__device__ __forceinline__ void gr_down_epilogue(float (&acc)[MAX_T], int r, int hc_lr, int hc, int rows,
                                                 float* __restrict__ lo, QB* __restrict__ lo_xq,
                                                 float* __restrict__ inject, unsigned* __restrict__ q8_cnt) {
    // Match native_mmvq's exact reduction order: sum warps 1..3 into warp 0 per lane FIRST, then warp_sum across lanes.
    // This makes Q8_0 and Q6_K down projections bit-for-bit identical to native_mmvq.
    __shared__ float part[3][MAX_T][32];
    __shared__ float s_out[MAX_T];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp > 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) part[warp - 1][t][lane] = acc[t];
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                float v = acc[t];
                v += part[0][t][lane];
                v += part[1][t][lane];
                v += part[2][t][lane];
                v = warp_sum(v);
                if (lane == 0) s_out[t] = v;
            }
        }
    }
    __syncthreads();

    if (r >= hc_lr) {
        if (tid < rows && inject != nullptr) {
            inject[(size_t) tid * hc + (r - hc_lr)] = s_out[tid];
        }
        return;
    }

    const float inv_hc = 1.0f / float(hc);
    if (tid < rows) {
        const float v = s_out[tid] * inv_hc;
        lo[(size_t) tid * hc_lr + r] = v * q4_sigmoid(v);
    }

    if constexpr (QUANT) {
        __shared__ int is_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned* c = q8_cnt + (r >> 5);
            is_last = (atomicAdd(c, 1u) == 31u) ? 1 : 0;
            if (is_last) atomicExch(c, 0u);
        }
        __syncthreads();
        if (!is_last) return;
        __threadfence();
        const int g0 = r & ~31;
        for (int t = warp; t < rows; t += 4) {
            const float y = *reinterpret_cast<const volatile float*>(lo + (size_t) t * hc_lr + g0 + lane);
            q8_put(lo_xq + (size_t) t * (hc_lr >> 5), g0 + lane, y);
        }
    }
}

template <int MAX_T>
__device__ __forceinline__ void row_dot(const Q80B* w, int r, const QB* xn_xq,
                                        int hc_dim, int rows, float (&acc)[MAX_T]) {
    const int tid = threadIdx.x;
    const int nb = hc_dim >> 5;
    const Q80B* wrow = w + (size_t) r * nb;

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    // gfx1151 fast path: 2-block full-128b load-ahead per thread (for nb==256: 4 x global_load_b128 in flight!).
    if (nb == 256) {
        struct __attribute__((packed, aligned(2))) U4A2 { uint4 v; };
        using GPtr = const uint8_t __attribute__((address_space(1))) *;
        GPtr p0 = (GPtr) (wrow + tid);
        GPtr p1 = (GPtr) (wrow + tid + 128);
        const float dw0 = __half2float(*reinterpret_cast<const half __attribute__((address_space(1))) *>(p0));
        const uint4 c0a = reinterpret_cast<const U4A2 __attribute__((address_space(1))) *>(p0 + 2)->v;
        const uint4 c0b = reinterpret_cast<const U4A2 __attribute__((address_space(1))) *>(p0 + 18)->v;
        const float dw1 = __half2float(*reinterpret_cast<const half __attribute__((address_space(1))) *>(p1));
        const uint4 c1a = reinterpret_cast<const U4A2 __attribute__((address_space(1))) *>(p1 + 2)->v;
        const uint4 c1b = reinterpret_cast<const U4A2 __attribute__((address_space(1))) *>(p1 + 18)->v;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const QB* xb0 = xn_xq + (size_t) t * 256u + tid;
                const QB* xb1 = xb0 + 128;
                const int* x0 = reinterpret_cast<const int*>(xb0->qs);
                const int* x1 = reinterpret_cast<const int*>(xb1->qs);
                int s0 = STRATA_DP4A((int) c0a.x, x0[0], 0);
                s0 = STRATA_DP4A((int) c0a.y, x0[1], s0);
                s0 = STRATA_DP4A((int) c0a.z, x0[2], s0);
                s0 = STRATA_DP4A((int) c0a.w, x0[3], s0);
                s0 = STRATA_DP4A((int) c0b.x, x0[4], s0);
                s0 = STRATA_DP4A((int) c0b.y, x0[5], s0);
                s0 = STRATA_DP4A((int) c0b.z, x0[6], s0);
                s0 = STRATA_DP4A((int) c0b.w, x0[7], s0);
                int s1 = STRATA_DP4A((int) c1a.x, x1[0], 0);
                s1 = STRATA_DP4A((int) c1a.y, x1[1], s1);
                s1 = STRATA_DP4A((int) c1a.z, x1[2], s1);
                s1 = STRATA_DP4A((int) c1a.w, x1[3], s1);
                s1 = STRATA_DP4A((int) c1b.x, x1[4], s1);
                s1 = STRATA_DP4A((int) c1b.y, x1[5], s1);
                s1 = STRATA_DP4A((int) c1b.z, x1[6], s1);
                s1 = STRATA_DP4A((int) c1b.w, x1[7], s1);
                acc[t] = fmaf(dw1 * __low2float(xb1->ds), float(s1), dw0 * __low2float(xb0->ds) * float(s0));
            }
        }
        return;
    }
#endif

    const int n_pairs = nb << 2;  // 4 VDR=2 pairs per Q8_0 block (exact small_q8_dot layout)
    for (int p = tid; p < n_pairs; p += 128) {
        const int b = p >> 2;
        const int iqs = (p & 3) << 1;
        const Q80B* wb = wrow + b;
        const int v0 = load_int_b2(wb->qs, iqs);
        const int v1 = load_int_b2(wb->qs, iqs + 1);
        const float dw = __half2float(wb->d);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const QB* xb = xn_xq + (size_t) t * nb + b;
                const int* xqs = reinterpret_cast<const int*>(xb->qs);
                int sumi = STRATA_DP4A(v0, xqs[iqs], 0);
                sumi = STRATA_DP4A(v1, xqs[iqs + 1], sumi);
                acc[t] += dw * __low2float(xb->ds) * float(sumi);
            }
        }
    }
}


#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
// CUDA sm_80+ Split-K INT8 Tensor Core (m16n8k32) Q8_0 GR down(+inject) Stage 1:
// 16 output rows x (8 * NTILES) tokens per CTA, 4 warps = 128 threads, coalesced 4-block double-buffered SMEM staging.
// Writes partial sums to `part[((col * split_k + sk) * n_out) + row]` for deterministic Stage 2 reduce+SiLU+Q8_1.
template <int NTILES>
__global__ void __launch_bounds__(128, 2)
q4_gr_down_q8_mma_splitk_kernel(const Q80B* __restrict__ w, const QB* __restrict__ xn_xq,
                                float* __restrict__ part,
                                int n_out, int hc_dim, int rows, int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ alignas(16) uint16_t w_s[2][16][4 * 17];
    __shared__ float s_red[4][16][NTILES * 8];

    pdl_wait();

    const int tid = int(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = int(blockIdx.x) * 16;
    const int sk = int(blockIdx.y);
    const int nb = hc_dim >> 5;
    const int chunk_kb = nb / split_k;
    const int k_start = sk * chunk_kb;
    const int k_end = k_start + chunk_kb;

    const int r_ld = tid >> 3;
    const int l8 = tid & 7;
    const int rr_ld = min(row0 + r_ld, n_out - 1);
    auto stage4 = [&](int kb0, int st) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(w + (size_t) rr_ld * (size_t) nb + (size_t) kb0);
        uint16_t* dst = w_s[st][r_ld];
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[i * 8 + l8] = src[i * 8 + l8];
        if (l8 < 4) dst[64 + l8] = src[64 + l8];
    };

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    if (k_start < k_end) {
        stage4(k_start, 0);
        __syncthreads();
    }

    int step = 0;
    for (int kb0 = k_start; kb0 < k_end; kb0 += 4, ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const Q80B* ba = reinterpret_cast<const Q80B*>(w_s[cur][g] + wp * 17);
        const Q80B* bb = reinterpret_cast<const Q80B*>(w_s[cur][g + 8] + wp * 17);
        const uint32_t a0 = uint32_t(load_int_b2(ba->qs, t));
        const uint32_t a2 = uint32_t(load_int_b2(ba->qs, 4 + t));
        const uint32_t a1 = uint32_t(load_int_b2(bb->qs, t));
        const uint32_t a3 = uint32_t(load_int_b2(bb->qs, 4 + t));
        const float da = __half2float(ba->d);
        const float db = __half2float(bb->d);

        if (kb0 + 4 < k_end) stage4(kb0 + 4, nxt);

        const int kbx = kb0 + wp;
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int cb = nt * 8;
            const int cg = cb + g;
            const QB* xg = cg < rows ? (xn_xq + (size_t) cg * (size_t) nb + (size_t) kbx) : nullptr;
            const uint32_t b0 = xg ? reinterpret_cast<const uint32_t*>(xg->qs)[t] : 0u;
            const uint32_t b1 = xg ? reinterpret_cast<const uint32_t*>(xg->qs)[4 + t] : 0u;
            int d[4];
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
            const int c0 = min(cb + 2 * t, rows - 1);
            const int c1 = min(cb + 2 * t + 1, rows - 1);
            const float dx0 = __low2float(xn_xq[(size_t) c0 * (size_t) nb + (size_t) kbx].ds);
            const float dx1 = __low2float(xn_xq[(size_t) c1 * (size_t) nb + (size_t) kbx].ds);
            acc[nt][0] = fmaf(da * dx0, float(d[0]), acc[nt][0]);
            acc[nt][1] = fmaf(da * dx1, float(d[1]), acc[nt][1]);
            acc[nt][2] = fmaf(db * dx0, float(d[2]), acc[nt][2]);
            acc[nt][3] = fmaf(db * dx1, float(d[3]), acc[nt][3]);
        }

        if (kb0 + 4 < k_end) __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int cb = nt * 8;
        s_red[wp][g][cb + 2 * t] = acc[nt][0];
        s_red[wp][g][cb + 2 * t + 1] = acc[nt][1];
        s_red[wp][g + 8][cb + 2 * t] = acc[nt][2];
        s_red[wp][g + 8][cb + 2 * t + 1] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * rows; idx += 128) {
        const int r = idx & 15;
        const int col = idx >> 4;
        const int gr = row0 + r;
        if (gr < n_out) {
            const float s = (s_red[0][r][col] + s_red[1][r][col]) + (s_red[2][r][col] + s_red[3][r][col]);
            part[((size_t) col * (size_t) split_k + (size_t) sk) * (size_t) n_out + (size_t) gr] = s;
        }
    }
    pdl_trigger();
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) w; (void) xn_xq; (void) part; (void) n_out; (void) hc_dim; (void) rows; (void) split_k;
#endif
}

// Stage 2: deterministic Split-K reduction + SiLU(/hc) + inline Q8_1 quantization of lo (+ inject write).
// 1 warp (32 threads) per 32-row Q8_1 block (plus 1 optional warp for inject rows [hc_lr..hc_lr+hc-1]).
template <bool QUANT>
__global__ void __launch_bounds__(32)
q4_gr_down_reduce_silu_q8_kernel(const float* __restrict__ part,
                                 float* __restrict__ lo, QB* __restrict__ lo_xq,
                                 float* __restrict__ inject,
                                 int n_out, int hc_lr, int hc, int split_k) {
    pdl_trigger();
    pdl_wait();
    const int blk = int(blockIdx.x);
    const int col = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int n_lo_blks = hc_lr >> 5;
    const float* pbase = part + (size_t) col * (size_t) split_k * (size_t) n_out;

    if (blk >= n_lo_blks) {
        if (lane < hc && inject != nullptr) {
            const int gr = hc_lr + lane;
            float s = 0.0f;
            for (int sk = 0; sk < split_k; ++sk) s += pbase[(size_t) sk * (size_t) n_out + (size_t) gr];
            inject[(size_t) col * (size_t) hc + (size_t) lane] = s;
        }
        return;
    }

    const int gr = (blk << 5) + lane;
    float s = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) s += pbase[(size_t) sk * (size_t) n_out + (size_t) gr];
    const float v = s * (1.0f / float(hc));
    const float y = v * q4_sigmoid(v);
    lo[(size_t) col * (size_t) hc_lr + (size_t) gr] = y;
    if constexpr (QUANT) {
        q8_put(lo_xq + (size_t) col * (size_t) n_lo_blks, gr, y);
    }
}
#endif

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_q8_kernel(const Q80B* __restrict__ w, const QB* xn_xq,
                     float* lo, QB* lo_xq,
                     float* inject, unsigned* q8_cnt,
                     int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    float acc[MAX_T] = {};
    row_dot(w, r, xn_xq, hc_dim, rows, acc);
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

template <int MAX_T>
__device__ __forceinline__ void row_dot(const Q6KB* w, int r, const QB* xn_xq,
                                        int hc_dim, int rows, float (&acc)[MAX_T]) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb256 = hc_dim >> 8;
    const int nb_q8 = hc_dim >> 5;
    const Q6KB* wrow = w + (size_t) r * nb256;
    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int q_lane = lane & 7;
    const int qh_i = 8 * (lane >> 4) + q_lane;

    for (int kbx = warp; kbx < nb256; kbx += 4) {
        const Q6KB* wb = wrow + kbx;
        const int vl = load_int_b2(wb->ql, lane);
        const int vh = load_int_b2(wb->qh, qh_i) >> vh_shift;
        const int sc0 = wb->scales[scale_offset];
        const int sc1 = wb->scales[scale_offset + 4];
        const float dw = __half2float(wb->d);
        const int vi0 = sub32_u6x4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
        const int vi1 = sub32_u6x4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
        const int b0 = (kbx << 3) + bq8_offset;
        const int b1 = b0 + 2;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const QB* xb0 = xn_xq + (size_t) t * nb_q8 + b0;
                const QB* xb1 = xn_xq + (size_t) t * nb_q8 + b1;
                const int u0 = reinterpret_cast<const int*>(xb0->qs)[q_lane];
                const int u1 = reinterpret_cast<const int*>(xb1->qs)[q_lane];
                const float p0 = __low2float(xb0->ds) * float(STRATA_DP4A(vi0, u0, 0) * sc0);
                const float sumf = fmaf(__low2float(xb1->ds), float(STRATA_DP4A(vi1, u1, 0) * sc1), p0);
                acc[t] += dw * sumf;
            }
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_q6k_kernel(const Q6KB* __restrict__ w, const QB* xn_xq,
                      float* lo, QB* lo_xq,
                      float* inject, unsigned* q8_cnt,
                      int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    float acc[MAX_T] = {};
    row_dot(w, r, xn_xq, hc_dim, rows, acc);
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_bf16_kernel(const uint16_t* __restrict__ w, const float* xn_f32,
                       float* lo, QB* lo_xq,
                       float* inject, unsigned* q8_cnt,
                       int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int n8 = hc_dim >> 3;
    const uint4* wrow = reinterpret_cast<const uint4*>(w + (size_t) r * hc_dim);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int j = tid; j < n8; j += 128) {
        const uint4 wv = __ldg(wrow + j);
        const float4 wa = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                                      __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
        const float4 wb = make_float4(__uint_as_float(wv.z << 16), __uint_as_float(wv.z & 0xffff0000u),
                                      __uint_as_float(wv.w << 16), __uint_as_float(wv.w & 0xffff0000u));
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + (size_t) t * hc_dim + (size_t) j * 8);
                const float4 x0 = x4[0];
                const float4 x1 = x4[1];
                float d = 0.0f;
                d = fmaf(wa.x, x0.x, d); d = fmaf(wa.y, x0.y, d); d = fmaf(wa.z, x0.z, d); d = fmaf(wa.w, x0.w, d);
                d = fmaf(wb.x, x1.x, d); d = fmaf(wb.y, x1.y, d); d = fmaf(wb.z, x1.z, d); d = fmaf(wb.w, x1.w, d);
                acc[t] += d;
            }
        }
    }
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

// Q4_K / Q5_K GR down specializations (matching native_mmvq Q4KTraits/Q5KTraits thread mapping bit-for-bit).
template <int MAX_T>
__device__ __forceinline__ void row_dot(const Q4KB* w, int r, const QB* xn_xq,
                                        int hc_dim, int rows, float (&acc)[MAX_T]) {
    const int tid = threadIdx.x;
    const int nb256 = hc_dim >> 8;
    const int nb_q8 = hc_dim >> 5;
    const Q4KB* wrow = w + (size_t) r * nb256;
    const int bq8_offset = 2 * ((tid & 15) >> 2);
    const int q_lane = tid & 3;

    for (int kbx = (tid >> 4); kbx < nb256; kbx += 8) {
        const Q4KB* wb = wrow + kbx;
        const uint8_t* q4 = wb->qs + 16 * bq8_offset + 4 * q_lane;
        int v[2] = {load_int_b2(q4, 0), load_int_b2(q4, 4)};
        uint16_t aux[2];
        q4_k_scale_min(wb->scales, bq8_offset, aux);
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
        const uint8_t* m = sc + 2;
        const half2 dm = wb->dm;
        const int b0 = (kbx << 3) + bq8_offset;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                int u[4];
                float d8[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const QB* xb = xn_xq + (size_t) t * nb_q8 + b0 + i;
                    d8[i] = __low2float(xb->ds);
                    const int* q8 = reinterpret_cast<const int*>(xb->qs) + q_lane;
                    u[2 * i + 0] = q8[0];
                    u[2 * i + 1] = q8[4];
                }
                acc[t] += q4_vec_dot_q4k_impl(v, u, sc, m, dm, d8);
            }
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_q4k_kernel(const Q4KB* __restrict__ w, const QB* xn_xq_,
                      float* lo_, QB* lo_xq_,
                      float* inject_, unsigned* q8_cnt_,
                      int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT xn_xq = xn_xq_;
    float* __restrict__ lo = lo_;
    QB* __restrict__ lo_xq = lo_xq_;
    float* __restrict__ inject = inject_;
    unsigned* __restrict__ q8_cnt = q8_cnt_;
    const int r = blockIdx.x;
    float acc[MAX_T] = {};
    row_dot(w, r, xn_xq, hc_dim, rows, acc);
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

template <int MAX_T>
__device__ __forceinline__ void row_dot(const Q5KB* w, int r, const QB* xn_xq,
                                        int hc_dim, int rows, float (&acc)[MAX_T]) {
    const int tid = threadIdx.x;
    const int nb256 = hc_dim >> 8;
    const int nb_q8 = hc_dim >> 5;
    const Q5KB* wrow = w + (size_t) r * nb256;
    const int bq8_offset = 2 * ((tid & 15) >> 2);
    const int q_lane = tid & 3;

    for (int kbx = (tid >> 4); kbx < nb256; kbx += 8) {
        const Q5KB* wb = wrow + kbx;
        const uint8_t* ql = wb->qs + 16 * bq8_offset + 4 * q_lane;
        const uint8_t* qh = wb->qh + 4 * q_lane;
        int vl[2] = {load_int_b2(ql, 0), load_int_b2(ql, 4)};
        int vh[2] = {load_int_b2(qh, 0) >> bq8_offset, load_int_b2(qh, 4) >> bq8_offset};
        uint16_t aux[2];
        q4_k_scale_min(wb->scales, bq8_offset, aux);
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
        const uint8_t* m = sc + 2;
        const half2 dm = wb->dm;
        const int b0 = (kbx << 3) + bq8_offset;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                int u[4];
                float d8[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const QB* xb = xn_xq + (size_t) t * nb_q8 + b0 + i;
                    d8[i] = __low2float(xb->ds);
                    const int* q8 = reinterpret_cast<const int*>(xb->qs) + q_lane;
                    u[2 * i + 0] = q8[0];
                    u[2 * i + 1] = q8[4];
                }
                acc[t] += q4_vec_dot_q5k_impl(vl, vh, u, sc, m, dm, d8);
            }
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_q5k_kernel(const Q5KB* __restrict__ w, const QB* xn_xq_,
                      float* lo_, QB* lo_xq_,
                      float* inject_, unsigned* q8_cnt_,
                      int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT xn_xq = xn_xq_;
    float* __restrict__ lo = lo_;
    QB* __restrict__ lo_xq = lo_xq_;
    float* __restrict__ inject = inject_;
    unsigned* __restrict__ q8_cnt = q8_cnt_;
    const int r = blockIdx.x;
    float acc[MAX_T] = {};
    row_dot(w, r, xn_xq, hc_dim, rows, acc);
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

#if !defined(STRATA_HIP_GFX906)
// Each block owns a compact vocabulary row. Only the source row changes. Keep the
// four-warp MMVQ partial sums and reduction order for every activation column.
template <typename W, int COLS>
__global__ void indexed_quant_head(const W* w, const int32_t* ids, const QB* xq, float* y,
                                   int width, int count, int cols) {
    const int row = blockIdx.x;
    float acc[COLS] = {};
    if constexpr (std::is_same_v<W, Q6KB>) {
        if (width == 2048 && cols == COLS) row_dot(w, ids[row], xq, 2048, COLS, acc);
        else row_dot(w, ids[row], xq, width, cols, acc);
    } else {
        row_dot(w, ids[row], xq, width, cols, acc);
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ float partial[3][COLS][32];
    if (warp) {
#pragma unroll
        for (int t = 0; t < COLS; ++t) partial[warp - 1][t][lane] = acc[t];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int t = 0; t < COLS; ++t) {
            if (t < cols) {
#pragma unroll
                for (int k = 0; k < 3; ++k) acc[t] += partial[k][t][lane];
                const float dot = warp_sum(acc[t]);
                if (lane == 0) y[(size_t)t * count + row] = dot;
            }
        }
    }
}

template <typename W>
void indexed_quant(const W* w, const int32_t* ids, const QB* xq, float* y, int width, int count,
                   int cols, cudaStream_t stream) {
    if (cols == 1) indexed_quant_head<W, 1><<<count, 128, 0, stream>>>(w, ids, xq, y, width, count, cols);
    else if (cols == 2) indexed_quant_head<W, 2><<<count, 128, 0, stream>>>(w, ids, xq, y, width, count, cols);
    else if (cols <= 4) indexed_quant_head<W, 4><<<count, 128, 0, stream>>>(w, ids, xq, y, width, count, cols);
    else indexed_quant_head<W, 8><<<count, 128, 0, stream>>>(w, ids, xq, y, width, count, cols);
}
#endif

// Fence-free PDL Q8_1 quantizer for GR down's small L2-resident lo [rows, hc_lr] (eliminates double __threadfence() + atomicAdd).
__global__ void __launch_bounds__(256)
q4_gr_quant_lo_pdl_kernel(const float* lo_, QB* lo_xq_, int hc_lr) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT lo = lo_;
    QB* __restrict__ lo_xq = lo_xq_;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= hc_lr) return;
    const int t = blockIdx.y;
    const float y = lo[(size_t) t * (size_t) hc_lr + (size_t) k];
    q8_put(lo_xq + (size_t) t * (size_t) (hc_lr >> 5), k, y);
}

// ---- 6C. Fused GR Up GEMV + Sigmoid Gate + Stream Mean + Q8_1 Quantization ----
// Each block owns 4 consecutive columns (1 warp/column -> n_embd/4 = 512 blocks, saturating 114-SM 4090 D & 170-SM 5090).
// When QUANT is enabled, every 8 blocks (32 columns = 1 Q8_1 block) synchronize via one self-resetting atomic counter.

template <bool QUANT>
__device__ __forceinline__ void gr_up_quant_tail(float* __restrict__ mixed, QB* __restrict__ mixed_xq,
                                                 unsigned* __restrict__ q8_cnt, int d0, int n_embd, int rows) {
    if constexpr (QUANT) {
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        __shared__ int is_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned* c = q8_cnt + (blockIdx.x >> 3);
            is_last = (atomicAdd(c, 1u) == 7u) ? 1 : 0;
            if (is_last) atomicExch(c, 0u);
        }
        __syncthreads();
        if (!is_last) return;
        __threadfence();
        const int g0 = d0 & ~31;
        for (int t = warp; t < rows; t += 4) {
            const float y = *reinterpret_cast<const volatile float*>(mixed + (size_t) t * n_embd + g0 + lane);
            q8_put(mixed_xq + (size_t) t * (n_embd >> 5), g0 + lane, y);
        }
    }
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
// Tensor Core (m16n8k32 INT8) Q6_K GR up-projection + sigmoid gate + stream mean for rows=1..16 (sm_80+).
// NTILES=1 handles rows 1..8 (128 threads, 16 rows/CTA); NTILES=2 handles rows 9..16 (2 N-tiles in one weight read).
// When QUANT is true (used by 32-row CTA wrapper below), fuses Q8_1 quantization directly with zero extra launch.
template <int NTILES>
__global__ void __launch_bounds__(128, 2)
q4_gr_up_q6k_mma_nt_kernel(const Q6KB* __restrict__ w_up, const QB* __restrict__ lo_xq,
                           const float* __restrict__ xn, float* __restrict__ mixed,
                           int n_embd, int hc, int hc_lr, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ alignas(16) uint8_t w_smem[2][16][216];
    __shared__ float smem[4][16][NTILES * 8];

    pdl_trigger();
    pdl_wait();

    const int tid = int(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hs = wp;
    const int half = hs >> 1;
    const int sub = hs & 1;
    const int bq8_0 = 4 * half + sub;
    const int ql_w0 = 8 * hs + t, ql_w1 = 8 * hs + 4 + t;
    const int qh_w0 = 8 * half + t, qh_w1 = 8 * half + 4 + t;
    const int vh_shift = 2 * sub;
    const int sc_base = 8 * half + 2 * sub;

    const int d0 = int(blockIdx.x) * 16;
    const int nb256 = hc_lr >> 8;
    const int nb_q8 = hc_lr >> 5;

    const int r_ld = tid >> 3;
    const int l8 = tid & 7;
    auto stage_block = [&](int c, int kbx, int stage) {
        const size_t wrow = (size_t) c * (size_t) n_embd + (size_t) (d0 + r_ld);
        const uint16_t* src16 = reinterpret_cast<const uint16_t*>(w_up + wrow * (size_t) nb256 + kbx);
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(w_smem[stage][r_ld]);
#pragma unroll
        for (int i = 0; i < 13; ++i) dst16[i * 8 + l8] = src16[i * 8 + l8];
        if (l8 == 0) dst16[104] = src16[104];
    };

    const int total_steps = hc * nb256;
    if (total_steps > 0) {
        stage_block(0, 0, 0);
        __syncthreads();
    }

    const int er = tid & 15;
    const int ec0 = tid >> 4;
    float mix_reg[NTILES];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) mix_reg[nt] = 0.0f;

    int step = 0;
    for (int c = 0; c < hc; ++c) {
        float acc[NTILES][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }
        for (int kbx = 0; kbx < nb256; ++kbx, ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            const Q6KB* ba = reinterpret_cast<const Q6KB*>(w_smem[cur][g]);
            const Q6KB* bb = reinterpret_cast<const Q6KB*>(w_smem[cur][g + 8]);
            const int vl_a0 = reinterpret_cast<const int*>(ba->ql)[ql_w0];
            const int vl_a1 = reinterpret_cast<const int*>(ba->ql)[ql_w1];
            const int vh_a0 = reinterpret_cast<const int*>(ba->qh)[qh_w0] >> vh_shift;
            const int vh_a1 = reinterpret_cast<const int*>(ba->qh)[qh_w1] >> vh_shift;
            const int vl_b0 = reinterpret_cast<const int*>(bb->ql)[ql_w0];
            const int vl_b1 = reinterpret_cast<const int*>(bb->ql)[ql_w1];
            const int vh_b0 = reinterpret_cast<const int*>(bb->qh)[qh_w0] >> vh_shift;
            const int vh_b1 = reinterpret_cast<const int*>(bb->qh)[qh_w1] >> vh_shift;

            const uint32_t a0_0 = uint32_t(__vsubss4((vl_a0 & 0x0f0f0f0f) | int((uint32_t(vh_a0) << 4) & 0x30303030u), 0x20202020));
            const uint32_t a2_0 = uint32_t(__vsubss4((vl_a1 & 0x0f0f0f0f) | int((uint32_t(vh_a1) << 4) & 0x30303030u), 0x20202020));
            const uint32_t a1_0 = uint32_t(__vsubss4((vl_b0 & 0x0f0f0f0f) | int((uint32_t(vh_b0) << 4) & 0x30303030u), 0x20202020));
            const uint32_t a3_0 = uint32_t(__vsubss4((vl_b1 & 0x0f0f0f0f) | int((uint32_t(vh_b1) << 4) & 0x30303030u), 0x20202020));

            const uint32_t a0_1 = uint32_t(__vsubss4(((vl_a0 >> 4) & 0x0f0f0f0f) | (vh_a0 & 0x30303030), 0x20202020));
            const uint32_t a2_1 = uint32_t(__vsubss4(((vl_a1 >> 4) & 0x0f0f0f0f) | (vh_a1 & 0x30303030), 0x20202020));
            const uint32_t a1_1 = uint32_t(__vsubss4(((vl_b0 >> 4) & 0x0f0f0f0f) | (vh_b0 & 0x30303030), 0x20202020));
            const uint32_t a3_1 = uint32_t(__vsubss4(((vl_b1 >> 4) & 0x0f0f0f0f) | (vh_b1 & 0x30303030), 0x20202020));

            const float da = __half2float(ba->d);
            const float db = __half2float(bb->d);
            const int sc0_a_lo = ba->scales[sc_base + 0], sc0_a_hi = ba->scales[sc_base + 1];
            const int sc1_a_lo = ba->scales[sc_base + 4], sc1_a_hi = ba->scales[sc_base + 5];
            const int sc0_b_lo = bb->scales[sc_base + 0], sc0_b_hi = bb->scales[sc_base + 1];
            const int sc1_b_lo = bb->scales[sc_base + 4], sc1_b_hi = bb->scales[sc_base + 5];

            if (step + 1 < total_steps) {
                const int nc = (kbx + 1 < nb256) ? c : (c + 1);
                const int nkbx = (kbx + 1 < nb256) ? (kbx + 1) : 0;
                stage_block(nc, nkbx, nxt);
            }

            const int x_blk0 = kbx * 8 + bq8_0;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int cb = nt * 8;
                const int cg = cb + g;
                const QB* xg0 = cg < rows ? lo_xq + (size_t) cg * nb_q8 + x_blk0 : nullptr;
                const QB* xg1 = xg0 ? xg0 + 2 : nullptr;
                const uint32_t b0_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[t]) : 0u;
                const uint32_t b1_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[4 + t]) : 0u;
                const uint32_t b0_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[t]) : 0u;
                const uint32_t b1_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[4 + t]) : 0u;

                int d0_lo[4], d0_hi[4], d1_lo[4], d1_hi[4];
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(d0_lo[0]), "=r"(d0_lo[1]), "=r"(d0_lo[2]), "=r"(d0_lo[3])
                    : "r"(a0_0), "r"(a1_0), "r"(0u), "r"(0u), "r"(b0_0), "r"(b1_0), "r"(0));
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(d0_hi[0]), "=r"(d0_hi[1]), "=r"(d0_hi[2]), "=r"(d0_hi[3])
                    : "r"(0u), "r"(0u), "r"(a2_0), "r"(a3_0), "r"(b0_0), "r"(b1_0), "r"(0));
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(d1_lo[0]), "=r"(d1_lo[1]), "=r"(d1_lo[2]), "=r"(d1_lo[3])
                    : "r"(a0_1), "r"(a1_1), "r"(0u), "r"(0u), "r"(b0_1), "r"(b1_1), "r"(0));
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(d1_hi[0]), "=r"(d1_hi[1]), "=r"(d1_hi[2]), "=r"(d1_hi[3])
                    : "r"(0u), "r"(0u), "r"(a2_1), "r"(a3_1), "r"(b0_1), "r"(b1_1), "r"(0));

                const int c0_idx = min(cb + 2 * t, rows - 1);
                const int c1_idx = min(cb + 2 * t + 1, rows - 1);
                const QB* xc0 = lo_xq + (size_t) c0_idx * nb_q8 + x_blk0;
                const QB* xc1 = lo_xq + (size_t) c1_idx * nb_q8 + x_blk0;
                const float d8_0_c0 = __low2float(xc0[0].ds), d8_1_c0 = __low2float(xc0[2].ds);
                const float d8_0_c1 = __low2float(xc1[0].ds), d8_1_c1 = __low2float(xc1[2].ds);

                acc[nt][0] += da * (d8_0_c0 * float(d0_lo[0] * sc0_a_lo + d0_hi[0] * sc0_a_hi) +
                                    d8_1_c0 * float(d1_lo[0] * sc1_a_lo + d1_hi[0] * sc1_a_hi));
                acc[nt][1] += da * (d8_0_c1 * float(d0_lo[1] * sc0_a_lo + d0_hi[1] * sc0_a_hi) +
                                    d8_1_c1 * float(d1_lo[1] * sc1_a_lo + d1_hi[1] * sc1_a_hi));
                acc[nt][2] += db * (d8_0_c0 * float(d0_lo[2] * sc0_b_lo + d0_hi[2] * sc0_b_hi) +
                                    d8_1_c0 * float(d1_lo[2] * sc1_b_lo + d1_hi[2] * sc1_b_hi));
                acc[nt][3] += db * (d8_0_c1 * float(d0_lo[3] * sc0_b_lo + d0_hi[3] * sc0_b_hi) +
                                    d8_1_c1 * float(d1_lo[3] * sc1_b_lo + d1_hi[3] * sc1_b_hi));
            }

            if (kbx + 1 < nb256) __syncthreads();
        }
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int cb = nt * 8;
            smem[wp][g][cb + 2 * t] = acc[nt][0];
            smem[wp][g][cb + 2 * t + 1] = acc[nt][1];
            smem[wp][g + 8][cb + 2 * t] = acc[nt][2];
            smem[wp][g + 8][cb + 2 * t + 1] = acc[nt][3];
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int ec = nt * 8 + ec0;
            if (ec < rows) {
                const float gv = (smem[0][er][ec] + smem[1][er][ec]) + (smem[2][er][ec] + smem[3][er][ec]);
                const float xv = xn[((size_t) ec * hc + c) * n_embd + (size_t) (d0 + er)];
                mix_reg[nt] = fmaf(xv, q4_sigmoid(gv), mix_reg[nt]);
            }
        }
        if (c + 1 < hc) __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int ec = nt * 8 + ec0;
        if (ec < rows) {
            mixed[(size_t) ec * n_embd + (size_t) (d0 + er)] = mix_reg[nt] * (1.0f / float(hc));
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) w_up; (void) lo_xq; (void) xn; (void) mixed;
    (void) n_embd; (void) hc; (void) hc_lr; (void) rows;
#endif
}
#endif

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_q6k_kernel(const Q6KB* __restrict__ w_up, const QB* lo_xq,
                    const float* xn, float* mixed, QB* mixed_xq,
                    unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int nb_q8 = hc_lr >> 5;
    const int nb256 = hc_lr >> 8;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 128) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int q_lane = lane & 7;
    const int qh_i = 8 * (lane >> 4) + q_lane;

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t wrow = (size_t) c * n_embd + (size_t) d;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int kbx = 0; kbx < nb256; ++kbx) {
            const Q6KB* wb = w_up + wrow * nb256 + kbx;
            const int vl = load_int_b2(wb->ql, lane);
            const int vh = load_int_b2(wb->qh, qh_i) >> vh_shift;
            const int sc0 = wb->scales[scale_offset];
            const int sc1 = wb->scales[scale_offset + 4];
            const float dw = __half2float(wb->d);
            const int vi0 = sub32_u6x4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
            const int vi1 = sub32_u6x4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
            const int b0 = (kbx << 3) + bq8_offset;
            const int b1 = b0 + 2;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const int u0 = s_u[t][(b0 << 3) + q_lane];
                    const int u1 = s_u[t][(b1 << 3) + q_lane];
                    const float p0 = s_d8[t][b0] * float(STRATA_DP4A(vi0, u0, 0) * sc0);
                    const float sumf = fmaf(s_d8[t][b1], float(STRATA_DP4A(vi1, u1, 0) * sc1), p0);
                    acc[t] += dw * sumf;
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
            const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[(size_t) lane * n_embd + (size_t) d] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

// Stage lo into SMEM Q8_1 (s_u, s_d8) either from pre-quantized lo_xq or by quantizing lo_f32 inline
// (0-ULP identical to q8_put, eliminating the standalone q4_gr_quant_lo_pdl kernel launch).
template <int MAX_T, int N_WARPS>
__device__ __forceinline__ void gr_fast_stage_lo(const QB* __restrict__ lo_xq, const float* __restrict__ lo_f32,
                                                 int (&s_u)[MAX_T][16 * 8], float (&s_d8)[MAX_T][16],
                                                 int hc_lr, int rows, int tid, int warp, int lane) {
    const int nb_q8 = hc_lr >> 5;
    if (lo_xq != nullptr) {
        const int total_u = rows * nb_q8 * 8;
        const int u_per = nb_q8 * 8;
        for (int i = tid; i < total_u; i += N_WARPS * 32) {
            const int t = i / u_per;
            const int rem = i - t * u_per;
            const int b = rem >> 3;
            const int q = rem & 7;
            const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
            s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
            if (q == 0) s_d8[t][b] = __low2float(xb->ds);
        }
    } else {
        const int total_b = rows * nb_q8;
        for (int blk = warp; blk < total_b; blk += N_WARPS) {
            const int t = blk / nb_q8;
            const int b = blk - t * nb_q8;
            const float xi = lo_f32[(size_t) t * hc_lr + (b << 5) + lane];
            const float amax = warp_max(fabsf(xi));
            const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
            reinterpret_cast<int8_t*>(s_u[t])[(b << 5) + lane] = q;
            if (lane == 0) s_d8[t][b] = __half2float(__float2half(d));
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_q8_kernel(const Q80B* __restrict__ w_up, const QB* lo_xq, const float* lo_f32,
                   const float* xn, float* mixed, QB* mixed_xq,
                   unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int nb_q8 = hc_lr >> 5;
    const int n_pairs = nb_q8 << 2;

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    // Qwen4 fast path (hc==4, hc_lr==256): zero SMEM / zero __syncthreads(), direct register lo_xq load,
    // and 4-way unrolled weight prefetch across c=0..3 to hide LPDDR5X latency (0-ULP identical).
    if (lo_xq != nullptr && hc == 4 && hc_lr == 256) {
        const int b = lane >> 2;
        const int iqs = (lane & 3) << 1;
        int u0[MAX_T], u1[MAX_T];
        float d8[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const QB* xb = lo_xq + (size_t) t * 8 + b;
                const int* xqs = reinterpret_cast<const int*>(xb->qs);
                u0[t] = xqs[iqs];
                u1[t] = xqs[iqs + 1];
                d8[t] = __low2float(xb->ds);
            }
        }
        int v0[4], v1[4];
        float dw[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const Q80B* wb = w_up + ((size_t) c * n_embd + (size_t) d) * 8 + b;
            v0[c] = load_int_b2(wb->qs, iqs);
            v1[c] = load_int_b2(wb->qs, iqs + 1);
            dw[c] = __half2float(wb->d);
        }
        float xv[4];
        if (lane < rows) {
#pragma unroll
            for (int c = 0; c < 4; ++c) xv[c] = xn[((size_t) lane * 4 + c) * n_embd + (size_t) d];
        }
        float mix_lane = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float g_mine = 0.0f;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    int sumi = STRATA_DP4A(v0[c], u0[t], 0);
                    sumi = STRATA_DP4A(v1[c], u1[t], sumi);
                    const float gt = warp_sum(dw[c] * d8[t] * float(sumi));
                    if (lane == t) g_mine = gt;
                }
            }
            if (lane < rows) mix_lane = fmaf(xv[c], q4_sigmoid(g_mine), mix_lane);
        }
        if (lane < rows) mixed[(size_t) lane * n_embd + (size_t) d] = mix_lane * 0.25f;
        gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
        return;
    }
#endif

    gr_fast_stage_lo<MAX_T, 4>(lo_xq, lo_f32, s_u, s_d8, hc_lr, rows, tid, warp, lane);
    __syncthreads();

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const Q80B* wrow = w_up + ((size_t) c * n_embd + (size_t) d) * nb_q8;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int p = lane; p < n_pairs; p += 32) {
            const int b = p >> 2;
            const int iqs = (p & 3) << 1;
            const Q80B* wb = wrow + b;
            const int v0 = load_int_b2(wb->qs, iqs);
            const int v1 = load_int_b2(wb->qs, iqs + 1);
            const float dw = __half2float(wb->d);
            const int base = (b << 3) + iqs;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    int sumi = STRATA_DP4A(v0, s_u[t][base], 0);
                    sumi = STRATA_DP4A(v1, s_u[t][base + 1], sumi);
                    acc[t] += dw * s_d8[t][b] * float(sumi);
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
            const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[(size_t) lane * n_embd + (size_t) d] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_bf16_kernel(const uint16_t* __restrict__ w_up, const float* lo_f32,
                     const float* xn, float* mixed, QB* mixed_xq,
                     unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ __align__(16) float s_lo[MAX_T][512];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int n8 = hc_lr >> 3;

    const int total = rows * hc_lr;
    for (int i = tid; i < total; i += 128) {
        const int t = i / hc_lr;
        const int k = i - t * hc_lr;
        s_lo[t][k] = lo_f32[i];
    }
    __syncthreads();

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const uint4* wrow = reinterpret_cast<const uint4*>(w_up + ((size_t) c * n_embd + (size_t) d) * hc_lr);
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int j = lane; j < n8; j += 32) {
            const uint4 wv = __ldg(wrow + j);
            const float4 wa = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                                          __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
            const float4 wb = make_float4(__uint_as_float(wv.z << 16), __uint_as_float(wv.z & 0xffff0000u),
                                          __uint_as_float(wv.w << 16), __uint_as_float(wv.w & 0xffff0000u));
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const float4* x4 = reinterpret_cast<const float4*>(&s_lo[t][j * 8]);
                    const float4 x0 = x4[0], x1 = x4[1];
                    float dp = 0.0f;
                    dp = fmaf(wa.x, x0.x, dp); dp = fmaf(wa.y, x0.y, dp); dp = fmaf(wa.z, x0.z, dp); dp = fmaf(wa.w, x0.w, dp);
                    dp = fmaf(wb.x, x1.x, dp); dp = fmaf(wb.y, x1.y, dp); dp = fmaf(wb.z, x1.z, dp); dp = fmaf(wb.w, x1.w, dp);
                    acc[t] += dp;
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
            const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[(size_t) lane * n_embd + (size_t) d] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

// ---- 6C-Fast. Fence-Free 32-Column Single-Launch GR Up (STRATA_POLY_GR_FAST=1) ----
// Each CTA owns an entire 32-column Q8_1 block (512 threads = 16 warps), staging lo once and quantizing mixed directly
// from shared memory with ZERO __threadfence(), ZERO global atomicAdd, and ZERO volatile DRAM readback.

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(512)
q4_gr_up_q6k_fast_kernel(const Q6KB* __restrict__ w_up, const QB* lo_xq_,
                         const float* xn_, float* mixed_, QB* mixed_xq_,
                         int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT lo_xq = lo_xq_;
    const float* STRATA_PDL_RESTRICT xn = xn_;
    float* __restrict__ mixed = mixed_;
    QB* __restrict__ mixed_xq = mixed_xq_;
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];

    const int d0 = blockIdx.x << 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb_q8 = hc_lr >> 5;
    const int nb256 = hc_lr >> 8;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 512) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int q_lane = lane & 7;
    const int qh_i = 8 * (lane >> 4) + q_lane;

#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int col = warp * 2 + q;
        const int d = d0 + col;
        float mix_lane = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const size_t wrow = (size_t) c * n_embd + (size_t) d;
            float acc[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
            for (int kbx = 0; kbx < nb256; ++kbx) {
                const Q6KB* wb = w_up + wrow * nb256 + kbx;
                const int vl = load_int_b2(wb->ql, lane);
                const int vh = load_int_b2(wb->qh, qh_i) >> vh_shift;
                const int sc0 = wb->scales[scale_offset];
                const int sc1 = wb->scales[scale_offset + 4];
                const float dw = __half2float(wb->d);
                const int vi0 = sub32_u6x4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
                const int vi1 = sub32_u6x4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
                const int b0 = (kbx << 3) + bq8_offset;
                const int b1 = b0 + 2;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        const int u0 = s_u[t][(b0 << 3) + q_lane];
                        const int u1 = s_u[t][(b1 << 3) + q_lane];
                        const float p0 = s_d8[t][b0] * float(STRATA_DP4A(vi0, u0, 0) * sc0);
                        const float sumf = fmaf(s_d8[t][b1], float(STRATA_DP4A(vi1, u1, 0) * sc1), p0);
                        acc[t] += dw * sumf;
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
                const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
                mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
            }
        }
        if (lane < rows) {
            const float mv = mix_lane * (1.0f / float(hc));
            mixed[(size_t) lane * n_embd + (size_t) d] = mv;
            if constexpr (QUANT) s_mix[lane][col] = mv;
        }
    }
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < rows) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
        }
    }
}

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#if defined(__HIP_DEVICE_COMPILE__)
typedef uint4 q4_u128a2 __attribute__((aligned(2)));
__device__ __forceinline__ uint4 q4_ld_g128a2(const uint8_t* p) {
    return *(const __attribute__((address_space(1))) q4_u128a2*) p;
}
__device__ __forceinline__ float q4_ld_f16a2(const uint8_t* p) {
    return __half2float(__ushort_as_half(*(const __attribute__((address_space(1))) uint16_t*) p));
}
#else
__device__ __forceinline__ uint4 q4_ld_g128a2(const uint8_t* p) {
    uint4 v;
    __builtin_memcpy(&v, p, 16);
    return v;
}
__device__ __forceinline__ float q4_ld_f16a2(const uint8_t* p) {
    uint16_t h;
    __builtin_memcpy(&h, p, 2);
    return __half2float(__ushort_as_half(h));
}
#endif

// gfx1151 Wave32 1-block-per-lane GR Up+Gate+Mean+Q8_1 (hc==4, hc_lr==256):
//   - Grid = n_embd / 32 (64 CTAs), Block = 256 threads (8 waves, 4 cols/wave = 32 cols/CTA -> inline mixed_xq!).
//   - Inline lo_f32 -> SMEM Q8_1 quantization (eliminates 80 lo q4_gr_quant_lo_pdl launches/tok!).
//   - 1 wave = 1 col x 4 streams x 8 Q8_0 blocks (32 lanes = 100% active, 2-col full-128b load-ahead!).
//   - Inline mixed -> mixed_xq quantization from s_mix (eliminates 80 mixed q4_gr_quant_lo_pdl launches/tok!).
template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(256)
q4_gr_up_q8_w32_fast_kernel(const Q80B* __restrict__ w_up, const QB* lo_xq, const float* lo_f32,
                            const float* xn, float* mixed, QB* mixed_xq,
                            int n_embd, int rows) {
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];

    const int d0 = blockIdx.x << 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    gr_fast_stage_lo<MAX_T, 8>(lo_xq, lo_f32, s_u, s_d8, 256, rows, tid, warp, lane);
    __syncthreads();

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(3);
#endif
    const int c = lane >> 3;  // 0..3 stream
    const int b = lane & 7;   // 0..7 Q8_0 block within hc_lr=256

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int col_a = warp * 4 + p * 2;
        const int col_b = col_a + 1;
        const int da = d0 + col_a;
        const int db = d0 + col_b;
        const size_t base_a = ((size_t) c * (size_t) n_embd + (size_t) da) * 8u + (size_t) b;
        const size_t base_b = base_a + 8u;
        const uint8_t* pa = reinterpret_cast<const uint8_t*>(w_up + base_a);
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(w_up + base_b);
        const float dwa = q4_ld_f16a2(pa);
        const uint4 ca0 = q4_ld_g128a2(pa + 2);
        const uint4 ca1 = q4_ld_g128a2(pa + 18);
        const float dwb = q4_ld_f16a2(pb);
        const uint4 cb0 = q4_ld_g128a2(pb + 2);
        const uint4 cb1 = q4_ld_g128a2(pb + 18);

#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const int* xqs = &s_u[t][b << 3];
                const float d8 = s_d8[t][b];
                int sa = STRATA_DP4A((int) ca0.x, xqs[0], 0);
                sa = STRATA_DP4A((int) ca0.y, xqs[1], sa);
                sa = STRATA_DP4A((int) ca0.z, xqs[2], sa);
                sa = STRATA_DP4A((int) ca0.w, xqs[3], sa);
                sa = STRATA_DP4A((int) ca1.x, xqs[4], sa);
                sa = STRATA_DP4A((int) ca1.y, xqs[5], sa);
                sa = STRATA_DP4A((int) ca1.z, xqs[6], sa);
                sa = STRATA_DP4A((int) ca1.w, xqs[7], sa);
                int sb = STRATA_DP4A((int) cb0.x, xqs[0], 0);
                sb = STRATA_DP4A((int) cb0.y, xqs[1], sb);
                sb = STRATA_DP4A((int) cb0.z, xqs[2], sb);
                sb = STRATA_DP4A((int) cb0.w, xqs[3], sb);
                sb = STRATA_DP4A((int) cb1.x, xqs[4], sb);
                sb = STRATA_DP4A((int) cb1.y, xqs[5], sb);
                sb = STRATA_DP4A((int) cb1.z, xqs[6], sb);
                sb = STRATA_DP4A((int) cb1.w, xqs[7], sb);

                float fa = dwa * d8 * float(sa);
                float fb = dwb * d8 * float(sb);
                fa += q4_xor_lane_f(fa, 1); fa += q4_xor_lane_f(fa, 2); fa += q4_xor_lane_f(fa, 4);
                fb += q4_xor_lane_f(fb, 1); fb += q4_xor_lane_f(fb, 2); fb += q4_xor_lane_f(fb, 4);

                const size_t x_off = ((size_t) t * 4u + (size_t) c) * (size_t) n_embd + (size_t) da;
                float va = (b == 0) ? (xn[x_off] * q4_sigmoid(fa)) : 0.0f;
                float vb = (b == 0) ? (xn[x_off + 1] * q4_sigmoid(fb)) : 0.0f;
                va += q4_xor_lane_f(va, 8); va += q4_xor_lane_f(va, 16);
                vb += q4_xor_lane_f(vb, 8); vb += q4_xor_lane_f(vb, 16);
                if (lane == 0) {
                    const float ma = va * 0.25f;
                    const float mb = vb * 0.25f;
                    mixed[(size_t) t * (size_t) n_embd + (size_t) da] = ma;
                    mixed[(size_t) t * (size_t) n_embd + (size_t) db] = mb;
                    if constexpr (QUANT) {
                        s_mix[t][col_a] = ma;
                        s_mix[t][col_b] = mb;
                    }
                }
            }
        }
    }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(0);
#endif
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < rows) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
        }
    }
}

template <int MAX_T>
void launch_gr_up_q8_w32_fast(const void* w_up, const void* lo_xq, const float* lo_f32,
                              const float* xn, float* mixed, void* mixed_xq,
                              int blocks32, int n_embd, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q8_w32_fast_kernel<MAX_T, true>, dim3(blocks32), dim3(256), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, lo_f32, xn, mixed, (QB*) mixed_xq, n_embd, rows);
    else
        launch_pdl(q4_gr_up_q8_w32_fast_kernel<MAX_T, false>, dim3(blocks32), dim3(256), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, lo_f32, xn, mixed, (QB*) nullptr, n_embd, rows);
}
#endif

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(512)
q4_gr_up_q8_fast_kernel(const Q80B* __restrict__ w_up, const QB* lo_xq_,
                        const float* xn_, float* mixed_, QB* mixed_xq_,
                        int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT lo_xq = lo_xq_;
    const float* STRATA_PDL_RESTRICT xn = xn_;
    float* __restrict__ mixed = mixed_;
    QB* __restrict__ mixed_xq = mixed_xq_;
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];

    const int d0 = blockIdx.x << 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb_q8 = hc_lr >> 5;
    const int n_pairs = nb_q8 << 2;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 512) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int col = warp * 2 + q;
        const int d = d0 + col;
        float mix_lane = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const Q80B* wrow = w_up + ((size_t) c * n_embd + (size_t) d) * nb_q8;
            float acc[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
            for (int p = lane; p < n_pairs; p += 32) {
                const int b = p >> 2;
                const int iqs = (p & 3) << 1;
                const Q80B* wb = wrow + b;
                const int v0 = load_int_b2(wb->qs, iqs);
                const int v1 = load_int_b2(wb->qs, iqs + 1);
                const float dw = __half2float(wb->d);
                const int base = (b << 3) + iqs;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        int sumi = STRATA_DP4A(v0, s_u[t][base], 0);
                        sumi = STRATA_DP4A(v1, s_u[t][base + 1], sumi);
                        acc[t] += dw * s_d8[t][b] * float(sumi);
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
                const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
                mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
            }
        }
        if (lane < rows) {
            const float mv = mix_lane * (1.0f / float(hc));
            mixed[(size_t) lane * n_embd + (size_t) d] = mv;
            if constexpr (QUANT) s_mix[lane][col] = mv;
        }
    }
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < rows) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
        }
    }
}

// Q4_K / Q5_K fence-free 32-column GR up: 32 half-warps of 16 lanes compute all 32 columns in a single pass with 100% active lanes!
template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(512)
q4_gr_up_q4k_fast_kernel(const Q4KB* __restrict__ w_up, const QB* lo_xq_,
                         const float* xn_, float* mixed_, QB* mixed_xq_,
                         int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT lo_xq = lo_xq_;
    const float* STRATA_PDL_RESTRICT xn = xn_;
    float* __restrict__ mixed = mixed_;
    QB* __restrict__ mixed_xq = mixed_xq_;
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];

    const int d0 = blockIdx.x << 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = tid >> 4;   // 0..31
    const int sl = tid & 15;    // 0..15 within half-warp
    const int d = d0 + col;
    const int nb_q8 = hc_lr >> 5;
    const int nb256 = hc_lr >> 8;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 512) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    const int bq8_offset = 2 * (sl >> 2);
    const int q_lane = sl & 3;
    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t wrow = (size_t) c * n_embd + (size_t) d;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int kbx = 0; kbx < nb256; ++kbx) {
            const Q4KB* wb = w_up + wrow * nb256 + kbx;
            const uint8_t* q4 = wb->qs + 16 * bq8_offset + 4 * q_lane;
            int v[2] = {load_int_b2(q4, 0), load_int_b2(q4, 4)};
            uint16_t aux[2];
            q4_k_scale_min(wb->scales, bq8_offset, aux);
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
            const uint8_t* m = sc + 2;
            const half2 dm = wb->dm;
            const int b0 = (kbx << 3) + bq8_offset;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    int u[4];
                    float d8[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int bi = b0 + i;
                        d8[i] = s_d8[t][bi];
                        u[2 * i + 0] = s_u[t][(bi << 3) + q_lane];
                        u[2 * i + 1] = s_u[t][(bi << 3) + q_lane + 4];
                    }
                    acc[t] += q4_vec_dot_q4k_impl(v, u, sc, m, dm, d8);
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                float gt = acc[t];
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) gt += __shfl_xor_sync(0xffffffffu, gt, o);
                if (sl == t) g_mine = gt;
            }
        }
        if (sl < rows) {
            const float xv = xn[((size_t) sl * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (sl < rows) {
        const float mv = mix_lane * (1.0f / float(hc));
        mixed[(size_t) sl * n_embd + (size_t) d] = mv;
        if constexpr (QUANT) s_mix[sl][col] = mv;
    }
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < rows) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(512)
q4_gr_up_q5k_fast_kernel(const Q5KB* __restrict__ w_up, const QB* lo_xq_,
                         const float* xn_, float* mixed_, QB* mixed_xq_,
                         int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT lo_xq = lo_xq_;
    const float* STRATA_PDL_RESTRICT xn = xn_;
    float* __restrict__ mixed = mixed_;
    QB* __restrict__ mixed_xq = mixed_xq_;
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];

    const int d0 = blockIdx.x << 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = tid >> 4;
    const int sl = tid & 15;
    const int d = d0 + col;
    const int nb_q8 = hc_lr >> 5;
    const int nb256 = hc_lr >> 8;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 512) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    const int bq8_offset = 2 * (sl >> 2);
    const int q_lane = sl & 3;
    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t wrow = (size_t) c * n_embd + (size_t) d;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int kbx = 0; kbx < nb256; ++kbx) {
            const Q5KB* wb = w_up + wrow * nb256 + kbx;
            const uint8_t* ql = wb->qs + 16 * bq8_offset + 4 * q_lane;
            const uint8_t* qh = wb->qh + 4 * q_lane;
            int vl[2] = {load_int_b2(ql, 0), load_int_b2(ql, 4)};
            int vh[2] = {load_int_b2(qh, 0) >> bq8_offset, load_int_b2(qh, 4) >> bq8_offset};
            uint16_t aux[2];
            q4_k_scale_min(wb->scales, bq8_offset, aux);
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
            const uint8_t* m = sc + 2;
            const half2 dm = wb->dm;
            const int b0 = (kbx << 3) + bq8_offset;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    int u[4];
                    float d8[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int bi = b0 + i;
                        d8[i] = s_d8[t][bi];
                        u[2 * i + 0] = s_u[t][(bi << 3) + q_lane];
                        u[2 * i + 1] = s_u[t][(bi << 3) + q_lane + 4];
                    }
                    acc[t] += q4_vec_dot_q5k_impl(vl, vh, u, sc, m, dm, d8);
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                float gt = acc[t];
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) gt += __shfl_xor_sync(0xffffffffu, gt, o);
                if (sl == t) g_mine = gt;
            }
        }
        if (sl < rows) {
            const float xv = xn[((size_t) sl * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (sl < rows) {
        const float mv = mix_lane * (1.0f / float(hc));
        mixed[(size_t) sl * n_embd + (size_t) d] = mv;
        if constexpr (QUANT) s_mix[sl][col] = mv;
    }
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < rows) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(512)
q4_gr_up_bf16_fast_kernel(const uint16_t* __restrict__ w_up, const float* lo_f32_,
                          const float* xn_, float* mixed_, QB* mixed_xq_,
                          int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT lo_f32 = lo_f32_;
    const float* STRATA_PDL_RESTRICT xn = xn_;
    float* __restrict__ mixed = mixed_;
    QB* __restrict__ mixed_xq = mixed_xq_;
    __shared__ __align__(16) float s_lo[MAX_T][512];
    __shared__ float s_mix[MAX_T][32];

    const int d0 = blockIdx.x << 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n8 = hc_lr >> 3;

    const int total = rows * hc_lr;
    for (int i = tid; i < total; i += 512) {
        const int t = i / hc_lr;
        const int k = i - t * hc_lr;
        s_lo[t][k] = lo_f32[i];
    }
    __syncthreads();

#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int col = warp * 2 + q;
        const int d = d0 + col;
        float mix_lane = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const uint4* wrow = reinterpret_cast<const uint4*>(w_up + ((size_t) c * n_embd + (size_t) d) * hc_lr);
            float acc[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
            for (int j = lane; j < n8; j += 32) {
                const uint4 wv = __ldg(wrow + j);
                const float4 wa = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                                              __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
                const float4 wb = make_float4(__uint_as_float(wv.z << 16), __uint_as_float(wv.z & 0xffff0000u),
                                              __uint_as_float(wv.w << 16), __uint_as_float(wv.w & 0xffff0000u));
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        const float4* x4 = reinterpret_cast<const float4*>(&s_lo[t][j * 8]);
                        const float4 x0 = x4[0], x1 = x4[1];
                        float dp = 0.0f;
                        dp = fmaf(wa.x, x0.x, dp); dp = fmaf(wa.y, x0.y, dp); dp = fmaf(wa.z, x0.z, dp); dp = fmaf(wa.w, x0.w, dp);
                        dp = fmaf(wb.x, x1.x, dp); dp = fmaf(wb.y, x1.y, dp); dp = fmaf(wb.z, x1.z, dp); dp = fmaf(wb.w, x1.w, dp);
                        acc[t] += dp;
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
                const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
                mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
            }
        }
        if (lane < rows) {
            const float mv = mix_lane * (1.0f / float(hc));
            mixed[(size_t) lane * n_embd + (size_t) d] = mv;
            if constexpr (QUANT) s_mix[lane][col] = mv;
        }
    }
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < rows) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
        }
    }
}

// ---- 6D. Fused MoE Combine (Shared Gate + Routed Sum) + GR Tail Write (+ Optional DFlash2 Tap) ----

template <bool HAS_TAP>
__global__ void __launch_bounds__(128)
q4_moe_combine_gr_write_kernel(float* r,
                               const float* fo,
                               const float* sg,
                               const float* d,
                               const float* w,
                               const float* __restrict__ down_scale,
                               const int32_t* ids,
                               const float* inject,
                               float* tap_out,
                               int64_t tap_stride,
                               int n_embd, int n_used, int hc) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const int t = blockIdx.y;
    const size_t first = (size_t) t * (size_t) n_used;

    float fo_i = fo[(size_t) t * (size_t) n_embd + (size_t) i] * q4_sigmoid(sg[t]);
    float s = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        float wk = w[first + k];
        if (down_scale) wk *= down_scale[ids[first + k]];
        s += wk * d[(first + k) * (size_t) n_embd + (size_t) i];
    }
    fo_i += s;

    float tap_s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float gw = 2.0f * q4_sigmoid(inject[(size_t) t * (size_t) hc + (size_t) c] / float(hc));
        float* rp = r + ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd + (size_t) i;
        const float rv = fmaf(fo_i, gw, *rp);
        *rp = rv;
        if constexpr (HAS_TAP) tap_s += rv;
    }
    if constexpr (HAS_TAP) {
        tap_out[(size_t) t * (size_t) tap_stride + (size_t) i] = tap_s / float(hc);
    }
}

// Vectorized 128-bit float4 MoE combine + GR tail write + optional DFlash2 tap (STRATA_POLY_GR_FAST=1).
// Bit-for-bit identical to q4_moe_combine_gr_write_kernel (0-ULP).
template <bool HAS_TAP>
__global__ void __launch_bounds__(32)
q4_moe_combine_gr_write_vec4_kernel(float4* r4_,
                                    const float4* fo4_,
                                    const float* sg_,
                                    const float4* d4_,
                                    const float* w_,
                                    const float* __restrict__ down_scale,
                                    const int32_t* ids_,
                                    const float* inject_,
                                    float4* tap4_,
                                    int64_t tap_stride4,
                                    int n4, int n_used, int hc) {
    pdl_trigger();
    pdl_wait();
    float4* STRATA_PDL_RESTRICT r4 = r4_;
    const float4* STRATA_PDL_RESTRICT fo4 = fo4_;
    const float* STRATA_PDL_RESTRICT sg = sg_;
    const float4* STRATA_PDL_RESTRICT d4 = d4_;
    const float* STRATA_PDL_RESTRICT w = w_;
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    const float* STRATA_PDL_RESTRICT inject = inject_;
    float4* __restrict__ tap4 = tap4_;

    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= n4) return;
    const int t = blockIdx.y;
    const size_t first = (size_t) t * (size_t) n_used;

    const float g_sh = q4_sigmoid(sg[t]);
    const float4 f0 = fo4[(size_t) t * (size_t) n4 + (size_t) i4];
    float4 fo_v;
    {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
        fo_v = make_float4(f0.x * g_sh, f0.y * g_sh, f0.z * g_sh, f0.w * g_sh);
#else
        fo_v = make_float4(__fmul_rn(f0.x, g_sh), __fmul_rn(f0.y, g_sh), __fmul_rn(f0.z, g_sh), __fmul_rn(f0.w, g_sh));
#endif
    }
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < n_used; ++k) {
        float wk = w[first + k];
        if (down_scale) wk *= down_scale[ids[first + k]];
        const float4 dk = d4[(first + k) * (size_t) n4 + (size_t) i4];
        s.x = fmaf(wk, dk.x, s.x);
        s.y = fmaf(wk, dk.y, s.y);
        s.z = fmaf(wk, dk.z, s.z);
        s.w = fmaf(wk, dk.w, s.w);
    }
#if defined(__HIPCC__)
    {
#pragma clang fp contract(off)
        fo_v.x += s.x;
        fo_v.y += s.y;
        fo_v.z += s.z;
        fo_v.w += s.w;
    }
#else
    fo_v.x = __fadd_rn(fo_v.x, s.x);
    fo_v.y = __fadd_rn(fo_v.y, s.y);
    fo_v.z = __fadd_rn(fo_v.z, s.z);
    fo_v.w = __fadd_rn(fo_v.w, s.w);
#endif

    const float inv_hc = 1.0f / float(hc);
    float4 tap_s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int c = 0; c < hc; ++c) {
        const float gw = 2.0f * q4_sigmoid(inject[(size_t) t * (size_t) hc + (size_t) c] / float(hc));
        float4* rp = r4 + ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n4 + (size_t) i4;
        float4 rv = *rp;
        rv.x = fmaf(fo_v.x, gw, rv.x);
        rv.y = fmaf(fo_v.y, gw, rv.y);
        rv.z = fmaf(fo_v.z, gw, rv.z);
        rv.w = fmaf(fo_v.w, gw, rv.w);
        *rp = rv;
        if constexpr (HAS_TAP) {
            tap_s.x += rv.x;
            tap_s.y += rv.y;
            tap_s.z += rv.z;
            tap_s.w += rv.w;
        }
    }
    if constexpr (HAS_TAP) {
        (void) inv_hc;
        tap4[(size_t) t * (size_t) tap_stride4 + (size_t) i4] =
            make_float4(tap_s.x / float(hc), tap_s.y / float(hc), tap_s.z / float(hc), tap_s.w / float(hc));
    }
}

__global__ void __launch_bounds__(256)
q4_mul_sigmoid_q8_1_kernel(const float* att, const float* qg, QB* q8, int head_dim, int n_head) {
    pdl_trigger();
    pdl_wait();
    const int d_inner = n_head * head_dim;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= d_inner) return;
    const int t = blockIdx.y;
    const int h = idx / head_dim;
    const int d = idx - h * head_dim;
    const size_t att_i = (size_t) t * (size_t) d_inner + (size_t) idx;
    const size_t g_i = ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) (2 * head_dim) + (size_t) head_dim + (size_t) d;
    const float y = att[att_i] * q4_sigmoid(qg[g_i]);
    q8_put(q8 + (size_t) t * (size_t) (d_inner >> 5), idx, y);
}

}  // namespace

#if !defined(STRATA_HIP_GFX906)
void q4_draft_head_indexed_gemv(const void* w, uint32_t type, const int32_t* ids, const float* x,
                                const void* xq, float* y, int width, int count, int cols, void* stream) {
    if (!q4_hip_is_wave32())
        throw std::runtime_error("indexed draft head requires warpSize == 32");
    if (cols < 1 || cols > 8) throw std::invalid_argument("indexed draft head expects 1..8 columns");
    const QB* q = static_cast<const QB*>(xq);
    switch (type) {
    case 0: case 1: case 30:
        return q4_draft_head_indexed_float(w, type, ids, x, y, width, count, cols, stream);
    case 8:  indexed_quant(static_cast<const Q80B*>(w), ids, q, y, width, count, cols, cs(stream)); break;
    case 12: indexed_quant(static_cast<const Q4KB*>(w), ids, q, y, width, count, cols, cs(stream)); break;
    case 13: indexed_quant(static_cast<const Q5KB*>(w), ids, q, y, width, count, cols, cs(stream)); break;
    case 14: indexed_quant(static_cast<const Q6KB*>(w), ids, q, y, width, count, cols, cs(stream)); break;
    default: throw std::invalid_argument("unsupported indexed draft head type");
    }
    launched("indexed draft head");
}
#endif

// ---- Host Launch Wrappers ----

void q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq,
                      int n_embd, int hc, int rows, float eps, void* stream, void* i8m_xq, void* xn_f16,
                      int gr_xn_stride) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_norm_quant: quantized path requires n_embd % 32 == 0");
    if (!xq && (xn_f16 != nullptr || i8m_xq != nullptr)) {
#if !defined(__HIPCC__)
        throw std::invalid_argument("q4_gr_norm_quant: xn_f16/i8m_xq fast path requires HIP");
#else
        void* const fast_out = xn_f16 ? xn_f16 : i8m_xq;
        if (n_embd != 2048 || !xn ||
            ((reinterpret_cast<uintptr_t>(r) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(xn) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(w_norm) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(fast_out) & 15u) != 0u)) {
            throw std::invalid_argument("q4_gr_norm_quant: xn_f16/i8m_xq requires n_embd==2048 and 16B-aligned pointers");
        }
        if (xn_f16 && gr_xn_stride != 0 && (gr_xn_stride < hc * n_embd || (gr_xn_stride & 7) != 0)) {
            throw std::invalid_argument("q4_gr_norm_quant: invalid gr_xn_stride");
        }
#endif
    }
    if (xq) {
        launch_pdl(q4_gr_norm_kernel<false, true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   const_cast<float*>(r), (const float*) nullptr, (const float*) nullptr, w_norm, xn, (QB*) xq,
                   (void*) nullptr, n_embd, hc, rows, eps, (float*) nullptr, 0);
    } else if (xn_f16 && n_embd == 2048) {
        launch_pdl(q4_gr_norm_kernel<false, false, true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   const_cast<float*>(r), (const float*) nullptr, (const float*) nullptr, w_norm, xn, (QB*) nullptr,
                   xn_f16, n_embd, hc, rows, eps, (float*) nullptr, gr_xn_stride);
    } else {
        launch_pdl(q4_gr_norm_kernel<false, false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   const_cast<float*>(r), (const float*) nullptr, (const float*) nullptr, w_norm, xn, (QB*) nullptr,
                   i8m_xq, n_embd, hc, rows, eps, (float*) nullptr, 0);
    }
    launched("q4_gr_norm_quant");
}

void q4_gr_write(float* r, const float* block_out, const float* inject,
                 int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    launch_pdl(q4_gr_write_kernel, dim3(rows * hc), dim3(256), 0, cs(stream), r, block_out, inject, n_embd, hc);
    launched("q4_gr_write");
}

void q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject,
                            const float* w_norm, float* xn, void* xq,
                            int n_embd, int hc, int rows, float eps, void* stream, void* i8m_xq, void* xn_f16,
                            int gr_xn_stride) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_write_norm_quant: quantized path requires n_embd % 32 == 0");
    if (!xq && (xn_f16 != nullptr || i8m_xq != nullptr)) {
#if !defined(__HIPCC__)
        throw std::invalid_argument("q4_gr_write_norm_quant: xn_f16/i8m_xq fast path requires HIP");
#else
        void* const fast_out = xn_f16 ? xn_f16 : i8m_xq;
        if (n_embd != 2048 || !xn ||
            ((reinterpret_cast<uintptr_t>(r) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(xn) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(w_norm) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(fast_out) & 15u) != 0u)) {
            throw std::invalid_argument("q4_gr_write_norm_quant: xn_f16/i8m_xq requires n_embd==2048 and 16B-aligned pointers");
        }
        if (xn_f16 && gr_xn_stride != 0 && (gr_xn_stride < hc * n_embd || (gr_xn_stride & 7) != 0)) {
            throw std::invalid_argument("q4_gr_write_norm_quant: invalid gr_xn_stride");
        }
#endif
    }
    if (xq) {
        launch_pdl(q4_gr_norm_kernel<true, true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   r, block_out, prev_inject, w_norm, xn, (QB*) xq, (void*) nullptr, n_embd, hc, rows, eps,
                   (float*) nullptr, 0);
    } else if (xn_f16 && n_embd == 2048) {
        launch_pdl(q4_gr_norm_kernel<true, false, true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   r, block_out, prev_inject, w_norm, xn, (QB*) nullptr, xn_f16, n_embd, hc, rows, eps,
                   (float*) nullptr, gr_xn_stride);
    } else {
        launch_pdl(q4_gr_norm_kernel<true, false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   r, block_out, prev_inject, w_norm, xn, (QB*) nullptr, i8m_xq, n_embd, hc, rows, eps,
                   (float*) nullptr, 0);
    }
    launched("q4_gr_write_norm_quant");
}

void q4_gr_norm_rs_quant(float* r, const float* block_out, const float* prev_inject, const float* w_norm,
                         float* rs, float* xn, void* xq, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && n_embd % 32 != 0)
        throw std::invalid_argument("q4_gr_norm_rs_quant: quantized path requires n_embd % 32 == 0");
    const dim3 grid(rows * hc), block(256);
    float* bo = const_cast<float*>(block_out);
    if (block_out && xq)
        launch_pdl(q4_gr_norm_kernel<true, true>, grid, block, 0, cs(stream), r, bo, prev_inject, w_norm, xn, (QB*) xq,
                   (void*) nullptr, n_embd, hc, rows, eps, rs, 0);
    else if (block_out)
        launch_pdl(q4_gr_norm_kernel<true, false>, grid, block, 0, cs(stream), r, bo, prev_inject, w_norm, xn,
                   (QB*) nullptr, (void*) nullptr, n_embd, hc, rows, eps, rs, 0);
    else if (xq)
        launch_pdl(q4_gr_norm_kernel<false, true>, grid, block, 0, cs(stream), r, (const float*) nullptr,
                   (const float*) nullptr, w_norm, xn, (QB*) xq, (void*) nullptr, n_embd, hc, rows, eps, rs, 0);
    else
        launch_pdl(q4_gr_norm_kernel<false, false>, grid, block, 0, cs(stream), r, (const float*) nullptr,
                   (const float*) nullptr, w_norm, xn, (QB*) nullptr, (void*) nullptr, n_embd, hc, rows, eps, rs, 0);
    launched("q4_gr_norm_rs_quant");
}

void q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject,
                            int hc_lr, int hc, int rows, void* stream, uint16_t* lo_bf16) {
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_split_silu_quant: quantized path requires hc_lr % 32 == 0");
    if (lo_xq)
        q4_gr_silu_kernel<true, true><<<rows, 256, 0, cs(stream)>>>(lo_inj, lo, (QB*) lo_xq, inject, hc_lr, hc, lo_bf16);
    else
        q4_gr_silu_kernel<true, false><<<rows, 256, 0, cs(stream)>>>(lo_inj, lo, nullptr, inject, hc_lr, hc, lo_bf16);
    launched("q4_gr_split_silu_quant");
}

void q4_gr_silu_quant(float* lo, void* lo_xq, int hc_lr, int hc, int rows, void* stream, uint16_t* lo_bf16) {
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_silu_quant: quantized path requires hc_lr % 32 == 0");
    if (lo_xq)
        q4_gr_silu_kernel<false, true><<<rows, 256, 0, cs(stream)>>>(nullptr, lo, (QB*) lo_xq, nullptr, hc_lr, hc, lo_bf16);
    else
        q4_gr_silu_kernel<false, false><<<rows, 256, 0, cs(stream)>>>(nullptr, lo, nullptr, nullptr, hc_lr, hc, lo_bf16);
    launched("q4_gr_silu_quant");
}

void q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq,
                           int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    if (mixed_xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_gate_mean_quant: quantized path requires n_embd % 32 == 0");
    if (mixed_xq) {
        if (hc == 4)
            q4_gr_gate_mean_kernel<true, 4><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, (QB*) mixed_xq, n_embd, 4);
        else
            q4_gr_gate_mean_kernel<true, 0><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, (QB*) mixed_xq, n_embd, hc);
    } else {
        if (hc == 4)
            q4_gr_gate_mean_kernel<false, 4><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, nullptr, n_embd, 4);
        else
            q4_gr_gate_mean_kernel<false, 0><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, nullptr, n_embd, hc);
    }
    launched("q4_gr_gate_mean_quant");
}

bool q4_gr_up_mean_tc(const uint16_t* lo, const uint16_t* wup, const float* r, const float* rs, const float* w_norm,
                      float* mixed, void* mixed_xq, int n, int n_embd, int hc, int k, void* stream) {
#if defined(__HIPCC__)
    (void) lo, (void) wup, (void) r, (void) rs, (void) w_norm, (void) mixed, (void) mixed_xq, (void) n, (void) n_embd,
        (void) hc, (void) k, (void) stream;
    return false;
#else
    const auto a16 = [](const void* p) { return ((uintptr_t) p & 15u) == 0; };
    const auto a8 = [](const void* p) { return ((uintptr_t) p & 7u) == 0; };
    if (!q4_device_sm80() || n <= 0 || hc != 4 || n_embd % 32 != 0 || k % 32 != 0 || !lo || !wup || !a16(lo) ||
        !a16(wup) || !a16(r) || !a16(rs) || !a8(w_norm) || !a8(mixed) || ((uintptr_t) mixed_xq & 3u) != 0)
        return false;
    const dim3 grid((unsigned) (n_embd / 32), (unsigned) ((n + 127) / 128));
    if (mixed_xq)
        q4_gr_up_mean_tc_kernel<true><<<grid, 256, 0, cs(stream)>>>(lo, wup, r, rs, w_norm, mixed, (QB*) mixed_xq, n, n_embd, k);
    else
        q4_gr_up_mean_tc_kernel<false><<<grid, 256, 0, cs(stream)>>>(lo, wup, r, rs, w_norm, mixed, nullptr, n, n_embd, k);
    launched("q4_gr_up_mean_tc");
    return true;
#endif
}

void q4_ple_gate_norm(const float* ple_k, const float* ple_v, const float* hidden,
                      const float* w_norm_key, const float* w_norm_query, const float* w_norm_conv,
                      float* gated, float* conv_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    q4_ple_gate_norm_kernel<<<rows * hc, 256, 0, cs(stream)>>>(
        ple_k, ple_v, hidden, w_norm_key, w_norm_query, w_norm_conv, gated, conv_in, n_embd, hc, eps);
    launched("q4_ple_gate_norm");
}

void q4_ple_conv_res(const float* conv_in, const float* gated, const float* w_conv,
                     float* hist, float* hidden, int channels, int conv_k, int dil, int rows,
                     void* stream, void* snap, size_t stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf) {
    if (rows <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res: hist_len must be 1..16");
    if (rows >= 32 && (!snap || !snaps)) {
        q4_ple_conv_res_batch_kernel<<<dim3(grid_div(channels, 256), rows), 256, 0, cs(stream)>>>(
            conv_in, gated, w_conv, hist, hidden, channels, conv_k, dil);
        q4_ple_hist_update_kernel<<<grid_div(channels, 256), 256, 0, cs(stream)>>>(
            conv_in, hist, channels, hlen, rows);
    } else {
        q4_ple_conv_res_kernel<<<grid_div(channels, 256), 256, 0, cs(stream)>>>(
            conv_in, gated, w_conv, hist, hidden, channels, conv_k, dil, rows, snap, stride, snaps, snap_fmt, snap_ovf);
    }
    launched("q4_ple_conv_res");
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
void q4_ple_conv_res_ro(const float* conv_in, const float* gated, const float* w_conv,
                        const float* hist, float* ro_in, float* hidden,
                        int channels, int conv_k, int dil, int rows, void* stream) {
    if (rows <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res_ro: hist_len must be 1..16");
    q4_ple_conv_res_ro_kernel<<<grid_div(channels, 256), 256, 0, cs(stream)>>>(
        conv_in, gated, w_conv, hist, ro_in, hidden, channels, conv_k, dil, rows);
    launched("q4_ple_conv_res_ro");
}

void q4_ple_hist_commit(const float* ro_in, float* hist, int channels, int conv_k, int dil,
                        int n_keep, const Q4CommitPath* path, void* stream) {
    if (n_keep <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_hist_commit: hist_len must be 1..16");
    Q4CommitPath p{};
    if (path) p = *path;
    q4_ple_hist_commit_kernel<<<grid_div(channels, 256), 256, 0, cs(stream)>>>(
        ro_in, hist, channels, hlen, n_keep, p, path != nullptr);
    launched("q4_ple_hist_commit");
}

void q4_ple_conv_res_ro_tree(const float* conv_in, const float* gated, const float* w_conv,
                             const float* hist, float* ro_in, float* hidden,
                             const PolyTreeSpec* d_tree, int channels, int conv_k, int dil, int rows, void* stream) {
    if (rows <= 0) return;
    if (rows > 8) throw std::invalid_argument("q4_ple_conv_res_ro_tree: rows must be 1..8");
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res_ro_tree: hist_len must be 1..16");
    q4_ple_conv_res_ro_tree_kernel<<<grid_div(channels, 256), 256, 0, cs(stream)>>>(
        conv_in, gated, w_conv, hist, ro_in, hidden, d_tree, channels, conv_k, dil, rows);
    launched("q4_ple_conv_res_ro_tree");
}

void q4_tree_build_dense_sel(const PolyTreeSpec* d_tree, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                             int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0) return;
    q4_tree_build_dense_sel_kernel<<<rows, 256, 0, cs(stream)>>>(d_tree, sel_ids, sel_cap, sel_count, (long long) pos, at);
    launched("q4_tree_build_dense_sel");
}

void q4_kv_compact_all_layers(const Q4KvCompactLayer* d_layers, int n_layers, int kv_mode,
                              int n_kv, int head_dim, size_t q8_rs, int64_t pos0, int n_keep,
                              Q4CommitPath path, void* stream) {
    if (n_layers <= 0 || n_keep <= 1) return;
    const size_t nvfp4_row_b = kv_nvfp4_bytes_per_row(n_kv, head_dim);
    const size_t elems = (kv_mode == 2) ? nvfp4_row_b : (size_t) n_kv * (size_t) head_dim;
    q4_kv_compact_all_layers_kernel<<<dim3(grid_div(elems, 256), (unsigned) n_layers), 256, 0, cs(stream)>>>(
        d_layers, kv_mode, n_kv, head_dim, q8_rs, nvfp4_row_b, (long long) pos0, n_keep, path);
    launched("q4_kv_compact_all_layers");
}

void q4_compact_rows_f32(float* buf, size_t row_floats, int n_keep, Q4CommitPath path, void* stream) {
    if (!buf || row_floats == 0 || n_keep <= 1) return;
    q4_compact_rows_f32_kernel<<<grid_div(row_floats, 256), 256, 0, cs(stream)>>>(buf, row_floats, n_keep, path);
    launched("q4_compact_rows_f32");
}
#endif

void q4_ple_conv_res_seqs(const float* conv_in, const float* gated, const float* w_conv,
                          const SeqStates& seqs, float* hidden, int channels, int conv_k, int dil, void* stream) {
    if (seqs.n < 1 || seqs.n > SeqStates::kMax)
        throw std::invalid_argument("q4_ple_conv_res_seqs: 1 to 32 sequences");
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res_seqs: hist_len must be 1..16");
    q4_ple_conv_res_seqs_kernel<<<dim3(grid_div(channels, 256), seqs.n), 256, 0, cs(stream)>>>(
        conv_in, gated, w_conv, seqs, hidden, channels, conv_k, dil);
    launched("q4_ple_conv_res_seqs");
}

void q4_idx_store_pool(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, float* idx_pool,
                       int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                       int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                       const long long* at, const int32_t* block_axes) {
    if (rows <= 0) return;
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool: idx_dim must be a multiple of 32 up to 256");
    if (rows <= kIdxRawRing - idx_block) {
        q4_idx_store_pool_small_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, idx_pool, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, at, block_axes);
    } else {
        if (at) throw std::invalid_argument("q4_idx_store_pool: device `at` is only for small decode/window rows");
        q4_idx_pool_only_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, idx_pool, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, block_axes);
        q4_idx_save_tail_kernel<<<1, idx_dim, 0, cs(stream)>>>(
            idx_kraw, idx_raw_ring, idx_dim, idx_block, (long long) pos, rows);
    }
    launched("q4_idx_store_pool");
}

void q4_idx_store_pool_seqs(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqs& seqs,
                            const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                            int sections, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (rows > Q4IdxSeqs::kMax) throw std::invalid_argument("q4_idx_store_pool_seqs: too many rows");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool_seqs: bad idx_dim");
    q4_idx_store_pool_seqs_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
        idx_kraw, w_k_norm, seqs, at, idx_dim, idx_block, n_rot, theta_scale, sections, eps);
    launched("q4_idx_store_pool_seqs");
}

namespace {
// q4_qsa_score_tiled(): tests compare the kernels; STRATA_QSA_TILED=0 keeps the warp-per-block scoring kernel and
// the per-thread-range top-k
bool g_qsa_score_tiled = [] { const char* v = std::getenv("STRATA_QSA_TILED"); return !(v && std::atoi(v) == 0); }();
}  // namespace

void q4_qsa_score_tiled(bool on) { g_qsa_score_tiled = on; }

void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                  int max_blocks, int idx_heads, int idx_dim, int idx_block,
                  int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || max_blocks <= 0) return;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (q4_qsa_select_v2_enabled() &&
        q4_qsa_score_v2(idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                        pos, rows, stream, at)) {
        return;
    }
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (g_qsa_score_tiled &&
        q4_qsa_score_hip(idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                         pos, rows, stream, at)) {
        return;
    }
#endif
    if (g_qsa_score_tiled && idx_dim == 128 && rows >= 16) {
        const dim3 tiles(grid_div(max_blocks, kScB), grid_div(rows, kScT));
        q4_qsa_score_tiled_kernel<<<tiles, 256, 0, cs(stream)>>>(
            idx_q, idx_pool, score, score_stride, max_blocks, rows, idx_heads, idx_dim, idx_block, (long long) pos, at);
        launched("q4_qsa_score");
        return;
    }
    const dim3 blocks(grid_div(max_blocks, 8), rows);
    q4_qsa_score_kernel<<<blocks, 256, 0, cs(stream)>>>(
        idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at);
    launched("q4_qsa_score");
}

void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                 int top_blocks, int idx_block, int64_t pos, int rows, void* stream, const long long* at,
                 uint32_t* sel_mask, int mask_words) {
    if (rows <= 0) return;
    const bool want_mask = (sel_mask != nullptr && mask_words > 0);
    if (!want_mask && sel_ids == nullptr) {
        throw std::invalid_argument("q4_qsa_topk: sel_ids and sel_mask cannot both be null");
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (!want_mask && q4_qsa_select_v2_enabled() &&
        q4_qsa_topk_v2(score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, pos, rows, stream,
                       at)) {
        return;
    }
#endif
    if (want_mask || g_qsa_score_tiled) {
        q4_qsa_topk_coal_kernel<<<rows, 256, 0, cs(stream)>>>(
            score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, (long long) pos, at,
            want_mask ? sel_mask : nullptr, want_mask ? mask_words : 0);
        launched("q4_qsa_topk");
        return;
    }
    q4_qsa_topk_kernel<<<rows, 256, 0, cs(stream)>>>(
        score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, (long long) pos, at);
    launched("q4_qsa_topk");
}

namespace {
__device__ __forceinline__ void qsa_copy_row(uint8_t* dst, const uint8_t* src, int bytes, int lane) {
    if ((bytes & 15) == 0) {
        const uint4* s4 = (const uint4*) src;
        uint4* d4 = (uint4*) dst;
        for (int i = lane; i < (bytes >> 4); i += 32) d4[i] = s4[i];
    } else {
        for (int i = lane; i < bytes; i += 32) dst[i] = src[i];
    }
}

// Row r of `src` into row k of `dst`, by a warp.  q4: src holds Q4_0 rows (K in plane 0, V in plane 2), each written
// as Q8_0 codes and scales exactly as dequant_q4_to_q8_kernel writes them (one Q4_0 block a lane).
__device__ __forceinline__ void qsa_copy_cell(const KvRows& dst, long long k, const KvRows& src, long long r,
                                              const KvRowSize& sz, bool q4, int lane) {
    if (!q4) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (sz.rb[i] > 0) qsa_copy_row((uint8_t*) dst.p[i] + k * sz.rb[i], src.p[i] + r * sz.rb[i], sz.rb[i], lane);
        return;
    }
#pragma unroll
    for (int h = 0; h < 4; h += 2) {
        const uint8_t* in = src.p[h] + r * sz.q4;
        int8_t* codes = (int8_t*) dst.p[h] + k * sz.rb[h];
        uint16_t* scales = (uint16_t*) (dst.p[h + 1] + k * sz.rb[h + 1]);
        const int nb = sz.rb[h + 1] / (int) sizeof(uint16_t);
        for (int b = lane; b < nb; b += 32) {
            const uint8_t* blk = in + (size_t) b * 18;   // block_q4_0: fp16 d, then 16 bytes of nibbles
            scales[b] = (uint16_t) (blk[0] | (blk[1] << 8));
            int8_t* cr = codes + b * 32;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = blk[2 + j];
                cr[j] = (int8_t) ((int) (byte & 0x0F) - 8);
                cr[j + 16] = (int8_t) ((int) (byte >> 4) - 8);
            }
        }
    }
}

// One warp a selected cell: the first warp to stamp cell c with this epoch copies its K/V row into row c of the
// staging arrays, from the VRAM ring where the ring still holds it (c >= ring_lo), else from the pinned host copy
// through its device mapping.  The warps that find the stamp already set leave it to that one.
__global__ void q4_qsa_gather_kernel(const int32_t* __restrict__ sel_ids, int sel_cap,
                                     const int32_t* __restrict__ sel_count, int rows, uint32_t* __restrict__ stamp,
                                     uint32_t epoch, long long ring_lo, int ring, KvRows dev, KvRows host, KvRows dst,
                                     KvRowSize sz) {
    const long long w = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const long long t = w / sel_cap;
    const int j = (int) (w - t * sel_cap);
    if (t >= rows || j >= sel_count[t]) return;
    const long long c = sel_ids[t * sel_cap + j];
    uint32_t old = 0;
    if (lane == 0) old = atomicExch(stamp + c, epoch);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old == epoch) return;
    const bool hit = c >= ring_lo;
    qsa_copy_cell(dst, c, hit ? dev : host, hit ? c % ring : c, sz, !hit && sz.q4 > 0, lane);
}

// One warp a selected cell: row t * sel_cap + j of `dst` takes cell sel_ids[t, j] from the ring (c >= ring_lo), else
// from the layer's cache of older cells where it holds that cell (slot_cell[cell_slot[c]] == c), else from pinned RAM;
// `slots` [t, j] names that row, for the attend that reads `dst` through it.
__global__ void q4_qsa_gather_slots_kernel(const int32_t* __restrict__ sel_ids, int sel_cap,
                                           const int32_t* __restrict__ sel_count, int rows, long long ring_lo,
                                           int ring, KvRows dev, KvRows host, KvRows dst,
                                           int32_t* __restrict__ slots, KvRowSize sz, QsaMissCache mc) {
    const long long w = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const long long t = w / sel_cap;
    const int j = (int) (w - t * sel_cap);
    if (t >= rows || j >= sel_count[t]) return;
    const long long k = t * sel_cap + j;
    const long long c = sel_ids[k];
    if (c < 0) return;
    const KvRows* src = &host;
    long long r = c;
    bool q4 = sz.q4 > 0;
    if (c >= ring_lo) {
        src = &dev;
        r = c % ring;
        q4 = false;
    } else if (mc.rows > 0) {
        const int s = mc.cell_slot[c];
        if (s >= 0 && s < mc.rows && mc.slot_cell[s] == (int32_t) c) {
            src = &mc.buf;
            r = s;
            q4 = false;
        }
    }
    qsa_copy_cell(dst, k, *src, r, sz, q4, lane);
    if (lane == 0) slots[k] = (int32_t) k;
}

// After the gather: each cell it read from pinned RAM (older than the ring, not in the cache), once a call (the stamp),
// takes the next slot of the layer's cache, copied from the row the gather put it in.  At most mc.rows a call
// (*mc.added counts them, zeroed before), so that no two cells of a call take one slot.
__global__ void q4_qsa_cache_add_kernel(const int32_t* __restrict__ sel_ids, int sel_cap,
                                        const int32_t* __restrict__ sel_count, int rows, long long ring_lo,
                                        uint32_t* __restrict__ stamp, uint32_t epoch, KvRows dst, KvRowSize sz,
                                        QsaMissCache mc) {
    const long long w = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const long long t = w / sel_cap;
    const int j = (int) (w - t * sel_cap);
    if (t >= rows || j >= sel_count[t]) return;
    const long long k = t * sel_cap + j;
    const long long c = sel_ids[k];
    if (c < 0 || c >= ring_lo) return;
    int s = -1;
    if (lane == 0 && atomicExch(stamp + c, epoch) != epoch) {
        const int cur = atomicOr(mc.cell_slot + c, 0);
        if (!(cur >= 0 && cur < mc.rows && atomicOr(mc.slot_cell + cur, 0) == (int32_t) c)) {
            if (atomicAdd(mc.added, 1u) < (unsigned) mc.rows) {
                s = (int) (atomicAdd(mc.clock, 1u) % (unsigned) mc.rows);
                atomicExch(mc.slot_cell + s, -1);
            }
        }
    }
    s = __shfl_sync(0xffffffffu, s, 0);
    if (s < 0) return;
    qsa_copy_cell(mc.buf, s, dst, k, sz, false, lane);
    __syncwarp();
    __threadfence();
    if (lane == 0) {
        atomicExch(mc.slot_cell + s, (int32_t) c);
        atomicExch(mc.cell_slot + c, s);
    }
}
}  // namespace

void q4_qsa_gather_slots(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, long long ring_lo,
                         int ring, KvRows dev, KvRows host, KvRows dst, int32_t* slots, KvRowSize sz, void* stream,
                         const QsaMissCache* mc, uint32_t* stamp, uint32_t epoch) {
    if (rows <= 0 || sel_cap <= 0) return;
    const long long warps = (long long) rows * sel_cap;
    const int threads = 256;
    const unsigned blocks = (unsigned) ((warps * 32 + threads - 1) / threads);
    const QsaMissCache none{};
    const bool cache = mc && mc->rows > 0 && stamp;
    q4_qsa_gather_slots_kernel<<<blocks, threads, 0, cs(stream)>>>(sel_ids, sel_cap, sel_count, rows, ring_lo, ring,
                                                                  dev, host, dst, slots, sz, cache ? *mc : none);
    if (!cache) {
        launched("q4_qsa_gather_slots");
        return;
    }
    (void) cudaMemsetAsync(mc->added, 0, sizeof(uint32_t), cs(stream));   // an error shows in launched()
    q4_qsa_cache_add_kernel<<<blocks, threads, 0, cs(stream)>>>(sel_ids, sel_cap, sel_count, rows, ring_lo, stamp,
                                                               epoch, dst, sz, *mc);
    launched("q4_qsa_gather_slots");
}

void q4_qsa_gather(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, uint32_t* stamp,
                   uint32_t epoch, long long ring_lo, int ring, KvRows dev, KvRows host, KvRows dst, KvRowSize sz,
                   void* stream) {
    if (rows <= 0 || sel_cap <= 0) return;
    const long long warps = (long long) rows * sel_cap;
    const int threads = 256;
    const long long blocks = (warps * 32 + threads - 1) / threads;
    q4_qsa_gather_kernel<<<(unsigned) blocks, threads, 0, cs(stream)>>>(sel_ids, sel_cap, sel_count, rows, stamp,
                                                                       epoch, ring_lo, ring, dev, host, dst, sz);
    launched("q4_qsa_gather");
}

namespace {
bool g_qsa_g8 = true;   // q4_qsa_attend_g8(): tests compare the two batch instances
}  // namespace

void q4_qsa_attend_g8(bool on) { g_qsa_g8 = on; }

void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (rows <= 0) return;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (q4_qsa_v3_enabled() &&
        q4_qsa_attend_v3(q, keys, vals, kq8, vq8, nullptr, nullptr, sel_ids, sel_cap, sel_count,
                         out, part_buf, part_floats, dim, n_head, n_kv, rows, scale, ring, stream)) {
        return;
    }
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (g_qsa_g8 &&
        q4_qsa_attend_hip(q, keys, vals, kq8, vq8, sel_ids, sel_cap, sel_count,
                          out, dim, n_head, n_kv, rows, scale, ring, stream)) {
        return;
    }
#endif
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % 32) != 0 || G < 1 || G > 16 || n_head % n_kv != 0)
        throw std::invalid_argument("q4_qsa_attend: unsupported head geometry");
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = (size_t) rows * n_head * n_chunks * dim;
    const size_t ml_floats = (size_t) rows * n_head * n_chunks;
    const size_t need_floats = acc_floats + 2 * ml_floats;

    if (rows <= 16 && part_buf != nullptr && part_floats >= need_floats) {
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        const dim3 blocks(n_chunks, n_kv, rows);
        if (is_q8) {
            if (G <= 8)
                q4_qsa_attend_split_kernel<true, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_split_kernel<true, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        } else {
            if (G <= 8)
                q4_qsa_attend_split_kernel<false, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_split_kernel<false, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        }
        q4_qsa_merge_kernel<<<dim3(n_head, rows), 256, 0, cs(stream)>>>(
            part_acc, part_m, part_l, out, n_chunks, dim, n_head);
    } else {
        const dim3 blocks(n_kv, rows);
        if (G == 8 && g_qsa_g8) {
            if (is_q8)
                q4_qsa_attend_batch_kernel<true, 8, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<false, 8, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        } else if (is_q8) {
            if (G <= 8)
                q4_qsa_attend_batch_kernel<true, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<true, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        } else {
            if (G <= 8)
                q4_qsa_attend_batch_kernel<false, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<false, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        }
    }
    launched("q4_qsa_attend");
}

void q4_mtp_eh_concat(const float* e, const float* h, const float* w_enorm, const float* w_hnorm,
                      float* eh_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    q4_mtp_eh_concat_kernel<<<rows * hc, 256, 0, cs(stream)>>>(
        e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, eps);
    launched("q4_mtp_eh_concat");
}

void q4_split_2d(const float* in, float* out_a, float* out_b, int na, int nb, int rows, void* stream) {
    if (rows <= 0) return;
    const size_t total = (size_t) rows * (na + nb);
    q4_split_2d_kernel<<<grid_div(total, 256), 256, 0, cs(stream)>>>(in, out_a, out_b, na, nb, rows);
    launched("q4_split_2d");
}

void q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                         float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                         const float* dt, const float* a, float* state, const float* o_norm,
                         float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                         float eps, void* stream, void* snap_past, void* snap_state,
                         size_t stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf) {
    if (rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const unsigned sn_p = snap_past ? snaps : 0u;
    const unsigned sn_s = snap_state ? snaps : 0u;

    launch_pdl(q4_gdn_conv_l2_gates_kernel, dim3(conv_heads + 1), dim3(s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
               s_dim, k_heads, v_heads, rows, eps, snap_past, stride, sn_p, snap_fmt, snap_ovf);
    launched("q4_gdn_conv_l2_gates");

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    launch_pdl(q4_gdn_state_reg_kernel<4>, dim3(blocks), dim3(threads), 0, cs(stream),
               qkv_tmp, alpha_tmp, beta_tmp, state, out, s_dim, v_heads, k_heads, rows, snap_state, stride, sn_s,
               snap_fmt, snap_ovf);
    launched("q4_gdn_state_reg");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) out_xq, s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) nullptr, s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant");
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
void q4_gdn_decode_fused_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                            const float* past, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                            const float* dt, const float* a, const float* state, const float* o_norm,
                            float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                            float eps, void* stream) {
    if (rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused_ro: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;

    launch_pdl(q4_gdn_conv_l2_gates_ro_kernel, dim3(conv_heads + 1), dim3(s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a,
               s_dim, k_heads, v_heads, rows, eps);
    launched("q4_gdn_conv_l2_gates_ro");

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    launch_pdl(q4_gdn_state_reg_ro_kernel<4>, dim3(blocks), dim3(threads), 0, cs(stream),
               ro_qkv, ro_alpha, ro_beta, state, out, s_dim, v_heads, k_heads, rows);
    launched("q4_gdn_state_reg_ro");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) out_xq, s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) nullptr, s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant");
}

void q4_gdn_commit_all_layers(const Q4GdnRoLayer* d_layers, int n_layers,
                              int s_dim, int v_heads, int k_heads, int n_keep,
                              const Q4CommitPath* path, void* stream) {
    if (n_layers <= 0 || n_keep <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_commit_all_layers: requires s_dim == 128");
    const int columns = std::min(s_dim, 128 / WARP);
    const int state_blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int conv_heads = 2 * k_heads + v_heads;
    const int threads = columns * WARP;   // 128 == s_dim
    Q4CommitPath p{};
    if (path) p = *path;
    q4_gdn_commit_all_layers_kernel<4><<<dim3((unsigned) (state_blocks + conv_heads), (unsigned) n_layers),
                                         dim3((unsigned) threads), 0, cs(stream)>>>(
        d_layers, s_dim, v_heads, k_heads, n_keep, state_blocks, p, path != nullptr);
    launched("q4_gdn_commit_all_layers");
}

void q4_gdn_decode_fused_ro_tree(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const float* past, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                                 const float* dt, const float* a, const float* state, const float* o_norm,
                                 float* out, void* out_xq, const PolyTreeSpec* d_tree,
                                 int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (s_dim != 128 || rows > 8)
        throw std::invalid_argument("q4_gdn_decode_fused_ro_tree: requires s_dim == 128 and rows <= 8");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;

    launch_pdl(q4_gdn_conv_l2_gates_ro_tree_kernel, dim3(conv_heads + 1), dim3(s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a, d_tree,
               s_dim, k_heads, v_heads, rows, eps);
    launched("q4_gdn_conv_l2_gates_ro_tree");

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    launch_pdl(q4_gdn_state_reg_ro_tree_kernel<4>, dim3(blocks), dim3(threads), 0, cs(stream),
               ro_qkv, ro_alpha, ro_beta, state, out, d_tree, s_dim, v_heads, k_heads, rows);
    launched("q4_gdn_state_reg_ro_tree");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) out_xq, s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) nullptr, s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant");
}
#endif

void q4_gdn_decode_fused_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const SeqStates& seqs_conv, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                              const float* dt, const float* a, const SeqStates& seqs_gdn, const float* o_norm,
                              float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                              float eps, void* stream) {
    if (rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused_seqs: requires s_dim == 128");
    if (seqs_conv.n < 1 || seqs_conv.n > SeqStates::kMax || seqs_gdn.n != seqs_conv.n)
        throw std::invalid_argument("q4_gdn_decode_fused_seqs: 1 to 32 sequences");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;

    launch_pdl(q4_gdn_conv_l2_gates_seqs_kernel, dim3((unsigned) (conv_heads + 1), (unsigned) seqs_conv.n),
               dim3((unsigned) s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, seqs_conv, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
               s_dim, k_heads, v_heads, eps);
    launched("q4_gdn_conv_l2_gates_seqs");

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    launch_pdl(q4_gdn_state_reg_seqs_kernel<4>, dim3((unsigned) blocks, (unsigned) seqs_gdn.n),
               dim3((unsigned) threads), 0, cs(stream),
               qkv_tmp, alpha_tmp, beta_tmp, seqs_gdn, out, s_dim, v_heads, k_heads);
    launched("q4_gdn_state_reg_seqs");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3((unsigned) (rows * v_heads)), dim3((unsigned) s_dim),
                   0, cs(stream), out, qkv_gate, o_norm, (QB*) out_xq, s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3((unsigned) (rows * v_heads)), dim3((unsigned) s_dim),
                   0, cs(stream), out, qkv_gate, o_norm, (QB*) nullptr, s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant");
}

void q4_swiglu_clamp_q8_1(const float* gate, const float* up, void* q8, int n, int rows, float limit, void* stream) {
    if (rows <= 0) return;
    if (n % 32 != 0) throw std::invalid_argument("q4_swiglu_clamp_q8_1: requires n % 32 == 0");
    launch_pdl(q4_swiglu_clamp_q8_1_kernel, dim3(grid_div(n, 256), rows), dim3(256), 0, cs(stream),
               gate, up, (QB*) q8, n, limit);
    launched("q4_swiglu_clamp_q8_1");
}

template <int MAX_T>
void launch_gr_down_q8(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                       int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq) {
        launch_pdl(q4_gr_down_q8_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q80B*) w, (const QB*) xn_xq, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    } else {
        launch_pdl(q4_gr_down_q8_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q80B*) w, (const QB*) xn_xq, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
    }
}

template <int MAX_T>
void launch_gr_down_q6k(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                        int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_q6k_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q6KB*) w, (const QB*) xn_xq, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_q6k_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q6KB*) w, (const QB*) xn_xq, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_down_bf16(const void* w, const float* xn_f32, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                         int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_bf16_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const uint16_t*) w, xn_f32, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_bf16_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const uint16_t*) w, xn_f32, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_up_q6k(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                      unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q6k_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, q8_cnt, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q6k_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, (unsigned*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_q8(const void* w_up, const void* lo_xq, const float* lo_f32, const float* xn, float* mixed,
                     void* mixed_xq, unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows,
                     void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q8_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, lo_f32, xn, mixed, (QB*) mixed_xq, q8_cnt, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q8_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, lo_f32, xn, mixed, (QB*) nullptr, (unsigned*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_bf16(const void* w_up, const float* lo_f32, const float* xn, float* mixed, void* mixed_xq,
                       unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_bf16_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) mixed_xq, q8_cnt, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_bf16_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) nullptr, (unsigned*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_down_q4k(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                        int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_q4k_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q4KB*) w, (const QB*) xn_xq, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_q4k_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q4KB*) w, (const QB*) xn_xq, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_down_q5k(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                        int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_q5k_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q5KB*) w, (const QB*) xn_xq, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_q5k_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q5KB*) w, (const QB*) xn_xq, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_up_q6k_fast(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                           int blocks32, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q6k_fast_kernel<MAX_T, true>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q6k_fast_kernel<MAX_T, false>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_q8_fast(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                          int blocks32, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q8_fast_kernel<MAX_T, true>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q8_fast_kernel<MAX_T, false>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_q4k_fast(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                           int blocks32, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q4k_fast_kernel<MAX_T, true>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q4KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q4k_fast_kernel<MAX_T, false>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q4KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_q5k_fast(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                           int blocks32, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q5k_fast_kernel<MAX_T, true>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q5KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q5k_fast_kernel<MAX_T, false>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q5KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_bf16_fast(const void* w_up, const float* lo_f32, const float* xn, float* mixed, void* mixed_xq,
                            int blocks32, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_bf16_fast_kernel<MAX_T, true>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) mixed_xq, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_bf16_fast_kernel<MAX_T, false>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) nullptr, n_embd, hc, hc_lr, rows);
}

void q4_gr_fast_override(int mode) {
    g_gr_fast_override.store(mode, std::memory_order_relaxed);
}

bool q4_gr_down_q8_mma(const void* w, const void* xn_xq,
                       float* lo, void* lo_xq, float* inject, float* splitk_scratch, size_t scratch_floats,
                       int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream) {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    static const bool gr_down_mma_on = [] {
        const char* v = std::getenv("STRATA_POLY_GR_DOWN_MMA");
        return !(v && v[0] == '0');
    }();
    static const bool gr_down_mma_sm80 = [] {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, q4_gr_down_q8_mma_splitk_kernel<1>) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return attr.binaryVersion >= 80 || attr.ptxVersion >= 80;
    }();
    const int ov = g_gr_fast_override.load(std::memory_order_relaxed);
    if (!gr_down_mma_on || ov == 0) return false;
    if (!w || !xn_xq || !lo || !splitk_scratch) return false;
    if (rows < 1 || rows > 16 || hc < 1 || hc > 32 || hc_lr <= 0 || (hc_lr % 32) != 0 || hc_dim <= 0 || (hc_dim % 128) != 0)
        return false;
    if (lo_xq != nullptr && lo_xq == xn_xq) return false;
    if (!q4_device_sm80() || !gr_down_mma_sm80) return false;

    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;
    const int nb = hc_dim >> 5;
    int split_k = 1;
    if (nb >= 128 && (nb % 32) == 0 && (size_t) 8 * (size_t) n_out * (size_t) rows <= scratch_floats) split_k = 8;
    else if (nb >= 32 && (nb % 16) == 0 && (size_t) 4 * (size_t) n_out * (size_t) rows <= scratch_floats) split_k = 4;
    else if ((nb % 4) == 0 && (size_t) n_out * (size_t) rows <= scratch_floats) split_k = 1;
    else return false;

    const int n_tiles16 = (n_out + 15) >> 4;
    if (rows <= 8) {
        launch_pdl(q4_gr_down_q8_mma_splitk_kernel<1>, dim3((unsigned) n_tiles16, (unsigned) split_k), dim3(128), 0, cs(stream),
                   (const Q80B*) w, (const QB*) xn_xq, splitk_scratch, n_out, hc_dim, rows, split_k);
    } else {
        launch_pdl(q4_gr_down_q8_mma_splitk_kernel<2>, dim3((unsigned) n_tiles16, (unsigned) split_k), dim3(128), 0, cs(stream),
                   (const Q80B*) w, (const QB*) xn_xq, splitk_scratch, n_out, hc_dim, rows, split_k);
    }
    launched("q4_gr_down_q8_mma_splitk");

    const int n_red_blks = (hc_lr >> 5) + (has_inject ? 1 : 0);
    if (lo_xq != nullptr) {
        launch_pdl(q4_gr_down_reduce_silu_q8_kernel<true>, dim3((unsigned) n_red_blks, (unsigned) rows), dim3(32), 0, cs(stream),
                   splitk_scratch, lo, (QB*) lo_xq, has_inject ? inject : nullptr, n_out, hc_lr, hc, split_k);
    } else {
        launch_pdl(q4_gr_down_reduce_silu_q8_kernel<false>, dim3((unsigned) n_red_blks, (unsigned) rows), dim3(32), 0, cs(stream),
                   splitk_scratch, lo, (QB*) nullptr, has_inject ? inject : nullptr, n_out, hc_lr, hc, split_k);
    }
    launched("q4_gr_down_reduce_silu_q8");
    return true;
#else
    (void) w; (void) xn_xq; (void) lo; (void) lo_xq; (void) inject; (void) splitk_scratch; (void) scratch_floats;
    (void) hc_dim; (void) hc_lr; (void) hc; (void) has_inject; (void) rows; (void) stream;
    return false;
#endif
}

bool q4_gr_down_silu_quant(int w_type, const void* w, const void* xn_xq, const float* xn_f32,
                           float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                           int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream) {
    if (rows < 1 || rows > 8 || hc < 1 || hc > 8 || hc_lr <= 0 || (hc_lr % 32) != 0) return false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    static const int gr_fast_env = [] {
        const char* v = std::getenv("STRATA_POLY_GR_FAST");
        if (v && *v) return v[0] != '0' ? 1 : 0;
        return -1;
    }();
    // On high-SM CUDA GPUs (SM >= 64, e.g. RTX 4090 D), rows <= 2 use GR_FUSED while rows >= 3 (speculative verify)
    // benefit strongly from fence-free 256-thread full-block Q8_0 GR down + PDL quant (=0 rolls back).
    const bool fast = q4_gr_fast_active() || (gr_fast_env < 0 && g_gr_fast_override.load(std::memory_order_relaxed) < 0 && rows >= 3);
#else
    const bool fast = q4_gr_fast_active();
#endif
    if (lo_xq != nullptr && (lo_xq == xn_xq || (!fast && q8_cnt == nullptr))) return false;
    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;
    void* const inline_q8 = fast ? nullptr : lo_xq;
    unsigned* const inline_cnt = fast ? nullptr : q8_cnt;

    auto finish_fast_q8 = [&]() {
        if (fast && lo_xq != nullptr) {
            launch_pdl(q4_gr_quant_lo_pdl_kernel, dim3(grid_div(hc_lr, 256), rows), dim3(256), 0, cs(stream),
                       lo, (QB*) lo_xq, hc_lr);
            launched("q4_gr_quant_lo_pdl");
        }
    };

    if (w_type == kTypeQ8_0_Id) {
        if (!xn_xq || (hc_dim % 32) != 0) return false;
        if (rows == 1) launch_gr_down_q8<1>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_q8<2>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_q8<4>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_q8<8>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_q8");
        finish_fast_q8();
        return true;
    }
    if (w_type == kTypeQ6_K_Id) {
        if (!xn_xq || (hc_dim % 256) != 0) return false;
        if (rows == 1) launch_gr_down_q6k<1>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_q6k<2>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_q6k<4>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_q6k<8>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_q6k");
        finish_fast_q8();
        return true;
    }
    if (fast && w_type == kTypeQ4_K_Id) {
        if (!xn_xq || (hc_dim % 256) != 0) return false;
        if (rows == 1) launch_gr_down_q4k<1>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_q4k<2>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_q4k<4>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_q4k<8>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_q4k");
        finish_fast_q8();
        return true;
    }
    if (fast && w_type == kTypeQ5_K_Id) {
        if (!xn_xq || (hc_dim % 256) != 0) return false;
        if (rows == 1) launch_gr_down_q5k<1>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_q5k<2>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_q5k<4>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_q5k<8>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_q5k");
        finish_fast_q8();
        return true;
    }
    if (w_type == kTypeBF16_Id) {
        if (!xn_f32 || (hc_dim % 8) != 0 || ((((uintptr_t) w | (uintptr_t) xn_f32) & 15u) != 0)) return false;
        if (rows == 1) launch_gr_down_bf16<1>(w, xn_f32, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_bf16<2>(w, xn_f32, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_bf16<4>(w, xn_f32, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_bf16<8>(w, xn_f32, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_bf16");
        finish_fast_q8();
        return true;
    }
    return false;
}

bool q4_gr_up_gate_mean_quant(int w_type, const void* w_up, const void* lo_xq, const float* lo_f32,
                              const float* xn, float* mixed, void* mixed_xq, unsigned* q8_cnt,
                              int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (rows < 1 || rows > 16 || hc < 1 || hc > 8 || n_embd <= 0 || (n_embd % 4) != 0 || hc_lr <= 0 || hc_lr > 512)
        return false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    static const int gr_up_fast_env = [] {
        const char* v = std::getenv("STRATA_POLY_GR_FAST");
        if (v && *v) return v[0] != '0' ? 1 : 0;
        return -1;
    }();
    const bool fast_base = q4_gr_fast_active() ||
                           (gr_up_fast_env < 0 && g_gr_fast_override.load(std::memory_order_relaxed) < 0 && rows >= 3);
    const bool fast = fast_base && ((n_embd % 32) == 0);
#else
    if (rows > 8) return false;
    const bool fast = q4_gr_fast_active() && ((n_embd % 32) == 0);
#endif
    if (mixed_xq != nullptr && ((n_embd % 32) != 0 || (!fast && q8_cnt == nullptr))) return false;
    if (!fast && rows > 8) return false;

    if (fast) {
        const int blocks32 = n_embd >> 5;
        const int blocks4 = n_embd >> 2;
        const bool force_col32 = g_gr_fast_override.load(std::memory_order_relaxed) == 2;
        const bool wide_sm = !force_col32 && (q4_device_sm_count() > blocks32);
        auto finish_fast_mixed_q8 = [&]() {
            if (mixed_xq != nullptr) {
                launch_pdl(q4_gr_quant_lo_pdl_kernel, dim3(grid_div(n_embd, 256), rows), dim3(256), 0, cs(stream),
                           mixed, (QB*) mixed_xq, n_embd);
                launched("q4_gr_quant_mixed_pdl");
            }
        };
        if (w_type == kTypeQ6_K_Id) {
            if (!lo_xq || (hc_lr % 256) != 0) return false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
            static const bool gr_mma_on = [] {
                const char* v = std::getenv("STRATA_POLY_GR_MMA");
                return !(v && v[0] == '0');
            }();
            static const bool gr_mma_kernel_sm80 = [] {
                cudaFuncAttributes attr{};
                if (cudaFuncGetAttributes(&attr, q4_gr_up_q6k_mma_nt_kernel<1>) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
                return attr.binaryVersion >= 80 || attr.ptxVersion >= 80;
            }();
            const int ov = g_gr_fast_override.load(std::memory_order_relaxed);
            if (((gr_mma_on && ov < 0) || ov == 3) && rows >= 3 && rows <= 16 && (n_embd % 16) == 0 &&
                q4_device_sm80() && gr_mma_kernel_sm80) {
                if (rows <= 8) {
                    launch_pdl(q4_gr_up_q6k_mma_nt_kernel<1>, dim3(n_embd >> 4), dim3(128), 0, cs(stream),
                               (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, n_embd, hc, hc_lr, rows);
                } else {
                    launch_pdl(q4_gr_up_q6k_mma_nt_kernel<2>, dim3(n_embd >> 4), dim3(128), 0, cs(stream),
                               (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, n_embd, hc, hc_lr, rows);
                }
                launched("q4_gr_up_q6k_mma");
                finish_fast_mixed_q8();
                return true;
            }
            if (rows > 8) return false;
#endif
            if (wide_sm) {
                if (rows == 1) launch_gr_up_q6k<1>(w_up, lo_xq, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 2) launch_gr_up_q6k<2>(w_up, lo_xq, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 4) launch_gr_up_q6k<4>(w_up, lo_xq, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else launch_gr_up_q6k<8>(w_up, lo_xq, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                launched("q4_gr_up_q6k_nofence");
                finish_fast_mixed_q8();
            } else {
                if (rows == 1) launch_gr_up_q6k_fast<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 2) launch_gr_up_q6k_fast<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 4) launch_gr_up_q6k_fast<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else launch_gr_up_q6k_fast<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                launched("q4_gr_up_q6k_fast");
            }
            return true;
        }
        if (rows > 8) return false;
        if (w_type == kTypeQ8_0_Id) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
            if ((!lo_xq && !lo_f32) || (hc_lr % 32) != 0) return false;
            if (q4_hip_is_wave32() && hc == 4 && hc_lr == 256 && ((n_embd & 31) == 0)) {
                if (rows == 1) launch_gr_up_q8_w32_fast<1>(w_up, lo_xq, lo_f32, xn, mixed, mixed_xq, blocks32, n_embd, rows, stream);
                else if (rows <= 2) launch_gr_up_q8_w32_fast<2>(w_up, lo_xq, lo_f32, xn, mixed, mixed_xq, blocks32, n_embd, rows, stream);
                else if (rows <= 4) launch_gr_up_q8_w32_fast<4>(w_up, lo_xq, lo_f32, xn, mixed, mixed_xq, blocks32, n_embd, rows, stream);
                else launch_gr_up_q8_w32_fast<8>(w_up, lo_xq, lo_f32, xn, mixed, mixed_xq, blocks32, n_embd, rows, stream);
                launched("q4_gr_up_q8_w32_fast");
                return true;
            }
            const bool use_wide = !force_col32 || (lo_xq == nullptr);
            if (use_wide) {
                if (rows == 1) launch_gr_up_q8<1>(w_up, lo_xq, lo_f32, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 2) launch_gr_up_q8<2>(w_up, lo_xq, lo_f32, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 4) launch_gr_up_q8<4>(w_up, lo_xq, lo_f32, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else launch_gr_up_q8<8>(w_up, lo_xq, lo_f32, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                launched("q4_gr_up_q8_nofence");
                finish_fast_mixed_q8();
            } else {
                if (rows == 1) launch_gr_up_q8_fast<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 2) launch_gr_up_q8_fast<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 4) launch_gr_up_q8_fast<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else launch_gr_up_q8_fast<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                launched("q4_gr_up_q8_fast");
            }
#else
            if (!lo_xq || (hc_lr % 32) != 0) return false;
            if (wide_sm) {
                if (rows == 1) launch_gr_up_q8<1>(w_up, lo_xq, nullptr, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 2) launch_gr_up_q8<2>(w_up, lo_xq, nullptr, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 4) launch_gr_up_q8<4>(w_up, lo_xq, nullptr, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else launch_gr_up_q8<8>(w_up, lo_xq, nullptr, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                launched("q4_gr_up_q8_nofence");
                finish_fast_mixed_q8();
            } else {
                if (rows == 1) launch_gr_up_q8_fast<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 2) launch_gr_up_q8_fast<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 4) launch_gr_up_q8_fast<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else launch_gr_up_q8_fast<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                launched("q4_gr_up_q8_fast");
            }
#endif
            return true;
        }
        if (w_type == kTypeQ4_K_Id) {
            if (!lo_xq || (hc_lr % 256) != 0) return false;
            if (rows == 1) launch_gr_up_q4k_fast<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 2) launch_gr_up_q4k_fast<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 4) launch_gr_up_q4k_fast<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else launch_gr_up_q4k_fast<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            launched("q4_gr_up_q4k_fast");
            return true;
        }
        if (w_type == kTypeQ5_K_Id) {
            if (!lo_xq || (hc_lr % 256) != 0) return false;
            if (rows == 1) launch_gr_up_q5k_fast<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 2) launch_gr_up_q5k_fast<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 4) launch_gr_up_q5k_fast<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else launch_gr_up_q5k_fast<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            launched("q4_gr_up_q5k_fast");
            return true;
        }
        if (w_type == kTypeBF16_Id) {
            if (!lo_f32 || (hc_lr % 8) != 0 || (((uintptr_t) w_up & 15u) != 0)) return false;
            if (wide_sm) {
                if (rows == 1) launch_gr_up_bf16<1>(w_up, lo_f32, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 2) launch_gr_up_bf16<2>(w_up, lo_f32, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 4) launch_gr_up_bf16<4>(w_up, lo_f32, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                else launch_gr_up_bf16<8>(w_up, lo_f32, xn, mixed, nullptr, nullptr, blocks4, n_embd, hc, hc_lr, rows, stream);
                launched("q4_gr_up_bf16_nofence");
                finish_fast_mixed_q8();
            } else {
                if (rows == 1) launch_gr_up_bf16_fast<1>(w_up, lo_f32, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 2) launch_gr_up_bf16_fast<2>(w_up, lo_f32, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else if (rows <= 4) launch_gr_up_bf16_fast<4>(w_up, lo_f32, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                else launch_gr_up_bf16_fast<8>(w_up, lo_f32, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
                launched("q4_gr_up_bf16_fast");
            }
            return true;
        }
        return false;
    }

    const int blocks = n_embd >> 2;

    if (w_type == kTypeQ6_K_Id) {
        if (!lo_xq || (hc_lr % 256) != 0) return false;
        if (rows == 1) launch_gr_up_q6k<1>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_q6k<2>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_q6k<4>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_q6k<8>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_q6k");
        return true;
    }
    if (w_type == kTypeQ8_0_Id) {
        if (!lo_xq || (hc_lr % 32) != 0) return false;
        if (rows == 1) launch_gr_up_q8<1>(w_up, lo_xq, nullptr, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_q8<2>(w_up, lo_xq, nullptr, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_q8<4>(w_up, lo_xq, nullptr, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_q8<8>(w_up, lo_xq, nullptr, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_q8");
        return true;
    }
    if (w_type == kTypeBF16_Id) {
        if (!lo_f32 || (hc_lr % 8) != 0 || (((uintptr_t) w_up & 15u) != 0)) return false;
        if (rows == 1) launch_gr_up_bf16<1>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_bf16<2>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_bf16<4>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_bf16<8>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_bf16");
        return true;
    }
    return false;
}

void q4_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d,
                             const float* w, const float* down_scale, const int32_t* ids,
                             const float* inject, float* tap_out, int64_t tap_stride,
                             int n_embd, int n_used, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    const bool vec4_ok = q4_gr_fast_active() && (n_embd & 3) == 0 &&
                         ((((uintptr_t) r | (uintptr_t) fo | (uintptr_t) d) & 15u) == 0) &&
                         (tap_out == nullptr || ((((uintptr_t) tap_out) & 15u) == 0 && (tap_stride & 3) == 0));
    if (vec4_ok) {
        const int n4 = n_embd >> 2;
        const dim3 blocks(grid_div(n4, 32), rows);
        if (tap_out != nullptr) {
            launch_pdl(q4_moe_combine_gr_write_vec4_kernel<true>, blocks, dim3(32), 0, cs(stream),
                       reinterpret_cast<float4*>(r), reinterpret_cast<const float4*>(fo), sg,
                       reinterpret_cast<const float4*>(d), w, down_scale, ids, inject,
                       reinterpret_cast<float4*>(tap_out), tap_stride >> 2, n4, n_used, hc);
        } else {
            launch_pdl(q4_moe_combine_gr_write_vec4_kernel<false>, blocks, dim3(32), 0, cs(stream),
                       reinterpret_cast<float4*>(r), reinterpret_cast<const float4*>(fo), sg,
                       reinterpret_cast<const float4*>(d), w, down_scale, ids, inject,
                       (float4*) nullptr, int64_t(0), n4, n_used, hc);
        }
        launched("q4_moe_combine_gr_write_vec4");
        return;
    }
    const dim3 blocks(grid_div(n_embd, 128), rows);
    if (tap_out != nullptr) {
        launch_pdl(q4_moe_combine_gr_write_kernel<true>, blocks, dim3(128), 0, cs(stream),
                   r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride, n_embd, n_used, hc);
    } else {
        launch_pdl(q4_moe_combine_gr_write_kernel<false>, blocks, dim3(128), 0, cs(stream),
                   r, fo, sg, d, w, down_scale, ids, inject, (float*) nullptr, int64_t(0), n_embd, n_used, hc);
    }
    launched("q4_moe_combine_gr_write");
}

void q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8, int head_dim, int n_head, int rows, void* stream) {
    if (rows <= 0) return;
    const int d_inner = n_head * head_dim;
    if (d_inner % 32 != 0) throw std::invalid_argument("q4_mul_sigmoid_q8_1: requires n_head * head_dim % 32 == 0");
    launch_pdl(q4_mul_sigmoid_q8_1_kernel, dim3(grid_div(d_inner, 256), rows), dim3(256), 0, cs(stream),
               att, qg, (QB*) q8, head_dim, n_head);
    launched("q4_mul_sigmoid_q8_1");
}

namespace {

// ---- 7. Opt-in Looped Qwen4 Cross-Pass Bridge Kernels ----

__global__ void __launch_bounds__(256)
q4_loop_entry_prep_kernel(const float* __restrict__ anchor, const float* __restrict__ s_prev,
                          const float* __restrict__ w_norm_s, const float* __restrict__ w_norm_a,
                          float* __restrict__ cat_in, float* __restrict__ stats,
                          int n_embd, int hc, float eps, int s_hat_mul_ref_rms) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t hc_dim = (size_t) hc * (size_t) n_embd;
    const size_t row_off = (size_t) t * hc_dim + (size_t) c * (size_t) n_embd;
    const size_t w_off = (size_t) c * (size_t) n_embd;
    const float* a_row = anchor + row_off;
    const float* s_row = s_prev + row_off;
    const float* ws = w_norm_s + w_off;
    const float* wa = w_norm_a + w_off;
    float* ns_out = cat_in + (size_t) t * (2 * hc_dim) + (size_t) c * (size_t) n_embd;
    float* na_out = ns_out + hc_dim;

    float ss_s = 0.0f, ss_a = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float sv = s_row[d];
        const float av = a_row[d];
        ss_s += sv * sv;
        ss_a += av * av;
    }
    const float rms_s = sqrtf(block_sum_256(ss_s, part) / float(n_embd) + eps);
    const float rms_a = sqrtf(block_sum_256(ss_a, part) / float(n_embd) + eps);
    const float inv_s = 1.0f / rms_s;
    const float inv_a = 1.0f / rms_a;

    float ss_ns = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float ns = s_row[d] * inv_s * ws[d];
        const float na = a_row[d] * inv_a * wa[d];
        ns_out[d] = ns;
        na_out[d] = na;
        ss_ns += ns * ns;
    }
    const float rms_ns = sqrtf(block_sum_256(ss_ns, part) / float(n_embd) + eps);
    if (tid == 0) {
        stats[(size_t) b * 2 + 0] = rms_a;
        stats[(size_t) b * 2 + 1] = s_hat_mul_ref_rms ? rms_a : (rms_a / rms_ns);
    }
}

template <bool DELTA_RMS_MATCH>
__global__ void __launch_bounds__(256)
q4_loop_entry_combine_kernel(const float* __restrict__ anchor, const float* __restrict__ cat_in,
                             const float* __restrict__ delta, const float* __restrict__ stats,
                             const float* __restrict__ gs_tanh, const float* __restrict__ gm_eff,
                             float* __restrict__ out,
                             int n_embd, int hc, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t hc_dim = (size_t) hc * (size_t) n_embd;
    const size_t row_off = (size_t) t * hc_dim + (size_t) c * (size_t) n_embd;
    const size_t w_off = (size_t) c * (size_t) n_embd;
    const float* a_row = anchor + row_off;
    const float* ns_row = cat_in + (size_t) t * (2 * hc_dim) + (size_t) c * (size_t) n_embd;
    const float* d_row = delta + row_off;
    const float* gs = gs_tanh + w_off;
    const float* gm = gm_eff + w_off;
    float* o_row = out + row_off;

    const float rms_a = stats[(size_t) b * 2 + 0];
    const float s_hat_scale = stats[(size_t) b * 2 + 1];
    float d_scale = 1.0f;
    if constexpr (DELTA_RMS_MATCH) {
        float ss_d = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float dv = d_row[d];
            ss_d += dv * dv;
        }
        const float rms_d = sqrtf(block_sum_256(ss_d, part) / float(n_embd) + eps);
        d_scale = rms_a / rms_d;
    }
    for (int d = tid; d < n_embd; d += 256) {
        const float af = a_row[d];
        const float s_hat = ns_row[d] * s_hat_scale;
        const float dv = d_row[d] * d_scale;
        o_row[d] = af + gs[d] * (s_hat - af) + gm[d] * dv;
    }
}

template <bool DELTA_RMS_MATCH>
__global__ void __launch_bounds__(256)
q4_loop_mixer_combine_kernel(float* __restrict__ x_io, const float* __restrict__ delta,
                             const float* __restrict__ one_plus_dk_eff, const float* __restrict__ gamma_eff,
                             int n_embd, int hc, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t hc_dim = (size_t) hc * (size_t) n_embd;
    const size_t row_off = (size_t) t * hc_dim + (size_t) c * (size_t) n_embd;
    const size_t w_off = (size_t) c * (size_t) n_embd;
    float* x_row = x_io + row_off;
    const float* d_row = delta + row_off;
    const float* opdk = one_plus_dk_eff + w_off;
    const float* gam = gamma_eff + w_off;

    float d_scale = 1.0f;
    if constexpr (DELTA_RMS_MATCH) {
        float ss_x = 0.0f, ss_d = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float xv = x_row[d];
            const float dv = d_row[d];
            ss_x += xv * xv;
            ss_d += dv * dv;
        }
        const float rms_x = sqrtf(block_sum_256(ss_x, part) / float(n_embd) + eps);
        const float rms_d = sqrtf(block_sum_256(ss_d, part) / float(n_embd) + eps);
        d_scale = rms_x / rms_d;
    }
    for (int d = tid; d < n_embd; d += 256) {
        x_row[d] = opdk[d] * x_row[d] + gam[d] * (d_row[d] * d_scale);
    }
}

__global__ void __launch_bounds__(256)
q4_loop_cd_hidden_kernel(float* __restrict__ s_final, const float* __restrict__ s_ref,
                         float omega, int group_w, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t off = (size_t) b * (size_t) group_w;
    float* mf = s_final + off;
    const float* rf = s_ref + off;

    float ss_orig = 0.0f, ss_ext = 0.0f;
    for (int i = tid; i < group_w; i += 256) {
        const float m = mf[i];
        const float e = m + omega * (m - rf[i]);
        ss_orig += m * m;
        ss_ext += e * e;
    }
    const float rms_orig = sqrtf(block_sum_256(ss_orig, part) / float(group_w) + eps);
    const float rms_ext = sqrtf(block_sum_256(ss_ext, part) / float(group_w) + eps);
    const float scale = rms_orig / rms_ext;
    for (int i = tid; i < group_w; i += 256) {
        const float m = mf[i];
        mf[i] = (m + omega * (m - rf[i])) * scale;
    }
}

}  // namespace

void q4_loop_entry_prep(const float* anchor, const float* s_prev,
                        const float* w_norm_s, const float* w_norm_a,
                        float* cat_in, float* stats,
                        int n_embd, int hc, int rows, float eps, bool s_hat_mul_ref_rms, void* stream) {
    if (rows <= 0) return;
    launch_pdl(q4_loop_entry_prep_kernel, dim3(rows * hc), dim3(256), 0, cs(stream),
               anchor, s_prev, w_norm_s, w_norm_a, cat_in, stats, n_embd, hc, eps, s_hat_mul_ref_rms ? 1 : 0);
    launched("q4_loop_entry_prep");
}

void q4_loop_entry_combine(const float* anchor, const float* cat_in, const float* delta, const float* stats,
                           const float* gs_tanh, const float* gm_eff, float* out,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream) {
    if (rows <= 0) return;
    if (delta_rms_match) {
        launch_pdl(q4_loop_entry_combine_kernel<true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   anchor, cat_in, delta, stats, gs_tanh, gm_eff, out, n_embd, hc, eps);
    } else {
        launch_pdl(q4_loop_entry_combine_kernel<false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   anchor, cat_in, delta, stats, gs_tanh, gm_eff, out, n_embd, hc, eps);
    }
    launched("q4_loop_entry_combine");
}

void q4_loop_mixer_combine(float* x_io, const float* delta,
                           const float* one_plus_dk_eff, const float* gamma_eff,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream) {
    if (rows <= 0) return;
    if (delta_rms_match) {
        launch_pdl(q4_loop_mixer_combine_kernel<true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   x_io, delta, one_plus_dk_eff, gamma_eff, n_embd, hc, eps);
    } else {
        launch_pdl(q4_loop_mixer_combine_kernel<false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   x_io, delta, one_plus_dk_eff, gamma_eff, n_embd, hc, eps);
    }
    launched("q4_loop_mixer_combine");
}

void q4_loop_cd_hidden(float* s_final, const float* s_ref, float omega,
                       int n_embd, int hc, int rows, bool per_stream, float eps, void* stream) {
    if (rows <= 0 || omega == 0.0f) return;
    const int groups = per_stream ? (rows * hc) : rows;
    const int group_w = per_stream ? n_embd : (hc * n_embd);
    launch_pdl(q4_loop_cd_hidden_kernel, dim3(groups), dim3(256), 0, cs(stream),
               s_final, s_ref, omega, group_w, eps);
    launched("q4_loop_cd_hidden");
}

// ---- The MTP draft head screened by a 2-bit copy of the output matrix (q4_head2_*) ----
//
// A guess only has to be the head's most likely token: the window checks it.  The copy holds each Q6_K row of the
// output matrix as 2-bit levels (l - 1.5) * s with an FP16 scale s a 32 values, 640 bytes a row of 2,048 where the
// row has 1,680: every row is scored from it, the rows near the best are scored again from the Q6_K rows, and the
// best of those is the guess.  Its probability is the softmax's, with the other rows at their copies' scores.

namespace {

constexpr int kH2In = 2048;              // the rows' width (a lane takes 64 values)
constexpr int kH2RowCodes = kH2In / 4;   // bytes of 2-bit codes a row
constexpr int kH2RowScales = kH2In / 32; // FP16 scales a row
constexpr int kH2BlockRows = 256;        // rows a score block takes (8 warps of 32)
constexpr int kH2Keep = 4;               // candidates a score block keeps
constexpr int kH2Cand = 64;              // rows scored exactly at most
constexpr float kH2Delta = 5.0f;         // a row is scored exactly when its copy's score is within this of the best

// value i (0 .. 255) of a Q6_K block (210 bytes: ql[128], qh[64], scales[16], d)
__device__ __forceinline__ float h2_q6k(const uint8_t* __restrict__ b, int i) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*) (b + 192);
    const float d = __half2float(__ushort_as_half(*(const unsigned short*) (b + 208)));
    const int half = i >> 7, r = i & 127, quad = r >> 5, l = r & 31;
    ql += half * 64;
    qh += half * 32;
    sc += half * 8;
    const int lo = (quad & 1) ? ql[l + 32] : ql[l];
    const int q = ((quad & 2) ? (lo >> 4) : (lo & 0xF)) | (((qh[l] >> (2 * quad)) & 3) << 4);
    return d * (float) sc[(l >> 4) + 2 * quad] * (float) (q - 32);
}

__device__ __forceinline__ int h2_level(float w, float s) { return min(3, max(0, (int) floorf(w / s + 2.0f))); }

// a thread a 32-value group: the Q6_K group to 2-bit codes and a scale of least squared error among a few, then
// stretched so the copy's dot products keep the row's length
__global__ void q4_head2_pack_kernel(const uint8_t* __restrict__ head, int64_t n_rows, uint8_t* __restrict__ codes,
                                     unsigned short* __restrict__ scales) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * kH2RowScales) return;
    const int64_t row = i / kH2RowScales;
    const int g = (int) (i % kH2RowScales);
    const uint8_t* blk = head + (size_t) row * (kH2In / 256) * 210 + (size_t) (g >> 3) * 210;
    float w[32];
    float amax = 1e-9f;
    for (int l = 0; l < 32; ++l) {
        w[l] = h2_q6k(blk, (g & 7) * 32 + l);
        amax = fmaxf(amax, fabsf(w[l]));
    }
    float best_s = amax / 1.5f, best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float sc = __half2float(__float2half(amax / 1.5f * (1.0f - 0.1f * (float) t)));
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) h2_level(w[l], sc) - 1.5f) * sc - w[l];
            e += r * r;
        }
        if (e < best_e) best_e = e, best_s = sc;
    }
    const float sh = __half2float(__float2half(best_s));
    float ww = 0.0f, wr = 0.0f;
    uint32_t c0 = 0, c1 = 0;
    for (int l = 0; l < 32; ++l) {
        const int lv = h2_level(w[l], sh);
        const float r = ((float) lv - 1.5f) * sh;
        ww += w[l] * w[l];
        wr += w[l] * r;
        if (l < 16) c0 |= (uint32_t) lv << (2 * l);
        else c1 |= (uint32_t) lv << (2 * (l - 16));
    }
    uint32_t* out = (uint32_t*) (codes + (size_t) row * kH2RowCodes + (size_t) g * 8);
    out[0] = c0;
    out[1] = c1;
    scales[(size_t) row * kH2RowScales + g] = __half_as_ushort(__float2half(wr > 0.0f ? sh * sqrtf(ww / wr) : sh));
}

// sum over the 16 values of a code word: levels times x
__device__ __forceinline__ float h2_word(uint32_t c, const float* x) {
    float a = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) a = fmaf((float) ((c >> (2 * k)) & 3u), x[k], a);
    return a;
}

// 8 warps of 32 rows: a row's copy score by the whole warp, lane j keeping row j's; then each block's best kH2Keep
// and its rows' max and sum of exp(score - max).
// On HIP/RDNA3.5, x[2048] is staged in conflict-free transposed LDS sx[64][33] (8.4 KiB) to drop VGPRs from ~102 to ~38.
__global__ void __launch_bounds__(256) q4_head2_score_kernel(const uint4* __restrict__ codes, const uint32_t* __restrict__ sc2,
                                                             const float* __restrict__ x, int64_t n_rows,
                                                             float* __restrict__ part_val, int32_t* __restrict__ part_idx,
                                                             float2* __restrict__ part_ms) {
    __shared__ float wv[8 * 2];
    __shared__ int wi[8 * 2];
    __shared__ float wm[8], ws[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
#if defined(__HIPCC__)
    __shared__ float sx[64][33];
    for (int i = tid; i < kH2In; i += 256) {
        sx[i & 63][i >> 6] = x[i];
    }
    __syncthreads();
    float gs0 = 0.0f, gs1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        gs0 += sx[k][lane];
        gs1 += sx[32 + k][lane];
    }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(3);
#endif
    const int64_t row0 = (int64_t) blockIdx.x * kH2BlockRows + warp * 32;
    float my = -INFINITY;
    constexpr int U = 2;
    for (int j0 = 0; j0 < 32; j0 += U) {
        if (row0 + j0 >= n_rows) break;
        uint4 c[U];
        uint32_t s[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int64_t row = min(row0 + j0 + u, n_rows - 1);
            c[u] = codes[(size_t) row * (kH2RowCodes / 16) + lane];
            s[u] = sc2[(size_t) row * (kH2RowScales / 2) + lane];
        }
        float a0[U], a1[U];
#pragma unroll
        for (int u = 0; u < U; ++u) a0[u] = 0.0f, a1[u] = 0.0f;
#pragma unroll 2
        for (int k = 0; k < 16; ++k) {
            const float x0 = sx[k][lane];
            const float x1 = sx[16 + k][lane];
            const float x2 = sx[32 + k][lane];
            const float x3 = sx[48 + k][lane];
            const int sh = 2 * k;
#pragma unroll
            for (int u = 0; u < U; ++u) {
                a0[u] = fmaf((float) ((c[u].x >> sh) & 3u), x0, a0[u]);
                a0[u] = fmaf((float) ((c[u].y >> sh) & 3u), x1, a0[u]);
                a1[u] = fmaf((float) ((c[u].z >> sh) & 3u), x2, a1[u]);
                a1[u] = fmaf((float) ((c[u].w >> sh) & 3u), x3, a1[u]);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float s0 = __half2float(__ushort_as_half((unsigned short) (s[u] & 0xFFFFu)));
            const float s1 = __half2float(__ushort_as_half((unsigned short) (s[u] >> 16)));
            float d = s0 * (a0[u] - 1.5f * gs0) + s1 * (a1[u] - 1.5f * gs1);
            d = warp_sum(d);
            if (lane == j0 + u && row0 + j0 + u < n_rows) my = d;
        }
    }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(0);
#endif
#else
    float xr[64];
#pragma unroll
    for (int k = 0; k < 64; ++k) xr[k] = x[64 * lane + k];
    float gs0 = 0.0f, gs1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 32; ++k) gs0 += xr[k], gs1 += xr[32 + k];
    const int64_t row0 = (int64_t) blockIdx.x * kH2BlockRows + warp * 32;
    float my = -INFINITY;
    constexpr int U = 4;   // rows whose loads are out at once
    for (int j0 = 0; j0 < 32; j0 += U) {
        if (row0 + j0 >= n_rows) break;
        uint4 c[U];
        uint32_t s[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int64_t row = min(row0 + j0 + u, n_rows - 1);   // (a row past the end: scored, not kept)
            c[u] = codes[(size_t) row * (kH2RowCodes / 16) + lane];
            s[u] = sc2[(size_t) row * (kH2RowScales / 2) + lane];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float s0 = __half2float(__ushort_as_half((unsigned short) (s[u] & 0xFFFFu)));
            const float s1 = __half2float(__ushort_as_half((unsigned short) (s[u] >> 16)));
            const float a0 = h2_word(c[u].x, xr) + h2_word(c[u].y, xr + 16);
            const float a1 = h2_word(c[u].z, xr + 32) + h2_word(c[u].w, xr + 48);
            float d = s0 * (a0 - 1.5f * gs0) + s1 * (a1 - 1.5f * gs1);
            d = warp_sum(d);
            if (lane == j0 + u && row0 + j0 + u < n_rows) my = d;
        }
    }
#endif
    const int64_t mine = row0 + lane;
    const float m = warp_max(my);
    const float e = my > -INFINITY ? __expf(my - m) : 0.0f;
    const float sum = warp_sum(e);
    // the warp's two best (the lower row of a tie)
    float v = my;
    for (int k = 0; k < 2; ++k) {
        float bv = v;
        int bi = v > -INFINITY ? (int) mine : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = q4_xor_lane_f(bv, o);
            const int oi = q4_xor_lane_i(bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if (lane == 0) wv[warp * 2 + k] = bv, wi[warp * 2 + k] = bi;
        if (bi == (int) mine) v = -INFINITY;
    }
    if (lane == 0) wm[warp] = m, ws[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float M = -INFINITY;
        for (int w = 0; w < 8; ++w) M = fmaxf(M, wm[w]);
        float S = 0.0f;
        for (int w = 0; w < 8; ++w)
            if (wm[w] > -INFINITY) S += ws[w] * __expf(wm[w] - M);
        part_ms[blockIdx.x] = make_float2(M, S);
        for (int k = 0; k < kH2Keep; ++k) {
            int b = -1;
            for (int c = 0; c < 16; ++c)
                if (wi[c] != 0x7fffffff && (b < 0 || wv[c] > wv[b] || (wv[c] == wv[b] && wi[c] < wi[b]))) b = c;
            part_val[(size_t) blockIdx.x * kH2Keep + k] = b >= 0 ? wv[b] : -INFINITY;
            part_idx[(size_t) blockIdx.x * kH2Keep + k] = b >= 0 ? wi[b] : -1;
            if (b >= 0) wi[b] = 0x7fffffff;
        }
    }
}

// Batched 2-bit scorer: reads the 152 MiB 2-bit table ONCE for M (2..8) concurrent queries staged in FP16 LDS.
template <int MAX_B>
__global__ void __launch_bounds__(256) q4_head2_score_batch_kernel(const uint4* __restrict__ codes,
                                                                   const uint32_t* __restrict__ sc2,
                                                                   const float* __restrict__ x, int64_t n_rows,
                                                                   int n_batch, int n_parts,
                                                                   float* __restrict__ part_val,
                                                                   int32_t* __restrict__ part_idx,
                                                                   float2* __restrict__ part_ms) {
    __shared__ __half2 sx[MAX_B][32][33];  // 4.2 KiB per query, 0 LDS bank conflicts across 32 lanes
    __shared__ float wv[8 * 2];
    __shared__ int wi[8 * 2];
    __shared__ float wm[8], ws[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    for (int b = 0; b < n_batch; ++b) {
        const float* xb = x + (size_t) b * kH2In;
        for (int i = tid; i < kH2In / 2; i += 256) {
            const int l = i >> 5;   // 0..31
            const int p = i & 31;   // 0..31 (pair of floats within lane l's 64 values)
            const float x0 = fminf(fmaxf(xb[2 * i], -65504.0f), 65504.0f);
            const float x1 = fminf(fmaxf(xb[2 * i + 1], -65504.0f), 65504.0f);
            sx[b][p][l] = __floats2half2_rn(x0, x1);
        }
    }
    __syncthreads();
    float gs0[MAX_B], gs1[MAX_B];
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        float g0 = 0.0f, g1 = 0.0f;
        if (b < n_batch) {
#pragma unroll
            for (int p = 0; p < 16; ++p) {
                const float2 f0 = __half22float2(sx[b][p][lane]);
                const float2 f1 = __half22float2(sx[b][16 + p][lane]);
                g0 += f0.x + f0.y;
                g1 += f1.x + f1.y;
            }
        }
        gs0[b] = g0;
        gs1[b] = g1;
    }

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(3);
#endif
    const int64_t row0 = (int64_t) blockIdx.x * kH2BlockRows + warp * 32;
    float my[MAX_B];
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) my[b] = -INFINITY;
    for (int j = 0; j < 32; ++j) {
        if (row0 + j >= n_rows) break;
        const int64_t row = row0 + j;
        const uint4 cv = codes[(size_t) row * (kH2RowCodes / 16) + lane];
        const uint32_t sv = sc2[(size_t) row * (kH2RowScales / 2) + lane];
        const float s0 = __half2float(__ushort_as_half((unsigned short) (sv & 0xFFFFu)));
        const float s1 = __half2float(__ushort_as_half((unsigned short) (sv >> 16)));
        float a0[MAX_B], a1[MAX_B];
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) a0[b] = 0.0f, a1[b] = 0.0f;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int sh = 4 * p;
            const float c0e = (float) ((cv.x >> sh) & 3u), c0o = (float) ((cv.x >> (sh + 2)) & 3u);
            const float c1e = (float) ((cv.y >> sh) & 3u), c1o = (float) ((cv.y >> (sh + 2)) & 3u);
            const float c2e = (float) ((cv.z >> sh) & 3u), c2o = (float) ((cv.z >> (sh + 2)) & 3u);
            const float c3e = (float) ((cv.w >> sh) & 3u), c3o = (float) ((cv.w >> (sh + 2)) & 3u);
#pragma unroll
            for (int b = 0; b < MAX_B; ++b) {
                if (b < n_batch) {
                    const float2 x0 = __half22float2(sx[b][p][lane]);
                    const float2 x1 = __half22float2(sx[b][8 + p][lane]);
                    const float2 x2 = __half22float2(sx[b][16 + p][lane]);
                    const float2 x3 = __half22float2(sx[b][24 + p][lane]);
                    a0[b] = fmaf(c0e, x0.x, fmaf(c0o, x0.y, a0[b]));
                    a0[b] = fmaf(c1e, x1.x, fmaf(c1o, x1.y, a0[b]));
                    a1[b] = fmaf(c2e, x2.x, fmaf(c2o, x2.y, a1[b]));
                    a1[b] = fmaf(c3e, x3.x, fmaf(c3o, x3.y, a1[b]));
                }
            }
        }
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < n_batch) {
                float d = warp_sum(s0 * (a0[b] - 1.5f * gs0[b]) + s1 * (a1[b] - 1.5f * gs1[b]));
                if (lane == j) my[b] = d;
            }
        }
    }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_s_setprio(0);
#endif
    const int64_t mine = row0 + lane;
    for (int b = 0; b < n_batch; ++b) {
        const float mb = my[b];
        const float m = warp_max(mb);
        const float e = mb > -INFINITY ? __expf(mb - m) : 0.0f;
        const float sum = warp_sum(e);
        float v = mb;
        for (int k = 0; k < 2; ++k) {
            float bv = v;
            int bi = v > -INFINITY ? (int) mine : 0x7fffffff;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = q4_xor_lane_f(bv, o);
                const int oi = q4_xor_lane_i(bi, o);
                if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
            }
            if (lane == 0) wv[warp * 2 + k] = bv, wi[warp * 2 + k] = bi;
            if (bi == (int) mine) v = -INFINITY;
        }
        if (lane == 0) wm[warp] = m, ws[warp] = sum;
        __syncthreads();
        if (tid == 0) {
            float M = -INFINITY;
            for (int w = 0; w < 8; ++w) M = fmaxf(M, wm[w]);
            float S = 0.0f;
            for (int w = 0; w < 8; ++w)
                if (wm[w] > -INFINITY) S += ws[w] * __expf(wm[w] - M);
            part_ms[(size_t) b * n_parts + blockIdx.x] = make_float2(M, S);
            float* pv = part_val + (size_t) b * n_parts * kH2Keep + (size_t) blockIdx.x * kH2Keep;
            int32_t* pi = part_idx + (size_t) b * n_parts * kH2Keep + (size_t) blockIdx.x * kH2Keep;
            for (int k = 0; k < kH2Keep; ++k) {
                int best = -1;
                for (int c = 0; c < 16; ++c)
                    if (wi[c] != 0x7fffffff &&
                        (best < 0 || wv[c] > wv[best] || (wv[c] == wv[best] && wi[c] < wi[best])))
                        best = c;
                pv[k] = best >= 0 ? wv[best] : -INFINITY;
                pi[k] = best >= 0 ? wi[best] : -1;
                if (best >= 0) wi[best] = 0x7fffffff;
            }
        }
        __syncthreads();
    }
}

// One block of 256 per batch query (blockIdx.x = query index): candidates within kH2Delta of the best copy score
// (at most kH2Cand), scored exactly from the Q6_K rows (a warp a row), the best the guess with its softmax probability.
__global__ void __launch_bounds__(256) q4_head2_final_kernel(const float* __restrict__ part_val_all,
                                                             const int32_t* __restrict__ part_idx_all,
                                                             const float2* __restrict__ part_ms_all, int n_parts,
                                                             const uint8_t* __restrict__ head,
                                                             const float* __restrict__ x_all,
                                                             Likeliest* __restrict__ out_all) {
    const int q = blockIdx.x;
    const float* part_val = part_val_all + (size_t) q * n_parts * kH2Keep;
    const int32_t* part_idx = part_idx_all + (size_t) q * n_parts * kH2Keep;
    const float2* part_ms = part_ms_all + (size_t) q * n_parts;
    const float* x = x_all + (size_t) q * kH2In;
    Likeliest* out = out_all + q;
    __shared__ float xs[kH2In];
    __shared__ float red[8];
    __shared__ float cv[kH2Cand], ev[kH2Cand];
    __shared__ int ci[kH2Cand];
    __shared__ int n_c;
    __shared__ float thr;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int k = tid; k < kH2In; k += 256) xs[k] = x[k];
    // the rows' max and sum
    float M = -INFINITY;
    for (int p = tid; p < n_parts; p += 256) M = fmaxf(M, part_ms[p].x);
    M = warp_max(M);
    if (lane == 0) red[warp] = M;
    __syncthreads();
    M = red[0];
    for (int w = 1; w < 8; ++w) M = fmaxf(M, red[w]);
    __syncthreads();
    float S = 0.0f;
    for (int p = tid; p < n_parts; p += 256)
        if (part_ms[p].x > -INFINITY) S += part_ms[p].y * __expf(part_ms[p].x - M);
    S = warp_sum(S);
    if (lane == 0) red[warp] = S;
    __syncthreads();
    S = 0.0f;
    for (int w = 0; w < 8; ++w) S += red[w];
    // candidates: the copy scores within delta of the best, the delta halved until at most kH2Cand are in it
    const int n_all = n_parts * kH2Keep;
    if (tid == 0) thr = M - kH2Delta;
    __syncthreads();
    for (int tries = 0; tries < 12; ++tries) {
        if (tid == 0) n_c = 0;
        __syncthreads();
        int cnt = 0;
        for (int k = tid; k < n_all; k += 256) cnt += part_idx[k] >= 0 && part_val[k] >= thr;
        atomicAdd(&n_c, cnt);
        __syncthreads();
        const bool ok = n_c <= kH2Cand;
        __syncthreads();
        if (ok) break;
        if (tid == 0) thr = M - (M - thr) * 0.5f;
        __syncthreads();
    }
    if (tid == 0) n_c = 0;
    __syncthreads();
    for (int k = tid; k < n_all; k += 256)
        if (part_idx[k] >= 0 && part_val[k] >= thr) {
            const int at = atomicAdd(&n_c, 1);
            if (at < kH2Cand) ci[at] = part_idx[k], cv[at] = part_val[k];
        }
    __syncthreads();
    const int nc = min(n_c, kH2Cand);
    // exact scores
    for (int c = warp; c < nc; c += 8) {
        const uint8_t* row = head + (size_t) ci[c] * (kH2In / 256) * 210;
        float a = 0.0f;
        for (int i = lane; i < kH2In; i += 32) a = fmaf(h2_q6k(row + (size_t) (i >> 8) * 210, i & 255), xs[i], a);
        a = warp_sum(a);
        if (lane == 0) ev[c] = a;
    }
    __syncthreads();
    if (tid == 0) {
        int b = -1;
        for (int c = 0; c < nc; ++c)
            if (b < 0 || ev[c] > ev[b] || (ev[c] == ev[b] && ci[c] < ci[b])) b = c;
        if (b < 0) {
            out->token = 0;
            out->prob = 0.0f;
        } else {
            const float Mx = fmaxf(M, ev[b]);
            float Z = S * __expf(M - Mx);
            for (int c = 0; c < nc; ++c) Z += __expf(ev[c] - Mx) - __expf(cv[c] - Mx);
            const float top = __expf(ev[b] - Mx);
            out->token = ci[b];
            out->prob = top / fmaxf(Z, top);
        }
    }
}

}  // namespace

size_t q4_head2_bytes(int64_t n_rows) { return (size_t) n_rows * (kH2RowCodes + 2 * kH2RowScales); }

size_t q4_head2_scratch_bytes(int64_t n_rows, int max_rows) {
    const size_t nb = (size_t) ((n_rows + kH2BlockRows - 1) / kH2BlockRows);
    const size_t mr = (size_t) (max_rows > 0 ? max_rows : 1);
    return mr * (nb * kH2Keep * (sizeof(float) + sizeof(int32_t)) + nb * sizeof(float2)) + 64;
}

void q4_head2_pack(const void* head_q6k, int n_in, int64_t n_rows, void* copy, void* stream) {
    if (n_in != kH2In) throw std::logic_error("q4_head2_pack: rows of 2,048");
    uint8_t* codes = (uint8_t*) copy;
    unsigned short* scales = (unsigned short*) (codes + (size_t) n_rows * kH2RowCodes);  // FP16 bits
    const int64_t n = n_rows * kH2RowScales;
    q4_head2_pack_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, cs(stream)>>>((const uint8_t*) head_q6k, n_rows, codes,
                                                                                 scales);
    launched("q4_head2_pack");
}

void q4_head2_pick_batch(const void* copy, const void* head_q6k, const float* x, int64_t n_rows, int n_batch,
                         void* scratch, Likeliest* out, void* stream) {
    if (n_batch <= 0) return;
    const int nb = (int) ((n_rows + kH2BlockRows - 1) / kH2BlockRows);
    const uint8_t* codes = (const uint8_t*) copy;
    const uint32_t* sc2 = (const uint32_t*) (codes + (size_t) n_rows * kH2RowCodes);
    for (int at = 0; at < n_batch; at += 8) {
        const int m = (n_batch - at) < 8 ? (n_batch - at) : 8;
        float2* part_ms = (float2*) scratch;
        float* part_val = (float*) (part_ms + (size_t) m * nb);
        int32_t* part_idx = (int32_t*) (part_val + (size_t) m * nb * kH2Keep);
        const float* x_at = x + (size_t) at * kH2In;
        if (m == 1) {
            q4_head2_score_kernel<<<nb, 256, 0, cs(stream)>>>((const uint4*) codes, sc2, x_at, n_rows,
                                                              part_val, part_idx, part_ms);
            launched("q4_head2_score");
        } else if (m <= 2) {
            q4_head2_score_batch_kernel<2><<<nb, 256, 0, cs(stream)>>>((const uint4*) codes, sc2, x_at, n_rows, m, nb,
                                                                       part_val, part_idx, part_ms);
            launched("q4_head2_score_batch2");
        } else if (m <= 4) {
            q4_head2_score_batch_kernel<4><<<nb, 256, 0, cs(stream)>>>((const uint4*) codes, sc2, x_at, n_rows, m, nb,
                                                                       part_val, part_idx, part_ms);
            launched("q4_head2_score_batch4");
        } else {
            q4_head2_score_batch_kernel<8><<<nb, 256, 0, cs(stream)>>>((const uint4*) codes, sc2, x_at, n_rows, m, nb,
                                                                       part_val, part_idx, part_ms);
            launched("q4_head2_score_batch8");
        }
        q4_head2_final_kernel<<<m, 256, 0, cs(stream)>>>(part_val, part_idx, part_ms, nb, (const uint8_t*) head_q6k,
                                                         x_at, out + at);
        launched("q4_head2_final");
    }
}

void q4_head2_pick(const void* copy, const void* head_q6k, const float* x, int64_t n_rows, void* scratch,
                   Likeliest* out, void* stream) {
    q4_head2_pick_batch(copy, head_q6k, x, n_rows, 1, scratch, out, stream);
}

// ---- 8. Native Unrotated NVFP4-G16 KV Cache Kernels (--kv nvfp4, SM80+ CUDA) ----

namespace {

__global__ void q4_kv_store_nvfp4_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                         uint8_t* __restrict__ k_nvfp4, uint8_t* __restrict__ v_nvfp4,
                                         int n_kv, int head_dim, int64_t pos, const long long* __restrict__ at,
                                         int row_off, int ring) {
    const size_t t = (size_t) blockIdx.x;
    const int h = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0u;
    const int tid = (int) threadIdx.x;

    const float x = (tid < head_dim)
                        ? (is_v ? v : k)[(t * (size_t) n_kv + (size_t) h) * (size_t) head_dim + (size_t) tid]
                        : 0.0f;
    float amax = fabsf(x);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
    const uint8_t sc = kv_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float sf = kv_nvfp4_ue4m3_to_f32(sc);
    const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
    const uint8_t q = kv_nvfp4_f32_to_e2m1(x * inv);
    const uint8_t q_hi = (uint8_t) __shfl_xor_sync(0xffffffffu, (uint32_t) q, 1, 16);

    if (tid < head_dim) {
        const long long base_row = at ? *at : (long long) pos;
        long long dst_row = base_row + (long long) row_off + (long long) t;
        if (ring > 0) dst_row %= ring;
        const size_t packed_bytes = (size_t) (head_dim >> 1);
        const size_t head_bytes = packed_bytes + (size_t) (head_dim >> 4);
        uint8_t* dst = (is_v ? v_nvfp4 : k_nvfp4) + ((size_t) dst_row * (size_t) n_kv + (size_t) h) * head_bytes;
        if ((tid & 1) == 0) dst[tid >> 1] = (uint8_t) (q | (q_hi << 4));
        if ((tid & 15) == 0) dst[packed_bytes + (tid >> 4)] = sc;
    }
}

__device__ __forceinline__ void load_k8_nvfp4(const uint8_t* __restrict__ k_nvfp4, size_t row, int kvh, int n_kv,
                                              int dim, int d0, float* out8) {
    const size_t packed_bytes = (size_t) (dim >> 1);
    const size_t head_bytes = packed_bytes + (size_t) (dim >> 4);
    const uint8_t* base = k_nvfp4 + (row * (size_t) n_kv + (size_t) kvh) * head_bytes;
    const float sf = kv_nvfp4_ue4m3_to_f32(__ldg(base + packed_bytes + (d0 >> 4)));
    uint32_t w;
    if ((dim & 63) == 0) {
        w = __ldg(reinterpret_cast<const uint32_t*>(base + (d0 >> 1)));
    } else {
        const uint8_t* p = base + (d0 >> 1);
        w = (uint32_t) __ldg(p) | ((uint32_t) __ldg(p + 1) << 8) |
            ((uint32_t) __ldg(p + 2) << 16) | ((uint32_t) __ldg(p + 3) << 24);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) out8[k] = kv_nvfp4_e2m1_to_f32((w >> (4 * k)) & 0xFu) * sf;
}

__device__ __forceinline__ float load_v1_nvfp4(const uint8_t* __restrict__ v_nvfp4, size_t row, int kvh, int n_kv,
                                               int dim, int d) {
    const size_t packed_bytes = (size_t) (dim >> 1);
    const size_t head_bytes = packed_bytes + (size_t) (dim >> 4);
    const uint8_t* base = v_nvfp4 + (row * (size_t) n_kv + (size_t) kvh) * head_bytes;
    const float sf = kv_nvfp4_ue4m3_to_f32(__ldg(base + packed_bytes + (d >> 4)));
    const uint8_t byte = __ldg(base + (d >> 1));
    const uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0xFu);
    return kv_nvfp4_e2m1_to_f32(nib) * sf;
}

// Split-K chunked sparse GQA decode kernel over native NVFP4-G16 KV: grid = (n_chunks, n_kv, rows), block = 256.
template <int G_MAX>
__global__ void __launch_bounds__(256)
q4_qsa_attend_nvfp4_split_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                                 const uint8_t* __restrict__ v_nvfp4, const int32_t* __restrict__ sel_ids,
                                 int sel_cap, const int32_t* __restrict__ sel_count,
                                 float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
                                 int n_chunks, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ int scell[kQsaChunk];

    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi = blockIdx.z;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];
    const int c0 = chunk * kQsaChunk;
    const int n_here = min(kQsaChunk, n_ids - c0);

    const size_t ml_base = ((size_t) qi * n_head + (size_t) kvh * G) * n_chunks + chunk;
    if (n_here <= 0) {
        if (tid < G) {
            part_m[ml_base + (size_t) tid * n_chunks] = -FLT_MAX;
            part_l[ml_base + (size_t) tid * n_chunks] = 0.0f;
        }
        return;
    }

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < kQsaChunk) {
        int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
        if (cell >= 0 && ring > 0) cell %= ring;
        scell[tid] = cell;
    }
    __syncthreads();

    for (int c = warp; c < n_here; c += 8) {
        const int cell = scell[c];
        if (cell < 0) {
            if (lane == 0) {
                for (int h = 0; h < G; ++h) sp[h][c] = -FLT_MAX;
            }
            continue;
        }
        const size_t row = (size_t) cell;
        float dot[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
        for (int d0 = lane * 8; d0 < dim; d0 += 256) {
            float k8[8];
            load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            }
        }
        for (int h = 0; h < G; ++h) {
            const float s = warp_sum(dot[h]);
            if (lane == 0) sp[h][c] = s * scale;
        }
    }
    __syncthreads();

    for (int h = warp; h < G; h += 8) {
        const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
        const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
        const float m = warp_max(fmaxf(s0, s1));
        const float w0 = (lane < n_here && s0 > -FLT_MAX * 0.5f) ? expf(s0 - m) : 0.0f;
        const float w1 = (lane + 32 < n_here && s1 > -FLT_MAX * 0.5f) ? expf(s1 - m) : 0.0f;
        const float l = warp_sum(w0 + w1);
        if (lane < n_here) spt[lane][h] = w0;
        if (lane + 32 < n_here) spt[lane + 32][h] = w1;
        if (lane == 0) {
            part_m[ml_base + (size_t) h * n_chunks] = m;
            part_l[ml_base + (size_t) h * n_chunks] = l;
        }
    }
    __syncthreads();

    if (tid < dim) {
        float acc[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            const int cell = scell[c];
            if (cell < 0) continue;
            const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
            if ((G & 3) == 0) {
                const float4* p4 = reinterpret_cast<const float4*>(&spt[c][0]);
#pragma unroll
                for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                    if (g4 * 4 < G) {
                        const float4 w = p4[g4];
                        acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                        acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                        acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                        acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                    }
                }
            } else {
                for (int h = 0; h < G; ++h) acc[h] = fmaf(spt[c][h], v, acc[h]);
            }
        }
        for (int h = 0; h < G; ++h) {
            const size_t slot = ((size_t) qi * n_head + (size_t) kvh * G + h) * n_chunks + chunk;
            part_acc[slot * dim + tid] = acc[h];
        }
    }
}

// Single-pass batched sparse GQA fallback kernel over NVFP4-G16 KV: grid = (n_kv, rows), block = 256.
template <int G_MAX, bool G8 = false>
__global__ void __launch_bounds__(256)
q4_qsa_attend_nvfp4_batch_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                                 const uint8_t* __restrict__ v_nvfp4, const int32_t* __restrict__ sel_ids,
                                 int sel_cap, const int32_t* __restrict__ sel_count,
                                 float* __restrict__ out, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ int scell[kQsaChunk];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int kvh = blockIdx.x;
    const int qi = blockIdx.y;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) sq[i / dim][i % dim] = q_base[i];
    if (tid < G) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    static_assert(!G8 || G_MAX == 8, "G8 is the eight-head instance");
    float qr[8][8];
    if constexpr (G8) {
        const int d0 = lane * 8;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) qr[h][j] = (d0 < dim) ? sq[h][d0 + j] : 0.0f;
        }
    }

    for (int c0 = 0; c0 < n_ids; c0 += kQsaChunk) {
        const int n_here = min(kQsaChunk, n_ids - c0);
        if (tid < kQsaChunk) {
            int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
            if (cell >= 0 && ring > 0) cell %= ring;
            scell[tid] = cell;
        }
        __syncthreads();

        if constexpr (G8) {
            for (int c = warp; c < n_here; c += 8) {
                const int cell = scell[c];
                if (cell < 0) {
                    if ((lane & 3) == 0) {
                        const int h = ((lane & 4) ? 1 : 0) + ((lane & 8) ? 2 : 0) + ((lane & 16) ? 4 : 0);
                        sp[h][c] = -FLT_MAX;
                    }
                    continue;
                }
                const size_t row = (size_t) cell;
                float dot[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) dot[h] = 0.0f;
                const int d0 = lane * 8;
                if (d0 < dim) {
                    float k8[8];
                    load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        dot[h] += k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                                  k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
                    }
                }
                const bool b16 = (lane & 16) != 0;
                float r4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float keep = b16 ? dot[j + 4] : dot[j];
                    const float send = b16 ? dot[j] : dot[j + 4];
                    r4[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16, WARP);
                }
                const bool b8 = (lane & 8) != 0;
                float r2[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float keep = b8 ? r4[j + 2] : r4[j];
                    const float send = b8 ? r4[j] : r4[j + 2];
                    r2[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8, WARP);
                }
                const bool b4 = (lane & 4) != 0;
                float t = (b4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, b4 ? r2[0] : r2[1], 4, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 2, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 1, WARP);
                if ((lane & 3) == 0) sp[(b4 ? 1 : 0) + (b8 ? 2 : 0) + (b16 ? 4 : 0)][c] = t * scale;
            }
        } else {
            for (int c = warp; c < n_here; c += 8) {
                const int cell = scell[c];
                if (cell < 0) {
                    if (lane == 0) {
                        for (int h = 0; h < G; ++h) sp[h][c] = -FLT_MAX;
                    }
                    continue;
                }
                const size_t row = (size_t) cell;
                float dot[G_MAX];
#pragma unroll
                for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
                for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                    float k8[8];
                    load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                        dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
                }
                for (int h = 0; h < G; ++h) {
                    const float s = warp_sum(dot[h]);
                    if (lane == 0) sp[h][c] = s * scale;
                }
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old > -FLT_MAX * 0.5f && m_new > -FLT_MAX * 0.5f) ? expf(m_old - m_new) : 0.0f;
            const float w0 = (lane < n_here && s0 > -FLT_MAX * 0.5f) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here && s1 > -FLT_MAX * 0.5f) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            __syncwarp();
            if (lane < n_here) sp[h][lane] = w0, spt[lane][h] = w0;
            if (lane + 32 < n_here) sp[h][lane + 32] = w1, spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            if constexpr (G8) {
                for (int c = 0; c < n_here; ++c) {
                    const int cell = scell[c];
                    if (cell < 0) continue;
                    const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
                    const float4 wa = *reinterpret_cast<const float4*>(&spt[c][0]);
                    const float4 wb = *reinterpret_cast<const float4*>(&spt[c][4]);
                    acc[0] = fmaf(wa.x, v, acc[0]);
                    acc[1] = fmaf(wa.y, v, acc[1]);
                    acc[2] = fmaf(wa.z, v, acc[2]);
                    acc[3] = fmaf(wa.w, v, acc[3]);
                    acc[4] = fmaf(wb.x, v, acc[4]);
                    acc[5] = fmaf(wb.y, v, acc[5]);
                    acc[6] = fmaf(wb.z, v, acc[6]);
                    acc[7] = fmaf(wb.w, v, acc[7]);
                }
            } else {
                for (int c = 0; c < n_here; ++c) {
                    const int cell = scell[c];
                    if (cell < 0) continue;
                    const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (tid < dim) {
        float* o_base = out + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            o_base[(size_t) h * dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
        }
    }
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
__device__ __forceinline__ void q4_mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
    __trap();
#endif
}

__device__ __forceinline__ uint32_t q4_pack_h2(float lo_k, float hi_k) {
    const __half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// SM80+ exact FP16 Tensor Core QSA prompt attention over NVFP4-G16 KV (HD = 256, 1 <= G <= 16).
// Ported from upstream Niko1221/Strata#7983 (KV_MODE == 6): every finite E2M1 * UE4M3 product is exact in IEEE FP16,
// so K and V sub-blocks dequantize straight into shared __half rows (reusing one 16.9 KB kv buffer -> ~35.4 KB total
// smem, fitting 2 blocks/SM on Ampere/Ada/Hopper/Blackwell), with hi+lo FP16 splitting of Q and P (~1e-6 vs FP64).
__global__ void __launch_bounds__(128)
q4_qsa_attend_nvfp4_tc_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                              const uint8_t* __restrict__ v_nvfp4, const int32_t* __restrict__ sel_ids,
                              int sel_cap, const int32_t* __restrict__ sel_count, float* __restrict__ out,
                              int n_head, int n_kv, float scale_log2, int ring) {
    constexpr int HD = 256;
    constexpr int CH = 32;
    constexpr int THREADS = 128;
    constexpr int QS = HD + 8;
    constexpr int SUBS = HD / kKvNvfp4Group;   // 16
    constexpr int PACKED = HD / 2;             // 128
    constexpr int BYTES = PACKED + SUBS;       // 144

    __shared__ __align__(16) struct {
        __half qh[16][QS];
        __half ql[16][QS];
        __half kv[CH][QS];
        float s[16][CH + 1];
        float qmax[4];
        float alpha[16];
        float lsum[16];
        float mrow[16];
        int row[CH];
    } S;

    const int qi = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int G = n_head / n_kv;
    q += ((size_t) qi * (size_t) n_head + (size_t) kvh * (size_t) G) * (size_t) HD;
    out += ((size_t) qi * (size_t) n_head + (size_t) kvh * (size_t) G) * (size_t) HD;
    sel_ids += (size_t) qi * (size_t) sel_cap;
    const int n = __ldg(sel_count + qi);

    const int t = (int) threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // Power-of-two Q rescaling + hi/lo FP16 split (exact scaling, lo stays out of FP16 subnormals).
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(scale_log2, qe - 14);

    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
    }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    for (int c0 = 0; c0 < n; c0 += CH) {
        const int nh = min(CH, n - c0);
        if (t < CH) {
            int r = -1;
            if (t < nh) {
                int cell = __ldg(sel_ids + c0 + t);
                if (cell >= 0 && ring > 0) cell %= ring;
                r = cell;
            }
            S.row[t] = r;
        }
        __syncthreads();

        // Dequantize K sub-blocks straight into exact __half rows in S.kv.
        for (int i = t; i < CH * SUBS; i += THREADS) {
            const int c = i / SUBS, sb = i % SUBS;
            const int r = S.row[c];
            __half* dst = &S.kv[c][sb * kKvNvfp4Group];
            if (r >= 0) {
                const uint8_t* base = k_nvfp4 + ((size_t) r * (size_t) n_kv + (size_t) kvh) * (size_t) BYTES;
                const float sf = kv_nvfp4_ue4m3_to_f32(__ldg(base + PACKED + sb));
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(base + sb * 8));
                __half2* dst2 = reinterpret_cast<__half2*>(dst);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v0 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k)) & 0xFu) * sf;
                    const float v1 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k + 4)) & 0xFu) * sf;
                    dst2[k] = __floats2half2_rn(v0, v1);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v0 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k)) & 0xFu) * sf;
                    const float v1 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k + 4)) & 0xFu) * sf;
                    dst2[4 + k] = __floats2half2_rn(v0, v1);
                }
            } else {
                reinterpret_cast<uint4*>(dst)[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(dst)[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // Q K^T: warp w owns cells [8*w, 8*w + 8) across all 256 dims (16 k-steps of m16n8k16).
        {
            const int cb = warp * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k0 = 0; k0 < HD; k0 += 16) {
                uint32_t ah[4], al[4], b[2];
                ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&S.kv[cb + gid][k0 + 2 * tig]);
                b[1] = *reinterpret_cast<const uint32_t*>(&S.kv[cb + gid][k0 + 2 * tig + 8]);
                q4_mma16816(sc, ah, b);
                q4_mma16816(sc, al, b);
            }
            const int c = cb + 2 * tig;
            const bool v0 = c < nh && S.row[c] >= 0;
            const bool v1 = (c + 1) < nh && S.row[c + 1] >= 0;
            S.s[gid][c]         = v0 ? sc[0] * qdown : -INFINITY;
            S.s[gid][c + 1]     = v1 ? sc[1] * qdown : -INFINITY;
            S.s[gid + 8][c]     = v0 ? sc[2] * qdown : -INFINITY;
            S.s[gid + 8][c + 1] = v1 ? sc[3] * qdown : -INFINITY;
        }
        __syncthreads();

        // Online softmax on S.s (16 rows, 8 threads/row, 4 cells/thread).
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                x[j] = S.s[r][sub * PER + j];
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = (x[j] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub * PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }

        // Dequantize V sub-blocks straight into exact __half rows in S.kv (independent of S.s / softmax state).
        for (int i = t; i < CH * SUBS; i += THREADS) {
            const int c = i / SUBS, sb = i % SUBS;
            const int r = S.row[c];
            __half* dst = &S.kv[c][sb * kKvNvfp4Group];
            if (r >= 0) {
                const uint8_t* base = v_nvfp4 + ((size_t) r * (size_t) n_kv + (size_t) kvh) * (size_t) BYTES;
                const float sf = kv_nvfp4_ue4m3_to_f32(__ldg(base + PACKED + sb));
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(base + sb * 8));
                __half2* dst2 = reinterpret_cast<__half2*>(dst);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v0 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k)) & 0xFu) * sf;
                    const float v1 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k + 4)) & 0xFu) * sf;
                    dst2[k] = __floats2half2_rn(v0, v1);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v0 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k)) & 0xFu) * sf;
                    const float v1 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k + 4)) & 0xFu) * sf;
                    dst2[4 + k] = __floats2half2_rn(v0, v1);
                }
            } else {
                reinterpret_cast<uint4*>(dst)[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(dst)[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // P V: warp w owns output dims [64*w, 64*w + 64), P in [0, 1] scaled by 2^14 for exact hi+lo FP16 MMA.
        {
            constexpr float kPScale = 16384.0f;
            constexpr float kPInv = 1.0f / 16384.0f;
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float p00 = S.s[gid][cA] * kPScale,     p01 = S.s[gid][cA + 1] * kPScale;
                const float p10 = S.s[gid + 8][cA] * kPScale, p11 = S.s[gid + 8][cA + 1] * kPScale;
                const float p02 = S.s[gid][cB] * kPScale,     p03 = S.s[gid][cB + 1] * kPScale;
                const float p12 = S.s[gid + 8][cB] * kPScale, p13 = S.s[gid + 8][cB + 1] * kPScale;
                uint32_t ah[4], al[4];
                ah[0] = q4_pack_h2(p00, p01);
                ah[1] = q4_pack_h2(p10, p11);
                ah[2] = q4_pack_h2(p02, p03);
                ah[3] = q4_pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = q4_pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = q4_pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = q4_pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = q4_pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = warp * 64 + j * 8 + gid;
                    const __half2 h0 = __halves2half2(S.kv[cA][d], S.kv[cA + 1][d]);
                    const __half2 h1 = __halves2half2(S.kv[cB][d], S.kv[cB + 1][d]);
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&h0);
                    b[1] = *reinterpret_cast<const uint32_t*>(&h1);
                    q4_mma16816(tmp[j], ah, b);
                    q4_mma16816(tmp[j], al, b);
                }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * kPInv);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * kPInv);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * kPInv);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * kPInv);
            }
        }
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
    const float i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = warp * 64 + j * 8 + 2 * tig;
        if (gid < G)
            *reinterpret_cast<float2*>(out + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        if (gid + 8 < G)
            *reinterpret_cast<float2*>(out + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
    }
}

bool q4_nvfp4_sm80() {
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8;
}
#endif

// Split-K dense causal/whole GQA kernel over native NVFP4-G16 KV: grid = (n_chunks, n_kv, rows), block = 256.
template <int G_MAX>
__global__ void __launch_bounds__(256)
q4_attend_nvfp4_split_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                             const uint8_t* __restrict__ v_nvfp4, int64_t pos, const long long* __restrict__ at,
                             int rows, bool whole, float* __restrict__ part_acc, float* __restrict__ part_m,
                             float* __restrict__ part_l, int n_chunks, int keys_per_chunk, int dim, int n_head,
                             int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi = blockIdx.z;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const long long base_pos = at ? *at : (long long) pos;
    const long long n_valid = whole ? (base_pos + rows) : (base_pos + qi + 1);
    const long long c_start = (long long) chunk * (long long) keys_per_chunk;
    const long long c_end = min(n_valid, c_start + (long long) keys_per_chunk);

    const size_t ml_base = ((size_t) qi * n_head + (size_t) kvh * G) * n_chunks + chunk;
    if (c_start >= c_end) {
        if (tid < G) {
            part_m[ml_base + (size_t) tid * n_chunks] = -INFINITY;
            part_l[ml_base + (size_t) tid * n_chunks] = 0.0f;
        }
        return;
    }

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) sq[i / dim][i % dim] = q_base[i];
    if (tid < G) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    for (long long c0 = c_start; c0 < c_end; c0 += kQsaChunk) {
        const int n_here = (int) min((long long) kQsaChunk, c_end - c0);

        for (int c = warp; c < n_here; c += 8) {
            long long cell = c0 + c;
            if (ring > 0) cell %= ring;
            const size_t row = (size_t) cell;
            float dot[G_MAX];
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
            for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                float k8[8];
                load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                    dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
            }
            for (int h = 0; h < G; ++h) {
                const float s = warp_sum(dot[h]);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -INFINITY;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -INFINITY;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_old - m_new);
            const float w0 = (lane < n_here && s0 > -INFINITY) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here && s1 > -INFINITY) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            __syncwarp();
            if (lane < n_here) spt[lane][h] = w0;
            if (lane + 32 < n_here) spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            for (int c = 0; c < n_here; ++c) {
                long long cell = c0 + c;
                if (ring > 0) cell %= ring;
                const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
                if ((G & 3) == 0) {
                    const float4* p4 = reinterpret_cast<const float4*>(&spt[c][0]);
#pragma unroll
                    for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                        if (g4 * 4 < G) {
                            const float4 w = p4[g4];
                            acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                            acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                            acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                            acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                        }
                    }
                } else {
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(spt[c][h], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (tid < G) {
        part_m[ml_base + (size_t) tid * n_chunks] = s_m[tid];
        part_l[ml_base + (size_t) tid * n_chunks] = s_l[tid];
    }
    if (tid < dim) {
        for (int h = 0; h < G; ++h) {
            const size_t slot = ((size_t) qi * n_head + (size_t) kvh * G + h) * n_chunks + chunk;
            part_acc[slot * dim + tid] = acc[h];
        }
    }
}

__global__ void __launch_bounds__(256)
q4_attend_nvfp4_merge_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                             const float* __restrict__ part_l, float* __restrict__ out, float* __restrict__ ml_out,
                             int n_chunks, int dim, int n_head) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= dim) return;
    const size_t out_row = (size_t) qi * n_head + h;
    const size_t base = out_row * n_chunks;

    float m_max = -INFINITY;
    for (int k = 0; k < n_chunks; ++k) {
        const float mk = part_m[base + k];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float lk = part_l[base + k];
        if (lk > 0.0f && m_max > -INFINITY) {
            const float alpha = expf(part_m[base + k] - m_max);
            l_sum = fmaf(lk, alpha, l_sum);
            acc = fmaf(part_acc[(base + k) * dim + d], alpha, acc);
        }
    }
    if (ml_out && d == 0) {
        ml_out[2 * out_row + 0] = m_max;
        ml_out[2 * out_row + 1] = l_sum;
    }
    out[out_row * dim + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// Single-pass batched dense causal/whole GQA kernel over NVFP4-G16 KV: grid = (n_kv, rows), block = 256.
template <int G_MAX, bool G8 = false>
__global__ void __launch_bounds__(256)
q4_attend_nvfp4_batch_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_nvfp4,
                             const uint8_t* __restrict__ v_nvfp4, int64_t pos, const long long* __restrict__ at,
                             int rows, bool whole, float* __restrict__ out, float* __restrict__ ml_out,
                             int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int kvh = blockIdx.x;
    const int qi = blockIdx.y;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const long long base_pos = at ? *at : (long long) pos;
    const long long n_valid = whole ? (base_pos + rows) : (base_pos + qi + 1);

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) sq[i / dim][i % dim] = q_base[i];
    if (tid < G) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    static_assert(!G8 || G_MAX == 8, "G8 is the eight-head instance");
    float qr[8][8];
    if constexpr (G8) {
        const int d0 = lane * 8;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) qr[h][j] = (d0 < dim) ? sq[h][d0 + j] : 0.0f;
        }
    }

    for (long long c0 = 0; c0 < n_valid; c0 += kQsaChunk) {
        const int n_here = (int) min((long long) kQsaChunk, n_valid - c0);

        if constexpr (G8) {
            for (int c = warp; c < n_here; c += 8) {
                long long cell = c0 + c;
                if (ring > 0) cell %= ring;
                const size_t row = (size_t) cell;
                float dot[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) dot[h] = 0.0f;
                const int d0 = lane * 8;
                if (d0 < dim) {
                    float k8[8];
                    load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        dot[h] += k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                                  k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
                    }
                }
                const bool b16 = (lane & 16) != 0;
                float r4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float keep = b16 ? dot[j + 4] : dot[j];
                    const float send = b16 ? dot[j] : dot[j + 4];
                    r4[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16, WARP);
                }
                const bool b8 = (lane & 8) != 0;
                float r2[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float keep = b8 ? r4[j + 2] : r4[j];
                    const float send = b8 ? r4[j] : r4[j + 2];
                    r2[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8, WARP);
                }
                const bool b4 = (lane & 4) != 0;
                float t = (b4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, b4 ? r2[0] : r2[1], 4, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 2, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 1, WARP);
                if ((lane & 3) == 0) sp[(b4 ? 1 : 0) + (b8 ? 2 : 0) + (b16 ? 4 : 0)][c] = t * scale;
            }
        } else {
            for (int c = warp; c < n_here; c += 8) {
                long long cell = c0 + c;
                if (ring > 0) cell %= ring;
                const size_t row = (size_t) cell;
                float dot[G_MAX];
#pragma unroll
                for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
                for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                    float k8[8];
                    load_k8_nvfp4(k_nvfp4, row, kvh, n_kv, dim, d0, k8);
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                        dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
                }
                for (int h = 0; h < G; ++h) {
                    const float s = warp_sum(dot[h]);
                    if (lane == 0) sp[h][c] = s * scale;
                }
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -INFINITY;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -INFINITY;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_old - m_new);
            const float w0 = (lane < n_here && s0 > -INFINITY) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here && s1 > -INFINITY) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            __syncwarp();
            if (lane < n_here) sp[h][lane] = w0, spt[lane][h] = w0;
            if (lane + 32 < n_here) sp[h][lane + 32] = w1, spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            if constexpr (G8) {
                for (int c = 0; c < n_here; ++c) {
                    long long cell = c0 + c;
                    if (ring > 0) cell %= ring;
                    const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
                    const float4 wa = *reinterpret_cast<const float4*>(&spt[c][0]);
                    const float4 wb = *reinterpret_cast<const float4*>(&spt[c][4]);
                    acc[0] = fmaf(wa.x, v, acc[0]);
                    acc[1] = fmaf(wa.y, v, acc[1]);
                    acc[2] = fmaf(wa.z, v, acc[2]);
                    acc[3] = fmaf(wa.w, v, acc[3]);
                    acc[4] = fmaf(wb.x, v, acc[4]);
                    acc[5] = fmaf(wb.y, v, acc[5]);
                    acc[6] = fmaf(wb.z, v, acc[6]);
                    acc[7] = fmaf(wb.w, v, acc[7]);
                }
            } else {
                for (int c = 0; c < n_here; ++c) {
                    long long cell = c0 + c;
                    if (ring > 0) cell %= ring;
                    const float v = load_v1_nvfp4(v_nvfp4, (size_t) cell, kvh, n_kv, dim, tid);
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (ml_out && tid < G) {
        const size_t out_row = (size_t) qi * n_head + (size_t) kvh * G + tid;
        ml_out[2 * out_row + 0] = s_m[tid];
        ml_out[2 * out_row + 1] = s_l[tid];
    }
    if (tid < dim) {
        float* o_base = out + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            o_base[(size_t) h * dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
        }
    }
}

bool g_qsa_nvfp4_tc = true;

}  // namespace

void q4_qsa_attend_nvfp4_tc(bool on) { g_qsa_nvfp4_tc = on; }

void q4_kv_store_nvfp4(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                       int n_kv, int head_dim, int64_t pos, int rows, void* stream, int ring) {
    if (rows <= 0) return;
    if (n_kv <= 0 || head_dim <= 0 || head_dim > 1024 || (head_dim % kKvNvfp4Group) != 0)
        throw std::invalid_argument("q4_kv_store_nvfp4: head_dim must be a multiple of 16 up to 1024");
    int row_off = 0;
    if (ring > 0 && rows > ring) {
        row_off = rows - ring;
        const size_t skip = (size_t) row_off * (size_t) n_kv * (size_t) head_dim;
        k += skip;
        if (v) v += skip;
        rows = ring;
    }
    const unsigned planes = (v != nullptr && v_nvfp4 != nullptr) ? 2u : 1u;
    const unsigned bdim = (unsigned) ((head_dim + 31) & ~31);
    const dim3 grid((unsigned) rows, (unsigned) n_kv, planes);
    q4_kv_store_nvfp4_kernel<<<grid, bdim, 0, cs(stream)>>>(k, v, k_nvfp4, v_nvfp4, n_kv, head_dim, pos, nullptr,
                                                            row_off, ring);
    launched("q4_kv_store_nvfp4");
}

void q4_kv_store_nvfp4_at(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                          int n_kv, int head_dim, const long long* at, int rows, int ring, void* stream) {
    if (rows <= 0) return;
    if (n_kv <= 0 || head_dim <= 0 || head_dim > 1024 || (head_dim % kKvNvfp4Group) != 0 || !at)
        throw std::invalid_argument("q4_kv_store_nvfp4_at: invalid geometry or null at");
    int row_off = 0;
    if (ring > 0 && rows > ring) {
        row_off = rows - ring;
        const size_t skip = (size_t) row_off * (size_t) n_kv * (size_t) head_dim;
        k += skip;
        if (v) v += skip;
        rows = ring;
    }
    const unsigned planes = (v != nullptr && v_nvfp4 != nullptr) ? 2u : 1u;
    const unsigned bdim = (unsigned) ((head_dim + 31) & ~31);
    const dim3 grid((unsigned) rows, (unsigned) n_kv, planes);
    q4_kv_store_nvfp4_kernel<<<grid, bdim, 0, cs(stream)>>>(k, v, k_nvfp4, v_nvfp4, n_kv, head_dim, 0, at,
                                                            row_off, ring);
    launched("q4_kv_store_nvfp4_at");
}

void q4_qsa_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                         const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                         float* out, float* part_buf, size_t part_floats,
                         int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (rows <= 0) return;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (q4_qsa_v3_enabled() &&
        q4_qsa_attend_v3(q, nullptr, nullptr, Kvq8{}, Kvq8{}, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count,
                         out, part_buf, part_floats, dim, n_head, n_kv, rows, scale, ring, stream)) {
        return;
    }
#endif
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % kKvNvfp4Group) != 0 || G < 1 || G > 16 || n_head % n_kv != 0 ||
        !k_nvfp4 || !v_nvfp4)
        throw std::invalid_argument("q4_qsa_attend_nvfp4: unsupported head geometry or null NVFP4 pools");

    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks * (size_t) dim;
    const size_t ml_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks;
    const size_t need_floats = acc_floats + 2 * ml_floats;

    if (rows <= 16 && n_chunks > 0 && part_buf != nullptr && part_floats >= need_floats) {
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        const dim3 blocks(n_chunks, n_kv, rows);
        if (G <= 8)
            q4_qsa_attend_nvfp4_split_kernel<8><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count,
                part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        else
            q4_qsa_attend_nvfp4_split_kernel<16><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count,
                part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        q4_qsa_merge_kernel<<<dim3(n_head, rows), 256, 0, cs(stream)>>>(
            part_acc, part_m, part_l, out, n_chunks, dim, n_head);
        launched("q4_qsa_attend_nvfp4_split");
        return;
    }

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (g_qsa_nvfp4_tc && dim == 256 && q4_nvfp4_sm80()) {
        const float scale_log2 = scale * 1.4426950408889634f;
        const dim3 blocks((unsigned) rows, (unsigned) n_kv);
        q4_qsa_attend_nvfp4_tc_kernel<<<blocks, 128, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count, out, n_head, n_kv, scale_log2, ring);
        launched("q4_qsa_attend_nvfp4_tc");
        return;
    }
#endif

    const dim3 blocks(n_kv, rows);
    if (G == 8 && g_qsa_g8)
        q4_qsa_attend_nvfp4_batch_kernel<8, true><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count, out, dim, n_head, n_kv, scale, ring);
    else if (G <= 8)
        q4_qsa_attend_nvfp4_batch_kernel<8, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count, out, dim, n_head, n_kv, scale, ring);
    else
        q4_qsa_attend_nvfp4_batch_kernel<16, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count, out, dim, n_head, n_kv, scale, ring);
    launched("q4_qsa_attend_nvfp4_batch");
}

void q4_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                     int64_t pos, int rows, float* out, float* part_buf, size_t part_floats,
                     int dim, int n_head, int n_kv, float scale, void* stream,
                     bool whole, const long long* at, int room, int ring, float* ml_out) {
    if (rows <= 0) return;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % kKvNvfp4Group) != 0 || G < 1 || G > 16 || n_head % n_kv != 0 ||
        !k_nvfp4 || !v_nvfp4)
        throw std::invalid_argument("q4_attend_nvfp4: unsupported head geometry or null NVFP4 pools");
    if (at && room < 1)
        throw std::invalid_argument("q4_attend_nvfp4: device position `at` requires room >= 1");

    const int64_t max_keys = at ? (int64_t) room : (pos + (int64_t) rows);
    int keys_per_chunk = kQsaChunk;
    int n_chunks = 0;
    bool use_split = false;
    if (rows <= 16 && part_buf != nullptr && max_keys > 0) {
        while (keys_per_chunk <= 4096) {
            const int64_t nc = (max_keys + keys_per_chunk - 1) / keys_per_chunk;
            if (nc <= 65535) {
                const size_t need = (size_t) rows * (size_t) n_head * (size_t) nc * (size_t) (dim + 2);
                if (need <= part_floats) {
                    n_chunks = (int) nc;
                    use_split = true;
                    break;
                }
            }
            keys_per_chunk <<= 1;
        }
    }

    if (use_split) {
        const size_t acc_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks * (size_t) dim;
        const size_t ml_floats = (size_t) rows * (size_t) n_head * (size_t) n_chunks;
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        const dim3 blocks(n_chunks, n_kv, rows);
        if (G <= 8)
            q4_attend_nvfp4_split_kernel<8><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, pos, at, rows, whole, part_acc, part_m, part_l,
                n_chunks, keys_per_chunk, dim, n_head, n_kv, scale, ring);
        else
            q4_attend_nvfp4_split_kernel<16><<<blocks, 256, 0, cs(stream)>>>(
                q, k_nvfp4, v_nvfp4, pos, at, rows, whole, part_acc, part_m, part_l,
                n_chunks, keys_per_chunk, dim, n_head, n_kv, scale, ring);
        q4_attend_nvfp4_merge_kernel<<<dim3(n_head, rows), 256, 0, cs(stream)>>>(
            part_acc, part_m, part_l, out, ml_out, n_chunks, dim, n_head);
        launched("q4_attend_nvfp4_split");
        return;
    }

    const dim3 blocks(n_kv, rows);
    if (G == 8 && g_qsa_g8)
        q4_attend_nvfp4_batch_kernel<8, true><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, pos, at, rows, whole, out, ml_out, dim, n_head, n_kv, scale, ring);
    else if (G <= 8)
        q4_attend_nvfp4_batch_kernel<8, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, pos, at, rows, whole, out, ml_out, dim, n_head, n_kv, scale, ring);
    else
        q4_attend_nvfp4_batch_kernel<16, false><<<blocks, 256, 0, cs(stream)>>>(
            q, k_nvfp4, v_nvfp4, pos, at, rows, whole, out, ml_out, dim, n_head, n_kv, scale, ring);
    launched("q4_attend_nvfp4_batch");
}

// ---- 9. Opt-in Batched FP16 KV Append (STRATA_POLY_BATCH_KV_F16=1, ported from upstream 744b5d74b) ----

bool q4_batch_kv_f16_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_BATCH_KV_F16");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}

__global__ void q4_kv_append_f16_steps_kernel(
        half* __restrict__ keys, half* __restrict__ vals,
        const float* __restrict__ k, const float* __restrict__ v,
        int kv_stride, int64_t pos_base, int ring,
        const long long* __restrict__ at, int t_off,
        half* __restrict__ h_keys, half* __restrict__ h_vals) {
    const int d = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (d >= kv_stride) return;
    const int t = t_off + (int) blockIdx.y;
    const int64_t p = (at != nullptr ? (int64_t) (*at) : pos_base) + (int64_t) t;
    const int64_t dst_row = (ring > 0) ? (p % ring) : p;
    const size_t src_idx = (size_t) t * (size_t) kv_stride + (size_t) d;
    const size_t dst_idx = (size_t) dst_row * (size_t) kv_stride + (size_t) d;
    const half hk = __float2half(k[src_idx]);
    const half hv = __float2half(v[src_idx]);
    keys[dst_idx] = hk;
    vals[dst_idx] = hv;
    if (h_keys != nullptr && h_vals != nullptr) {
        const size_t h_idx = (size_t) p * (size_t) kv_stride + (size_t) d;
        h_keys[h_idx] = hk;
        h_vals[h_idx] = hv;
    }
}

void q4_kv_append_f16_steps(uint16_t* keys, uint16_t* vals, const float* k, const float* v,
                            int kv_stride, int64_t pos, int rows, int ring, void* stream,
                            const long long* at, uint16_t* h_keys, uint16_t* h_vals) {
    if (rows <= 0 || kv_stride <= 0) return;
    constexpr int kThreads = 256;
    constexpr int kMaxGridY = 32768;
    const unsigned gx = (unsigned) ((kv_stride + kThreads - 1) / kThreads);
    for (int t0 = 0; t0 < rows; t0 += kMaxGridY) {
        const int n_chunk = (rows - t0 < kMaxGridY) ? (rows - t0) : kMaxGridY;
        const dim3 grid(gx, (unsigned) n_chunk);
        q4_kv_append_f16_steps_kernel<<<grid, kThreads, 0, cs(stream)>>>(
            reinterpret_cast<half*>(keys), reinterpret_cast<half*>(vals), k, v,
            kv_stride, pos, ring, at, t0,
            reinterpret_cast<half*>(h_keys), reinterpret_cast<half*>(h_vals));
    }
    launched("q4_kv_append_f16_steps");
}

__global__ void q4_kv_append_f16_seqs_kernel(
        const float* __restrict__ k, const float* __restrict__ v,
        const Q4KvF16Seqs seqs, const long long* __restrict__ at,
        int kv_stride) {
    const int d = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (d >= kv_stride) return;
    const int t = (int) blockIdx.y;
    const int64_t dst_row = (int64_t) at[2 * t];
    const size_t src_idx = (size_t) t * (size_t) kv_stride + (size_t) d;
    const size_t dst_idx = (size_t) dst_row * (size_t) kv_stride + (size_t) d;
    reinterpret_cast<half*>(seqs.keys[t])[dst_idx] = __float2half(k[src_idx]);
    reinterpret_cast<half*>(seqs.vals[t])[dst_idx] = __float2half(v[src_idx]);
}

void q4_kv_append_f16_seqs(const float* k, const float* v, const Q4KvF16Seqs& seqs,
                           const long long* at, int kv_stride, int rows, void* stream) {
    if (rows <= 0 || kv_stride <= 0) return;
    if (rows > Q4KvF16Seqs::kMax) throw std::invalid_argument("q4_kv_append_f16_seqs: too many rows");
    constexpr int kThreads = 256;
    const dim3 grid((unsigned) ((kv_stride + kThreads - 1) / kThreads), (unsigned) rows);
    q4_kv_append_f16_seqs_kernel<<<grid, kThreads, 0, cs(stream)>>>(k, v, seqs, at, kv_stride);
    launched("q4_kv_append_f16_seqs");
}

// ---- 10. MTP Leviathan Top-16 Logits Sampler & MEGA_GRAPH Verify->Draft Chaining ----

namespace {

constexpr int kMtpTopBlocks = 64;
constexpr int kMtpTopK = 16;

__device__ __forceinline__ bool q4_better_cand(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

template <int OFF>
__device__ __forceinline__ void q4_topk_step3(float& v, int& id, int& who) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, OFF, WARP);
    const int oi = __shfl_xor_sync(0xffffffffu, id, OFF, WARP);
    const int ow = __shfl_xor_sync(0xffffffffu, who, OFF, WARP);
    if (q4_better_cand(ov, oi, v, id)) {
        v = ov;
        id = oi;
        who = ow;
    }
}

__device__ __forceinline__ float q4_mtp_philox_uniform(uint64_t seed, uint64_t counter) {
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

// Zero-local-stack exact per-block top-16 over logits[c0..c1): keeps sorted per-thread top-16 in shared memory
// (256 * 17 * 8 B = 34,816 B <= 48 KiB) so local stack is 0 B.
__global__ void __launch_bounds__(256) q4_mtp_logits_topk16_blocks_kernel(
        const float* __restrict__ logits, int n, float* __restrict__ cval, int32_t* __restrict__ cidx) {
    pdl_wait();
    __shared__ float sv[256][kMtpTopK + 1];
    __shared__ int32_t si[256][kMtpTopK + 1];
    __shared__ float wv[8];
    __shared__ int32_t wi[8], wt[8];

    const int blk = (int) blockIdx.x, tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int cs = (n + kMtpTopBlocks - 1) / kMtpTopBlocks;
    const int c0 = blk * cs;
    const int c1 = min(c0 + cs, n);
    const float ninf = __int_as_float(0xff800000);

    for (int j = 0; j < kMtpTopK; ++j) {
        sv[tid][j] = ninf;
        si[tid][j] = 0x7fffffff;
    }

    for (int i = c0 + tid; i < c1; i += 256) {
        float v = logits[i];
        int id = i;
        if (!isfinite(v) || !(v > sv[tid][kMtpTopK - 1])) continue;
        for (int j = 0; j < kMtpTopK; ++j) {
            if (v > sv[tid][j]) {
                const float tv = sv[tid][j];
                const int ti = si[tid][j];
                sv[tid][j] = v;
                si[tid][j] = id;
                v = tv;
                id = ti;
            }
        }
    }

    int head = 0;
    for (int k = 0; k < kMtpTopK; ++k) {
        float v = (head < kMtpTopK) ? sv[tid][head] : ninf;
        int id = (head < kMtpTopK) ? si[tid][head] : 0x7fffffff;
        int who = tid;
        q4_topk_step3<16>(v, id, who);
        q4_topk_step3<8>(v, id, who);
        q4_topk_step3<4>(v, id, who);
        q4_topk_step3<2>(v, id, who);
        q4_topk_step3<1>(v, id, who);
        if (lane == 0) {
            wv[warp] = v;
            wi[warp] = id;
            wt[warp] = who;
        }
        __syncthreads();
        float bv = wv[0];
        int bi = wi[0], bw = wt[0];
        for (int w = 1; w < 8; ++w) {
            if (q4_better_cand(wv[w], wi[w], bv, bi)) {
                bv = wv[w];
                bi = wi[w];
                bw = wt[w];
            }
        }
        if (tid == 0) {
            const int o = blk * kMtpTopK + k;
            cval[o] = bv;
            cidx[o] = (bv > ninf) ? bi : -1;
        }
        if (tid == bw) ++head;
        __syncthreads();
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(256) q4_mtp_logits_topk16_merge_sample_kernel(
        const float* __restrict__ cval, const int32_t* __restrict__ cidx,
        const int32_t* __restrict__ idx_map, float draw_temp, uint64_t seed, uint64_t counter,
        Likeliest* __restrict__ out, int32_t* __restrict__ out_q_ids, float* __restrict__ out_q_p) {
    pdl_wait();
    constexpr int kNC = kMtpTopBlocks * kMtpTopK;
    __shared__ float sv[kNC];
    __shared__ int32_t si[kNC];
    __shared__ float wv[8];
    __shared__ int32_t wi[8], wp[8];
    __shared__ float tv[kMtpTopK];
    __shared__ int32_t tt[kMtpTopK];
    __shared__ float tp[kMtpTopK];

    const int tid = (int) threadIdx.x;
    const float ninf = __int_as_float(0xff800000);
    for (int i = tid; i < kNC; i += 256) {
        sv[i] = cval[i];
        si[i] = cidx[i];
    }
    __syncthreads();

    for (int k = 0; k < kMtpTopK; ++k) {
        float bv = ninf;
        int bi = 0x7fffffff, bp = -1;
        for (int i = tid; i < kNC; i += 256) {
            if (si[i] >= 0 && q4_better_cand(sv[i], si[i], bv, bi)) {
                bv = sv[i];
                bi = si[i];
                bp = i;
            }
        }
        q4_topk_step3<16>(bv, bi, bp);
        q4_topk_step3<8>(bv, bi, bp);
        q4_topk_step3<4>(bv, bi, bp);
        q4_topk_step3<2>(bv, bi, bp);
        q4_topk_step3<1>(bv, bi, bp);
        if ((tid & 31) == 0) {
            wv[tid >> 5] = bv;
            wi[tid >> 5] = bi;
            wp[tid >> 5] = bp;
        }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w) {
                if (q4_better_cand(wv[w], wi[w], v, ix)) {
                    v = wv[w];
                    ix = wi[w];
                    p = wp[w];
                }
            }
            if (p >= 0) si[p] = -1;
            tv[k] = (p >= 0) ? v : ninf;
            tt[k] = (p >= 0) ? (idx_map ? idx_map[ix] : ix) : -1;
            tp[k] = 0.0f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int bj = 0;
        float bv = tv[0];
        for (int j = 1; j < kMtpTopK; ++j) {
            if (tv[j] > bv || (tv[j] == bv && tt[j] >= 0 && (tt[bj] < 0 || tt[j] < tt[bj]))) {
                bv = tv[j];
                bj = j;
            }
        }
        int pick = bj;
        float pick_p = 1.0f;
        if (draw_temp > 0.0f && bv > ninf) {
            const float inv_t = 1.0f / draw_temp;
            float zt = 0.0f;
            for (int j = 0; j < kMtpTopK; ++j) {
                const float e = (tv[j] > ninf) ? ((tv[j] == bv) ? 1.0f : __expf((tv[j] - bv) * inv_t)) : 0.0f;
                tp[j] = e;
                zt += e;
            }
            if (zt > 0.0f) {
                const float inv_zt = 1.0f / zt;
                const float u = q4_mtp_philox_uniform(seed, counter);
                float cum = 0.0f;
                int chosen = -1;
                int last_pos = bj;
                for (int j = 0; j < kMtpTopK; ++j) {
                    const float pj = tp[j] * inv_zt;
                    tp[j] = pj;
                    if (pj > 0.0f) {
                        last_pos = j;
                        cum += pj;
                        if (chosen < 0 && u < cum) chosen = j;
                    }
                }
                pick = (chosen >= 0) ? chosen : last_pos;
                pick_p = tp[pick];
            } else {
                tp[bj] = 1.0f;
            }
        } else if (bv > ninf) {
            float z = 0.0f;
            for (int j = 0; j < kMtpTopK; ++j) {
                const float e = (tv[j] > ninf) ? __expf(tv[j] - bv) : 0.0f;
                tp[j] = e;
                z += e;
            }
            const float inv_z = (z > 0.0f) ? (1.0f / z) : 1.0f;
            for (int j = 0; j < kMtpTopK; ++j) tp[j] *= inv_z;
            pick_p = tp[bj];
        }
        if (out) {
            out->token = (tt[pick] >= 0) ? tt[pick] : 0;
            out->prob = pick_p;
        }
        if (out_q_ids && out_q_p) {
            for (int j = 0; j < kMtpTopK; ++j) {
                out_q_ids[j] = tt[j];
                out_q_p[j] = tp[j];
            }
        }
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(32) q4_mega_accept_df2_kernel(
        const Likeliest* __restrict__ w_pick, Q4MegaTokens cand, int t, int64_t pos0,
        int32_t epoch, int32_t mask_id, int block_size, int32_t* __restrict__ df2_d_meta) {
    if (threadIdx.x != 0) return;
    int right = 0;
    while (right + 1 < t && w_pick[right].token == cand.tok[right + 1]) ++right;
    const int32_t anchor = w_pick[right].token;
    const int32_t next_s = (int32_t) (pos0 + right + 1);
    for (int i = 0; i < 8; ++i) df2_d_meta[i] = 0;
    for (int i = 0; i < 8; ++i) df2_d_meta[8 + i] = next_s + i;
    df2_d_meta[16] = anchor;
    df2_d_meta[17] = next_s;
    df2_d_meta[18] = epoch;
    for (int i = 19; i <= 23; ++i) df2_d_meta[i] = 0;
    df2_d_meta[24] = anchor;
    for (int i = 1; i < 8; ++i) df2_d_meta[24 + i] = (i < block_size) ? mask_id : mask_id;
}

}  // namespace

size_t q4_mtp_logits_topk16_scratch_bytes() {
    return (size_t) kMtpTopBlocks * (size_t) kMtpTopK * (sizeof(float) + sizeof(int32_t));
}

void q4_mtp_logits_topk16_sample(const float* logits, const int32_t* idx_map, int64_t n_vocab,
                                 float draw_temp, uint64_t seed, uint64_t counter,
                                 void* scratch, Likeliest* out, int32_t* out_q_ids, float* out_q_p,
                                 void* stream) {
    if (!logits || !scratch || n_vocab <= 0) {
        throw std::invalid_argument("q4_mtp_logits_topk16_sample: invalid args");
    }
    float* cval = static_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(cval + kMtpTopBlocks * kMtpTopK);
    launch_pdl(q4_mtp_logits_topk16_blocks_kernel, dim3(kMtpTopBlocks), dim3(256), 0, cs(stream),
               logits, (int) n_vocab, cval, cidx);
    launch_pdl(q4_mtp_logits_topk16_merge_sample_kernel, dim3(1), dim3(256), 0, cs(stream),
               cval, cidx, idx_map, draw_temp, seed, counter, out, out_q_ids, out_q_p);
    launched("q4_mtp_logits_topk16_sample");
}

void q4_mega_accept_df2(const Likeliest* w_pick, Q4MegaTokens cand, int t, int64_t pos0,
                        int32_t epoch, int32_t mask_id, int block_size,
                        int32_t* df2_d_meta, void* stream) {
    if (!w_pick || !df2_d_meta || t < 1 || t > 8) return;
    q4_mega_accept_df2_kernel<<<1, 32, 0, cs(stream)>>>(
        w_pick, cand, t, pos0, epoch, mask_id, block_size, df2_d_meta);
    launched("q4_mega_accept_df2");
}

// ---- 12. Multi-Segment Single-Launch Concurrent Batch Windows (STRATA_POLY_MULTI_SEG_ATTN) ----

namespace {

__device__ __forceinline__ float q4_seg_q8_clamp_scale(float amax) {
    constexpr float kMaxScale = 515.5f;  // floor_fp16(65504.0f / 127.0f)
    if (!(amax > 0.0f)) return 0.0f;
    return fminf(amax / 127.0f, kMaxScale);
}

__device__ __forceinline__ int8_t q4_seg_q8_quant_rint(float v, float id) {
    if (isnan(v)) return 0;
    float q = rintf(v * id);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    return (int8_t) q;
}

__device__ __forceinline__ float q4_seg_q8_finite_f32(uint16_t h) {
    const uint16_t clean = (h & 0x7c00u) == 0x7c00u ? 0u : h;
    return __half2float(__ushort_as_half(clean));
}

__global__ void q4_idx_store_pool_seg_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const QsaSegSlot* __restrict__ d_slots, QsaSegRowMap row_map,
        const long long* __restrict__ at,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections, float eps) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int r = blockIdx.x;
    const int d = threadIdx.x;
    const uint8_t sid = row_map.slot[r];
    const QsaSegSlot sl = d_slots[sid];
    float* ring = sl.idx_raw_ring;
    float* pool = sl.idx_pool;
    const long long p = at[2 * r];
    const long long trn = at[2 * r + 1];

    int r0 = r;
    while (r0 > 0 && row_map.slot[r0 - 1] == sid) --r0;
    const long long p0 = at[2 * r0];
    const float* raw_cur = idx_kraw + (size_t) r0 * (size_t) idx_dim;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = trn - (idx_block - 1);
        pool_and_rope_block(raw_cur, ring, w_k_norm, pool + (size_t) b * (size_t) idx_dim,
                            idx_dim, idx_block, n_rot, theta_scale, sections,
                            p, p0, turn_first, nullptr, eps, s_vec, s_part);
    }
    ring[(size_t) (p & (kIdxRawRing - 1)) * (size_t) idx_dim + (size_t) d] =
        idx_kraw[(size_t) r * (size_t) idx_dim + (size_t) d];
}

__global__ void __launch_bounds__(256)
q4_kv_store_seg_f16_kernel(const float* __restrict__ k, const float* __restrict__ v,
                           const QsaSegSlot* __restrict__ d_slots, QsaSegRowMap row_map,
                           const long long* __restrict__ at, int kv_dim) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= kv_dim) return;
    const int r = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0u;
    const QsaSegSlot sl = d_slots[row_map.slot[r]];
    const long long pos = at[2 * r];
    const float val = (is_v ? v : k)[(size_t) r * (size_t) kv_dim + (size_t) i];
    const half hv = __float2half(val);
    uint16_t* dst = static_cast<uint16_t*>(is_v ? sl.v_primary : sl.k_primary);
    dst[(size_t) pos * (size_t) kv_dim + (size_t) i] = *reinterpret_cast<const uint16_t*>(&hv);
}

__global__ void __launch_bounds__(64)
q4_kv_store_seg_q8_kernel(const float* __restrict__ k, const float* __restrict__ v,
                          const QsaSegSlot* __restrict__ d_slots, QsaSegRowMap row_map,
                          const long long* __restrict__ at, int kv_dim, int nb, size_t rs) {
    const int blk = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (blk >= nb) return;
    const int r = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0u;
    const QsaSegSlot sl = d_slots[row_map.slot[r]];
    const long long pos = at[2 * r];
    const float* xr = (is_v ? v : k) + (size_t) r * (size_t) kv_dim + (size_t) blk * 32;
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(xr[j]));
    const float d = q4_seg_q8_clamp_scale(amax);
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    const half hd = __float2half(d);
    uint16_t* scales = static_cast<uint16_t*>(is_v ? sl.v_aux : sl.k_aux);
    int8_t* codes = static_cast<int8_t*>(is_v ? sl.v_primary : sl.k_primary);
    scales[(size_t) pos * (rs >> 5) + (size_t) blk] = *reinterpret_cast<const uint16_t*>(&hd);
    int8_t* cr = codes + (size_t) pos * rs + (size_t) blk * 32;
#pragma unroll
    for (int j = 0; j < 32; ++j) cr[j] = q4_seg_q8_quant_rint(xr[j], id);
}

__global__ void __launch_bounds__(64)
q4_kv_store_seg_q4_kernel(const float* __restrict__ k, const float* __restrict__ v,
                          const QsaSegSlot* __restrict__ d_slots, QsaSegRowMap row_map,
                          const long long* __restrict__ at, int kv_dim, int nb) {
    const int blk = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (blk >= nb) return;
    const int r = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0u;
    const QsaSegSlot sl = d_slots[row_map.slot[r]];
    const long long pos = at[2 * r];
    const float* xr = (is_v ? v : k) + (size_t) r * (size_t) kv_dim + (size_t) blk * 32;
    float amax = 0.0f, mval = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float val = xr[j];
        const float a = fabsf(val);
        if (a > amax || (a == amax && val > mval)) {
            amax = a;
            mval = val;
        }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    // Write block_q4_0::d via a 2-byte aligned uint16_t* store (sizeof(block_q4_0) == 18 is always even).
    // Avoids CUDA 12.4 ptxas miscompiling packed U8 stores of half bits into F2I.U8.F16.TRUNC.NTZ.
    const uint16_t d_bits = __half_as_ushort(__float2half(d));
    block_q4_0* out = static_cast<block_q4_0*>(is_v ? sl.v_primary : sl.k_primary);
    const size_t bidx = (size_t) pos * (size_t) nb + (size_t) blk;
    block_q4_0& b = out[bidx];
    *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(out) + bidx * sizeof(block_q4_0)) = d_bits;
    int8_t* shadow = is_v ? sl.v_q8_shadow : sl.k_q8_shadow;
    uint16_t* scales = static_cast<uint16_t*>(is_v ? sl.v_aux : sl.k_aux);
    if (scales) scales[(size_t) pos * (size_t) nb + (size_t) blk] = d_bits;
    int8_t* cr = shadow ? (shadow + (size_t) pos * (size_t) kv_dim + (size_t) blk * 32) : nullptr;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int q0 = __float2int_rz(xr[j] * id + 8.5f);
        const int q1 = __float2int_rz(xr[j + 16] * id + 8.5f);
        const uint8_t c0 = (uint8_t) (q0 < 0 ? 0 : (q0 > 15 ? 15 : q0));
        const uint8_t c1 = (uint8_t) (q1 < 0 ? 0 : (q1 > 15 ? 15 : q1));
        b.qs[j] = (uint8_t) (c0 | (c1 << 4));
        if (cr) {
            cr[j]      = (int8_t) ((int) c0 - 8);
            cr[j + 16] = (int8_t) ((int) c1 - 8);
        }
    }
}

__global__ void q4_kv_store_seg_nvfp4_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                             const QsaSegSlot* __restrict__ d_slots, QsaSegRowMap row_map,
                                             const long long* __restrict__ at, int n_kv, int head_dim) {
    const size_t r = (size_t) blockIdx.x;
    const int h = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0u;
    const int tid = (int) threadIdx.x;

    const float x = (tid < head_dim)
                        ? (is_v ? v : k)[(r * (size_t) n_kv + (size_t) h) * (size_t) head_dim + (size_t) tid]
                        : 0.0f;
    float amax = fabsf(x);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
    const uint8_t sc = kv_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float sf = kv_nvfp4_ue4m3_to_f32(sc);
    const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
    const uint8_t q = kv_nvfp4_f32_to_e2m1(x * inv);
    const uint8_t q_hi = (uint8_t) __shfl_xor_sync(0xffffffffu, (uint32_t) q, 1, 16);

    if (tid < head_dim) {
        const QsaSegSlot sl = d_slots[row_map.slot[r]];
        const long long pos = at[2 * r];
        const size_t packed_bytes = (size_t) (head_dim >> 1);
        const size_t head_bytes = packed_bytes + (size_t) (head_dim >> 4);
        uint8_t* dst = static_cast<uint8_t*>(is_v ? sl.v_primary : sl.k_primary) +
                       ((size_t) pos * (size_t) n_kv + (size_t) h) * head_bytes;
        if ((tid & 1) == 0) dst[tid >> 1] = (uint8_t) (q | (q_hi << 4));
        if ((tid & 15) == 0) dst[packed_bytes + (tid >> 4)] = sc;
    }
}

__global__ void __launch_bounds__(256)
q4_qsa_score_seg_kernel(const float* __restrict__ idx_q, const QsaSegSlot* __restrict__ d_slots,
                        QsaSegRowMap row_map, const long long* __restrict__ at,
                        float* __restrict__ score, int score_stride, int max_blocks,
                        int top_blocks, int idx_heads, int idx_dim, int idx_block) {
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int b = (int) blockIdx.x * 8 + warp;
    const int t = (int) blockIdx.y;
    if (b >= max_blocks) return;

    const long long p = at[2 * t];
    const long long nv = (p + 1) / idx_block;
    if (nv <= top_blocks) return;
    if (b >= nv) {
        if (lane == 0) score[(size_t) t * (size_t) score_stride + (size_t) b] = -INFINITY;
        return;
    }

    const float* idx_pool = d_slots[row_map.slot[t]].idx_pool;
    const float* kb = idx_pool + (size_t) b * (size_t) idx_dim;
    const float* qt = idx_q + (size_t) t * (size_t) idx_heads * (size_t) idx_dim;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    float total = 0.0f;
    if (idx_dim == 128) {
        const float4 k4 = *reinterpret_cast<const float4*>(kb + lane * 4);
        for (int h = 0; h < idx_heads; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + h * 128 + lane * 4);
            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    } else {
        for (int h = 0; h < idx_heads; ++h) {
            const float* qh = qt + (size_t) h * (size_t) idx_dim;
            float d = 0.0f;
            for (int i = lane; i < idx_dim; i += WARP) d = fmaf(kb[i], qh[i], d);
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    }
    if (lane == 0) score[(size_t) t * (size_t) score_stride + (size_t) b] = total * inv_sqrt_d;
}

__global__ void __launch_bounds__(256)
q4_qsa_topk_seg_kernel(const float* __restrict__ score, int score_stride,
                       int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                       int top_blocks, int idx_block, const long long* __restrict__ at) {
    __shared__ int hist[256];
    __shared__ int s_digit, s_above;
    __shared__ int s_wg[8], s_we[8];

    const int qi = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const long long p = at[2 * qi];
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * (size_t) sel_cap;

    if (nv <= top_blocks) {
        if (tid == 0) sel_count[qi] = n_kv;
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + (size_t) qi * (size_t) score_stride;
    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int b = tid; b < nv; b += 256) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= top_blocks) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    const unsigned lt = (1u << lane) - 1u;
    int eq_seen = 0, written = 0;
    for (int base = 0; base < nv; base += 256) {
        const int b = base + tid;
        const uint32_t k = b < nv ? order_key(sc[b]) : 0u;
        const bool g = b < nv && k > thr;
        const bool e = b < nv && k == thr;
        const unsigned me = __ballot_sync(0xffffffffu, e);
        if (lane == 0) s_we[warp] = __popc(me);
        __syncthreads();
        int e_before = eq_seen, e_round = 0;
        for (int w = 0; w < 8; ++w) {
            e_before += w < warp ? s_we[w] : 0;
            e_round += s_we[w];
        }
        const bool sel = g || (e && e_before + __popc(me & lt) < eq_budget);
        const unsigned ms = __ballot_sync(0xffffffffu, sel);
        if (lane == 0) s_wg[warp] = __popc(ms);
        __syncthreads();
        int s_before = written, s_round = 0;
        for (int w = 0; w < 8; ++w) {
            s_before += w < warp ? s_wg[w] : 0;
            s_round += s_wg[w];
        }
        if (sel) {
            int wpos = (s_before + __popc(ms & lt)) * idx_block;
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        }
        eq_seen += e_round;
        written += s_round;
        __syncthreads();
    }
    if (tid < n_tail) {
        out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    }
    if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}

__global__ void __launch_bounds__(128)
q4_gdn_conv_l2_gates_segs_kernel(const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
                                 const float* __restrict__ conv_w, const Q4GdnSegs segs,
                                 float* __restrict__ qkv_out, float* __restrict__ alpha_out, float* __restrict__ beta_out,
                                 const float* __restrict__ dt, const float* __restrict__ a,
                                 int s_dim, int k_heads, int v_heads, float eps) {
    pdl_trigger();
    pdl_wait();
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = (int) blockIdx.x;
    const int sg = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    const int r0 = segs.first[sg];
    const int m = segs.rows[sg];

    if (b == conv_heads) {
        const int total = m * v_heads;
        for (int at = d; at < total; at += (int) blockDim.x) {
            const int lt = at / v_heads;
            const int h = at - lt * v_heads;
            const int t = r0 + lt;
            const float* ba = beta_alpha + (size_t) t * (size_t) (2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[(size_t) t * (size_t) v_heads + (size_t) h] =
                expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            beta_out[(size_t) t * (size_t) v_heads + (size_t) h] = q4_sigmoid(raw_b);
        }
        return;
    }

    __shared__ float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);
    const int c = b * s_dim + d;
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = 1.0f / sqrtf(float(s_dim));

    const float* wc = conv_w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* st = segs.past[sg] + (size_t) c * 3;
    float* sp = segs.snap_past[sg];
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int lt = 0; lt < m; ++lt) {
        const int t = r0 + lt;
        const float v = qkv_gate[(size_t) t * qg_stride + (size_t) c];
        const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (lt == 0 && sp) {
            float* dst = sp + (size_t) c * 3;
            dst[0] = s0;
            dst[1] = s1;
            dst[2] = s2;
        }
        float y = sum * q4_sigmoid(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part);
            y = y / sqrtf(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[(size_t) t * (size_t) conv_dim + (size_t) c] = y;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_segs_kernel(const float* __restrict__ qkv, const float* __restrict__ decay,
                             const float* __restrict__ share, const Q4GdnSegs segs, float* __restrict__ out,
                             int dim, int n_head, int k_heads) {
    pdl_trigger();
    pdl_wait();
    const int sg = (int) blockIdx.y;
    const int r0 = segs.first[sg];
    const int m = segs.rows[sg];
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = (int) blockIdx.x / per_head, hk = h % k_heads;
    const int j = ((int) blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = (int) threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * (size_t) k_heads;
    const size_t d_inner = (size_t) dim * (size_t) n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * (size_t) dim + (size_t) j) * (size_t) dim;
    float* col = segs.state[sg] + mine;
    float* snap_base = segs.snap_state[sg];
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + (size_t) row * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[(size_t) hk * (size_t) dim + lane + k * WARP];
            kk[k] = x[keys + (size_t) hk * (size_t) dim + lane + k * WARP];
        }
        v = x[2 * keys + (size_t) h * (size_t) dim + j];
        dc = decay[(size_t) row * (size_t) n_head + h];
        sh = share[(size_t) row * (size_t) n_head + h];
    };
    if (m > 0) fetch(r0, qa, ka, va, da, sa);
    for (int lt = 0; lt < m; ++lt) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (lt + 1 < m) fetch(r0 + lt + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
        float* sn = (lt == 0 && snap_base) ? (snap_base + mine) : nullptr;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = lane + k * WARP;
            const float nv = fmaf(da, c[k], ka[k] * delta);
            c[k] = nv;
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
            if (sn) __stcs(sn + i, nv);
#else
            if (sn) sn[i] = nv;
#endif
            o = fmaf(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[(size_t) (r0 + lt) * d_inner + (size_t) h * (size_t) dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb;
        da = db;
        sa = sb;
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * WARP] = c[k];
}

template <int KV_MODE>
__device__ __forceinline__ float seg_load_kv_elem(const QsaSegSlot& sl, bool is_v, size_t cell, int kvh, int n_kv,
                                                  int dim, size_t q8_rs, int d) {
    if constexpr (KV_MODE == kQsaSegFp16) {
        const uint16_t* p = static_cast<const uint16_t*>(is_v ? sl.v_primary : sl.k_primary);
        return __half2float(__ushort_as_half(__ldg(p + (cell * (size_t) n_kv + (size_t) kvh) * (size_t) dim + d)));
    } else if constexpr (KV_MODE == kQsaSegQ8_0) {
        const size_t cs = q8_rs ? q8_rs : (size_t) n_kv * (size_t) dim;
        const size_t ss = cs >> 5;
        const int8_t* codes = static_cast<const int8_t*>(is_v ? sl.v_primary : sl.k_primary);
        const uint16_t* sc = static_cast<const uint16_t*>(is_v ? sl.v_aux : sl.k_aux);
        const float s = q4_seg_q8_finite_f32(__ldg(sc + cell * ss + (size_t) kvh * (size_t) (dim >> 5) + (d >> 5)));
        const int8_t c = __ldg(codes + cell * cs + (size_t) kvh * (size_t) dim + d);
        return float(c) * s;
    } else if constexpr (KV_MODE == kQsaSegNvfp4) {
        const uint8_t* p = static_cast<const uint8_t*>(is_v ? sl.v_primary : sl.k_primary);
        return load_v1_nvfp4(p, cell, kvh, n_kv, dim, d);
    } else {
        const int nb_head = dim >> 5;
        const int nb_row = n_kv * nb_head;
        const block_q4_0* p = static_cast<const block_q4_0*>(is_v ? sl.v_primary : sl.k_primary);
        const block_q4_0& b = p[cell * (size_t) nb_row + (size_t) kvh * (size_t) nb_head + (size_t) (d >> 5)];
        const float s = q4_seg_q8_finite_f32(b.d);
        const int in_b = d & 31;
        const uint8_t byte = b.qs[in_b & 15];
        const int nib = (in_b < 16) ? (int) (byte & 0x0Fu) : (int) (byte >> 4);
        return float(nib - 8) * s;
    }
}

template <int KV_MODE, bool SPARSE>
__global__ void __launch_bounds__(128)
q4_seg_attend_generic_kernel(const float* __restrict__ q, const QsaSegSlot* __restrict__ d_slots,
                             QsaSegRowMap row_map, const long long* __restrict__ at,
                             const int32_t* __restrict__ sel_ids, int sel_cap,
                             const int32_t* __restrict__ sel_count,
                             float* __restrict__ out, const float* __restrict__ qg, QB* __restrict__ q8_out,
                             int dim, int n_head, int n_kv, size_t q8_rs, float scale) {
    __shared__ float s_part[4];
    __shared__ float s_q[512];
    __shared__ float s_acc[512];
    const int h = (int) blockIdx.x;
    const int qi = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int G = n_head / n_kv;
    const int kvh = h / G;

    const QsaSegSlot sl = d_slots[row_map.slot[qi]];
    const int n_ids = SPARSE ? sel_count[qi] : (int) (at[2 * qi] + 1);
    const int32_t* ids = SPARSE ? (sel_ids + (size_t) qi * (size_t) sel_cap) : nullptr;
    const float* qh = q + ((size_t) qi * (size_t) n_head + (size_t) h) * (size_t) dim;

    for (int d = tid; d < dim; d += 128) {
        s_q[d] = qh[d];
        s_acc[d] = 0.0f;
    }
    __syncthreads();

    float m = -INFINITY;
    float l = 0.0f;
    for (int e = 0; e < n_ids; ++e) {
        const int cell = SPARSE ? ids[e] : e;
        if (cell < 0) continue;
        float dot = 0.0f;
        for (int d = tid; d < dim; d += 128) {
            const float kv = seg_load_kv_elem<KV_MODE>(sl, false, (size_t) cell, kvh, n_kv, dim, q8_rs, d);
            dot = fmaf(s_q[d], kv, dot);
        }
        const float sc = block_sum_128(dot, s_part) * scale;
        const float nm = fmaxf(m, sc);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - nm);
        const float p = expf(sc - nm);
        l = l * alpha + p;
        m = nm;
        for (int d = tid; d < dim; d += 128) {
            const float vv = seg_load_kv_elem<KV_MODE>(sl, true, (size_t) cell, kvh, n_kv, dim, q8_rs, d);
            s_acc[d] = fmaf(p, vv, s_acc[d] * alpha);
        }
    }
    __syncthreads();

    const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
    const size_t base_out = ((size_t) qi * (size_t) n_head + (size_t) h) * (size_t) dim;
    const size_t base_qg = ((size_t) qi * (size_t) n_head + (size_t) h) * (size_t) (2 * dim) + (size_t) dim;
    for (int d = tid; d < dim; d += 128) {
        float val = s_acc[d] * inv_l;
        if (qg) val *= q4_sigmoid(qg[base_qg + (size_t) d]);
        if (out) out[base_out + (size_t) d] = val;
        if (q8_out) {
            QB* q_row = q8_out + (size_t) qi * ((size_t) n_head * (size_t) dim >> 5);
            q8_put(q_row, h * dim + d, val);
        }
    }
}

}  // namespace

void q4_idx_store_pool_seg(const float* idx_kraw, const float* w_k_norm, const QsaSegSlot* d_slots,
                           QsaSegRowMap row_map, const long long* at, int idx_dim, int idx_block, int n_rot,
                           float theta_scale, int sections, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (rows > kQsaSegMaxRows || idx_dim <= 0 || idx_dim > 256 || !d_slots || !at)
        throw std::invalid_argument("q4_idx_store_pool_seg: invalid geometry or null pointers");
    q4_idx_store_pool_seg_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
        idx_kraw, w_k_norm, d_slots, row_map, at, idx_dim, idx_block, n_rot, theta_scale, sections, eps);
    launched("q4_idx_store_pool_seg");
}

void q4_kv_store_seg(const float* k, const float* v, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                     const long long* at, int kv_mode, int n_kv, int head_dim, size_t q8_rs, int rows,
                     void* stream) {
    if (rows <= 0) return;
    if (rows > kQsaSegMaxRows || n_kv <= 0 || head_dim <= 0 || !d_slots || !at)
        throw std::invalid_argument("q4_kv_store_seg: invalid geometry or null pointers");
    const int kv_dim = n_kv * head_dim;
    if (kv_mode == kQsaSegFp16) {
        q4_kv_store_seg_f16_kernel<<<dim3(grid_div(kv_dim, 256), rows, 2), 256, 0, cs(stream)>>>(
            k, v, d_slots, row_map, at, kv_dim);
    } else if (kv_mode == kQsaSegQ8_0) {
        if ((kv_dim & 31) != 0) throw std::invalid_argument("q4_kv_store_seg(q8_0): kv_dim must be multiple of 32");
        const int nb = kv_dim >> 5;
        const size_t rs = q8_rs ? q8_rs : (size_t) kv_dim;
        q4_kv_store_seg_q8_kernel<<<dim3(grid_div(nb, 64), rows, 2), 64, 0, cs(stream)>>>(
            k, v, d_slots, row_map, at, kv_dim, nb, rs);
    } else if (kv_mode == kQsaSegQ4_0) {
        if ((kv_dim & 31) != 0) throw std::invalid_argument("q4_kv_store_seg(q4_0): kv_dim must be multiple of 32");
        const int nb = kv_dim >> 5;
        q4_kv_store_seg_q4_kernel<<<dim3(grid_div(nb, 64), rows, 2), 64, 0, cs(stream)>>>(
            k, v, d_slots, row_map, at, kv_dim, nb);
    } else if (kv_mode == kQsaSegNvfp4) {
        if ((head_dim & 15) != 0 || head_dim > 1024)
            throw std::invalid_argument("q4_kv_store_seg(nvfp4): head_dim must be multiple of 16 up to 1024");
        const int bdim = ((head_dim + 31) / 32) * 32;
        q4_kv_store_seg_nvfp4_kernel<<<dim3(rows, n_kv, 2), bdim, 0, cs(stream)>>>(
            k, v, d_slots, row_map, at, n_kv, head_dim);
    } else {
        throw std::invalid_argument("q4_kv_store_seg: unknown kv_mode");
    }
    launched("q4_kv_store_seg");
}

void q4_qsa_score_seg(const float* idx_q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                      const long long* at, float* score, int score_stride, int max_blocks,
                      int top_blocks, int idx_heads, int idx_dim, int idx_block, int rows, void* stream) {
    if (rows <= 0 || max_blocks <= 0) return;
    if (rows > kQsaSegMaxRows || !d_slots || !at)
        throw std::invalid_argument("q4_qsa_score_seg: invalid geometry or null pointers");
    const dim3 blocks(grid_div(max_blocks, 8), rows);
    q4_qsa_score_seg_kernel<<<blocks, 256, 0, cs(stream)>>>(
        idx_q, d_slots, row_map, at, score, score_stride, max_blocks, top_blocks, idx_heads, idx_dim, idx_block);
    launched("q4_qsa_score_seg");
}

void q4_qsa_topk_seg(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                     int top_blocks, int idx_block, const long long* at, int rows, void* stream) {
    if (rows <= 0) return;
    if (rows > kQsaSegMaxRows || !at)
        throw std::invalid_argument("q4_qsa_topk_seg: invalid rows or null at");
    q4_qsa_topk_seg_kernel<<<rows, 256, 0, cs(stream)>>>(
        score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, at);
    launched("q4_qsa_topk_seg");
}

void q4_gdn_decode_fused_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const Q4GdnSegs& segs, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                              const float* dt, const float* a, const float* o_norm,
                              float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int total_rows,
                              float eps, void* stream) {
    if (total_rows <= 0 || segs.n_segs <= 0) return;
    if (s_dim != 128 || segs.n_segs > Q4GdnSegs::kMax)
        throw std::invalid_argument("q4_gdn_decode_fused_seqs: requires s_dim == 128 and n_segs <= 32");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;

    launch_pdl(q4_gdn_conv_l2_gates_segs_kernel, dim3(conv_heads + 1, segs.n_segs), dim3(s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, segs, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
               s_dim, k_heads, v_heads, eps);
    launched("q4_gdn_conv_l2_gates_segs");

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    launch_pdl(q4_gdn_state_reg_segs_kernel<4>, dim3(blocks, segs.n_segs), dim3(threads), 0, cs(stream),
               qkv_tmp, alpha_tmp, beta_tmp, segs, out, s_dim, v_heads, k_heads);
    launched("q4_gdn_state_reg_segs");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3(total_rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) out_xq, s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3(total_rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) nullptr, s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant_seqs");
}

namespace {

__global__ void __launch_bounds__(128)
q4_gdn_conv_l2_gates_segs_ro_kernel(const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
                                    const float* __restrict__ conv_w, const Q4GdnSegs segs,
                                    float* __restrict__ ro_raw_qkv, float* __restrict__ qkv_out,
                                    float* __restrict__ alpha_out, float* __restrict__ beta_out,
                                    const float* __restrict__ dt, const float* __restrict__ a,
                                    int s_dim, int k_heads, int v_heads, float eps) {
    pdl_trigger();
    pdl_wait();
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = (int) blockIdx.x;
    const int sg = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    const int r0 = segs.first[sg];
    const int m = segs.rows[sg];

    if (b == conv_heads) {
        const int total = m * v_heads;
        for (int at = d; at < total; at += (int) blockDim.x) {
            const int lt = at / v_heads;
            const int h = at - lt * v_heads;
            const int t = r0 + lt;
            const float* ba = beta_alpha + (size_t) t * (size_t) (2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[(size_t) t * (size_t) v_heads + (size_t) h] =
                expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            beta_out[(size_t) t * (size_t) v_heads + (size_t) h] = q4_sigmoid(raw_b);
        }
        return;
    }

    __shared__ float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);
    const int c = b * s_dim + d;
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = 1.0f / sqrtf(float(s_dim));

    const float* wc = conv_w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const float* st = segs.past[sg] + (size_t) c * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int lt = 0; lt < m; ++lt) {
        const int t = r0 + lt;
        const float v = qkv_gate[(size_t) t * qg_stride + (size_t) c];
        ro_raw_qkv[(size_t) t * (size_t) conv_dim + (size_t) c] = v;
        const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1;
        s1 = s2;
        s2 = v;
        float y = sum * q4_sigmoid(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part);
            y = y / sqrtf(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[(size_t) t * (size_t) conv_dim + (size_t) c] = y;
    }
}

template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_segs_ro_kernel(const float* __restrict__ qkv, const float* __restrict__ decay,
                                const float* __restrict__ share, const Q4GdnSegs segs, float* __restrict__ out,
                                int dim, int n_head, int k_heads) {
    pdl_trigger();
    pdl_wait();
    const int sg = (int) blockIdx.y;
    const int r0 = segs.first[sg];
    const int m = segs.rows[sg];
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = (int) blockIdx.x / per_head, hk = h % k_heads;
    const int j = ((int) blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = (int) threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * (size_t) k_heads;
    const size_t d_inner = (size_t) dim * (size_t) n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * (size_t) dim + (size_t) j) * (size_t) dim;
    const float* col = segs.state[sg] + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + (size_t) row * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[(size_t) hk * (size_t) dim + lane + k * WARP];
            kk[k] = x[keys + (size_t) hk * (size_t) dim + lane + k * WARP];
        }
        v = x[2 * keys + (size_t) h * (size_t) dim + j];
        dc = decay[(size_t) row * (size_t) n_head + h];
        sh = share[(size_t) row * (size_t) n_head + h];
    };
    if (m > 0) fetch(r0, qa, ka, va, da, sa);
    for (int lt = 0; lt < m; ++lt) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (lt + 1 < m) fetch(r0 + lt + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const float nv = fmaf(da, c[k], ka[k] * delta);
            c[k] = nv;
            o = fmaf(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[(size_t) (r0 + lt) * d_inner + (size_t) h * (size_t) dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb;
        da = db;
        sa = sb;
    }
}

template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_commit_segs_all_layers_kernel(const Q4BatchGdnRoLayer* __restrict__ layers, const Q4BatchCommitSegs segs,
                                     int dim, int n_head, int k_heads, int state_blocks) {
    const int sg = (int) blockIdx.z;
    const int n_keep = segs.keep[sg];
    if (n_keep <= 0) return;
    const int r0 = segs.first[sg];
    const Q4BatchGdnRoLayer info = layers[blockIdx.y];
    float* const sbase = segs.state_base[sg];
    const int bx = (int) blockIdx.x;
    if (bx >= state_blocks) {
        const int conv_heads = 2 * k_heads + n_head;
        const int conv_dim = conv_heads * dim;
        const int cb = bx - state_blocks;
        if (cb >= conv_heads) return;
        const int c = cb * dim + (int) threadIdx.x;
        float* st = sbase + info.past_off + (size_t) c * 3;
        float s0 = st[0], s1 = st[1], s2 = st[2];
        for (int step = 0; step < n_keep; ++step) {
            const float v = info.raw_qkv[(size_t) (r0 + step) * (size_t) conv_dim + (size_t) c];
            s0 = s1;
            s1 = s2;
            s2 = v;
        }
        st[0] = s0;
        st[1] = s1;
        st[2] = s2;
        return;
    }
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = bx / per_head, hk = h % k_heads;
    const int j = (bx % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = (int) threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * (size_t) k_heads;
    const size_t d_inner = (size_t) dim * (size_t) n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * (size_t) dim + (size_t) j) * (size_t) dim;
    float* col = sbase + info.state_off + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    for (int step = 0; step < n_keep; ++step) {
        const int row = r0 + step;
        const float* x = info.qkv + (size_t) row * row_n;
        float ka[PER];
#pragma unroll
        for (int k = 0; k < PER; ++k) ka[k] = x[keys + (size_t) hk * (size_t) dim + lane + k * WARP];
        const float va = x[2 * keys + (size_t) h * (size_t) dim + j];
        const float da = info.alpha[(size_t) row * (size_t) n_head + h];
        const float sa = info.beta[(size_t) row * (size_t) n_head + h];
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
#pragma unroll
        for (int k = 0; k < PER; ++k) c[k] = fmaf(da, c[k], ka[k] * delta);
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * WARP] = c[k];
}

__global__ void __launch_bounds__(256)
q4_ple_conv_res_segs_ro_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                               const float* __restrict__ w_conv, const SeqStates seqs,
                               float* __restrict__ ro_in, float* __restrict__ hidden,
                               int channels, int conv_k, int dil) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int sg = (int) blockIdx.y;
    if (c >= channels || sg >= seqs.n) return;
    const int hlen = (conv_k - 1) * dil;
    float h[16];
    const float* hc_ptr = seqs.state[sg] + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];

    const float* wc = w_conv + (size_t) c * conv_k;
    const int r0 = seqs.first[sg];
    const int m = seqs.rows[sg];
    for (int lt = 0; lt < m; ++lt) {
        const size_t idx = (size_t) (r0 + lt) * (size_t) channels + (size_t) c;
        const float x_cur = conv_in[idx];
        ro_in[idx] = x_cur;
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) sum = fmaf(h[k * dil], wc[k], sum);
        sum = fmaf(x_cur, wc[conv_k - 1], sum);
        const float act = sum * q4_sigmoid(sum);
        hidden[idx] += gated[idx] + act;
        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
    }
}

__global__ void __launch_bounds__(256)
q4_ple_hist_commit_segs_kernel(const float* __restrict__ ro_in, size_t ple_hist_off, const Q4BatchCommitSegs segs,
                               int channels, int hlen) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int sg = (int) blockIdx.y;
    if (c >= channels || sg >= segs.n_segs) return;
    const int n_keep = segs.keep[sg];
    if (n_keep <= 0) return;
    const int r0 = segs.first[sg];
    float h[16];
    float* hc_ptr = segs.state_base[sg] + ple_hist_off + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    for (int step = 0; step < n_keep; ++step) {
        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = ro_in[(size_t) (r0 + step) * (size_t) channels + (size_t) c];
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

__global__ void __launch_bounds__(256)
q4_gather_batch_df2_taps_kernel(const float* __restrict__ step_taps, float* __restrict__ dst_taps,
                                Q4TapGatherMap map, int tap_floats) {
    const int dst_r = (int) blockIdx.x;
    if (dst_r >= map.n_rows) return;
    const int src_r = map.src_row[dst_r];
    const float* src = step_taps + (size_t) src_r * (size_t) tap_floats;
    float* dst = dst_taps + (size_t) dst_r * (size_t) tap_floats;
    for (int i = (int) threadIdx.x; i < tap_floats; i += (int) blockDim.x) dst[i] = src[i];
}

}  // namespace

void q4_gdn_decode_fused_seqs_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const Q4GdnSegs& segs, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha,
                                 float* ro_beta, const float* dt, const float* a, const float* o_norm,
                                 float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int total_rows,
                                 float eps, void* stream) {
    if (total_rows <= 0 || segs.n_segs <= 0) return;
    if (s_dim != 128 || segs.n_segs > Q4GdnSegs::kMax)
        throw std::invalid_argument("q4_gdn_decode_fused_seqs_ro: requires s_dim == 128 and n_segs <= 32");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;

    launch_pdl(q4_gdn_conv_l2_gates_segs_ro_kernel, dim3(conv_heads + 1, segs.n_segs), dim3(s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, segs, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a,
               s_dim, k_heads, v_heads, eps);
    launched("q4_gdn_conv_l2_gates_segs_ro");

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    launch_pdl(q4_gdn_state_reg_segs_ro_kernel<4>, dim3(blocks, segs.n_segs), dim3(threads), 0, cs(stream),
               ro_qkv, ro_alpha, ro_beta, segs, out, s_dim, v_heads, k_heads);
    launched("q4_gdn_state_reg_segs_ro");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3(total_rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) out_xq, s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3(total_rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) nullptr, s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant_seqs_ro");
}

void q4_gdn_commit_segs_all_layers(const Q4BatchGdnRoLayer* d_layers, int n_layers, const Q4BatchCommitSegs& segs,
                                   int s_dim, int v_heads, int k_heads, void* stream) {
    if (n_layers <= 0 || segs.n_segs <= 0) return;
    if (s_dim != 128 || segs.n_segs > Q4BatchCommitSegs::kMax)
        throw std::invalid_argument("q4_gdn_commit_segs_all_layers: requires s_dim == 128 and n_segs <= 32");
    const int columns = std::min(s_dim, 128 / WARP);
    const int state_blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int conv_heads = 2 * k_heads + v_heads;
    const int threads = columns * WARP;
    q4_gdn_commit_segs_all_layers_kernel<4><<<dim3((unsigned) (state_blocks + conv_heads), (unsigned) n_layers,
                                                   (unsigned) segs.n_segs),
                                              dim3((unsigned) threads), 0, cs(stream)>>>(
        d_layers, segs, s_dim, v_heads, k_heads, state_blocks);
    launched("q4_gdn_commit_segs_all_layers");
}

void q4_ple_conv_res_segs_ro(const float* conv_in, const float* gated, const float* w_conv, const SeqStates& seqs,
                             float* ro_in, float* hidden, int channels, int conv_k, int dil, void* stream) {
    if (seqs.n <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16)
        throw std::invalid_argument("q4_ple_conv_res_segs_ro: hist_len must be 1..16");
    q4_ple_conv_res_segs_ro_kernel<<<dim3(grid_div(channels, 256), (unsigned) seqs.n), 256, 0, cs(stream)>>>(
        conv_in, gated, w_conv, seqs, ro_in, hidden, channels, conv_k, dil);
    launched("q4_ple_conv_res_segs_ro");
}

void q4_ple_hist_commit_segs(const float* ro_in, size_t ple_hist_off, const Q4BatchCommitSegs& segs,
                             int channels, int conv_k, int dil, void* stream) {
    if (segs.n_segs <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16)
        throw std::invalid_argument("q4_ple_hist_commit_segs: hist_len must be 1..16");
    q4_ple_hist_commit_segs_kernel<<<dim3(grid_div(channels, 256), (unsigned) segs.n_segs), 256, 0, cs(stream)>>>(
        ro_in, ple_hist_off, segs, channels, hlen);
    launched("q4_ple_hist_commit_segs");
}

void q4_gather_batch_df2_taps(const float* step_taps, float* dst_taps, const Q4TapGatherMap& map,
                              int tap_floats, void* stream) {
    if (map.n_rows <= 0 || tap_floats <= 0) return;
    q4_gather_batch_df2_taps_kernel<<<(unsigned) map.n_rows, 256, 0, cs(stream)>>>(
        step_taps, dst_taps, map, tap_floats);
    launched("q4_gather_batch_df2_taps");
}

bool q4_seg_attend_generic(const float* q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                           const long long* at, const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                           float* out, int kv_mode, bool sparse, int dim, int n_head, int n_kv,
                           size_t q8_rs, int rows, float scale, void* stream,
                           const float* qg, void* q8_out) {
    if (rows <= 0 || rows > kQsaSegMaxRows || dim <= 0 || dim > 512 || (dim & 31) != 0 ||
        !q || !d_slots || (!sparse && !at) || (sparse && (!sel_ids || !sel_count)))
        return false;
    const dim3 grid(n_head, rows);
    auto go = [&](auto kv_tag) {
        constexpr int KM = decltype(kv_tag)::value;
        if (sparse) {
            q4_seg_attend_generic_kernel<KM, true><<<grid, 128, 0, cs(stream)>>>(
                q, d_slots, row_map, at, sel_ids, sel_cap, sel_count,
                out, qg, static_cast<QB*>(q8_out), dim, n_head, n_kv, q8_rs, scale);
        } else {
            q4_seg_attend_generic_kernel<KM, false><<<grid, 128, 0, cs(stream)>>>(
                q, d_slots, row_map, at, sel_ids, sel_cap, sel_count,
                out, qg, static_cast<QB*>(q8_out), dim, n_head, n_kv, q8_rs, scale);
        }
    };
    if (kv_mode == kQsaSegFp16) go(std::integral_constant<int, kQsaSegFp16>{});
    else if (kv_mode == kQsaSegQ8_0) go(std::integral_constant<int, kQsaSegQ8_0>{});
    else if (kv_mode == kQsaSegNvfp4) go(std::integral_constant<int, kQsaSegNvfp4>{});
    else if (kv_mode == kQsaSegQ4_0) go(std::integral_constant<int, kQsaSegQ4_0>{});
    else return false;
    launched("q4_seg_attend_generic");
    return true;
}

__global__ void bell_add_q4_defer_kernel(const ExpertBell* bell, uint32_t* __restrict__ seq, const float* hy_imm,
                                         float* __restrict__ fo, const float* hy_def0, const float* hy_def1,
                                         float* __restrict__ r, const float* __restrict__ prev_inj,
                                         int n_embd, int hc, int rows) {
    const uint32_t s_imm = seq[1];
    const uint32_t s_def = seq[2];
    if (threadIdx.x == 0) {
        if (s_def != 0) bell_wait_ge(&bell->ack_def, bell, s_def);
        if (s_imm != 0) bell_wait_ge(&bell->ack, bell, s_imm);
    }
    __syncthreads();
    if (s_def != 0 || s_imm != 0) {
        __threadfence_system();
        if (s_imm != 0) {
            const int total = rows * n_embd;
            for (int i = threadIdx.x; i < total; i += blockDim.x) fo[i] += *(volatile const float*) (hy_imm + i);
        }
        if (s_def != 0 && r != nullptr && prev_inj != nullptr) {
            const float* const hd = (s_def & 1u) ? hy_def1 : hy_def0;
            for (int t = 0; t < rows; ++t) {
                float gw[8];
                const int nh = hc <= 8 ? hc : 8;
                for (int c = 0; c < nh; ++c) {
                    gw[c] = 2.0f * q4_sigmoid(prev_inj[(size_t) t * hc + c] / float(hc));
                }
                const float* const bo = hd + (size_t) t * n_embd;
                float* const r_base = r + (size_t) t * hc * n_embd;
                for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
                    const float d = *(volatile const float*) (bo + i);
                    for (int c = 0; c < nh; ++c) {
                        r_base[(size_t) c * n_embd + i] = fmaf(d, gw[c], r_base[(size_t) c * n_embd + i]);
                    }
                    for (int c = nh; c < hc; ++c) {
                        const float g = 2.0f * q4_sigmoid(prev_inj[(size_t) t * hc + c] / float(hc));
                        r_base[(size_t) c * n_embd + i] = fmaf(d, g, r_base[(size_t) c * n_embd + i]);
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        seq[2] = seq[3];
        seq[3] = 0;
        seq[1] = 0;
    }
}

void bell_add_q4_defer(const ExpertBell* bell, uint32_t* seq, const float* hy_imm, float* fo,
                       const float* hy_def0, const float* hy_def1, float* r, const float* prev_inj,
                       int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    bell_add_q4_defer_kernel<<<1, 512, 0, cs(stream)>>>(bell, seq, hy_imm, fo, hy_def0, hy_def1, r, prev_inj,
                                                       n_embd, hc, rows);
    launched("bell_add_q4_defer");
}

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
namespace {
std::atomic<int> g_multi_seg_hip_override{-1};
}  // namespace

bool q4_multi_seg_attn_enabled() {
    const int ov = g_multi_seg_hip_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 0;
    static const bool env_on = [] {
        const char* s = std::getenv("STRATA_POLY_MULTI_SEG_ATTN");
        return !(s && s[0] == '0');
    }();
    return env_on;
}

void q4_multi_seg_attn_override(int mode) {
    g_multi_seg_hip_override.store(mode, std::memory_order_relaxed);
}

void q4_seg_attn_warmup(int) {}

bool q4_seg_attend(const float* q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                   const long long* at, const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float*, size_t,
                   int kv_mode, bool sparse, int, int dim, int n_head, int n_kv,
                   size_t q8_rs, int rows, float scale, void* stream,
                   const float* qg, void* q8_out) {
    return q4_seg_attend_generic(q, d_slots, row_map, at, sel_ids, sel_cap, sel_count,
                                 out, kv_mode, sparse, dim, n_head, n_kv, q8_rs, rows, scale, stream, qg, q8_out);
}

// ---- Target 3 & Target 4: HIP F16 Activation Fusions & BF16 HC Residual / Fused MoE Combine ----

namespace {

__device__ __forceinline__ float4 q4_hip_load_res4(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}

__device__ __forceinline__ float4 q4_hip_load_res4(const uint16_t* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(__uint_as_float(u.x << 16u),
                       __uint_as_float(u.x & 0xFFFF0000u),
                       __uint_as_float(u.y << 16u),
                       __uint_as_float(u.y & 0xFFFF0000u));
}

__device__ __forceinline__ uint2 q4_hip_pack_bf16_4(float4 v) {
    const uint32_t b0 = q4_bf16_rne(v.x);
    const uint32_t b1 = q4_bf16_rne(v.y);
    const uint32_t b2 = q4_bf16_rne(v.z);
    const uint32_t b3 = q4_bf16_rne(v.w);
    return make_uint2(b0 | (b1 << 16u), b2 | (b3 << 16u));
}

template <bool NT>
__device__ __forceinline__ void q4_hip_store_res4(float* p, float4 v) {
    if constexpr (NT) {
        typedef float q4_nt_f4 __attribute__((ext_vector_type(4)));
        __builtin_nontemporal_store(q4_nt_f4{v.x, v.y, v.z, v.w}, reinterpret_cast<q4_nt_f4*>(p));
    } else {
        *reinterpret_cast<float4*>(p) = v;
    }
}

template <bool NT>
__device__ __forceinline__ void q4_hip_store_res4(uint16_t* p, float4 v) {
    const uint2 u = q4_hip_pack_bf16_4(v);
    if constexpr (NT) {
        typedef uint32_t q4_nt_u2 __attribute__((ext_vector_type(2)));
        __builtin_nontemporal_store(q4_nt_u2{u.x, u.y}, reinterpret_cast<q4_nt_u2*>(p));
    } else {
        *reinterpret_cast<uint2*>(p) = u;
    }
}

__device__ __forceinline__ uint2 q4_hip_pack_f16_4(float4 a) {
    constexpr float kHMax = 65504.0f;
    const __half2 h0 = __floats2half2_rn(fminf(fmaxf(a.x, -kHMax), kHMax),
                                         fminf(fmaxf(a.y, -kHMax), kHMax));
    const __half2 h1 = __floats2half2_rn(fminf(fmaxf(a.z, -kHMax), kHMax),
                                         fminf(fmaxf(a.w, -kHMax), kHMax));
    uint2 u;
    memcpy(&u.x, &h0, 4);
    memcpy(&u.y, &h1, 4);
    return u;
}

__device__ __forceinline__ float q4_swiglu_clamp_elem(float g_in, float u_in, float limit) {
    const float g = fminf(g_in, limit);
    const float u = fminf(fmaxf(u_in, -limit), limit);
    return g / (1.0f + expf(-g)) * u;
}

__global__ void __launch_bounds__(256)
q4_swiglu_clamp_f16_vec4_kernel(const float4* __restrict__ gate4,
                                const float4* __restrict__ up4,
                                uint2* __restrict__ out4,
                                int n4, float limit) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n4) return;
    const float4 gv = gate4[i];
    const float4 uv = up4[i];
    const float4 y = make_float4(q4_swiglu_clamp_elem(gv.x, uv.x, limit),
                                 q4_swiglu_clamp_elem(gv.y, uv.y, limit),
                                 q4_swiglu_clamp_elem(gv.z, uv.z, limit),
                                 q4_swiglu_clamp_elem(gv.w, uv.w, limit));
    out4[i] = q4_hip_pack_f16_4(y);
}

__global__ void __launch_bounds__(256)
q4_swiglu_clamp_f16_scalar_kernel(const float* __restrict__ gate,
                                  const float* __restrict__ up,
                                  __half* __restrict__ out,
                                  int n, float limit) {
    constexpr float kHMax = 65504.0f;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float y = q4_swiglu_clamp_elem(gate[i], up[i], limit);
    out[i] = __float2half(fminf(fmaxf(y, -kHMax), kHMax));
}

__global__ void __launch_bounds__(256)
q4_mul_sigmoid_f16_vec4_kernel(const float4* __restrict__ att4,
                               const float4* __restrict__ qg4,
                               uint2* __restrict__ out4,
                               int hd4, int n_head, int rows) {
    const int t = blockIdx.y;
    const int d_tot = blockIdx.x * 256 + threadIdx.x;
    const int total4 = n_head * hd4;
    if (t >= rows || d_tot >= total4) return;
    const int h = d_tot / hd4;
    const int d4 = d_tot - h * hd4;
    const size_t a_idx = ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) hd4 + (size_t) d4;
    const size_t g_idx = ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) (2 * hd4) + (size_t) hd4 + (size_t) d4;
    const float4 av = att4[a_idx];
    const float4 gv = qg4[g_idx];
    const float4 y = make_float4(av.x * q4_sigmoid(gv.x),
                                 av.y * q4_sigmoid(gv.y),
                                 av.z * q4_sigmoid(gv.z),
                                 av.w * q4_sigmoid(gv.w));
    out4[a_idx] = q4_hip_pack_f16_4(y);
}

__global__ void __launch_bounds__(256)
q4_mul_sigmoid_f16_scalar_kernel(const float* __restrict__ att,
                                 const float* __restrict__ qg,
                                 __half* __restrict__ out,
                                 int head_dim, int n_head, int rows) {
    constexpr float kHMax = 65504.0f;
    const int t = blockIdx.y;
    const int d_tot = blockIdx.x * 256 + threadIdx.x;
    const int total = n_head * head_dim;
    if (t >= rows || d_tot >= total) return;
    const int h = d_tot / head_dim;
    const int d = d_tot - h * head_dim;
    const size_t a_idx = ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) head_dim + (size_t) d;
    const size_t g_idx = ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) (2 * head_dim) + (size_t) head_dim + (size_t) d;
    const float y = att[a_idx] * q4_sigmoid(qg[g_idx]);
    out[a_idx] = __float2half(fminf(fmaxf(y, -kHMax), kHMax));
}

// Deferred attention residual combine + per-stream RMSNorm -> FP16 gr_xn (n_embd == 2048, hc == 4).
// Does NOT write back the residual (left deferred for next HcCombineMoeF16), reads ao_ ONCE across all 4 streams,
// and packs 2 tokens per 512-thread workgroup so both halves share w_norm in L1.
template <typename ResIn, int kHalves = 2>
__global__ void __launch_bounds__(256 * kHalves)
q4_hip_hc_combine_f16_defer_kernel(const ResIn* __restrict__ res_in,
                                   int r16_stride,
                                   const float* __restrict__ block_out,
                                   const float* __restrict__ prev_inject,
                                   const float* __restrict__ w_norm,
                                   uint16_t* __restrict__ xn_f16,
                                   int gr_xn_stride,
                                   int rows,
                                   float eps) {
    __shared__ float sm_part[kHalves][4][8];
    const int tid = threadIdx.x;
    const int tx = tid & 255;
    const int half = tid >> 8;
    const int t = blockIdx.x * kHalves + half;
    const bool tok_live = (t < rows);

    float4 v0[4];
    float4 v1[4];
    float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (tok_live) {
        float gw[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            gw[c] = 2.0f * q4_sigmoid(prev_inject[(size_t) t * 4u + (size_t) c] * 0.25f);
        }
        const float4* bo4 = reinterpret_cast<const float4*>(block_out + (size_t) t * 2048u);
        const float4 b0 = bo4[tx];
        const float4 b1 = bo4[tx + 256];
        const size_t r_tok_stride = std::is_same_v<ResIn, uint16_t>
            ? ((r16_stride > 0) ? (size_t) r16_stride : 8192u)
            : 8192u;
        const ResIn* r_tok = res_in + (size_t) t * r_tok_stride;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const ResIn* r_c = r_tok + (size_t) c * 2048u;
            float4 a0 = q4_hip_load_res4(r_c + tx * 4);
            float4 a1 = q4_hip_load_res4(r_c + (tx + 256) * 4);
            a0.x = fmaf(b0.x, gw[c], a0.x); a0.y = fmaf(b0.y, gw[c], a0.y);
            a0.z = fmaf(b0.z, gw[c], a0.z); a0.w = fmaf(b0.w, gw[c], a0.w);
            a1.x = fmaf(b1.x, gw[c], a1.x); a1.y = fmaf(b1.y, gw[c], a1.y);
            a1.z = fmaf(b1.z, gw[c], a1.z); a1.w = fmaf(b1.w, gw[c], a1.w);
            v0[c] = a0;
            v1[c] = a1;
            ss[c] = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, ss[c]))));
            ss[c] = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, ss[c]))));
        }
    }

    const int lane = tx & 31;
    const int wave = tx >> 5;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float ws = warp_sum(ss[c]);
        if (lane == 0) sm_part[half][c][wave] = ws;
    }
    __syncthreads();

    if (tok_live) {
        const size_t xn_tok_stride = (gr_xn_stride > 0) ? (size_t) gr_xn_stride : 8192u;
        uint16_t* xn_tok = xn_f16 + (size_t) t * xn_tok_stride;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += sm_part[half][c][w];
            const float inv = rsqrtf(tot / 2048.0f + eps);
            const float4* wn4 = reinterpret_cast<const float4*>(w_norm + (size_t) c * 2048u);
            const float4 w0 = __ldg(wn4 + tx);
            const float4 w1 = __ldg(wn4 + tx + 256);
            const float4 x0 = make_float4(v0[c].x * inv * w0.x, v0[c].y * inv * w0.y,
                                          v0[c].z * inv * w0.z, v0[c].w * inv * w0.w);
            const float4 x1 = make_float4(v1[c].x * inv * w1.x, v1[c].y * inv * w1.y,
                                          v1[c].z * inv * w1.z, v1[c].w * inv * w1.w);
            uint2* xh4 = reinterpret_cast<uint2*>(xn_tok + (size_t) c * 2048u);
            xh4[tx] = q4_hip_pack_f16_4(x0);
            xh4[tx + 256] = q4_hip_pack_f16_4(x1);
        }
    }
}

// Fused MoE FP16 combine + gated shared expert + optional deferred prior (attention) residual + MoE residual update
// -> BF16 or FP32 residual + optional next-layer per-stream RMSNorm -> FP16 gr_xn (n_embd == 2048, hc == 4).
template <bool kNormalize, bool kPrior, typename ResIn, typename ResOut, int kHalves>
__global__ void __launch_bounds__(256 * kHalves)
q4_hip_hc_combine_moe_f16_kernel(const ResIn* __restrict__ res_in,
                                 int r16_in_stride,
                                 ResOut* __restrict__ res_out,
                                 int r16_out_stride,
                                 const float* __restrict__ prior_out,
                                 const float* __restrict__ prior_inject,
                                 const uint2* __restrict__ dx_f16,
                                 const float* __restrict__ weights,
                                 const float* __restrict__ sh_out,
                                 const float* __restrict__ sh_gate,
                                 const float* __restrict__ moe_inject,
                                 const float* __restrict__ w_norm,
                                 uint16_t* __restrict__ xn_f16,
                                 int gr_xn_stride,
                                 int n_used,
                                 int rows,
                                 float eps) {
    __shared__ float sm_part[kNormalize ? kHalves : 1][kNormalize ? 4 : 1][kNormalize ? 8 : 1];
    const int tid = threadIdx.x;
    const int tx = tid & 255;
    const int half = (kHalves > 1) ? (tid >> 8) : 0;
    const int t = blockIdx.x * kHalves + half;
    const bool tok_live = (t < rows);

    float4 v[kNormalize ? 4 : 1][kNormalize ? 2 : 1];
    float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (tok_live) {
        float mw[4];
        float pw[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            mw[c] = 2.0f * q4_sigmoid(moe_inject[(size_t) t * 4u + (size_t) c] * 0.25f);
            if constexpr (kPrior) {
                pw[c] = 2.0f * q4_sigmoid(prior_inject[(size_t) t * 4u + (size_t) c] * 0.25f);
            }
        }
        const float g_sh = q4_sigmoid(sh_gate[t]);
        const float* wt_row = weights + (size_t) t * (size_t) n_used;
        float wt8[8];
        if (n_used == 8) {
#pragma unroll
            for (int k = 0; k < 8; ++k) wt8[k] = wt_row[k];
        }

        const size_t r_in_stride = std::is_same_v<ResIn, uint16_t>
            ? ((r16_in_stride > 0) ? (size_t) r16_in_stride : 8192u)
            : 8192u;
        const size_t r_out_stride = std::is_same_v<ResOut, uint16_t>
            ? ((r16_out_stride > 0) ? (size_t) r16_out_stride : 8192u)
            : 8192u;
        const ResIn* r_src_tok = res_in + (size_t) t * r_in_stride;
        ResOut* r_dst_tok = res_out + (size_t) t * r_out_stride;
        const float4* prior4 = kPrior ? reinterpret_cast<const float4*>(prior_out + (size_t) t * 2048u) : nullptr;
        const float4* sh4 = reinterpret_cast<const float4*>(sh_out + (size_t) t * 2048u);
        const uint2* dx_tok = dx_f16 + (size_t) t * (size_t) n_used * 512u;

#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i4 = tx + j * 256;
            const int e = i4 * 4;

            // Pre-issue residual stream loads before the expert reduction to hide latency.
            float4 r_cur[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                r_cur[c] = q4_hip_load_res4(r_src_tok + (size_t) c * 2048u + (size_t) e);
            }
            float4 pr = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if constexpr (kPrior) {
                pr = prior4[i4];
            }
            const float4 sh = sh4[i4];

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            const uint2* dx_col = dx_tok + i4;
            if (n_used == 8) {
#pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    const int k0 = blk * 4;
                    uint2 dv[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        dv[q] = dx_col[(size_t) (k0 + q) * 512u];
                    }
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float wk = wt8[k0 + q];
                        const float2 f0 = __half22float2(__builtin_bit_cast(__half2, dv[q].x));
                        const float2 f1 = __half22float2(__builtin_bit_cast(__half2, dv[q].y));
                        a0 = fmaf(wk, f0.x, a0);
                        a1 = fmaf(wk, f0.y, a1);
                        a2 = fmaf(wk, f1.x, a2);
                        a3 = fmaf(wk, f1.y, a3);
                    }
                }
            } else {
                for (int k = 0; k < n_used; ++k) {
                    const float wk = wt_row[k];
                    const uint2 dv = dx_col[(size_t) k * 512u];
                    const float2 f0 = __half22float2(__builtin_bit_cast(__half2, dv.x));
                    const float2 f1 = __half22float2(__builtin_bit_cast(__half2, dv.y));
                    a0 = fmaf(wk, f0.x, a0);
                    a1 = fmaf(wk, f0.y, a1);
                    a2 = fmaf(wk, f1.x, a2);
                    a3 = fmaf(wk, f1.y, a3);
                }
            }
            const float4 moe = make_float4(sh.x * g_sh + a0, sh.y * g_sh + a1,
                                           sh.z * g_sh + a2, sh.w * g_sh + a3);

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float4 rv = r_cur[c];
                if constexpr (kPrior) {
                    rv.x = fmaf(pr.x, pw[c], rv.x);
                    rv.y = fmaf(pr.y, pw[c], rv.y);
                    rv.z = fmaf(pr.z, pw[c], rv.z);
                    rv.w = fmaf(pr.w, pw[c], rv.w);
                }
                rv.x = fmaf(moe.x, mw[c], rv.x);
                rv.y = fmaf(moe.y, mw[c], rv.y);
                rv.z = fmaf(moe.z, mw[c], rv.z);
                rv.w = fmaf(moe.w, mw[c], rv.w);
                q4_hip_store_res4<kNormalize>(r_dst_tok + (size_t) c * 2048u + (size_t) e, rv);
                if constexpr (kNormalize) {
                    v[c][j] = rv;
                    ss[c] = fmaf(rv.x, rv.x, fmaf(rv.y, rv.y, fmaf(rv.z, rv.z, fmaf(rv.w, rv.w, ss[c]))));
                }
            }
        }
    }

    if constexpr (!kNormalize) {
        return;
    }

    const int lane = tx & 31;
    const int wave = tx >> 5;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float ws = warp_sum(ss[c]);
        if (lane == 0) sm_part[half][c][wave] = ws;
    }
    __syncthreads();

    if (tok_live) {
        const size_t xn_tok_stride = (gr_xn_stride > 0) ? (size_t) gr_xn_stride : 8192u;
        uint16_t* xn_tok = xn_f16 + (size_t) t * xn_tok_stride;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += sm_part[half][c][w];
            const float inv = rsqrtf(tot / 2048.0f + eps);
            const float4* wn4 = reinterpret_cast<const float4*>(w_norm + (size_t) c * 2048u);
            const float4 w0 = __ldg(wn4 + tx);
            const float4 w1 = __ldg(wn4 + tx + 256);
            const float4 x0 = make_float4(v[c][0].x * inv * w0.x, v[c][0].y * inv * w0.y,
                                          v[c][0].z * inv * w0.z, v[c][0].w * inv * w0.w);
            const float4 x1 = make_float4(v[c][1].x * inv * w1.x, v[c][1].y * inv * w1.y,
                                          v[c][1].z * inv * w1.z, v[c][1].w * inv * w1.w);
            uint2* xh4 = reinterpret_cast<uint2*>(xn_tok + (size_t) c * 2048u);
            xh4[tx] = q4_hip_pack_f16_4(x0);
            xh4[tx + 256] = q4_hip_pack_f16_4(x1);
        }
    }
}

__global__ void __launch_bounds__(256)
q4_hip_expand_res16_kernel(const uint16_t* __restrict__ src16,
                           float* __restrict__ dst32,
                           int n_embd, int hc, int rows, int r16_stride) {
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    if (t >= rows) return;
    const size_t s_tok_stride = (r16_stride > 0) ? (size_t) r16_stride : (size_t) hc * (size_t) n_embd;
    const uint16_t* s_row = src16 + (size_t) t * s_tok_stride + (size_t) c * (size_t) n_embd;
    float* d_row = dst32 + ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const int n4 = n_embd >> 2;
    for (int i = threadIdx.x; i < n4; i += 256) {
        *reinterpret_cast<float4*>(d_row + i * 4) = q4_hip_load_res4(s_row + i * 4);
    }
}

}  // namespace

void q4_swiglu_clamp_f16(const float* gate, const float* up, void* out_f16, int n, float limit, void* stream) {
    if (n <= 0) return;
    const bool vec4 = ((n & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out_f16) & 7u) == 0u);
    if (vec4) {
        const int n4 = n >> 2;
        q4_swiglu_clamp_f16_vec4_kernel<<<grid_div((size_t) n4, 256), 256, 0, cs(stream)>>>(
            reinterpret_cast<const float4*>(gate), reinterpret_cast<const float4*>(up),
            reinterpret_cast<uint2*>(out_f16), n4, limit);
    } else {
        q4_swiglu_clamp_f16_scalar_kernel<<<grid_div((size_t) n, 256), 256, 0, cs(stream)>>>(
            gate, up, static_cast<__half*>(out_f16), n, limit);
    }
    launched("q4_swiglu_clamp_f16");
}

void q4_mul_sigmoid_f16(const float* att, const float* qg, void* out_f16,
                        int head_dim, int n_head, int rows, void* stream) {
    if (rows <= 0 || head_dim <= 0 || n_head <= 0) return;
    const bool vec4 = ((head_dim & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(att) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(qg) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out_f16) & 7u) == 0u);
    const size_t row_elems = (size_t) n_head * (size_t) head_dim;
    for (int t0 = 0; t0 < rows; t0 += 65535) {
        const int chunk = std::min(65535, rows - t0);
        const float* att_c = att + (size_t) t0 * row_elems;
        const float* qg_c = qg + (size_t) t0 * (2u * row_elems);
        uint16_t* out_c = static_cast<uint16_t*>(out_f16) + (size_t) t0 * row_elems;
        if (vec4) {
            const int hd4 = head_dim >> 2;
            const int total4 = n_head * hd4;
            q4_mul_sigmoid_f16_vec4_kernel<<<dim3(grid_div((size_t) total4, 256), (unsigned) chunk), 256, 0, cs(stream)>>>(
                reinterpret_cast<const float4*>(att_c), reinterpret_cast<const float4*>(qg_c),
                reinterpret_cast<uint2*>(out_c), hd4, n_head, chunk);
        } else {
            const int total = n_head * head_dim;
            q4_mul_sigmoid_f16_scalar_kernel<<<dim3(grid_div((size_t) total, 256), (unsigned) chunk), 256, 0, cs(stream)>>>(
                att_c, qg_c, reinterpret_cast<__half*>(out_c), head_dim, n_head, chunk);
        }
        launched("q4_mul_sigmoid_f16");
    }
}

void q4_hip_hc_combine_f16_defer(const void* res_in, bool res_in_bf16, int r16_stride,
                                 const float* block_out, const float* prev_inject,
                                 const float* w_norm, void* xn_f16, int gr_xn_stride,
                                 int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (n_embd != 2048 || hc != 4 || !res_in || !block_out || !prev_inject || !w_norm || !xn_f16)
        throw std::invalid_argument("q4_hip_hc_combine_f16_defer: requires n_embd==2048, hc==4 and non-null pointers");
    if ((res_in_bf16 ? ((reinterpret_cast<uintptr_t>(res_in) & 7u) != 0u)
                     : ((reinterpret_cast<uintptr_t>(res_in) & 15u) != 0u)) ||
        ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(w_norm) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(xn_f16) & 7u) != 0u)) {
        throw std::invalid_argument("q4_hip_hc_combine_f16_defer: misaligned pointer");
    }
    if (res_in_bf16 && r16_stride != 0 && (r16_stride < 8192 || (r16_stride & 7) != 0))
        throw std::invalid_argument("q4_hip_hc_combine_f16_defer: invalid r16_stride");
    if (gr_xn_stride != 0 && (gr_xn_stride < 8192 || (gr_xn_stride & 7) != 0))
        throw std::invalid_argument("q4_hip_hc_combine_f16_defer: invalid gr_xn_stride");
    constexpr int kHalves = 2;
    const dim3 grid((unsigned) ((rows + kHalves - 1) / kHalves));
    const dim3 block(256 * kHalves);
    if (res_in_bf16) {
        q4_hip_hc_combine_f16_defer_kernel<uint16_t, kHalves><<<grid, block, 0, cs(stream)>>>(
            static_cast<const uint16_t*>(res_in), r16_stride, block_out, prev_inject, w_norm,
            static_cast<uint16_t*>(xn_f16), gr_xn_stride, rows, eps);
    } else {
        q4_hip_hc_combine_f16_defer_kernel<float, kHalves><<<grid, block, 0, cs(stream)>>>(
            static_cast<const float*>(res_in), 0, block_out, prev_inject, w_norm,
            static_cast<uint16_t*>(xn_f16), gr_xn_stride, rows, eps);
    }
    launched("q4_hip_hc_combine_f16_defer");
}

void q4_hip_hc_combine_moe_f16(const void* res_in, bool res_in_bf16, int r16_in_stride,
                               void* res_out, bool res_out_bf16, int r16_out_stride,
                               const float* prior_out, const float* prior_inject,
                               const void* dx_f16, const float* weights,
                               const float* sh_out, const float* sh_gate,
                               const float* moe_inject,
                               const float* w_norm, void* xn_f16, int gr_xn_stride,
                               int n_embd, int n_used, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    const bool norm = (w_norm != nullptr && xn_f16 != nullptr);
    const bool prior = (prior_out != nullptr && prior_inject != nullptr);
    if (n_embd != 2048 || hc != 4 || n_used <= 0 || !res_in || !res_out || !dx_f16 || !weights ||
        !sh_out || !sh_gate || !moe_inject) {
        throw std::invalid_argument("q4_hip_hc_combine_moe_f16: invalid args");
    }
    if ((res_in_bf16 ? ((reinterpret_cast<uintptr_t>(res_in) & 7u) != 0u)
                     : ((reinterpret_cast<uintptr_t>(res_in) & 15u) != 0u)) ||
        (res_out_bf16 ? ((reinterpret_cast<uintptr_t>(res_out) & 7u) != 0u)
                      : ((reinterpret_cast<uintptr_t>(res_out) & 15u) != 0u)) ||
        (prior && ((reinterpret_cast<uintptr_t>(prior_out) & 15u) != 0u)) ||
        ((reinterpret_cast<uintptr_t>(dx_f16) & 7u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(sh_out) & 15u) != 0u) ||
        (norm && (((reinterpret_cast<uintptr_t>(w_norm) & 15u) != 0u) ||
                  ((reinterpret_cast<uintptr_t>(xn_f16) & 7u) != 0u)))) {
        throw std::invalid_argument("q4_hip_hc_combine_moe_f16: misaligned pointer");
    }
    if (res_in_bf16 && r16_in_stride != 0 && (r16_in_stride < 8192 || (r16_in_stride & 7) != 0))
        throw std::invalid_argument("q4_hip_hc_combine_moe_f16: invalid r16_in_stride");
    if (res_out_bf16 && r16_out_stride != 0 && (r16_out_stride < 8192 || (r16_out_stride & 7) != 0))
        throw std::invalid_argument("q4_hip_hc_combine_moe_f16: invalid r16_out_stride");
    if (norm && gr_xn_stride != 0 && (gr_xn_stride < 8192 || (gr_xn_stride & 7) != 0))
        throw std::invalid_argument("q4_hip_hc_combine_moe_f16: invalid gr_xn_stride");

    auto dispatch = [&]<bool kNorm, bool kPr, typename InT, typename OutT>() {
        constexpr int kH = kNorm ? 2 : 1;
        const dim3 grid((unsigned) ((rows + kH - 1) / kH));
        const dim3 block(256 * kH);
        q4_hip_hc_combine_moe_f16_kernel<kNorm, kPr, InT, OutT, kH><<<grid, block, 0, cs(stream)>>>(
            static_cast<const InT*>(res_in), r16_in_stride,
            static_cast<OutT*>(res_out), r16_out_stride,
            prior_out, prior_inject,
            reinterpret_cast<const uint2*>(dx_f16), weights,
            sh_out, sh_gate, moe_inject,
            w_norm, static_cast<uint16_t*>(xn_f16), gr_xn_stride,
            n_used, rows, eps);
    };
    auto dispatch_io = [&]<bool kNorm, bool kPr>() {
        if (res_in_bf16) {
            if (res_out_bf16) dispatch.template operator()<kNorm, kPr, uint16_t, uint16_t>();
            else dispatch.template operator()<kNorm, kPr, uint16_t, float>();
        } else {
            if (res_out_bf16) dispatch.template operator()<kNorm, kPr, float, uint16_t>();
            else dispatch.template operator()<kNorm, kPr, float, float>();
        }
    };
    if (norm) {
        if (prior) dispatch_io.template operator()<true, true>();
        else dispatch_io.template operator()<true, false>();
    } else {
        if (prior) dispatch_io.template operator()<false, true>();
        else dispatch_io.template operator()<false, false>();
    }
    launched("q4_hip_hc_combine_moe_f16");
}

void q4_hip_expand_res16(const uint16_t* src16, float* dst32,
                         int n_embd, int hc, int rows, int r16_stride, void* stream) {
    if (rows <= 0) return;
    if ((n_embd & 3) != 0 || !src16 || !dst32 ||
        ((reinterpret_cast<uintptr_t>(src16) & 7u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(dst32) & 15u) != 0u)) {
        throw std::invalid_argument("q4_hip_expand_res16: requires n_embd % 4 == 0 and aligned pointers");
    }
    if (r16_stride != 0 && (r16_stride < hc * n_embd || (r16_stride & 7) != 0))
        throw std::invalid_argument("q4_hip_expand_res16: invalid r16_stride");
    q4_hip_expand_res16_kernel<<<dim3(rows * hc), dim3(256), 0, cs(stream)>>>(
        src16, dst32, n_embd, hc, rows, r16_stride);
    launched("q4_hip_expand_res16");
}
#endif

}  // namespace strata::poly
