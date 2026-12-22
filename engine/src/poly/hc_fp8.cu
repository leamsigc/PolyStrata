// src/poly/hc_fp8.cu - Opt-in row-scaled FP8 E4M3 Hyper-Connection (HC) rows and Tensor Core kernels
// for Qwen4 (--hc-fp8 / STRATA_POLY_HC_FP8=1, default OFF).
//
// Builds cleanly on sm_75, sm_89 (Ada native m16n8k32 FP8 TC), sm_120a (Blackwell kind::mxf8f6f4 full-rate
// FP32-accumulate FP8 TC with unit UE8M0 scale 0x7F), and HIP (clean fallback / unsupported).
// All kernels fit in <= 24 KiB SMEM (< 32 KiB Blackwell limit) with zero register spill.
#define STRATA_Q81_FASTMATH_DIV 1
#include "hc_fp8.hpp"

#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
#include <cuda_fp8.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::poly::hc_fp8 {

// ---- Exact IEEE/OCP E4M3 host conversion --------------------------------------------------------------------------

uint8_t float_to_e4m3_rn(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign = (bits >> 24) & 0x80u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if ((abs_bits & 0x7F800000u) == 0x7F800000u) {
        // NaN -> 0x7F, Inf -> satfinite 0x7E (448.0)
        return static_cast<uint8_t>(sign | ((abs_bits & 0x007FFFFFu) ? 0x7Fu : 0x7Eu));
    }
    const float ax = std::fabs(x);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    const int exp_f32 = static_cast<int>((abs_bits >> 23) & 0xFFu) - 127;
    int exp_e4m3 = exp_f32 + 7;
    if (exp_e4m3 >= 1) {
        uint32_t mant = (abs_bits >> 20) & 7u;
        const uint32_t rem = abs_bits & 0xFFFFFu;
        if (rem > 0x80000u || (rem == 0x80000u && (mant & 1u) != 0u)) {
            ++mant;
            if (mant == 8u) {
                mant = 0u;
                ++exp_e4m3;
            }
        }
        if (exp_e4m3 > 15 || (exp_e4m3 == 15 && mant == 7u)) {
            return static_cast<uint8_t>(sign | 0x7Eu);
        }
        return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp_e4m3) << 3) | mant);
    }
    // Subnormal (step 2^-9 = 1/512) or underflow to zero
    const float scaled = ax * 512.0f;
    uint32_t n = static_cast<uint32_t>(std::floor(scaled));
    const float frac = scaled - static_cast<float>(n);
    if (frac > 0.5f || (frac == 0.5f && (n & 1u) != 0u)) ++n;
    if (n >= 8u) return static_cast<uint8_t>(sign | 0x08u);  // rounds up to min normal 2^-6
    return static_cast<uint8_t>(sign | n);
}

float e4m3_to_float(uint8_t b) noexcept {
    const float sgn = (b & 0x80u) ? -1.0f : 1.0f;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    if (exp == 0u) return sgn * (static_cast<float>(mant) * (1.0f / 512.0f));
    if (exp == 15u && mant == 7u) return std::nanf("");
    const float v = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    return sgn * v;
}

void quantize_rows_host(const float* src, int64_t n_rows, int64_t n_in, uint8_t* dst_codes, float* dst_scales) noexcept {
    for (int64_t r = 0; r < n_rows; ++r) {
        const float* row = src + r * n_in;
        uint8_t* out = dst_codes + r * n_in;
        float amax = 0.0f;
        for (int64_t c = 0; c < n_in; ++c) {
            const float a = std::fabs(row[c]);
            if (a > amax) amax = a;
        }
        if (!(amax > 0.0f) || !std::isfinite(amax)) {
            dst_scales[r] = 0.0f;
            std::memset(out, 0, static_cast<size_t>(n_in));
            continue;
        }
        const float scale = amax * (1.0f / 448.0f);
        const float inv = 448.0f / amax;
        dst_scales[r] = scale;
        for (int64_t c = 0; c < n_in; ++c) {
            out[c] = float_to_e4m3_rn(row[c] * inv);
        }
    }
}

namespace {

std::atomic<int> g_override{-1};

inline cudaStream_t cs(void* s) noexcept { return static_cast<cudaStream_t>(s); }

void check_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("hc_fp8 ") + what + ": " + cudaGetErrorString(e));
}

int active_sm_count() noexcept {
    int dev = 0, mp = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
    return mp;
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

struct QB {  // matches ggml block_q8_1 / native_quantize_q8_1 (36 B)
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "block_q8_1 size");

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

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

__device__ __forceinline__ void q8_put(QB* row_q, int elem_idx, float xi) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    row_q[elem_idx >> 5].qs[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) row_q[elem_idx >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

__device__ __forceinline__ uint32_t pack4_e4m3(float v0, float v1, float v2, float v3, float inv) {
    const uint16_t p0 =
        static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v0 * inv, v1 * inv), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 =
        static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v2 * inv, v3 * inv), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
}

__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

// 0-way bank-conflict swizzle for 64-byte rows (4 x 16-byte chunks): chunk ^ ((row >> 1) & 3)
__device__ __forceinline__ int sw64(int row, int chunk) {
    return (row << 6) + ((chunk ^ ((row >> 1) & 3)) << 4);
}

__device__ __forceinline__ float load_cg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void store_cg_f32(float* p, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(p), "f"(v));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void cp_async_cg_zfill(void* smem_dst, const void* gmem_src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_ca_zfill(void* smem_dst, const void* gmem_src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
#endif

// Native FP8 E4M3 m16n8k32 MMA:
//  - Blackwell sm_120a: kind::mxf8f6f4.block_scale with unit UE8M0 scale (0x7F = 1.0) -> full-rate FP32 accumulate.
//  - Ada sm_89 / Hopper sm_90: standard mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32.
__device__ __forceinline__ void mma_fp8_m16n8k32(float& c0, float& c1, float& c2, float& c3,
                                                 unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                 unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    constexpr unsigned kUnitScale = 0x7Fu;
    constexpr unsigned short kBid = 0;
    constexpr unsigned short kTid = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                 "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                 "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "r"(kUnitScale), "h"(kBid), "h"(kTid), "r"(kUnitScale), "h"(kBid), "h"(kTid));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) c0; (void) c1; (void) c2; (void) c3;
    (void) a0; (void) a1; (void) a2; (void) a3;
    (void) b0; (void) b1;
#endif
}

// ---- Kernel 1: Standalone FP32 -> E4M3 per-128-group activation encoder --------------------------------------------

__global__ void __launch_bounds__(256)
quantize_act_f32_kernel(const float* x, uint8_t* codes, float* scales, int rows, int cols, int k_stride, int ng) {
    // One warp per 128-element group (32 lanes x 4 floats).
    const int r = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y) * 8 + static_cast<int>(threadIdx.x >> 5);
    if (r >= rows || g >= ng) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int col = (g << 7) + (lane << 2);
    const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(cols);

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (col + 3 < cols) {
        const float4 f = *reinterpret_cast<const float4*>(xr + col);
        v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
    } else {
        if (col + 0 < cols) v0 = xr[col + 0];
        if (col + 1 < cols) v1 = xr[col + 1];
        if (col + 2 < cols) v2 = xr[col + 2];
        if (col + 3 < cols) v3 = xr[col + 3];
    }
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_max(amax);
    const float scale = amax * (1.0f / 448.0f);
    const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    *reinterpret_cast<uint32_t*>(codes + static_cast<size_t>(r) * static_cast<size_t>(k_stride) + col) =
        pack4_e4m3(v0, v1, v2, v3, inv);
    if (lane == 0) {
        scales[static_cast<size_t>(r) * static_cast<size_t>(ng) + static_cast<size_t>(g)] = scale;
    }
}

// ---- Kernel 2: Fused Qwen4 HC residual-write + per-stream RMSNorm + E4M3 encode -----------------------------------

template <bool WRITE_PREV>
__global__ void __launch_bounds__(256)
hc_fp8_norm_encode_kernel(float* r_io, const float* block_out, const float* prev_inject,
                          const float* __restrict__ w_norm,
                          float* xn, uint8_t* act_codes, float* act_scales,
                          int n_embd, int hc, int k_stride, int ng, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = static_cast<int>(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t row_off = (static_cast<size_t>(t) * static_cast<size_t>(hc) + static_cast<size_t>(c)) *
                           static_cast<size_t>(n_embd);
    const size_t w_off = static_cast<size_t>(c) * static_cast<size_t>(n_embd);
    float* r_row = r_io + row_off;
    float* xn_row = xn + row_off;
    const float* wn = w_norm + w_off;

    float gw = 0.0f;
    const float* bo = nullptr;
    if constexpr (WRITE_PREV) {
        gw = 2.0f * sigmoid_f(prev_inject[static_cast<size_t>(t) * static_cast<size_t>(hc) + static_cast<size_t>(c)] /
                              static_cast<float>(hc));
        bo = block_out + static_cast<size_t>(t) * static_cast<size_t>(n_embd);
    }

    // Fast vectorized path for n_embd == 2048 (and any multiple of 1024 <= 2048; covers all Qwen4 shapes):
    // 8 warps x 128 elements = 1024 elements per pass -> 2 passes for n_embd = 2048 (8 floats cached in regs).
    if ((n_embd & 127) == 0 && n_embd <= 2048) {
        const int g_per_stream = n_embd >> 7;
        float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 c1 = make_float4(0.f, 0.f, 0.f, 0.f);
        const int d0 = (warp << 7) + (lane << 2);
        const int d1 = ((warp + 8) << 7) + (lane << 2);
        float ss = 0.0f;
        if (warp < g_per_stream) {
            c0 = *reinterpret_cast<const float4*>(r_row + d0);
            if constexpr (WRITE_PREV) {
                const float4 b0 = *reinterpret_cast<const float4*>(bo + d0);
                c0.x = fmaf(b0.x, gw, c0.x);
                c0.y = fmaf(b0.y, gw, c0.y);
                c0.z = fmaf(b0.z, gw, c0.z);
                c0.w = fmaf(b0.w, gw, c0.w);
                *reinterpret_cast<float4*>(r_row + d0) = c0;
            }
            ss = fmaf(c0.x, c0.x, fmaf(c0.y, c0.y, fmaf(c0.z, c0.z, fmaf(c0.w, c0.w, ss))));
        }
        if (warp + 8 < g_per_stream) {
            c1 = *reinterpret_cast<const float4*>(r_row + d1);
            if constexpr (WRITE_PREV) {
                const float4 b1 = *reinterpret_cast<const float4*>(bo + d1);
                c1.x = fmaf(b1.x, gw, c1.x);
                c1.y = fmaf(b1.y, gw, c1.y);
                c1.z = fmaf(b1.z, gw, c1.z);
                c1.w = fmaf(b1.w, gw, c1.w);
                *reinterpret_cast<float4*>(r_row + d1) = c1;
            }
            ss = fmaf(c1.x, c1.x, fmaf(c1.y, c1.y, fmaf(c1.z, c1.z, fmaf(c1.w, c1.w, ss))));
        }
        ss = warp_sum(ss);
        if (lane == 0) part[warp] = ss;
        __syncthreads();
        float tot = (tid < 8) ? part[tid] : 0.0f;
        if (warp == 0) {
            tot = warp_sum(tot);
            if (lane == 0) part[0] = tot;
        }
        __syncthreads();
        const float inv = rsqrtf(part[0] / static_cast<float>(n_embd) + eps);

        const size_t code_row_off = static_cast<size_t>(t) * static_cast<size_t>(k_stride) +
                                    static_cast<size_t>(c) * static_cast<size_t>(n_embd);
        const size_t scale_row_off = static_cast<size_t>(t) * static_cast<size_t>(ng) +
                                     static_cast<size_t>(c) * static_cast<size_t>(g_per_stream);

        if (warp < g_per_stream) {
            const float4 w0 = *reinterpret_cast<const float4*>(wn + d0);
            c0.x *= inv * w0.x;
            c0.y *= inv * w0.y;
            c0.z *= inv * w0.z;
            c0.w *= inv * w0.w;
            *reinterpret_cast<float4*>(xn_row + d0) = c0;
            const float amax = warp_max(fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c0.z), fabsf(c0.w))));
            const float inv_s = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
            *reinterpret_cast<uint32_t*>(act_codes + code_row_off + d0) = pack4_e4m3(c0.x, c0.y, c0.z, c0.w, inv_s);
            if (lane == 0) act_scales[scale_row_off + static_cast<size_t>(warp)] = amax * (1.0f / 448.0f);
        }
        if (warp + 8 < g_per_stream) {
            const float4 w1 = *reinterpret_cast<const float4*>(wn + d1);
            c1.x *= inv * w1.x;
            c1.y *= inv * w1.y;
            c1.z *= inv * w1.z;
            c1.w *= inv * w1.w;
            *reinterpret_cast<float4*>(xn_row + d1) = c1;
            const float amax = warp_max(fmaxf(fmaxf(fabsf(c1.x), fabsf(c1.y)), fmaxf(fabsf(c1.z), fabsf(c1.w))));
            const float inv_s = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
            *reinterpret_cast<uint32_t*>(act_codes + code_row_off + d1) = pack4_e4m3(c1.x, c1.y, c1.z, c1.w, inv_s);
            if (lane == 0) act_scales[scale_row_off + static_cast<size_t>(warp + 8)] = amax * (1.0f / 448.0f);
        }
        return;
    }

    // General path for arbitrary n_embd (multiple of 32; supports non-128-aligned unit test shapes)
    float ss = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        float v = r_row[i];
        if constexpr (WRITE_PREV) {
            v = fmaf(bo[i], gw, v);
            r_row[i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) part[warp] = ss;
    __syncthreads();
    float tot = (tid < 8) ? part[tid] : 0.0f;
    if (warp == 0) {
        tot = warp_sum(tot);
        if (lane == 0) part[0] = tot;
    }
    __syncthreads();
    const float inv = rsqrtf(part[0] / static_cast<float>(n_embd) + eps);
    for (int i = tid; i < n_embd; i += 256) {
        xn_row[i] = r_row[i] * inv * __ldg(wn + i);
    }
    // If n_embd is a multiple of 128 (e.g. n_embd > 2048), encode directly in 128-element chunks.
    if ((n_embd & 127) == 0) {
        const int g_per_stream = n_embd >> 7;
        const size_t code_row_off = static_cast<size_t>(t) * static_cast<size_t>(k_stride) +
                                    static_cast<size_t>(c) * static_cast<size_t>(n_embd);
        const size_t scale_row_off = static_cast<size_t>(t) * static_cast<size_t>(ng) +
                                     static_cast<size_t>(c) * static_cast<size_t>(g_per_stream);
        for (int g = warp; g < g_per_stream; g += 8) {
            const int d = (g << 7) + (lane << 2);
            const float4 f = *reinterpret_cast<const float4*>(xn_row + d);
            const float amax = warp_max(fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
            const float inv_s = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
            *reinterpret_cast<uint32_t*>(act_codes + code_row_off + d) = pack4_e4m3(f.x, f.y, f.z, f.w, inv_s);
            if (lane == 0) act_scales[scale_row_off + static_cast<size_t>(g)] = amax * (1.0f / 448.0f);
        }
    }
}

// ---- Kernel 3: 64x128 FP8 TC GEMM (2 CTAs/SM, 24 KiB SMEM, Basalt e33b9c73) ---------------------------------------
// Computes Y[M=rows, N=n_out] = X_fp8[M, K] * W_fp8[N, K]^T
// Tile: BM=64, BN=128, BK=64, 2 double-buffered cp.async stages = 24 KiB SMEM, 256 threads (2x4 warps).

__global__ void __launch_bounds__(256, 2)
hc_fp8_gemm_64x128_kernel(const uint8_t* __restrict__ w_codes, const float* __restrict__ w_scales,
                          const uint8_t* __restrict__ x_codes, const float* __restrict__ x_scales,
                          float* __restrict__ y,
                          int M, int N, int K, int k_stride, int ng) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    constexpr int kBM = 64;
    constexpr int kBN = 128;
    constexpr int kBK = 64;
    constexpr int kAStage = kBM * kBK;  // 4096 B
    constexpr int kBStage = kBN * kBK;  // 8192 B

    __shared__ __align__(16) uint8_t smem_a[2 * kAStage];
    __shared__ __align__(16) uint8_t smem_b[2 * kBStage];

    const int m0 = static_cast<int>(blockIdx.y) * kBM;
    const int n0 = static_cast<int>(blockIdx.x) * kBN;
    if (m0 >= M || n0 >= N) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;  // 0..1 (32 M rows per warp)
    const int wn = warp & 3;   // 0..3 (32 N cols per warp)
    const int gid = lane >> 2;
    const int ltid = lane & 3;

    // 256 threads loading kBM x kBK = 64 x 64 = 256 x 16B (1 load/thread for A)
    // and kBN x kBK = 128 x 64 = 512 x 16B (2 loads/thread for B).
    const int a_row = tid >> 2;
    const int a_chk = tid & 3;
    const int a_sw = sw64(a_row, a_chk);
    const int gm_a = m0 + a_row;

    const int b_row0 = tid >> 2;
    const int b_row1 = b_row0 + 64;
    const int b_chk = tid & 3;
    const int b_sw0 = sw64(b_row0, b_chk);
    const int b_sw1 = sw64(b_row1, b_chk);
    const int gn_b0 = n0 + b_row0;
    const int gn_b1 = n0 + b_row1;

    auto issue_stage = [&](int stage, int k0) {
        uint8_t* sa = smem_a + stage * kAStage;
        uint8_t* sb = smem_b + stage * kBStage;
        const int kc = k0 + (a_chk << 4);
        const bool a_ok = (gm_a < M) && (kc < k_stride);
        cp_async_ca_zfill(sa + a_sw,
                          a_ok ? (x_codes + static_cast<size_t>(gm_a) * static_cast<size_t>(k_stride) + kc) : x_codes,
                          a_ok ? 16 : 0);

        const bool b0_ok = (gn_b0 < N) && (kc < K);
        cp_async_cg_zfill(sb + b_sw0,
                          b0_ok ? (w_codes + static_cast<size_t>(gn_b0) * static_cast<size_t>(K) + kc) : w_codes,
                          b0_ok ? 16 : 0);
        const bool b1_ok = (gn_b1 < N) && (kc < K);
        cp_async_cg_zfill(sb + b_sw1,
                          b1_ok ? (w_codes + static_cast<size_t>(gn_b1) * static_cast<size_t>(K) + kc) : w_codes,
                          b1_ok ? 16 : 0);
        cp_commit();
    };

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[mi][ni][r] = 0.0f;

    const int n_stages = ng * 2;  // each K-group of 128 = 2 stages of BK=64
    // Precompute ldmatrix per-lane offsets
    const int a_ld_r = lane & 15;
    const int a_ld_c_base = lane >> 4;
    const int b_ld_r = ((lane >> 4) << 3) | (lane & 7);
    const int b_ld_c_base = (lane >> 3) & 1;

    if (n_stages > 0) issue_stage(0, 0);

    for (int g = 0; g < ng; ++g) {
        float sub[2][4][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                for (int r = 0; r < 4; ++r) sub[mi][ni][r] = 0.0f;

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int st_idx = g * 2 + half;
            const int cur = st_idx & 1;
            const int nxt = cur ^ 1;
            if (st_idx + 1 < n_stages) {
                issue_stage(nxt, (st_idx + 1) * kBK);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();

            const uint8_t* sa = smem_a + cur * kAStage;
            const uint8_t* sb = smem_b + cur * kBStage;

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                unsigned a_frag[2][4];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int rr = wm * 32 + mi * 16 + a_ld_r;
                    const int ch = (ks << 1) | a_ld_c_base;
                    ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                smem_addr(sa + sw64(rr, ch)));
                }
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    const int br = wn * 32 + np * 16 + b_ld_r;
                    const int ch = (ks << 1) | b_ld_c_base;
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, smem_addr(sb + sw64(br, ch)));
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        mma_fp8_m16n8k32(sub[mi][np * 2 + 0][0], sub[mi][np * 2 + 0][1],
                                         sub[mi][np * 2 + 0][2], sub[mi][np * 2 + 0][3],
                                         a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                        mma_fp8_m16n8k32(sub[mi][np * 2 + 1][0], sub[mi][np * 2 + 1][1],
                                         sub[mi][np * 2 + 1][2], sub[mi][np * 2 + 1][3],
                                         a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b2, b3);
                    }
                }
            }
            __syncthreads();
        }

        // Fold per-128 activation scale into FP32 accumulator
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r_lo = m0 + wm * 32 + mi * 16 + gid;
            const int r_hi = r_lo + 8;
            const float s_lo =
                (r_lo < M) ? __ldg(x_scales + static_cast<size_t>(r_lo) * static_cast<size_t>(ng) + g) : 0.0f;
            const float s_hi =
                (r_hi < M) ? __ldg(x_scales + static_cast<size_t>(r_hi) * static_cast<size_t>(ng) + g) : 0.0f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                acc[mi][ni][0] = fmaf(sub[mi][ni][0], s_lo, acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(sub[mi][ni][1], s_lo, acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(sub[mi][ni][2], s_hi, acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(sub[mi][ni][3], s_hi, acc[mi][ni][3]);
            }
        }
    }

    // Epilogue: multiply by per-row weight scale and store Y[m, n]
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c0 = n0 + wn * 32 + ni * 8 + 2 * ltid;
        const int c1 = c0 + 1;
        const float ws0 = (c0 < N) ? __ldg(w_scales + c0) : 0.0f;
        const float ws1 = (c1 < N) ? __ldg(w_scales + c1) : 0.0f;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r_lo = m0 + wm * 32 + mi * 16 + gid;
            const int r_hi = r_lo + 8;
            if (r_lo < M) {
                float* yr = y + static_cast<size_t>(r_lo) * static_cast<size_t>(N);
                if (c0 < N) yr[c0] = acc[mi][ni][0] * ws0;
                if (c1 < N) yr[c1] = acc[mi][ni][1] * ws1;
            }
            if (r_hi < M) {
                float* yr = y + static_cast<size_t>(r_hi) * static_cast<size_t>(N);
                if (c0 < N) yr[c0] = acc[mi][ni][2] * ws0;
                if (c1 < N) yr[c1] = acc[mi][ni][3] * ws1;
            }
        }
    }
#else
    (void) w_codes; (void) w_scales; (void) x_codes; (void) x_scales;
    (void) y; (void) M; (void) N; (void) K; (void) k_stride; (void) ng;
#endif
}

// ---- Kernel 4: Narrow FP8 TC GEMM for small M (1..63) -------------------------------------------------------------
// Tile: BN=64 output rows, BM=16 tokens per CTA, BK=64, 2 stages = 10 KiB SMEM, 128 threads (4 warps along N).
// Swaps A=W [64, 64] and B=X [16, 64] so even M=1..16 runs full-speed m16n8k32 FP8 TC with high SM occupancy.

template <int N_TILES>
__global__ void __launch_bounds__(128, 4)
hc_fp8_gemm_small_kernel(const uint8_t* __restrict__ w_codes, const float* __restrict__ w_scales,
                         const uint8_t* __restrict__ x_codes, const float* __restrict__ x_scales,
                         float* __restrict__ y,
                         int M, int N, int K, int k_stride, int ng) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    static_assert(N_TILES == 1 || N_TILES == 2);
    constexpr int kBN = 64;
    constexpr int kBM = N_TILES * 8;
    constexpr int kBK = 64;
    constexpr int kWStage = kBN * kBK;  // 4096 B
    constexpr int kXStage = 16 * kBK;   // 1024 B

    __shared__ __align__(16) uint8_t smem_w[2 * kWStage];
    __shared__ __align__(16) uint8_t smem_x[2 * kXStage];

    const int n0 = static_cast<int>(blockIdx.x) * kBN;
    const int m0 = static_cast<int>(blockIdx.y) * kBM;
    if (n0 >= N || m0 >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3 -> 16 rows of W each
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int ltid = lane & 3;

    // 128 threads: W is 64x64 = 256 x 16B (2 loads/thread); X is kBM x 64 = (kBM*4) x 16B (<= 64 loads).
    const int w_r0 = tid >> 2;
    const int w_r1 = w_r0 + 32;
    const int w_chk = tid & 3;
    const int w_sw0 = sw64(w_r0, w_chk);
    const int w_sw1 = sw64(w_r1, w_chk);
    const int gn0 = n0 + w_r0;
    const int gn1 = n0 + w_r1;

    const int x_r = tid >> 2;
    const int x_chk = tid & 3;
    const int x_sw = sw64(x_r, x_chk);
    const int gm = m0 + x_r;

    auto issue_stage = [&](int stage, int k0) {
        uint8_t* sw = smem_w + stage * kWStage;
        uint8_t* sx = smem_x + stage * kXStage;
        const int kc = k0 + (w_chk << 4);
        const bool w0_ok = (gn0 < N) && (kc < K);
        cp_async_cg_zfill(sw + w_sw0,
                          w0_ok ? (w_codes + static_cast<size_t>(gn0) * static_cast<size_t>(K) + kc) : w_codes,
                          w0_ok ? 16 : 0);
        const bool w1_ok = (gn1 < N) && (kc < K);
        cp_async_cg_zfill(sw + w_sw1,
                          w1_ok ? (w_codes + static_cast<size_t>(gn1) * static_cast<size_t>(K) + kc) : w_codes,
                          w1_ok ? 16 : 0);
        if (x_r < kBM) {
            const bool x_ok = (gm < M) && (kc < k_stride);
            cp_async_ca_zfill(sx + x_sw,
                              x_ok ? (x_codes + static_cast<size_t>(gm) * static_cast<size_t>(k_stride) + kc) : x_codes,
                              x_ok ? 16 : 0);
        }
        cp_commit();
    };

    float acc[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[nt][r] = 0.0f;

    const int a_ld_r = warp * 16 + (lane & 15);
    const int a_ld_c = lane >> 4;
    const int b_ld_r = (N_TILES == 1) ? (lane & 7) : (((lane >> 4) << 3) | (lane & 7));
    const int b_ld_c = (lane >> 3) & 1;

    const int n_stages = ng * 2;
    if (n_stages > 0) issue_stage(0, 0);

    for (int g = 0; g < ng; ++g) {
        float sub[N_TILES][4];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
#pragma unroll
            for (int r = 0; r < 4; ++r) sub[nt][r] = 0.0f;

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int st_idx = g * 2 + half;
            const int cur = st_idx & 1;
            const int nxt = cur ^ 1;
            if (st_idx + 1 < n_stages) {
                issue_stage(nxt, (st_idx + 1) * kBK);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();

            const uint8_t* sw = smem_w + cur * kWStage;
            const uint8_t* sx = smem_x + cur * kXStage;

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                unsigned a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, smem_addr(sw + sw64(a_ld_r, (ks << 1) | a_ld_c)));
                if constexpr (N_TILES == 1) {
                    unsigned b0, b1;
                    ldmatrix_x2(b0, b1, smem_addr(sx + sw64(b_ld_r, (ks << 1) | b_ld_c)));
                    mma_fp8_m16n8k32(sub[0][0], sub[0][1], sub[0][2], sub[0][3], a0, a1, a2, a3, b0, b1);
                } else {
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, smem_addr(sx + sw64(b_ld_r, (ks << 1) | b_ld_c)));
                    mma_fp8_m16n8k32(sub[0][0], sub[0][1], sub[0][2], sub[0][3], a0, a1, a2, a3, b0, b1);
                    mma_fp8_m16n8k32(sub[1][0], sub[1][1], sub[1][2], sub[1][3], a0, a1, a2, a3, b2, b3);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int t0 = m0 + nt * 8 + 2 * ltid;
            const int t1 = t0 + 1;
            const float s0 =
                (t0 < M) ? __ldg(x_scales + static_cast<size_t>(t0) * static_cast<size_t>(ng) + g) : 0.0f;
            const float s1 =
                (t1 < M) ? __ldg(x_scales + static_cast<size_t>(t1) * static_cast<size_t>(ng) + g) : 0.0f;
            acc[nt][0] = fmaf(sub[nt][0], s0, acc[nt][0]);
            acc[nt][1] = fmaf(sub[nt][1], s1, acc[nt][1]);
            acc[nt][2] = fmaf(sub[nt][2], s0, acc[nt][2]);
            acc[nt][3] = fmaf(sub[nt][3], s1, acc[nt][3]);
        }
    }

    const int r_lo = n0 + warp * 16 + gid;
    const int r_hi = r_lo + 8;
    const float ws_lo = (r_lo < N) ? __ldg(w_scales + r_lo) : 0.0f;
    const float ws_hi = (r_hi < N) ? __ldg(w_scales + r_hi) : 0.0f;
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int t0 = m0 + nt * 8 + 2 * ltid;
        const int t1 = t0 + 1;
        if (t0 < M) {
            float* yr = y + static_cast<size_t>(t0) * static_cast<size_t>(N);
            if (r_lo < N) yr[r_lo] = acc[nt][0] * ws_lo;
            if (r_hi < N) yr[r_hi] = acc[nt][2] * ws_hi;
        }
        if (t1 < M) {
            float* yr = y + static_cast<size_t>(t1) * static_cast<size_t>(N);
            if (r_lo < N) yr[r_lo] = acc[nt][1] * ws_lo;
            if (r_hi < N) yr[r_hi] = acc[nt][3] * ws_hi;
        }
    }
#else
    (void) w_codes; (void) w_scales; (void) x_codes; (void) x_scales;
    (void) y; (void) M; (void) N; (void) K; (void) k_stride; (void) ng;
#endif
}

// ---- Kernel 5: PDL weight-preloading decode down(+inject) + SiLU + optional Q8_1 (Basalt e55557b8) ----------------
// Grid: x = ceil(n_out / 32), y = split_k (1..16). Block: 128 threads = 2 warps along N (16 rows each) x 2 warps along K.
// Preloads the first 2 stages (4 KiB of W_down) via cp.async BEFORE pdl_wait() so weights stream while norm_encode finishes!
// Deterministic split-K reduction in fixed split order 0..split_k-1; self-resetting counter (100% CUDA Graph safe).

template <bool HAS_INJECT, bool WRITE_Q8_LO, int N_TILES>
__global__ void __launch_bounds__(128, 4)
hc_fp8_down_decode_pdl_kernel(const uint8_t* __restrict__ w_codes, const float* __restrict__ w_scales,
                              const uint8_t* x_codes, const float* x_scales,
                              float* gr_lo, QB* out_lo_q8, float* out_inj,
                              float* part_buf, unsigned* cnt_buf,
                              int M, int n_in, int k_stride, int ng,
                              int hc_lr, int hc, int split_k) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    static_assert(N_TILES == 1 || N_TILES == 2);
    constexpr int kBN = 32;
    constexpr int kBM = N_TILES * 8;
    constexpr int kBK = 64;
    constexpr int kWStage = kBN * kBK;  // 2048 B
    constexpr int kXStage = 16 * kBK;   // 1024 B

    __shared__ __align__(16) uint8_t smem_w[2 * kWStage];  // 4096 B
    __shared__ __align__(16) uint8_t smem_x[2 * kXStage];  // 2048 B (reused as float red[16][32] at epilogue)
    __shared__ int s_last;

    const int n_out = HAS_INJECT ? (hc_lr + hc) : hc_lr;
    const int row_tile = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    const int n_tiles = static_cast<int>(gridDim.x);
    const int n0 = row_tile * kBN;
    if (n0 >= n_out) return;

    const int g_per = (ng + split_k - 1) / split_k;
    const int g_beg = split_id * g_per;
    const int g_end = min(ng, g_beg + g_per);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3
    const int wn = warp & 1;     // 0..1 (16 rows of W each -> 32 rows/CTA)
    const int wk = warp >> 1;    // 0..1 (each takes kstep = wk: 0..31 or 32..63)
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int ltid = lane & 3;

    // 128 threads load 32x64 = 128 x 16B (1 load/thread for W)
    const int w_r = tid >> 2;
    const int w_chk = tid & 3;
    const int w_sw = sw64(w_r, w_chk);
    const int gn = n0 + w_r;

    const int x_r = tid >> 2;
    const int x_chk = tid & 3;
    const int x_sw = sw64(x_r, x_chk);

    auto issue_w = [&](int stage, int k0) {
        uint8_t* sw = smem_w + stage * kWStage;
        const int kc = k0 + (w_chk << 4);
        const bool ok = (gn < n_out) && (kc < n_in);
        cp_async_cg_zfill(sw + w_sw,
                          ok ? (w_codes + static_cast<size_t>(gn) * static_cast<size_t>(n_in) + kc) : w_codes,
                          ok ? 16 : 0);
    };

    auto issue_x = [&](int stage, int k0) {
        if (x_r < kBM) {
            uint8_t* sx = smem_x + stage * kXStage;
            const int kc = k0 + (x_chk << 4);
            const bool ok = (x_r < M) && (kc < k_stride);
            cp_async_ca_zfill(sx + x_sw,
                              ok ? (x_codes + static_cast<size_t>(x_r) * static_cast<size_t>(k_stride) + kc) : x_codes,
                              ok ? 16 : 0);
        }
    };

    // PDL weight preload (Basalt e55557b8): stream first 2 stages (4 KiB of constant W_down) BEFORE pdl_wait()!
    if (g_beg < g_end) {
        issue_w(0, g_beg * kActGroup);
        issue_w(1, g_beg * kActGroup + kBK);
        cp_commit();
    }

    // Wait for hc_fp8_norm_encode to finish writing x_codes and x_scales.
    pdl_wait();

    float acc[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[nt][r] = 0.0f;

    const int a_ld_r = wn * 16 + (lane & 15);
    const int a_ld_c = lane >> 4;
    const int b_ld_r = (N_TILES == 1) ? (lane & 7) : (((lane >> 4) << 3) | (lane & 7));
    const int b_ld_c = (lane >> 3) & 1;

    if (g_beg < g_end) {
        // Queue X for the already-preloaded first two stages
        issue_x(0, g_beg * kActGroup);
        cp_commit();
        issue_x(1, g_beg * kActGroup + kBK);
        cp_commit();

        for (int g = g_beg; g < g_end; ++g) {
            float sub[N_TILES][4];
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
#pragma unroll
                for (int r = 0; r < 4; ++r) sub[nt][r] = 0.0f;

#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int cur = half;
                if (half == 0 || g + 1 < g_end) {
                    cp_wait<1>();
                } else {
                    cp_wait<0>();
                }
                __syncthreads();

                const uint8_t* sw = smem_w + cur * kWStage;
                const uint8_t* sx = smem_x + cur * kXStage;
                unsigned a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, smem_addr(sw + sw64(a_ld_r, (wk << 1) | a_ld_c)));
                if constexpr (N_TILES == 1) {
                    unsigned b0, b1;
                    ldmatrix_x2(b0, b1, smem_addr(sx + sw64(b_ld_r, (wk << 1) | b_ld_c)));
                    mma_fp8_m16n8k32(sub[0][0], sub[0][1], sub[0][2], sub[0][3], a0, a1, a2, a3, b0, b1);
                } else {
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, smem_addr(sx + sw64(b_ld_r, (wk << 1) | b_ld_c)));
                    mma_fp8_m16n8k32(sub[0][0], sub[0][1], sub[0][2], sub[0][3], a0, a1, a2, a3, b0, b1);
                    mma_fp8_m16n8k32(sub[1][0], sub[1][1], sub[1][2], sub[1][3], a0, a1, a2, a3, b2, b3);
                }
                __syncthreads();

                // Prefetch next group's corresponding half right after finishing this half
                if (g + 1 < g_end) {
                    const int k_next = (g + 1) * kActGroup + half * kBK;
                    issue_w(cur, k_next);
                    issue_x(cur, k_next);
                    cp_commit();
                }
            }

#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int t0 = nt * 8 + 2 * ltid;
                const int t1 = t0 + 1;
                const float s0 = (t0 < M) ? x_scales[static_cast<size_t>(t0) * static_cast<size_t>(ng) + g] : 0.0f;
                const float s1 = (t1 < M) ? x_scales[static_cast<size_t>(t1) * static_cast<size_t>(ng) + g] : 0.0f;
                acc[nt][0] = fmaf(sub[nt][0], s0, acc[nt][0]);
                acc[nt][1] = fmaf(sub[nt][1], s1, acc[nt][1]);
                acc[nt][2] = fmaf(sub[nt][2], s0, acc[nt][2]);
                acc[nt][3] = fmaf(sub[nt][3], s1, acc[nt][3]);
            }
        }
    }

    // Reduce wk=0 and wk=1 inside SMEM: reuse smem_w (4096 B = 2 * 16 * 32 floats!).
    float* red = reinterpret_cast<float*>(smem_w);
    const int r_lo = wn * 16 + gid;
    const int r_hi = r_lo + 8;
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int t0 = nt * 8 + 2 * ltid;
        const int t1 = t0 + 1;
        if (t0 < M) {
            red[(wk * 16 + t0) * 32 + r_lo] = acc[nt][0];
            red[(wk * 16 + t0) * 32 + r_hi] = acc[nt][2];
        }
        if (t1 < M) {
            red[(wk * 16 + t1) * 32 + r_lo] = acc[nt][1];
            red[(wk * 16 + t1) * 32 + r_hi] = acc[nt][3];
        }
    }
    __syncthreads();

    const float inv_hc = 1.0f / static_cast<float>(hc);
    if (split_k == 1) {
        const int row = n0 + lane;
        const float ws = (row < n_out) ? __ldg(w_scales + row) : 0.0f;
        for (int t = warp; t < M; t += 4) {
            const float val = (red[t * 32 + lane] + red[(16 + t) * 32 + lane]) * ws;
            if (row < hc_lr) {
                const float u = val * inv_hc;
                const float y = u * sigmoid_f(u);
                gr_lo[static_cast<size_t>(t) * static_cast<size_t>(hc_lr) + row] = y;
                if constexpr (WRITE_Q8_LO) {
                    q8_put(out_lo_q8 + static_cast<size_t>(t) * static_cast<size_t>(hc_lr >> 5), row, y);
                }
            } else if constexpr (HAS_INJECT) {
                if (row < n_out && out_inj != nullptr) {
                    out_inj[static_cast<size_t>(t) * static_cast<size_t>(hc) + (row - hc_lr)] = val;
                }
            }
        }
        pdl_trigger();
        return;
    }

    // Multi-split path: write CTA's partial sums to L2 (cg) at part_buf[split_id, row_tile, t, lane]
    for (int t = warp; t < M; t += 4) {
        const float val = red[t * 32 + lane] + red[(16 + t) * 32 + lane];
        const size_t idx = ((static_cast<size_t>(split_id) * static_cast<size_t>(n_tiles) +
                             static_cast<size_t>(row_tile)) * static_cast<size_t>(M) +
                            static_cast<size_t>(t)) * 32u + static_cast<size_t>(lane);
        store_cg_f32(part_buf + idx, val);
    }
    __threadfence();
    __syncthreads();

    if (tid == 0) {
        const unsigned prev = atomicAdd(cnt_buf + row_tile, 1u);
        s_last = (prev == static_cast<unsigned>(split_k - 1)) ? 1 : 0;
        if (s_last) atomicExch(cnt_buf + row_tile, 0u);  // self-reset for CUDA Graph replay
    }
    __syncthreads();
    if (!s_last) return;

    const int row = n0 + lane;
    const float ws = (row < n_out) ? __ldg(w_scales + row) : 0.0f;
    for (int t = warp; t < M; t += 4) {
        float sum = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            const size_t idx = ((static_cast<size_t>(s) * static_cast<size_t>(n_tiles) +
                                 static_cast<size_t>(row_tile)) * static_cast<size_t>(M) +
                                static_cast<size_t>(t)) * 32u + static_cast<size_t>(lane);
            sum += load_cg_f32(part_buf + idx);
        }
        const float val = sum * ws;
        if (row < hc_lr) {
            const float u = val * inv_hc;
            const float y = u * sigmoid_f(u);
            gr_lo[static_cast<size_t>(t) * static_cast<size_t>(hc_lr) + row] = y;
            if constexpr (WRITE_Q8_LO) {
                q8_put(out_lo_q8 + static_cast<size_t>(t) * static_cast<size_t>(hc_lr >> 5), row, y);
            }
        } else if constexpr (HAS_INJECT) {
            if (row < n_out && out_inj != nullptr) {
                out_inj[static_cast<size_t>(t) * static_cast<size_t>(hc) + (row - hc_lr)] = val;
            }
        }
    }
    pdl_trigger();
#else
    (void) w_codes; (void) w_scales; (void) x_codes; (void) x_scales;
    (void) gr_lo; (void) out_lo_q8; (void) out_inj; (void) part_buf; (void) cnt_buf;
    (void) M; (void) n_in; (void) k_stride; (void) ng; (void) hc_lr; (void) hc; (void) split_k;
#endif
}

// ---- Kernel 6: PDL weight-preloading decode up + sigmoid gate + stream mean (+ direct Q8_1) (Basalt e55557b8) -----
// Grid: x = n_embd / 32 (64 CTAs for n_embd=2048). Block: 128 threads = 4 warps (warp w handles stream c = w, w+4, ...).
// Preloads the first 2 stages (16 KiB = half of W_up for hc=4, hc_lr=256) BEFORE pdl_wait()!
// Quantizes gr_lo[0..M-1, k..k+127] on the fly in SMEM after pdl_wait() (zero extra kernel launch!).
// Emits out_mixed[M, n_embd] and optionally out_xq (exact block_q8_1, 1 block per CTA, zero atomics!).

template <bool QUANT_OUT, int N_TILES>
__global__ void __launch_bounds__(128, 3)
hc_fp8_up_gate_mean_pdl_kernel(const uint8_t* __restrict__ w_codes, const float* __restrict__ w_scales,
                               const float* gr_lo, const float* gr_xn,
                               float* out_mixed, QB* out_xq,
                               int M, int n_embd, int hc, int hc_lr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    static_assert(N_TILES == 1 || N_TILES == 2);
    constexpr int kFeat = 32;            // 32 features per CTA = 1 block_q8_1!
    constexpr int kBM = N_TILES * 8;     // 8 or 16 tokens
    constexpr int kBK = 64;
    constexpr int kWPerWarp = kFeat * kBK;         // 2048 B per warp per stage
    constexpr int kWStage = 4 * kWPerWarp;         // 8192 B per stage across 4 warps
    constexpr int kXGroup = 16 * kActGroup;        // 2048 B for 16 tokens x 128 E4M3 codes (2 halves of 64)

    __shared__ __align__(16) uint8_t smem_w[2 * kWStage];  // 16384 B
    __shared__ __align__(16) uint8_t smem_x[kXGroup];      // 2048 B (laid out as [2 halves][16 rows][64 B] swizzled!)
    __shared__ float smem_xs[16];                          // 64 B: per-token E4M3 scale for current 128-group
    __shared__ float smem_mix[16 * 32];                    // 2048 B: stream sum accumulator [t][d_local]

    const int d0 = static_cast<int>(blockIdx.x) * kFeat;
    if (d0 >= n_embd) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int ltid = lane & 3;
    const int ng = (hc_lr + kActGroup - 1) / kActGroup;

    // Zero stream accumulator smem_mix[0..M-1, 0..31]
    for (int i = tid; i < M * 32; i += 128) smem_mix[i] = 0.0f;

    // Per-warp W loader: 32 threads load 32 rows x 64 B = 128 x 16B (4 loads/lane).
    const int lw_r0 = lane >> 2;  // 0..7
    const int lw_chk = lane & 3;  // 0..3
    auto issue_w_stream = [&](int stage, int c, int k0) {
        uint8_t* sw = smem_w + stage * kWStage + warp * kWPerWarp;
        const int kc = k0 + (lw_chk << 4);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int lr = lw_r0 + s * 8;
            const int gd = d0 + lr;
            const bool ok = (c < hc) && (gd < n_embd) && (kc < hc_lr);
            const size_t w_row = static_cast<size_t>(c) * static_cast<size_t>(n_embd) + static_cast<size_t>(gd);
            cp_async_cg_zfill(sw + sw64(lr, lw_chk),
                              ok ? (w_codes + w_row * static_cast<size_t>(hc_lr) + kc) : w_codes,
                              ok ? 16 : 0);
        }
    };

    // PDL weight preload (Basalt e55557b8): preload first group (16 KiB of W_up) for c0 = warp BEFORE pdl_wait()!
    if (ng > 0) {
        issue_w_stream(0, warp, 0);
        issue_w_stream(1, warp, kBK);
        cp_commit();
    }

    // Wait for hc_fp8_down_decode_pdl_kernel to finish writing gr_lo!
    pdl_wait();
    __syncthreads();

    const int a_ld_r0 = (lane & 15);
    const int a_ld_r1 = 16 + (lane & 15);
    const int a_ld_c = lane >> 4;
    const int b_ld_r = (N_TILES == 1) ? (lane & 7) : (((lane >> 4) << 3) | (lane & 7));
    const int b_ld_c = (lane >> 3) & 1;

    // Process stream batches of 4 (for Qwen4 hc == 4, this runs exactly 1 iteration!)
    for (int c_base = 0; c_base < hc; c_base += 4) {
        const int c = c_base + warp;
        if (c_base > 0 && ng > 0) {
            issue_w_stream(0, c, 0);
            issue_w_stream(1, c, kBK);
            cp_commit();
        }

        float acc[2][N_TILES][4];  // 2 x 16-row tiles = 32 features
#pragma unroll
        for (int ft = 0; ft < 2; ++ft)
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
#pragma unroll
                for (int r = 0; r < 4; ++r) acc[ft][nt][r] = 0.0f;

        for (int g = 0; g < ng; ++g) {
            const int k_base = g * kActGroup;
            // Quantize gr_lo[0..M-1, k_base..k_base+127] directly into swizzled smem_x (both 64B halves) + smem_xs!
            // 4 warps split tokens t = warp, warp + 4, ...; 32 lanes each quantize 4 consecutive elements!
            for (int t = warp; t < kBM; t += 4) {
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                const int col = k_base + (lane << 2);
                if (t < M) {
                    const float* lr = gr_lo + static_cast<size_t>(t) * static_cast<size_t>(hc_lr);
                    if (col + 3 < hc_lr) {
                        const float4 f = *reinterpret_cast<const float4*>(lr + col);
                        v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
                    } else {
                        if (col + 0 < hc_lr) v0 = lr[col + 0];
                        if (col + 1 < hc_lr) v1 = lr[col + 1];
                        if (col + 2 < hc_lr) v2 = lr[col + 2];
                        if (col + 3 < hc_lr) v3 = lr[col + 3];
                    }
                }
                const float amax = warp_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                const float inv_s = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
                const uint32_t packed = pack4_e4m3(v0, v1, v2, v3, inv_s);
                const int half = lane >> 4;            // 0 (k 0..63) or 1 (k 64..127)
                const int in_half = (lane & 15) << 2;  // byte 0..60 within 64-byte row
                const int chk = in_half >> 4;          // 0..3
                const int sub_off = in_half & 15;      // 0, 4, 8, 12
                *reinterpret_cast<uint32_t*>(smem_x + half * (16 * kBK) + sw64(t, chk) + sub_off) = packed;
                if (lane == 0) smem_xs[t] = (t < M) ? (amax * (1.0f / 448.0f)) : 0.0f;
            }

            cp_wait<0>();
            __syncthreads();

            float sub[2][N_TILES][4];
#pragma unroll
            for (int ft = 0; ft < 2; ++ft)
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
#pragma unroll
                    for (int r = 0; r < 4; ++r) sub[ft][nt][r] = 0.0f;

            if (c < hc) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* sw = smem_w + half * kWStage + warp * kWPerWarp;
                    const uint8_t* sx = smem_x + half * (16 * kBK);
#pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        unsigned a00, a01, a02, a03;
                        unsigned a10, a11, a12, a13;
                        ldmatrix_x4(a00, a01, a02, a03, smem_addr(sw + sw64(a_ld_r0, (ks << 1) | a_ld_c)));
                        ldmatrix_x4(a10, a11, a12, a13, smem_addr(sw + sw64(a_ld_r1, (ks << 1) | a_ld_c)));
                        if constexpr (N_TILES == 1) {
                            unsigned b0, b1;
                            ldmatrix_x2(b0, b1, smem_addr(sx + sw64(b_ld_r, (ks << 1) | b_ld_c)));
                            mma_fp8_m16n8k32(sub[0][0][0], sub[0][0][1], sub[0][0][2], sub[0][0][3],
                                             a00, a01, a02, a03, b0, b1);
                            mma_fp8_m16n8k32(sub[1][0][0], sub[1][0][1], sub[1][0][2], sub[1][0][3],
                                             a10, a11, a12, a13, b0, b1);
                        } else {
                            unsigned b0, b1, b2, b3;
                            ldmatrix_x4(b0, b1, b2, b3, smem_addr(sx + sw64(b_ld_r, (ks << 1) | b_ld_c)));
                            mma_fp8_m16n8k32(sub[0][0][0], sub[0][0][1], sub[0][0][2], sub[0][0][3],
                                             a00, a01, a02, a03, b0, b1);
                            mma_fp8_m16n8k32(sub[0][1][0], sub[0][1][1], sub[0][1][2], sub[0][1][3],
                                             a00, a01, a02, a03, b2, b3);
                            mma_fp8_m16n8k32(sub[1][0][0], sub[1][0][1], sub[1][0][2], sub[1][0][3],
                                             a10, a11, a12, a13, b0, b1);
                            mma_fp8_m16n8k32(sub[1][1][0], sub[1][1][1], sub[1][1][2], sub[1][1][3],
                                             a10, a11, a12, a13, b2, b3);
                        }
                    }
                }

#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int t0 = nt * 8 + 2 * ltid;
                    const int t1 = t0 + 1;
                    const float s0 = smem_xs[t0];
                    const float s1 = smem_xs[t1];
#pragma unroll
                    for (int ft = 0; ft < 2; ++ft) {
                        acc[ft][nt][0] = fmaf(sub[ft][nt][0], s0, acc[ft][nt][0]);
                        acc[ft][nt][1] = fmaf(sub[ft][nt][1], s1, acc[ft][nt][1]);
                        acc[ft][nt][2] = fmaf(sub[ft][nt][2], s0, acc[ft][nt][2]);
                        acc[ft][nt][3] = fmaf(sub[ft][nt][3], s1, acc[ft][nt][3]);
                    }
                }
            }

            __syncthreads();
            if (g + 1 < ng) {
                issue_w_stream(0, c, (g + 1) * kActGroup);
                issue_w_stream(1, c, (g + 1) * kActGroup + kBK);
                cp_commit();
            }
        }

        // Accumulate xn[t, c, d] * sigmoid(gate[t, c, d]) into smem_mix[t, d_local] across warps (streams)
        // Use smem_w (already finished) as per-warp staging [4][16][32] so stream addition order is 100% deterministic!
        float* stg = reinterpret_cast<float*>(smem_w);
        if (c < hc) {
#pragma unroll
            for (int ft = 0; ft < 2; ++ft) {
                const int dl0 = ft * 16 + gid;
                const int dl1 = dl0 + 8;
                const int gd0 = d0 + dl0;
                const int gd1 = d0 + dl1;
                const size_t w_base = static_cast<size_t>(c) * static_cast<size_t>(n_embd);
                const float ws0 = (gd0 < n_embd) ? __ldg(w_scales + w_base + gd0) : 0.0f;
                const float ws1 = (gd1 < n_embd) ? __ldg(w_scales + w_base + gd1) : 0.0f;
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int t0 = nt * 8 + 2 * ltid;
                    const int t1 = t0 + 1;
                    if (t0 < M) {
                        const size_t x_off = (static_cast<size_t>(t0) * static_cast<size_t>(hc) +
                                              static_cast<size_t>(c)) * static_cast<size_t>(n_embd);
                        if (gd0 < n_embd) {
                            stg[(warp * 16 + t0) * 32 + dl0] = gr_xn[x_off + gd0] * sigmoid_f(acc[ft][nt][0] * ws0);
                        }
                        if (gd1 < n_embd) {
                            stg[(warp * 16 + t0) * 32 + dl1] = gr_xn[x_off + gd1] * sigmoid_f(acc[ft][nt][2] * ws1);
                        }
                    }
                    if (t1 < M) {
                        const size_t x_off = (static_cast<size_t>(t1) * static_cast<size_t>(hc) +
                                              static_cast<size_t>(c)) * static_cast<size_t>(n_embd);
                        if (gd0 < n_embd) {
                            stg[(warp * 16 + t1) * 32 + dl0] = gr_xn[x_off + gd0] * sigmoid_f(acc[ft][nt][1] * ws0);
                        }
                        if (gd1 < n_embd) {
                            stg[(warp * 16 + t1) * 32 + dl1] = gr_xn[x_off + gd1] * sigmoid_f(acc[ft][nt][3] * ws1);
                        }
                    }
                }
            }
        }
        __syncthreads();
        const int active_w = min(4, hc - c_base);
        for (int t = warp; t < M; t += 4) {
            float s = smem_mix[t * 32 + lane];
            for (int w = 0; w < active_w; ++w) s += stg[(w * 16 + t) * 32 + lane];
            smem_mix[t * 32 + lane] = s;
        }
        __syncthreads();
    }

    // Finalize mean (1 / hc), store out_mixed[t, d0 + lane], and optionally emit exact block_q8_1!
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int gd = d0 + lane;
    for (int t = warp; t < M; t += 4) {
        const float y = smem_mix[t * 32 + lane] * inv_hc;
        if (gd < n_embd) {
            out_mixed[static_cast<size_t>(t) * static_cast<size_t>(n_embd) + gd] = y;
        }
        if constexpr (QUANT_OUT) {
            q8_put(out_xq + static_cast<size_t>(t) * static_cast<size_t>(n_embd >> 5), gd, y);
        }
    }
    pdl_trigger();
#else
    (void) w_codes; (void) w_scales; (void) gr_lo; (void) gr_xn;
    (void) out_mixed; (void) out_xq; (void) M; (void) n_embd; (void) hc; (void) hc_lr;
#endif
}

#endif  // !HIP

}  // namespace

// ---- Public API ----------------------------------------------------------------------------------------------------

bool device_supported() noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    return false;
#else
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
        return false;
    return major > 8 || (major == 8 && minor >= 9);
#endif
}

bool env_enabled() noexcept {
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* v = std::getenv("STRATA_POLY_HC_FP8");
    return v != nullptr && (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y');
}

void set_override(int mode) noexcept { g_override.store(mode, std::memory_order_relaxed); }

void warm() noexcept {
    // All hc_fp8 kernels use <= 24 KiB static SMEM (< 32 KiB Blackwell limit); nothing exceeds default SMEM.
    // Query attributes once outside graph capture to ensure driver lazy module loading completes before capture.
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (!device_supported()) return;
    cudaFuncAttributes attr{};
    (void) cudaFuncGetAttributes(&attr, hc_fp8_gemm_64x128_kernel);
    (void) cudaFuncGetAttributes(&attr, hc_fp8_gemm_small_kernel<1>);
    (void) cudaFuncGetAttributes(&attr, hc_fp8_gemm_small_kernel<2>);
    (void) cudaFuncGetAttributes(&attr, hc_fp8_norm_encode_kernel<false>);
    (void) cudaFuncGetAttributes(&attr, hc_fp8_norm_encode_kernel<true>);
    (void) cudaFuncGetAttributes(&attr, hc_fp8_down_decode_pdl_kernel<true, false, 1>);
    (void) cudaFuncGetAttributes(&attr, hc_fp8_down_decode_pdl_kernel<true, true, 1>);
    (void) cudaFuncGetAttributes(&attr, hc_fp8_down_decode_pdl_kernel<false, false, 1>);
    (void) cudaFuncGetAttributes(&attr, hc_fp8_up_gate_mean_pdl_kernel<false, 1>);
    (void) cudaFuncGetAttributes(&attr, hc_fp8_up_gate_mean_pdl_kernel<true, 1>);
    (void) cudaGetLastError();
#endif
}

void quantize_act_f32(const float* x, void* act_buf, int rows, int cols, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    (void) x; (void) act_buf; (void) rows; (void) cols; (void) stream;
    throw std::runtime_error("hc_fp8 is only supported on CUDA SM89+ GPUs");
#else
    if (rows <= 0 || cols <= 0) return;
    const int k_stride = static_cast<int>(act_row_stride(cols));
    const int ng = act_num_groups(cols);
    uint8_t* codes = static_cast<uint8_t*>(act_buf);
    float* scales = act_scales_mut(act_buf, rows, cols);
    const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>((ng + 7) / 8));
    quantize_act_f32_kernel<<<grid, 256, 0, cs(stream)>>>(x, codes, scales, rows, cols, k_stride, ng);
    check_launch("quantize_act_f32");
#endif
}

void gemm_encoded(const void* w_fp8, const void* act_buf, float* y, int n_in, int n_out, int rows, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    (void) w_fp8; (void) act_buf; (void) y; (void) n_in; (void) n_out; (void) rows; (void) stream;
    throw std::runtime_error("hc_fp8 is only supported on CUDA SM89+ GPUs");
#else
    if (rows <= 0 || n_out <= 0 || n_in <= 0) return;
    const uint8_t* w_codes = static_cast<const uint8_t*>(w_fp8);
    const float* w_scales = weight_scales(w_fp8, n_out, n_in);
    const uint8_t* x_codes = static_cast<const uint8_t*>(act_buf);
    const float* x_scales = act_scales(act_buf, rows, n_in);
    const int k_stride = static_cast<int>(act_row_stride(n_in));
    const int ng = act_num_groups(n_in);

    if (rows <= 8) {
        const dim3 grid(static_cast<unsigned>((n_out + 63) / 64), 1u);
        hc_fp8_gemm_small_kernel<1><<<grid, 128, 0, cs(stream)>>>(
            w_codes, w_scales, x_codes, x_scales, y, rows, n_out, n_in, k_stride, ng);
    } else if (rows <= 32) {
        const dim3 grid(static_cast<unsigned>((n_out + 63) / 64), static_cast<unsigned>((rows + 15) / 16));
        hc_fp8_gemm_small_kernel<2><<<grid, 128, 0, cs(stream)>>>(
            w_codes, w_scales, x_codes, x_scales, y, rows, n_out, n_in, k_stride, ng);
    } else {
        const dim3 grid(static_cast<unsigned>((n_out + 127) / 128), static_cast<unsigned>((rows + 63) / 64));
        hc_fp8_gemm_64x128_kernel<<<grid, 256, 0, cs(stream)>>>(
            w_codes, w_scales, x_codes, x_scales, y, rows, n_out, n_in, k_stride, ng);
    }
    check_launch("gemm_encoded");
#endif
}

void gemm(const void* w_fp8, const float* x, void* act_buf, float* y, int n_in, int n_out, int rows, void* stream) {
    quantize_act_f32(x, act_buf, rows, n_in, stream);
    gemm_encoded(w_fp8, act_buf, y, n_in, n_out, rows, stream);
}

void norm_encode(float* r_io, const float* block_out, const float* prev_inject, const float* w_norm,
                 float* xn, void* act_buf, int n_embd, int hc, int rows, float eps, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    (void) r_io; (void) block_out; (void) prev_inject; (void) w_norm; (void) xn;
    (void) act_buf; (void) n_embd; (void) hc; (void) rows; (void) eps; (void) stream;
    throw std::runtime_error("hc_fp8 is only supported on CUDA SM89+ GPUs");
#else
    if (rows <= 0 || hc <= 0 || n_embd <= 0) return;
    const int n_in = hc * n_embd;
    const int k_stride = static_cast<int>(act_row_stride(n_in));
    const int ng = act_num_groups(n_in);
    uint8_t* codes = static_cast<uint8_t*>(act_buf);
    float* scales = act_scales_mut(act_buf, rows, n_in);
    const dim3 grid(static_cast<unsigned>(rows * hc));
    const bool write_prev = (block_out != nullptr && prev_inject != nullptr);
    if (write_prev) {
        launch_pdl(hc_fp8_norm_encode_kernel<true>, grid, dim3(256), 0, cs(stream),
                   r_io, block_out, prev_inject, w_norm, xn, codes, scales, n_embd, hc, k_stride, ng, eps);
    } else {
        launch_pdl(hc_fp8_norm_encode_kernel<false>, grid, dim3(256), 0, cs(stream),
                   r_io, block_out, prev_inject, w_norm, xn, codes, scales, n_embd, hc, k_stride, ng, eps);
    }
    check_launch("norm_encode");
    // If n_embd is not a multiple of 128 (small synthetic test shapes), run standalone encoder on xn.
    if ((n_embd & 127) != 0) {
        quantize_act_f32(xn, act_buf, rows, n_in, stream);
    }
#endif
}

bool down_silu_encode_pdl(const void* w_down_fp8, const void* act_buf, float* gr_lo, void* out_lo_q8,
                          float* out_inj, float* part_buf, unsigned* cnt_buf,
                          int n_in, int hc_lr, int hc, bool has_inject, int rows, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    (void) w_down_fp8; (void) act_buf; (void) gr_lo; (void) out_lo_q8; (void) out_inj;
    (void) part_buf; (void) cnt_buf; (void) n_in; (void) hc_lr; (void) hc;
    (void) has_inject; (void) rows; (void) stream;
    return false;
#else
    if (!device_supported()) return false;
    if (rows < 1 || rows > kMaxDecodeRows || (n_in & 31) != 0 || (hc_lr & 31) != 0 || hc <= 0) return false;
    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;
    const int k_stride = static_cast<int>(act_row_stride(n_in));
    const int ng = act_num_groups(n_in);
    const int n_tiles = (n_out + 31) / 32;

    int split_k = 1;
    if (part_buf != nullptr && cnt_buf != nullptr && ng >= 8 && n_tiles <= 16) {
        const int sms = active_sm_count();
        split_k = (sms >= 64) ? std::min(16, ng) : std::min(8, ng);
        if (split_k > kMaxSplitK) split_k = kMaxSplitK;
    }

    const uint8_t* w_codes = static_cast<const uint8_t*>(w_down_fp8);
    const float* w_scales = weight_scales(w_down_fp8, n_out, n_in);
    const uint8_t* x_codes = static_cast<const uint8_t*>(act_buf);
    const float* x_scales = act_scales(act_buf, rows, n_in);
    QB* q8 = static_cast<QB*>(out_lo_q8);
    const bool write_q8 = (q8 != nullptr);
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(split_k));

    auto dispatch = [&](auto tag_inj, auto tag_q8, auto tag_nt) {
        constexpr bool kInj = decltype(tag_inj)::value;
        constexpr bool kQ8 = decltype(tag_q8)::value;
        constexpr int kNt = decltype(tag_nt)::value;
        launch_pdl(hc_fp8_down_decode_pdl_kernel<kInj, kQ8, kNt>, grid, dim3(128), 0, cs(stream),
                   w_codes, w_scales, x_codes, x_scales, gr_lo, q8, out_inj, part_buf, cnt_buf,
                   rows, n_in, k_stride, ng, hc_lr, hc, split_k);
    };

    if (rows <= 8) {
        if (has_inject) {
            if (write_q8) dispatch(std::true_type{}, std::true_type{}, std::integral_constant<int, 1>{});
            else dispatch(std::true_type{}, std::false_type{}, std::integral_constant<int, 1>{});
        } else {
            if (write_q8) dispatch(std::false_type{}, std::true_type{}, std::integral_constant<int, 1>{});
            else dispatch(std::false_type{}, std::false_type{}, std::integral_constant<int, 1>{});
        }
    } else {
        if (has_inject) {
            if (write_q8) dispatch(std::true_type{}, std::true_type{}, std::integral_constant<int, 2>{});
            else dispatch(std::true_type{}, std::false_type{}, std::integral_constant<int, 2>{});
        } else {
            if (write_q8) dispatch(std::false_type{}, std::true_type{}, std::integral_constant<int, 2>{});
            else dispatch(std::false_type{}, std::false_type{}, std::integral_constant<int, 2>{});
        }
    }
    check_launch("down_silu_encode_pdl");
    return true;
#endif
}

bool up_gate_mean_pdl(const void* w_up_fp8, const float* gr_lo, const float* gr_xn,
                      float* out_mixed, void* out_xq, int n_embd, int hc, int hc_lr, int rows, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    (void) w_up_fp8; (void) gr_lo; (void) gr_xn; (void) out_mixed; (void) out_xq;
    (void) n_embd; (void) hc; (void) hc_lr; (void) rows; (void) stream;
    return false;
#else
    if (!device_supported()) return false;
    if (rows < 1 || rows > kMaxDecodeRows || (n_embd & 31) != 0 || (hc_lr & 31) != 0 || hc < 1 || hc > 8)
        return false;
    const int n_out = hc * n_embd;
    const uint8_t* w_codes = static_cast<const uint8_t*>(w_up_fp8);
    const float* w_scales = weight_scales(w_up_fp8, n_out, hc_lr);
    QB* q8 = static_cast<QB*>(out_xq);
    const bool quant_out = (q8 != nullptr);
    const dim3 grid(static_cast<unsigned>(n_embd / 32));

    if (rows <= 8) {
        if (quant_out) {
            launch_pdl(hc_fp8_up_gate_mean_pdl_kernel<true, 1>, grid, dim3(128), 0, cs(stream),
                       w_codes, w_scales, gr_lo, gr_xn, out_mixed, q8, rows, n_embd, hc, hc_lr);
        } else {
            launch_pdl(hc_fp8_up_gate_mean_pdl_kernel<false, 1>, grid, dim3(128), 0, cs(stream),
                       w_codes, w_scales, gr_lo, gr_xn, out_mixed, q8, rows, n_embd, hc, hc_lr);
        }
    } else {
        if (quant_out) {
            launch_pdl(hc_fp8_up_gate_mean_pdl_kernel<true, 2>, grid, dim3(128), 0, cs(stream),
                       w_codes, w_scales, gr_lo, gr_xn, out_mixed, q8, rows, n_embd, hc, hc_lr);
        } else {
            launch_pdl(hc_fp8_up_gate_mean_pdl_kernel<false, 2>, grid, dim3(128), 0, cs(stream),
                       w_codes, w_scales, gr_lo, gr_xn, out_mixed, q8, rows, n_embd, hc, hc_lr);
        }
    }
    check_launch("up_gate_mean_pdl");
    return true;
#endif
}

}  // namespace strata::poly::hc_fp8
