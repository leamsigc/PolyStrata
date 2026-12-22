// src/poly/dflash2_poly.cu - standalone DFlash2 speculative drafter for strata-poly (CUDA & HIP).
//
// See dflash2_poly.hpp for architecture overview.
// Zero edits to strata core/program/kernels: every DFlash2-specific kernel lives in this translation unit and
// links only public headers (strata/kernels/dp4a.hpp, strata/kernels/native_mmvq.hpp, strata/kernels/gfx_arch.hpp,
// strata/poly/kernels.hpp) plus hip_compat on HIP builds.
#include "dflash2_poly.hpp"
#include "draft_head_q4.hpp"
#include "draft_head_screen.hpp"
#include "poly_pdl.hpp"
#include "wide_mmvq.hpp"
#if defined(STRATA_POLY_HIP_F16_WMMA)
#include "mmq_hip_wmma.hpp"
#endif

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/poly/kernels.hpp"

#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::poly {
namespace {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

struct OnDevice {
    int prev = 0;
    bool restore = false;
    explicit OnDevice(int dev) {
        if (dev >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            if (cudaSetDevice(dev) == cudaSuccess) restore = true;
        }
    }
    ~OnDevice() {
        if (restore) (void) cudaSetDevice(prev);
    }
};

inline void check_kernel(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dflash2_poly kernel %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("dflash2_poly kernel ") + what + ": " + cudaGetErrorString(e));
    }
}

inline bool alloc_mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// ============================================================================
// Device primitives (CUDA + HIP Wave32 dual-compatible)
// ============================================================================

constexpr int kHd = 128;
constexpr int kAttnChunk = 64;     // 64 keys/CTA -> 33 chunks for 2048 window; saturates 114+ SMs even at NKV=2
constexpr int kMaxAttnChunks = 33; // ceil((2047 + 8) / 64) = 33
constexpr int kTopBlocks = 64;
constexpr int kMaxTopBlocks = 256; // max partial top-k blocks (64 standard, up to 256 fused Q4 head top-k)
constexpr int kTopK = 16;
constexpr int kTopChunkMax = 8192; // supports up to 64 * 8192 = 524,288 vocab

template <typename T>
__device__ __forceinline__ T df2_ldg(const T* p) {
#if defined(__HIPCC__)
    return *p;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ float df2_bf16f(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
template <int O>
__device__ __forceinline__ float df2_xmov(float v) {
    if constexpr (O == 16) {
        return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u,
                                                           0xfedcba98u, false, false));
    } else {
        return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + O, 0xf, 0xf, false));
    }
}
template <int O>
__device__ __forceinline__ int df2_xmov_i32(int v) {
    if constexpr (O == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_update_dpp(0, v, 0x160 + O, 0xf, 0xf, false);
}
#else
template <int O>
__device__ __forceinline__ float df2_xmov(float v) {
    return __shfl_xor_sync(0xffffffffu, v, O);
}
template <int O>
__device__ __forceinline__ int df2_xmov_i32(int v) {
    return __shfl_xor_sync(0xffffffffu, v, O);
}
#endif

template <int O>
__device__ __forceinline__ float df2_tplain(float x) {
    if constexpr (O >= 1) {
        x += df2_xmov<O>(x);
        return df2_tplain<O / 2>(x);
    } else {
        return x;
    }
}

__device__ __forceinline__ float df2_wave_sum(float v) { return df2_tplain<16>(v); }

__device__ __forceinline__ float df2_wave_max(float v) {
    v = fmaxf(v, df2_xmov<16>(v));
    v = fmaxf(v, df2_xmov<8>(v));
    v = fmaxf(v, df2_xmov<4>(v));
    v = fmaxf(v, df2_xmov<2>(v));
    v = fmaxf(v, df2_xmov<1>(v));
    return v;
}

__host__ __device__ constexpr int df2_log2c(int p) {
    return p <= 1 ? 0 : p == 2 ? 1 : p == 4 ? 2 : p == 8 ? 3 : p == 16 ? 4 : 5;
}

template <int CNT, int O = 16>
__device__ __forceinline__ float df2_tsum(float* v, int lane) {
    if constexpr (CNT > 1) {
        constexpr int H = CNT / 2;
        const bool hi = (lane & O) != 0;
#pragma unroll
        for (int j = 0; j < H; ++j) {
            const float send = hi ? v[j] : v[j + H];
            const float keep = hi ? v[j + H] : v[j];
            v[j] = keep + df2_xmov<O>(send);
        }
        return df2_tsum<H, O / 2>(v, lane);
    } else {
        return df2_tplain<O>(v[0]);
    }
}

template <int P>
__device__ __forceinline__ int df2_tsum_token(int lane) {
    constexpr int L = df2_log2c(P);
    int k = 0;
#pragma unroll
    for (int b = 0; b < L; ++b) k = (k << 1) | ((lane >> (4 - b)) & 1);
    return k;
}

template <int P>
__device__ __forceinline__ int df2_tsum_lane(int k) {
    constexpr int L = df2_log2c(P);
    int lane = 0;
#pragma unroll
    for (int b = 0; b < L; ++b) lane |= ((k >> (L - 1 - b)) & 1) << (4 - b);
    return lane;
}

template <int O>
__device__ __forceinline__ void df2_topk_step(float& bv, int& bi) {
    const float ov = df2_xmov<O>(bv);
    const int oi = df2_xmov_i32<O>(bi);
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

template <int O>
__device__ __forceinline__ void df2_topk_step3(float& bv, int& bi, int& bp) {
    const float ov = df2_xmov<O>(bv);
    const int oi = df2_xmov_i32<O>(bi);
    const int op = df2_xmov_i32<O>(bp);
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        bp = op;
    }
}

#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define POLY_DF2_TC_SM80 1
#else
#define POLY_DF2_TC_SM80 0
#endif

#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define POLY_DF2_WMMA_GFX11 1
#else
#define POLY_DF2_WMMA_GFX11 0
#endif

#if POLY_DF2_TC_SM80
__device__ __forceinline__ void df2_mma_bf16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                      uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void df2_mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                    uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t df2_u4x4_to_s8x4(uint32_t q) {
    return (q & 0x07070707u) | ((~q & 0x08080808u) * 0x1Fu);
}

__device__ __forceinline__ uint32_t df2_f2bf16x2(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

__device__ __forceinline__ uint16_t df2_f2bf16(float a) {
    const __nv_bfloat16 h = __float2bfloat16_rn(a);
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}
#endif

// ============================================================================
// Load-time GPU weight conversion & tiling kernels (zero external packing)
// ============================================================================

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n, float add) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = df2_bf16f(src[i]) + add;
}

__global__ void add_const_f32_kernel(float* __restrict__ dst, size_t n, float add) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += add;
}

// BF16 row-major [n_out, n_in] -> tiled Q8_0 (qs plane [n_out * n_in], dpl [n_out * n_in / 32]).
// One thread per 32-element block.
__global__ void bf16_to_q8_tile_kernel(const uint16_t* __restrict__ src, int8_t* __restrict__ qs,
                                       __half* __restrict__ dpl, int n_in, int64_t n_blocks) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const int nb = n_in / 32;
    const int64_t row = b / nb;
    const int blk = (int) (b % nb);
    const int64_t g = row / 8;
    const int r = (int) (row % 8), st = blk / 16, bi = blk % 16;

    const uint16_t* s = src + b * 32;
    float v[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = df2_bf16f(s[i]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const float d = amax / 127.0f;
    const __half dh = __float2half(d);
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    dpl[g * 8 * nb + (int64_t) st * 128 + r * 16 + bi] = dh;
    int8_t* o = qs + g * 8 * n_in + (int64_t) st * 4096 + r * 512 + bi * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        int q = __float2int_rn(v[i] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        o[i] = (int8_t) q;
    }
}

// BF16 row-major [n_out, n_in] -> tiled Q4_0 nibble plane + fp16 scale plane (ggml Q4_0 quantization).
// One thread per 32-element block.
__global__ void bf16_to_q4_tile_kernel(const uint16_t* __restrict__ src, uint8_t* __restrict__ qs,
                                       __half* __restrict__ dpl, int n_in, int64_t n_blocks) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const int nb = n_in / 32;
    const int64_t row = b / nb;
    const int blk = (int) (b % nb);
    const int64_t g = row / 8;
    const int r = (int) (row % 8), st = blk / 16, bi = blk % 16;

    const uint16_t* s = src + b * 32;
    float v[32];
    float amax = 0.0f, mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = df2_bf16f(s[i]);
        const float a = fabsf(v[i]);
        if (a > amax) {
            amax = a;
            mx = v[i];
        }
    }
    const float d = mx / -8.0f;
    const __half dh = __float2half(d);
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t q[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        int qi = (int) (v[i] * inv + 8.5f);
        if (qi < 0) qi = 0;
        if (qi > 15) qi = 15;
        q[i] = (uint8_t) qi;
    }
    dpl[g * 8 * nb + (int64_t) st * 128 + r * 16 + bi] = dh;

    uint32_t wd[4];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int base = half * 16;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t word = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t q_lo = q[base + w * 8 + p];
                const uint32_t q_hi = q[base + w * 8 + 4 + p];
                word |= (q_lo | (q_hi << 4)) << (p * 8);
            }
            wd[half * 2 + w] = word;
        }
    }
    uint8_t* o = qs + g * 8 * (n_in / 2) + (int64_t) st * 2048 + r * 256 + bi * 16;
    *reinterpret_cast<uint4*>(o) = make_uint4(wd[0], wd[1], wd[2], wd[3]);
}

// BF16 [rows, rank] -> standard ggml Q4_0 rows (18 bytes / 32 vals), for optional Q4_0 selector codebooks.
__global__ void bf16_to_q4_rows_kernel(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst,
                                       int64_t n_blocks) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const uint16_t* s = src + b * 32;
    float v[32];
    float amax = 0.0f, mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = df2_bf16f(s[i]);
        const float a = fabsf(v[i]);
        if (a > amax) {
            amax = a;
            mx = v[i];
        }
    }
    const float d = mx / -8.0f;
    const __half dh = __float2half(d);
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t* out = dst + b * 18;
    const uint16_t d_bits = __half_as_ushort(dh);
    out[0] = (uint8_t) (d_bits & 0xffu);
    out[1] = (uint8_t) (d_bits >> 8);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int q0 = (int) (v[i] * inv + 8.5f);
        int q1 = (int) (v[i + 16] * inv + 8.5f);
        q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
        q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
        out[2 + i] = (uint8_t) (q0 | (q1 << 4));
    }
}

__global__ void gather_rows_kernel(const uint8_t* __restrict__ src, int64_t row_bytes,
                                   const int32_t* __restrict__ idx, int64_t n_rows, uint8_t* __restrict__ dst) {
    const int64_t r = blockIdx.x;
    if (r >= n_rows) return;
    const uint8_t* s = src + (int64_t) idx[r] * row_bytes;
    uint8_t* d = dst + r * row_bytes;
    for (int64_t i = threadIdx.x; i < row_bytes; i += blockDim.x) d[i] = s[i];
}

// ============================================================================
// Target token_embd GPU gather & metadata staging kernels
// ============================================================================

__constant__ int8_t kIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

__device__ __forceinline__ void k4_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Gathers `n` token rows from device `tok_embd` (GGUF type) into float32 `out[n][n_embd]`.
__global__ void embed_gather_kernel(const uint8_t* __restrict__ tok_embd, uint32_t tok_type, int64_t n_vocab,
                                    const int32_t* tokens, int n_embd, float* out) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    int64_t tok = (int64_t) tokens[r];
    if (tok < 0 || tok >= n_vocab) tok = 0;
    float v = 0.0f;
    if (tok_type == 0u) {   // F32
        v = reinterpret_cast<const float*>(tok_embd)[tok * n_embd + i];
    } else if (tok_type == 1u) {   // F16
        v = __half2float(reinterpret_cast<const __half*>(tok_embd)[tok * n_embd + i]);
    } else if (tok_type == 30u) {   // BF16
        v = df2_bf16f(reinterpret_cast<const uint16_t*>(tok_embd)[tok * n_embd + i]);
    } else if (tok_type == 2u) {   // Q4_0: 18 B / 32
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 18u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const int j = i & 31;
        const uint8_t b = blk[2 + (j & 15)];
        const int q = (j < 16) ? (b & 15) : (b >> 4);
        v = (float) (q - 8) * d;
    } else if (tok_type == 6u) {   // Q5_0: 22 B / 32
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 22u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const uint32_t qh = (uint32_t) blk[2] | ((uint32_t) blk[3] << 8) | ((uint32_t) blk[4] << 16) |
                            ((uint32_t) blk[5] << 24);
        const int j = i & 31;
        const int jl = j & 15;
        const uint8_t b = blk[6 + jl];
        const int lo4 = (j < 16) ? (b & 15) : (b >> 4);
        const int hi1 = (j < 16) ? (((qh >> jl) & 1u) << 4) : (((qh >> (jl + 16)) & 1u) << 4);
        v = (float) ((lo4 | hi1) - 16) * d;
    } else if (tok_type == 8u) {   // Q8_0: 34 B / 32
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 34u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        v = d * (float) (int8_t) blk[2 + (i & 31)];
    } else if (tok_type == 12u) {   // Q4_K: 144 B / 256
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 8) + (i >> 8)) * 144u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const float dmin = __half2float(__ushort_as_half((uint16_t) blk[2] | ((uint16_t) blk[3] << 8)));
        const int rem = i & 255, sb = rem >> 5, l = rem & 31;
        uint8_t s0, m0;
        k4_scale_min(sb, blk + 4, s0, m0);
        const uint8_t b = blk[16 + 32 * (sb >> 1) + l];
        const int qv = (sb & 1) ? (b >> 4) : (b & 15);
        v = d * (float) s0 * (float) qv - dmin * (float) m0;
    } else if (tok_type == 13u) {   // Q5_K: 176 B / 256
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 8) + (i >> 8)) * 176u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const float dmin = __half2float(__ushort_as_half((uint16_t) blk[2] | ((uint16_t) blk[3] << 8)));
        const int rem = i & 255, sb = rem >> 5, l = rem & 31;
        uint8_t s0, m0;
        k4_scale_min(sb, blk + 4, s0, m0);
        const uint8_t b = blk[48 + 32 * (sb >> 1) + l];
        const uint8_t qh = blk[16 + l];
        const int qv = ((sb & 1) ? (b >> 4) : (b & 15)) + ((qh & (1u << sb)) ? 16 : 0);
        v = d * (float) s0 * (float) qv - dmin * (float) m0;
    } else if (tok_type == 14u) {   // Q6_K: 210 B / 256
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 8) + (i >> 8)) * 210u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[208] | ((uint16_t) blk[209] << 8)));
        const int rem = i & 255;
        const int half = rem >> 7;        // 0..1 (128 vals each)
        const int rem128 = rem & 127;
        const int q_grp = rem128 >> 5;    // 0..3 (32 vals each)
        const int l = rem128 & 31;
        const uint8_t* ql = blk + half * 64;
        const uint8_t* qh = blk + 128 + half * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
        const int is = l >> 4;
        int q = 0;
        if (q_grp == 0) q = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        else if (q_grp == 1) q = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        else if (q_grp == 2) q = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        else q = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        v = d * (float) sc[is + q_grp * 2] * (float) q;
    } else if (tok_type == 20u) {   // IQ4_NL: 18 B / 32
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 18u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const int j = i & 31;
        const uint8_t b = blk[2 + (j & 15)];
        const int q = (j < 16) ? (b & 15) : (b >> 4);
        v = d * (float) kIq4NlValues[q];
    } else if (tok_type == 23u) {   // IQ4_XS: 136 B / 256
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 8) + (i >> 8)) * 136u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const uint16_t sh = (uint16_t) blk[2] | ((uint16_t) blk[3] << 8);
        const int rem = i & 255, ib = rem >> 5, j = rem & 31;
        const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        const uint8_t b = blk[8 + ib * 16 + (j & 15)];
        const int q = (j < 16) ? (b & 15) : (b >> 4);
        v = dl * (float) kIq4NlValues[q];
    }
    out[(size_t) r * n_embd + i] = v;
}

__global__ void host_embed_fill_kernel(const float* anchor_emb, const float* __restrict__ mask_emb,
                                       float* out, int n_embd, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float mv = (i < n_embd) ? mask_emb[i] : 0.0f;
    poly_pdl_trigger();
    poly_pdl_wait();
    if (i >= n_embd) return;
    out[i] = anchor_emb[i];
    for (int r = 1; r < rows; ++r) out[(size_t) r * n_embd + i] = mv;
}

__global__ void host_embed_fill_slots_kernel(const float* __restrict__ anchor_embs, const float* __restrict__ mask_emb,
                                             float* __restrict__ out, int n_embd, int block_size, int n_slots) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = blockIdx.y;
    const float mv = (i < n_embd) ? mask_emb[i] : 0.0f;
    poly_pdl_trigger();
    poly_pdl_wait();
    if (i >= n_embd || s >= n_slots) return;
    const float av = anchor_embs[(size_t) s * n_embd + i];
    float* dst = out + (size_t) s * (size_t) block_size * (size_t) n_embd;
    dst[i] = av;
    for (int r = 1; r < block_size; ++r) dst[(size_t) r * n_embd + i] = mv;
}

__global__ void gather_slot_rows_kernel(const float* __restrict__ fn, int slot_stride, int row0, int m, int N,
                                        float* __restrict__ out) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int dst_r = (int) blockIdx.x;
    const int s = dst_r / m;
    const int k = dst_r - s * m;
    const float* src = fn + (size_t) (s * slot_stride + row0 + k) * (size_t) N;
    float* dst = out + (size_t) dst_r * (size_t) N;
    for (int i = (int) threadIdx.x; i < N; i += (int) blockDim.x) dst[i] = src[i];
}

__global__ void copy_i32_kernel(int32_t* dst, const int32_t* src, int n) {
    poly_pdl_trigger();
    const int i = threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void iota_pos_kernel(int32_t* __restrict__ pos, int32_t pos0, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) pos[i] = pos0 + i;
}

__global__ void tap_hc_mean_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t out_stride, int n,
                                   int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[((size_t) r * hc + c) * n + i];
    out[(size_t) r * out_stride + i] = s / (float) hc;
}

__global__ void tap_copy_rows_kernel(const float* __restrict__ src, int64_t src_stride, float* __restrict__ out,
                                     int64_t out_stride, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    out[(size_t) r * out_stride + i] = src[(size_t) r * src_stride + i];
}

// ============================================================================
// Planar Q8 quantization + fused elementwise / conv / norm / rope kernels
// ============================================================================

__device__ __forceinline__ void quant_block(float v, int blk, int col, int K, int8_t* xq, float* xd) {
    const int lane = threadIdx.x & 31;
    const float amax = df2_wave_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int q = __float2int_rn(v * inv);
    xq[(size_t) col * K + blk * 32 + lane] = (int8_t) q;
    if (lane == 0) xd[(size_t) col * (K / 32) + blk] = d;
}

__global__ void quant_rows_kernel(const float* x, int K, int8_t* xq, float* xd) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), col = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= K) return;
    quant_block(x[(size_t) col * K + blk * 32 + lane], blk, col, K, xq, xd);
}

__global__ void rms_quant_kernel(const float* h, const float* __restrict__ gamma, float* xn, int N, float eps,
                                 int8_t* xq, float* xd) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int col = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[8];
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = h[(size_t) col * N + i];
        ss += v * v;
    }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) N + eps);
    for (int blk = warp; blk * 32 < N; blk += 8) {
        const int i = blk * 32 + lane;
        const float v = h[(size_t) col * N + i] * scale * gamma[i];
        if (xn) xn[(size_t) col * N + i] = v;
        if (xq) quant_block(v, blk, col, N, xq, xd);
    }
}

__global__ void conv_quant_kernel(const float* x, const float* dyn, int dyn_stride, const float* __restrict__ base,
                                  int H, int group, float* xc, int8_t* xq, float* xd, int block_len = 0) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= H) return;
    const int c = blk * 32 + lane, groups = H / group;
    const int local_b = (block_len > 0) ? (b % block_len) : b;
    const float b0 = base[c];
    const float b1 = base[H + c];
    poly_pdl_trigger();
    poly_pdl_wait();
    float acc = 0.0f;
    {
        const float k0 = b0 + dyn[(size_t) b * dyn_stride + c / group];
        acc = fmaf(k0, x[(size_t) b * H + c], acc);
        if (local_b >= 1) {
            const float k1 = b1 + dyn[(size_t) b * dyn_stride + groups + c / group];
            acc = fmaf(k1, x[(size_t) (b - 1) * H + c], acc);
        }
    }
    if (xc) xc[(size_t) b * H + c] = acc;
    if (xq) quant_block(acc, blk, b, H, xq, xd);
}

__global__ void __launch_bounds__(1024) conv_rms_quant_kernel(const float* x, const float* dyn, int dyn_stride,
                                                              const float* __restrict__ base, float* h,
                                                              const float* __restrict__ gamma, float* xn, int H,
                                                              int group, float eps, int8_t* xq, float* xd,
                                                              int block_len = 0) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int b = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int local_b = (block_len > 0) ? (b % block_len) : b;
    const int groups = H / group, nb = H / 32;
    __shared__ float red[32];
    float v[3];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int blk = warp + j * 32;
        v[j] = 0.0f;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            float acc = 0.0f;
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                if (local_b - o < 0) continue;
                const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
                acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
            }
            v[j] = h[(size_t) b * H + c] + acc;
            h[(size_t) b * H + c] = v[j];
            ss += v[j] * v[j];
        }
    }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 32; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) H + eps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int blk = warp + j * 32;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            const float y = v[j] * scale * gamma[c];
            if (xn) xn[(size_t) b * H + c] = y;
            if (xq) quant_block(y, blk, b, H, xq, xd);
        }
    }
}

__global__ void swiglu_quant_kernel(const float* gate, const float* up, int I, float* out, int8_t* xq, float* xd) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= I) return;
    const size_t i = (size_t) b * I + blk * 32 + lane;
    const float g = gate[i];
    const float y = g / (1.0f + __expf(-g)) * up[i];
    if (out) out[i] = y;
    if (xq) quant_block(y, blk, b, I, xq, xd);
}

__global__ void rope_inv_kernel(double theta, double* __restrict__ inv) {
    const int i = threadIdx.x;   // 64 threads
    inv[i] = pow(theta, -(double) (2 * i) / (double) kHd);
}

__global__ void rope_table_inv_kernel(const int32_t* pos, int rows, const double* __restrict__ inv_tab, float* table) {
    const int r = blockIdx.x, i = threadIdx.x;   // 64 threads
    if (r >= rows) return;
    const double inv = inv_tab[i];
    poly_pdl_trigger();
    poly_pdl_wait();
    double ang = (double) pos[r] * inv;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);   // [-pi, pi]
    float s, c;
    sincosf((float) ang, &s, &c);
    table[(r * 2 + 0) * 64 + i] = c;
    table[(r * 2 + 1) * 64 + i] = s;
}

__global__ void norm_rope_qk_kernel(const float* q, const float* k, const float* __restrict__ gq,
                                    const float* __restrict__ gk, const float* table, float* qo, float* ko, int q_heads,
                                    int k_heads, float eps) {
    const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const bool isq = hh < q_heads;
    const int h = isq ? hh : hh - q_heads, heads = isq ? q_heads : k_heads;
    const float* in = isq ? q : k;
    const float gval = (isq ? gq : gk)[d];
    float* out = isq ? qo : ko;
    poly_pdl_trigger();
    poly_pdl_wait();
    __shared__ float red[4];
    __shared__ float y[kHd];
    const float x = in[((size_t) r * heads + h) * kHd + d];
    float ss = df2_wave_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) kHd + eps) * gval;
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    out[((size_t) r * heads + h) * kHd + d] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
}

__global__ void kv_ring_kernel(const float* kin, const float* vin, const float* __restrict__ gk, const int32_t* pos,
                               const float* table, float* kring, float* vring, int slots, int heads, float eps,
                               int64_t* tag, const int32_t* epoch_ptr) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float gval = gk[d];
    poly_pdl_trigger();
    poly_pdl_wait();
    __shared__ float red[4];
    __shared__ float y[kHd];
    const float x = kin[((size_t) r * heads + h) * kHd + d];
    float ss = df2_wave_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) kHd + eps) * gval;
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * kHd + d;
    kring[at] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    vring[at] = vin[((size_t) r * heads + h) * kHd + d];
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
}

__global__ void kv_ring_bf16_kernel(const float* kin, const float* vin, const float* __restrict__ gk, const int32_t* pos,
                                    const float* table, uint16_t* kring, uint16_t* vring, int slots, int heads,
                                    float eps, int64_t* tag, const int32_t* epoch_ptr) {
#if POLY_DF2_TC_SM80
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float gval = gk[d];
    poly_pdl_trigger();
    poly_pdl_wait();
    __shared__ float red[4];
    __shared__ float y[kHd];
    const float x = kin[((size_t) r * heads + h) * kHd + d];
    float ss = df2_wave_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) kHd + eps) * gval;
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * kHd + d;
    const float kr = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    kring[at] = df2_f2bf16(kr);
    vring[at] = df2_f2bf16(vin[((size_t) r * heads + h) * kHd + d]);
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
#else
    (void) kin; (void) vin; (void) gk; (void) pos; (void) table;
    (void) kring; (void) vring; (void) slots; (void) heads; (void) eps; (void) tag; (void) epoch_ptr;
#endif
}

__global__ void save_spec_kv_bf16_kernel(const float* __restrict__ kblk, const float* __restrict__ vblk,
                                         uint16_t* __restrict__ sk, uint16_t* __restrict__ sv, int count) {
#if POLY_DF2_TC_SM80
    poly_pdl_trigger();
    poly_pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        sk[i] = df2_f2bf16(kblk[i]);
        sv[i] = df2_f2bf16(vblk[i]);
    }
#else
    (void) kblk; (void) vblk; (void) sk; (void) sv; (void) count;
#endif
}

__global__ void save_spec_kv_f32_kernel(const float* __restrict__ kblk, const float* __restrict__ vblk,
                                        float* __restrict__ sk, float* __restrict__ sv, int count) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        sk[i] = kblk[i];
        sv[i] = vblk[i];
    }
}

// ============================================================================
// Generalized GQA Attention (supports 8:1, 6:1, 4:1, etc. + is_causal + sliding window)
// Each CTA handles 32 queries = 8 block rows x up to 4 Q-heads (q_tiles = (gqa + 3) / 4 per KV head).
// ============================================================================

constexpr int AS_F32 = 132;
constexpr int PS_F32 = 36;
constexpr int AS16 = 136;
constexpr int VS16 = 36;

// Portable FP32 fallback (pre-sm_80 CUDA & non-gfx11 HIP).
__global__ void __launch_bounds__(128) attn_part_f32_kernel(
    const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk,
    const int32_t* anchor_pos, int ring_slots, int window, int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal,
    float* part, const int64_t* tag, const int32_t* epoch_ptr,
    const float* spec_k = nullptr, const float* spec_v = nullptr, int n_spec = 0) {
    poly_pdl_trigger();
    poly_pdl_wait();
    __shared__ __align__(16) float Qs[32 * AS_F32];
    __shared__ __align__(16) float Ks[32 * AS_F32];
    __shared__ __align__(16) float Ps[32 * PS_F32];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int tile_idx = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx % q_tiles;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;

    const int s = *anchor_pos;
    const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
    const int nprev = s - lo;
    const int s_real = s - n_spec;
    const int nctx = (s_real > lo) ? (s_real - lo) : 0;
    const int nkeys = nprev + n_blk;
    const int k_begin = chunk * kAttnChunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * n_tiles + tile_idx) * 32) * 130;
    if (k_begin >= nkeys) return;

    const float scale = rsqrtf((float) kHd);
    for (int i = tid; i < 32 * (kHd / 4); i += 128) {
        const int a = i / (kHd / 4), d4 = i % (kHd / 4);
        const int row = a >> 2, g = qt * 4 + (a & 3);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row < n_blk && g < gqa) {
            v = *reinterpret_cast<const float4*>(q + ((size_t) row * n_heads + kvh * gqa + g) * kHd + d4 * 4);
            v.x *= scale;
            v.y *= scale;
            v.z *= scale;
            v.w *= scale;
        }
        *reinterpret_cast<float4*>(&Qs[a * AS_F32 + d4 * 4]) = v;
    }
    if (tid < 32) {
        m_s[tid] = -INFINITY;
        l_s[tid] = 0.0f;
    }
    float O[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;

    const int qg_pv = tid >> 4, dg_pv = tid & 15;
    const int k_end = min(k_begin + kAttnChunk, nkeys);
    auto fetch = [&](int k0, float4 (&reg)[8], const float* ring, const float* spec, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4), k = k0 + t;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k < nctx)
                v = *reinterpret_cast<const float4*>(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * kHd +
                                                     d4 * 4);
            else if (k < nprev)
                v = *reinterpret_cast<const float4*>(spec + ((size_t) (lo + k - s_real) * n_kv + kvh) * kHd + d4 * 4);
            else if (k < nkeys)
                v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nprev) * n_kv + kvh) * kHd + d4 * 4);
            reg[u] = v;
        }
    };
    auto put = [&](const float4 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4);
            *reinterpret_cast<float4*>(&Ks[t * AS_F32 + d4 * 4]) = reg[u];
        }
    };

    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, spec_k, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys)
                              ? 1
                              : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, spec_v, vblk);
        __syncthreads();
        if (tid < 64) {
            const int qg = tid >> 3, kg = tid & 7;
            float acc[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
#pragma unroll 4
            for (int d = 0; d < kHd; d += 4) {
                float4 qv[4], kv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) qv[i] = *reinterpret_cast<const float4*>(&Qs[(qg * 4 + i) * AS_F32 + d]);
#pragma unroll
                for (int j = 0; j < 4; ++j) kv[j] = *reinterpret_cast<const float4*>(&Ks[(kg * 4 + j) * AS_F32 + d]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] += qv[i].x * kv[j].x + qv[i].y * kv[j].y + qv[i].z * kv[j].z + qv[i].w * kv[j].w;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qi = qg * 4 + i, t = kg * 4 + j, k = k0 + t, row = qi >> 2, g = qt * 4 + (qi & 3);
                    bool ok = (row < n_blk) && (g < gqa) && (k < nkeys);
                    if (ok) {
                        if (k < nprev) {
                            ok = (window <= 0 || (lo + k) > (s + row - window)) && (kvalid[t] != 0);
                        } else if (is_causal) {
                            ok = (k - nprev) <= row;
                        }
                    }
                    Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;
                }
        }
        __syncthreads();
        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                v[u] = Sc[qi * 33 + sub * 8 + u];
                tmax = fmaxf(tmax, v[u]);
            }
            tmax = fmaxf(tmax, df2_xmov<1>(tmax));
            tmax = fmaxf(tmax, df2_xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = (v[u] == -INFINITY) ? 0.0f : __expf(v[u] - mn);
                Ps[(sub * 8 + u) * PS_F32 + qi] = p;
                psum += p;
            }
            psum += df2_xmov<1>(psum);
            psum += df2_xmov<2>(psum);
            if (sub == 0) {
                l_s[qi] = l_s[qi] * corr + psum;
                m_s[qi] = mn;
                corr_s[qi] = corr;
            }
        }
        __syncthreads();
        put(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, spec_k, kblk);
        __syncthreads();
        {
            const float4 c4 = *reinterpret_cast<const float4*>(&corr_s[qg_pv * 4]);
            const float cr[4] = {c4.x, c4.y, c4.z, c4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
#pragma unroll 4
            for (int t = 0; t < 32; ++t) {
                const float4 p4 = *reinterpret_cast<const float4*>(&Ps[t * PS_F32 + qg_pv * 4]);
                const float4 va = *reinterpret_cast<const float4*>(&Ks[t * AS_F32 + dg_pv * 8]);
                const float4 vb = *reinterpret_cast<const float4*>(&Ks[t * AS_F32 + dg_pv * 8 + 4]);
                const float pv[4] = {p4.x, p4.y, p4.z, p4.w};
                const float vv[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) O[i][j] = fmaf(pv[i], vv[j], O[i][j]);
            }
        }
    }
    __syncthreads();
    if (tid < 32) {
        pbase[tid * 130] = m_s[tid];
        pbase[tid * 130 + 1] = l_s[tid];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float* o = pbase + (size_t) (qg_pv * 4 + i) * 130 + 2 + dg_pv * 8;
        *reinterpret_cast<float2*>(o) = make_float2(O[i][0], O[i][1]);
        *reinterpret_cast<float2*>(o + 2) = make_float2(O[i][2], O[i][3]);
        *reinterpret_cast<float2*>(o + 4) = make_float2(O[i][4], O[i][5]);
        *reinterpret_cast<float2*>(o + 6) = make_float2(O[i][6], O[i][7]);
    }
}

#if defined(__HIP_PLATFORM_AMD__)
typedef _Float16 poly_df2_h16 __attribute__((ext_vector_type(16)));
typedef float poly_df2_f8 __attribute__((ext_vector_type(8)));
typedef int poly_df2_i4 __attribute__((ext_vector_type(4)));
typedef int poly_df2_i8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ uint32_t df2_hip_u4x4_to_s8x4(uint32_t q) {
    return (q & 0x07070707u) | ((~q & 0x08080808u) * 0x1Fu);
}
__device__ __forceinline__ poly_df2_f8 poly_df2_wmma_f16(poly_df2_h16 a, poly_df2_h16 b, poly_df2_f8 c) {
#if POLY_DF2_WMMA_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a;
    (void) b;
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ poly_df2_i8 poly_df2_wmma_i8(poly_df2_i4 a, poly_df2_i4 b, poly_df2_i8 c) {
#if POLY_DF2_WMMA_GFX11
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void) a;
    (void) b;
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ poly_df2_h16 poly_df2_ld_h16(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    struct {
        uint4 x, y;
    } t{a, b};
    return __builtin_bit_cast(poly_df2_h16, t);
}

constexpr int AS_H = 136;
constexpr int VS_H = 40;
constexpr int PS_H = 40;

__global__ void __launch_bounds__(128) attn_part_wmma_gfx11_kernel(
    const float* __restrict__ q, const float* __restrict__ kring, const float* __restrict__ vring,
    const float* __restrict__ kblk, const float* __restrict__ vblk, const int32_t* __restrict__ anchor_pos,
    int ring_slots, int window, int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal,
    float* __restrict__ part, const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr,
    const float* __restrict__ spec_k = nullptr, const float* __restrict__ spec_v = nullptr, int n_spec = 0) {
#if POLY_DF2_WMMA_GFX11
    __shared__ __align__(16) _Float16 Qs[32 * AS_H];
    __shared__ __align__(16) union {
        _Float16 Ks[32 * AS_H];
        _Float16 Vt[kHd * VS_H];
    } KV;
    __shared__ __align__(16) _Float16 Ps[32 * PS_H];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int tile_idx = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx % q_tiles;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;

    const int s = *anchor_pos;
    const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
    const int nprev = s - lo;
    const int s_real = s - n_spec;
    const int nctx = (s_real > lo) ? (s_real - lo) : 0;
    const int nkeys = nprev + n_blk;
    const int k_begin = chunk * kAttnChunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * n_tiles + tile_idx) * 32) * 130;
    if (k_begin >= nkeys) return;

    const float scale = rsqrtf((float) kHd);
    for (int i = tid; i < 32 * (kHd / 4); i += 128) {
        const int a = i / (kHd / 4), d4 = i % (kHd / 4);
        const int row = a >> 2, g = qt * 4 + (a & 3);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row < n_blk && g < gqa)
            v = *reinterpret_cast<const float4*>(q + ((size_t) row * n_heads + kvh * gqa + g) * kHd + d4 * 4);
        _Float16 h4[4] = {(_Float16) (v.x * scale), (_Float16) (v.y * scale), (_Float16) (v.z * scale),
                          (_Float16) (v.w * scale)};
        *reinterpret_cast<uint2*>(&Qs[a * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
    }
    if (tid < 32) {
        m_s[tid] = -INFINITY;
        l_s[tid] = 0.0f;
    }

    const int q_tile = (wave >> 1) * 16;
    const int k_tile = (wave & 1) * 16;
    const int d_base = (wave & 1) * 64;
    poly_df2_f8 O[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) O[dt] = poly_df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_end = min(k_begin + kAttnChunk, nkeys);
    auto fetch = [&](int k0, float4 (&reg)[8], const float* ring, const float* spec, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4), k = k0 + t;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k < nctx)
                v = *reinterpret_cast<const float4*>(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * kHd +
                                                     d4 * 4);
            else if (k < nprev)
                v = *reinterpret_cast<const float4*>(spec + ((size_t) (lo + k - s_real) * n_kv + kvh) * kHd + d4 * 4);
            else if (k < nkeys)
                v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nprev) * n_kv + kvh) * kHd + d4 * 4);
            reg[u] = v;
        }
    };

    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, spec_k, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4);
            const float4 v = kreg[u];
            _Float16 h4[4] = {(_Float16) v.x, (_Float16) v.y, (_Float16) v.z, (_Float16) v.w};
            *reinterpret_cast<uint2*>(&KV.Ks[t * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
        }
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys)
                              ? 1
                              : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, spec_v, vblk);
        __syncthreads();

        poly_df2_f8 sc_acc = poly_df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int d = 0; d < kHd; d += 16) {
            const poly_df2_h16 qa = poly_df2_ld_h16(&Qs[(q_tile + l16) * AS_H + d]);
            const poly_df2_h16 kb = poly_df2_ld_h16(&KV.Ks[(k_tile + l16) * AS_H + d]);
            sc_acc = poly_df2_wmma_f16(qa, kb, sc_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = q_tile + 2 * i + hi;
            const int t = k_tile + l16;
            const int k = k0 + t;
            const int row = qi >> 2;
            const int g = qt * 4 + (qi & 3);
            bool ok = (row < n_blk) && (g < gqa) && (k < nkeys);
            if (ok) {
                if (k < nprev) ok = (window <= 0 || (lo + k) > (s + row - window)) && (kvalid[t] != 0);
                else if (is_causal) ok = (k - nprev) <= row;
            }
            Sc[qi * 33 + t] = ok ? sc_acc[i] : -INFINITY;
        }
        __syncthreads();

        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                v[u] = Sc[qi * 33 + sub * 8 + u];
                tmax = fmaxf(tmax, v[u]);
            }
            tmax = fmaxf(tmax, df2_xmov<1>(tmax));
            tmax = fmaxf(tmax, df2_xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            _Float16 ph[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = (v[u] == -INFINITY) ? 0.0f : __expf(v[u] - mn);
                ph[u] = (_Float16) p;
                psum += p;
            }
            *reinterpret_cast<uint4*>(&Ps[qi * PS_H + sub * 8]) = *reinterpret_cast<const uint4*>(ph);
            psum += df2_xmov<1>(psum);
            psum += df2_xmov<2>(psum);
            if (sub == 0) {
                l_s[qi] = l_s[qi] * corr + psum;
                m_s[qi] = mn;
                corr_s[qi] = corr;
            }
        }
        __syncthreads();

#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4);
            const float4 v = vreg[u];
            KV.Vt[(d4 * 4 + 0) * VS_H + t] = (_Float16) v.x;
            KV.Vt[(d4 * 4 + 1) * VS_H + t] = (_Float16) v.y;
            KV.Vt[(d4 * 4 + 2) * VS_H + t] = (_Float16) v.z;
            KV.Vt[(d4 * 4 + 3) * VS_H + t] = (_Float16) v.w;
        }
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, spec_k, kblk);
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float cr = corr_s[q_tile + 2 * i + hi];
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) O[dt][i] *= cr;
        }
        const poly_df2_h16 pa0 = poly_df2_ld_h16(&Ps[(q_tile + l16) * PS_H + 0]);
        const poly_df2_h16 pa1 = poly_df2_ld_h16(&Ps[(q_tile + l16) * PS_H + 16]);
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const poly_df2_h16 vb0 = poly_df2_ld_h16(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 0]);
            const poly_df2_h16 vb1 = poly_df2_ld_h16(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 16]);
            O[dt] = poly_df2_wmma_f16(pa0, vb0, O[dt]);
            O[dt] = poly_df2_wmma_f16(pa1, vb1, O[dt]);
        }
    }
    __syncthreads();
    if (tid < 32) {
        pbase[tid * 130] = m_s[tid];
        pbase[tid * 130 + 1] = l_s[tid];
    }
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int col = d_base + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = q_tile + 2 * i + hi;
            pbase[(size_t) qi * 130 + 2 + col] = O[dt][i];
        }
    }
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) ring_slots; (void) window; (void) n_heads; (void) n_kv; (void) q_tiles; (void) n_blk;
    (void) is_causal; (void) part; (void) tag; (void) epoch_ptr;
    __builtin_trap();
#endif
}
#endif

// sm_80+ BF16 Tensor Core DFlash2 Attention (Ampere / Ada RTX 4090 D / Blackwell RTX 5090).
template <bool KV_BF16>
__global__ void __launch_bounds__(128) attn_part_tc_kernel(
    const float* q, const void* kring, const void* vring, const float* kblk, const float* vblk,
    const int32_t* anchor_pos, int ring_slots, int window, int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal,
    float* part, const int64_t* tag, const int32_t* epoch_ptr,
    const uint16_t* spec_k = nullptr, const uint16_t* spec_v = nullptr, int n_spec = 0) {
#if POLY_DF2_TC_SM80
    poly_pdl_trigger();
    poly_pdl_wait();
    __shared__ __align__(16) uint16_t Qs[32 * AS16];
    __shared__ __align__(16) union {
        uint16_t K[32 * AS16];
        uint16_t VT[kHd * VS16];
    } kv_s;
    __shared__ __align__(16) uint16_t Ps16[32 * VS16];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int tile_idx = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx % q_tiles;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;

    const int warp = tid >> 5, lane = tid & 31;
    const int wq = warp >> 1;
    const int wk = warp & 1;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int s = *anchor_pos;
    const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
    const int nprev = s - lo;
    const int s_real = s - n_spec;
    const int nctx = (s_real > lo) ? (s_real - lo) : 0;
    const int nkeys = nprev + n_blk;
    const int k_begin = chunk * kAttnChunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * n_tiles + tile_idx) * 32) * 130;
    if (k_begin >= nkeys) return;

    const float scale = rsqrtf((float) kHd);
    for (int i = tid; i < 32 * (kHd / 4); i += 128) {
        const int a = i / (kHd / 4), d4 = i % (kHd / 4);
        const int row = a >> 2, gq = qt * 4 + (a & 3);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row < n_blk && gq < gqa)
            v = *reinterpret_cast<const float4*>(q + ((size_t) row * n_heads + kvh * gqa + gq) * kHd + d4 * 4);
        const uint32_t p0 = df2_f2bf16x2(v.x * scale, v.y * scale);
        const uint32_t p1 = df2_f2bf16x2(v.z * scale, v.w * scale);
        *reinterpret_cast<uint2*>(&Qs[a * AS16 + d4 * 4]) = make_uint2(p0, p1);
    }
    if (tid < 32) {
        m_s[tid] = -INFINITY;
        l_s[tid] = 0.0f;
    }

    float O[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) O[nd][0] = O[nd][1] = O[nd][2] = O[nd][3] = 0.0f;

    const int k_end = min(k_begin + kAttnChunk, nkeys);
    auto fetch = [&](int k0, uint2 (&reg)[8], const void* ring_v, const uint16_t* spec_p, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4), k = k0 + t;
            uint2 v = make_uint2(0u, 0u);
            if (k < nctx) {
                const size_t off = ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * kHd + d4 * 4;
                if constexpr (KV_BF16) {
                    v = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(ring_v) + off);
                } else {
                    const float4 fv = *reinterpret_cast<const float4*>(static_cast<const float*>(ring_v) + off);
                    v = make_uint2(df2_f2bf16x2(fv.x, fv.y), df2_f2bf16x2(fv.z, fv.w));
                }
            } else if (k < nprev) {
                const size_t soff = ((size_t) (lo + k - s_real) * n_kv + kvh) * kHd + d4 * 4;
                v = *reinterpret_cast<const uint2*>(spec_p + soff);
            } else if (k < nkeys) {
                const float4 fv = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nprev) * n_kv + kvh) * kHd + d4 * 4);
                v = make_uint2(df2_f2bf16x2(fv.x, fv.y), df2_f2bf16x2(fv.z, fv.w));
            }
            reg[u] = v;
        }
    };
    auto put_k = [&](const uint2 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4);
            *reinterpret_cast<uint2*>(&kv_s.K[t * AS16 + d4 * 4]) = reg[u];
        }
    };
    auto put_vt = [&](const uint2 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4);
            const int d0 = d4 * 4;
            const uint32_t p0 = reg[u].x;
            const uint32_t p1 = reg[u].y;
            kv_s.VT[(d0 + 0) * VS16 + t] = (uint16_t) (p0 & 0xffffu);
            kv_s.VT[(d0 + 1) * VS16 + t] = (uint16_t) (p0 >> 16);
            kv_s.VT[(d0 + 2) * VS16 + t] = (uint16_t) (p1 & 0xffffu);
            kv_s.VT[(d0 + 3) * VS16 + t] = (uint16_t) (p1 >> 16);
        }
    };

    uint2 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, spec_k, kblk);

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put_k(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys)
                              ? 1
                              : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, spec_v, vblk);
        __syncthreads();

        float sc0[4] = {0.f, 0.f, 0.f, 0.f};
        float sc1[4] = {0.f, 0.f, 0.f, 0.f};
        const int q0 = wq * 16;
        const int kb0 = wk * 16;
#pragma unroll
        for (int d = 0; d < kHd; d += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 8 + 2 * tig]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 8 + 2 * tig]);
            df2_mma_bf16_m16n8k16(sc0, a0, a1, a2, a3, b0, b1);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 2 * tig]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 8 + 2 * tig]);
            df2_mma_bf16_m16n8k16(sc1, a0, a1, a2, a3, b2, b3);
        }
        auto store_sc = [&](int qi, int t, float val) {
            const int k = k0 + t, row = qi >> 2, gq = qt * 4 + (qi & 3);
            bool ok = (row < n_blk) && (gq < gqa) && (k < nkeys);
            if (ok) {
                if (k < nprev) ok = (window <= 0 || (lo + k) > (s + row - window)) && (kvalid[t] != 0);
                else if (is_causal) ok = (k - nprev) <= row;
            }
            Sc[qi * 33 + t] = ok ? val : -INFINITY;
        };
        store_sc(q0 + g, kb0 + 2 * tig, sc0[0]);
        store_sc(q0 + g, kb0 + 2 * tig + 1, sc0[1]);
        store_sc(q0 + g + 8, kb0 + 2 * tig, sc0[2]);
        store_sc(q0 + g + 8, kb0 + 2 * tig + 1, sc0[3]);
        store_sc(q0 + g, kb0 + 8 + 2 * tig, sc1[0]);
        store_sc(q0 + g, kb0 + 8 + 2 * tig + 1, sc1[1]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig, sc1[2]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig + 1, sc1[3]);
        __syncthreads();

        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                v[u] = Sc[qi * 33 + sub * 8 + u];
                tmax = fmaxf(tmax, v[u]);
            }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            float pf[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = (v[u] == -INFINITY) ? 0.0f : __expf(v[u] - mn);
                pf[u] = p;
                psum += p;
            }
            uint32_t* pdst = reinterpret_cast<uint32_t*>(&Ps16[qi * VS16 + sub * 8]);
            pdst[0] = df2_f2bf16x2(pf[0], pf[1]);
            pdst[1] = df2_f2bf16x2(pf[2], pf[3]);
            pdst[2] = df2_f2bf16x2(pf[4], pf[5]);
            pdst[3] = df2_f2bf16x2(pf[6], pf[7]);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) {
                l_s[qi] = l_s[qi] * corr + psum;
                m_s[qi] = mn;
                corr_s[qi] = corr;
            }
        }
        __syncthreads();

        put_vt(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, spec_k, kblk);
        __syncthreads();

        const float cr0 = corr_s[q0 + g];
        const float cr1 = corr_s[q0 + g + 8];
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            O[nd][0] *= cr0;
            O[nd][1] *= cr0;
            O[nd][2] *= cr1;
            O[nd][3] *= cr1;
        }
        const int d_base = wk * 64;
#pragma unroll
        for (int t = 0; t < 32; t += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 8 + 2 * tig]);
#pragma unroll
            for (int nd = 0; nd < 8; ++nd) {
                const int d_row = d_base + nd * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 8 + 2 * tig]);
                df2_mma_bf16_m16n8k16(O[nd], a0, a1, a2, a3, b0, b1);
            }
        }
    }

    __syncthreads();
    if (tid < 32) {
        pbase[tid * 130] = m_s[tid];
        pbase[tid * 130 + 1] = l_s[tid];
    }
    const int q0 = wq * 16;
    const int d_base = wk * 64;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        const int d_off = 2 + d_base + nd * 8 + 2 * tig;
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g) * 130 + d_off) = make_float2(O[nd][0], O[nd][1]);
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g + 8) * 130 + d_off) = make_float2(O[nd][2], O[nd][3]);
    }
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) ring_slots; (void) window; (void) n_heads; (void) n_kv; (void) q_tiles; (void) n_blk;
    (void) is_causal; (void) part; (void) tag; (void) epoch_ptr;
#endif
}

__global__ void attn_merge_kernel(const float* part, const int32_t* anchor_pos, int window, int n_heads, int n_kv,
                                  int q_tiles, int n_blk, float* ao_out, int8_t* xq, float* xd) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int a = blockIdx.x;
    const int tile_idx = a >> 5, qi = a & 31, d = threadIdx.x;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx % q_tiles;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;
    const int row = qi >> 2, g = qt * 4 + (qi & 3);
    if (row >= n_blk || g >= gqa) return;

    const int s = *anchor_pos;
    const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
    const int nkeys = (s - lo) + n_blk;
    int active_chunks = (nkeys + kAttnChunk - 1) / kAttnChunk;
    if (active_chunks < 1) active_chunks = 1;
    if (active_chunks > kMaxAttnChunks) active_chunks = kMaxAttnChunks;

    float M = -INFINITY;
    for (int c = 0; c < active_chunks; ++c)
        M = fmaxf(M, part[(((size_t) c * n_tiles + tile_idx) * 32 + qi) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < active_chunks; ++c) {
        const float* p = part + (((size_t) c * n_tiles + tile_idx) * 32 + qi) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const float val = L > 0.0f ? o / L : 0.0f;
    const int qh = kvh * gqa + g;
    if (ao_out != nullptr) ao_out[((size_t) row * n_heads + qh) * kHd + d] = val;
    if (xq != nullptr) quant_block(val, qh * (kHd / 32) + (d >> 5), row, n_heads * kHd, xq, xd);
}

// ============================================================================
// Tiled Q8_0, Q4_0, and Native BF16 Multi-Column GEMMs (1..3 fused matrices)
// ============================================================================

struct Df2Seg {
    const void* q;
    const __half* d;
    float* y;
    int n_out;
    int row0;
};
struct Df2Segs {
    Df2Seg s[3];
    int n;
    int total_rows;
};

__device__ __forceinline__ Df2Seg df2_pick(const Df2Segs& segs, int row_g) {
    Df2Seg sg = segs.s[0];
    if (segs.n > 1 && row_g >= segs.s[1].row0) sg = segs.s[1];
    if (segs.n > 2 && row_g >= segs.s[2].row0) sg = segs.s[2];
    return sg;
}

template <int R>
__device__ __forceinline__ void df2_reduce_store_cols(float (&acc)[R][8], int lane, int ncols, const Df2Seg& sg,
                                                      int row_base) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c >= ncols) break;
        float vr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vr[r] = acc[r][c];
        const float sum = df2_tsum<R>(vr, lane);
        const int r_out = df2_tsum_token<R>(lane);
        if (lane == df2_tsum_lane<R>(r_out)) sg.y[(size_t) c * sg.n_out + row_base + r_out] = sum;
    }
}

template <int WARPS, int R, int UNR>
__global__ void __launch_bounds__(WARPS * 32) gemm8_rows_kernel(Df2Segs segs, const int8_t* xq, const float* xd,
                                                                int n_in, int ncols) {
    constexpr int SUBS = 8 / R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
    if (row_g >= segs.total_rows) return;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const int4* wq = reinterpret_cast<const int4*>(static_cast<const int8_t*>(sg.q) + (size_t) row0 * n_in) + lane +
                     sub * R * 32;
    const __half* wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            w[r] = wq[(size_t) st * 256 + r * 32];
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if (st == 0) {
            poly_pdl_trigger();
            poly_pdl_wait();
        }
        float xs[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs[c], (float) isum, acc[r][c]);
            }
        }
    }
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
}

template <int WARPS, int R, int UNR>
__global__ void __launch_bounds__(WARPS * 32) gemm4_rows_kernel(Df2Segs segs, const int8_t* xq, const float* xd,
                                                                int n_in, int ncols) {
    constexpr int SUBS = 8 / R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
    if (row_g >= segs.total_rows) return;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const uint2* wq = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(sg.q) + (size_t) row0 * (n_in / 2)) +
                      lane + sub * R * 32;
    const __half* wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 raw = wq[(size_t) st * 256 + r * 32];
            w[r] = make_int4((int) (raw.x & 0x0F0F0F0Fu), (int) ((raw.x >> 4) & 0x0F0F0F0Fu),
                             (int) (raw.y & 0x0F0F0F0Fu), (int) ((raw.y >> 4) & 0x0F0F0F0Fu));
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if (st == 0) {
            poly_pdl_trigger();
            poly_pdl_wait();
        }
        float xs[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
            int xsum = STRATA_DP4A(0x01010101, x.x, 0);
            xsum = STRATA_DP4A(0x01010101, x.y, xsum);
            xsum = STRATA_DP4A(0x01010101, x.z, xsum);
            xsum = STRATA_DP4A(0x01010101, x.w, xsum);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs[c], (float) (isum - 8 * xsum), acc[r][c]);
            }
        }
    }
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
}

// sm_80+ INT8 Tensor Core GEMM for ncols <= 8 (optional via STRATA_POLY_DF2_GEMM_TC=1).
template <bool Q4>
__global__ void __launch_bounds__(128) gemm_tc_kernel(Df2Segs segs, const int8_t* xq, const float* xd, int n_in,
                                                      int ncols) {
#if POLY_DF2_TC_SM80
    __shared__ alignas(16) int8_t s_xq[8][512];
    __shared__ float s_xd[8][16];
    __shared__ float s_out[4][16][8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int t0 = 2 * tig, t1 = t0 + 1;

    const int row_g = blockIdx.x * 16;
    if (row_g >= segs.total_rows) return;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5, steps = nb >> 4;

    const uint8_t* base_q0 = static_cast<const uint8_t*>(sg.q) + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * (Q4 ? (n_in >> 1) : n_in);
    const __half* base_d0 = sg.d + (size_t) row0 * nb;
    const __half* base_d1 = base_d0 + (size_t) 8 * nb;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_in_i4 = n_in >> 4;
    const int4* xq4 = reinterpret_cast<const int4*>(xq);

    poly_pdl_trigger();
    poly_pdl_wait();

    for (int st = 0; st < steps; ++st) {
        const int tot_i4 = ncols * 32;
        for (int i = tid; i < tot_i4; i += 128) {
            const int c = i >> 5, k4 = i & 31;
            *reinterpret_cast<int4*>(&s_xq[c][k4 * 16]) = df2_ldg(xq4 + (size_t) c * n_in_i4 + st * 32 + k4);
        }
        if (tid < ncols * 16) {
            const int c = tid >> 4, bi = tid & 15;
            s_xd[c][bi] = df2_ldg(xd + (size_t) c * nb + st * 16 + bi);
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int bi = warp + s * 4;
            uint32_t a0, a1, a2, a3;
            if constexpr (Q4) {
                const uint4 r0 = df2_ldg(reinterpret_cast<const uint4*>(base_q0 + (size_t) st * 2048 + g * 256 + bi * 16));
                const uint4 r1 = df2_ldg(reinterpret_cast<const uint4*>(base_q1 + (size_t) st * 2048 + g * 256 + bi * 16));
                const uint32_t w0_lo = (tig < 2) ? r0.x : r0.y;
                const uint32_t w0_hi = (tig < 2) ? r0.z : r0.w;
                const uint32_t w1_lo = (tig < 2) ? r1.x : r1.y;
                const uint32_t w1_hi = (tig < 2) ? r1.z : r1.w;
                const int sh = (tig & 1) ? 4 : 0;
                a0 = df2_u4x4_to_s8x4((w0_lo >> sh) & 0x0F0F0F0Fu);
                a2 = df2_u4x4_to_s8x4((w0_hi >> sh) & 0x0F0F0F0Fu);
                a1 = df2_u4x4_to_s8x4((w1_lo >> sh) & 0x0F0F0F0Fu);
                a3 = df2_u4x4_to_s8x4((w1_hi >> sh) & 0x0F0F0F0Fu);
            } else {
                const uint8_t* p0 = base_q0 + (size_t) st * 4096 + g * 512 + bi * 32;
                const uint8_t* p1 = base_q1 + (size_t) st * 4096 + g * 512 + bi * 32;
                a0 = df2_ldg(reinterpret_cast<const uint32_t*>(p0 + tig * 4));
                a2 = df2_ldg(reinterpret_cast<const uint32_t*>(p0 + 16 + tig * 4));
                a1 = df2_ldg(reinterpret_cast<const uint32_t*>(p1 + tig * 4));
                a3 = df2_ldg(reinterpret_cast<const uint32_t*>(p1 + 16 + tig * 4));
            }
            const float dw0 = __half2float(df2_ldg(base_d0 + (size_t) st * 128 + g * 16 + bi));
            const float dw1 = __half2float(df2_ldg(base_d1 + (size_t) st * 128 + g * 16 + bi));
            const uint32_t b0 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + tig * 4]) : 0u;
            const uint32_t b1 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + 16 + tig * 4]) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            df2_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            if (t0 < ncols) {
                const float dx0 = s_xd[t0][bi];
                acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            }
            if (t1 < ncols) {
                const float dx1 = s_xd[t1][bi];
                acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
            }
        }
        __syncthreads();
    }

    s_out[warp][g][t0] = acc[0];
    s_out[warp][g][t1] = acc[1];
    s_out[warp][8 + g][t0] = acc[2];
    s_out[warp][8 + g][t1] = acc[3];
    __syncthreads();

    const int r = tid >> 3, c = tid & 7;
    if (c < ncols) {
        sg.y[(size_t) c * sg.n_out + row0 + r] =
            (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
#endif
}

// sm_80+ batched INT8 Tensor Core GEMM for prefill context updates (up to 64 cols/CTA).
template <bool Q4>
__global__ void __launch_bounds__(128) gemm_batch_tc_kernel(Df2Segs segs, const int8_t* xq, const float* xd, int n_in,
                                                            int ncols) {
#if POLY_DF2_TC_SM80
    __shared__ alignas(16) int8_t s_xq[64][128];
    __shared__ float s_xd[64][4];
    __shared__ float s_out[4][16][8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int t0 = 2 * tig, t1 = t0 + 1;

    const int row_g = blockIdx.x * 16;
    const int c_base = blockIdx.y * 64;
    const int nc = min(64, ncols - c_base);
    if (row_g >= segs.total_rows || nc <= 0) return;

    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5, steps = nb >> 4;
    const int n_in_i4 = n_in >> 4;
    const int4* xq4 = reinterpret_cast<const int4*>(xq);

    const uint8_t* base_q0 = static_cast<const uint8_t*>(sg.q) + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * (Q4 ? (n_in >> 1) : n_in);
    const __half* base_d0 = sg.d + (size_t) row0 * nb;
    const __half* base_d1 = base_d0 + (size_t) 8 * nb;

    float acc[8][4];
#pragma unroll
    for (int ct = 0; ct < 8; ++ct) acc[ct][0] = acc[ct][1] = acc[ct][2] = acc[ct][3] = 0.0f;

    const int tot_i4 = nc * 8;
    const int tot_d = nc * 4;
    poly_pdl_trigger();
    poly_pdl_wait();
    for (int st = 0; st < steps; ++st) {
        for (int s = 0; s < 4; ++s) {
            for (int i = tid; i < tot_i4; i += 128) {
                const int c = i >> 3, k4 = i & 7;
                *reinterpret_cast<int4*>(&s_xq[c][k4 * 16]) =
                    df2_ldg(xq4 + (size_t) (c_base + c) * n_in_i4 + st * 32 + s * 8 + k4);
            }
            for (int i = tid; i < tot_d; i += 128) {
                const int c = i >> 2, bi4 = i & 3;
                s_xd[c][bi4] = df2_ldg(xd + (size_t) (c_base + c) * nb + st * 16 + s * 4 + bi4);
            }
            __syncthreads();

            const int bi = s * 4 + warp;
            uint32_t a0, a1, a2, a3;
            if constexpr (Q4) {
                const uint4 r0 = df2_ldg(reinterpret_cast<const uint4*>(base_q0 + (size_t) st * 2048 + g * 256 + bi * 16));
                const uint4 r1 = df2_ldg(reinterpret_cast<const uint4*>(base_q1 + (size_t) st * 2048 + g * 256 + bi * 16));
                const uint32_t w0_lo = (tig < 2) ? r0.x : r0.y;
                const uint32_t w0_hi = (tig < 2) ? r0.z : r0.w;
                const uint32_t w1_lo = (tig < 2) ? r1.x : r1.y;
                const uint32_t w1_hi = (tig < 2) ? r1.z : r1.w;
                const int sh = (tig & 1) ? 4 : 0;
                a0 = df2_u4x4_to_s8x4((w0_lo >> sh) & 0x0F0F0F0Fu);
                a2 = df2_u4x4_to_s8x4((w0_hi >> sh) & 0x0F0F0F0Fu);
                a1 = df2_u4x4_to_s8x4((w1_lo >> sh) & 0x0F0F0F0Fu);
                a3 = df2_u4x4_to_s8x4((w1_hi >> sh) & 0x0F0F0F0Fu);
            } else {
                const uint8_t* p0 = base_q0 + (size_t) st * 4096 + g * 512 + bi * 32;
                const uint8_t* p1 = base_q1 + (size_t) st * 4096 + g * 512 + bi * 32;
                a0 = df2_ldg(reinterpret_cast<const uint32_t*>(p0 + tig * 4));
                a2 = df2_ldg(reinterpret_cast<const uint32_t*>(p0 + 16 + tig * 4));
                a1 = df2_ldg(reinterpret_cast<const uint32_t*>(p1 + tig * 4));
                a3 = df2_ldg(reinterpret_cast<const uint32_t*>(p1 + 16 + tig * 4));
            }
            const float dw0 = __half2float(df2_ldg(base_d0 + (size_t) st * 128 + g * 16 + bi));
            const float dw1 = __half2float(df2_ldg(base_d1 + (size_t) st * 128 + g * 16 + bi));

#pragma unroll
            for (int ct = 0; ct < 8; ++ct) {
                const int c0 = ct * 8;
                if (c0 >= nc) break;
                const int cg = c0 + g;
                const uint32_t b0 = (cg < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[cg][warp * 32 + tig * 4]) : 0u;
                const uint32_t b1 = (cg < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[cg][warp * 32 + 16 + tig * 4]) : 0u;
                int32_t d[4] = {0, 0, 0, 0};
                df2_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                if (c0 + t0 < nc) {
                    const float dx0 = s_xd[c0 + t0][warp];
                    acc[ct][0] = fmaf(dw0 * dx0, (float) d[0], acc[ct][0]);
                    acc[ct][2] = fmaf(dw1 * dx0, (float) d[2], acc[ct][2]);
                }
                if (c0 + t1 < nc) {
                    const float dx1 = s_xd[c0 + t1][warp];
                    acc[ct][1] = fmaf(dw0 * dx1, (float) d[1], acc[ct][1]);
                    acc[ct][3] = fmaf(dw1 * dx1, (float) d[3], acc[ct][3]);
                }
            }
            __syncthreads();
        }
    }

    const int r = tid >> 3, c = tid & 7;
    for (int ct = 0; ct < 8; ++ct) {
        const int c0 = ct * 8;
        if (c0 >= nc) break;
        s_out[warp][g][t0] = acc[ct][0];
        s_out[warp][g][t1] = acc[ct][1];
        s_out[warp][8 + g][t0] = acc[ct][2];
        s_out[warp][8 + g][t1] = acc[ct][3];
        __syncthreads();
        if (c0 + c < nc) {
            sg.y[(size_t) (c_base + c0 + c) * sg.n_out + row0 + r] =
                (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
        }
        __syncthreads();
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
// AMD gfx11 Wave32 INT8 WMMA batched GEMM for Q8_0 / Q4_0 tiled weights (16 rows x up to 32 cols per CTA).
// Reads all DFlash2 layer weights ONCE across all concurrent sequences (8 KiB LDS, ~40 VGPRs, 0 B spill).
template <bool Q4>
__global__ void __launch_bounds__(128) gemm_batch_wmma_gfx11_kernel(Df2Segs segs, const int8_t* __restrict__ xq,
                                                                    const float* __restrict__ xd, int n_in, int ncols) {
#if POLY_DF2_WMMA_GFX11
    __shared__ __align__(16) union {
        struct {
            int4 xq[32][9];
            float xd[32][4];
            float dw[4][16];
        } stg;
        float out[4][16][32];
    } smem;

    const int tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int r8 = l16 & 7;

    const int row_g = blockIdx.x * 16;
    const int c_base = blockIdx.y * 32;
    const int nc = min(32, ncols - c_base);
    if (row_g >= segs.total_rows || nc <= 0) return;

    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5, steps = nb >> 4;
    const int n_in_i4 = n_in >> 4;
    const int4* xq4 = reinterpret_cast<const int4*>(xq);

    const uint8_t* base_q0 = static_cast<const uint8_t*>(sg.q) + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * (Q4 ? (n_in >> 1) : n_in);
    const __half* base_d0 = sg.d + (size_t) row0 * nb;
    const __half* base_d1 = base_d0 + (size_t) 8 * nb;
    const uint8_t* my_q_base = (l16 < 8) ? base_q0 : base_q1;
    const __half* my_d_base = (l16 < 8) ? base_d0 : base_d1;

    float acc[2][8];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[nt][i] = 0.0f;

    const int tot_i4 = nc * 8;
    const int tot_d = nc * 4;
    for (int st = 0; st < steps; ++st) {
        for (int s = 0; s < 4; ++s) {
            for (int i = tid; i < tot_i4; i += 128) {
                const int c = i >> 3, k4 = i & 7;
                smem.stg.xq[c][k4] = xq4[(size_t) (c_base + c) * n_in_i4 + st * 32 + s * 8 + k4];
            }
            for (int i = tid; i < tot_d; i += 128) {
                const int c = i >> 2, bi4 = i & 3;
                smem.stg.xd[c][bi4] = xd[(size_t) (c_base + c) * nb + st * 16 + s * 4 + bi4];
            }
            const int bi = s * 4 + wave;
            if (hi == 0) {
                smem.stg.dw[wave][l16] = __half2float(my_d_base[(size_t) st * 128 + r8 * 16 + bi]);
            }
            __syncthreads();

            poly_df2_i4 a_lo, a_hi;
            if constexpr (Q4) {
                const uint4 raw = *reinterpret_cast<const uint4*>(my_q_base + (size_t) st * 2048 + r8 * 256 + bi * 16);
                a_lo = poly_df2_i4{(int) df2_hip_u4x4_to_s8x4(raw.x & 0x0F0F0F0Fu),
                                   (int) df2_hip_u4x4_to_s8x4((raw.x >> 4) & 0x0F0F0F0Fu),
                                   (int) df2_hip_u4x4_to_s8x4(raw.y & 0x0F0F0F0Fu),
                                   (int) df2_hip_u4x4_to_s8x4((raw.y >> 4) & 0x0F0F0F0Fu)};
                a_hi = poly_df2_i4{(int) df2_hip_u4x4_to_s8x4(raw.z & 0x0F0F0F0Fu),
                                   (int) df2_hip_u4x4_to_s8x4((raw.z >> 4) & 0x0F0F0F0Fu),
                                   (int) df2_hip_u4x4_to_s8x4(raw.w & 0x0F0F0F0Fu),
                                   (int) df2_hip_u4x4_to_s8x4((raw.w >> 4) & 0x0F0F0F0Fu)};
            } else {
                const uint8_t* p = my_q_base + (size_t) st * 4096 + r8 * 512 + bi * 32;
                const int4 w0 = *reinterpret_cast<const int4*>(p);
                const int4 w1 = *reinterpret_cast<const int4*>(p + 16);
                a_lo = poly_df2_i4{w0.x, w0.y, w0.z, w0.w};
                a_hi = poly_df2_i4{w1.x, w1.y, w1.z, w1.w};
            }

            float dw_l[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) dw_l[i] = smem.stg.dw[wave][2 * i + hi];

#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                if (nt * 16 >= nc) break;
                const int c_col = nt * 16 + l16;
                const int4 b0 = (c_col < nc) ? smem.stg.xq[c_col][wave * 2 + 0] : make_int4(0, 0, 0, 0);
                const int4 b1 = (c_col < nc) ? smem.stg.xq[c_col][wave * 2 + 1] : make_int4(0, 0, 0, 0);
                const poly_df2_i4 b_lo = poly_df2_i4{b0.x, b0.y, b0.z, b0.w};
                const poly_df2_i4 b_hi = poly_df2_i4{b1.x, b1.y, b1.z, b1.w};
                poly_df2_i8 d = poly_df2_i8{0, 0, 0, 0, 0, 0, 0, 0};
                d = poly_df2_wmma_i8(a_lo, b_lo, d);
                d = poly_df2_wmma_i8(a_hi, b_hi, d);
                const float dx = (c_col < nc) ? smem.stg.xd[c_col][wave] : 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[nt][i] = fmaf(dw_l[i] * dx, (float) d[i], acc[nt][i]);
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int c_col = nt * 16 + l16;
        if (c_col < nc) {
#pragma unroll
            for (int i = 0; i < 8; ++i) smem.out[wave][2 * i + hi][c_col] = acc[nt][i];
        }
    }
    __syncthreads();

    const int r = tid >> 3, c_sub = tid & 7;
    for (int c = c_sub; c < nc; c += 8) {
        sg.y[(size_t) (c_base + c) * sg.n_out + row0 + r] =
            (smem.out[0][r][c] + smem.out[1][r][c]) + (smem.out[2][r][c] + smem.out[3][r][c]);
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
    __builtin_trap();
#endif
}
#endif

// Native BF16 Tensor Core GEMM (sm_80+, 16 output rows x up to 8 cols, FP32 accumulation).
__global__ void __launch_bounds__(128) gemm_bf16_tc_kernel(Df2Segs segs, const float* x, int n_in, int ncols) {
#if POLY_DF2_TC_SM80
    __shared__ alignas(16) uint16_t s_x[8][72];
    __shared__ float s_out[4][16][8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int t0 = 2 * tig, t1 = t0 + 1;

    const int row_g = blockIdx.x * 16;
    if (row_g >= segs.total_rows) return;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const uint16_t* w0 = static_cast<const uint16_t*>(sg.q) + (size_t) (row0 + g) * n_in;
    const uint16_t* w1 = static_cast<const uint16_t*>(sg.q) + (size_t) (row0 + 8 + g) * n_in;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int steps = n_in >> 6;   // 64 elements per step (16 per warp)

    poly_pdl_trigger();
    poly_pdl_wait();

    for (int st = 0; st < steps; ++st) {
        const int k_base = st << 6;
        // Stage ncols x 64 floats -> BF16 (2 floats per iteration, 32 pairs per col).
        const int tot_pairs = ncols * 32;
        for (int i = tid; i < tot_pairs; i += 128) {
            const int c = i >> 5, p = i & 31;
            const float2 f2 = *reinterpret_cast<const float2*>(x + (size_t) c * n_in + k_base + p * 2);
            *reinterpret_cast<uint32_t*>(&s_x[c][p * 2]) = df2_f2bf16x2(f2.x, f2.y);
        }
        __syncthreads();

        const int kw = k_base + warp * 16;
        const uint32_t a0 = df2_ldg(reinterpret_cast<const uint32_t*>(w0 + kw + 2 * tig));
        const uint32_t a2 = df2_ldg(reinterpret_cast<const uint32_t*>(w0 + kw + 8 + 2 * tig));
        const uint32_t a1 = df2_ldg(reinterpret_cast<const uint32_t*>(w1 + kw + 2 * tig));
        const uint32_t a3 = df2_ldg(reinterpret_cast<const uint32_t*>(w1 + kw + 8 + 2 * tig));
        const uint32_t b0 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_x[g][warp * 16 + 2 * tig]) : 0u;
        const uint32_t b1 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_x[g][warp * 16 + 8 + 2 * tig]) : 0u;
        df2_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        __syncthreads();
    }

    s_out[warp][g][t0] = acc[0];
    s_out[warp][g][t1] = acc[1];
    s_out[warp][8 + g][t0] = acc[2];
    s_out[warp][8 + g][t1] = acc[3];
    __syncthreads();

    const int r = tid >> 3, c = tid & 7;
    if (c < ncols) {
        sg.y[(size_t) c * sg.n_out + row0 + r] =
            (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
    }
#else
    (void) segs; (void) x; (void) n_in; (void) ncols;
#endif
}

// Portable FP32-acc BF16 GEMM (used on HIP, pre-sm_80 CUDA, and optional exact FP32-input BF16 mode).
template <int WARPS, int R>
__global__ void __launch_bounds__(WARPS * 32) gemm_bf16_f32_kernel(Df2Segs segs, const float* x, int n_in, int ncols) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_g = (blockIdx.x * WARPS + warp) * R;
    if (row_g >= segs.total_rows) return;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const uint16_t* wbase = static_cast<const uint16_t*>(sg.q) + (size_t) row0 * n_in;

    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

    const int n8 = n_in >> 3;
    for (int k8 = lane; k8 < n8; k8 += 32) {
        uint4 wraw[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
            wraw[r] = df2_ldg(reinterpret_cast<const uint4*>(wbase + (size_t) r * n_in + k8 * 8));
        if (k8 == lane) {
            poly_pdl_trigger();
            poly_pdl_wait();
        }
        for (int c = 0; c < ncols; ++c) {
            const float4 xa = *reinterpret_cast<const float4*>(x + (size_t) c * n_in + k8 * 8);
            const float4 xb = *reinterpret_cast<const float4*>(x + (size_t) c * n_in + k8 * 8 + 4);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float s = acc[r][c];
                s = fmaf(df2_bf16f((uint16_t) (wraw[r].x & 0xffffu)), xa.x, s);
                s = fmaf(df2_bf16f((uint16_t) (wraw[r].x >> 16)), xa.y, s);
                s = fmaf(df2_bf16f((uint16_t) (wraw[r].y & 0xffffu)), xa.z, s);
                s = fmaf(df2_bf16f((uint16_t) (wraw[r].y >> 16)), xa.w, s);
                s = fmaf(df2_bf16f((uint16_t) (wraw[r].z & 0xffffu)), xb.x, s);
                s = fmaf(df2_bf16f((uint16_t) (wraw[r].z >> 16)), xb.y, s);
                s = fmaf(df2_bf16f((uint16_t) (wraw[r].w & 0xffffu)), xb.z, s);
                s = fmaf(df2_bf16f((uint16_t) (wraw[r].w >> 16)), xb.w, s);
                acc[r][c] = s;
            }
        }
    }
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0);
}

// ============================================================================
// Top-16 + Candidate Selector Walk
// ============================================================================

__device__ __forceinline__ bool better_cand(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

// Per-thread local top-16 streaming over a contiguous slice [c0, c1) — supports arbitrary n <= 64 * 8192 without
// overflowing shared memory (uses only 17 KB smem total, zero second pass over logits!).
__global__ void __launch_bounds__(256) topk_part_kernel(const float* logits, int n, float* cval, int32_t* cidx) {
    poly_pdl_trigger();
    poly_pdl_wait();
    __shared__ float sv[256][kTopK + 1];
    __shared__ int si[256][kTopK + 1];
    __shared__ float wv[8];
    __shared__ int wi[8], wt[8];

    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int cs = (n + kTopBlocks - 1) / kTopBlocks;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);

    float lv[kTopK];
    int li[kTopK];
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
        lv[j] = -INFINITY;
        li[j] = 0x7fffffff;
    }

    const float* lrow = logits + (size_t) row * n;
    for (int i = c0 + tid; i < c1; i += 256) {
        float v = lrow[i];
        int id = i;
        if (!(v > lv[kTopK - 1])) continue;
#pragma unroll
        for (int j = 0; j < kTopK; ++j) {
            if (v > lv[j]) {
                const float tv = lv[j];
                const int ti = li[j];
                lv[j] = v;
                li[j] = id;
                v = tv;
                id = ti;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
        sv[tid][j] = lv[j];
        si[tid][j] = li[j];
    }
    int head = 0;
    for (int k = 0; k < kTopK; ++k) {
        float v = head < kTopK ? sv[tid][head] : -INFINITY;
        int id = head < kTopK ? si[tid][head] : 0x7fffffff;
        int who = tid;
        df2_topk_step3<16>(v, id, who);
        df2_topk_step3<8>(v, id, who);
        df2_topk_step3<4>(v, id, who);
        df2_topk_step3<2>(v, id, who);
        df2_topk_step3<1>(v, id, who);
        if (lane == 0) {
            wv[warp] = v;
            wi[warp] = id;
            wt[warp] = who;
        }
        __syncthreads();
        float bv = wv[0];
        int bi = wi[0], bw = wt[0];
        for (int w = 1; w < 8; ++w) {
            if (better_cand(wv[w], wi[w], bv, bi)) {
                bv = wv[w];
                bi = wi[w];
                bw = wt[w];
            }
        }
        if (tid == 0) {
            const size_t o = ((size_t) row * kTopBlocks + blk) * kTopK + k;
            cval[o] = bv;
            cidx[o] = (bv == -INFINITY) ? -1 : bi;
        }
        if (tid == bw) ++head;
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) topk_merge_kernel(const float* cval, const int32_t* cidx,
                                                         const int32_t* __restrict__ idx_map, int n_blocks, float* val,
                                                         int32_t* tok) {
    poly_pdl_trigger();
    poly_pdl_wait();
    __shared__ float sv[kMaxTopBlocks * kTopK];
    __shared__ int si[kMaxTopBlocks * kTopK];
    __shared__ float wv[8];
    __shared__ int wi[8], wp[8];

    const int nc = n_blocks * kTopK;
    const int row = blockIdx.x, tid = threadIdx.x;
    for (int i = tid; i < nc; i += 256) {
        sv[i] = cval[(size_t) row * nc + i];
        si[i] = cidx[(size_t) row * nc + i];
    }
    __syncthreads();
    for (int k = 0; k < kTopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bp = -1;
        for (int i = tid; i < nc; i += 256) {
            if (si[i] >= 0 && better_cand(sv[i], si[i], bv, bi)) {
                bv = sv[i];
                bi = si[i];
                bp = i;
            }
        }
        df2_topk_step3<16>(bv, bi, bp);
        df2_topk_step3<8>(bv, bi, bp);
        df2_topk_step3<4>(bv, bi, bp);
        df2_topk_step3<2>(bv, bi, bp);
        df2_topk_step3<1>(bv, bi, bp);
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
                if (better_cand(wv[w], wi[w], v, ix)) {
                    v = wv[w];
                    ix = wi[w];
                    p = wp[w];
                }
            }
            if (p >= 0) si[p] = -1;
            val[row * kTopK + k] = v;
            tok[row * kTopK + k] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float q4row_at(const uint8_t* row, int i) {
    const uint8_t* blk = row + (size_t) (i >> 5) * 18;
    const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
    const int j = i & 31, byte = blk[2 + (j & 15)];
    return (float) ((j < 16 ? (byte & 15) : (byte >> 4)) - 8) * d;
}

__device__ __forceinline__ float df2_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) (counter & 0xffffffffull);
    uint32_t c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = 0x44463251u;  // "DF2Q" stream tag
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

template <bool Q4>
__global__ void __launch_bounds__(256) select_kernel(const float* hp, const float* unary, const int32_t* tok,
                                                     const uint16_t* __restrict__ pred_cb,
                                                     const uint16_t* __restrict__ succ_cb, int rank, int rows,
                                                     int64_t vocab_size, float out_mult, float softcap,
                                                     const int32_t* anchor_tok, int32_t* out_tok, float* out_prob,
                                                     const int32_t* draw_meta, int32_t* out_q_ids, float* out_q_p) {
    poly_pdl_trigger();
    poly_pdl_wait();
    __shared__ float vp[256];
    __shared__ float sc[kTopK];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid == 0) {
        int a = *anchor_tok;
        if (a < 0 || (int64_t) a >= vocab_size) a = 0;
        prev = a;
    }
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        if constexpr (Q4) {
            vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) *
                      hp[(size_t) i * rank + tid];
        } else {
            vp[tid] = df2_bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
        }
        __syncthreads();
        for (int j = w * 2; j < w * 2 + 2; ++j) {
            const int t = tok[i * kTopK + j];
            const bool valid = t >= 0 && (int64_t) t < vocab_size;
            float acc = 0.0f;
            if (valid) {
                if constexpr (Q4) {
                    const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
                } else {
                    const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                    const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                        acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                    }
                }
            }
            acc = df2_wave_sum(acc);
            if (lane == 0) {
                float s = valid ? (unary[i * kTopK + j] * out_mult + acc) : -INFINITY;
                if (valid && softcap > 0.0f) s = softcap * tanhf(s / softcap);
                sc[j] = s;
            }
        }
        __syncthreads();
        if (tid == 0) {
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kTopK; ++j) {
                if (sc[j] > bv || (sc[j] == bv && tok[i * kTopK + j] < tok[i * kTopK + bj])) {
                    bv = sc[j];
                    bj = j;
                }
            }
            float z = 0.0f;
            for (int j = 0; j < kTopK; ++j) z += (sc[j] == -INFINITY) ? 0.0f : __expf(sc[j] - bv);

            const float draw_temp = draw_meta ? __int_as_float(draw_meta[0]) : 0.0f;
            int pick = bj;
            if (draw_temp > 0.0f) {
                const uint64_t seed =
                    (uint64_t) (uint32_t) draw_meta[1] | ((uint64_t) (uint32_t) draw_meta[2] << 32);
                const uint64_t counter =
                    (uint64_t) (uint32_t) draw_meta[3] | ((uint64_t) (uint32_t) draw_meta[4] << 32);
                const float inv_t = 1.0f / draw_temp;
                float qw[kTopK];
                float zt = 0.0f;
                for (int j = 0; j < kTopK; ++j) {
                    const float e = (sc[j] == -INFINITY) ? 0.0f : ((sc[j] == bv) ? 1.0f : __expf((sc[j] - bv) * inv_t));
                    qw[j] = e;
                    zt += e;
                }
                if (zt > 0.0f) {
                    const float inv_zt = 1.0f / zt;
                    const float u = df2_philox_uniform(seed, counter + (uint64_t) i);
                    float cum = 0.0f;
                    int chosen = -1;
                    int last_pos = bj;
                    for (int j = 0; j < kTopK; ++j) {
                        const float pj = qw[j] * inv_zt;
                        if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                        if (out_q_p) out_q_p[i * kTopK + j] = pj;
                        if (pj > 0.0f) {
                            last_pos = j;
                            cum += pj;
                            if (chosen < 0 && u < cum) chosen = j;
                        }
                    }
                    pick = (chosen >= 0) ? chosen : last_pos;
                } else {
                    for (int j = 0; j < kTopK; ++j) {
                        if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                        if (out_q_p) out_q_p[i * kTopK + j] = (j == bj) ? 1.0f : 0.0f;
                    }
                }
            }
            out_tok[i] = tok[i * kTopK + pick];
            out_prob[i] = z > 0.0f ? 1.0f / z : 0.0f;
            prev = (out_tok[i] >= 0 && (int64_t) out_tok[i] < vocab_size) ? out_tok[i] : 0;
        }
        __syncthreads();
    }
}

// Best-first B<=8 Lattice-DDTree bilinear selector + pre-order DFS renumbering (greedy T=0).
// Falls back to exact linear chain when draw_temp > 0, tree_temp <= 0, max_width <= 1, or rows < 2.
template <bool Q4>
__global__ void __launch_bounds__(256) select_tree_kernel(
    const float* hp, const float* unary, const int32_t* tok,
    const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb,
    int rank, int rows, int64_t vocab_size, float out_mult, float softcap,
    const int32_t* anchor_tok, int32_t* out_tok, float* out_prob,
    const int32_t* draw_meta, int32_t* out_q_ids, float* out_q_p,
    PolyTreeSpec* out_tree, float tree_temp, float depth_decay, int max_width) {
    poly_pdl_trigger();
    poly_pdl_wait();
    __shared__ float vp[256];
    __shared__ float sc[kTopK];
    __shared__ float cand_prob[8][kTopK];
    __shared__ uint8_t cand_used[8][kTopK];
    __shared__ int32_t raw_tok[8];
    __shared__ int8_t raw_par[8];
    __shared__ int8_t raw_dep[8];
    __shared__ int8_t raw_nch[8];
    __shared__ float raw_prob[8];
    __shared__ float raw_cond[8];
    __shared__ float top1_p[8];
    __shared__ int total_forks;
    __shared__ int expand_u;
    __shared__ int ch[8][8];
    __shared__ int ch_cnt[8];
    __shared__ int stk[8];
    __shared__ int dfs_to_raw[8];
    __shared__ int raw_to_dfs[8];

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const float draw_temp = draw_meta ? __int_as_float(draw_meta[0]) : 0.0f;
    const bool use_tree = (rows >= 2 && rows <= 7 && tree_temp > 0.0f && max_width >= 2 && draw_temp <= 0.0f);

    if (!use_tree) {
        if (tid == 0) {
            int a = *anchor_tok;
            if (a < 0 || (int64_t) a >= vocab_size) a = 0;
            raw_tok[0] = a;
            if (out_tree) fill_linear_poly_tree(*out_tree, rows + 1);
        }
        __syncthreads();
        for (int i = 0; i < rows; ++i) {
            const int prev = raw_tok[i];
            if constexpr (Q4) {
                vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) *
                          hp[(size_t) i * rank + tid];
            } else {
                vp[tid] = df2_bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
            }
            __syncthreads();
            for (int j = w * 2; j < w * 2 + 2; ++j) {
                const int t = tok[i * kTopK + j];
                const bool valid = t >= 0 && (int64_t) t < vocab_size;
                float acc = 0.0f;
                if (valid) {
                    if constexpr (Q4) {
                        const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
                    } else {
                        const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                        const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                            acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                        }
                    }
                }
                acc = df2_wave_sum(acc);
                if (lane == 0) {
                    float s = valid ? (unary[i * kTopK + j] * out_mult + acc) : -INFINITY;
                    if (valid && softcap > 0.0f) s = softcap * tanhf(s / softcap);
                    sc[j] = s;
                }
            }
            __syncthreads();
            if (tid == 0) {
                int bj = 0;
                float bv = sc[0];
                for (int j = 1; j < kTopK; ++j) {
                    if (sc[j] > bv || (sc[j] == bv && tok[i * kTopK + j] < tok[i * kTopK + bj])) {
                        bv = sc[j];
                        bj = j;
                    }
                }
                float z = 0.0f;
                for (int j = 0; j < kTopK; ++j) z += (sc[j] == -INFINITY) ? 0.0f : __expf(sc[j] - bv);
                int pick = bj;
                if (draw_temp > 0.0f) {
                    const uint64_t seed =
                        (uint64_t) (uint32_t) draw_meta[1] | ((uint64_t) (uint32_t) draw_meta[2] << 32);
                    const uint64_t counter =
                        (uint64_t) (uint32_t) draw_meta[3] | ((uint64_t) (uint32_t) draw_meta[4] << 32);
                    const float inv_t = 1.0f / draw_temp;
                    float qw[kTopK];
                    float zt = 0.0f;
                    for (int j = 0; j < kTopK; ++j) {
                        const float e = (sc[j] == -INFINITY) ? 0.0f : ((sc[j] == bv) ? 1.0f : __expf((sc[j] - bv) * inv_t));
                        qw[j] = e;
                        zt += e;
                    }
                    if (zt > 0.0f) {
                        const float inv_zt = 1.0f / zt;
                        const float u = df2_philox_uniform(seed, counter + (uint64_t) i);
                        float cum = 0.0f;
                        int chosen = -1;
                        int last_pos = bj;
                        for (int j = 0; j < kTopK; ++j) {
                            const float pj = qw[j] * inv_zt;
                            if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                            if (out_q_p) out_q_p[i * kTopK + j] = pj;
                            if (pj > 0.0f) {
                                last_pos = j;
                                cum += pj;
                                if (chosen < 0 && u < cum) chosen = j;
                            }
                        }
                        pick = (chosen >= 0) ? chosen : last_pos;
                    } else {
                        for (int j = 0; j < kTopK; ++j) {
                            if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                            if (out_q_p) out_q_p[i * kTopK + j] = (j == bj) ? 1.0f : 0.0f;
                        }
                    }
                }
                const int32_t tk = tok[i * kTopK + pick];
                out_tok[i] = tk;
                out_prob[i] = z > 0.0f ? 1.0f / z : 0.0f;
                if (i + 1 < 8) raw_tok[i + 1] = (tk >= 0 && (int64_t) tk < vocab_size) ? tk : 0;
            }
            __syncthreads();
        }
        return;
    }

    // Best-first Lattice-DDTree growth (1 root + `rows` drafted nodes, total n = rows + 1 <= 8)
    if (tid == 0) {
        int a = *anchor_tok;
        if (a < 0 || (int64_t) a >= vocab_size) a = 0;
        raw_tok[0] = a;
        raw_par[0] = (int8_t) -1;
        raw_dep[0] = (int8_t) 0;
        raw_nch[0] = (int8_t) 0;
        raw_prob[0] = 1.0f;
        raw_cond[0] = 1.0f;
        top1_p[0] = 1.0f;
        total_forks = 0;
        expand_u = 0;
    }
    __syncthreads();

    const float inv_tree_t = 1.0f / tree_temp;
    for (int step = 0; step < rows; ++step) {
        const int u = expand_u;
        if (u >= 0) {
            const int s = (int) raw_dep[u];
            const int prev = raw_tok[u];
            if constexpr (Q4) {
                vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) *
                          hp[(size_t) s * rank + tid];
            } else {
                vp[tid] = df2_bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) s * rank + tid];
            }
            __syncthreads();
            for (int j = w * 2; j < w * 2 + 2; ++j) {
                const int t = tok[s * kTopK + j];
                const bool valid = t >= 0 && (int64_t) t < vocab_size;
                float acc = 0.0f;
                if (valid) {
                    if constexpr (Q4) {
                        const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
                    } else {
                        const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                        const uint32_t uv[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            acc = fmaf(__uint_as_float(uv[e] << 16), vp[lane * 8 + e * 2], acc);
                            acc = fmaf(__uint_as_float(uv[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                        }
                    }
                }
                acc = df2_wave_sum(acc);
                if (lane == 0) {
                    float val = valid ? (unary[s * kTopK + j] * out_mult + acc) : -INFINITY;
                    if (valid && softcap > 0.0f) val = softcap * tanhf(val / softcap);
                    sc[j] = val;
                }
            }
            __syncthreads();
            if (tid == 0) {
                float bv = sc[0];
                for (int j = 1; j < kTopK; ++j) {
                    if (sc[j] > bv) bv = sc[j];
                }
                float sum_e = 0.0f;
                float ex[kTopK];
                for (int j = 0; j < kTopK; ++j) {
                    const float e = (sc[j] == -INFINITY) ? 0.0f : __expf((sc[j] - bv) * inv_tree_t);
                    ex[j] = e;
                    sum_e += e;
                }
                const float scale_p = (sum_e > 0.0f) ? ((raw_prob[u] * depth_decay) / sum_e) : 0.0f;
                top1_p[u] = (sum_e > 0.0f) ? (1.0f / sum_e) : 1.0f;
                for (int j = 0; j < kTopK; ++j) {
                    cand_prob[u][j] = (sc[j] == -INFINITY) ? -1.0f : (ex[j] * scale_p);
                    cand_used[u][j] = 0;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            // MoE-Coherent Entropy-Gated Tree Growth:
            // Primary path extensions (raw_nch == 0) score at full probability.
            // Sibling forks (raw_nch >= 1) expand the MoE unique-expert union, so they are gated on genuine
            // parent uncertainty (top1_p < 0.78), minimum conditional prob (>= 0.14), max 2 forks total, and
            // scored with a 0.65x MoE divergence factor. Confident rounds collapse cleanly to is_linear=1.
            constexpr float kForkParentCap = 0.78f;
            constexpr float kForkMinCond = 0.14f;
            constexpr float kForkPenalty = 0.65f;
            constexpr int kMaxForks = 2;
            int best_u = 0, best_c = 0;
            float best_score = -2.0f;
            float best_p = 0.0f;
            for (int ui = 0; ui <= step; ++ui) {
                if ((int) raw_dep[ui] >= rows || (int) raw_nch[ui] >= max_width) continue;
                const bool is_fork = (raw_nch[ui] > 0);
                if (is_fork && (total_forks >= kMaxForks || top1_p[ui] >= kForkParentCap)) continue;
                const float min_p = is_fork ? (kForkMinCond * raw_prob[ui] * depth_decay) : -1.0f;
                for (int j = 0; j < kTopK; ++j) {
                    if (cand_used[ui][j]) continue;
                    const float p = cand_prob[ui][j];
                    if (is_fork && p < min_p) continue;
                    const float sc_rank = is_fork ? (p * kForkPenalty) : p;
                    if (sc_rank > best_score) {
                        best_score = sc_rank;
                        best_p = p;
                        best_u = ui;
                        best_c = j;
                    }
                }
            }
            // Fallback if entropy gate filtered every fork and no primary leaf remained
            if (best_score < -1.5f) {
                for (int ui = 0; ui <= step; ++ui) {
                    if ((int) raw_dep[ui] >= rows || (int) raw_nch[ui] >= max_width) continue;
                    for (int j = 0; j < kTopK; ++j) {
                        if (cand_used[ui][j]) continue;
                        const float p = cand_prob[ui][j];
                        if (p > best_score) {
                            best_score = p;
                            best_p = p;
                            best_u = ui;
                            best_c = j;
                        }
                    }
                }
            }
            const int v = step + 1;
            const int s_par = (int) raw_dep[best_u];
            cand_used[best_u][best_c] = 1;
            if (raw_nch[best_u] > 0) ++total_forks;
            raw_nch[best_u]++;
            int32_t tk = tok[s_par * kTopK + best_c];
            if (tk < 0 || (int64_t) tk >= vocab_size) tk = 0;
            raw_tok[v] = tk;
            raw_par[v] = (int8_t) best_u;
            raw_dep[v] = (int8_t) (s_par + 1);
            raw_nch[v] = (int8_t) 0;
            raw_prob[v] = best_p > 0.0f ? best_p : 0.0f;
            const float denom = raw_prob[best_u] * depth_decay;
            raw_cond[v] = (best_p > 0.0f && denom > 0.0f) ? fminf(1.0f, best_p / denom) : 0.0f;
            top1_p[v] = 1.0f;
            expand_u = ((int) raw_dep[v] < rows && step + 1 < rows) ? v : -1;
        }
        __syncthreads();
    }

    // Pre-order DFS renumbering (highest-prob child first) + populate PolyTreeSpec
    if (tid == 0) {
        const int n_nodes = rows + 1;
        for (int i = 0; i < 8; ++i) ch_cnt[i] = 0;
        for (int r = 1; r < n_nodes; ++r) {
            const int p = (int) raw_par[r];
            ch[p][ch_cnt[p]++] = r;
        }
        int top = 0, n_dfs = 0;
        stk[top++] = 0;
        while (top > 0) {
            const int r = stk[--top];
            raw_to_dfs[r] = n_dfs;
            dfs_to_raw[n_dfs] = r;
            ++n_dfs;
            for (int i = ch_cnt[r] - 1; i >= 0; --i) stk[top++] = ch[r][i];
        }
        if (out_tree) {
            out_tree->n = (int8_t) n_nodes;
            for (int i = 0; i < 6; ++i) out_tree->_pad[i] = 0;
            int next_bslot = 0;
            int is_lin = 1;
            for (int b = 0; b < 8; ++b) {
                if (b >= n_nodes) {
                    out_tree->parent[b] = (int8_t) -1;
                    out_tree->depth[b] = (int8_t) 0;
                    out_tree->branch_slot[b] = (int8_t) -1;
                    out_tree->mask[b] = 0u;
                    for (int d = 0; d < 8; ++d) out_tree->anc[b][d] = 0;
                    for (int k = 0; k < 3; ++k) out_tree->gdn_anc[b][k] = (int8_t) -1;
                    for (int k = 0; k < 3; ++k) out_tree->ple_anc[b][k] = (int8_t) -1;
                    continue;
                }
                const int r = dfs_to_raw[b];
                if (b > 0) {
                    out_tok[b - 1] = raw_tok[r];
                    out_prob[b - 1] = raw_prob[r];
                }
                const int8_t par = (b == 0) ? (int8_t) -1 : (int8_t) raw_to_dfs[(int) raw_par[r]];
                const int8_t dep = raw_dep[r];
                out_tree->parent[b] = par;
                out_tree->depth[b] = dep;
                if (b > 0 && par != b - 1) is_lin = 0;
                out_tree->branch_slot[b] = (ch_cnt[r] >= 2) ? (int8_t) (next_bslot++) : (int8_t) -1;
                if (b == 0) {
                    out_tree->mask[0] = 1u;
                    out_tree->anc[0][0] = 0;
                    for (int d = 1; d < 8; ++d) out_tree->anc[0][d] = 0;
                } else {
                    out_tree->mask[b] = (uint16_t) (out_tree->mask[(int) par] | (1u << b));
                    for (int d = 0; d < dep; ++d) out_tree->anc[b][d] = out_tree->anc[(int) par][d];
                    out_tree->anc[b][(int) dep] = (int8_t) b;
                    for (int d = dep + 1; d < 8; ++d) out_tree->anc[b][d] = 0;
                }
                out_tree->gdn_anc[b][0] = (dep >= 3) ? out_tree->anc[b][dep - 3] : (int8_t) (dep - 3);
                out_tree->gdn_anc[b][1] = (dep >= 2) ? out_tree->anc[b][dep - 2] : (int8_t) (dep - 2);
                out_tree->gdn_anc[b][2] = (dep >= 1) ? out_tree->anc[b][dep - 1] : (int8_t) (dep - 1);
                out_tree->ple_anc[b][0] = (dep >= 9) ? out_tree->anc[b][dep - 9] : (int8_t) (dep - 9);
                out_tree->ple_anc[b][1] = (dep >= 6) ? out_tree->anc[b][dep - 6] : (int8_t) (dep - 6);
                out_tree->ple_anc[b][2] = (dep >= 3) ? out_tree->anc[b][dep - 3] : (int8_t) (dep - 3);
            }
            out_tree->is_linear = (int8_t) is_lin;
            if (is_lin) {
                for (int b = 1; b < n_nodes; ++b) out_prob[b - 1] = raw_cond[dfs_to_raw[b]];
            }
        } else {
            for (int b = 1; b < n_nodes; ++b) {
                const int r = dfs_to_raw[b];
                out_tok[b - 1] = raw_tok[r];
                out_prob[b - 1] = raw_prob[r];
            }
        }
    }
}

// ============================================================================
// Minimal zero-dependency JSON parser for config.json + safetensors header
// ============================================================================

struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    int64_t i64 = 0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != kObj) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    bool parse(JsonVal& out, std::string& err) {
        if (!parse_val(out, err)) return false;
        skip_ws();
        if (i_ != s_.size()) {
            err = "unexpected trailing characters in JSON";
            return false;
        }
        return true;
    }

private:
    const std::string& s_;
    size_t i_ = 0;

    void skip_ws() {
        while (i_ < s_.size() && std::isspace((unsigned char) s_[i_])) ++i_;
    }

    bool parse_str(std::string& out, std::string& err) {
        skip_ws();
        if (i_ >= s_.size() || s_[i_] != '"') {
            err = "expected '\"'";
            return false;
        }
        ++i_;
        out.clear();
        while (i_ < s_.size() && s_[i_] != '"') {
            if (s_[i_] == '\\') {
                ++i_;
                if (i_ >= s_.size()) {
                    err = "unterminated escape";
                    return false;
                }
                const char c = s_[i_++];
                switch (c) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u':
                    if (i_ + 4 > s_.size()) {
                        err = "short \\u escape";
                        return false;
                    }
                    // keep ASCII range or placeholder
                    {
                        unsigned cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s_[i_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (unsigned) (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned) (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned) (h - 'A' + 10);
                        }
                        if (cp < 0x80u) out.push_back((char) cp);
                        else out.push_back('?');
                    }
                    break;
                default: out.push_back(c); break;
                }
            } else {
                out.push_back(s_[i_++]);
            }
        }
        if (i_ >= s_.size()) {
            err = "unterminated string";
            return false;
        }
        ++i_;
        return true;
    }

    bool parse_val(JsonVal& out, std::string& err) {
        skip_ws();
        if (i_ >= s_.size()) {
            err = "unexpected EOF";
            return false;
        }
        const char c = s_[i_];
        if (c == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str, err);
        }
        if (c == '{') {
            ++i_;
            out.type = JsonVal::kObj;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == '}') {
                ++i_;
                return true;
            }
            while (true) {
                std::string k;
                if (!parse_str(k, err)) return false;
                skip_ws();
                if (i_ >= s_.size() || s_[i_] != ':') {
                    err = "expected ':'";
                    return false;
                }
                ++i_;
                JsonVal v;
                if (!parse_val(v, err)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ >= s_.size() || s_[i_] != '}') {
                    err = "expected '}'";
                    return false;
                }
                ++i_;
                return true;
            }
        }
        if (c == '[') {
            ++i_;
            out.type = JsonVal::kArr;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ']') {
                ++i_;
                return true;
            }
            while (true) {
                JsonVal v;
                if (!parse_val(v, err)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ >= s_.size() || s_[i_] != ']') {
                    err = "expected ']'";
                    return false;
                }
                ++i_;
                return true;
            }
        }
        if (s_.compare(i_, 4, "true") == 0) {
            i_ += 4;
            out.type = JsonVal::kBool;
            out.b = true;
            return true;
        }
        if (s_.compare(i_, 5, "false") == 0) {
            i_ += 5;
            out.type = JsonVal::kBool;
            out.b = false;
            return true;
        }
        if (s_.compare(i_, 4, "null") == 0) {
            i_ += 4;
            out.type = JsonVal::kNull;
            return true;
        }
        // number
        const char* start = s_.c_str() + i_;
        char* end = nullptr;
        const double d = std::strtod(start, &end);
        if (end == start) {
            err = "unexpected token in JSON";
            return false;
        }
        out.type = JsonVal::kNum;
        out.num = d;
        char* iend = nullptr;
        const long long iv = std::strtoll(start, &iend, 10);
        out.i64 = (iend == end) ? (int64_t) iv : (int64_t) std::llround(d);
        i_ = (size_t) (end - s_.c_str());
        return true;
    }
};

struct SafeTensorsFile {
    struct Entry {
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t begin = 0, end = 0;
        int64_t elements() const {
            int64_t n = 1;
            for (int64_t d : shape) n *= d;
            return n;
        }
    };
    std::string path;
    uint64_t data_base = 0, file_size = 0;
    std::unordered_map<std::string, Entry> tensors;

    bool open(const std::string& p, std::string& err) {
        path = p;
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) {
            err = "dflash2_poly: cannot open " + p;
            return false;
        }
        file_size = (uint64_t) f.tellg();
        if (file_size < 16) {
            err = "dflash2_poly: truncated safetensors file " + p;
            return false;
        }
        f.seekg(0);
        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (64ULL << 20) || 8 + hdr_len > file_size) {
            err = "dflash2_poly: invalid safetensors header length in " + p;
            return false;
        }
        data_base = 8 + hdr_len;
        std::string hdr((size_t) hdr_len, '\0');
        f.read(hdr.data(), (std::streamsize) hdr_len);
        if (!f) {
            err = "dflash2_poly: truncated safetensors header in " + p;
            return false;
        }
        JsonVal root;
        std::string jerr;
        if (!JsonParser(hdr).parse(root, jerr) || root.type != JsonVal::kObj) {
            err = "dflash2_poly: malformed safetensors JSON (" + jerr + ")";
            return false;
        }
        struct Span {
            uint64_t begin, end;
            std::string name;
        };
        std::vector<Span> spans;
        spans.reserve(root.obj.size());
        const uint64_t payload_avail = file_size - data_base;
        auto dtype_elem_bytes = [](const std::string& dt) -> uint64_t {
            if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") return 2u;
            if (dt == "F32" || dt == "I32" || dt == "U32") return 4u;
            if (dt == "F64" || dt == "I64" || dt == "U64") return 8u;
            if (dt == "I8" || dt == "U8" || dt == "BOOL" || dt == "F8_E4M3" || dt == "F8_E5M2") return 1u;
            return 0u;
        };
        for (const auto& [k, v] : root.obj) {
            if (k == "__metadata__") continue;
            if (v.type != JsonVal::kObj) continue;
            Entry e;
            const JsonVal* dt = v.get("dtype");
            const JsonVal* sh = v.get("shape");
            const JsonVal* off = v.get("data_offsets");
            if (!dt || dt->type != JsonVal::kStr || !sh || sh->type != JsonVal::kArr || !off ||
                off->type != JsonVal::kArr || off->arr.size() != 2 || off->arr[0].type != JsonVal::kNum ||
                off->arr[1].type != JsonVal::kNum || off->arr[0].i64 < 0 || off->arr[1].i64 < 0) {
                err = "dflash2_poly: bad tensor metadata for " + k;
                return false;
            }
            e.dtype = dt->str;
            uint64_t elems = 1;
            for (const auto& d : sh->arr) {
                if (d.type != JsonVal::kNum || d.i64 < 0) {
                    err = "dflash2_poly: negative or non-numeric shape dimension for " + k;
                    return false;
                }
                const uint64_t ud = (uint64_t) d.i64;
                if (ud > 0 && elems > (UINT64_MAX / ud)) {
                    err = "dflash2_poly: shape overflow for tensor " + k;
                    return false;
                }
                elems *= ud;
                e.shape.push_back(d.i64);
            }
            e.begin = (uint64_t) off->arr[0].i64;
            e.end = (uint64_t) off->arr[1].i64;
            if (e.end < e.begin || e.end > payload_avail) {
                err = "dflash2_poly: out-of-bounds offset for tensor " + k;
                return false;
            }
            const uint64_t eb = dtype_elem_bytes(e.dtype);
            if (eb > 0) {
                if (elems > (UINT64_MAX / eb) || elems * eb != (e.end - e.begin)) {
                    err = "dflash2_poly: byte length mismatch for tensor " + k;
                    return false;
                }
            }
            spans.push_back(Span{e.begin, e.end, k});
            tensors.emplace(k, std::move(e));
        }
        std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
            return a.begin != b.begin ? a.begin < b.begin : a.end < b.end;
        });
        for (size_t i = 1; i < spans.size(); ++i) {
            if (spans[i].begin < spans[i - 1].end) {
                err = "dflash2_poly: overlapping tensor byte ranges ('" + spans[i - 1].name + "' and '" +
                      spans[i].name + "') in " + p;
                return false;
            }
        }
        return true;
    }

    const Entry* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    bool read_into(std::ifstream& f, const Entry& e, std::vector<uint8_t>& buf, std::string& err) const {
        const size_t n = (size_t) (e.end - e.begin);
        buf.resize(n);
        f.seekg((std::streamoff) (data_base + e.begin));
        if (n > 0) f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) n);
        if (!f) {
            err = "dflash2_poly: failed reading tensor payload from " + path;
            return false;
        }
        return true;
    }
};

// Runtime hardware capability checks (cached per process)
bool cuda_sm80_or_newer(int dev) {
#if defined(__HIPCC__)
    (void) dev;
    return false;
#else
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return major >= 8;
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
bool hip_is_gfx11_wmma(int dev) {
    cudaDeviceProp p{};
    return cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
           strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName);
}
bool hip_is_rdna34(int dev) {
    cudaDeviceProp p{};
    return cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
           (strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ||
            strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName));
}
#endif

struct Df2PdlScope {
    bool prev_poly = false;
#if !defined(__HIPCC__)
    bool prev_kern = false;
#endif
    explicit Df2PdlScope(bool on) {
        prev_poly = poly_pdl_scope();
        poly_pdl_scope() = on;
#if !defined(__HIPCC__)
        prev_kern = strata::kernels::pdl_scope();
        if (on) strata::kernels::pdl_scope() = true;
#endif
    }
    ~Df2PdlScope() {
        poly_pdl_scope() = prev_poly;
#if !defined(__HIPCC__)
        strata::kernels::pdl_scope() = prev_kern;
#endif
    }
};

}  // namespace

// ============================================================================
// DFlash2Drafter::Impl
// ============================================================================

struct DFlash2Drafter::Impl {
    struct MatSlot {
        size_t off = 0;
        int n_out = 0;
        int n_in = 0;
        WeightQuant fmt = WeightQuant::kQ4_0;
    };

    struct LayerWeights {
        MatSlot q_proj, k_proj, v_proj, o_proj;
        MatSlot gate_proj, up_proj, down_proj;
        MatSlot attn_conv_proj, mlp_conv_proj;
        const float* input_norm = nullptr;
        const float* post_attn_norm = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* attn_conv_base = nullptr;   // [2][2][N]
        const float* mlp_conv_base = nullptr;    // [2][2][N]
    };

    struct CtxBatch {
        static constexpr int kB = 64;
        int32_t* pos = nullptr;
        float* rt = nullptr;
        uint8_t* xqc = nullptr;
        float* xdc = nullptr;
        float* fcy = nullptr;
        float* hctx = nullptr;
        float* kc = nullptr;
        float* vc = nullptr;
    };

    struct SlotRing {
        float* kring[8] = {};
        float* vring[8] = {};
        uint16_t* kring_b[8] = {};
        uint16_t* vring_b[8] = {};
        int64_t* tag = nullptr;
        int32_t epoch = 0;
        bool owned = false;   // slot 0 aliases primary ring; slots >= 1 own their GPU allocations
    };

    struct BatchSlotsWork {
        static constexpr int kMaxS = DFlash2Drafter::kMaxBatchSlots;
        static constexpr int kMaxCtx = kMaxS * DFlash2Drafter::kMaxRows;
        static constexpr int kMaxBlk = kMaxS * DFlash2Drafter::kMaxRows;
        static constexpr int kMaxHead = kMaxS * DFlash2Drafter::kMaxDrafts;
        static constexpr int kMetaWords = 256;
        static constexpr int kOutStride = 16;

        int32_t* d_meta = nullptr;
        int32_t* h_meta = nullptr;
        int32_t* m_meta = nullptr;
        int32_t* h_out = nullptr;
        int32_t* out_tok = nullptr;
        float* out_prob = nullptr;
        float* h_anchor_embs = nullptr;   // mapped host [kMaxS][N] for kHostFn
        float* m_anchor_embs = nullptr;   // device alias

        float* taps = nullptr;            // [kMaxCtx][n_taps * N]
        float* rt_ctx = nullptr;          // [kMaxCtx * 128]
        float* rt_blk = nullptr;          // [kMaxBlk * 128]
        uint8_t* xqc = nullptr;
        float* xdc = nullptr;
        float* fcy = nullptr;
        float* hctx = nullptr;
        float* kc = nullptr;
        float* vc = nullptr;

        float* h = nullptr;
        float* xn = nullptr;
        float* xc = nullptr;
        float* dyn = nullptr;
        float* q = nullptr;
        float* qn = nullptr;
        float* k = nullptr;
        float* v = nullptr;
        float* kblk = nullptr;
        float* ao = nullptr;
        float* o = nullptr;
        float* gate = nullptr;
        float* up = nullptr;
        float* swi = nullptr;
        float* mlp = nullptr;
        float* part = nullptr;
        float* fn = nullptr;
        float* fn_draft = nullptr;
        uint8_t* xqp = nullptr;
        float* xdp = nullptr;
        uint8_t* xq_head = nullptr;
        uint8_t* xil_head = nullptr;
        void* q4_act = nullptr;
        void* screen_scratch = nullptr;
        float* logits = nullptr;
        uint32_t* topscratch = nullptr;
        float* topval = nullptr;
        int32_t* toptok = nullptr;
        float* hsel = nullptr;

        struct GraphEntry {
            int n_slots = 0;
            int nd = 0;
            int slots[kMaxS] = {};
            cudaGraphExec_t exec = nullptr;
        };
        std::vector<GraphEntry> graphs;
    };

    Config cfg;
    WeightQuant wquant = WeightQuant::kQ4_0;
    bool cb_q4 = false;
    bool head_q4 = false;
    bool head_screen = false;
    bool loaded = false;
    bool bound_embed = false;
    bool bound_head = false;
    bool graphs_on = true;
    int device = -1;
    int sm_count = 0;
    uint64_t vram = 0;
    int ndraft = 7;

    // Weight arena
    uint8_t* blob = nullptr;
    MatSlot fc_w;
    MatSlot sel_proj_w;
    const float* hidden_norm = nullptr;
    const float* final_norm = nullptr;
    const uint16_t* pred_cb = nullptr;   // BF16 or Q4_0 raw bytes
    const uint16_t* succ_cb = nullptr;
    std::vector<LayerWeights> layers;

    // Target bindings
    enum class EmbedKind { kNone, kDeviceBuf, kCallback, kHostFn };
    EmbedKind embed_kind = EmbedKind::kNone;
    const void* tok_embd_dev = nullptr;
    uint32_t tok_embd_type = 0;
    int64_t tok_embd_vocab = 0;
    EmbedFn embed_fn;
    HostEmbedFn host_embed_fn;
    float* mask_emb_dev = nullptr;
    float* h_anchor_emb = nullptr;   // mapped host
    float* m_anchor_emb = nullptr;   // device alias

    const void* head_w = nullptr;
    uint32_t head_type = 0;
    int64_t n_dvocab = 0;
    float head_scale = 1.0f;
    int32_t* dvocab = nullptr;       // owned if draft_vocab provided
    uint8_t* dhead = nullptr;        // owned if draft_vocab provided (non-Q4 path)
    void* q4_head = nullptr;         // owned if head_q4 enabled (planar Q4_0 draft LM head)
    void* q4_act = nullptr;          // owned if head_q4 enabled (planar Q8_0 activation scratch)
    void* screen_table = nullptr;    // owned or borrowed if head_screen enabled (2-bit bit-plane shortlist table)
    bool screen_table_owned = false;
    const void* ext_screen_table = nullptr;   // optional externally owned table set via set_shared_screen_table()
    void* screen_scratch = nullptr;  // owned if head_screen enabled (per-tile top candidates scratch)
    uint64_t head_vram = 0;          // bytes owned by current bind_head() (subtracted on rebind)

    // Streams, events, graphs
    cudaStream_t cs = nullptr;
    cudaStream_t cs2 = nullptr;
    cudaStream_t early = nullptr;
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join = nullptr;
    cudaEvent_t ev_hs[2] = {};
    cudaEvent_t ev_ctx[8] = {};
    cudaEvent_t early_done = nullptr;
    cudaEvent_t ev_a = nullptr;
    cudaEvent_t ev_b = nullptr;
    cudaEvent_t ev_head_a = nullptr;
    cudaEvent_t ev_head_b = nullptr;
    bool fork_active = false;
    bool timing = false;
    bool head_timing = false;
    bool ctx_pending = false;
    bool early_inflight = false;
    bool draft_waited_early = false;
    bool launched = false;
    bool last_draw_active = false;
    int64_t last_draw_pos = -1;
    int32_t last_draw_anchor = -1;
    Clock::time_point launch_t0{};

    // Graphs: exec[0] = n_new==0 (block only), exec[1..kMaxRows] = context(n_new) + block
    // exec_ctx[1..kLandingRows] = early context commit only (on `early` stream for `landing`)
    // exec_mega = n_new==0 mega-graph variant (device d_meta already populated by verify-tail kernel)
    cudaGraphExec_t exec[kMaxRows + 1] = {};
    cudaGraphExec_t exec_ctx[kLandingRows + 1] = {};
    cudaGraphExec_t exec_mega = nullptr;
    cudaGraphExec_t exec_chain = nullptr;
    const float* graph_taps = nullptr;

    // Device scratch & ring buffers
    // d_meta layout (32 ints):
    //   [0..7]   context positions (up to 8)
    //   [8..15]  block positions (up to 8)
    //   [16]     anchor token id
    //   [17]     anchor position `s`
    //   [18]     ring epoch
    //   [19]     Leviathan draw_temp bits (0 = greedy argmax; > 0 = stochastic top-16 draw)
    //   [20..21] Leviathan Philox seed (lo, hi)
    //   [22..23] Leviathan Philox counter (lo, hi)
    //   [24..31] block token ids (anchor, mask, ..., mask)
    int32_t* d_meta = nullptr;
    int32_t* h_meta = nullptr;   // mapped host
    int32_t* m_meta = nullptr;   // device alias
    int32_t* d_meta_early = nullptr;
    int32_t* h_meta_early = nullptr;
    int32_t* m_meta_early = nullptr;
    int32_t* h_out = nullptr;    // mapped host: [0..15] tokens, [16..31] probs, [32..143] q_ids, [144..255] q_p
    int32_t* out_tok = nullptr;  // device alias
    float* out_prob = nullptr;   // device alias
    int32_t* out_q_ids = nullptr;  // device alias [kMaxDrafts * kTopK]
    float* out_q_p = nullptr;      // device alias [kMaxDrafts * kTopK]
    PolyTreeSpec* h_tree = nullptr; // mapped pinned PolyTreeSpec (160 B)
    PolyTreeSpec* d_tree = nullptr; // device alias
    bool tree_on = false;
    float tree_temp = 1.0f;
    float tree_decay = 0.96f;
    int tree_width = 4;

    float* landing = nullptr;    // [kLandingRows][n_taps * N]
    float* kring[8] = {};
    float* vring[8] = {};
    uint16_t* kring_b[8] = {};
    uint16_t* vring_b[8] = {};
    uint16_t* spec_k_b[8] = {};  // [n_spec][num_kv_heads][kHd] BF16 scratch for 2-block chained DFlash2 (70 KB total)
    uint16_t* spec_v_b[8] = {};
    float* spec_k_f[8] = {};     // FP32 fallback for pre-sm80 / HIP
    float* spec_v_f[8] = {};
    bool kv_bf16 = false;
    bool chain_on = true;        // Wave 2A: 2-block self-speculative chained DFlash2 (STRATA_POLY_DF2_CHAIN=0 disables)
    int64_t* tag = nullptr;      // [kRing]
    int32_t epoch = 0;

    double* rope_inv = nullptr;  // [64]
    float* rt_ctx = nullptr;     // [kMaxRows * 128]
    float* rt_blk = nullptr;     // rt_ctx + kMaxRows * 128

    // Planar Q8 activations for drafter GEMMs + Q8_1 for target LM head
    uint8_t* xq_head = nullptr;
    uint8_t* xil_head = nullptr;
    uint8_t* xqp = nullptr;
    float* xdp = nullptr;
    uint8_t* xqc = nullptr;
    float* xdc = nullptr;

    // Intermediate float buffers
    float *fcy = nullptr, *hctx = nullptr, *kc = nullptr, *vc = nullptr;
    float *h = nullptr, *xn = nullptr, *xc = nullptr, *dyn = nullptr;
    float *q = nullptr, *qn = nullptr, *k = nullptr, *v = nullptr, *kblk = nullptr;
    float *ao = nullptr, *o = nullptr, *gate = nullptr, *up = nullptr, *swi = nullptr, *mlp = nullptr;
    float *part = nullptr, *fn = nullptr;
    float *logits = nullptr, *topval = nullptr, *hsel = nullptr;
    int32_t* toptok = nullptr;
    uint32_t* topscratch = nullptr;

    CtxBatch* ctx_batch = nullptr;
    std::vector<SlotRing> slot_rings;
    int active_slot = 0;
    int graph_slot = 0;
    BatchSlotsWork* batch_work = nullptr;

    // Hardware & opt-in optimization flags
    bool sm80 = false;
    bool attn_tc = false;
    bool gemm_tc = false;
    bool bf16_f32 = false;
    bool fork_default = true;
    bool pdl_on = false;       ///< opt-in STRATA_POLY_DF2_PDL=1: programmatic dependent launch inside DF2 graphs (sm_90+)
    bool fused_topk = false;   ///< opt-in STRATA_POLY_DF2_FUSED_TOPK=1: fused Q4_0 draft head GEMV + per-CTA top-16
    int q4_variant = 17;
    int q8_tune = 1;
#if defined(__HIP_PLATFORM_AMD__)
    bool hip_wmma = false;
    bool hip_rdna34 = false;
    int hip_wmma_gemm_min_cols = 9;
#endif

    void drop_graphs(bool drop_early = false) {
        for (auto& e : exec) {
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
        if (exec_mega) {
            cudaGraphExecDestroy(exec_mega);
            exec_mega = nullptr;
        }
        if (exec_chain) {
            cudaGraphExecDestroy(exec_chain);
            exec_chain = nullptr;
        }
        if (drop_early) {
            if (early) cudaStreamSynchronize(early);
            early_inflight = false;
            draft_waited_early = false;
            for (auto& e : exec_ctx) {
                if (e) {
                    cudaGraphExecDestroy(e);
                    e = nullptr;
                }
            }
        }
        if (batch_work) {
            for (auto& ge : batch_work->graphs) {
                if (ge.exec) {
                    cudaGraphExecDestroy(ge.exec);
                    ge.exec = nullptr;
                }
            }
            batch_work->graphs.clear();
        }
        graph_taps = nullptr;
    }

    void free_batch_work() {
        if (!batch_work) return;
        auto* bw = batch_work;
        batch_work = nullptr;
        for (auto& ge : bw->graphs) {
            if (ge.exec) cudaGraphExecDestroy(ge.exec);
        }
        auto fr = [](void* p) {
            if (p) cudaFree(p);
        };
        fr(bw->d_meta);
        if (bw->h_meta) cudaFreeHost(bw->h_meta);
        if (bw->h_out) cudaFreeHost(bw->h_out);
        if (bw->h_anchor_embs) cudaFreeHost(bw->h_anchor_embs);
        fr(bw->taps);
        fr(bw->rt_ctx);
        fr(bw->rt_blk);
        fr(bw->xqc);
        fr(bw->xdc);
        fr(bw->fcy);
        fr(bw->hctx);
        fr(bw->kc);
        fr(bw->vc);
        fr(bw->h);
        fr(bw->xn);
        fr(bw->xc);
        fr(bw->dyn);
        fr(bw->q);
        fr(bw->qn);
        fr(bw->k);
        fr(bw->v);
        fr(bw->kblk);
        fr(bw->ao);
        fr(bw->o);
        fr(bw->gate);
        fr(bw->up);
        fr(bw->swi);
        fr(bw->mlp);
        fr(bw->part);
        fr(bw->fn);
        fr(bw->fn_draft);
        fr(bw->xqp);
        fr(bw->xdp);
        fr(bw->xq_head);
        fr(bw->xil_head);
        fr(bw->q4_act);
        fr(bw->screen_scratch);
        fr(bw->logits);
        fr(bw->topscratch);
        fr(bw->topval);
        fr(bw->toptok);
        fr(bw->hsel);
        delete bw;
    }

    void free_slot_rings() {
        auto fr = [](void* p) {
            if (p) cudaFree(p);
        };
        for (auto& sr : slot_rings) {
            if (!sr.owned) continue;
            for (int l = 0; l < 8; ++l) {
                fr(sr.kring[l]);
                fr(sr.vring[l]);
                fr(sr.kring_b[l]);
                fr(sr.vring_b[l]);
            }
            fr(sr.tag);
        }
        slot_rings.clear();
        active_slot = 0;
        graph_slot = 0;
    }

    SlotRing make_primary_ring() const {
        SlotRing sr{};
        for (int l = 0; l < 8; ++l) {
            sr.kring[l] = kring[l];
            sr.vring[l] = vring[l];
            sr.kring_b[l] = kring_b[l];
            sr.vring_b[l] = vring_b[l];
        }
        sr.tag = tag;
        sr.epoch = epoch;
        sr.owned = false;
        return sr;
    }

    SlotRing& ring_of(int slot) {
        if (slot_rings.empty()) {
            slot_rings.push_back(make_primary_ring());
        } else {
            slot_rings[0].epoch = epoch;
        }
        return slot_rings[(size_t) slot];
    }

    const SlotRing& ring_of(int slot) const {
        return slot_rings[(size_t) slot];
    }

    bool ensure_batch_work(std::string& err) {
        if (batch_work) return true;
        if (!loaded || !bound_embed || !bound_head) {
            err = "dflash2_poly: batch_work requires loaded and bound drafter";
            return false;
        }
        const OnDevice on_dev(device);
        auto* bw = new BatchSlotsWork();
        auto dev = [&](auto** p, size_t cnt) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
            return cudaMalloc((void**) p, cnt * sizeof(T)) == cudaSuccess;
        };
        const size_t N = (size_t) cfg.hidden_size;
        const size_t I = (size_t) cfg.intermediate_size;
        const size_t HQ = (size_t) cfg.num_heads * (size_t) kHd;
        const size_t KV = (size_t) cfg.num_kv_heads * (size_t) kHd;
        const size_t DYN_R = (size_t) (2 * cfg.conv_kernel_size * (cfg.hidden_size / cfg.conv_group_size));
        const size_t TAP_N = std::max<size_t>(cfg.tap_layers.size(), 1) * N;
        const size_t block_w = std::max<size_t>({N, HQ, I});
        const size_t ctx_w = std::max<size_t>(TAP_N, N);
        const int n_tiles = cfg.num_kv_heads * (((cfg.num_heads / cfg.num_kv_heads) + 3) / 4);
        const size_t part_n = (size_t) kMaxAttnChunks * (size_t) n_tiles * 32u * 130u;

        void *hm = nullptr, *dm = nullptr, *ho = nullptr, *dout = nullptr, *ha = nullptr, *da = nullptr;
        bool ok = dev(&bw->d_meta, BatchSlotsWork::kMetaWords) &&
                  alloc_mapped((size_t) BatchSlotsWork::kMetaWords * sizeof(int32_t), &hm, &dm) &&
                  alloc_mapped((size_t) BatchSlotsWork::kMaxS * 2u * BatchSlotsWork::kOutStride * sizeof(int32_t), &ho,
                               &dout) &&
                  alloc_mapped((size_t) BatchSlotsWork::kMaxS * N * sizeof(float), &ha, &da) &&
                  dev(&bw->taps, (size_t) BatchSlotsWork::kMaxCtx * TAP_N) &&
                  dev(&bw->rt_ctx, (size_t) BatchSlotsWork::kMaxCtx * 128u) &&
                  dev(&bw->rt_blk, (size_t) BatchSlotsWork::kMaxBlk * 128u) &&
                  dev(&bw->xqc, (size_t) BatchSlotsWork::kMaxCtx * ctx_w + 4096u) &&
                  dev(&bw->xdc, (size_t) BatchSlotsWork::kMaxCtx * (ctx_w / 32u) + 64u) &&
                  dev(&bw->fcy, (size_t) BatchSlotsWork::kMaxCtx * N) &&
                  dev(&bw->hctx, (size_t) BatchSlotsWork::kMaxCtx * N) &&
                  dev(&bw->kc, (size_t) BatchSlotsWork::kMaxCtx * KV) &&
                  dev(&bw->vc, (size_t) BatchSlotsWork::kMaxCtx * KV) &&
                  dev(&bw->h, (size_t) BatchSlotsWork::kMaxBlk * N) &&
                  dev(&bw->xn, (size_t) BatchSlotsWork::kMaxBlk * N) &&
                  dev(&bw->xc, (size_t) BatchSlotsWork::kMaxBlk * N) &&
                  dev(&bw->dyn, (size_t) BatchSlotsWork::kMaxBlk * DYN_R) &&
                  dev(&bw->q, (size_t) BatchSlotsWork::kMaxBlk * HQ) &&
                  dev(&bw->qn, (size_t) BatchSlotsWork::kMaxBlk * HQ) &&
                  dev(&bw->k, (size_t) BatchSlotsWork::kMaxBlk * KV) &&
                  dev(&bw->v, (size_t) BatchSlotsWork::kMaxBlk * KV) &&
                  dev(&bw->kblk, (size_t) BatchSlotsWork::kMaxBlk * KV) &&
                  dev(&bw->ao, (size_t) BatchSlotsWork::kMaxBlk * HQ) &&
                  dev(&bw->o, (size_t) BatchSlotsWork::kMaxBlk * N) &&
                  dev(&bw->gate, (size_t) BatchSlotsWork::kMaxBlk * I) &&
                  dev(&bw->up, (size_t) BatchSlotsWork::kMaxBlk * I) &&
                  dev(&bw->swi, (size_t) BatchSlotsWork::kMaxBlk * I) &&
                  dev(&bw->mlp, (size_t) BatchSlotsWork::kMaxBlk * N) &&
                  dev(&bw->part, part_n) &&
                  dev(&bw->fn, (size_t) BatchSlotsWork::kMaxBlk * N) &&
                  dev(&bw->fn_draft, (size_t) BatchSlotsWork::kMaxHead * N) &&
                  dev(&bw->xqp, (size_t) BatchSlotsWork::kMaxBlk * block_w + 4096u) &&
                  dev(&bw->xdp, (size_t) BatchSlotsWork::kMaxBlk * (block_w / 32u) + 64u) &&
                  dev(&bw->xq_head, kernels::native_q8_1_bytes((int) N, 1) * (size_t) BatchSlotsWork::kMaxHead + 4096u) &&
                  dev(&bw->xil_head, kernels::native_q8_1_il_bytes((int) N, 1) * (size_t) BatchSlotsWork::kMaxHead + 4096u) &&
                  dev(&bw->topscratch, (size_t) BatchSlotsWork::kMaxHead * (size_t) kMaxTopBlocks * kTopK * 2u) &&
                  dev(&bw->topval, (size_t) BatchSlotsWork::kMaxHead * kTopK) &&
                  dev(&bw->toptok, (size_t) BatchSlotsWork::kMaxHead * kTopK) &&
                  dev(&bw->hsel, (size_t) BatchSlotsWork::kMaxHead * (size_t) cfg.selector_rank);
        if (ok && screen_table != nullptr) {
            const size_t scr_b = draft_head_screen_topk_scratch_bytes(n_dvocab, BatchSlotsWork::kMaxHead);
            ok = (cudaMalloc(&bw->screen_scratch, scr_b) == cudaSuccess);
        } else if (ok) {
            ok = dev(&bw->logits, (size_t) BatchSlotsWork::kMaxHead * (size_t) n_dvocab);
            if (ok && q4_head != nullptr) {
                const size_t act_b = q4_draft_head_act_bytes((int) N, 8);
                ok = (cudaMalloc(&bw->q4_act, act_b) == cudaSuccess);
            }
        }
        if (!ok) {
            (void) cudaGetLastError();
            bw->h_meta = static_cast<int32_t*>(hm);
            bw->h_out = static_cast<int32_t*>(ho);
            bw->h_anchor_embs = static_cast<float*>(ha);
            batch_work = bw;
            free_batch_work();
            err = "dflash2_poly: batch_slots workspace allocation failed";
            return false;
        }
        bw->h_meta = static_cast<int32_t*>(hm);
        bw->m_meta = static_cast<int32_t*>(dm);
        bw->h_out = static_cast<int32_t*>(ho);
        bw->out_tok = static_cast<int32_t*>(dout);
        bw->out_prob = reinterpret_cast<float*>(bw->out_tok + BatchSlotsWork::kMaxS * BatchSlotsWork::kOutStride);
        bw->h_anchor_embs = static_cast<float*>(ha);
        bw->m_anchor_embs = static_cast<float*>(da);
        batch_work = bw;
        return true;
    }

    void free_ctx_batch() {
        if (!ctx_batch) return;
        auto* cb = ctx_batch;
        ctx_batch = nullptr;
        auto fr = [](void* p) {
            if (p) cudaFree(p);
        };
        fr(cb->pos);
        fr(cb->rt);
        fr(cb->xqc);
        fr(cb->xdc);
        fr(cb->fcy);
        fr(cb->hctx);
        fr(cb->kc);
        fr(cb->vc);
        delete cb;
    }

    void release_all() {
        if (device < 0) return;
        const OnDevice on_dev(device);
        if (early) cudaStreamSynchronize(early);
        if (cs) cudaStreamSynchronize(cs);
        if (cs2) cudaStreamSynchronize(cs2);
        early_inflight = false;
        draft_waited_early = false;
        drop_graphs(true);
        free_batch_work();
        free_slot_rings();
        free_ctx_batch();
        auto fr = [](void* p) {
            if (p) cudaFree(p);
        };
        fr(blob);
        blob = nullptr;
        fr(mask_emb_dev);
        mask_emb_dev = nullptr;
        if (h_anchor_emb) {
            cudaFreeHost(h_anchor_emb);
            h_anchor_emb = nullptr;
            m_anchor_emb = nullptr;
        }
        fr(dvocab);
        dvocab = nullptr;
        fr(dhead);
        dhead = nullptr;
        fr(q4_head);
        q4_head = nullptr;
        fr(q4_act);
        q4_act = nullptr;
        if (screen_table_owned) fr(screen_table);
        screen_table = nullptr;
        screen_table_owned = false;
        ext_screen_table = nullptr;
        fr(screen_scratch);
        screen_scratch = nullptr;
        head_vram = 0;
        fr(d_meta);
        d_meta = nullptr;
        if (h_meta) {
            cudaFreeHost(h_meta);
            h_meta = nullptr;
            m_meta = nullptr;
        }
        fr(d_meta_early);
        d_meta_early = nullptr;
        if (h_meta_early) {
            cudaFreeHost(h_meta_early);
            h_meta_early = nullptr;
            m_meta_early = nullptr;
        }
        if (h_out) {
            cudaFreeHost(h_out);
            h_out = nullptr;
            out_tok = nullptr;
            out_prob = nullptr;
            out_q_ids = nullptr;
            out_q_p = nullptr;
        }
        if (h_tree) {
            cudaFreeHost(h_tree);
            h_tree = nullptr;
            d_tree = nullptr;
        }
        fr(landing);
        landing = nullptr;
        for (int l = 0; l < 8; ++l) {
            fr(kring[l]);
            fr(vring[l]);
            fr(kring_b[l]);
            fr(vring_b[l]);
            fr(spec_k_b[l]);
            fr(spec_v_b[l]);
            fr(spec_k_f[l]);
            fr(spec_v_f[l]);
            kring[l] = nullptr;
            vring[l] = nullptr;
            kring_b[l] = nullptr;
            vring_b[l] = nullptr;
            spec_k_b[l] = nullptr;
            spec_v_b[l] = nullptr;
            spec_k_f[l] = nullptr;
            spec_v_f[l] = nullptr;
        }
        fr(tag);
        tag = nullptr;
        fr(rope_inv);
        rope_inv = nullptr;
        fr(rt_ctx);
        rt_ctx = nullptr;
        rt_blk = nullptr;
        fr(xq_head);
        xq_head = nullptr;
        fr(xil_head);
        xil_head = nullptr;
        fr(xqp);
        xqp = nullptr;
        fr(xdp);
        xdp = nullptr;
        fr(xqc);
        xqc = nullptr;
        fr(xdc);
        xdc = nullptr;
        fr(fcy);
        fr(hctx);
        fr(kc);
        fr(vc);
        fr(h);
        fr(xn);
        fr(xc);
        fr(dyn);
        fr(q);
        fr(qn);
        fr(k);
        fr(v);
        fr(kblk);
        fr(ao);
        fr(o);
        fr(gate);
        fr(up);
        fr(swi);
        fr(mlp);
        fr(part);
        fr(fn);
        fr(logits);
        fr(topval);
        fr(hsel);
        fr(toptok);
        fr(topscratch);
        fcy = hctx = kc = vc = h = xn = xc = dyn = q = qn = k = v = kblk = ao = o = gate = up = swi = mlp = part = fn =
            logits = topval = hsel = nullptr;
        toptok = nullptr;
        topscratch = nullptr;
        if (cs) {
            cudaStreamDestroy(cs);
            cs = nullptr;
        }
        if (cs2) {
            cudaStreamDestroy(cs2);
            cs2 = nullptr;
        }
        if (early) {
            cudaStreamDestroy(early);
            early = nullptr;
        }
        if (ev_fork) {
            cudaEventDestroy(ev_fork);
            ev_fork = nullptr;
        }
        if (ev_join) {
            cudaEventDestroy(ev_join);
            ev_join = nullptr;
        }
        if (early_done) {
            cudaEventDestroy(early_done);
            early_done = nullptr;
        }
        for (auto& e : ev_hs) {
            if (e) {
                cudaEventDestroy(e);
                e = nullptr;
            }
        }
        for (auto& e : ev_ctx) {
            if (e) {
                cudaEventDestroy(e);
                e = nullptr;
            }
        }
        if (ev_a) {
            cudaEventDestroy(ev_a);
            ev_a = nullptr;
        }
        if (ev_b) {
            cudaEventDestroy(ev_b);
            ev_b = nullptr;
        }
        if (ev_head_a) {
            cudaEventDestroy(ev_head_a);
            ev_head_a = nullptr;
        }
        if (ev_head_b) {
            cudaEventDestroy(ev_head_b);
            ev_head_b = nullptr;
        }
        timing = false;
        head_timing = false;
        last_draw_active = false;
        loaded = false;
        bound_embed = false;
        bound_head = false;
        device = -1;
        vram = 0;
    }

    ~Impl() { release_all(); }

    void launch_gemm(const MatSlot* const* mats, float* const* outs, int n_mats, const float* f32_in,
                     const uint8_t* xq_in, const float* xd_in, int ncols, cudaStream_t st) {
        if (n_mats < 1 || n_mats > 3 || ncols < 1) throw std::invalid_argument("dflash2_poly: bad gemm args");
        const int n_in = mats[0]->n_in;
        const WeightQuant fmt = mats[0]->fmt;
        Df2Segs segs{};
        int total_rows = 0;
        for (int i = 0; i < n_mats; ++i) {
            const MatSlot& m = *mats[i];
            if (m.n_in != n_in || m.fmt != fmt) throw std::invalid_argument("dflash2_poly: mismatched gemm mats");
            const uint8_t* base = blob + m.off;
            const __half* dptr = nullptr;
            if (fmt == WeightQuant::kQ8_0) dptr = reinterpret_cast<const __half*>(base + (size_t) m.n_out * n_in);
            else if (fmt == WeightQuant::kQ4_0)
                dptr = reinterpret_cast<const __half*>(base + (size_t) m.n_out * (n_in / 2));
            segs.s[i] = Df2Seg{base, dptr, outs[i], m.n_out, total_rows};
            total_rows += m.n_out;
        }
        segs.n = n_mats;
        segs.total_rows = total_rows;

        if (fmt == WeightQuant::kBF16) {
            if (ncols > 8) {
                for (int c0 = 0; c0 < ncols; c0 += 8) {
                    const int nc = std::min(8, ncols - c0);
                    float* sub_outs[3];
                    for (int i = 0; i < n_mats; ++i) sub_outs[i] = outs[i] + (size_t) c0 * (size_t) mats[i]->n_out;
                    launch_gemm(mats, sub_outs, n_mats, f32_in + (size_t) c0 * (size_t) n_in, nullptr, nullptr, nc, st);
                }
                return;
            }
#if !defined(__HIPCC__)
            if (sm80 && !bf16_f32 && (n_in % 64 == 0) && (total_rows % 16 == 0)) {
                poly_launch_pdl(gemm_bf16_tc_kernel, dim3((unsigned) (total_rows / 16)), dim3(128), 0, st, segs, f32_in,
                                n_in, ncols);
                check_kernel("gemm_bf16_tc");
                return;
            }
#endif
            if (total_rows <= 1024) {
                constexpr int W = 4, R = 1;
                const int blocks = ((total_rows + R - 1) / R + W - 1) / W;
                poly_launch_pdl(gemm_bf16_f32_kernel<W, R>, dim3((unsigned) blocks), dim3(W * 32), 0, st, segs, f32_in,
                                n_in, ncols);
            } else {
                constexpr int W = 4, R = 2;
                const int blocks = ((total_rows + R - 1) / R + W - 1) / W;
                poly_launch_pdl(gemm_bf16_f32_kernel<W, R>, dim3((unsigned) blocks), dim3(W * 32), 0, st, segs, f32_in,
                                n_in, ncols);
            }
            check_kernel("gemm_bf16_f32");
            return;
        }

        const bool is_q4 = (fmt == WeightQuant::kQ4_0);
        const int8_t* xqp_ptr = reinterpret_cast<const int8_t*>(xq_in);
#if defined(__HIP_PLATFORM_AMD__)
        if (hip_wmma && ncols >= hip_wmma_gemm_min_cols && (total_rows & 15) == 0 && (n_in & 511) == 0) {
            const dim3 grid((unsigned) (total_rows / 16), (unsigned) ((ncols + 31) / 32));
            if (is_q4) gemm_batch_wmma_gfx11_kernel<true><<<grid, 128, 0, st>>>(segs, xqp_ptr, xd_in, n_in, ncols);
            else gemm_batch_wmma_gfx11_kernel<false><<<grid, 128, 0, st>>>(segs, xqp_ptr, xd_in, n_in, ncols);
            check_kernel(is_q4 ? "gemm4_batch_wmma_gfx11" : "gemm8_batch_wmma_gfx11");
            return;
        }
#endif
        if (ncols > 8) {
#if !defined(__HIPCC__)
            if (sm80 && (total_rows & 15) == 0 && (n_in & 511) == 0) {
                const dim3 grid((unsigned) (total_rows / 16), (unsigned) ((ncols + 63) / 64));
                if (is_q4) poly_launch_pdl(gemm_batch_tc_kernel<true>, grid, dim3(128), 0, st, segs, xqp_ptr, xd_in, n_in, ncols);
                else poly_launch_pdl(gemm_batch_tc_kernel<false>, grid, dim3(128), 0, st, segs, xqp_ptr, xd_in, n_in, ncols);
                check_kernel(is_q4 ? "gemm4_batch_tc" : "gemm8_batch_tc");
                return;
            }
#endif
            const int nb = n_in / 32;
            for (int c0 = 0; c0 < ncols; c0 += 8) {
                const int nc = std::min(8, ncols - c0);
                float* sub_outs[3];
                for (int i = 0; i < n_mats; ++i) sub_outs[i] = outs[i] + (size_t) c0 * (size_t) mats[i]->n_out;
                launch_gemm(mats, sub_outs, n_mats, nullptr, xq_in + (size_t) c0 * (size_t) n_in,
                            xd_in + (size_t) c0 * (size_t) nb, nc, st);
            }
            return;
        }

#if !defined(__HIPCC__)
        if (gemm_tc && sm80 && ncols >= 2 && total_rows >= 1024 && (total_rows & 15) == 0) {
            if (is_q4)
                poly_launch_pdl(gemm_tc_kernel<true>, dim3((unsigned) (total_rows / 16)), dim3(128), 0, st, segs,
                                xqp_ptr, xd_in, n_in, ncols);
            else
                poly_launch_pdl(gemm_tc_kernel<false>, dim3((unsigned) (total_rows / 16)), dim3(128), 0, st, segs,
                                xqp_ptr, xd_in, n_in, ncols);
            check_kernel(is_q4 ? "gemm4_tc" : "gemm8_tc");
            return;
        }
#endif

        if (is_q4) {
            int v4 = q4_variant;
#if defined(__HIP_PLATFORM_AMD__)
            if (v4 == 0 && hip_rdna34) v4 = total_rows <= 640 ? 31 : 26;
#endif
            if (v4 == 0) v4 = 20;   // measured fastest on RTX 4090 D for N=2048 (4 warps/block, 1 row/warp, unroll 8; STRATA_DF2_GEMM=17 selects 2x2)
            auto run_q4 = [&](auto W_tag, auto R_tag, auto U_tag) {
                constexpr int W = decltype(W_tag)::value;
                constexpr int R = decltype(R_tag)::value;
                constexpr int U = decltype(U_tag)::value;
                const int warps = ((total_rows + 7) / 8) * (8 / R);
                const int grid = (warps + W - 1) / W;
                poly_launch_pdl(gemm4_rows_kernel<W, R, U>, dim3((unsigned) grid), dim3(W * 32), 0, st, segs, xqp_ptr,
                                xd_in, n_in, ncols);
            };
            using std::integral_constant;
            switch (v4) {
            case 26: run_q4(integral_constant<int, 2>{}, integral_constant<int, 2>{}, integral_constant<int, 1>{}); break;
            case 31: run_q4(integral_constant<int, 1>{}, integral_constant<int, 1>{}, integral_constant<int, 1>{}); break;
            case 20: run_q4(integral_constant<int, 4>{}, integral_constant<int, 1>{}, integral_constant<int, 8>{}); break;
            case 13: run_q4(integral_constant<int, 8>{}, integral_constant<int, 2>{}, integral_constant<int, 2>{}); break;
            case 10: run_q4(integral_constant<int, 4>{}, integral_constant<int, 4>{}, integral_constant<int, 2>{}); break;
            case 17:
            default: run_q4(integral_constant<int, 2>{}, integral_constant<int, 2>{}, integral_constant<int, 2>{}); break;
            }
            check_kernel("gemm4_rows");
            return;
        }

        // Q8_0 tuned rows-per-warp table (matches strata dflash2.cu: 20 <=1024, 13 <=3072, 10 >=12000, else 4x8)
        auto run_q8 = [&](auto W_tag, auto R_tag, auto U_tag) {
            constexpr int W = decltype(W_tag)::value;
            constexpr int R = decltype(R_tag)::value;
            constexpr int U = decltype(U_tag)::value;
            const int warps = ((total_rows + 7) / 8) * (8 / R);
            const int grid = (warps + W - 1) / W;
            poly_launch_pdl(gemm8_rows_kernel<W, R, U>, dim3((unsigned) grid), dim3(W * 32), 0, st, segs, xqp_ptr,
                            xd_in, n_in, ncols);
        };
        using std::integral_constant;
        if (q8_tune == 17) {
            run_q8(integral_constant<int, 2>{}, integral_constant<int, 2>{}, integral_constant<int, 2>{});
        } else if (total_rows <= 1024) {
            run_q8(integral_constant<int, 4>{}, integral_constant<int, 1>{}, integral_constant<int, 8>{});
        } else if (total_rows <= 3072) {
            run_q8(integral_constant<int, 8>{}, integral_constant<int, 2>{}, integral_constant<int, 2>{});
        } else {
            run_q8(integral_constant<int, 4>{}, integral_constant<int, 4>{}, integral_constant<int, 2>{});
        }
        check_kernel("gemm8_rows");
    }

    void launch_attention_for(int layer_idx, const SlotRing& sr, const float* qn_in, const float* kblk_in,
                              const float* v_in, const int32_t* pos_dev, const int32_t* epoch_dev, float* part_buf,
                              float* ao_out, uint8_t* xqp_out, float* xdp_out, cudaStream_t st, int n_spec = 0) {
        const int gqa = cfg.num_heads / cfg.num_kv_heads;
        const int q_tiles = (gqa + 3) / 4;
        const int n_tiles = cfg.num_kv_heads * q_tiles;
        const int win = cfg.use_sliding_window ? cfg.sliding_window : 0;
        const int causal = cfg.is_causal ? 1 : 0;
        const int B = cfg.block_size;

#if defined(__HIP_PLATFORM_AMD__)
        if (hip_wmma) {
            attn_part_wmma_gfx11_kernel<<<dim3(n_tiles, kMaxAttnChunks), 128, 0, st>>>(
                qn_in, sr.kring[layer_idx], sr.vring[layer_idx], kblk_in, v_in, pos_dev, kRing, win, cfg.num_heads,
                cfg.num_kv_heads, q_tiles, B, causal, part_buf, sr.tag, epoch_dev,
                n_spec > 0 ? spec_k_f[layer_idx] : (const float*) nullptr,
                n_spec > 0 ? spec_v_f[layer_idx] : (const float*) nullptr, n_spec);
            check_kernel("attn_part_wmma_gfx11");
        } else
#elif !defined(__HIPCC__)
        if (attn_tc) {
            if (kv_bf16) {
                poly_launch_pdl(attn_part_tc_kernel<true>, dim3((unsigned) n_tiles, (unsigned) kMaxAttnChunks),
                                dim3(128), 0, st, qn_in, (const void*) sr.kring_b[layer_idx],
                                (const void*) sr.vring_b[layer_idx], kblk_in, v_in, pos_dev, kRing, win, cfg.num_heads,
                                cfg.num_kv_heads, q_tiles, B, causal, part_buf, sr.tag, epoch_dev,
                                n_spec > 0 ? (const uint16_t*) spec_k_b[layer_idx] : (const uint16_t*) nullptr,
                                n_spec > 0 ? (const uint16_t*) spec_v_b[layer_idx] : (const uint16_t*) nullptr, n_spec);
            } else {
                poly_launch_pdl(attn_part_tc_kernel<false>, dim3((unsigned) n_tiles, (unsigned) kMaxAttnChunks),
                                dim3(128), 0, st, qn_in, (const void*) sr.kring[layer_idx],
                                (const void*) sr.vring[layer_idx], kblk_in, v_in, pos_dev, kRing, win, cfg.num_heads,
                                cfg.num_kv_heads, q_tiles, B, causal, part_buf, sr.tag, epoch_dev,
                                n_spec > 0 ? (const uint16_t*) spec_k_b[layer_idx] : (const uint16_t*) nullptr,
                                n_spec > 0 ? (const uint16_t*) spec_v_b[layer_idx] : (const uint16_t*) nullptr, n_spec);
            }
            check_kernel("attn_part_tc");
        } else
#endif
        {
            poly_launch_pdl(attn_part_f32_kernel, dim3((unsigned) n_tiles, (unsigned) kMaxAttnChunks), dim3(128), 0, st,
                            qn_in, sr.kring[layer_idx], sr.vring[layer_idx], kblk_in, v_in, pos_dev, kRing, win,
                            cfg.num_heads, cfg.num_kv_heads, q_tiles, B, causal, part_buf, sr.tag, epoch_dev,
                            n_spec > 0 ? (const float*) spec_k_f[layer_idx] : (const float*) nullptr,
                            n_spec > 0 ? (const float*) spec_v_f[layer_idx] : (const float*) nullptr, n_spec);
            check_kernel("attn_part_f32");
        }

        const bool bf16 = (wquant == WeightQuant::kBF16);
        poly_launch_pdl(attn_merge_kernel, dim3((unsigned) (n_tiles * 32)), dim3(kHd), 0, st, part_buf, pos_dev, win,
                        cfg.num_heads, cfg.num_kv_heads, q_tiles, B, bf16 ? ao_out : (float*) nullptr,
                        bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp_out),
                        bf16 ? (float*) nullptr : xdp_out);
        check_kernel("attn_merge");
    }

    void launch_attention(int layer_idx, cudaStream_t st, int n_spec = 0) {
        const SlotRing& sr = ring_of(active_slot);
        launch_attention_for(layer_idx, sr, qn, kblk, v, d_meta + 17, d_meta + 18, part, ao, xqp, xdp, st, n_spec);
    }

    bool record_context_kv_for(const SlotRing& sr, int n, const float* h_in, const uint8_t* xq_in, const float* xd_in,
                               const int32_t* pos, const float* rt, float* kc_buf, float* vc_buf, cudaStream_t st,
                               std::string& err, const int32_t* epoch_ptr = nullptr, bool allow_fork_ev = true) {
        try {
            const int32_t* ep = epoch_ptr ? epoch_ptr : (d_meta + 18);
            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerWeights& L = layers[(size_t) l];
                const MatSlot* ms[2] = {&L.k_proj, &L.v_proj};
                float* os[2] = {kc_buf, vc_buf};
                launch_gemm(ms, os, 2, h_in, xq_in, xd_in, n, st);
                if (kv_bf16) {
                    poly_launch_pdl(kv_ring_bf16_kernel, dim3((unsigned) n, (unsigned) cfg.num_kv_heads), dim3(kHd), 0,
                                    st, kc_buf, vc_buf, L.k_norm, pos, rt, sr.kring_b[l], sr.vring_b[l], kRing,
                                    cfg.num_kv_heads, cfg.rms_norm_eps, l == 0 ? sr.tag : (int64_t*) nullptr, ep);
                } else {
                    poly_launch_pdl(kv_ring_kernel, dim3((unsigned) n, (unsigned) cfg.num_kv_heads), dim3(kHd), 0, st,
                                    kc_buf, vc_buf, L.k_norm, pos, rt, sr.kring[l], sr.vring[l], kRing,
                                    cfg.num_kv_heads, cfg.rms_norm_eps, l == 0 ? sr.tag : (int64_t*) nullptr, ep);
                }
                check_kernel("kv_ring");
                if (allow_fork_ev && fork_active) cudaEventRecord(ev_ctx[l], st);
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return true;
    }

    bool record_context_kv(int n, const float* h_in, const uint8_t* xq_in, const float* xd_in, const int32_t* pos,
                           const float* rt, float* kc_buf, float* vc_buf, cudaStream_t st, std::string& err,
                           const int32_t* epoch_ptr = nullptr, bool allow_fork_ev = true) {
        const SlotRing& sr = ring_of(active_slot);
        return record_context_kv_for(sr, n, h_in, xq_in, xd_in, pos, rt, kc_buf, vc_buf, st, err, epoch_ptr,
                                     allow_fork_ev);
    }

    bool record_context(const float* taps, int n, cudaStream_t st, std::string& err, bool do_rope,
                        const int32_t* meta_dev = nullptr, bool allow_fork_ev = true) {
        try {
            const int32_t* md = meta_dev ? meta_dev : d_meta;
            const int tap_n = (int) cfg.tap_layers.size() * cfg.hidden_size;
            const bool bf16 = (wquant == WeightQuant::kBF16);
            if (do_rope) {
                poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) n), dim3(64), 0, st, md + 0, n, rope_inv,
                                rt_ctx);
                check_kernel("rope_table_ctx");
            }
            if (!bf16) {
                poly_launch_pdl(quant_rows_kernel, dim3((unsigned) ((tap_n / 32 + 7) / 8), (unsigned) n), dim3(256), 0,
                                st, taps, tap_n, reinterpret_cast<int8_t*>(xqc), xdc);
                check_kernel("quant_rows_ctx");
            }
            const MatSlot* fcm[1] = {&fc_w};
            float* fco[1] = {fcy};
            launch_gemm(fcm, fco, 1, taps, xqc, xdc, n, st);
            poly_launch_pdl(rms_quant_kernel, dim3((unsigned) n), dim3(256), 0, st, fcy, hidden_norm,
                            bf16 ? hctx : (float*) nullptr, cfg.hidden_size, cfg.rms_norm_eps,
                            bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqc),
                            bf16 ? (float*) nullptr : xdc);
            check_kernel("rms_quant_ctx");
            return record_context_kv(n, hctx, xqc, xdc, md + 0, rt_ctx, kc, vc, st, err, md + 18, allow_fork_ev);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

    bool record_context_early(const float* taps, int n, cudaStream_t st, std::string& err) {
        copy_i32_kernel<<<1, 32, 0, st>>>(d_meta_early, m_meta_early, 32);
        check_kernel("copy_meta_early");
        return record_context(taps, n, st, err, true, d_meta_early, false);
    }

    bool record_block(cudaStream_t st, std::string& err, bool do_rope, bool wait_ctx,
                      bool save_spec_kv = false, int n_spec = 0) {
        try {
            const int B = cfg.block_size;
            const int N = cfg.hidden_size;
            const int I = cfg.intermediate_size;
            const int G = cfg.conv_group_size;
            const int dyn_stride = 2 * cfg.conv_kernel_size * (N / G);
            const int dyn_half = cfg.conv_kernel_size * (N / G);
            const bool bf16 = (wquant == WeightQuant::kBF16);

            if (do_rope) {
                poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) B), dim3(64), 0, st, d_meta + 8, B, rope_inv,
                                rt_blk);
                check_kernel("rope_table_blk");
            }

            // Fill block input embeddings h[0..B-1]
            if (embed_kind == EmbedKind::kDeviceBuf) {
                poly_launch_pdl(embed_gather_kernel, dim3((unsigned) ((N + 255) / 256), (unsigned) B), dim3(256), 0, st,
                                static_cast<const uint8_t*>(tok_embd_dev), tok_embd_type, tok_embd_vocab, d_meta + 24,
                                N, h);
                check_kernel("embed_gather");
            } else if (embed_kind == EmbedKind::kCallback) {
                embed_fn(d_meta + 24, B, h, st);
            } else if (embed_kind == EmbedKind::kHostFn) {
                poly_launch_pdl(host_embed_fill_kernel, dim3((unsigned) ((N + 255) / 256)), dim3(256), 0, st,
                                m_anchor_emb, mask_emb_dev, h, N, B);
                check_kernel("host_embed_fill");
            } else {
                err = "dflash2_poly: embedding not bound";
                return false;
            }

            // Layer 0 input RMSNorm
            poly_launch_pdl(rms_quant_kernel, dim3((unsigned) B), dim3(256), 0, st, h, layers[0].input_norm, xn, N,
                            cfg.rms_norm_eps, bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp),
                            bf16 ? (float*) nullptr : xdp);
            check_kernel("rms_quant_l0");

            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerWeights& L = layers[(size_t) l];
                // 1. Attention dynamic conv prepare
                {
                    const MatSlot* m[1] = {&L.attn_conv_proj};
                    float* y[1] = {dyn};
                    launch_gemm(m, y, 1, xn, xqp, xdp, B, st);
                }
                poly_launch_pdl(conv_quant_kernel, dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) B), dim3(256), 0, st,
                                xn, dyn, dyn_stride, L.attn_conv_base, N, G, bf16 ? xc : (float*) nullptr,
                                bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp),
                                bf16 ? (float*) nullptr : xdp, 0);
                check_kernel("conv_quant_attn");

                // 2. Q, K, V fused projection
                {
                    const MatSlot* m[3] = {&L.q_proj, &L.k_proj, &L.v_proj};
                    float* y[3] = {q, k, v};
                    launch_gemm(m, y, 3, xc, xqp, xdp, B, st);
                }

                // 3. Q/K norm + RoPE
                poly_launch_pdl(norm_rope_qk_kernel, dim3((unsigned) B, (unsigned) (cfg.num_heads + cfg.num_kv_heads)),
                                dim3(kHd), 0, st, q, k, L.q_norm, L.k_norm, rt_blk, qn, kblk, cfg.num_heads,
                                cfg.num_kv_heads, cfg.rms_norm_eps);
                check_kernel("norm_rope_qk");

                // 3b. Wave 2A: stash Block 1's first (B - 1) K/V rows in 70 KB scratch for zero-pollution chained Block 2
                if (save_spec_kv && B > 1) {
                    const int cnt = (B - 1) * cfg.num_kv_heads * kHd;
                    const unsigned blks = (unsigned) ((cnt + 255) / 256);
#if !defined(__HIPCC__)
                    if (attn_tc && spec_k_b[l] != nullptr) {
                        poly_launch_pdl(save_spec_kv_bf16_kernel, dim3(blks), dim3(256), 0, st,
                                        kblk, v, spec_k_b[l], spec_v_b[l], cnt);
                        check_kernel("save_spec_kv_bf16");
                    } else
#endif
                    if (spec_k_f[l] != nullptr) {
                        poly_launch_pdl(save_spec_kv_f32_kernel, dim3(blks), dim3(256), 0, st,
                                        kblk, v, spec_k_f[l], spec_v_f[l], cnt);
                        check_kernel("save_spec_kv_f32");
                    }
                }

                // 4. Synchronize with forked context update for this layer, then GQA attention
                if (wait_ctx && fork_active) cudaStreamWaitEvent(st, ev_ctx[l], 0);
                launch_attention(l, st, n_spec);

                // 5. O projection
                {
                    const MatSlot* m[1] = {&L.o_proj};
                    float* y[1] = {o};
                    launch_gemm(m, y, 1, ao, xqp, xdp, B, st);
                }

                // 6. Attention conv finish + residual + post_attention_layernorm
                poly_launch_pdl(conv_rms_quant_kernel, dim3((unsigned) B), dim3(1024), 0, st, o, dyn + dyn_half,
                                dyn_stride, L.attn_conv_base + 2 * N, h, L.post_attn_norm, xn, N, G, cfg.rms_norm_eps,
                                bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp),
                                bf16 ? (float*) nullptr : xdp, 0);
                check_kernel("conv_rms_quant_attn");

                // 7. MLP dynamic conv prepare
                {
                    const MatSlot* m[1] = {&L.mlp_conv_proj};
                    float* y[1] = {dyn};
                    launch_gemm(m, y, 1, xn, xqp, xdp, B, st);
                }
                poly_launch_pdl(conv_quant_kernel, dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) B), dim3(256), 0, st,
                                xn, dyn, dyn_stride, L.mlp_conv_base, N, G, bf16 ? xc : (float*) nullptr,
                                bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp),
                                bf16 ? (float*) nullptr : xdp, 0);
                check_kernel("conv_quant_mlp");

                // 8. Gate + Up fused projection
                {
                    const MatSlot* m[2] = {&L.gate_proj, &L.up_proj};
                    float* y[2] = {gate, up};
                    launch_gemm(m, y, 2, xc, xqp, xdp, B, st);
                }

                // 9. SwiGLU
                poly_launch_pdl(swiglu_quant_kernel, dim3((unsigned) ((I / 32 + 7) / 8), (unsigned) B), dim3(256), 0,
                                st, gate, up, I, bf16 ? swi : (float*) nullptr,
                                bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp),
                                bf16 ? (float*) nullptr : xdp);
                check_kernel("swiglu_quant");

                // 10. Down projection
                {
                    const MatSlot* m[1] = {&L.down_proj};
                    float* y[1] = {mlp};
                    launch_gemm(m, y, 1, swi, xqp, xdp, B, st);
                }

                // 11. MLP conv finish + residual + next layer input_norm (or final norm -> fn)
                const float* next_gamma = (l + 1 < cfg.num_layers) ? layers[(size_t) (l + 1)].input_norm : final_norm;
                float* next_out = (l + 1 < cfg.num_layers) ? xn : fn;
                const bool quant_next = (!bf16) && (l + 1 < cfg.num_layers);
                poly_launch_pdl(conv_rms_quant_kernel, dim3((unsigned) B), dim3(1024), 0, st, mlp, dyn + dyn_half,
                                dyn_stride, L.mlp_conv_base + 2 * N, h, next_gamma, next_out, N, G, cfg.rms_norm_eps,
                                quant_next ? reinterpret_cast<int8_t*>(xqp) : (int8_t*) nullptr,
                                quant_next ? xdp : (float*) nullptr, 0);
                check_kernel("conv_rms_quant_mlp");
            }

            // ---- LM head + candidate selector over rows 1..ndraft ----
            const float* mask_rows = fn + N;
            if (!bf16) {
                poly_launch_pdl(quant_rows_kernel, dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) ndraft), dim3(256), 0,
                                st, mask_rows, N, reinterpret_cast<int8_t*>(xqp), xdp);
                check_kernel("quant_rows_sel");
            }

            // Overlap selector hidden_projection on cs2 beside the heavy LM head + topk on cs
            const bool hs_fork = fork_active && cs2 != nullptr && ev_hs[0] != nullptr;
            if (hs_fork) {
                cudaEventRecord(ev_hs[0], st);
                cudaStreamWaitEvent(cs2, ev_hs[0], 0);
                const MatSlot* m[1] = {&sel_proj_w};
                float* y[1] = {hsel};
                launch_gemm(m, y, 1, mask_rows, xqp, xdp, ndraft, cs2);
                cudaEventRecord(ev_hs[1], cs2);
            }

            // Target LM head (opt-in universal 2-bit shortlist + exact rescoring, planar Q4_0 draft head, or native)
            if (head_timing && ev_head_a) cudaEventRecord(ev_head_a, st);
            if (screen_table != nullptr) {
                kernels::native_quantize_q8_1(mask_rows, xq_head, N, ndraft, st);
                draft_head_screen_topk(screen_table, head_w, head_type, xq_head, mask_rows, N, n_dvocab, ndraft, kTopK,
                                       head_scale, dvocab, screen_scratch, topval, toptok, st);
            } else if (q4_head != nullptr && fused_topk && N <= 2048 && ndraft <= 8) {
                const int max_b = std::min<int>(kMaxTopBlocks, std::max<int>(1, (int) ((n_dvocab + 255) / 256)));
                int n_blocks = max_b;
                if (sm_count > 0 && sm_count <= max_b) {
                    n_blocks = (max_b / sm_count) * sm_count;
                }
                float* cval = reinterpret_cast<float*>(topscratch);
                int32_t* cidx = reinterpret_cast<int32_t*>(topscratch + (size_t) ndraft * (size_t) n_blocks * kTopK);
                q4_draft_head_gemv_topk(q4_head, mask_rows, q4_act, cval, cidx, N, n_dvocab, ndraft, n_blocks,
                                        head_scale, st);
                poly_launch_pdl(topk_merge_kernel, dim3((unsigned) ndraft), dim3(256), 0, st, cval, cidx, dvocab,
                                n_blocks, topval, toptok);
                check_kernel("topk_merge");
            } else {
                if (q4_head != nullptr) {
                    q4_draft_head_gemv(q4_head, mask_rows, q4_act, logits, N, n_dvocab, ndraft, head_scale, st);
                } else {
                    if (head_type == 0u) {
                        gemv_f32(static_cast<const float*>(head_w), mask_rows, logits, N, (int) n_dvocab, (int) n_dvocab,
                                 ndraft, st);
                    } else if (head_type == 30u) {
                        gemv_bf16(static_cast<const uint16_t*>(head_w), mask_rows, logits, N, (int) n_dvocab,
                                  (int) n_dvocab, ndraft, st);
                    } else {
                        kernels::native_quantize_q8_1(mask_rows, xq_head, N, ndraft, st);
                        static const int il_env = [] {
                            const char* e = std::getenv("STRATA_POLY_DF2_HEAD_IL");
                            if (!e || !*e) return -1;
                            return e[0] == '0' ? 0 : 1;
                        }();
                        // Measured on RTX 4090 D: direct native_mmvq is ~30-34 us faster than native_mmvq_il on Q6_K (type 14).
                        const bool il_on = (il_env >= 0) ? (il_env != 0) : (head_type != 14u);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
                        static const bool head_mma_on = [] {
                            const char* e = std::getenv("STRATA_POLY_DF2_HEAD_MMA");
                            return !(e && e[0] == '0');
                        }();
                        if (head_mma_on && wide_mmvq::enabled() &&
                            wide_mmvq::run((int) head_type, head_w, xq_head, logits, N, (int) n_dvocab, ndraft, st)) {
                            // Fast INT8 TC MMA Q6_K/Q5_K/Q4_K/Q8_0 draft head (~2.1x faster than native_mmvq at ndraft=7)
                        } else
#endif
#if defined(STRATA_POLY_HIP_F16_WMMA)
                        if (head_type == 14u &&
                            hip_q6k_head_mul(head_w, xq_head, logits, N, (int) n_dvocab, ndraft, st)) {
                            // gfx1151 1-pass Q6_K LM head (Wave32 GEMV n<=2, INT8 WMMA n=3..64)
                        } else
#endif
                        if (il_on && kernels::native_mmvq_il_supported((int) head_type, ndraft, (int) n_dvocab)) {
                            kernels::native_q8_1_interleave(xq_head, xil_head, N, ndraft, st);
                            kernels::native_mmvq_il((int) head_type, head_w, xq_head, xil_head, logits, N, (int) n_dvocab,
                                                    ndraft, st);
                        } else {
                            kernels::native_mmvq((int) head_type, head_w, xq_head, logits, N, (int) n_dvocab, ndraft, st);
                        }
                    }
                    if (head_scale != 1.0f) axpy(logits, head_scale, logits, (int) (ndraft * n_dvocab), false, st);
                }

                // Top-16 per draft row
                float* cval = reinterpret_cast<float*>(topscratch);
                int32_t* cidx = reinterpret_cast<int32_t*>(topscratch + (size_t) ndraft * kTopBlocks * kTopK);
                poly_launch_pdl(topk_part_kernel, dim3((unsigned) ndraft, (unsigned) kTopBlocks), dim3(256), 0, st,
                                logits, (int) n_dvocab, cval, cidx);
                check_kernel("topk_part");
                poly_launch_pdl(topk_merge_kernel, dim3((unsigned) ndraft), dim3(256), 0, st, cval, cidx, dvocab,
                                kTopBlocks, topval, toptok);
                check_kernel("topk_merge");
            }
            if (head_timing && ev_head_b) cudaEventRecord(ev_head_b, st);

            if (hs_fork) {
                cudaStreamWaitEvent(st, ev_hs[1], 0);
            } else {
                const MatSlot* m[1] = {&sel_proj_w};
                float* y[1] = {hsel};
                launch_gemm(m, y, 1, mask_rows, xqp, xdp, ndraft, st);
            }

            if (tree_on && d_tree != nullptr) {
                if (cb_q4) {
                    poly_launch_pdl(select_tree_kernel<true>, dim3(1), dim3(256), 0, st, hsel, topval, toptok, pred_cb,
                                    succ_cb, cfg.selector_rank, ndraft, cfg.vocab_size, cfg.output_multiplier,
                                    cfg.logit_softcap, d_meta + 16, out_tok, out_prob, d_meta + 19, out_q_ids, out_q_p,
                                    d_tree, tree_temp, tree_decay, tree_width);
                } else {
                    poly_launch_pdl(select_tree_kernel<false>, dim3(1), dim3(256), 0, st, hsel, topval, toptok, pred_cb,
                                    succ_cb, cfg.selector_rank, ndraft, cfg.vocab_size, cfg.output_multiplier,
                                    cfg.logit_softcap, d_meta + 16, out_tok, out_prob, d_meta + 19, out_q_ids, out_q_p,
                                    d_tree, tree_temp, tree_decay, tree_width);
                }
            } else if (cb_q4) {
                poly_launch_pdl(select_kernel<true>, dim3(1), dim3(256), 0, st, hsel, topval, toptok, pred_cb, succ_cb,
                                cfg.selector_rank, ndraft, cfg.vocab_size, cfg.output_multiplier, cfg.logit_softcap,
                                d_meta + 16, out_tok, out_prob, d_meta + 19, out_q_ids, out_q_p);
            } else {
                poly_launch_pdl(select_kernel<false>, dim3(1), dim3(256), 0, st, hsel, topval, toptok, pred_cb, succ_cb,
                                cfg.selector_rank, ndraft, cfg.vocab_size, cfg.output_multiplier, cfg.logit_softcap,
                                d_meta + 16, out_tok, out_prob, d_meta + 19, out_q_ids, out_q_p);
            }
            check_kernel("select");
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return true;
    }

    bool record_round(const float* taps, int n_new, cudaStream_t st, std::string& err) {
        copy_i32_kernel<<<1, 32, 0, st>>>(d_meta, m_meta, 32);
        check_kernel("copy_meta");
        if (n_new > 0) {
            // Compute both context [0..7] and block [8..15] RoPE tables in one launch before forking
            poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) (2 * kMaxRows)), dim3(64), 0, st, d_meta,
                            2 * kMaxRows, rope_inv, rt_ctx);
            check_kernel("rope_table_both");
            fork_active = fork_default && cs2 != nullptr;
            if (fork_active) {
                cudaEventRecord(ev_fork, st);
                cudaStreamWaitEvent(cs2, ev_fork, 0);
            }
            bool ok = record_context(taps, n_new, fork_active ? cs2 : st, err, false);
            if (fork_active) cudaEventRecord(ev_join, cs2);
            if (ok) ok = record_block(st, err, false, true, chain_on && !tree_on && cfg.block_size >= 2, 0);
            if (fork_active) cudaStreamWaitEvent(st, ev_join, 0);
            fork_active = false;
            return ok;
        } else {
            poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) cfg.block_size), dim3(64), 0, st, d_meta + 8,
                            cfg.block_size, rope_inv, rt_blk);
            check_kernel("rope_table_blk");
            fork_active = fork_default && cs2 != nullptr;
            bool ok = record_block(st, err, false, false, chain_on && !tree_on && cfg.block_size >= 2, 0);
            fork_active = false;
            return ok;
        }
    }

    bool record_round_mega(cudaStream_t st, std::string& err) {
        poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) cfg.block_size), dim3(64), 0, st, d_meta + 8,
                        cfg.block_size, rope_inv, rt_blk);
        check_kernel("rope_table_blk");
        fork_active = fork_default && cs2 != nullptr;
        bool ok = record_block(st, err, false, false, chain_on && !tree_on && cfg.block_size >= 2, 0);
        fork_active = false;
        return ok;
    }

    bool record_round_chain(cudaStream_t st, std::string& err) {
        copy_i32_kernel<<<1, 32, 0, st>>>(d_meta, m_meta, 32);
        check_kernel("copy_meta_chain");
        poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) cfg.block_size), dim3(64), 0, st, d_meta + 8,
                        cfg.block_size, rope_inv, rt_blk);
        check_kernel("rope_table_chain");
        fork_active = fork_default && cs2 != nullptr;
        bool ok = record_block(st, err, false, false, false, cfg.block_size - 1);
        fork_active = false;
        return ok;
    }

    bool capture_chain_graph(std::string& err) {
        if (exec_chain) return true;
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: cudaStreamBeginCapture(chain) failed";
            return false;
        }
        bool ok = false;
        {
            Df2PdlScope pdl(pdl_on);
            ok = record_round_chain(cs, err);
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&exec_chain, graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: chain graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(exec_chain, cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool capture_mega_graph(std::string& err) {
        if (exec_mega) return true;
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: cudaStreamBeginCapture(mega) failed";
            return false;
        }
        bool ok = false;
        {
            Df2PdlScope pdl(pdl_on);
            ok = record_round_mega(cs, err);
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&exec_mega, graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: mega graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(exec_mega, cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool capture_graph(int n_new, const float* taps, std::string& err) {
        if (exec[n_new]) return true;
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: cudaStreamBeginCapture failed";
            return false;
        }
        bool ok = false;
        {
            Df2PdlScope pdl(pdl_on);
            ok = record_round(taps, n_new, cs, err);
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&exec[n_new], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(exec[n_new], cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool capture_early_graph(int n, const float* taps, std::string& err) {
        if (n < 1 || n > kLandingRows) return false;
        if (exec_ctx[n]) return true;
        if (cudaStreamBeginCapture(early, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: cudaStreamBeginCapture(early) failed";
            return false;
        }
        bool ok = false;
        {
            Df2PdlScope pdl(pdl_on);
            ok = record_context_early(taps, n, early, err);
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(early, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&exec_ctx[n], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: early commit graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        const cudaError_t ue = cudaGraphUpload(exec_ctx[n], early);
        const cudaError_t se = cudaStreamSynchronize(early);
        if (ue != cudaSuccess || se != cudaSuccess) {
            cudaGraphExecDestroy(exec_ctx[n]);
            exec_ctx[n] = nullptr;
            err = std::string("dflash2_poly: early commit graph upload failed: ") +
                  cudaGetErrorString(ue != cudaSuccess ? ue : se);
            return false;
        }
        return true;
    }

    bool ensure_ctx_batch() {
        if (ctx_batch) return true;
        auto* cb = new CtxBatch();
        constexpr int B = CtxBatch::kB;
        const size_t N = (size_t) cfg.hidden_size;
        const size_t tap_n = std::max<size_t>(cfg.tap_layers.size(), 1) * N;
        auto dev = [&](auto** p, size_t cnt) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
            return cudaMalloc((void**) p, cnt * sizeof(T)) == cudaSuccess;
        };
        const bool ok = dev(&cb->pos, B) && dev(&cb->rt, (size_t) B * 128) &&
                        dev(&cb->xqc, (size_t) B * tap_n + 4096) && dev(&cb->xdc, (size_t) B * (tap_n / 32) + 64) &&
                        dev(&cb->fcy, (size_t) B * N) && dev(&cb->hctx, (size_t) B * N) &&
                        dev(&cb->kc, (size_t) B * cfg.num_kv_heads * kHd) &&
                        dev(&cb->vc, (size_t) B * cfg.num_kv_heads * kHd);
        if (!ok) {
            (void) cudaGetLastError();
            ctx_batch = cb;
            free_ctx_batch();
            return false;
        }
        ctx_batch = cb;
        return true;
    }
};

// ============================================================================
// Public DFlash2Drafter implementation
// ============================================================================

DFlash2Drafter::DFlash2Drafter() : impl_(new Impl()) {}
DFlash2Drafter::~DFlash2Drafter() {
    if (impl_ && (impl_->timing || impl_->head_timing) && rounds > 0) {
        std::fprintf(stderr,
                     "dflash2_poly: timing (%lld rounds): avg draft=%.3f ms, gpu=%.3f ms, head=%.3f ms "
                     "(screen=%d, q4=%d, graphs=%d, n_dvocab=%lld)\n",
                     (long long) rounds, ms_draft / (double) rounds, ms_gpu / (double) rounds,
                     ms_head / (double) rounds, impl_->screen_table ? 1 : 0, impl_->q4_head ? 1 : 0,
                     impl_->graphs_on ? 1 : 0, (long long) impl_->n_dvocab);
    }
    delete impl_;
}

bool DFlash2Drafter::validate_taps(int target_n_layer, std::string& err) const {
    if (!impl_ || impl_->cfg.tap_layers.empty()) {
        err = "dflash2_poly: tap_layers is empty";
        return false;
    }
    for (size_t i = 0; i < impl_->cfg.tap_layers.size(); ++i) {
        const int t = impl_->cfg.tap_layers[i];
        if (t < 0 || (target_n_layer > 0 && t >= target_n_layer)) {
            err = "dflash2_poly: tap layer " + std::to_string(t) + " out of range [0, " +
                  std::to_string(target_n_layer) + ")";
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            if (impl_->cfg.tap_layers[j] == t) {
                err = "dflash2_poly: duplicate tap layer " + std::to_string(t);
                return false;
            }
        }
    }
    return true;
}

bool DFlash2Drafter::load(const std::string& path, int device, std::string& err, const LoadOptions& opts) {
    impl_->release_all();
    namespace fs = std::filesystem;
    std::string cfg_path, st_path;
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        cfg_path = (fs::path(path) / "config.json").string();
        st_path = (fs::path(path) / "model.safetensors").string();
    } else {
        st_path = path;
        cfg_path = (fs::path(path).parent_path() / "config.json").string();
    }

    // 1. Parse config.json
    std::string cfg_text;
    {
        std::ifstream f(cfg_path, std::ios::binary);
        if (!f) {
            err = "dflash2_poly: cannot open " + cfg_path;
            return false;
        }
        cfg_text.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    JsonVal jcfg;
    std::string jerr;
    if (!JsonParser(cfg_text).parse(jcfg, jerr) || jcfg.type != JsonVal::kObj) {
        err = "dflash2_poly: malformed " + cfg_path + " (" + jerr + ")";
        return false;
    }

    Config& C = impl_->cfg;
    C = Config{};
    auto get_i = [&](const JsonVal& obj, const char* k, int def) -> int {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? (int) v->i64 : def;
    };
    auto get_i64 = [&](const JsonVal& obj, const char* k, int64_t def) -> int64_t {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? v->i64 : def;
    };
    auto get_f = [&](const JsonVal& obj, const char* k, float def) -> float {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? (float) v->num : def;
    };
    auto get_d = [&](const JsonVal& obj, const char* k, double def) -> double {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? v->num : def;
    };
    auto get_b = [&](const JsonVal& obj, const char* k, bool def) -> bool {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kBool) ? v->b : def;
    };

    C.hidden_size = get_i(jcfg, "hidden_size", 0);
    C.num_layers = get_i(jcfg, "num_hidden_layers", 0);
    C.num_heads = get_i(jcfg, "num_attention_heads", 0);
    C.num_kv_heads = get_i(jcfg, "num_key_value_heads", 0);
    C.head_dim = get_i(jcfg, "head_dim", 128);
    C.intermediate_size = get_i(jcfg, "intermediate_size", 0);
    C.vocab_size = get_i64(jcfg, "draft_vocab_size", get_i64(jcfg, "vocab_size", 0));
    C.block_size = get_i(jcfg, "block_size", 8);
    C.sliding_window = get_i(jcfg, "sliding_window", 2048);
    C.use_sliding_window = get_b(jcfg, "use_sliding_window", true);
    C.is_causal = get_b(jcfg, "is_causal", false);
    C.use_gemma_norm = get_b(jcfg, "use_gemma_norm", false);
    C.rms_norm_eps = get_f(jcfg, "rms_norm_eps", 1e-6f);
    double rope_theta_d = get_d(jcfg, "rope_theta", 10000.0);
    if (const JsonVal* rs = jcfg.get("rope_scaling")) rope_theta_d = get_d(*rs, "rope_theta", rope_theta_d);
    if (const JsonVal* rp = jcfg.get("rope_parameters")) rope_theta_d = get_d(*rp, "rope_theta", rope_theta_d);
    C.rope_theta = (float) rope_theta_d;

    if (opts.ring_window_fallback && !C.use_sliding_window) {
        C.use_sliding_window = true;
        C.sliding_window = kRing - 16;
        std::fprintf(stderr,
                     "strata-poly: dflash2_poly: config has use_sliding_window=false; enabling bounded %d-token "
                     "drafter ring fallback (target remains full-context lossless)\n",
                     C.sliding_window);
    }

    const JsonVal* dc = jcfg.get("dflash_config");
    if (!dc || dc->type != JsonVal::kObj) {
        err = "dflash2_poly: config.json missing dflash_config object";
        return false;
    }
    C.block_size = get_i(*dc, "block_size", C.block_size);
    C.mask_token_id = get_i(*dc, "mask_token_id", -1);
    C.conv_kernel_size = get_i(*dc, "conv_kernel_size", 2);
    C.conv_group_size = get_i(*dc, "conv_group_size", 16);
    C.selector_rank = get_i(*dc, "selector_rank", 256);
    C.selector_top_k = get_i(*dc, "selector_top_k", 16);
    C.output_multiplier = get_f(*dc, "output_multiplier", 1.0f);
    C.logit_softcap = get_f(*dc, "final_logit_softcapping", 0.0f);
    if (const JsonVal* tl = dc->get("target_layer_ids"); tl && tl->type == JsonVal::kArr) {
        for (const auto& x : tl->arr) {
            if (x.type != JsonVal::kNum) {
                err = "dflash2_poly: non-numeric entry in target_layer_ids";
                return false;
            }
            C.tap_layers.push_back((int) x.i64);
        }
    }

    // Strict config & tap bounds validation
    if (!validate_taps(opts.target_n_layer, err)) return false;
    if (opts.target_n_embd > 0 && C.hidden_size != opts.target_n_embd) {
        err = "dflash2_poly: hidden_size " + std::to_string(C.hidden_size) + " != target n_embd " +
              std::to_string(opts.target_n_embd);
        return false;
    }
    if (opts.target_n_vocab > 0 && C.vocab_size > opts.target_n_vocab) {
        err = "dflash2_poly: draft vocab " + std::to_string(C.vocab_size) + " > target n_vocab " +
              std::to_string(opts.target_n_vocab);
        return false;
    }
    if (C.hidden_size <= 0 || C.hidden_size % 512 != 0 || C.hidden_size > 3072 ||
        C.intermediate_size <= 0 || C.intermediate_size % 512 != 0 ||
        C.num_layers < 1 || C.num_layers > 8 || C.head_dim != kHd ||
        C.num_kv_heads < 1 || C.num_kv_heads > 16 || C.num_heads < C.num_kv_heads ||
        C.num_heads % C.num_kv_heads != 0 || (C.num_heads % 4) != 0 ||
        C.block_size < 2 || C.block_size > kMaxRows || C.conv_kernel_size != 2 ||
        C.conv_group_size <= 0 || C.hidden_size % C.conv_group_size != 0 ||
        ((2 * C.conv_kernel_size * (C.hidden_size / C.conv_group_size)) % 16) != 0 ||
        C.selector_rank != 256 || C.selector_top_k != kTopK ||
        (C.use_sliding_window && (C.sliding_window < C.block_size || C.sliding_window + 16 > kRing)) ||
        C.vocab_size <= 0 || C.mask_token_id < 0 || C.mask_token_id >= C.vocab_size) {
        err = "dflash2_poly: unsupported drafter geometry in " + cfg_path;
        return false;
    }

    // 2. Determine weight quantization mode
    WeightQuant wq = opts.quant;
    if (wq == WeightQuant::kAuto) {
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        // Q4_0 saves ~302 MiB VRAM vs Q8_0 (fitting +320 more GPU experts on 8 GB cards) and runs faster on CUDA;
        // target verification stays 100% lossless. Override with STRATA_POLY_DF2_QUANT=q8_0|bf16.
        wq = WeightQuant::kQ4_0;
#else
        wq = WeightQuant::kQ8_0;
#endif
        if (const char* e = std::getenv("STRATA_POLY_DF2_QUANT"); e && *e) {
            if (std::strcmp(e, "bf16") == 0 || std::strcmp(e, "BF16") == 0) wq = WeightQuant::kBF16;
            else if (std::strcmp(e, "q8_0") == 0 || std::strcmp(e, "Q8_0") == 0 || std::strcmp(e, "q8") == 0)
                wq = WeightQuant::kQ8_0;
            else if (std::strcmp(e, "q4_0") == 0 || std::strcmp(e, "Q4_0") == 0 || std::strcmp(e, "q4") == 0)
                wq = WeightQuant::kQ4_0;
        }
    }
    impl_->wquant = wq;
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    impl_->cb_q4 = true;
#else
    impl_->cb_q4 = opts.codebook_q4;
#endif
    if (const char* e = std::getenv("STRATA_POLY_DF2_CB_Q4"); e && *e) impl_->cb_q4 = (e[0] == '1');
    impl_->head_q4 = opts.head_q4;
    impl_->head_screen = !impl_->head_q4 && (opts.head_screen || draft_head_screen_enabled());

    // 3. Open model.safetensors & validate all tensor names/shapes
    SafeTensorsFile st;
    if (!st.open(st_path, err)) return false;

    const int N = C.hidden_size;
    const int I = C.intermediate_size;
    const int HQ = C.num_heads * kHd;
    const int KV = C.num_kv_heads * kHd;
    const int TAP_N = (int) C.tap_layers.size() * N;
    const int DYN_R = 2 * C.conv_kernel_size * (N / C.conv_group_size);
    const int R = C.selector_rank;

    struct PlanItem {
        std::string name;
        enum Kind { kMat, kNormF32, kBaseF32, kCodebook } kind;
        int64_t rows = 0, cols = 0;
        size_t dst_off = 0, dst_bytes = 0;
        bool gemma_add1 = false;
    };
    std::vector<PlanItem> plan;
    size_t blob_bytes = 0;
    size_t max_src_bytes = 0;

    auto add_item = [&](const std::string& name, PlanItem::Kind kind, int64_t rows, int64_t cols,
                        bool gemma_add1 = false) -> bool {
        const SafeTensorsFile::Entry* e = st.find(name);
        if (!e) {
            err = "dflash2_poly: missing tensor '" + name + "' in " + st_path;
            return false;
        }
        if (e->dtype != "BF16" && e->dtype != "F32") {
            err = "dflash2_poly: tensor '" + name + "' has unsupported dtype " + e->dtype;
            return false;
        }
        if (e->elements() != rows * cols) {
            err = "dflash2_poly: tensor '" + name + "' element count mismatch (got " + std::to_string(e->elements()) +
                  ", expected " + std::to_string(rows * cols) + ")";
            return false;
        }
        const size_t src_b = (size_t) (e->end - e->begin);
        max_src_bytes = std::max(max_src_bytes, src_b);

        size_t dst_b = 0;
        if (kind == PlanItem::kMat) {
            if (wq == WeightQuant::kBF16) dst_b = (size_t) rows * (size_t) cols * 2u;
            else if (wq == WeightQuant::kQ8_0) dst_b = (size_t) rows * (size_t) (cols / 32) * 34u;
            else dst_b = (size_t) rows * (size_t) (cols / 32) * 18u;
        } else if (kind == PlanItem::kNormF32 || kind == PlanItem::kBaseF32) {
            dst_b = (size_t) rows * (size_t) cols * 4u;
        } else {   // kCodebook
            dst_b = impl_->cb_q4 ? ((size_t) rows * (size_t) (cols / 32) * 18u) : ((size_t) rows * (size_t) cols * 2u);
        }
        blob_bytes = align256(blob_bytes);
        plan.push_back(PlanItem{name, kind, rows, cols, blob_bytes, dst_b, gemma_add1});
        blob_bytes += dst_b;
        return true;
    };

    const bool gn = C.use_gemma_norm;
    if (!add_item("fc.weight", PlanItem::kMat, N, TAP_N)) return false;
    if (!add_item("hidden_norm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
    if (!add_item("norm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
    if (!add_item("candidate_selector.hidden_projection.weight", PlanItem::kMat, R, N)) return false;
    if (!add_item("candidate_selector.predecessor_codebook", PlanItem::kCodebook, C.vocab_size, R)) return false;
    if (!add_item("candidate_selector.successor_codebook", PlanItem::kCodebook, C.vocab_size, R)) return false;

    for (int l = 0; l < C.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        if (!add_item(p + "input_layernorm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
        if (!add_item(p + "post_attention_layernorm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
        if (!add_item(p + "self_attn.q_norm.weight", PlanItem::kNormF32, 1, kHd, gn)) return false;
        if (!add_item(p + "self_attn.k_norm.weight", PlanItem::kNormF32, 1, kHd, gn)) return false;
        if (!add_item(p + "attention_conv.base_kernel", PlanItem::kBaseF32, 4, N)) return false;
        if (!add_item(p + "mlp_conv.base_kernel", PlanItem::kBaseF32, 4, N)) return false;
        if (!add_item(p + "attention_conv.kernel_projection.weight", PlanItem::kMat, DYN_R, N)) return false;
        if (!add_item(p + "mlp_conv.kernel_projection.weight", PlanItem::kMat, DYN_R, N)) return false;
        if (!add_item(p + "self_attn.q_proj.weight", PlanItem::kMat, HQ, N)) return false;
        if (!add_item(p + "self_attn.k_proj.weight", PlanItem::kMat, KV, N)) return false;
        if (!add_item(p + "self_attn.v_proj.weight", PlanItem::kMat, KV, N)) return false;
        if (!add_item(p + "self_attn.o_proj.weight", PlanItem::kMat, N, HQ)) return false;
        if (!add_item(p + "mlp.gate_proj.weight", PlanItem::kMat, I, N)) return false;
        if (!add_item(p + "mlp.up_proj.weight", PlanItem::kMat, I, N)) return false;
        if (!add_item(p + "mlp.down_proj.weight", PlanItem::kMat, N, I)) return false;
    }
    blob_bytes = align256(blob_bytes);

    // 4. Allocate device weight arena & convert/tile directly on GPU
    impl_->device = device;
    const OnDevice on_dev(device);
    impl_->sm80 = cuda_sm80_or_newer(device);
#if defined(__HIP_PLATFORM_AMD__)
    impl_->hip_wmma = hip_is_gfx11_wmma(device);
    if (const char* e = std::getenv("STRATA_DFLASH_WMMA"); e && e[0] == '0') impl_->hip_wmma = false;
    impl_->hip_wmma_gemm_min_cols = 9;
    if (const char* e = std::getenv("STRATA_POLY_DF2_HIP_WMMA_MIN_COLS"); e && *e) {
        const int v = std::atoi(e);
        if (v > 0) impl_->hip_wmma_gemm_min_cols = v;
    }
    impl_->hip_rdna34 = hip_is_rdna34(device);
    impl_->fork_default = false;
#else
    impl_->attn_tc = impl_->sm80;
    if (const char* e = std::getenv("STRATA_POLY_DF2_ATTN_TC"); e && e[0] == '0') impl_->attn_tc = false;
    impl_->kv_bf16 = impl_->attn_tc;
    if (const char* e = std::getenv("STRATA_POLY_DF2_KV_BF16"); e && e[0] == '0') impl_->kv_bf16 = false;
    impl_->gemm_tc = impl_->sm80;
    if (const char* e = std::getenv("STRATA_POLY_DF2_GEMM_TC"); e && *e) impl_->gemm_tc = (e[0] != '0');
    impl_->bf16_f32 = true;   // measured 20% faster than BF16 TC on ncols<=8 AND exact FP32 inputs (cos=1.000000)
    if (const char* e = std::getenv("STRATA_POLY_DF2_BF16_TC"); e && e[0] == '1') impl_->bf16_f32 = false;
    if (const char* e = std::getenv("STRATA_POLY_DF2_BF16_F32"); e && *e) impl_->bf16_f32 = (e[0] != '0');
    impl_->fork_default = true;
#endif
    if (const char* e = std::getenv("STRATA_POLY_DF2_FORK"); e && *e) impl_->fork_default = (e[0] == '1');
    if (const char* e = std::getenv("STRATA_DF2_GEMM"); e && *e) {
        const int v = std::atoi(e);
        if (v > 0) {
            impl_->q4_variant = v;
            impl_->q8_tune = v;
        }
    }
    if (const char* e = std::getenv("STRATA_POLY_DF2_GEMM4"); e && *e) impl_->q4_variant = std::atoi(e);
    {
        const char* e = std::getenv("STRATA_POLY_DF2_PDL");
#if !defined(__HIP_PLATFORM_AMD__)
        impl_->pdl_on = !(e && e[0] == '0');
#else
        impl_->pdl_on = false;
        (void) e;
#endif
    }
    {
        const char* e = std::getenv("STRATA_POLY_DF2_FUSED_TOPK");
#if !defined(__HIP_PLATFORM_AMD__)
        impl_->fused_topk = !(e && e[0] == '0');
#else
        impl_->fused_topk = (e && e[0] == '1');
#endif
    }
    impl_->sm_count = 0;
    if (cudaDeviceGetAttribute(&impl_->sm_count, cudaDevAttrMultiProcessorCount, impl_->device) != cudaSuccess) {
        (void) cudaGetLastError();
        impl_->sm_count = 0;
    }

    if (cudaMalloc((void**) &impl_->blob, blob_bytes) != cudaSuccess) {
        err = "dflash2_poly: failed allocating " + std::to_string(blob_bytes >> 20) + " MiB weight arena";
        impl_->release_all();
        return false;
    }
    impl_->vram += blob_bytes;

    uint8_t* tmp_dev = nullptr;
    if (cudaMalloc((void**) &tmp_dev, max_src_bytes) != cudaSuccess) {
        err = "dflash2_poly: failed allocating upload staging buffer";
        impl_->release_all();
        return false;
    }
    struct TmpGuard {
        uint8_t* p;
        ~TmpGuard() {
            if (p) cudaFree(p);
        }
    } tmp_guard{tmp_dev};

    std::ifstream sf(st_path, std::ios::binary);
    if (!sf) {
        err = "dflash2_poly: cannot reopen " + st_path;
        impl_->release_all();
        return false;
    }
    std::vector<uint8_t> hbuf;
    std::unordered_map<std::string, size_t> slot_off;
    for (const PlanItem& item : plan) {
        const SafeTensorsFile::Entry* e = st.find(item.name);
        if (!st.read_into(sf, *e, hbuf, err)) {
            impl_->release_all();
            return false;
        }
        const int64_t nel = item.rows * item.cols;
        uint8_t* dst = impl_->blob + item.dst_off;
        slot_off[item.name] = item.dst_off;

        if (item.kind == PlanItem::kNormF32 || item.kind == PlanItem::kBaseF32) {
            if (e->dtype == "F32") {
                if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
                if (item.gemma_add1) {
                    add_const_f32_kernel<<<(unsigned) ((nel + 255) / 256), 256>>>(reinterpret_cast<float*>(dst),
                                                                                  (size_t) nel, 1.0f);
                }
            } else {
                if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
                bf16_to_f32_kernel<<<(unsigned) ((nel + 255) / 256), 256>>>(
                    reinterpret_cast<const uint16_t*>(tmp_dev), reinterpret_cast<float*>(dst), (size_t) nel,
                    item.gemma_add1 ? 1.0f : 0.0f);
            }
        } else if (item.kind == PlanItem::kCodebook) {
            if (e->dtype != "BF16") {
                err = "dflash2_poly: codebook '" + item.name + "' must be BF16";
                impl_->release_all();
                return false;
            }
            if (!impl_->cb_q4) {
                if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
            } else {
                if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
                const int64_t nblk = nel / 32;
                bf16_to_q4_rows_kernel<<<(unsigned) ((nblk + 255) / 256), 256>>>(
                    reinterpret_cast<const uint16_t*>(tmp_dev), dst, nblk);
            }
        } else {   // kMat
            if (e->dtype != "BF16") {
                err = "dflash2_poly: matrix '" + item.name + "' must be BF16";
                impl_->release_all();
                return false;
            }
            if (wq == WeightQuant::kBF16) {
                if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
            } else {
                if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
                const int64_t nblk = nel / 32;
                if (wq == WeightQuant::kQ8_0) {
                    bf16_to_q8_tile_kernel<<<(unsigned) ((nblk + 255) / 256), 256>>>(
                        reinterpret_cast<const uint16_t*>(tmp_dev), reinterpret_cast<int8_t*>(dst),
                        reinterpret_cast<__half*>(dst + (size_t) nel), (int) item.cols, nblk);
                } else {
                    bf16_to_q4_tile_kernel<<<(unsigned) ((nblk + 255) / 256), 256>>>(
                        reinterpret_cast<const uint16_t*>(tmp_dev), dst,
                        reinterpret_cast<__half*>(dst + (size_t) nel / 2), (int) item.cols, nblk);
                }
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = std::string("dflash2_poly: GPU conversion failed for ") + item.name + ": " +
                  cudaGetErrorString(cudaGetLastError());
            impl_->release_all();
            return false;
        }
    }

    auto mat_slot = [&](const std::string& name, int rows, int cols) {
        return Impl::MatSlot{slot_off.at(name), rows, cols, wq};
    };
    auto f32_ptr = [&](const std::string& name) -> const float* {
        return reinterpret_cast<const float*>(impl_->blob + slot_off.at(name));
    };

    impl_->fc_w = mat_slot("fc.weight", N, TAP_N);
    impl_->sel_proj_w = mat_slot("candidate_selector.hidden_projection.weight", R, N);
    impl_->hidden_norm = f32_ptr("hidden_norm.weight");
    impl_->final_norm = f32_ptr("norm.weight");
    impl_->pred_cb = reinterpret_cast<const uint16_t*>(impl_->blob + slot_off.at("candidate_selector.predecessor_codebook"));
    impl_->succ_cb = reinterpret_cast<const uint16_t*>(impl_->blob + slot_off.at("candidate_selector.successor_codebook"));

    impl_->layers.resize((size_t) C.num_layers);
    for (int l = 0; l < C.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Impl::LayerWeights& L = impl_->layers[(size_t) l];
        L.input_norm = f32_ptr(p + "input_layernorm.weight");
        L.post_attn_norm = f32_ptr(p + "post_attention_layernorm.weight");
        L.q_norm = f32_ptr(p + "self_attn.q_norm.weight");
        L.k_norm = f32_ptr(p + "self_attn.k_norm.weight");
        L.attn_conv_base = f32_ptr(p + "attention_conv.base_kernel");
        L.mlp_conv_base = f32_ptr(p + "mlp_conv.base_kernel");
        L.attn_conv_proj = mat_slot(p + "attention_conv.kernel_projection.weight", DYN_R, N);
        L.mlp_conv_proj = mat_slot(p + "mlp_conv.kernel_projection.weight", DYN_R, N);
        L.q_proj = mat_slot(p + "self_attn.q_proj.weight", HQ, N);
        L.k_proj = mat_slot(p + "self_attn.k_proj.weight", KV, N);
        L.v_proj = mat_slot(p + "self_attn.v_proj.weight", KV, N);
        L.o_proj = mat_slot(p + "self_attn.o_proj.weight", N, HQ);
        L.gate_proj = mat_slot(p + "mlp.gate_proj.weight", I, N);
        L.up_proj = mat_slot(p + "mlp.up_proj.weight", I, N);
        L.down_proj = mat_slot(p + "mlp.down_proj.weight", N, I);
    }

    // 5. Create streams & events
    int prio_lo = 0, prio_hi = 0;
#if defined(STRATA_USE_HIP)
    const bool hi_prio = [] {
        const char* e = std::getenv("STRATA_POLY_DF2_PRIO");
        return e && e[0] == '1';
    }();
    if (hi_prio) hipDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (hipStreamCreateWithPriority(&impl_->cs, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        hipStreamCreateWithPriority(&impl_->cs2, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        hipStreamCreateWithPriority(&impl_->early, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#else
    const bool hi_prio = [] {
        const char* e = std::getenv("STRATA_POLY_DF2_PRIO");
        return !(e && e[0] == '0');
    }();
    cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (cudaStreamCreateWithPriority(&impl_->cs, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        cudaStreamCreateWithPriority(&impl_->cs2, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        cudaStreamCreateWithPriority(&impl_->early, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#endif
        err = "dflash2_poly: failed creating streams";
        impl_->release_all();
        return false;
    }
    bool ev_ok = cudaEventCreateWithFlags(&impl_->ev_fork, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&impl_->ev_join, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&impl_->early_done, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&impl_->ev_hs[0], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&impl_->ev_hs[1], cudaEventDisableTiming) == cudaSuccess;
    for (int l = 0; ev_ok && l < 8; ++l)
        ev_ok = cudaEventCreateWithFlags(&impl_->ev_ctx[l], cudaEventDisableTiming) == cudaSuccess;
    if (!ev_ok) {
        err = "dflash2_poly: failed creating events";
        impl_->release_all();
        return false;
    }
    if (const char* e = std::getenv("STRATA_POLY_DF2_TIMING"); e && e[0] == '1') {
        impl_->timing = true;
        cudaEventCreate(&impl_->ev_a);
        cudaEventCreate(&impl_->ev_b);
    }
    if (const char* e = std::getenv("STRATA_POLY_DF2_HEAD_TIMING"); e && e[0] == '1') {
        impl_->head_timing = true;
        impl_->graphs_on = false;   // stream-level events measure exact LM head stage duration
        cudaEventCreate(&impl_->ev_head_a);
        cudaEventCreate(&impl_->ev_head_b);
        if (!impl_->timing) {
            impl_->timing = true;
            cudaEventCreate(&impl_->ev_a);
            cudaEventCreate(&impl_->ev_b);
        }
    }

    // 6. Allocate scratch, KV ring, and mapped staging buffers
    auto dev_alloc = [&](auto** p, size_t cnt) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**) p, cnt * sizeof(T)) != cudaSuccess) return false;
        impl_->vram += cnt * sizeof(T);
        return true;
    };
    const size_t B = kMaxRows;
    const size_t CL = kLandingRows;
    const size_t max_k_act = std::max<size_t>({(size_t) TAP_N, (size_t) I, (size_t) HQ, (size_t) N});
    const int n_tiles = C.num_kv_heads * (((C.num_heads / C.num_kv_heads) + 3) / 4);

    bool ok = dev_alloc(&impl_->d_meta, 32) &&
              dev_alloc(&impl_->d_meta_early, 32) &&
              dev_alloc(&impl_->xq_head, kernels::native_q8_1_bytes(N, kMaxRows) + 4096) &&
              dev_alloc(&impl_->xil_head, kernels::native_q8_1_il_bytes(N, kMaxRows) + 4096) &&
              dev_alloc(&impl_->xqp, B * max_k_act + 4096) &&
              dev_alloc(&impl_->xdp, B * (max_k_act / 32) + 64) &&
              dev_alloc(&impl_->xqc, CL * (size_t) TAP_N + 4096) &&
              dev_alloc(&impl_->xdc, CL * ((size_t) TAP_N / 32) + 64) &&
              dev_alloc(&impl_->rt_ctx, 2 * CL * 128) &&
              dev_alloc(&impl_->rope_inv, 64) &&
              dev_alloc(&impl_->fcy, CL * N) &&
              dev_alloc(&impl_->hctx, CL * N) &&
              dev_alloc(&impl_->kc, CL * KV) &&
              dev_alloc(&impl_->vc, CL * KV) &&
              dev_alloc(&impl_->h, B * N) &&
              dev_alloc(&impl_->xn, B * N) &&
              dev_alloc(&impl_->xc, B * N) &&
              dev_alloc(&impl_->dyn, B * DYN_R) &&
              dev_alloc(&impl_->q, B * HQ) &&
              dev_alloc(&impl_->qn, B * HQ) &&
              dev_alloc(&impl_->k, B * KV) &&
              dev_alloc(&impl_->v, B * KV) &&
              dev_alloc(&impl_->kblk, B * KV) &&
              dev_alloc(&impl_->ao, B * HQ) &&
              dev_alloc(&impl_->o, B * N) &&
              dev_alloc(&impl_->gate, B * I) &&
              dev_alloc(&impl_->up, B * I) &&
              dev_alloc(&impl_->swi, B * I) &&
              dev_alloc(&impl_->mlp, B * N) &&
              dev_alloc(&impl_->part, (size_t) kMaxAttnChunks * (size_t) n_tiles * 32 * 130) &&
              dev_alloc(&impl_->fn, B * N) &&
              dev_alloc(&impl_->topval, (size_t) kMaxDrafts * kTopK) &&
              dev_alloc(&impl_->toptok, (size_t) kMaxDrafts * kTopK) &&
              dev_alloc(&impl_->hsel, (size_t) kMaxDrafts * R) &&
              dev_alloc(&impl_->topscratch, (size_t) kMaxDrafts * kMaxTopBlocks * kTopK * 2) &&
              dev_alloc(&impl_->landing, (size_t) kLandingRows * (size_t) TAP_N) &&
              dev_alloc(&impl_->tag, (size_t) kRing);
    {
        const char* ce = std::getenv("STRATA_POLY_DF2_CHAIN");
        impl_->chain_on = !(ce && ce[0] == '0') && C.block_size >= 2;
    }
    const size_t spec_elems = (size_t) std::max(1, C.block_size - 1) * (size_t) C.num_kv_heads * (size_t) kHd;
    for (int l = 0; ok && l < C.num_layers; ++l) {
        if (impl_->kv_bf16) {
            ok = dev_alloc(&impl_->kring_b[l], (size_t) kRing * C.num_kv_heads * kHd) &&
                 dev_alloc(&impl_->vring_b[l], (size_t) kRing * C.num_kv_heads * kHd);
        } else {
            ok = dev_alloc(&impl_->kring[l], (size_t) kRing * C.num_kv_heads * kHd) &&
                 dev_alloc(&impl_->vring[l], (size_t) kRing * C.num_kv_heads * kHd);
        }
        if (ok && impl_->chain_on) {
#if !defined(__HIPCC__)
            if (impl_->attn_tc) {
                ok = dev_alloc(&impl_->spec_k_b[l], spec_elems) && dev_alloc(&impl_->spec_v_b[l], spec_elems);
            } else
#endif
            {
                ok = dev_alloc(&impl_->spec_k_f[l], spec_elems) && dev_alloc(&impl_->spec_v_f[l], spec_elems);
            }
        }
    }
    if (!ok) {
        err = "dflash2_poly: failed allocating scratch/ring buffers in VRAM";
        impl_->release_all();
        return false;
    }

    void* hd = nullptr;
    void* dd = nullptr;
    if (!alloc_mapped(32 * sizeof(int32_t), &hd, &dd)) {
        err = "dflash2_poly: mapped meta allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_meta = static_cast<int32_t*>(hd);
    impl_->m_meta = static_cast<int32_t*>(dd);
    if (!alloc_mapped(32 * sizeof(int32_t), &hd, &dd)) {
        err = "dflash2_poly: mapped early meta allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_meta_early = static_cast<int32_t*>(hd);
    impl_->m_meta_early = static_cast<int32_t*>(dd);
    const size_t out_ints = 32u + 2u * (size_t) kMaxDrafts * (size_t) kTopK;
    if (!alloc_mapped(out_ints * sizeof(int32_t), &hd, &dd)) {
        err = "dflash2_poly: mapped output allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_out = static_cast<int32_t*>(hd);
    impl_->out_tok = static_cast<int32_t*>(dd);
    impl_->out_prob = reinterpret_cast<float*>(dd) + 16;
    impl_->out_q_ids = static_cast<int32_t*>(dd) + 32;
    impl_->out_q_p = reinterpret_cast<float*>(dd) + 32 + kMaxDrafts * kTopK;
    if (!alloc_mapped(sizeof(PolyTreeSpec), &hd, &dd)) {
        err = "dflash2_poly: mapped tree spec allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_tree = static_cast<PolyTreeSpec*>(hd);
    impl_->d_tree = static_cast<PolyTreeSpec*>(dd);
    fill_linear_poly_tree(*impl_->h_tree, B);

    impl_->rt_blk = impl_->rt_ctx + B * 128;
    impl_->ndraft = C.block_size - 1;

    // Stream-ordered initialization on impl_->cs (zero legacy-stream cudaMemset races; Strata 7d447c688).
    // Zero `landing` too so startup warm_commit() reads deterministic zeros before any target window runs (#1734).
    cudaMemsetAsync(impl_->rt_ctx, 0, 2 * B * 128 * sizeof(float), impl_->cs);
    cudaMemsetAsync(impl_->tag, 0xff, (size_t) kRing * sizeof(int64_t), impl_->cs);
    cudaMemsetAsync(impl_->landing, 0, (size_t) kLandingRows * (size_t) TAP_N * sizeof(float), impl_->cs);
    cudaMemsetAsync(impl_->xqp, 0, B * max_k_act + 4096, impl_->cs);
    cudaMemsetAsync(impl_->xdp, 0, (B * (max_k_act / 32) + 64) * sizeof(float), impl_->cs);
    cudaMemsetAsync(impl_->xqc, 0, B * (size_t) TAP_N + 4096, impl_->cs);
    cudaMemsetAsync(impl_->xdc, 0, (B * ((size_t) TAP_N / 32) + 64) * sizeof(float), impl_->cs);
    for (int l = 0; l < C.num_layers; ++l) {
        if (impl_->kv_bf16) {
            cudaMemsetAsync(impl_->kring_b[l], 0, (size_t) kRing * C.num_kv_heads * kHd * sizeof(uint16_t), impl_->cs);
            cudaMemsetAsync(impl_->vring_b[l], 0, (size_t) kRing * C.num_kv_heads * kHd * sizeof(uint16_t), impl_->cs);
        } else {
            cudaMemsetAsync(impl_->kring[l], 0, (size_t) kRing * C.num_kv_heads * kHd * sizeof(float), impl_->cs);
            cudaMemsetAsync(impl_->vring[l], 0, (size_t) kRing * C.num_kv_heads * kHd * sizeof(float), impl_->cs);
        }
    }
    rope_inv_kernel<<<1, 64, 0, impl_->cs>>>(rope_theta_d, impl_->rope_inv);
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = "dflash2_poly: init sync failed";
        impl_->release_all();
        return false;
    }

    impl_->slot_rings.clear();
    impl_->slot_rings.push_back(impl_->make_primary_ring());
    impl_->active_slot = 0;
    impl_->graph_slot = 0;
    impl_->loaded = true;
    return true;
}

bool DFlash2Drafter::bind_device_embed(const void* tok_embd_dev, uint32_t tok_type, int64_t n_vocab, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_device_embed()";
        return false;
    }
    if (!tok_embd_dev || n_vocab < impl_->cfg.vocab_size) {
        err = "dflash2_poly: invalid device token_embd pointer or vocab size";
        return false;
    }
    switch (tok_type) {
    case 0u: case 1u: case 2u: case 6u: case 8u:
    case 12u: case 13u: case 14u: case 20u: case 23u: case 30u:
        break;
    default:
        err = "dflash2_poly: unsupported device token_embd GGUF type " + std::to_string(tok_type);
        return false;
    }
    const OnDevice on_dev(impl_->device);
    impl_->drop_graphs();
    impl_->free_batch_work();
    impl_->embed_kind = Impl::EmbedKind::kDeviceBuf;
    impl_->tok_embd_dev = tok_embd_dev;
    impl_->tok_embd_type = tok_type;
    impl_->tok_embd_vocab = n_vocab;
    impl_->embed_fn = nullptr;
    impl_->host_embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_embed_fn(EmbedFn fn, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_embed_fn()";
        return false;
    }
    if (!fn) {
        err = "dflash2_poly: empty EmbedFn";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    impl_->drop_graphs();
    impl_->free_batch_work();
    impl_->embed_kind = Impl::EmbedKind::kCallback;
    impl_->embed_fn = std::move(fn);
    impl_->host_embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_host_embed(HostEmbedFn fn, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_host_embed()";
        return false;
    }
    if (!fn) {
        err = "dflash2_poly: empty HostEmbedFn";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    impl_->drop_graphs();
    impl_->free_batch_work();
    const size_t N = (size_t) impl_->cfg.hidden_size;
    if (!impl_->mask_emb_dev) {
        if (cudaMalloc((void**) &impl_->mask_emb_dev, N * sizeof(float)) != cudaSuccess) {
            err = "dflash2_poly: failed allocating mask embedding buffer";
            return false;
        }
        impl_->vram += N * sizeof(float);
    }
    if (!impl_->h_anchor_emb) {
        void* hd = nullptr;
        void* dd = nullptr;
        if (!alloc_mapped(N * sizeof(float), &hd, &dd)) {
            err = "dflash2_poly: failed allocating mapped anchor embedding buffer";
            return false;
        }
        impl_->h_anchor_emb = static_cast<float*>(hd);
        impl_->m_anchor_emb = static_cast<float*>(dd);
    }
    std::vector<float> mask_row(N);
    fn(impl_->cfg.mask_token_id, mask_row.data());
    if (cudaMemcpy(impl_->mask_emb_dev, mask_row.data(), N * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dflash2_poly: failed uploading mask token embedding";
        return false;
    }
    impl_->embed_kind = Impl::EmbedKind::kHostFn;
    impl_->host_embed_fn = std::move(fn);
    impl_->embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_head(const void* head_w_dev, uint32_t head_type, int64_t head_rows,
                               const std::vector<int32_t>& draft_vocab, std::string& err, float head_scale) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_head()";
        return false;
    }
    if (!head_w_dev || head_rows <= 0) {
        err = "dflash2_poly: invalid head_w_dev or head_rows";
        return false;
    }
    if (impl_->head_q4) {
        if (!q4_draft_head_type_supported(head_type)) {
            err = "dflash2_poly: head_q4 does not support head GGUF type " + std::to_string(head_type);
            return false;
        }
        const int align = q4_draft_head_type_align(head_type);
        if ((impl_->cfg.hidden_size % align) != 0) {
            err = "dflash2_poly: head_q4 requires hidden_size divisible by " + std::to_string(align);
            return false;
        }
    } else if (head_type != 0u && head_type != 30u && !kernels::native_mmvq_supported((int) head_type) &&
               !(impl_->head_screen && draft_head_screen_supported(head_type, impl_->cfg.hidden_size))) {
        err = "dflash2_poly: unsupported head GGUF type " + std::to_string(head_type);
        return false;
    }

    const OnDevice on_dev(impl_->device);
    impl_->drop_graphs();
    impl_->free_batch_work();
    if (impl_->dvocab) {
        cudaFree(impl_->dvocab);
        impl_->dvocab = nullptr;
    }
    if (impl_->dhead) {
        cudaFree(impl_->dhead);
        impl_->dhead = nullptr;
    }
    if (impl_->q4_head) {
        cudaFree(impl_->q4_head);
        impl_->q4_head = nullptr;
    }
    if (impl_->q4_act) {
        cudaFree(impl_->q4_act);
        impl_->q4_act = nullptr;
    }
    if (impl_->screen_table) {
        if (impl_->screen_table_owned) cudaFree(impl_->screen_table);
        impl_->screen_table = nullptr;
        impl_->screen_table_owned = false;
    }
    if (impl_->screen_scratch) {
        cudaFree(impl_->screen_scratch);
        impl_->screen_scratch = nullptr;
    }
    if (impl_->logits) {
        cudaFree(impl_->logits);
        impl_->logits = nullptr;
    }
    if (impl_->vram >= impl_->head_vram) impl_->vram -= impl_->head_vram;
    impl_->head_vram = 0;
    impl_->bound_head = false;

    auto free_new_head = [&]() {
        if (impl_->dvocab) {
            cudaFree(impl_->dvocab);
            impl_->dvocab = nullptr;
        }
        if (impl_->dhead) {
            cudaFree(impl_->dhead);
            impl_->dhead = nullptr;
        }
        if (impl_->q4_head) {
            cudaFree(impl_->q4_head);
            impl_->q4_head = nullptr;
        }
        if (impl_->q4_act) {
            cudaFree(impl_->q4_act);
            impl_->q4_act = nullptr;
        }
        if (impl_->screen_table) {
            if (impl_->screen_table_owned) cudaFree(impl_->screen_table);
            impl_->screen_table = nullptr;
            impl_->screen_table_owned = false;
        }
        if (impl_->screen_scratch) {
            cudaFree(impl_->screen_scratch);
            impl_->screen_scratch = nullptr;
        }
    };

    const int N = impl_->cfg.hidden_size;
    const void* active_head = head_w_dev;
    int64_t active_rows = head_rows;
    uint64_t added_vram = 0;

    if (!draft_vocab.empty()) {
        for (int32_t id : draft_vocab) {
            if (id < 0 || id >= head_rows) {
                err = "dflash2_poly: draft_vocab id out of range";
                return false;
            }
        }
        active_rows = (int64_t) draft_vocab.size();
    }

    if ((active_rows + kTopBlocks - 1) / kTopBlocks > kTopChunkMax) {
        err = "dflash2_poly: head_rows exceeds top-k capacity";
        return false;
    }

    bool used_screen = false;
    if (impl_->head_screen && !impl_->head_q4 && draft_head_screen_supported(head_type, N)) {
        const size_t dv_bytes = draft_vocab.size() * sizeof(int32_t);
        const bool borrow_shared = (impl_->ext_screen_table != nullptr && draft_vocab.empty());
        const size_t tbl_bytes = borrow_shared ? 0u : draft_head_screen_bytes(N, active_rows);
        const size_t scr_bytes = draft_head_screen_topk_scratch_bytes(active_rows, kMaxDrafts);
        size_t free_b = 0, total_b = 0;
        const bool have_info = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
        const size_t need_b = dv_bytes + tbl_bytes + scr_bytes + (borrow_shared ? (64ULL << 20) : (256ULL << 20));
        if (have_info && free_b < need_b) {
            std::fprintf(stderr,
                         "dflash2_poly: 2-bit shortlist head needs %.1f MiB (+%u MiB margin), only %.1f MiB free; "
                         "falling back to native head\n",
                         double(dv_bytes + tbl_bytes + scr_bytes) / 1048576.0, borrow_shared ? 64u : 256u,
                         double(free_b) / 1048576.0);
        } else {
            bool s_ok = true;
            if (dv_bytes > 0) {
                s_ok = cudaMalloc((void**) &impl_->dvocab, dv_bytes) == cudaSuccess &&
                       cudaMemcpy(impl_->dvocab, draft_vocab.data(), dv_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
            }
            if (s_ok) {
                if (borrow_shared) {
                    impl_->screen_table = const_cast<void*>(impl_->ext_screen_table);
                    impl_->screen_table_owned = false;
                } else {
                    s_ok = cudaMalloc(&impl_->screen_table, tbl_bytes) == cudaSuccess;
                    impl_->screen_table_owned = s_ok;
                }
            }
            if (s_ok) s_ok = cudaMalloc(&impl_->screen_scratch, scr_bytes) == cudaSuccess;
            if (s_ok && !borrow_shared) {
                try {
                    draft_head_screen_pack(head_w_dev, head_type, N, head_rows, impl_->dvocab, active_rows,
                                           impl_->screen_table, impl_->cs);
                    s_ok = (cudaStreamSynchronize(impl_->cs) == cudaSuccess);
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "dflash2_poly: 2-bit shortlist pack failed (%s); falling back to native head\n",
                                 ex.what());
                    s_ok = false;
                }
            }
            if (s_ok) {
                added_vram += dv_bytes + tbl_bytes + scr_bytes;
                active_head = head_w_dev;   // native target head stays untouched for exact rescoring
                used_screen = true;
                std::fprintf(stderr,
                             "dflash2_poly: 2-bit shortlist draft head active (rows=%lld/%lld, type=%u, table=%.1f MiB%s, "
                             "scratch=%.1f MiB)\n",
                             (long long) active_rows, (long long) head_rows, head_type,
                             double(draft_head_screen_bytes(N, active_rows)) / 1048576.0,
                             borrow_shared ? " shared" : "", double(scr_bytes) / 1048576.0);
            } else {
                (void) cudaGetLastError();
                free_new_head();
            }
        }
    }

    if (used_screen) {
        // already packed & ready above
    } else if (impl_->head_q4) {
        size_t dv_bytes = 0;
        if (!draft_vocab.empty()) {
            dv_bytes = draft_vocab.size() * sizeof(int32_t);
            if (cudaMalloc((void**) &impl_->dvocab, dv_bytes) != cudaSuccess) {
                err = "dflash2_poly: draft vocab index table does not fit in VRAM";
                return false;
            }
            cudaMemcpy(impl_->dvocab, draft_vocab.data(), dv_bytes, cudaMemcpyHostToDevice);
        }
        const size_t q4_bytes = q4_draft_head_bytes(N, active_rows);
        const size_t act_bytes = q4_draft_head_act_bytes(N, kMaxDrafts);
        if (cudaMalloc(&impl_->q4_head, q4_bytes) != cudaSuccess ||
            cudaMalloc(&impl_->q4_act, act_bytes) != cudaSuccess) {
            if (impl_->dvocab) {
                cudaFree(impl_->dvocab);
                impl_->dvocab = nullptr;
            }
            if (impl_->q4_head) {
                cudaFree(impl_->q4_head);
                impl_->q4_head = nullptr;
            }
            if (impl_->q4_act) {
                cudaFree(impl_->q4_act);
                impl_->q4_act = nullptr;
            }
            err = "dflash2_poly: Q4_0 draft head does not fit in VRAM";
            return false;
        }
        try {
            q4_draft_head_pack(head_w_dev, head_type, N, head_rows, impl_->dvocab, active_rows, impl_->q4_head,
                               impl_->cs);
        } catch (const std::exception& ex) {
            cudaFree(impl_->q4_head);
            impl_->q4_head = nullptr;
            cudaFree(impl_->q4_act);
            impl_->q4_act = nullptr;
            if (impl_->dvocab) {
                cudaFree(impl_->dvocab);
                impl_->dvocab = nullptr;
            }
            err = std::string("dflash2_poly: Q4_0 draft head pack failed: ") + ex.what();
            return false;
        }
        if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
            free_new_head();
            err = "dflash2_poly: Q4_0 draft head pack sync failed";
            return false;
        }
        added_vram += dv_bytes + q4_bytes + act_bytes;
        active_head = impl_->q4_head;
    } else if (!draft_vocab.empty()) {
        const size_t row_bytes = (head_type == 0u)    ? ((size_t) N * 4u)
                                 : (head_type == 30u) ? ((size_t) N * 2u)
                                                      : kernels::native_mmvq_weight_bytes((int) head_type, N, 1);
        const size_t dv_bytes = draft_vocab.size() * sizeof(int32_t);
        const size_t dh_bytes = draft_vocab.size() * row_bytes;
        if (cudaMalloc((void**) &impl_->dvocab, dv_bytes) != cudaSuccess ||
            cudaMalloc((void**) &impl_->dhead, dh_bytes) != cudaSuccess) {
            if (impl_->dvocab) {
                cudaFree(impl_->dvocab);
                impl_->dvocab = nullptr;
            }
            if (impl_->dhead) {
                cudaFree(impl_->dhead);
                impl_->dhead = nullptr;
            }
            err = "dflash2_poly: draft head subset does not fit in VRAM";
            return false;
        }
        cudaMemcpy(impl_->dvocab, draft_vocab.data(), dv_bytes, cudaMemcpyHostToDevice);
        gather_rows_kernel<<<(unsigned) draft_vocab.size(), 256>>>(static_cast<const uint8_t*>(head_w_dev),
                                                                   (int64_t) row_bytes, impl_->dvocab,
                                                                   (int64_t) draft_vocab.size(), impl_->dhead);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            free_new_head();
            err = "dflash2_poly: draft head gather failed";
            return false;
        }
        added_vram += dv_bytes + dh_bytes;
        active_head = impl_->dhead;
    }

    const bool skip_logits = (impl_->head_q4 && impl_->fused_topk && N <= 2048) || used_screen;
    if (!skip_logits) {
        const size_t logits_bytes = (size_t) kMaxDrafts * (size_t) active_rows * sizeof(float);
        if (cudaMalloc((void**) &impl_->logits, logits_bytes) != cudaSuccess) {
            free_new_head();
            err = "dflash2_poly: failed allocating draft logits buffer";
            return false;
        }
        added_vram += logits_bytes;
    }
    impl_->head_vram = added_vram;
    impl_->vram += added_vram;
    impl_->head_w = active_head;
    impl_->head_type = head_type;
    impl_->n_dvocab = active_rows;
    impl_->head_scale = head_scale;
    impl_->bound_head = true;
    return true;
}

void DFlash2Drafter::set_shared_screen_table(const void* tbl) {
    if (impl_) impl_->ext_screen_table = tbl;
}

void DFlash2Drafter::reset() {
    if (!impl_->loaded) return;
    reset_slot(impl_->active_slot);
}

bool DFlash2Drafter::early_commit_sync(std::string& err) {
    if (!impl_->early_inflight) return true;
    const OnDevice on_dev(impl_->device);
    const cudaError_t se = cudaEventSynchronize(impl_->early_done);
    impl_->early_inflight = false;
    impl_->draft_waited_early = false;
    if (se != cudaSuccess) {
        err = std::string("dflash2_poly: early_commit_sync: ") + cudaGetErrorString(se);
        return false;
    }
    return true;
}

void DFlash2Drafter::wait_early_commit(void* stream) {
    if (!impl_->early_inflight || !impl_->early_done || !stream) return;
    const OnDevice on_dev(impl_->device);
    (void) cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), impl_->early_done, 0);
}

bool DFlash2Drafter::warm_commit(std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before warm_commit()";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    if (!early_commit_sync(err)) return false;
    if (!context_wait(err)) return false;
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess || cudaStreamSynchronize(impl_->early) != cudaSuccess) {
        err = std::string("dflash2_poly: warm_commit idle sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const size_t tap_floats = (size_t) impl_->cfg.tap_layers.size() * (size_t) impl_->cfg.hidden_size;
    if (cudaMemsetAsync(impl_->landing, 0, (size_t) kLandingRows * tap_floats * sizeof(float), impl_->early) !=
        cudaSuccess) {
        err = std::string("dflash2_poly: warm_commit zero landing: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaStreamSynchronize(impl_->early) != cudaSuccess) {
        err = std::string("dflash2_poly: warm_commit zero sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (impl_->graphs_on) {
        const int max_cap = impl_->chain_on ? kLandingRows : kMaxRows;
        for (int n = 1; n <= max_cap; ++n) {
            if (!impl_->capture_early_graph(n, impl_->landing, err)) return false;
        }
    }
    // Run one throwaway 1-row commit on the idle device so lazy CUDA module loading finishes before any live
    // doorbell verify window (Basalt #1734). Also run 2 rows if INT8 TC GEMM is enabled (ncols >= 2 path).
    auto run_throwaway = [&](int n) -> bool {
        for (int i = 0; i < n; ++i) impl_->h_meta_early[i] = i;
        impl_->h_meta_early[18] = impl_->ring_of(impl_->active_slot).epoch;
        if (impl_->graphs_on && impl_->exec_ctx[n]) {
            const cudaError_t le = cudaGraphLaunch(impl_->exec_ctx[n], impl_->early);
            if (le != cudaSuccess) {
                err = std::string("dflash2_poly: warm_commit launch: ") + cudaGetErrorString(le);
                return false;
            }
        } else {
            if (!impl_->record_context_early(impl_->landing, n, impl_->early, err)) return false;
        }
        const cudaError_t se = cudaStreamSynchronize(impl_->early);
        if (se != cudaSuccess) {
            err = std::string("dflash2_poly: warm_commit sync: ") + cudaGetErrorString(se);
            return false;
        }
        return true;
    };
    if (!run_throwaway(1)) return false;
    if (impl_->gemm_tc && kMaxRows >= 2) {
        if (!run_throwaway(2)) return false;
    }
    reset();
    return true;
}

bool DFlash2Drafter::commit_after(void* ev_after, const float* taps_dev, int n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (n < 1 || n > kLandingRows || taps_dev == nullptr || pos0 < 0) {
        err = "dflash2_poly: invalid commit_after args";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: commit_after exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    if (!context_wait(err)) return false;
    if (!early_commit_sync(err)) return false;
    const OnDevice on_dev(impl_->device);
    for (int i = 0; i < n; ++i) impl_->h_meta_early[i] = (int32_t) (pos0 + i);
    impl_->h_meta_early[18] = impl_->ring_of(impl_->active_slot).epoch;
    if (ev_after != nullptr) {
        const cudaError_t we = cudaStreamWaitEvent(impl_->early, static_cast<cudaEvent_t>(ev_after), 0);
        if (we != cudaSuccess) {
            err = std::string("dflash2_poly: commit_after wait: ") + cudaGetErrorString(we);
            return false;
        }
    }
    if (impl_->graphs_on && taps_dev == impl_->landing && impl_->exec_ctx[n] != nullptr) {
        const cudaError_t le = cudaGraphLaunch(impl_->exec_ctx[n], impl_->early);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: commit_after graph launch: ") + cudaGetErrorString(le);
            return false;
        }
    } else {
        if (!impl_->record_context_early(taps_dev, n, impl_->early, err)) return false;
    }
    const cudaError_t re = cudaEventRecord(impl_->early_done, impl_->early);
    if (re != cudaSuccess) {
        err = std::string("dflash2_poly: commit_after event record: ") + cudaGetErrorString(re);
        return false;
    }
    impl_->early_inflight = true;
    return true;
}

bool DFlash2Drafter::context_wait(std::string& err) {
    if (!impl_->ctx_pending) return true;
    const OnDevice on_dev(impl_->device);
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: context_wait: ") + cudaGetErrorString(cudaGetLastError());
        impl_->ctx_pending = false;
        return false;
    }
    impl_->ctx_pending = false;
    return true;
}

bool DFlash2Drafter::context_async(const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (n <= 0) return true;
    if (pos0 < 0) {
        err = "dflash2_poly: negative pos0";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length " + std::to_string(pos0 + n) + " exceeds ring capacity " +
              std::to_string(kRing) + " with use_sliding_window=false";
        return false;
    }
    if (n > kLandingRows) {
        err = "dflash2_poly: context_async supports at most 16 rows (use context() for larger batches)";
        return false;
    }
    if (!context_wait(err)) return false;
    const OnDevice on_dev(impl_->device);
    if (impl_->early_inflight) {
        if (cudaStreamWaitEvent(impl_->cs, impl_->early_done, 0) != cudaSuccess) {
            err = std::string("dflash2_poly: context_async wait early: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (n > kMaxRows) {
        if (!impl_->ensure_ctx_batch()) {
            err = "dflash2_poly: context_async batch scratch allocation failed";
            return false;
        }
        auto* cb = impl_->ctx_batch;
        const int m = (int) n;
        const int N = impl_->cfg.hidden_size;
        const int tap_n = (int) impl_->cfg.tap_layers.size() * N;
        const bool bf16 = (impl_->wquant == WeightQuant::kBF16);
        impl_->h_meta[18] = impl_->ring_of(impl_->active_slot).epoch;
        copy_i32_kernel<<<1, 32, 0, impl_->cs>>>(impl_->d_meta, impl_->m_meta, 32);
        iota_pos_kernel<<<(m + 255) / 256, 256, 0, impl_->cs>>>(cb->pos, (int32_t) pos0, m);
        rope_table_inv_kernel<<<m, 64, 0, impl_->cs>>>(cb->pos, m, impl_->rope_inv, cb->rt);
        if (!bf16) {
            quant_rows_kernel<<<dim3((tap_n / 32 + 7) / 8, m), 256, 0, impl_->cs>>>(
                taps_dev, tap_n, reinterpret_cast<int8_t*>(cb->xqc), cb->xdc);
        }
        const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
        float* fco[1] = {cb->fcy};
        impl_->launch_gemm(fcm, fco, 1, taps_dev, cb->xqc, cb->xdc, m, impl_->cs);
        rms_quant_kernel<<<m, 256, 0, impl_->cs>>>(cb->fcy, impl_->hidden_norm, bf16 ? cb->hctx : nullptr, N,
                                                   impl_->cfg.rms_norm_eps,
                                                   bf16 ? nullptr : reinterpret_cast<int8_t*>(cb->xqc),
                                                   bf16 ? nullptr : cb->xdc);
        if (!impl_->record_context_kv(m, cb->hctx, cb->xqc, cb->xdc, cb->pos, cb->rt, cb->kc, cb->vc, impl_->cs, err,
                                      impl_->d_meta + 18, false))
            return false;
        impl_->ctx_pending = true;
        return true;
    }
    for (int i = 0; i < (int) n; ++i) impl_->h_meta[i] = (int32_t) (pos0 + i);
    impl_->h_meta[18] = impl_->ring_of(impl_->active_slot).epoch;
    copy_i32_kernel<<<1, 32, 0, impl_->cs>>>(impl_->d_meta, impl_->m_meta, 32);
    if (!impl_->record_context(taps_dev, (int) n, impl_->cs, err, true)) return false;
    impl_->ctx_pending = true;
    return true;
}

bool DFlash2Drafter::context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (n <= 0) return true;
    if (pos0 < 0) {
        err = "dflash2_poly: negative pos0";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length " + std::to_string(pos0 + n) + " exceeds ring capacity " +
              std::to_string(kRing) + " with use_sliding_window=false";
        return false;
    }
    if (!context_wait(err)) return false;
    if (!early_commit_sync(err)) return false;
    const Clock::time_point t0 = Clock::now();
    const OnDevice on_dev(impl_->device);
    const int N = impl_->cfg.hidden_size;
    const int tap_n = (int) impl_->cfg.tap_layers.size() * N;
    const bool bf16 = (impl_->wquant == WeightQuant::kBF16);

    // If n exceeds the sliding window, only the tail window rows can ever be attended
    if (impl_->cfg.use_sliding_window && n > impl_->cfg.sliding_window) {
        const int64_t skip = n - impl_->cfg.sliding_window;
        taps_dev += skip * (int64_t) tap_n;
        pos0 += skip;
        n -= skip;
    }

    impl_->h_meta[18] = impl_->ring_of(impl_->active_slot).epoch;
    copy_i32_kernel<<<1, 32, 0, impl_->cs>>>(impl_->d_meta, impl_->m_meta, 32);

    if (n > kMaxRows && impl_->ensure_ctx_batch()) {
        auto* cb = impl_->ctx_batch;
        constexpr int kB = Impl::CtxBatch::kB;
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(kB, n - off);
            const float* src = taps_dev + off * (int64_t) tap_n;
            iota_pos_kernel<<<(m + 255) / 256, 256, 0, impl_->cs>>>(cb->pos, (int32_t) (pos0 + off), m);
            rope_table_inv_kernel<<<m, 64, 0, impl_->cs>>>(cb->pos, m, impl_->rope_inv, cb->rt);
            if (!bf16) {
                quant_rows_kernel<<<dim3((tap_n / 32 + 7) / 8, m), 256, 0, impl_->cs>>>(
                    src, tap_n, reinterpret_cast<int8_t*>(cb->xqc), cb->xdc);
            }
            const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
            float* fco[1] = {cb->fcy};
            impl_->launch_gemm(fcm, fco, 1, src, cb->xqc, cb->xdc, m, impl_->cs);
            rms_quant_kernel<<<m, 256, 0, impl_->cs>>>(cb->fcy, impl_->hidden_norm, bf16 ? cb->hctx : nullptr, N,
                                                       impl_->cfg.rms_norm_eps,
                                                       bf16 ? nullptr : reinterpret_cast<int8_t*>(cb->xqc),
                                                       bf16 ? nullptr : cb->xdc);
            if (!impl_->record_context_kv(m, cb->hctx, cb->xqc, cb->xdc, cb->pos, cb->rt, cb->kc, cb->vc, impl_->cs,
                                          err))
                return false;
            off += m;
        }
    } else {
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(kMaxRows, n - off);
            for (int i = 0; i < m; ++i) impl_->h_meta[i] = (int32_t) (pos0 + off + i);
            impl_->h_meta[18] = impl_->ring_of(impl_->active_slot).epoch;
            copy_i32_kernel<<<1, 32, 0, impl_->cs>>>(impl_->d_meta, impl_->m_meta, 32);
            if (!impl_->record_context(taps_dev + off * (int64_t) tap_n, m, impl_->cs, err, true)) return false;
            if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
                err = std::string("dflash2_poly: context sync: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            off += m;
        }
    }

    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: context sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ms_ctx += ms_since(t0);
    return true;
}

bool DFlash2Drafter::prepare(const float* taps_dev, std::string& err) {
    if (!loaded() || !bound()) {
        err = "dflash2_poly: must load() and bind embed+head before prepare()";
        return false;
    }
    if (!impl_->graphs_on) return true;
    const Clock::time_point t0 = Clock::now();
    const OnDevice on_dev(impl_->device);
    if (impl_->graph_taps != taps_dev) {
        impl_->drop_graphs();
        impl_->graph_taps = taps_dev;
    }
    for (int n = 0; n <= kMaxRows; ++n) {
        if (!impl_->capture_graph(n, taps_dev, err)) return false;
    }
    if (impl_->embed_kind == Impl::EmbedKind::kDeviceBuf) {
        if (!impl_->capture_mega_graph(err)) return false;
    }
    if (impl_->chain_on && !impl_->tree_on) {
        if (!impl_->capture_chain_graph(err)) return false;
    }
    ms_capture += ms_since(t0);
    return true;
}

bool DFlash2Drafter::draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
    if (!loaded() || !bound()) {
        err = "dflash2_poly: must load() and bind embed+head before draft()";
        return false;
    }
    if (n_new < 0 || n_new > kMaxRows) {
        err = "dflash2_poly: n_new must be in 0..8";
        return false;
    }
    if (n_new > 0 && taps_dev == nullptr) {
        err = "dflash2_poly: taps_dev is null with n_new > 0";
        return false;
    }
    if (!context_wait(err)) return false;

    const OnDevice on_dev(impl_->device);
    impl_->launch_t0 = Clock::now();
    impl_->draft_waited_early = false;
    if (impl_->early_inflight) {
        if (cudaStreamWaitEvent(impl_->cs, impl_->early_done, 0) != cudaSuccess) {
            err = std::string("dflash2_poly: draft wait early: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        impl_->draft_waited_early = true;
    }
    const int64_t s = pos0 + n_new;
    if (pos0 < 0) {
        err = "dflash2_poly: negative pos0";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && s > kRing) {
        err = "dflash2_poly: context length " + std::to_string(s) + " exceeds ring capacity " +
              std::to_string(kRing) + " with use_sliding_window=false";
        return false;
    }
    const int B = impl_->cfg.block_size;

    for (int i = 0; i < kMaxRows; ++i) impl_->h_meta[i] = (int32_t) (i < n_new ? (pos0 + i) : pos0);
    for (int i = 0; i < kMaxRows; ++i) impl_->h_meta[8 + i] = (int32_t) (s + i);
    impl_->h_meta[16] = anchor;
    impl_->h_meta[17] = (int32_t) s;
    impl_->h_meta[18] = impl_->ring_of(impl_->active_slot).epoch;
    {
        auto& dctx = dflash2_draw_context();
        const float dt = dctx.temperature;
        int32_t dt_bits = 0;
        std::memcpy(&dt_bits, &dt, sizeof(dt_bits));
        impl_->h_meta[19] = dt_bits;
        impl_->h_meta[20] = (int32_t) (uint32_t) (dctx.seed & 0xffffffffull);
        impl_->h_meta[21] = (int32_t) (uint32_t) (dctx.seed >> 32);
        impl_->h_meta[22] = (int32_t) (uint32_t) (dctx.counter & 0xffffffffull);
        impl_->h_meta[23] = (int32_t) (uint32_t) (dctx.counter >> 32);
        impl_->last_draw_active = (dt > 0.0f);
        impl_->last_draw_pos = s;
        impl_->last_draw_anchor = anchor;
        if (impl_->last_draw_active) dctx.valid = false;
    }
    impl_->h_meta[24] = anchor;
    for (int i = 1; i < B; ++i) impl_->h_meta[24 + i] = impl_->cfg.mask_token_id;
    for (int i = B; i < kMaxRows; ++i) impl_->h_meta[24 + i] = impl_->cfg.mask_token_id;

    if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
        impl_->host_embed_fn(anchor, impl_->h_anchor_emb);
    }

    const bool use_graph = impl_->graphs_on && (n_new == 0 || taps_dev != nullptr);
    if (use_graph) {
        if (n_new > 0 && impl_->graph_taps != taps_dev) {
            impl_->drop_graphs();
            impl_->graph_taps = taps_dev;
        }
        if (!impl_->exec[n_new]) {
            const Clock::time_point tc = Clock::now();
            if (!impl_->capture_graph(n_new, taps_dev, err)) return false;
            ms_capture += ms_since(tc);
        }
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        const cudaError_t le = cudaGraphLaunch(impl_->exec[n_new], impl_->cs);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: cudaGraphLaunch: ") + cudaGetErrorString(le);
            return false;
        }
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    } else {
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        if (!impl_->record_round(taps_dev, n_new, impl_->cs, err)) return false;
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    }

    impl_->launched = true;
    return true;
}

bool DFlash2Drafter::draft_finish(int32_t* drafts, float* probs, std::string& err) {
    if (!impl_->launched) {
        err = "dflash2_poly: draft_finish() without draft_launch()";
        return false;
    }
    impl_->launched = false;
    const OnDevice on_dev(impl_->device);
    const cudaError_t se = cudaStreamSynchronize(impl_->cs);
    if (se != cudaSuccess) {
        err = std::string("dflash2_poly: draft sync: ") + cudaGetErrorString(se);
        return false;
    }
    if (impl_->draft_waited_early) {
        impl_->early_inflight = false;
        impl_->draft_waited_early = false;
    }
    const float* hp = reinterpret_cast<const float*>(impl_->h_out) + 16;
    const int k_max = impl_->cfg.block_size - 1;
    for (int i = 0; i < k_max; ++i) {
        if (i < impl_->ndraft) {
            if (drafts) drafts[i] = impl_->h_out[i];
            if (probs) probs[i] = hp[i];
        } else {
            if (drafts) drafts[i] = 0;
            if (probs) probs[i] = 0.0f;
        }
    }
    if (impl_->last_draw_active) {
        auto& dctx = dflash2_draw_context();
        const int n_out = std::min(impl_->ndraft, kMaxDrafts);
        const int32_t* hq_ids = impl_->h_out + 32;
        const float* hq_p = reinterpret_cast<const float*>(impl_->h_out) + 32 + kMaxDrafts * kTopK;
        std::memcpy(dctx.q_ids, hq_ids, (size_t) n_out * kTopK * sizeof(int32_t));
        std::memcpy(dctx.q_p, hq_p, (size_t) n_out * kTopK * sizeof(float));
        dctx.pos = impl_->last_draw_pos;
        dctx.anchor = impl_->last_draw_anchor;
        dctx.n_drafts = n_out;
        dctx.top_k = kTopK;
        dctx.valid = true;
        impl_->last_draw_active = false;
    }
    if (impl_->head_timing && impl_->ev_head_a && impl_->ev_head_b) {
        float hg = 0.0f;
        if (cudaEventElapsedTime(&hg, impl_->ev_head_a, impl_->ev_head_b) == cudaSuccess) ms_head += hg;
    }
    if (impl_->timing) {
        float g = 0.0f;
        cudaEventElapsedTime(&g, impl_->ev_a, impl_->ev_b);
        ms_gpu += g;
    }
    ms_draft += ms_since(impl_->launch_t0);
    ++rounds;
    return true;
}

bool DFlash2Drafter::draft_launch_mega(void* verify_ev, std::string& err) {
    if (!loaded() || !bound() || impl_->embed_kind != Impl::EmbedKind::kDeviceBuf) {
        err = "dflash2_poly: mega launch requires loaded + bound device_embed";
        return false;
    }
    if (!context_wait(err)) return false;

    const OnDevice on_dev(impl_->device);
    impl_->launch_t0 = Clock::now();
    impl_->draft_waited_early = false;
    impl_->last_draw_active = false;
    if (impl_->graphs_on && !impl_->exec_mega) {
        const Clock::time_point tc = Clock::now();
        if (!impl_->capture_mega_graph(err)) return false;
        ms_capture += ms_since(tc);
    }
    if (impl_->early_inflight) {
        if (cudaStreamWaitEvent(impl_->cs, impl_->early_done, 0) != cudaSuccess) {
            err = std::string("dflash2_poly: mega draft wait early: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        impl_->draft_waited_early = true;
    }
    if (verify_ev != nullptr) {
        if (cudaStreamWaitEvent(impl_->cs, static_cast<cudaEvent_t>(verify_ev), 0) != cudaSuccess) {
            err = std::string("dflash2_poly: mega draft wait verify: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (impl_->graphs_on && impl_->exec_mega) {
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        const cudaError_t le = cudaGraphLaunch(impl_->exec_mega, impl_->cs);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: mega cudaGraphLaunch: ") + cudaGetErrorString(le);
            return false;
        }
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    } else {
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        if (!impl_->record_round_mega(impl_->cs, err)) return false;
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    }
    impl_->launched = true;
    return true;
}

void DFlash2Drafter::draft_discard_inflight() {
    if (!impl_ || !impl_->launched) return;
    const OnDevice on_dev(impl_->device);
    (void) cudaStreamSynchronize(impl_->cs);
    impl_->launched = false;
    impl_->last_draw_active = false;
    if (impl_->draft_waited_early) {
        impl_->early_inflight = false;
        impl_->draft_waited_early = false;
    }
}

int32_t* DFlash2Drafter::device_meta() const { return impl_ ? impl_->d_meta : nullptr; }
int32_t DFlash2Drafter::epoch_value() const {
    return (impl_ && impl_->loaded) ? impl_->ring_of(impl_->active_slot).epoch : 0;
}
bool DFlash2Drafter::uses_device_embed() const {
    return impl_ && impl_->bound_embed && impl_->embed_kind == Impl::EmbedKind::kDeviceBuf;
}

bool DFlash2Drafter::draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts,
                           float* probs, std::string& err) {
    return draft_launch(taps_dev, n_new, pos0, anchor, err) && draft_finish(drafts, probs, err);
}

bool DFlash2Drafter::chain_supported() const {
    return impl_ && impl_->loaded && impl_->bound_embed && impl_->bound_head && impl_->chain_on && !impl_->tree_on &&
           impl_->cfg.block_size >= 2;
}

bool DFlash2Drafter::draft_chain(int64_t pos_blk2, int32_t anchor_blk2, int32_t* drafts2, float* probs2,
                                 std::string& err) {
    if (!chain_supported()) {
        err = "dflash2_poly: chain draft not supported";
        return false;
    }
    if (impl_->launched) {
        err = "dflash2_poly: draft_chain() while Block 1 is still in-flight";
        return false;
    }
    const int B = impl_->cfg.block_size;
    if (pos_blk2 < B - 1) {
        err = "dflash2_poly: invalid pos_blk2";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos_blk2 + B > kRing) {
        err = "dflash2_poly: chain draft exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    const Clock::time_point t0 = Clock::now();
    for (int i = 0; i < kMaxRows; ++i) impl_->h_meta[8 + i] = (int32_t) (pos_blk2 + i);
    impl_->h_meta[16] = anchor_blk2;
    impl_->h_meta[17] = (int32_t) pos_blk2;
    impl_->h_meta[18] = impl_->ring_of(impl_->active_slot).epoch;
    impl_->h_meta[19] = 0;   // greedy T=0 chain only
    impl_->h_meta[24] = anchor_blk2;
    for (int i = 1; i < kMaxRows; ++i) impl_->h_meta[24 + i] = impl_->cfg.mask_token_id;
    if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
        impl_->host_embed_fn(anchor_blk2, impl_->h_anchor_emb);
    }

    if (impl_->graphs_on) {
        if (!impl_->exec_chain) {
            const Clock::time_point tc = Clock::now();
            if (!impl_->capture_chain_graph(err)) return false;
            ms_capture += ms_since(tc);
        }
        const cudaError_t le = cudaGraphLaunch(impl_->exec_chain, impl_->cs);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: chain cudaGraphLaunch: ") + cudaGetErrorString(le);
            return false;
        }
    } else {
        if (!impl_->record_round_chain(impl_->cs, err)) return false;
    }
    const cudaError_t se = cudaStreamSynchronize(impl_->cs);
    if (se != cudaSuccess) {
        err = std::string("dflash2_poly: chain draft sync: ") + cudaGetErrorString(se);
        return false;
    }
    const float* hp = reinterpret_cast<const float*>(impl_->h_out) + 16;
    const int k_max = B - 1;
    for (int i = 0; i < k_max; ++i) {
        if (i < impl_->ndraft) {
            if (drafts2) drafts2[i] = impl_->h_out[i];
            if (probs2) probs2[i] = hp[i];
        } else {
            if (drafts2) drafts2[i] = 0;
            if (probs2) probs2[i] = 0.0f;
        }
    }
    ms_draft += ms_since(t0);
    return true;
}

void DFlash2Drafter::set_max_drafts(int n) {
    const int lim = impl_->loaded ? (impl_->cfg.block_size - 1) : kMaxDrafts;
    n = std::max(1, std::min(n, lim));
    if (n == impl_->ndraft) return;
    if (impl_->device >= 0) {
        const OnDevice on_dev(impl_->device);
        if (impl_->cs) cudaStreamSynchronize(impl_->cs);
        impl_->drop_graphs();
    }
    impl_->ndraft = n;
}

int DFlash2Drafter::max_drafts() const { return impl_->ndraft; }

void DFlash2Drafter::set_tree_mode(bool on, float temp, float depth_decay, int max_width) {
    max_width = std::max(1, std::min(max_width, 16));
    const bool changed = (impl_->tree_on != on) || (impl_->tree_temp != temp) ||
                         (impl_->tree_decay != depth_decay) || (impl_->tree_width != max_width);
    if (!changed) return;
    if (impl_->device >= 0) {
        const OnDevice on_dev(impl_->device);
        if (impl_->cs) cudaStreamSynchronize(impl_->cs);
        impl_->drop_graphs();
    }
    impl_->tree_on = on;
    impl_->tree_temp = temp;
    impl_->tree_decay = depth_decay;
    impl_->tree_width = max_width;
}

bool DFlash2Drafter::tree_mode() const { return impl_ && impl_->tree_on && impl_->h_tree != nullptr; }

const PolyTreeSpec* DFlash2Drafter::last_tree() const {
    return (impl_ && impl_->tree_on && impl_->h_tree) ? impl_->h_tree : nullptr;
}

void DFlash2Drafter::set_graphs_enabled(bool on) {
    if (impl_->graphs_on == on) return;
    impl_->graphs_on = on;
    if (!on && impl_->device >= 0) {
        const OnDevice on_dev(impl_->device);
        if (impl_->cs) cudaStreamSynchronize(impl_->cs);
        impl_->drop_graphs(true);
    }
}

bool DFlash2Drafter::loaded() const { return impl_->loaded; }
bool DFlash2Drafter::bound() const { return impl_->bound_embed && impl_->bound_head; }
const DFlash2Drafter::Config& DFlash2Drafter::config() const { return impl_->cfg; }
DFlash2Drafter::WeightQuant DFlash2Drafter::weight_quant() const { return impl_->wquant; }
const char* DFlash2Drafter::weight_quant_name() const {
    switch (impl_->wquant) {
    case WeightQuant::kBF16: return "BF16";
    case WeightQuant::kQ8_0: return "Q8_0";
    case WeightQuant::kQ4_0: return "Q4_0";
    default: return "auto";
    }
}
bool DFlash2Drafter::codebook_q4() const { return impl_->cb_q4; }
bool DFlash2Drafter::head_screen() const { return impl_->screen_table != nullptr; }
int DFlash2Drafter::device() const { return impl_->device; }
uint64_t DFlash2Drafter::vram_bytes() const { return impl_->vram; }
float* DFlash2Drafter::landing() const { return impl_->landing; }
void* DFlash2Drafter::stream() const { return impl_->cs; }

bool DFlash2Drafter::debug_final_hidden(std::vector<float>& out, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    const size_t cnt = (size_t) impl_->cfg.block_size * (size_t) impl_->cfg.hidden_size;
    out.resize(cnt);
    if (cudaMemcpy(out.data(), impl_->fn, cnt * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "dflash2_poly: debug_final_hidden memcpy failed";
        return false;
    }
    return true;
}

bool DFlash2Drafter::debug_topk(std::vector<int32_t>& tok, std::vector<float>& val, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    const size_t cnt = (size_t) impl_->ndraft * kTopK;
    tok.resize(cnt);
    val.resize(cnt);
    if (cudaMemcpy(tok.data(), impl_->toptok, cnt * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(val.data(), impl_->topval, cnt * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "dflash2_poly: debug_topk memcpy failed";
        return false;
    }
    return true;
}

void DFlash2Drafter::tap_hc_mean(const float* hc_streams, float* out, int64_t out_stride, int n_embd, int hc,
                                 int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0 || hc <= 0) return;
    tap_hc_mean_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), (unsigned) rows), 256, 0,
                         static_cast<cudaStream_t>(stream)>>>(hc_streams, out, out_stride, n_embd, hc);
    check_kernel("tap_hc_mean");
}

void DFlash2Drafter::tap_copy_rows(const float* src, int64_t src_stride, float* out, int64_t out_stride, int n_embd,
                                   int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    tap_copy_rows_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), (unsigned) rows), 256, 0,
                           static_cast<cudaStream_t>(stream)>>>(src, src_stride, out, out_stride, n_embd);
    check_kernel("tap_copy_rows");
}

bool DFlash2Drafter::ensure_slot_rings(int n_slots, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (n_slots < 1) n_slots = 1;
    if (impl_->slot_rings.empty()) {
        impl_->slot_rings.push_back(impl_->make_primary_ring());
    }
    if ((int) impl_->slot_rings.size() >= n_slots) return true;
    const OnDevice on_dev(impl_->device);
    const size_t ring_elems = (size_t) kRing * (size_t) impl_->cfg.num_kv_heads * (size_t) kHd;
    while ((int) impl_->slot_rings.size() < n_slots) {
        Impl::SlotRing sr{};
        sr.owned = true;
        sr.epoch = 1;
        bool ok = (cudaMalloc((void**) &sr.tag, (size_t) kRing * sizeof(int64_t)) == cudaSuccess);
        for (int l = 0; ok && l < impl_->cfg.num_layers; ++l) {
            if (impl_->kv_bf16) {
                ok = (cudaMalloc((void**) &sr.kring_b[l], ring_elems * sizeof(uint16_t)) == cudaSuccess) &&
                     (cudaMalloc((void**) &sr.vring_b[l], ring_elems * sizeof(uint16_t)) == cudaSuccess);
            } else {
                ok = (cudaMalloc((void**) &sr.kring[l], ring_elems * sizeof(float)) == cudaSuccess) &&
                     (cudaMalloc((void**) &sr.vring[l], ring_elems * sizeof(float)) == cudaSuccess);
            }
        }
        if (!ok) {
            (void) cudaGetLastError();
            if (sr.tag) cudaFree(sr.tag);
            for (int l = 0; l < 8; ++l) {
                if (sr.kring_b[l]) cudaFree(sr.kring_b[l]);
                if (sr.vring_b[l]) cudaFree(sr.vring_b[l]);
                if (sr.kring[l]) cudaFree(sr.kring[l]);
                if (sr.vring[l]) cudaFree(sr.vring[l]);
            }
            err = "dflash2_poly: failed allocating per-slot KV ring";
            return false;
        }
        cudaMemsetAsync(sr.tag, 0xff, (size_t) kRing * sizeof(int64_t), impl_->cs);
        for (int l = 0; l < impl_->cfg.num_layers; ++l) {
            if (impl_->kv_bf16) {
                cudaMemsetAsync(sr.kring_b[l], 0, ring_elems * sizeof(uint16_t), impl_->cs);
                cudaMemsetAsync(sr.vring_b[l], 0, ring_elems * sizeof(uint16_t), impl_->cs);
                impl_->vram += 2u * ring_elems * sizeof(uint16_t);
            } else {
                cudaMemsetAsync(sr.kring[l], 0, ring_elems * sizeof(float), impl_->cs);
                cudaMemsetAsync(sr.vring[l], 0, ring_elems * sizeof(float), impl_->cs);
                impl_->vram += 2u * ring_elems * sizeof(float);
            }
        }
        impl_->vram += (size_t) kRing * sizeof(int64_t);
        impl_->slot_rings.push_back(sr);
    }
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: slot ring init sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

int DFlash2Drafter::num_slot_rings() const {
    return impl_->slot_rings.empty() ? (impl_->loaded ? 1 : 0) : (int) impl_->slot_rings.size();
}

void DFlash2Drafter::set_active_slot(int slot) {
    if (!impl_->loaded) return;
    if (slot < 0 || slot >= num_slot_rings()) return;
    if (impl_->active_slot == slot) return;
    const OnDevice on_dev(impl_->device);
    if (impl_->launched) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->launched = false;
    }
    if (impl_->early_inflight) {
        (void) cudaEventSynchronize(impl_->early_done);
        impl_->early_inflight = false;
        impl_->draft_waited_early = false;
    }
    if (impl_->ctx_pending) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->ctx_pending = false;
    }
    impl_->active_slot = slot;
    if (impl_->graph_slot != slot) {
        for (auto& e : impl_->exec) {
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
        if (impl_->exec_mega) {
            cudaGraphExecDestroy(impl_->exec_mega);
            impl_->exec_mega = nullptr;
        }
        if (impl_->exec_chain) {
            cudaGraphExecDestroy(impl_->exec_chain);
            impl_->exec_chain = nullptr;
        }
        for (auto& e : impl_->exec_ctx) {
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
        impl_->graph_slot = slot;
    }
}

int DFlash2Drafter::active_slot() const { return impl_->active_slot; }

void DFlash2Drafter::reset_slot(int slot) {
    if (!impl_->loaded) return;
    if (slot < 0 || slot >= num_slot_rings()) return;
    const OnDevice on_dev(impl_->device);
    if (impl_->launched) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->launched = false;
        if (impl_->draft_waited_early) {
            impl_->early_inflight = false;
            impl_->draft_waited_early = false;
        }
    }
    if (impl_->early_inflight) {
        (void) cudaEventSynchronize(impl_->early_done);
        impl_->early_inflight = false;
        impl_->draft_waited_early = false;
    }
    if (impl_->ctx_pending) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->ctx_pending = false;
    }
    auto& sr = impl_->ring_of(slot);
    ++sr.epoch;
    if (sr.epoch == 0) {
        cudaMemsetAsync(sr.tag, 0xff, (size_t) kRing * sizeof(int64_t), impl_->cs);
        cudaStreamSynchronize(impl_->cs);
        sr.epoch = 1;
    }
    if (slot == 0) impl_->epoch = sr.epoch;
}

bool DFlash2Drafter::copy_slot_ring(int from_slot, int to_slot, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (from_slot < 0 || to_slot < 0 || from_slot >= num_slot_rings() || to_slot >= num_slot_rings()) {
        err = "dflash2_poly: copy_slot_ring out of range";
        return false;
    }
    if (from_slot == to_slot) return true;
    if (!context_wait(err) || !early_commit_sync(err)) return false;
    const OnDevice on_dev(impl_->device);
    const auto& src = impl_->ring_of(from_slot);
    auto& dst = impl_->ring_of(to_slot);
    const size_t ring_elems = (size_t) kRing * (size_t) impl_->cfg.num_kv_heads * (size_t) kHd;
    const size_t elem_b = impl_->kv_bf16 ? sizeof(uint16_t) : sizeof(float);
    for (int l = 0; l < impl_->cfg.num_layers; ++l) {
        const void* ks = impl_->kv_bf16 ? (const void*) src.kring_b[l] : (const void*) src.kring[l];
        void* kd = impl_->kv_bf16 ? (void*) dst.kring_b[l] : (void*) dst.kring[l];
        const void* vs = impl_->kv_bf16 ? (const void*) src.vring_b[l] : (const void*) src.vring[l];
        void* vd = impl_->kv_bf16 ? (void*) dst.vring_b[l] : (void*) dst.vring[l];
        if (cudaMemcpyAsync(kd, ks, ring_elems * elem_b, cudaMemcpyDeviceToDevice, impl_->cs) != cudaSuccess ||
            cudaMemcpyAsync(vd, vs, ring_elems * elem_b, cudaMemcpyDeviceToDevice, impl_->cs) != cudaSuccess) {
            err = std::string("dflash2_poly: copy_slot_ring kv: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (cudaMemcpyAsync(dst.tag, src.tag, (size_t) kRing * sizeof(int64_t), cudaMemcpyDeviceToDevice, impl_->cs) !=
        cudaSuccess) {
        err = std::string("dflash2_poly: copy_slot_ring tag: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    dst.epoch = src.epoch;
    if (to_slot == 0) impl_->epoch = dst.epoch;
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: copy_slot_ring sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool DFlash2Drafter::context_slot(int slot, const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (slot < 0 || slot >= num_slot_rings()) {
        err = "dflash2_poly: context_slot out of range";
        return false;
    }
    if (n <= 0) return true;
    if (pos0 < 0) {
        err = "dflash2_poly: negative pos0";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity";
        return false;
    }
    if (!context_wait(err) || !early_commit_sync(err)) return false;
    const Clock::time_point t0 = Clock::now();
    const OnDevice on_dev(impl_->device);
    const int N = impl_->cfg.hidden_size;
    const int tap_n = (int) impl_->cfg.tap_layers.size() * N;
    const bool bf16 = (impl_->wquant == WeightQuant::kBF16);
    if (impl_->cfg.use_sliding_window && n > impl_->cfg.sliding_window) {
        const int64_t skip = n - impl_->cfg.sliding_window;
        taps_dev += skip * (int64_t) tap_n;
        pos0 += skip;
        n -= skip;
    }
    const auto& sr = impl_->ring_of(slot);
    impl_->h_meta[18] = sr.epoch;
    copy_i32_kernel<<<1, 32, 0, impl_->cs>>>(impl_->d_meta, impl_->m_meta, 32);

    if (impl_->ensure_ctx_batch()) {
        auto* cb = impl_->ctx_batch;
        constexpr int kB = Impl::CtxBatch::kB;
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(kB, n - off);
            const float* src = taps_dev + off * (int64_t) tap_n;
            iota_pos_kernel<<<(m + 255) / 256, 256, 0, impl_->cs>>>(cb->pos, (int32_t) (pos0 + off), m);
            rope_table_inv_kernel<<<m, 64, 0, impl_->cs>>>(cb->pos, m, impl_->rope_inv, cb->rt);
            if (!bf16) {
                quant_rows_kernel<<<dim3((tap_n / 32 + 7) / 8, m), 256, 0, impl_->cs>>>(
                    src, tap_n, reinterpret_cast<int8_t*>(cb->xqc), cb->xdc);
            }
            const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
            float* fco[1] = {cb->fcy};
            impl_->launch_gemm(fcm, fco, 1, src, cb->xqc, cb->xdc, m, impl_->cs);
            rms_quant_kernel<<<m, 256, 0, impl_->cs>>>(cb->fcy, impl_->hidden_norm, bf16 ? cb->hctx : nullptr, N,
                                                       impl_->cfg.rms_norm_eps,
                                                       bf16 ? nullptr : reinterpret_cast<int8_t*>(cb->xqc),
                                                       bf16 ? nullptr : cb->xdc);
            if (!impl_->record_context_kv_for(sr, m, cb->hctx, cb->xqc, cb->xdc, cb->pos, cb->rt, cb->kc, cb->vc,
                                              impl_->cs, err, impl_->d_meta + 18, false))
                return false;
            off += m;
        }
    } else {
        err = "dflash2_poly: ctx_batch allocation failed";
        return false;
    }
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: context_slot sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ms_ctx += ms_since(t0);
    return true;
}

float* DFlash2Drafter::batch_taps(std::string& err) {
    if (!impl_->ensure_batch_work(err)) return nullptr;
    return impl_->batch_work->taps;
}

bool DFlash2Drafter::can_draft_slots(const BatchSlotItem* items, int n_items) const {
    if (!loaded() || !bound() || items == nullptr || n_items < 1 || n_items > kMaxBatchSlots) return false;
    if (impl_->tree_on) return false;
    const int ns = num_slot_rings();
    for (int i = 0; i < n_items; ++i) {
        if (items[i].slot < 0 || items[i].slot >= ns || items[i].n_new < 0 || items[i].pos0 < 0 ||
            items[i].out_drafts == nullptr) {
            return false;
        }
    }
    return true;
}

bool DFlash2Drafter::draft_slots(const BatchSlotItem* items, int n_items, int max_drafts, std::string& err) {
    if (!can_draft_slots(items, n_items)) {
        err = "dflash2_poly: draft_slots preconditions not met";
        return false;
    }
    if (!impl_->ensure_batch_work(err)) return false;
    if (!context_wait(err) || !early_commit_sync(err)) return false;

    const OnDevice on_dev(impl_->device);
    const Clock::time_point t0 = Clock::now();
    auto* bw = impl_->batch_work;
    const int B = impl_->cfg.block_size;
    const int N = impl_->cfg.hidden_size;
    const int I = impl_->cfg.intermediate_size;
    const int G = impl_->cfg.conv_group_size;
    const int HQ = impl_->cfg.num_heads * kHd;
    const int KV = impl_->cfg.num_kv_heads * kHd;
    const int dyn_stride = 2 * impl_->cfg.conv_kernel_size * (N / G);
    const int dyn_half = impl_->cfg.conv_kernel_size * (N / G);
    const size_t tap_n = impl_->cfg.tap_layers.size() * (size_t) N;
    const bool bf16 = (impl_->wquant == WeightQuant::kBF16);
    const int nd = std::clamp(max_drafts > 0 ? std::min(B - 1, max_drafts) : impl_->ndraft, 1, kMaxDrafts);

    // 1. Gather context rows across all slots (flushing any wide > kMaxRows commits directly first).
    int ctx_n[Impl::BatchSlotsWork::kMaxS] = {};
    int ctx_off[Impl::BatchSlotsWork::kMaxS] = {};
    int total_ctx = 0;
    for (int i = 0; i < n_items; ++i) {
        if (items[i].n_new == 0) {
            ctx_n[i] = 0;
            ctx_off[i] = total_ctx;
        } else if (items[i].n_new > kMaxRows) {
            if (items[i].taps_dev == nullptr) {
                err = "dflash2_poly: wide slot requires taps_dev";
                return false;
            }
            if (!context_slot(items[i].slot, items[i].taps_dev, items[i].n_new, items[i].pos0, err)) return false;
            ctx_n[i] = 0;
            ctx_off[i] = total_ctx;
        } else {
            ctx_n[i] = items[i].n_new;
            ctx_off[i] = total_ctx;
            if (!items[i].taps_in_batch) {
                if (items[i].taps_dev == nullptr) {
                    err = "dflash2_poly: slot missing taps_dev";
                    return false;
                }
                if (cudaMemcpyAsync(bw->taps + (size_t) total_ctx * tap_n, items[i].taps_dev,
                                    (size_t) ctx_n[i] * tap_n * sizeof(float), cudaMemcpyDeviceToDevice, impl_->cs) !=
                    cudaSuccess) {
                    err = std::string("dflash2_poly: draft_slots taps copy: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
            total_ctx += ctx_n[i];
        }
    }

    // 2. Populate mapped metadata buffer for both context and block passes.
    // Layout: [0..63] ctx_pos, [64..127] blk_pos, [128..191] blk_tok,
    //         [192..199] anchor_tok, [200..207] anchor_pos, [208..215] epoch, [224..231] greedy draw_meta (zeros)
    int32_t* hm = bw->h_meta;
    std::memset(hm + 224, 0, 8 * sizeof(int32_t));
    for (int i = 0; i < n_items; ++i) {
        const auto& sr = impl_->ring_of(items[i].slot);
        for (int r = 0; r < ctx_n[i]; ++r) hm[ctx_off[i] + r] = (int32_t) (items[i].pos0 + r);
        const int64_t s_pos = items[i].pos0 + items[i].n_new;
        if (!impl_->cfg.use_sliding_window && s_pos > kRing) {
            err = "dflash2_poly: draft_slots context exceeds ring capacity";
            return false;
        }
        for (int r = 0; r < B; ++r) {
            hm[64 + i * B + r] = (int32_t) (s_pos + r);
            hm[128 + i * B + r] = (r == 0) ? items[i].anchor : impl_->cfg.mask_token_id;
        }
        hm[192 + i] = items[i].anchor;
        hm[200 + i] = (int32_t) s_pos;
        hm[208 + i] = sr.epoch;
        if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
            impl_->host_embed_fn(items[i].anchor, bw->h_anchor_embs + (size_t) i * (size_t) N);
        }
    }
    for (int i = 0; i < n_items; ++i) {
        for (int j = 0; j < nd; ++j) ((volatile int32_t*) bw->h_out)[i * Impl::BatchSlotsWork::kOutStride + j] = -1;
    }

    // 3. Batched context pass (reads fc_w and per-layer k_proj/v_proj ONCE across all active slots).
    if (total_ctx > 0) {
        try {
            copy_i32_kernel<<<1, 256, 0, impl_->cs>>>(bw->d_meta, bw->m_meta, Impl::BatchSlotsWork::kMetaWords);
            poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) total_ctx), dim3(64), 0, impl_->cs, bw->d_meta + 0,
                            total_ctx, impl_->rope_inv, bw->rt_ctx);
            if (!bf16) {
                poly_launch_pdl(quant_rows_kernel, dim3((unsigned) ((tap_n / 32 + 7) / 8), (unsigned) total_ctx),
                                dim3(256), 0, impl_->cs, bw->taps, (int) tap_n, reinterpret_cast<int8_t*>(bw->xqc),
                                bw->xdc);
            }
            const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
            float* fco[1] = {bw->fcy};
            impl_->launch_gemm(fcm, fco, 1, bw->taps, bw->xqc, bw->xdc, total_ctx, impl_->cs);
            poly_launch_pdl(rms_quant_kernel, dim3((unsigned) total_ctx), dim3(256), 0, impl_->cs, bw->fcy,
                            impl_->hidden_norm, bf16 ? bw->hctx : (float*) nullptr, N, impl_->cfg.rms_norm_eps,
                            bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(bw->xqc),
                            bf16 ? (float*) nullptr : bw->xdc);
            for (int l = 0; l < impl_->cfg.num_layers; ++l) {
                const auto& L = impl_->layers[(size_t) l];
                const Impl::MatSlot* ms[2] = {&L.k_proj, &L.v_proj};
                float* os[2] = {bw->kc, bw->vc};
                impl_->launch_gemm(ms, os, 2, bw->hctx, bw->xqc, bw->xdc, total_ctx, impl_->cs);
                for (int i = 0; i < n_items; ++i) {
                    if (ctx_n[i] <= 0) continue;
                    const auto& sr = impl_->ring_of(items[i].slot);
                    const size_t off = (size_t) ctx_off[i];
                    if (impl_->kv_bf16) {
                        poly_launch_pdl(kv_ring_bf16_kernel,
                                        dim3((unsigned) ctx_n[i], (unsigned) impl_->cfg.num_kv_heads), dim3(kHd), 0,
                                        impl_->cs, bw->kc + off * (size_t) KV, bw->vc + off * (size_t) KV, L.k_norm,
                                        bw->d_meta + off, bw->rt_ctx + off * 128u, sr.kring_b[l], sr.vring_b[l], kRing,
                                        impl_->cfg.num_kv_heads, impl_->cfg.rms_norm_eps,
                                        l == 0 ? sr.tag : (int64_t*) nullptr, bw->d_meta + 208 + i);
                    } else {
                        poly_launch_pdl(kv_ring_kernel, dim3((unsigned) ctx_n[i], (unsigned) impl_->cfg.num_kv_heads),
                                        dim3(kHd), 0, impl_->cs, bw->kc + off * (size_t) KV, bw->vc + off * (size_t) KV,
                                        L.k_norm, bw->d_meta + off, bw->rt_ctx + off * 128u, sr.kring[l], sr.vring[l],
                                        kRing, impl_->cfg.num_kv_heads, impl_->cfg.rms_norm_eps,
                                        l == 0 ? sr.tag : (int64_t*) nullptr, bw->d_meta + 208 + i);
                    }
                    check_kernel("draft_slots_kv_ring");
                }
            }
        } catch (const std::exception& e) {
            err = std::string("dflash2_poly: draft_slots ctx: ") + e.what();
            return false;
        }
    }

    // 4. Batched Block + Head + TopK + Selector pass (captured per (n_items, nd, slots[]) graph).
    auto record_batch_block = [&](cudaStream_t st) -> bool {
        try {
            const int B_all = n_items * B;
            const int M_head = n_items * nd;
            copy_i32_kernel<<<1, 256, 0, st>>>(bw->d_meta, bw->m_meta, Impl::BatchSlotsWork::kMetaWords);
            poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) B_all), dim3(64), 0, st, bw->d_meta + 64, B_all,
                            impl_->rope_inv, bw->rt_blk);
            if (impl_->embed_kind == Impl::EmbedKind::kDeviceBuf) {
                poly_launch_pdl(embed_gather_kernel, dim3((unsigned) ((N + 255) / 256), (unsigned) B_all), dim3(256),
                                0, st, static_cast<const uint8_t*>(impl_->tok_embd_dev), impl_->tok_embd_type,
                                impl_->tok_embd_vocab, bw->d_meta + 128, N, bw->h);
            } else if (impl_->embed_kind == Impl::EmbedKind::kCallback) {
                impl_->embed_fn(bw->d_meta + 128, B_all, bw->h, st);
            } else {
                poly_launch_pdl(host_embed_fill_slots_kernel, dim3((unsigned) ((N + 255) / 256), (unsigned) n_items),
                                dim3(256), 0, st, bw->m_anchor_embs, impl_->mask_emb_dev, bw->h, N, B, n_items);
            }
            poly_launch_pdl(rms_quant_kernel, dim3((unsigned) B_all), dim3(256), 0, st, bw->h,
                            impl_->layers[0].input_norm, bw->xn, N, impl_->cfg.rms_norm_eps,
                            bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(bw->xqp),
                            bf16 ? (float*) nullptr : bw->xdp);
            for (int l = 0; l < impl_->cfg.num_layers; ++l) {
                const auto& L = impl_->layers[(size_t) l];
                {
                    const Impl::MatSlot* m[1] = {&L.attn_conv_proj};
                    float* y[1] = {bw->dyn};
                    impl_->launch_gemm(m, y, 1, bw->xn, bw->xqp, bw->xdp, B_all, st);
                }
                poly_launch_pdl(conv_quant_kernel, dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) B_all), dim3(256), 0,
                                st, bw->xn, bw->dyn, dyn_stride, L.attn_conv_base, N, G,
                                bf16 ? bw->xc : (float*) nullptr,
                                bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(bw->xqp),
                                bf16 ? (float*) nullptr : bw->xdp, B);
                {
                    const Impl::MatSlot* m[3] = {&L.q_proj, &L.k_proj, &L.v_proj};
                    float* y[3] = {bw->q, bw->k, bw->v};
                    impl_->launch_gemm(m, y, 3, bw->xc, bw->xqp, bw->xdp, B_all, st);
                }
                poly_launch_pdl(norm_rope_qk_kernel,
                                dim3((unsigned) B_all, (unsigned) (impl_->cfg.num_heads + impl_->cfg.num_kv_heads)),
                                dim3(kHd), 0, st, bw->q, bw->k, L.q_norm, L.k_norm, bw->rt_blk, bw->qn, bw->kblk,
                                impl_->cfg.num_heads, impl_->cfg.num_kv_heads, impl_->cfg.rms_norm_eps);
                for (int i = 0; i < n_items; ++i) {
                    const auto& sr = impl_->ring_of(items[i].slot);
                    const float* qn_i = bw->qn + (size_t) i * (size_t) B * (size_t) HQ;
                    const float* kblk_i = bw->kblk + (size_t) i * (size_t) B * (size_t) KV;
                    const float* v_i = bw->v + (size_t) i * (size_t) B * (size_t) KV;
                    float* ao_i = bw->ao + (size_t) i * (size_t) B * (size_t) HQ;
                    uint8_t* xqp_i = bw->xqp + (size_t) i * (size_t) B * (size_t) HQ;
                    float* xdp_i = bw->xdp + (size_t) i * (size_t) B * (size_t) (HQ / 32);
                    impl_->launch_attention_for(l, sr, qn_i, kblk_i, v_i, bw->d_meta + 200 + i, bw->d_meta + 208 + i,
                                                bw->part, ao_i, xqp_i, xdp_i, st, 0);
                }
                {
                    const Impl::MatSlot* m[1] = {&L.o_proj};
                    float* y[1] = {bw->o};
                    impl_->launch_gemm(m, y, 1, bw->ao, bw->xqp, bw->xdp, B_all, st);
                }
                poly_launch_pdl(conv_rms_quant_kernel, dim3((unsigned) B_all), dim3(1024), 0, st, bw->o,
                                bw->dyn + dyn_half, dyn_stride, L.attn_conv_base + 2 * N, bw->h, L.post_attn_norm,
                                bw->xn, N, G, impl_->cfg.rms_norm_eps,
                                bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(bw->xqp),
                                bf16 ? (float*) nullptr : bw->xdp, B);
                {
                    const Impl::MatSlot* m[1] = {&L.mlp_conv_proj};
                    float* y[1] = {bw->dyn};
                    impl_->launch_gemm(m, y, 1, bw->xn, bw->xqp, bw->xdp, B_all, st);
                }
                poly_launch_pdl(conv_quant_kernel, dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) B_all), dim3(256), 0,
                                st, bw->xn, bw->dyn, dyn_stride, L.mlp_conv_base, N, G,
                                bf16 ? bw->xc : (float*) nullptr,
                                bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(bw->xqp),
                                bf16 ? (float*) nullptr : bw->xdp, B);
                {
                    const Impl::MatSlot* m[2] = {&L.gate_proj, &L.up_proj};
                    float* y[2] = {bw->gate, bw->up};
                    impl_->launch_gemm(m, y, 2, bw->xc, bw->xqp, bw->xdp, B_all, st);
                }
                poly_launch_pdl(swiglu_quant_kernel, dim3((unsigned) ((I / 32 + 7) / 8), (unsigned) B_all), dim3(256),
                                0, st, bw->gate, bw->up, I, bf16 ? bw->swi : (float*) nullptr,
                                bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(bw->xqp),
                                bf16 ? (float*) nullptr : bw->xdp);
                {
                    const Impl::MatSlot* m[1] = {&L.down_proj};
                    float* y[1] = {bw->mlp};
                    impl_->launch_gemm(m, y, 1, bw->swi, bw->xqp, bw->xdp, B_all, st);
                }
                const float* next_gamma =
                    (l + 1 < impl_->cfg.num_layers) ? impl_->layers[(size_t) (l + 1)].input_norm : impl_->final_norm;
                float* next_out = (l + 1 < impl_->cfg.num_layers) ? bw->xn : bw->fn;
                const bool quant_next = (!bf16) && (l + 1 < impl_->cfg.num_layers);
                poly_launch_pdl(conv_rms_quant_kernel, dim3((unsigned) B_all), dim3(1024), 0, st, bw->mlp,
                                bw->dyn + dyn_half, dyn_stride, L.mlp_conv_base + 2 * N, bw->h, next_gamma, next_out, N,
                                G, impl_->cfg.rms_norm_eps,
                                quant_next ? reinterpret_cast<int8_t*>(bw->xqp) : (int8_t*) nullptr,
                                quant_next ? bw->xdp : (float*) nullptr, B);
            }

            poly_launch_pdl(gather_slot_rows_kernel, dim3((unsigned) M_head), dim3(256), 0, st, bw->fn, B, 1, nd, N,
                            bw->fn_draft);
            if (!bf16) {
                poly_launch_pdl(quant_rows_kernel, dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) M_head), dim3(256), 0,
                                st, bw->fn_draft, N, reinterpret_cast<int8_t*>(bw->xqp), bw->xdp);
            }
            auto quantize_q8_1_batched = [&](const float* src, void* dst, int cols) {
                const size_t xq_col_bytes = (size_t) (N / 32) * 36u;
                for (int c0 = 0; c0 < cols; c0 += 8) {
                    const int nc = std::min(8, cols - c0);
                    kernels::native_quantize_q8_1(src + (size_t) c0 * N,
                                                  static_cast<uint8_t*>(dst) + (size_t) c0 * xq_col_bytes, N, nc, st);
                }
            };
            if (impl_->screen_table != nullptr) {
                quantize_q8_1_batched(bw->fn_draft, bw->xq_head, M_head);
                draft_head_screen_topk(impl_->screen_table, impl_->head_w, impl_->head_type, bw->xq_head, bw->fn_draft,
                                       N, impl_->n_dvocab, M_head, kTopK, impl_->head_scale, impl_->dvocab,
                                       bw->screen_scratch, bw->topval, bw->toptok, st);
            } else {
                if (impl_->q4_head != nullptr) {
                    q4_draft_head_gemv(impl_->q4_head, bw->fn_draft, bw->q4_act, bw->logits, N, impl_->n_dvocab, M_head,
                                       impl_->head_scale, st);
                } else if (impl_->head_type == 0u) {
                    for (int c0 = 0; c0 < M_head; c0 += 8) {
                        const int nc = std::min(8, M_head - c0);
                        gemv_f32(static_cast<const float*>(impl_->head_w), bw->fn_draft + (size_t) c0 * N,
                                 bw->logits + (size_t) c0 * impl_->n_dvocab, N, (int) impl_->n_dvocab,
                                 (int) impl_->n_dvocab, nc, st);
                    }
                    if (impl_->head_scale != 1.0f)
                        axpy(bw->logits, impl_->head_scale, bw->logits, (int) (M_head * impl_->n_dvocab), false, st);
                } else if (impl_->head_type == 30u) {
                    for (int c0 = 0; c0 < M_head; c0 += 8) {
                        const int nc = std::min(8, M_head - c0);
                        gemv_bf16(static_cast<const uint16_t*>(impl_->head_w), bw->fn_draft + (size_t) c0 * N,
                                  bw->logits + (size_t) c0 * impl_->n_dvocab, N, (int) impl_->n_dvocab,
                                  (int) impl_->n_dvocab, nc, st);
                    }
                    if (impl_->head_scale != 1.0f)
                        axpy(bw->logits, impl_->head_scale, bw->logits, (int) (M_head * impl_->n_dvocab), false, st);
                } else {
                    quantize_q8_1_batched(bw->fn_draft, bw->xq_head, M_head);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
                    static const bool head_mma_on = [] {
                        const char* e = std::getenv("STRATA_POLY_DF2_HEAD_MMA");
                        return !(e && e[0] == '0');
                    }();
                    if (!(head_mma_on && wide_mmvq::enabled() &&
                          wide_mmvq::run((int) impl_->head_type, impl_->head_w, bw->xq_head, bw->logits, N,
                                         (int) impl_->n_dvocab, M_head, st)))
#endif
                    {
#if defined(STRATA_POLY_HIP_F16_WMMA)
                        if (impl_->head_type == 14u &&
                            hip_q6k_head_mul(impl_->head_w, bw->xq_head, bw->logits, N, (int) impl_->n_dvocab,
                                             M_head, st)) {
                            // gfx1151 1-pass Q6_K LM head for multi-slot DFlash2
                        } else
#endif
                        {
                            const size_t xq_col_bytes = (size_t) (N / 32) * 36u;
                            for (int c0 = 0; c0 < M_head; c0 += 8) {
                                const int nc = std::min(8, M_head - c0);
                                kernels::native_mmvq((int) impl_->head_type, impl_->head_w,
                                                     static_cast<const uint8_t*>(bw->xq_head) +
                                                         (size_t) c0 * xq_col_bytes,
                                                     bw->logits + (size_t) c0 * impl_->n_dvocab, N,
                                                     (int) impl_->n_dvocab, nc, st);
                            }
                        }
                    }
                    if (impl_->head_scale != 1.0f)
                        axpy(bw->logits, impl_->head_scale, bw->logits, (int) (M_head * impl_->n_dvocab), false, st);
                }
                float* cval = reinterpret_cast<float*>(bw->topscratch);
                int32_t* cidx = reinterpret_cast<int32_t*>(bw->topscratch + (size_t) M_head * kTopBlocks * kTopK);
                poly_launch_pdl(topk_part_kernel, dim3((unsigned) M_head, (unsigned) kTopBlocks), dim3(256), 0, st,
                                bw->logits, (int) impl_->n_dvocab, cval, cidx);
                poly_launch_pdl(topk_merge_kernel, dim3((unsigned) M_head), dim3(256), 0, st, cval, cidx, impl_->dvocab,
                                kTopBlocks, bw->topval, bw->toptok);
            }
            {
                const Impl::MatSlot* m[1] = {&impl_->sel_proj_w};
                float* y[1] = {bw->hsel};
                impl_->launch_gemm(m, y, 1, bw->fn_draft, bw->xqp, bw->xdp, M_head, st);
            }
            for (int i = 0; i < n_items; ++i) {
                const float* hsel_i = bw->hsel + (size_t) i * (size_t) nd * (size_t) impl_->cfg.selector_rank;
                const float* topval_i = bw->topval + (size_t) i * (size_t) nd * (size_t) kTopK;
                const int32_t* toptok_i = bw->toptok + (size_t) i * (size_t) nd * (size_t) kTopK;
                int32_t* out_t_i = bw->out_tok + (size_t) i * Impl::BatchSlotsWork::kOutStride;
                float* out_p_i = bw->out_prob + (size_t) i * Impl::BatchSlotsWork::kOutStride;
                if (impl_->cb_q4) {
                    poly_launch_pdl(select_kernel<true>, dim3(1), dim3(256), 0, st, hsel_i, topval_i, toptok_i,
                                    impl_->pred_cb, impl_->succ_cb, impl_->cfg.selector_rank, nd,
                                    impl_->cfg.vocab_size, impl_->cfg.output_multiplier, impl_->cfg.logit_softcap,
                                    bw->d_meta + 192 + i, out_t_i, out_p_i, bw->d_meta + 224, (int32_t*) nullptr,
                                    (float*) nullptr);
                } else {
                    poly_launch_pdl(select_kernel<false>, dim3(1), dim3(256), 0, st, hsel_i, topval_i, toptok_i,
                                    impl_->pred_cb, impl_->succ_cb, impl_->cfg.selector_rank, nd,
                                    impl_->cfg.vocab_size, impl_->cfg.output_multiplier, impl_->cfg.logit_softcap,
                                    bw->d_meta + 192 + i, out_t_i, out_p_i, bw->d_meta + 224, (int32_t*) nullptr,
                                    (float*) nullptr);
                }
            }
            check_kernel("draft_slots_block");
        } catch (const std::exception& e) {
            err = std::string("dflash2_poly: draft_slots block: ") + e.what();
            return false;
        }
        return true;
    };

    if (impl_->graphs_on) {
        cudaGraphExec_t exec = nullptr;
        for (const auto& ge : bw->graphs) {
            if (ge.n_slots == n_items && ge.nd == nd) {
                bool same = true;
                for (int i = 0; i < n_items; ++i) {
                    if (ge.slots[i] != items[i].slot) {
                        same = false;
                        break;
                    }
                }
                if (same) {
                    exec = ge.exec;
                    break;
                }
            }
        }
        if (exec == nullptr) {
            if (total_ctx > 0 && cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
                err = std::string("dflash2_poly: draft_slots pre-capture sync: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
            const Clock::time_point tc = Clock::now();
            if (cudaStreamBeginCapture(impl_->cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                err = "dflash2_poly: draft_slots begin capture failed";
                return false;
            }
            bool ok = false;
            {
                Df2PdlScope pdl(impl_->pdl_on);
                ok = record_batch_block(impl_->cs);
            }
            cudaGraph_t graph = nullptr;
            cudaError_t ce = cudaStreamEndCapture(impl_->cs, &graph);
            if (!ok) {
                if (graph) cudaGraphDestroy(graph);
                return false;
            }
            if (ce == cudaSuccess) ce = cudaGraphInstantiate(&exec, graph, 0);
            if (graph) cudaGraphDestroy(graph);
            if (ce != cudaSuccess) {
                err = std::string("dflash2_poly: draft_slots capture: ") + cudaGetErrorString(ce);
                return false;
            }
            if (cudaGraphUpload(exec, impl_->cs) != cudaSuccess || cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
                (void) cudaGetLastError();
            }
            if (bw->graphs.size() >= 16) {
                if (bw->graphs.front().exec) cudaGraphExecDestroy(bw->graphs.front().exec);
                bw->graphs.erase(bw->graphs.begin());
            }
            Impl::BatchSlotsWork::GraphEntry ge{};
            ge.n_slots = n_items;
            ge.nd = nd;
            for (int i = 0; i < n_items; ++i) ge.slots[i] = items[i].slot;
            ge.exec = exec;
            bw->graphs.push_back(ge);
            ms_capture += ms_since(tc);
        }
        if (cudaGraphLaunch(exec, impl_->cs) != cudaSuccess) {
            err = std::string("dflash2_poly: draft_slots graph launch: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    } else {
        if (!record_batch_block(impl_->cs)) return false;
    }

    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: draft_slots sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }

    const float* hp = reinterpret_cast<const float*>(bw->h_out + Impl::BatchSlotsWork::kMaxS * Impl::BatchSlotsWork::kOutStride);
    const int k_max = B - 1;
    for (int i = 0; i < n_items; ++i) {
        for (int j = 0; j < k_max; ++j) {
            const bool made = j < nd;
            items[i].out_drafts[j] = made ? bw->h_out[i * Impl::BatchSlotsWork::kOutStride + j] : 0;
            if (items[i].out_probs) {
                items[i].out_probs[j] = made ? hp[i * Impl::BatchSlotsWork::kOutStride + j] : 0.0f;
            }
        }
    }
    ms_batch_slots += ms_since(t0);
    ++batch_slot_rounds;
    return true;
}

}  // namespace strata::poly
