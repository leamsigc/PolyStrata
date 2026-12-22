// src/poly/dmtp_poly.cu - standalone DMTP (Native MTP + Hyper-Connected DFlash2 Cascade) drafter for strata-poly.
//
// See dmtp_poly.hpp for architecture overview.
// Zero edits to upstream Strata core: lives strictly in engine/src/poly/ and links only public headers plus
// fattn.hpp (fdec_xor_warmup + fdec_xor_ring_f16/q8) and draft_head_q4.hpp.
#include "dmtp_poly.hpp"
#include "dflash2_poly.hpp"
#include "dmtp_ops.cuh"
#include "draft_head_q4.hpp"
#include "draft_head_screen.hpp"
#include "fattn.hpp"
#include "poly_pdl.hpp"
#include "wide_mmvq.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/poly/kernels.hpp"

#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#include <cuda_fp8.h>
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

struct PolyPdlScope {
    bool prev_poly = false;
#if !defined(__HIPCC__)
    bool prev_kern = false;
#endif
    explicit PolyPdlScope(bool on) {
        prev_poly = poly_pdl_scope();
        poly_pdl_scope() = on;
#if !defined(__HIPCC__)
        prev_kern = strata::kernels::pdl_scope();
        if (on) strata::kernels::pdl_scope() = true;
#endif
    }
    ~PolyPdlScope() {
        poly_pdl_scope() = prev_poly;
#if !defined(__HIPCC__)
        strata::kernels::pdl_scope() = prev_kern;
#endif
    }
};

inline void check_kernel(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dmtp_poly kernel %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("dmtp_poly kernel ") + what + ": " + cudaGetErrorString(e));
    }
}

inline bool alloc_mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, std::max<size_t>(bytes, 64), cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define POLY_DMTP_TC_SM80 1
#else
#define POLY_DMTP_TC_SM80 0
#endif

constexpr int kTopBlocks = 64;
constexpr int kMaxTopBlocks = 256;
constexpr int kTopK = 16;

// ============================================================================
// Tensor Core / NVFP4 / BF16 primitives (SM80+ CUDA, clean fallbacks on HIP)
// ============================================================================

#if POLY_DMTP_TC_SM80
__device__ __forceinline__ void mma_bf16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                  uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                 uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t f2bf16x2(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

__device__ __forceinline__ uint32_t f2f16x2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

__device__ __forceinline__ uint32_t e2m1x2_to_f16x2_bits(uint32_t byte_val) {
    const uint32_t sel = ((byte_val & 7u) << 4) | (((byte_val >> 4) & 7u) << 12);
    return __byte_perm(0x3E3C3800u, 0x46444240u, sel) | ((byte_val & 0x08u) << 12) | ((byte_val & 0x80u) << 24);
}

__device__ __forceinline__ __half2 ue4m3_to_h2(uint8_t sb) {
    const uint32_t clean = (sb < 0x7Fu) ? (uint32_t) sb : 0u;
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) clean, __NV_E4M3);
    const __half2 h2 = *reinterpret_cast<const __half2*>(&hr);
    return __half2half2(__low2half(h2));
}

__device__ __forceinline__ uint32_t e2m1x2_scaled_f16x2(uint32_t byte_val, __half2 s2) {
    const uint32_t bits = e2m1x2_to_f16x2_bits(byte_val);
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&bits), s2);
    uint32_t out;
    memcpy(&out, &h, 4);
    return out;
}
#endif

// ============================================================================
// Load-time weight conversion & quantization kernels (zero external packing)
// ============================================================================

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n, float add) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = dmtp_ops::bf16f(src[i]) + add;
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint32_t u = __float_as_uint(src[i]);
        const uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
        dst[i] = (uint16_t) (r >> 16);
    }
}

__global__ void bf16_to_f32_rows_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = dmtp_ops::bf16f(src[i]);
}

// BF16 row-major [n_out, n_in] -> 256-step tiled Q8_0 (8 rows x 8 blocks of 32 = 256 elems per step).
// Supports all n_in divisible by 256 (including mix.up / cond_up with K = 256).
__global__ void bf16_to_q8_tile256_kernel(const uint16_t* __restrict__ src, int8_t* __restrict__ qs,
                                          __half* __restrict__ dpl, int n_in, int64_t n_blocks) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const int nb = n_in / 32;
    const int64_t row = b / nb;
    const int blk = (int) (b % nb);
    const int64_t g = row / 8;
    const int r = (int) (row % 8);
    const int st = blk / 8;
    const int bi = blk % 8;

    const uint16_t* s = src + b * 32;
    float v[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = dmtp_ops::bf16f(s[i]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const float d = fminf(amax / 127.0f, 65504.0f);
    const __half dh = __float2half_rn(d);
    const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
    dpl[g * 8 * nb + (int64_t) st * 64 + r * 8 + bi] = dh;
    int8_t* o = qs + g * 8 * n_in + (int64_t) st * 2048 + r * 256 + bi * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        int q = __float2int_rn(v[i] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        o[i] = (int8_t) q;
    }
}

// BF16 row-major [n_out, n_in] -> 256-step tiled NVFP4-G16 (8 rows x 16 groups of 16 elems per step).
// Each 16-elem group stores 8 nibble bytes (low nibble = even elem, high = odd) + 1 UE4M3 FP8 scale byte.
#if !defined(__HIPCC__)
__device__ __forceinline__ uint8_t encode_e2m1(float x) {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float ax = fabsf(x);
    uint8_t mag = 0u;
    if (ax >= 5.0f) mag = 7u;       // 6.0
    else if (ax >= 3.5f) mag = 6u;  // 4.0
    else if (ax >= 2.5f) mag = 5u;  // 3.0
    else if (ax >= 1.75f) mag = 4u; // 2.0
    else if (ax >= 1.25f) mag = 3u; // 1.5
    else if (ax >= 0.75f) mag = 2u; // 1.0
    else if (ax >= 0.25f) mag = 1u; // 0.5
    return sign | mag;
}

__global__ void bf16_to_nvfp4_tile256_kernel(const uint16_t* __restrict__ src, uint8_t* __restrict__ qs,
                                             uint8_t* __restrict__ spl, int n_in, int64_t n_groups) {
    const int64_t grp = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (grp >= n_groups) return;
    const int ng = n_in / 16;
    const int64_t row = grp / ng;
    const int gi = (int) (grp % ng);
    const int64_t g8 = row / 8;
    const int r = (int) (row % 8);
    const int st = gi / 16;
    const int bi = gi % 16;

    const uint16_t* s = src + grp * 16;
    float v[16];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = dmtp_ops::bf16f(s[i]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const float raw_d = fminf(amax / 6.0f, 448.0f);
    uint8_t sb = (uint8_t) __nv_cvt_float_to_fp8(raw_d, __NV_SATFINITE, __NV_E4M3);
    sb &= 0x7Fu;
    if (sb >= 0x7Fu) sb = 0x7Eu;
    // Decode exact UE4M3 scale back to float for accurate quantization
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) sb, __NV_E4M3);
    const __half2 h2 = *reinterpret_cast<const __half2*>(&hr);
    const float d = __half2float(__low2half(h2));
    const float inv = d > 0.0f ? (1.0f / d) : 0.0f;

    spl[g8 * 8 * ng + (int64_t) st * 128 + r * 16 + bi] = sb;
    uint8_t* o = qs + g8 * 8 * (n_in / 2) + (int64_t) st * 1024 + r * 128 + bi * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t q0 = encode_e2m1(v[2 * i] * inv);
        const uint8_t q1 = encode_e2m1(v[2 * i + 1] * inv);
        o[i] = (uint8_t) (q0 | (q1 << 4));
    }
}
#endif

// BF16 [rows, rank] -> Q4_0 rows (18 B / 32 vals), for optional Q4_0 selector codebooks.
__global__ void bf16_to_q4_rows_kernel(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst,
                                       int64_t n_blocks) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const uint16_t* s = src + b * 32;
    float v[32];
    float amax = 0.0f, mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = dmtp_ops::bf16f(s[i]);
        const float a = fabsf(v[i]);
        if (a > amax) {
            amax = a;
            mx = v[i];
        }
    }
    const float d = mx / -8.0f;
    const __half dh = __float2half_rn(d);
    const float inv = d != 0.0f ? (1.0f / d) : 0.0f;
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
// Device embedding gather, host-embed fill, staging copies, tap helpers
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
    if (tok_type == 0u) {
        v = reinterpret_cast<const float*>(tok_embd)[tok * n_embd + i];
    } else if (tok_type == 1u) {
        v = __half2float(reinterpret_cast<const __half*>(tok_embd)[tok * n_embd + i]);
    } else if (tok_type == 30u) {
        v = dmtp_ops::bf16f(reinterpret_cast<const uint16_t*>(tok_embd)[tok * n_embd + i]);
    } else if (tok_type == 2u) {
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 18u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const int j = i & 31;
        const uint8_t b = blk[2 + (j & 15)];
        const int q = (j < 16) ? (b & 15) : (b >> 4);
        v = (float) (q - 8) * d;
    } else if (tok_type == 6u) {
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 22u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const uint32_t qh = (uint32_t) blk[2] | ((uint32_t) blk[3] << 8) | ((uint32_t) blk[4] << 16) |
                            ((uint32_t) blk[5] << 24);
        const int j = i & 31, jl = j & 15;
        const uint8_t b = blk[6 + jl];
        const int lo4 = (j < 16) ? (b & 15) : (b >> 4);
        const int hi1 = (j < 16) ? (((qh >> jl) & 1u) << 4) : (((qh >> (jl + 16)) & 1u) << 4);
        v = (float) ((lo4 | hi1) - 16) * d;
    } else if (tok_type == 8u) {
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 34u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        v = d * (float) (int8_t) blk[2 + (i & 31)];
    } else if (tok_type == 12u) {
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 8) + (i >> 8)) * 144u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const float dmin = __half2float(__ushort_as_half((uint16_t) blk[2] | ((uint16_t) blk[3] << 8)));
        const int rem = i & 255, sb = rem >> 5, l = rem & 31;
        uint8_t s0, m0;
        k4_scale_min(sb, blk + 4, s0, m0);
        const uint8_t b = blk[16 + 32 * (sb >> 1) + l];
        const int qv = (sb & 1) ? (b >> 4) : (b & 15);
        v = d * (float) s0 * (float) qv - dmin * (float) m0;
    } else if (tok_type == 13u) {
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
    } else if (tok_type == 14u) {
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 8) + (i >> 8)) * 210u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[208] | ((uint16_t) blk[209] << 8)));
        const int rem = i & 255;
        const int half = rem >> 7, rem128 = rem & 127, q_grp = rem128 >> 5, l = rem128 & 31;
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
    } else if (tok_type == 20u) {
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 18u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const int j = i & 31;
        const uint8_t b = blk[2 + (j & 15)];
        const int q = (j < 16) ? (b & 15) : (b >> 4);
        v = d * (float) kIq4NlValues[q];
    } else if (tok_type == 23u) {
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

// Fill block embeddings [B][N] from mapped [2][N] ([E(anchor), E(T1)]) + GPU-cached [B-2][N] (MASK+1..MASK+6).
__global__ void host_embed_fill_dmtp_kernel(const float* pair_emb, const float* __restrict__ mask_rows,
                                            float* out, int n_embd, int B) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    out[i] = pair_emb[i];
    out[(size_t) n_embd + i] = pair_emb[(size_t) n_embd + i];
    for (int r = 2; r < B; ++r) {
        out[(size_t) r * n_embd + i] = mask_rows[(size_t) (r - 2) * n_embd + i];
    }
}

__global__ void copy_i32_kernel(int32_t* dst, const int32_t* src, int n) {
    poly_pdl_trigger();
    const int i = threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void pack_dmtp_outputs_kernel(const int32_t* t1_tok, const float* t1_prob,
                                         const int32_t* d_ids, const float* d_conf, int n_dflash,
                                         int32_t* m_ids, float* m_conf) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int i = threadIdx.x;
    if (i == 0) {
        m_ids[0] = *t1_tok;
        m_conf[0] = *t1_prob;
    } else if (i <= n_dflash) {
        m_ids[i] = d_ids[i - 1];
        m_conf[i] = d_conf[i - 1];
    }
}

__global__ void tap_copy_rows_kernel(const float* __restrict__ src, int64_t src_stride, float* __restrict__ out,
                                     int64_t out_stride, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    out[(size_t) r * out_stride + i] = src[(size_t) r * src_stride + i];
}

// ============================================================================
// Planar Q8 quantization + context RMSNorm + SwiGLU helpers
// ============================================================================

__global__ void quant_rows_kernel(const float* x, int K, int8_t* xq, float* xd) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int col = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (blk * 32 >= K) return;
    dmtp_ops::quant_q8_block(x[(size_t) col * K + blk * 32 + lane], blk, col, K, xq, xd);
}

// Context hidden_norm (gamma already has +1.0 folded at load) + optional planar Q8 quant.
__global__ void __launch_bounds__(256)
ctx_rms_quant_kernel(const float* h, const float* __restrict__ gamma_eff, float* xn, int N, float eps,
                     int8_t* xq, float* xd) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int col = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[8];
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = h[(size_t) col * N + i];
        ss = fmaf(v, v, ss);
    }
    ss = dmtp_ops::wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) N + eps);
    for (int blk = warp; blk * 32 < N; blk += 8) {
        const int i = blk * 32 + lane;
        const float v = h[(size_t) col * N + i] * scale * gamma_eff[i];
        if (xn) xn[(size_t) col * N + i] = v;
        if (xq) dmtp_ops::quant_q8_block(v, blk, col, N, xq, xd);
    }
}

__global__ void __launch_bounds__(256)
swiglu_quant_kernel(const float* gate, const float* up, int I, float* out, int8_t* xq, float* xd) {
    poly_pdl_trigger();
    poly_pdl_wait();
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= I) return;
    const size_t i = (size_t) b * I + blk * 32 + lane;
    const float g = gate[i];
    const float y = (g / (1.0f + expf(-g))) * up[i];
    if (out) out[i] = y;
    if (xq) dmtp_ops::quant_q8_block(y, blk, b, I, xq, xd);
}

// ============================================================================
// Multi-segment GEMM kernels (BF16 TC/FP32, Q8 256-step TC/dp4a, NVFP4 256-step TC)
// ============================================================================

struct DmtpSeg {
    const void* q = nullptr;      // BF16 weights, Q8 int8 plane, or NVFP4 nibble plane
    const void* d = nullptr;      // Q8 __half scale plane or NVFP4 uint8 UE4M3 scale plane
    float* y = nullptr;
    int row0 = 0;
    int n_out = 0;
};

struct DmtpSegs {
    int n_seg = 0;
    int total_rows = 0;
    DmtpSeg s[3];
};

__device__ __forceinline__ DmtpSeg pick_seg(const DmtpSegs& segs, int row_g) {
    for (int i = 0; i < segs.n_seg; ++i) {
        if (row_g < segs.s[i].row0 + segs.s[i].n_out) return segs.s[i];
    }
    return segs.s[segs.n_seg - 1];
}

// sm_80+ INT8 Tensor Core GEMM for 256-element-step tiled Q8_0 (ncols <= 8; supports K = 256, 512, 2048, 4096, 8192, 10240).
__global__ void __launch_bounds__(128)
gemm_q8_tc256_kernel(DmtpSegs segs, const int8_t* xq, const float* xd, int n_in, int ncols) {
#if POLY_DMTP_TC_SM80
    __shared__ alignas(16) int8_t s_xq[8][256];
    __shared__ float s_xd[8][8];
    __shared__ float s_out[4][16][8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int t0 = 2 * tig, t1 = t0 + 1;

    const int row_g = blockIdx.x * 16;
    if (row_g >= segs.total_rows) return;
    const DmtpSeg sg = pick_seg(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5;       // 32-elem blocks per row
    const int steps = nb >> 3;      // 256-elem steps per row (8 blocks per step)

    const uint8_t* base_q0 = static_cast<const uint8_t*>(sg.q) + (size_t) row0 * n_in;
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * n_in;
    const __half* base_d0 = static_cast<const __half*>(sg.d) + (size_t) row0 * nb;
    const __half* base_d1 = base_d0 + (size_t) 8 * nb;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_in_i4 = n_in >> 4;
    const int4* xq4 = reinterpret_cast<const int4*>(xq);

    poly_pdl_trigger();
    poly_pdl_wait();

    for (int st = 0; st < steps; ++st) {
        const int tot_i4 = ncols * 16;   // 256 bytes = 16 int4 per col
        for (int i = tid; i < tot_i4; i += 128) {
            const int c = i >> 4, k4 = i & 15;
            *reinterpret_cast<int4*>(&s_xq[c][k4 * 16]) = dmtp_ops::ldg(xq4 + (size_t) c * n_in_i4 + st * 16 + k4);
        }
        if (tid < ncols * 8) {
            const int c = tid >> 3, bi = tid & 7;
            s_xd[c][bi] = dmtp_ops::ldg(xd + (size_t) c * nb + st * 8 + bi);
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int bi = warp + s * 4;
            const uint8_t* p0 = base_q0 + (size_t) st * 2048 + g * 256 + bi * 32;
            const uint8_t* p1 = base_q1 + (size_t) st * 2048 + g * 256 + bi * 32;
            const uint32_t a0 = dmtp_ops::ldg(reinterpret_cast<const uint32_t*>(p0 + tig * 4));
            const uint32_t a2 = dmtp_ops::ldg(reinterpret_cast<const uint32_t*>(p0 + 16 + tig * 4));
            const uint32_t a1 = dmtp_ops::ldg(reinterpret_cast<const uint32_t*>(p1 + tig * 4));
            const uint32_t a3 = dmtp_ops::ldg(reinterpret_cast<const uint32_t*>(p1 + 16 + tig * 4));
            const float dw0 = __half2float(dmtp_ops::ldg(base_d0 + (size_t) st * 64 + g * 8 + bi));
            const float dw1 = __half2float(dmtp_ops::ldg(base_d1 + (size_t) st * 64 + g * 8 + bi));
            const uint32_t b0 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + tig * 4]) : 0u;
            const uint32_t b1 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + 16 + tig * 4]) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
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

// sm_80+ batched INT8 Tensor Core GEMM for context commits (up to 64 cols/CTA, 256-elem steps).
__global__ void __launch_bounds__(128)
gemm_q8_batch_tc256_kernel(DmtpSegs segs, const int8_t* xq, const float* xd, int n_in, int ncols) {
#if POLY_DMTP_TC_SM80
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

    const DmtpSeg sg = pick_seg(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5, steps = nb >> 3;
    const int n_in_i4 = n_in >> 4;
    const int4* xq4 = reinterpret_cast<const int4*>(xq);

    const uint8_t* base_q0 = static_cast<const uint8_t*>(sg.q) + (size_t) row0 * n_in;
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * n_in;
    const __half* base_d0 = static_cast<const __half*>(sg.d) + (size_t) row0 * nb;
    const __half* base_d1 = base_d0 + (size_t) 8 * nb;

    float acc[8][4];
#pragma unroll
    for (int ct = 0; ct < 8; ++ct) acc[ct][0] = acc[ct][1] = acc[ct][2] = acc[ct][3] = 0.0f;

    const int tot_i4 = nc * 8;
    const int tot_d = nc * 4;
    poly_pdl_trigger();
    poly_pdl_wait();

    for (int st = 0; st < steps; ++st) {
        for (int s = 0; s < 2; ++s) {
            for (int i = tid; i < tot_i4; i += 128) {
                const int c = i >> 3, k4 = i & 7;
                *reinterpret_cast<int4*>(&s_xq[c][k4 * 16]) =
                    dmtp_ops::ldg(xq4 + (size_t) (c_base + c) * n_in_i4 + st * 16 + s * 8 + k4);
            }
            for (int i = tid; i < tot_d; i += 128) {
                const int c = i >> 2, bi4 = i & 3;
                s_xd[c][bi4] = dmtp_ops::ldg(xd + (size_t) (c_base + c) * nb + st * 8 + s * 4 + bi4);
            }
            __syncthreads();

            const int bi = s * 4 + warp;
            const uint8_t* p0 = base_q0 + (size_t) st * 2048 + g * 256 + bi * 32;
            const uint8_t* p1 = base_q1 + (size_t) st * 2048 + g * 256 + bi * 32;
            const uint32_t a0 = dmtp_ops::ldg(reinterpret_cast<const uint32_t*>(p0 + tig * 4));
            const uint32_t a2 = dmtp_ops::ldg(reinterpret_cast<const uint32_t*>(p0 + 16 + tig * 4));
            const uint32_t a1 = dmtp_ops::ldg(reinterpret_cast<const uint32_t*>(p1 + tig * 4));
            const uint32_t a3 = dmtp_ops::ldg(reinterpret_cast<const uint32_t*>(p1 + 16 + tig * 4));
            const float dw0 = __half2float(dmtp_ops::ldg(base_d0 + (size_t) st * 64 + g * 8 + bi));
            const float dw1 = __half2float(dmtp_ops::ldg(base_d1 + (size_t) st * 64 + g * 8 + bi));

#pragma unroll
            for (int ct = 0; ct < 8; ++ct) {
                const int c0 = ct * 8;
                if (c0 >= nc) break;
                const int cg = c0 + g;
                const uint32_t b0 = (cg < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[cg][warp * 32 + tig * 4]) : 0u;
                const uint32_t b1 = (cg < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[cg][warp * 32 + 16 + tig * 4]) : 0u;
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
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

// Portable dp4a fallback for 256-step tiled Q8_0 (HIP & pre-SM80 CUDA; arbitrary ncols <= 8).
__global__ void __launch_bounds__(128)
gemm_q8_dp4a256_kernel(DmtpSegs segs, const int8_t* xq, const float* xd, int n_in, int ncols) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_g = blockIdx.x * 4 + warp;
    if (row_g >= segs.total_rows) return;
    const DmtpSeg sg = pick_seg(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int g8 = row0 >> 3, r = row0 & 7;
    const int nb = n_in >> 5, steps = nb >> 3;
    const uint8_t* wq_base = static_cast<const uint8_t*>(sg.q) + (size_t) g8 * 8 * n_in + (size_t) r * 256;
    const __half* wd_base = static_cast<const __half*>(sg.d) + (size_t) g8 * 8 * nb + (size_t) r * 8;

    float acc[8] = {};
    poly_pdl_trigger();
    poly_pdl_wait();
    // 32 lanes split 8 blocks of 32 bytes: 4 lanes per block (8 bytes = 2 int32 per lane)
    const int bi = lane >> 2, tig = lane & 3;
    for (int st = 0; st < steps; ++st) {
        const uint8_t* p = wq_base + (size_t) st * 2048 + bi * 32 + tig * 8;
        const int2 w2 = *reinterpret_cast<const int2*>(p);
        const float dw = __half2float(wd_base[(size_t) st * 64 + bi]);
        for (int c = 0; c < ncols; ++c) {
            const int2 x2 = *reinterpret_cast<const int2*>(xq + (size_t) c * n_in + st * 256 + bi * 32 + tig * 8);
            const float dx = xd[(size_t) c * nb + st * 8 + bi];
            int s = STRATA_DP4A(w2.x, x2.x, 0);
            s = STRATA_DP4A(w2.y, x2.y, s);
            acc[c] = fmaf(dw * dx, (float) s, acc[c]);
        }
    }
    for (int c = 0; c < ncols; ++c) {
        const float v = dmtp_ops::wave_sum(acc[c]);
        if (lane == 0) sg.y[(size_t) c * sg.n_out + row0] = v;
    }
}

// sm_80+ NVFP4-G16 Tensor Core GEMM (256-elem steps, ncols <= 8; unpacks E2M1*UE4M3 -> exact FP16 in regs).
__global__ void __launch_bounds__(128)
gemm_nvfp4_tc256_kernel(DmtpSegs segs, const float* x, int n_in, int ncols) {
#if POLY_DMTP_TC_SM80
    __shared__ alignas(16) __half s_x[8][256];
    __shared__ float s_out[4][16][8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int t0 = 2 * tig, t1 = t0 + 1;

    const int row_g = blockIdx.x * 16;
    if (row_g >= segs.total_rows) return;
    const DmtpSeg sg = pick_seg(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int ng = n_in >> 4;    // 16-elem groups per row
    const int steps = ng >> 4;   // 256-elem steps per row (16 groups per step)

    const uint8_t* base_q0 = static_cast<const uint8_t*>(sg.q) + (size_t) row0 * (n_in >> 1);
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * (n_in >> 1);
    const uint8_t* base_s0 = static_cast<const uint8_t*>(sg.d) + (size_t) row0 * ng;
    const uint8_t* base_s1 = base_s0 + (size_t) 8 * ng;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    poly_pdl_trigger();
    poly_pdl_wait();

    for (int st = 0; st < steps; ++st) {
        const int k_base = st << 8;
        const int tot_pairs = ncols * 128;   // 256 elems = 128 float2 per col
        for (int i = tid; i < tot_pairs; i += 128) {
            const int c = i >> 7, p = i & 127;
            const float2 f2 = *reinterpret_cast<const float2*>(x + (size_t) c * n_in + k_base + p * 2);
            *reinterpret_cast<uint32_t*>(&s_x[c][p * 2]) = f2f16x2(f2.x, f2.y);
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int bi = warp + s * 4;   // 0..15 group of 16 elems
            const uint8_t* p0 = base_q0 + (size_t) st * 1024 + g * 128 + bi * 8;
            const uint8_t* p1 = base_q1 + (size_t) st * 1024 + g * 128 + bi * 8;
            const __half2 sc0 = ue4m3_to_h2(dmtp_ops::ldg(base_s0 + (size_t) st * 128 + g * 16 + bi));
            const __half2 sc1 = ue4m3_to_h2(dmtp_ops::ldg(base_s1 + (size_t) st * 128 + g * 16 + bi));
            const uint32_t a0 = e2m1x2_scaled_f16x2(dmtp_ops::ldg(p0 + tig), sc0);
            const uint32_t a2 = e2m1x2_scaled_f16x2(dmtp_ops::ldg(p0 + 4 + tig), sc0);
            const uint32_t a1 = e2m1x2_scaled_f16x2(dmtp_ops::ldg(p1 + tig), sc1);
            const uint32_t a3 = e2m1x2_scaled_f16x2(dmtp_ops::ldg(p1 + 4 + tig), sc1);
            const uint32_t b0 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_x[g][bi * 16 + 2 * tig]) : 0u;
            const uint32_t b1 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_x[g][bi * 16 + 8 + 2 * tig]) : 0u;
            mma_f16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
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
    (void) segs; (void) x; (void) n_in; (void) ncols;
#endif
}

// sm_80+ BF16 Tensor Core GEMM (16 output rows x up to 8 cols, FP32 accumulation).
__global__ void __launch_bounds__(128)
gemm_bf16_tc_kernel(DmtpSegs segs, const float* x, int n_in, int ncols) {
#if POLY_DMTP_TC_SM80
    __shared__ alignas(16) uint16_t s_x[8][72];
    __shared__ float s_out[4][16][8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int t0 = 2 * tig, t1 = t0 + 1;

    const int row_g = blockIdx.x * 16;
    if (row_g >= segs.total_rows) return;
    const DmtpSeg sg = pick_seg(segs, row_g);
    const int row0 = row_g - sg.row0;
    const uint16_t* w0 = static_cast<const uint16_t*>(sg.q) + (size_t) (row0 + g) * n_in;
    const uint16_t* w1 = static_cast<const uint16_t*>(sg.q) + (size_t) (row0 + 8 + g) * n_in;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int steps = n_in >> 6;   // 64 elems per step (16 per warp)

    poly_pdl_trigger();
    poly_pdl_wait();

    for (int st = 0; st < steps; ++st) {
        const int k_base = st << 6;
        const int tot_pairs = ncols * 32;
        for (int i = tid; i < tot_pairs; i += 128) {
            const int c = i >> 5, p = i & 31;
            const float2 f2 = *reinterpret_cast<const float2*>(x + (size_t) c * n_in + k_base + p * 2);
            *reinterpret_cast<uint32_t*>(&s_x[c][p * 2]) = f2bf16x2(f2.x, f2.y);
        }
        __syncthreads();

        const int kw = k_base + warp * 16;
        const uint32_t a0 = dmtp_ops::ldg(reinterpret_cast<const uint32_t*>(w0 + kw + 2 * tig));
        const uint32_t a2 = dmtp_ops::ldg(reinterpret_cast<const uint32_t*>(w0 + kw + 8 + 2 * tig));
        const uint32_t a1 = dmtp_ops::ldg(reinterpret_cast<const uint32_t*>(w1 + kw + 2 * tig));
        const uint32_t a3 = dmtp_ops::ldg(reinterpret_cast<const uint32_t*>(w1 + kw + 8 + 2 * tig));
        const uint32_t b0 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_x[g][warp * 16 + 2 * tig]) : 0u;
        const uint32_t b1 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_x[g][warp * 16 + 8 + 2 * tig]) : 0u;
        mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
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

// Portable FP32-acc BF16 GEMM (HIP, pre-SM80 CUDA, and fallback).
__global__ void __launch_bounds__(128)
gemm_bf16_f32_kernel(DmtpSegs segs, const float* x, int n_in, int ncols) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_g = blockIdx.x * 4 + warp;
    if (row_g >= segs.total_rows) return;
    const DmtpSeg sg = pick_seg(segs, row_g);
    const int row0 = row_g - sg.row0;
    const uint16_t* wbase = static_cast<const uint16_t*>(sg.q) + (size_t) row0 * n_in;

    float acc[8] = {};
    const int n8 = n_in >> 3;
    poly_pdl_trigger();
    poly_pdl_wait();
    for (int k8 = lane; k8 < n8; k8 += 32) {
        const uint4 wraw = dmtp_ops::ldg(reinterpret_cast<const uint4*>(wbase + k8 * 8));
        for (int c = 0; c < ncols; ++c) {
            const float4 xa = *reinterpret_cast<const float4*>(x + (size_t) c * n_in + k8 * 8);
            const float4 xb = *reinterpret_cast<const float4*>(x + (size_t) c * n_in + k8 * 8 + 4);
            float s = acc[c];
            s = fmaf(dmtp_ops::bf16f((uint16_t) (wraw.x & 0xffffu)), xa.x, s);
            s = fmaf(dmtp_ops::bf16f((uint16_t) (wraw.x >> 16)), xa.y, s);
            s = fmaf(dmtp_ops::bf16f((uint16_t) (wraw.y & 0xffffu)), xa.z, s);
            s = fmaf(dmtp_ops::bf16f((uint16_t) (wraw.y >> 16)), xa.w, s);
            s = fmaf(dmtp_ops::bf16f((uint16_t) (wraw.z & 0xffffu)), xb.x, s);
            s = fmaf(dmtp_ops::bf16f((uint16_t) (wraw.z >> 16)), xb.y, s);
            s = fmaf(dmtp_ops::bf16f((uint16_t) (wraw.w & 0xffffu)), xb.z, s);
            s = fmaf(dmtp_ops::bf16f((uint16_t) (wraw.w >> 16)), xb.w, s);
            acc[c] = s;
        }
    }
    for (int c = 0; c < ncols; ++c) {
        const float v = dmtp_ops::wave_sum(acc[c]);
        if (lane == 0) sg.y[(size_t) c * sg.n_out + row0] = v;
    }
}

// ============================================================================
// Top-16 + Candidate Selector Walk (starting from T1 on device)
// ============================================================================

__device__ __forceinline__ bool better_cand(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

template <int O>
__device__ __forceinline__ void topk_step3(float& bv, int& bi, int& bp) {
    const float ov = dmtp_ops::xmov<O>(bv);
    const int oi = dmtp_ops::xmov_i32<O>(bi);
    const int op = dmtp_ops::xmov_i32<O>(bp);
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        bp = op;
    }
}

__global__ void __launch_bounds__(256)
topk_part_kernel(const float* logits, int n, float* cval, int32_t* cidx) {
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
        topk_step3<16>(v, id, who);
        topk_step3<8>(v, id, who);
        topk_step3<4>(v, id, who);
        topk_step3<2>(v, id, who);
        topk_step3<1>(v, id, who);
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

__global__ void __launch_bounds__(256)
topk_merge_kernel(const float* cval, const int32_t* cidx, const int32_t* __restrict__ idx_map, int n_blocks,
                  float* val, int32_t* tok) {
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
        topk_step3<16>(bv, bi, bp);
        topk_step3<8>(bv, bi, bp);
        topk_step3<4>(bv, bi, bp);
        topk_step3<2>(bv, bi, bp);
        topk_step3<1>(bv, bi, bp);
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

__device__ __forceinline__ float dmtp_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) (counter & 0xffffffffull);
    uint32_t c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = 0x444D5451u;  // "DMTQ" stream tag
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
__global__ void __launch_bounds__(256)
select_kernel(const float* hp, const float* unary, const int32_t* tok,
              const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb,
              int rank, int rows, int64_t vocab_size, const int32_t* start_tok_dev,
              int32_t* out_tok, float* out_prob,
              const int32_t* draw_meta, int32_t* out_q_ids, float* out_q_p) {
    poly_pdl_trigger();
    poly_pdl_wait();
    __shared__ float vp[256];
    __shared__ float sc[kTopK];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid == 0) {
        int a = *start_tok_dev;
        if (a < 0 || (int64_t) a >= vocab_size) a = 0;
        prev = a;
    }
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        if constexpr (Q4) {
            vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) *
                      hp[(size_t) i * rank + tid];
        } else {
            vp[tid] = dmtp_ops::bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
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
            acc = dmtp_ops::wave_sum(acc);
            if (lane == 0) sc[j] = valid ? (unary[i * kTopK + j] + acc) : -INFINITY;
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
            for (int j = 0; j < kTopK; ++j) z += (sc[j] == -INFINITY) ? 0.0f : expf(sc[j] - bv);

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
                    // Counter offset +1 reserves +0 for MTP T1 so DMTP draws never collide with T1's Philox draw.
                    const float u = dmtp_philox_uniform(seed, counter + 1ull + (uint64_t) i);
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
            out_prob[i] = z > 0.0f ? (1.0f / z) : 0.0f;
            prev = (out_tok[i] >= 0 && (int64_t) out_tok[i] < vocab_size) ? out_tok[i] : 0;
        }
        __syncthreads();
    }
}

// Best-first B<=8 Lattice-DDTree bilinear selector for DMTP:
// Root 0 = anchor (depth 0), Node 1 = MTP T1 (depth 1, parent 0), Nodes 2..(rows+1) = best-first tree rooted at T1.
template <bool Q4>
__global__ void __launch_bounds__(256)
select_tree_kernel(const float* hp, const float* unary, const int32_t* tok,
                   const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb,
                   int rank, int rows, int64_t vocab_size,
                   const int32_t* anchor_tok_dev, const int32_t* start_tok_dev,
                   int32_t* out_tok, float* out_prob,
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
    const bool use_tree = (rows >= 2 && rows <= 6 && tree_temp > 0.0f && max_width >= 2 && draw_temp <= 0.0f);

    if (!use_tree) {
        if (tid == 0) {
            int a = *start_tok_dev;
            if (a < 0 || (int64_t) a >= vocab_size) a = 0;
            raw_tok[0] = a;
            if (out_tree) fill_linear_poly_tree(*out_tree, rows + 2);
        }
        __syncthreads();
        for (int i = 0; i < rows; ++i) {
            const int prev = raw_tok[i];
            if constexpr (Q4) {
                vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) *
                          hp[(size_t) i * rank + tid];
            } else {
                vp[tid] = dmtp_ops::bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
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
                acc = dmtp_ops::wave_sum(acc);
                if (lane == 0) sc[j] = valid ? (unary[i * kTopK + j] + acc) : -INFINITY;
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
                for (int j = 0; j < kTopK; ++j) z += (sc[j] == -INFINITY) ? 0.0f : expf(sc[j] - bv);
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
                        const float u = dmtp_philox_uniform(seed, counter + 1ull + (uint64_t) i);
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
                out_prob[i] = z > 0.0f ? (1.0f / z) : 0.0f;
                if (i + 1 < 8) raw_tok[i + 1] = (tk >= 0 && (int64_t) tk < vocab_size) ? tk : 0;
            }
            __syncthreads();
        }
        return;
    }

    // Best-first DMTP tree rooted at node 1 (T1): node 0 = anchor -> node 1 = T1 -> nodes 2..(rows+1)
    if (tid == 0) {
        int anc = *anchor_tok_dev;
        if (anc < 0 || (int64_t) anc >= vocab_size) anc = 0;
        int t1 = *start_tok_dev;
        if (t1 < 0 || (int64_t) t1 >= vocab_size) t1 = 0;
        raw_tok[0] = anc;
        raw_par[0] = (int8_t) -1;
        raw_dep[0] = (int8_t) 0;
        raw_nch[0] = (int8_t) 1;
        raw_prob[0] = 1.0f;
        raw_tok[1] = t1;
        raw_par[1] = (int8_t) 0;
        raw_dep[1] = (int8_t) 1;
        raw_nch[1] = (int8_t) 0;
        raw_prob[1] = 1.0f;
        raw_cond[0] = 1.0f;
        raw_cond[1] = 1.0f;
        top1_p[0] = 1.0f;
        top1_p[1] = 1.0f;
        total_forks = 0;
        expand_u = 1;
    }
    __syncthreads();

    const float inv_tree_t = 1.0f / tree_temp;
    for (int step = 0; step < rows; ++step) {
        const int u = expand_u;
        if (u >= 1) {
            const int s = (int) raw_dep[u] - 1;
            const int prev = raw_tok[u];
            if constexpr (Q4) {
                vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) *
                          hp[(size_t) s * rank + tid];
            } else {
                vp[tid] = dmtp_ops::bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) s * rank + tid];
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
                acc = dmtp_ops::wave_sum(acc);
                if (lane == 0) sc[j] = valid ? (unary[s * kTopK + j] + acc) : -INFINITY;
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
            constexpr float kForkParentCap = 0.78f;
            constexpr float kForkMinCond = 0.14f;
            constexpr float kForkPenalty = 0.65f;
            constexpr int kMaxForks = 2;
            int best_u = 1, best_c = 0;
            float best_score = -2.0f;
            float best_p = 0.0f;
            for (int ui = 1; ui <= step + 1; ++ui) {
                if ((int) raw_dep[ui] - 1 >= rows || (int) raw_nch[ui] >= max_width) continue;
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
            if (best_score < -1.5f) {
                for (int ui = 1; ui <= step + 1; ++ui) {
                    if ((int) raw_dep[ui] - 1 >= rows || (int) raw_nch[ui] >= max_width) continue;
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
            const int v = step + 2;
            const int s_par = (int) raw_dep[best_u] - 1;
            cand_used[best_u][best_c] = 1;
            if (raw_nch[best_u] > 0) ++total_forks;
            raw_nch[best_u]++;
            int32_t tk = tok[s_par * kTopK + best_c];
            if (tk < 0 || (int64_t) tk >= vocab_size) tk = 0;
            raw_tok[v] = tk;
            raw_par[v] = (int8_t) best_u;
            raw_dep[v] = (int8_t) (raw_dep[best_u] + 1);
            raw_nch[v] = (int8_t) 0;
            raw_prob[v] = best_p > 0.0f ? best_p : 0.0f;
            const float denom = raw_prob[best_u] * depth_decay;
            raw_cond[v] = (best_p > 0.0f && denom > 0.0f) ? fminf(1.0f, best_p / denom) : 0.0f;
            top1_p[v] = 1.0f;
            expand_u = ((int) raw_dep[v] - 1 < rows && step + 1 < rows) ? v : -1;
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int n_nodes = rows + 2;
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
                if (b >= 2) {
                    out_tok[b - 2] = raw_tok[r];
                    out_prob[b - 2] = raw_prob[r];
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
                for (int b = 2; b < n_nodes; ++b) out_prob[b - 1] = raw_cond[dfs_to_raw[b]];
            }
        } else {
            for (int b = 2; b < n_nodes; ++b) {
                const int r = dfs_to_raw[b];
                out_tok[b - 2] = raw_tok[r];
                out_prob[b - 2] = raw_prob[r];
            }
        }
    }
}

// ============================================================================
// Minimal zero-dependency JSON & Safetensors reader (mirrors dflash2_poly.cu)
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

struct JsonParser {
    const char* p;
    const char* end;
    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }
    bool parse(JsonVal& out, std::string& err) {
        ws();
        if (p >= end) { err = "unexpected end of JSON"; return false; }
        const char c = *p;
        if (c == '{') return parse_obj(out, err);
        if (c == '[') return parse_arr(out, err);
        if (c == '"') { out.type = JsonVal::kStr; return parse_str(out.str, err); }
        if (c == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4; out.type = JsonVal::kBool; out.b = true; return true;
        }
        if (c == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5; out.type = JsonVal::kBool; out.b = false; return true;
        }
        if (c == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4; out.type = JsonVal::kNull; return true;
        }
        if (c == '-' || std::isdigit((unsigned char) c)) return parse_num(out, err);
        err = std::string("unexpected char in JSON: ") + c;
        return false;
    }
    bool parse_str(std::string& s, std::string& err) {
        if (*p != '"') { err = "expected '\"'"; return false; }
        ++p;
        s.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) { err = "truncated escape"; return false; }
                const char e = *p++;
                switch (e) {
                    case '"': s.push_back('"'); break;
                    case '\\': s.push_back('\\'); break;
                    case '/': s.push_back('/'); break;
                    case 'n': s.push_back('\n'); break;
                    case 'r': s.push_back('\r'); break;
                    case 't': s.push_back('\t'); break;
                    case 'u':
                        if (end - p < 4) { err = "truncated \\u"; return false; }
                        s.push_back('?'); p += 4; break;
                    default: s.push_back(e); break;
                }
            } else {
                s.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') { err = "unterminated string"; return false; }
        ++p;
        return true;
    }
    bool parse_num(JsonVal& out, std::string& err) {
        const char* s0 = p;
        if (*p == '-') ++p;
        bool is_float = false;
        while (p < end && std::isdigit((unsigned char) *p)) ++p;
        if (p < end && *p == '.') {
            is_float = true; ++p;
            while (p < end && std::isdigit((unsigned char) *p)) ++p;
        }
        if (p < end && (*p == 'e' || *p == 'E')) {
            is_float = true; ++p;
            if (p < end && (*p == '+' || *p == '-')) ++p;
            while (p < end && std::isdigit((unsigned char) *p)) ++p;
        }
        std::string tmp(s0, p);
        out.type = JsonVal::kNum;
        try {
            out.num = std::stod(tmp);
            out.i64 = is_float ? (int64_t) out.num : std::stoll(tmp);
        } catch (...) {
            err = "bad number: " + tmp;
            return false;
        }
        return true;
    }
    bool parse_arr(JsonVal& out, std::string& err) {
        ++p; out.type = JsonVal::kArr; out.arr.clear();
        ws();
        if (p < end && *p == ']') { ++p; return true; }
        while (p < end) {
            JsonVal v;
            if (!parse(v, err)) return false;
            out.arr.push_back(std::move(v));
            ws();
            if (p < end && *p == ',') { ++p; continue; }
            if (p < end && *p == ']') { ++p; return true; }
            err = "expected ',' or ']'"; return false;
        }
        err = "unterminated array"; return false;
    }
    bool parse_obj(JsonVal& out, std::string& err) {
        ++p; out.type = JsonVal::kObj; out.obj.clear();
        ws();
        if (p < end && *p == '}') { ++p; return true; }
        while (p < end) {
            ws();
            std::string key;
            if (!parse_str(key, err)) return false;
            ws();
            if (p >= end || *p != ':') { err = "expected ':'"; return false; }
            ++p;
            JsonVal v;
            if (!parse(v, err)) return false;
            out.obj[std::move(key)] = std::move(v);
            ws();
            if (p < end && *p == ',') { ++p; continue; }
            if (p < end && *p == '}') { ++p; return true; }
            err = "expected ',' or '}'"; return false;
        }
        err = "unterminated object"; return false;
    }
};

struct SafeTensorsFile {
    struct Entry {
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t offset = 0;
        uint64_t bytes = 0;
    };
    std::string path;
    uint64_t data_base = 0;
    uint64_t file_size = 0;
    std::unordered_map<std::string, Entry> entries;

    bool open(const std::string& p, std::string& err) {
        path = p;
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) { err = "dmtp_poly: cannot open " + p; return false; }
        file_size = (uint64_t) f.tellg();
        if (file_size < 16) { err = "dmtp_poly: truncated safetensors file " + p; return false; }
        f.seekg(0);
        uint64_t hlen = 0;
        f.read(reinterpret_cast<char*>(&hlen), 8);
        if (!f || hlen == 0 || hlen > (64ull << 20) || 8 + hlen > file_size) {
            err = "dmtp_poly: invalid safetensors header length in " + p;
            return false;
        }
        std::string hdr((size_t) hlen, '\0');
        f.read(hdr.data(), (std::streamsize) hlen);
        if (!f) { err = "dmtp_poly: truncated safetensors header in " + p; return false; }
        data_base = 8 + hlen;
        JsonVal root;
        JsonParser jp{hdr.data(), hdr.data() + hdr.size()};
        std::string jerr;
        if (!jp.parse(root, jerr) || root.type != JsonVal::kObj) {
            err = "dmtp_poly: malformed safetensors JSON (" + jerr + ")";
            return false;
        }
        entries.clear();
        for (const auto& kv : root.obj) {
            if (kv.first == "__metadata__") continue;
            const JsonVal& t = kv.second;
            if (t.type != JsonVal::kObj) continue;
            const JsonVal* dt = t.get("dtype");
            const JsonVal* sh = t.get("shape");
            const JsonVal* of = t.get("data_offsets");
            if (!dt || dt->type != JsonVal::kStr || !sh || sh->type != JsonVal::kArr ||
                !of || of->type != JsonVal::kArr || of->arr.size() != 2)
                continue;
            Entry e;
            e.dtype = dt->str;
            for (const auto& d : sh->arr) e.shape.push_back(d.i64);
            const uint64_t lo = (uint64_t) of->arr[0].i64;
            const uint64_t hi = (uint64_t) of->arr[1].i64;
            if (hi < lo || data_base + hi > file_size) {
                err = "dmtp_poly: out-of-range tensor offset for " + kv.first;
                return false;
            }
            e.offset = data_base + lo;
            e.bytes = hi - lo;
            entries[kv.first] = std::move(e);
        }
        return true;
    }

    const Entry* find(const std::string& name) const {
        auto it = entries.find(name);
        return it == entries.end() ? nullptr : &it->second;
    }
};

static int get_i(const JsonVal& o, const char* k, int def) {
    const JsonVal* v = o.get(k);
    return (v && v->type == JsonVal::kNum) ? (int) v->i64 : def;
}
static int64_t get_i64(const JsonVal& o, const char* k, int64_t def) {
    const JsonVal* v = o.get(k);
    return (v && v->type == JsonVal::kNum) ? v->i64 : def;
}
static float get_f(const JsonVal& o, const char* k, float def) {
    const JsonVal* v = o.get(k);
    return (v && v->type == JsonVal::kNum) ? (float) v->num : def;
}
static bool get_b(const JsonVal& o, const char* k, bool def) {
    const JsonVal* v = o.get(k);
    return (v && v->type == JsonVal::kBool) ? v->b : def;
}
static std::string get_s(const JsonVal& o, const char* k, const char* def = "") {
    const JsonVal* v = o.get(k);
    return (v && v->type == JsonVal::kStr) ? v->str : std::string(def);
}

static bool has_shape(const SafeTensorsFile::Entry& e, std::initializer_list<int64_t> want) {
    if (e.shape.size() != want.size()) return false;
    size_t i = 0;
    for (int64_t w : want) {
        if (e.shape[i++] != w) return false;
    }
    return true;
}

// ============================================================================
// Matrix storage descriptor & Layer weights
// ============================================================================

struct MatSlot {
    DmtpWeightFormat fmt = DmtpWeightFormat::kBF16;
    const void* q = nullptr;   // BF16 weights, Q8 int8 plane, or NVFP4 nibble plane
    const void* d = nullptr;   // Q8 __half scales or NVFP4 uint8 UE4M3 scales
    int n_out = 0;
    int n_in = 0;
};

struct MixerWeights {
    const float* norm = nullptr;   // FP32 [hc * N] raw (dmtp_ops adds 1.0f + gamma)
    MatSlot down;                  // [hc_lowrank, hc * N]
    MatSlot up;                    // [hc * N, hc_lowrank]
    const uint16_t* inject = nullptr;  // BF16 [hc, hc * N] (null for final mixer)
};

struct LayerWeights {
    bool full = false;
    bool kv_q8 = false;
    MatSlot q_gate;                // interleaved [2 * n_head * HD, N]
    MatSlot k_proj;                // [n_kv * HD, N]
    MatSlot v_proj;                // [n_kv * HD, N]
    MatSlot o_proj;                // [N, n_head * HD]
    MatSlot gate_proj;             // [ff, N]
    MatSlot up_proj;               // [ff, N]
    MatSlot down_proj;             // [N, ff]
    MatSlot conv_a;                // [4 * (N / conv_group), N]
    MatSlot conv_f;                // [4 * (N / conv_group), N]
    MixerWeights mix_a;
    MixerWeights mix_m;
    const float* q_norm = nullptr; // FP32 [HD] raw (+1 in kernel)
    const float* k_norm = nullptr; // FP32 [HD] raw (+1 in kernel)
    const float* base_a = nullptr; // FP32 [4 * N]
    const float* base_f = nullptr; // FP32 [4 * N]
};

struct RingBuf {
    int64_t cap = 0;
    bool q8 = false;
    uint16_t* k_f16 = nullptr;
    uint16_t* v_f16 = nullptr;
    int8_t* k_q8 = nullptr;
    uint16_t* ks_q8 = nullptr;
    int8_t* v_q8 = nullptr;
    uint16_t* vs_q8 = nullptr;
};

}  // namespace

// ============================================================================
// DmtpDrafter::Impl
// ============================================================================

struct DmtpDrafter::Impl {
    Config cfg;
    int device = 0;
    int sm_major = 0;
    int sm_minor = 0;
    int sm_count = 0;
    bool tc_sm80 = false;
    bool loaded = false;
    bool graphs_on = true;
    bool pdl_on = true;
    DmtpWeightFormat wf_req = DmtpWeightFormat::kAuto;
    DmtpWeightFormat wf_big = DmtpWeightFormat::kQ8;
    DmtpWeightFormat wf_small = DmtpWeightFormat::kQ8;
    bool cb_q4 = false;
    bool head_q4_opt = false;
    int full_window = 0;       // effective layer-4 visible window (0 = uncapped)
    int full_cap = 2112;       // allocated layer-4 ring capacity
    bool l4_q8 = false;
    uint64_t vram_bytes = 0;

    std::vector<void*> dev_allocs;
    std::vector<void*> host_allocs;

    void* dmalloc(size_t bytes, std::string& err, const char* what) {
        void* p = nullptr;
        const size_t sz = std::max<size_t>(bytes, 16);
        if (cudaMalloc(&p, sz) != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("dmtp_poly: out of device memory for ") + what;
            return nullptr;
        }
        dev_allocs.push_back(p);
        vram_bytes += sz;
        return p;
    }

    // Weights
    MatSlot fc_w;
    const float* hidden_norm = nullptr;   // FP32 [N] with +1.0 folded
    MixerWeights final_mix;
    const float* cond_norm = nullptr;     // FP32 [N] plain (NO +1)
    MatSlot cond_down;
    MatSlot cond_up;
    MatSlot sel_h;                        // BF16 [rank, N]
    const uint16_t* pred_cb = nullptr;
    const uint16_t* succ_cb = nullptr;
    std::vector<LayerWeights> layers;
    std::vector<RingBuf> rings;

    // Embeddings
    enum class EmbedKind { kNone, kDeviceBuf, kHostFn } embed_kind = EmbedKind::kNone;
    const void* tok_embd_dev = nullptr;
    uint32_t tok_embd_type = 0;
    int64_t tok_embd_vocab = 0;
    HostEmbedFn host_embed_fn;
    float* mask_rows_dev = nullptr;       // [B - 2][N] GPU-cached embeddings for MASK+1..MASK+6
    float* h_emb_pair = nullptr;          // pinned mapped [2][N] ([E(anchor), E(T1)])
    float* m_emb_pair = nullptr;

    // Target head binding
    const void* head_w = nullptr;
    void* head_sub = nullptr;
    void* q4_head = nullptr;
    void* q4_act = nullptr;
    const void* screen_table = nullptr;
    bool screen_table_owned = false;
    void* screen_scratch = nullptr;
    bool head_screen_opt = false;
    int32_t* dvocab = nullptr;
    uint32_t head_type = 0;
    int64_t head_vocab = 0;
    int64_t n_dvocab = 0;
    float head_scale = 1.0f;
    bool head_bound = false;
    bool fused_topk = true;
    bool head_timing = false;

    // MTP device sources
    const int32_t* t1_tok_src = nullptr;
    const float* t1_prob_src = nullptr;
    const float* h_mtp_src = nullptr;

    // Streams & events
    cudaStream_t cs = nullptr;
    cudaStream_t cs2 = nullptr;       // parallel stream for selector hidden_projection
    cudaStream_t early = nullptr;     // async early context commit stream
    cudaEvent_t ev_early_done = nullptr;
    cudaEvent_t ev_hs[2] = {nullptr, nullptr};
    cudaEvent_t ev_t0 = nullptr;
    cudaEvent_t ev_t1 = nullptr;
    cudaEvent_t ev_head_a = nullptr;
    cudaEvent_t ev_head_b = nullptr;
    bool early_inflight = false;
    bool launched = false;
    bool last_draw_active = false;
    int64_t last_draw_pos = -1;
    int32_t last_draw_anchor = -1;
    Clock::time_point launch_t0{};

    // Device scratch (block + context lanes)
    float* tap_landing = nullptr;     // [kMaxWindowRows][n_taps * N] FP32
    float* ctx_f32_stage = nullptr;   // [kContextChunk][n_taps * N] FP32 (for BF16 prompt upload)
    float* ctx_out = nullptr;         // [kContextChunk][N] FP32
    float* ctx_norm = nullptr;        // [kContextChunk][N] FP32
    float* ctx_kb = nullptr;          // [kContextChunk][KV] FP32
    float* ctx_vb = nullptr;          // [kContextChunk][KV] FP32
    int8_t* ctx_xq = nullptr;         // [kContextChunk][max(n_taps * N, N)]
    float* ctx_xd = nullptr;          // [kContextChunk][max(n_taps * N, N) / 32]

    // Early commit dedicated scratch (so early commit never aliases block scratch)
    float* early_ctx = nullptr;       // [kMaxWindowRows][N]
    float* early_norm = nullptr;      // [kMaxWindowRows][N]
    float* early_kb = nullptr;        // [kMaxWindowRows][KV]
    float* early_vb = nullptr;        // [kMaxWindowRows][KV]
    int8_t* early_xq = nullptr;       // [kMaxWindowRows][n_taps * N]
    float* early_xd = nullptr;        // [kMaxWindowRows][n_taps * N / 32]
    int32_t* h_early_meta = nullptr;
    int32_t* m_early_meta = nullptr;
    int32_t* d_early_meta = nullptr;

    // Block forward scratch
    float* emb = nullptr;             // [B][N]
    float* hn = nullptr;              // [N]
    float* cd = nullptr;              // [cond_rank]
    float* delta = nullptr;           // [N]
    float* x = nullptr;               // [B][hc * N]
    float* xhat = nullptr;            // [B][hc * N]
    float* z = nullptr;               // [B][hc_lowrank]
    float* gate = nullptr;            // [B][hc_lowrank]
    float* mixw = nullptr;            // [B][hc * N]
    float* mixed = nullptr;           // [B][N]
    float* inj = nullptr;             // [B][hc]
    float* dyn = nullptr;             // [B][4 * groups]
    float* xc = nullptr;              // [B][N]
    float* qfull = nullptr;           // [B][2 * AQ]
    float* kb = nullptr;              // [B][KV]
    float* vb = nullptr;              // [B][KV]
    float* qo = nullptr;              // [B][AQ]
    float* ga = nullptr;              // [B][AQ]
    float* out = nullptr;             // [B][N]
    float* g_mlp = nullptr;           // [B][ff]
    float* u_mlp = nullptr;           // [B][ff]
    float* swi = nullptr;             // [B][ff]
    float* hidden = nullptr;          // [Dn][N]
    float* att_scr = nullptr;
    size_t att_scr_floats = 0;
    int8_t* blk_xq = nullptr;         // [B][max(hc * N, AQ, ff)]
    float* blk_xd = nullptr;          // [B][max(hc * N, AQ, ff) / 32]

    // Head & selector scratch
    void* xq_head = nullptr;
    void* xil_head = nullptr;
    float* logits = nullptr;          // [Dn][n_dvocab]
    float* topscratch = nullptr;
    float* topval = nullptr;          // [Dn][kTopK]
    int32_t* toptok = nullptr;        // [Dn][kTopK]
    float* hsel = nullptr;            // [Dn][rank]
    int32_t* out_tok = nullptr;       // [Dn]
    float* out_prob = nullptr;        // [Dn]

    // Mapped metadata & output staging for single CUDA Graph replay
    // meta[0] = anchor_pos, meta[1] = anchor_tok, meta[2..7] = MASK+1..MASK+6
    // meta[8] = Leviathan draw_temp bits (0 = greedy argmax; > 0 = stochastic top-16 draw)
    // meta[9..10] = Philox seed (lo, hi), meta[11..12] = Philox counter (lo, hi)
    int32_t* h_meta = nullptr;
    int32_t* m_meta = nullptr;
    int32_t* d_meta = nullptr;
    int32_t* d_tok = nullptr;         // [B] device tokens [anchor, T1, MASK+1..MASK+6]
    int32_t* h_out_ids = nullptr;     // mapped [kMaxDrafts]
    int32_t* m_out_ids = nullptr;
    float* h_out_conf = nullptr;      // mapped [kMaxDrafts]
    float* m_out_conf = nullptr;
    int32_t* h_out_q_ids = nullptr;   // mapped [kMaxDrafts * kTopK] (Leviathan top-16 ids for DMTP rows 0..Dn-1)
    int32_t* m_out_q_ids = nullptr;
    float* h_out_q_p = nullptr;       // mapped [kMaxDrafts * kTopK] (Leviathan top-16 probs for DMTP rows 0..Dn-1)
    float* m_out_q_p = nullptr;
    PolyTreeSpec* h_tree = nullptr;   // mapped PolyTreeSpec (160 B)
    PolyTreeSpec* m_tree = nullptr;
    bool tree_on = false;
    float tree_temp = 1.0f;
    float tree_decay = 0.96f;
    int tree_width = 4;

    // Captured CUDA Graphs
    cudaGraphExec_t draft_graph = nullptr;
    cudaGraphExec_t early_graphs[kMaxWindowRows + 1] = {};

    ~Impl() {
        if (device >= 0) {
            OnDevice guard(device);
            if (cs) cudaStreamSynchronize(cs);
            if (cs2) cudaStreamSynchronize(cs2);
            if (early) cudaStreamSynchronize(early);
            if (draft_graph) cudaGraphExecDestroy(draft_graph);
            for (auto& g : early_graphs) {
                if (g) cudaGraphExecDestroy(g);
                g = nullptr;
            }
            if (ev_early_done) cudaEventDestroy(ev_early_done);
            for (int i = 0; i < 2; ++i)
                if (ev_hs[i]) cudaEventDestroy(ev_hs[i]);
            if (ev_t0) cudaEventDestroy(ev_t0);
            if (ev_t1) cudaEventDestroy(ev_t1);
            if (ev_head_a) cudaEventDestroy(ev_head_a);
            if (ev_head_b) cudaEventDestroy(ev_head_b);
            if (cs) cudaStreamDestroy(cs);
            if (cs2) cudaStreamDestroy(cs2);
            if (early) cudaStreamDestroy(early);
            for (void* p : dev_allocs) cudaFree(p);
            for (void* p : host_allocs) cudaFreeHost(p);
        }
    }

    void drop_graphs() {
        if (draft_graph) {
            cudaGraphExecDestroy(draft_graph);
            draft_graph = nullptr;
        }
        for (auto& g : early_graphs) {
            if (g) {
                cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }

    // Launch fused multi-segment GEMM (up to 3 matrices sharing the same input).
    void launch_gemm(const MatSlot* const* mats, float* const* ys, int n_seg,
                     const float* x_f32, const int8_t* xq, const float* xd, int ncols, cudaStream_t st) const {
        if (n_seg <= 0 || ncols <= 0) return;
        DmtpSegs segs{};
        segs.n_seg = n_seg;
        int tot = 0;
        const DmtpWeightFormat fmt = mats[0]->fmt;
        const int n_in = mats[0]->n_in;
        for (int i = 0; i < n_seg; ++i) {
            segs.s[i].q = mats[i]->q;
            segs.s[i].d = mats[i]->d;
            segs.s[i].y = ys[i];
            segs.s[i].row0 = tot;
            segs.s[i].n_out = mats[i]->n_out;
            tot += mats[i]->n_out;
        }
        segs.total_rows = tot;

        if (fmt == DmtpWeightFormat::kQ8) {
            if (tc_sm80) {
                if (ncols <= 8) {
                    poly_launch_pdl(gemm_q8_tc256_kernel, dim3((unsigned) ((tot + 15) / 16)), dim3(128), 0, st,
                                    segs, xq, xd, n_in, ncols);
                } else {
                    poly_launch_pdl(gemm_q8_batch_tc256_kernel,
                                    dim3((unsigned) ((tot + 15) / 16), (unsigned) ((ncols + 63) / 64)), dim3(128), 0,
                                    st, segs, xq, xd, n_in, ncols);
                }
            } else {
                for (int c0 = 0; c0 < ncols; c0 += 8) {
                    const int nc = std::min(8, ncols - c0);
                    DmtpSegs sub = segs;
                    for (int i = 0; i < n_seg; ++i) sub.s[i].y = ys[i] + (size_t) c0 * mats[i]->n_out;
                    poly_launch_pdl(gemm_q8_dp4a256_kernel, dim3((unsigned) ((tot + 3) / 4)), dim3(128), 0, st,
                                    sub, xq + (size_t) c0 * n_in, xd + (size_t) c0 * (n_in / 32), n_in, nc);
                }
            }
        } else if (fmt == DmtpWeightFormat::kNVFP4 && tc_sm80) {
            for (int c0 = 0; c0 < ncols; c0 += 8) {
                const int nc = std::min(8, ncols - c0);
                DmtpSegs sub = segs;
                for (int i = 0; i < n_seg; ++i) sub.s[i].y = ys[i] + (size_t) c0 * mats[i]->n_out;
                poly_launch_pdl(gemm_nvfp4_tc256_kernel, dim3((unsigned) ((tot + 15) / 16)), dim3(128), 0, st,
                                sub, x_f32 + (size_t) c0 * n_in, n_in, nc);
            }
        } else {
            // BF16 (either kBF16 requested or fallback)
            for (int c0 = 0; c0 < ncols; c0 += 8) {
                const int nc = std::min(8, ncols - c0);
                DmtpSegs sub = segs;
                for (int i = 0; i < n_seg; ++i) sub.s[i].y = ys[i] + (size_t) c0 * mats[i]->n_out;
                if (tc_sm80) {
                    poly_launch_pdl(gemm_bf16_tc_kernel, dim3((unsigned) ((tot + 15) / 16)), dim3(128), 0, st,
                                    sub, x_f32 + (size_t) c0 * n_in, n_in, nc);
                } else {
                    poly_launch_pdl(gemm_bf16_f32_kernel, dim3((unsigned) ((tot + 3) / 4)), dim3(128), 0, st,
                                    sub, x_f32 + (size_t) c0 * n_in, n_in, nc);
                }
            }
        }
        check_kernel("dmtp_gemm");
    }

    // Run hyper-connection mixer: norm -> down + inject -> silu(z/hc) -> up -> mix_mean.
    void run_mixer(const MixerWeights& m, const float* x_in, int T, float* mixed_out, bool quant_out,
                   cudaStream_t st) const {
        const int N = cfg.hidden_size, hc = cfg.hc_count, wide = hc * N, lr = cfg.hc_lowrank;
        const bool q_small = (wf_small == DmtpWeightFormat::kQ8);
        poly_launch_pdl(dmtp_ops::hc_norm_kernel, dim3((unsigned) (T * hc)), dim3(256), 0, st,
                        x_in, m.norm, cfg.rms_norm_eps, hc, N, xhat,
                        q_small ? blk_xq : nullptr, q_small ? blk_xd : nullptr);
        check_kernel("hc_norm");
        if (m.inject != nullptr) {
            poly_launch_pdl(dmtp_ops::inject_bf16_kernel, dim3((unsigned) hc, (unsigned) T), dim3(256), 0, st,
                            xhat, m.inject, hc, wide, inj);
            check_kernel("inject_bf16");
        }
        {
            const MatSlot* ms[1] = {&m.down};
            float* ys[1] = {z};
            launch_gemm(ms, ys, 1, xhat, blk_xq, blk_xd, T, st);
        }
        poly_launch_pdl(dmtp_ops::gate_pre_kernel, dim3((unsigned) ((lr / 32 + 7) / 8), (unsigned) T), dim3(256), 0, st,
                        z, hc, lr, q_small ? nullptr : gate, q_small ? blk_xq : nullptr, q_small ? blk_xd : nullptr);
        check_kernel("gate_pre");
        {
            const MatSlot* ms[1] = {&m.up};
            float* ys[1] = {mixw};
            launch_gemm(ms, ys, 1, gate, blk_xq, blk_xd, T, st);
        }
        const bool q_mix = quant_out && q_small;
        poly_launch_pdl(dmtp_ops::mix_mean_kernel, dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) T), dim3(256), 0, st,
                        mixw, xhat, hc, N, mixed_out, q_mix ? blk_xq : nullptr, q_mix ? blk_xd : nullptr);
        check_kernel("mix_mean");
    }

    // Ingest `n` FP32 tap rows (using either main ctx buffers or early-commit buffers).
    void record_context_f32(const float* taps, int n, const int32_t* pos_dev, int64_t pos0_host,
                            bool use_early, bool l4_only, cudaStream_t st) const {
        const int N = cfg.hidden_size;
        const int K_tap = (int) cfg.tap_layers.size() * N;
        const bool q_small = (wf_small == DmtpWeightFormat::kQ8);
        const bool q_big = (wf_big == DmtpWeightFormat::kQ8);

        float* c_out = use_early ? early_ctx : ctx_out;
        float* c_norm = use_early ? early_norm : ctx_norm;
        float* c_kb = use_early ? early_kb : ctx_kb;
        float* c_vb = use_early ? early_vb : ctx_vb;
        int8_t* c_xq = use_early ? early_xq : ctx_xq;
        float* c_xd = use_early ? early_xd : ctx_xd;

        if (q_small) {
            poly_launch_pdl(quant_rows_kernel, dim3((unsigned) ((K_tap / 32 + 7) / 8), (unsigned) n), dim3(256), 0, st,
                            taps, K_tap, c_xq, c_xd);
            check_kernel("ctx_quant_taps");
        }
        {
            const MatSlot* ms[1] = {&fc_w};
            float* ys[1] = {c_out};
            launch_gemm(ms, ys, 1, taps, c_xq, c_xd, n, st);
        }
        poly_launch_pdl(ctx_rms_quant_kernel, dim3((unsigned) n), dim3(256), 0, st,
                        c_out, hidden_norm, q_big ? nullptr : c_norm, N, cfg.rms_norm_eps,
                        q_big ? c_xq : nullptr, q_big ? c_xd : nullptr);
        check_kernel("ctx_rms_quant");

        for (int l = 0; l < cfg.num_layers; ++l) {
            const LayerWeights& L = layers[(size_t) l];
            if (l4_only && !L.full) continue;
            const RingBuf& rg = rings[(size_t) l];
            const MatSlot* ms[2] = {&L.k_proj, &L.v_proj};
            float* ys[2] = {c_kb, c_vb};
            launch_gemm(ms, ys, 2, c_norm, c_xq, c_xd, n, st);
            if (!rg.q8) {
                poly_launch_pdl(dmtp_ops::ctx_kv_ring_store_kernel<false>,
                                dim3((unsigned) n, (unsigned) cfg.num_kv_heads), dim3(dmtp_ops::kHeadDim), 0, st,
                                c_kb, c_vb, L.k_norm, cfg.rms_norm_eps, cfg.rotary_dim, cfg.rope_theta,
                                pos_dev, pos0_host, cfg.num_kv_heads, rg.cap,
                                rg.k_f16, rg.v_f16, nullptr, nullptr, nullptr, nullptr);
            } else {
                poly_launch_pdl(dmtp_ops::ctx_kv_ring_store_kernel<true>,
                                dim3((unsigned) n, (unsigned) cfg.num_kv_heads), dim3(dmtp_ops::kHeadDim), 0, st,
                                c_kb, c_vb, L.k_norm, cfg.rms_norm_eps, cfg.rotary_dim, cfg.rope_theta,
                                pos_dev, pos0_host, cfg.num_kv_heads, rg.cap,
                                nullptr, nullptr, rg.k_q8, rg.ks_q8, rg.v_q8, rg.vs_q8);
            }
            check_kernel("ctx_kv_ring_store");
        }
    }

    // Core DMTP block sequence (conditioner -> 5 HC layers -> final mixer -> optional LM head + selector).
    void record_block_core(const float* emb_in, const float* h_mtp_in, const int32_t* pos_dev, int64_t pos0_host,
                           bool run_head, cudaStream_t st) const {
        const int B = cfg.block_size;
        const int N = cfg.hidden_size;
        const int hc = cfg.hc_count;
        const int ff = cfg.intermediate_size;
        const int AQ = cfg.num_heads * cfg.head_dim;
        const int G = cfg.conv_group_size;
        const int groups = N / G;
        const int dyn_stride = 4 * groups;
        const int cr = cfg.cond_rank;
        const int Dn = cfg.scored_last - cfg.scored_first + 1;
        const bool q_small = (wf_small == DmtpWeightFormat::kQ8);
        const bool q_big = (wf_big == DmtpWeightFormat::kQ8);
        const float attn_scale = 1.0f / std::sqrt((float) cfg.head_dim);

        // 1. T1 Prefix Conditioner: delta = up(down(RMSNorm_plain(h_mtp)))
        poly_launch_pdl(dmtp_ops::conditioner_norm_kernel, dim3(1), dim3(256), 0, st,
                        h_mtp_in, cond_norm, cfg.cond_eps, N, q_small ? nullptr : hn,
                        q_small ? blk_xq : nullptr, q_small ? blk_xd : nullptr);
        check_kernel("conditioner_norm");
        {
            const MatSlot* ms[1] = {&cond_down};
            float* ys[1] = {cd};
            launch_gemm(ms, ys, 1, hn, blk_xq, blk_xd, 1, st);
        }
        if (q_small) {
            poly_launch_pdl(quant_rows_kernel, dim3((unsigned) ((cr / 32 + 7) / 8), 1), dim3(256), 0, st,
                            cd, cr, blk_xq, blk_xd);
            check_kernel("cond_quant");
        }
        {
            const MatSlot* ms[1] = {&cond_up};
            float* ys[1] = {delta};
            launch_gemm(ms, ys, 1, cd, blk_xq, blk_xd, 1, st);
        }

        // 2. Block init across hc=4 streams with delta injected into slot 1 (t1_slot)
        const int init_blocks = B * hc * ((N + 255) / 256);
        poly_launch_pdl(dmtp_ops::block_init_kernel, dim3((unsigned) init_blocks), dim3(256), 0, st,
                        emb_in, delta, cfg.t1_slot, hc, N, x);
        check_kernel("block_init");

        // 3. 5 Hyper-Connected DFlash2 layers
        for (int l = 0; l < cfg.num_layers; ++l) {
            const LayerWeights& L = layers[(size_t) l];
            const RingBuf& rg = rings[(size_t) l];

            // --- Attention sublayer ---
            run_mixer(L.mix_a, x, B, mixed, /*quant_out=*/true, st);
            {
                const MatSlot* ms[1] = {&L.conv_a};
                float* ys[1] = {dyn};
                launch_gemm(ms, ys, 1, mixed, blk_xq, blk_xd, B, st);
            }
            poly_launch_pdl(dmtp_ops::dyn_conv2_prepare_kernel,
                            dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) B), dim3(256), 0, st,
                            mixed, dyn, dyn_stride, L.base_a, N, G,
                            q_big ? nullptr : xc, q_big ? blk_xq : nullptr, q_big ? blk_xd : nullptr);
            check_kernel("dyn_conv2_attn_prep");
            {
                const MatSlot* ms[3] = {&L.q_gate, &L.k_proj, &L.v_proj};
                float* ys[3] = {qfull, kb, vb};
                launch_gemm(ms, ys, 3, xc, blk_xq, blk_xd, B, st);
            }
            if (!rg.q8) {
                poly_launch_pdl(dmtp_ops::block_qk_prepare_ring_kernel<false>,
                                dim3((unsigned) B, (unsigned) (cfg.num_heads + cfg.num_kv_heads)),
                                dim3(dmtp_ops::kHeadDim), 0, st,
                                qfull, kb, vb, L.q_norm, L.k_norm, cfg.rms_norm_eps, cfg.rotary_dim, cfg.rope_theta,
                                pos_dev, pos0_host, cfg.num_heads, cfg.num_kv_heads, rg.cap, qo,
                                rg.k_f16, rg.v_f16, nullptr, nullptr, nullptr, nullptr);
            } else {
                poly_launch_pdl(dmtp_ops::block_qk_prepare_ring_kernel<true>,
                                dim3((unsigned) B, (unsigned) (cfg.num_heads + cfg.num_kv_heads)),
                                dim3(dmtp_ops::kHeadDim), 0, st,
                                qfull, kb, vb, L.q_norm, L.k_norm, cfg.rms_norm_eps, cfg.rotary_dim, cfg.rope_theta,
                                pos_dev, pos0_host, cfg.num_heads, cfg.num_kv_heads, rg.cap, qo,
                                nullptr, nullptr, rg.k_q8, rg.ks_q8, rg.v_q8, rg.vs_q8);
            }
            check_kernel("block_qk_prepare");

            // Gated GQA ring attention (XOR-swizzled HD=256 NTL=2 TC on SM80+, portable fallback on HIP/pre-SM80)
            FdecRingParams rp;
            rp.pos_dev = pos_dev;
            rp.pos0 = pos0_host;
            rp.window = L.full ? (full_window > 0 ? (int64_t) full_window + 1 : 0) : ((int64_t) cfg.sliding_window + 1);
            rp.min_pos = 0;
            rp.cap = rg.cap;
            rp.causal = cfg.is_causal;
            rp.block = true;
            rp.max_chunks = 0;

            bool attn_ok = false;
            if (!rg.q8) {
                attn_ok = fdec_xor_ring_f16(qo, rg.k_f16, rg.v_f16, rp, B, cfg.head_dim, cfg.num_heads,
                                            cfg.num_kv_heads, attn_scale, att_scr, att_scr_floats, ga, qfull, st);
            } else {
                Kvq8 kq{rg.k_q8, rg.ks_q8, (size_t) cfg.num_kv_heads * (size_t) cfg.head_dim};
                Kvq8 vq{rg.v_q8, rg.vs_q8, (size_t) cfg.num_kv_heads * (size_t) cfg.head_dim};
                attn_ok = fdec_xor_ring_q8(qo, kq, vq, rp, B, cfg.head_dim, cfg.num_heads, cfg.num_kv_heads,
                                           attn_scale, att_scr, att_scr_floats, ga, qfull, st);
            }
            if (!attn_ok) {
                if (!rg.q8) {
                    poly_launch_pdl(dmtp_ops::portable_ring_attn_kernel<false>,
                                    dim3((unsigned) cfg.num_heads, (unsigned) B), dim3(dmtp_ops::kHeadDim), 0, st,
                                    qo, rg.k_f16, (const uint16_t*) nullptr, rg.v_f16, (const uint16_t*) nullptr,
                                    pos_dev, pos0_host, rp.window, rp.min_pos, rg.cap, B, cfg.num_heads,
                                    cfg.num_kv_heads, attn_scale, qfull, ga);
                } else {
                    poly_launch_pdl(dmtp_ops::portable_ring_attn_kernel<true>,
                                    dim3((unsigned) cfg.num_heads, (unsigned) B), dim3(dmtp_ops::kHeadDim), 0, st,
                                    qo, rg.k_q8, rg.ks_q8, rg.v_q8, rg.vs_q8, pos_dev, pos0_host, rp.window, rp.min_pos,
                                    rg.cap, B, cfg.num_heads, cfg.num_kv_heads, attn_scale, qfull, ga);
                }
                check_kernel("portable_ring_attn");
            }

            if (q_big) {
                poly_launch_pdl(quant_rows_kernel, dim3((unsigned) ((AQ / 32 + 7) / 8), (unsigned) B), dim3(256), 0, st,
                                ga, AQ, blk_xq, blk_xd);
                check_kernel("quant_ga");
            }
            {
                const MatSlot* ms[1] = {&L.o_proj};
                float* ys[1] = {out};
                launch_gemm(ms, ys, 1, ga, blk_xq, blk_xd, B, st);
            }
            poly_launch_pdl(dmtp_ops::dyn_conv2_finish_combine_kernel, dim3((unsigned) B), dim3(256), 0, st,
                            out, dyn + 2 * groups, dyn_stride, L.base_a + 2 * N, inj, x, hc, N, G, 0.0f);
            check_kernel("dyn_conv2_attn_finish");

            // --- MLP sublayer ---
            run_mixer(L.mix_m, x, B, mixed, /*quant_out=*/true, st);
            {
                const MatSlot* ms[1] = {&L.conv_f};
                float* ys[1] = {dyn};
                launch_gemm(ms, ys, 1, mixed, blk_xq, blk_xd, B, st);
            }
            poly_launch_pdl(dmtp_ops::dyn_conv2_prepare_kernel,
                            dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) B), dim3(256), 0, st,
                            mixed, dyn, dyn_stride, L.base_f, N, G,
                            q_big ? nullptr : xc, q_big ? blk_xq : nullptr, q_big ? blk_xd : nullptr);
            check_kernel("dyn_conv2_mlp_prep");
            {
                const MatSlot* ms[2] = {&L.gate_proj, &L.up_proj};
                float* ys[2] = {g_mlp, u_mlp};
                launch_gemm(ms, ys, 2, xc, blk_xq, blk_xd, B, st);
            }
            poly_launch_pdl(swiglu_quant_kernel, dim3((unsigned) ((ff / 32 + 7) / 8), (unsigned) B), dim3(256), 0, st,
                            g_mlp, u_mlp, ff, q_big ? nullptr : swi,
                            q_big ? blk_xq : nullptr, q_big ? blk_xd : nullptr);
            check_kernel("swiglu_quant");
            {
                const MatSlot* ms[1] = {&L.down_proj};
                float* ys[1] = {out};
                launch_gemm(ms, ys, 1, swi, blk_xq, blk_xd, B, st);
            }
            poly_launch_pdl(dmtp_ops::dyn_conv2_finish_combine_kernel, dim3((unsigned) B), dim3(256), 0, st,
                            out, dyn + 2 * groups, dyn_stride, L.base_f + 2 * N, inj, x, hc, N, G,
                            cfg.clip_mlp_output);
            check_kernel("dyn_conv2_mlp_finish");
        }

        // 4. Final HC mixer on scored rows [scored_first .. scored_last] (rows 1..6, Dn = 6; NO final layernorm)
        run_mixer(final_mix, x + (size_t) cfg.scored_first * (size_t) hc * (size_t) N, Dn, hidden,
                  /*quant_out=*/false, st);

        if (!run_head || !head_bound) return;

        // 5. Overlap selector hidden_projection on cs2 beside target LM head + top-16 on cs
        const bool hs_fork = (cs2 != nullptr && ev_hs[0] != nullptr);
        if (hs_fork) {
            cudaEventRecord(ev_hs[0], st);
            cudaStreamWaitEvent(cs2, ev_hs[0], 0);
            const MatSlot* ms[1] = {&sel_h};
            float* ys[1] = {hsel};
            launch_gemm(ms, ys, 1, hidden, nullptr, nullptr, Dn, cs2);
            cudaEventRecord(ev_hs[1], cs2);
        }

        // Target LM head over Dn = 6 scored rows (opt-in universal 2-bit shortlist + exact rescoring, Q4_0, or native)
        if (head_timing && !graphs_on && ev_head_a) cudaEventRecord(ev_head_a, st);
        if (screen_table != nullptr) {
            kernels::native_quantize_q8_1(hidden, xq_head, N, Dn, st);
            draft_head_screen_topk(screen_table, head_w, head_type, xq_head, hidden, N, n_dvocab, Dn, kTopK,
                                   head_scale, dvocab, screen_scratch, topval, toptok, st);
        } else if (q4_head != nullptr && fused_topk && N <= 2048 && Dn <= 8) {
            const int max_b = std::min<int>(kMaxTopBlocks, std::max<int>(1, (int) ((n_dvocab + 255) / 256)));
            int n_blocks = max_b;
            if (sm_count > 0 && sm_count <= max_b) n_blocks = (max_b / sm_count) * sm_count;
            float* cval = topscratch;
            int32_t* cidx = reinterpret_cast<int32_t*>(topscratch + (size_t) Dn * (size_t) n_blocks * kTopK);
            q4_draft_head_gemv_topk(q4_head, hidden, q4_act, cval, cidx, N, n_dvocab, Dn, n_blocks, head_scale, st);
            poly_launch_pdl(topk_merge_kernel, dim3((unsigned) Dn), dim3(256), 0, st, cval, cidx, dvocab,
                            n_blocks, topval, toptok);
            check_kernel("topk_merge");
        } else {
            if (q4_head != nullptr) {
                q4_draft_head_gemv(q4_head, hidden, q4_act, logits, N, n_dvocab, Dn, head_scale, st);
            } else {
                if (head_type == 0u) {
                    gemv_f32(static_cast<const float*>(head_w), hidden, logits, N, (int) n_dvocab, (int) n_dvocab,
                             Dn, st);
                } else if (head_type == 30u) {
                    gemv_bf16(static_cast<const uint16_t*>(head_w), hidden, logits, N, (int) n_dvocab, (int) n_dvocab,
                              Dn, st);
                } else {
                    kernels::native_quantize_q8_1(hidden, xq_head, N, Dn, st);
                    const bool il_on = (head_type != 14u) &&
                                       kernels::native_mmvq_il_supported((int) head_type, Dn, (int) n_dvocab);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
                    static const bool head_mma_on = [] {
                        const char* e = std::getenv("STRATA_POLY_DF2_HEAD_MMA");
                        return !(e && e[0] == '0');
                    }();
                    if (head_mma_on && wide_mmvq::enabled() &&
                        wide_mmvq::run((int) head_type, head_w, xq_head, logits, N, (int) n_dvocab, Dn, st)) {
                        // Fast INT8 TC MMA Q6_K/Q5_K/Q4_K/Q8_0 draft head (~2.1x faster than native_mmvq)
                    } else
#endif
                    if (il_on) {
                        kernels::native_q8_1_interleave(xq_head, xil_head, N, Dn, st);
                        kernels::native_mmvq_il((int) head_type, head_w, xq_head, xil_head, logits, N, (int) n_dvocab,
                                                Dn, st);
                    } else {
                        kernels::native_mmvq((int) head_type, head_w, xq_head, logits, N, (int) n_dvocab, Dn, st);
                    }
                }
                if (head_scale != 1.0f) axpy(logits, head_scale, logits, (int) (Dn * n_dvocab), false, st);
            }
            float* cval = topscratch;
            int32_t* cidx = reinterpret_cast<int32_t*>(topscratch + (size_t) Dn * kTopBlocks * kTopK);
            poly_launch_pdl(topk_part_kernel, dim3((unsigned) Dn, (unsigned) kTopBlocks), dim3(256), 0, st,
                            logits, (int) n_dvocab, cval, cidx);
            check_kernel("topk_part");
            poly_launch_pdl(topk_merge_kernel, dim3((unsigned) Dn), dim3(256), 0, st,
                            cval, cidx, dvocab, kTopBlocks, topval, toptok);
            check_kernel("topk_merge");
        }
        if (head_timing && !graphs_on && ev_head_b) cudaEventRecord(ev_head_b, st);

        if (hs_fork) {
            cudaStreamWaitEvent(st, ev_hs[1], 0);
        } else {
            const MatSlot* ms[1] = {&sel_h};
            float* ys[1] = {hsel};
            launch_gemm(ms, ys, 1, hidden, nullptr, nullptr, Dn, st);
        }

        // 6. Candidate selector walk starting from T1 (d_tok + t1_slot)
        if (tree_on && m_tree != nullptr) {
            if (cb_q4) {
                poly_launch_pdl(select_tree_kernel<true>, dim3(1), dim3(256), 0, st,
                                hsel, topval, toptok, pred_cb, succ_cb, cfg.selector_rank, Dn, cfg.vocab_size,
                                d_tok, d_tok + cfg.t1_slot, out_tok, out_prob, d_meta + 8, m_out_q_ids, m_out_q_p,
                                m_tree, tree_temp, tree_decay, tree_width);
            } else {
                poly_launch_pdl(select_tree_kernel<false>, dim3(1), dim3(256), 0, st,
                                hsel, topval, toptok, pred_cb, succ_cb, cfg.selector_rank, Dn, cfg.vocab_size,
                                d_tok, d_tok + cfg.t1_slot, out_tok, out_prob, d_meta + 8, m_out_q_ids, m_out_q_p,
                                m_tree, tree_temp, tree_decay, tree_width);
            }
        } else if (cb_q4) {
            poly_launch_pdl(select_kernel<true>, dim3(1), dim3(256), 0, st,
                            hsel, topval, toptok, pred_cb, succ_cb, cfg.selector_rank, Dn, cfg.vocab_size,
                            d_tok + cfg.t1_slot, out_tok, out_prob, d_meta + 8, m_out_q_ids, m_out_q_p);
        } else {
            poly_launch_pdl(select_kernel<false>, dim3(1), dim3(256), 0, st,
                            hsel, topval, toptok, pred_cb, succ_cb, cfg.selector_rank, Dn, cfg.vocab_size,
                            d_tok + cfg.t1_slot, out_tok, out_prob, d_meta + 8, m_out_q_ids, m_out_q_p);
        }
        check_kernel("select");
    }

    // Full draft round sequence (captured once into draft_graph).
    void record_draft_round(cudaStream_t st) const {
        const int B = cfg.block_size;
        const int N = cfg.hidden_size;
        const int Dn = cfg.scored_last - cfg.scored_first + 1;
        // Copy mapped metadata [pos0, anchor, MASK+1..MASK+6] -> d_meta
        copy_i32_kernel<<<1, 32, 0, st>>>(d_meta, m_meta, 16);
        check_kernel("copy_meta");
        // Populate d_tok[0..B-1]: [anchor, T1 (from MTP device), MASK+1..MASK+6]
        copy_i32_kernel<<<1, 32, 0, st>>>(d_tok, d_meta + 1, 1);
        copy_i32_kernel<<<1, 32, 0, st>>>(d_tok + cfg.t1_slot, t1_tok_src, 1);
        copy_i32_kernel<<<1, 32, 0, st>>>(d_tok + 2, d_meta + 2, B - 2);
        check_kernel("copy_tok");

        // Gather block embeddings
        if (embed_kind == EmbedKind::kDeviceBuf) {
            poly_launch_pdl(embed_gather_kernel, dim3((unsigned) ((N + 255) / 256), (unsigned) B), dim3(256), 0, st,
                            static_cast<const uint8_t*>(tok_embd_dev), tok_embd_type, tok_embd_vocab, d_tok, N, emb);
            check_kernel("embed_gather");
        } else {
            poly_launch_pdl(host_embed_fill_dmtp_kernel, dim3((unsigned) ((N + 255) / 256)), dim3(256), 0, st,
                            m_emb_pair, mask_rows_dev, emb, N, B);
            check_kernel("host_embed_fill");
        }

        // Core block forward + head + selector
        record_block_core(emb, h_mtp_src, d_meta, 0, /*run_head=*/true, st);

        // Land [T1, d1..d6] & [t1_prob, c1..c6] into mapped output
        poly_launch_pdl(pack_dmtp_outputs_kernel, dim3(1), dim3(32), 0, st,
                        d_tok + cfg.t1_slot, t1_prob_src, out_tok, out_prob, Dn, m_out_ids, m_out_conf);
        check_kernel("pack_outputs");
    }

    bool capture_draft_graph(std::string& err) {
        if (draft_graph) return true;
        if (!t1_tok_src || !t1_prob_src || !h_mtp_src) {
            err = "dmtp_poly: MTP draft sources not wired before capture";
            return false;
        }
        if (embed_kind == EmbedKind::kNone) {
            err = "dmtp_poly: embeddings not bound before capture";
            return false;
        }
        // #2019: Opt into 49,664 B dynamic SMEM BEFORE cudaStreamBeginCapture so NTL=2 never silently falls back!
        fdec_xor_warmup(device);
        const auto t0 = Clock::now();
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dmtp_poly: cudaStreamBeginCapture failed";
            return false;
        }
        bool ok = true;
        try {
            PolyPdlScope pdl(pdl_on);
            record_draft_round(cs);
        } catch (const std::exception& e) {
            err = e.what();
            ok = false;
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&draft_graph, graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dmtp_poly: draft graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(draft_graph, cs);
        cudaStreamSynchronize(cs);
        (void) t0;
        return true;
    }

    bool capture_early_graph(int n, std::string& err) {
        if (n < 1 || n > kMaxWindowRows) return false;
        if (early_graphs[n]) return true;
        if (cudaStreamBeginCapture(early, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dmtp_poly: cudaStreamBeginCapture(early) failed";
            return false;
        }
        bool ok = true;
        try {
            PolyPdlScope pdl(pdl_on);
            copy_i32_kernel<<<1, 32, 0, early>>>(d_early_meta, m_early_meta, 4);
            check_kernel("copy_early_meta");
            record_context_f32(tap_landing, n, d_early_meta, 0, /*use_early=*/true, /*l4_only=*/false, early);
        } catch (const std::exception& e) {
            err = e.what();
            ok = false;
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(early, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&early_graphs[n], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dmtp_poly: early commit graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(early_graphs[n], early);
        cudaStreamSynchronize(early);
        return true;
    }
};

// ============================================================================
// Public DmtpDrafter API
// ============================================================================

DmtpDrafter::DmtpDrafter() = default;
DmtpDrafter::~DmtpDrafter() { delete impl_; }

DmtpWeightFormat DmtpDrafter::parse_weight_format(const char* s, DmtpWeightFormat fallback) {
    if (!s || !*s) return fallback;
    std::string v(s);
    for (char& c : v) c = (char) std::tolower((unsigned char) c);
    if (v == "auto") return DmtpWeightFormat::kAuto;
    if (v == "bf16" || v == "fp16") return DmtpWeightFormat::kBF16;
    if (v == "q8" || v == "q8_0" || v == "int8") return DmtpWeightFormat::kQ8;
    if (v == "nvfp4" || v == "fp4") return DmtpWeightFormat::kNVFP4;
    return fallback;
}

int DmtpDrafter::resolve_full_window(int requested, int max_context, size_t gpu_total_bytes) {
    int req = requested;
    if (req < 0) {
        if (const char* env = std::getenv("STRATA_POLY_DMTP_FULL_WINDOW"); env && *env) {
            std::string s(env);
            for (char& c : s) c = (char) std::tolower((unsigned char) c);
            if (s != "auto") {
                req = std::atoi(s.c_str());
                if (req < 0) req = -1;
            }
        }
    }
    if (req == 0) return 0;   // explicitly uncapped
    if (req > 0) return req;
    // #1810 auto policy: uncapped on >=24 GB cards up to 64K; capped to 16384 on <=12 GB (or <20 GB) or >64K ctx.
    const bool large_vram = (gpu_total_bytes >= (size_t(20) << 30));
    if (large_vram && max_context <= 65536) return 0;
    return 16384;
}

bool DmtpDrafter::load(const std::string& path, int device, std::string& err, const LoadOptions& opts) {
    delete impl_;
    impl_ = nullptr;
    OnDevice dev_guard(device);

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
    if (!fs::is_regular_file(cfg_path, ec) || !fs::is_regular_file(st_path, ec)) {
        err = "dmtp_poly: expected config.json and model.safetensors in " + path;
        return false;
    }

    // 1. Parse config.json
    std::string cfg_raw;
    {
        std::ifstream f(cfg_path, std::ios::binary);
        if (!f) { err = "dmtp_poly: cannot open " + cfg_path; return false; }
        cfg_raw.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    JsonVal root;
    JsonParser jp{cfg_raw.data(), cfg_raw.data() + cfg_raw.size()};
    std::string jerr;
    if (!jp.parse(root, jerr) || root.type != JsonVal::kObj) {
        err = "dmtp_poly: malformed config.json (" + jerr + ")";
        return false;
    }
    const JsonVal* dc = root.get("dflash_config");
    if (!dc || dc->type != JsonVal::kObj) {
        err = "dmtp_poly: config.json missing dflash_config";
        return false;
    }

    Config C;
    C.hidden_size = get_i(root, "hidden_size", 0);
    C.num_layers = get_i(root, "num_hidden_layers", 0);
    C.num_heads = get_i(root, "num_attention_heads", 0);
    C.num_kv_heads = get_i(root, "num_key_value_heads", 0);
    C.head_dim = get_i(root, "head_dim", 256);
    C.intermediate_size = get_i(root, "intermediate_size", 0);
    C.vocab_size = get_i64(root, "vocab_size", 0);
    C.rms_norm_eps = get_f(root, "rms_norm_eps", 1e-6f);
    C.rope_theta = get_f(root, "rope_theta", 10000000.0f);
    const float partial_rot = get_f(root, "partial_rotary_factor", 0.25f);
    C.rotary_dim = (int) std::llround((double) partial_rot * (double) C.head_dim);
    C.is_causal = get_b(root, "is_causal", false);
    C.block_size = get_i(*dc, "block_size", get_i(root, "block_size", 8));
    C.sliding_window = get_i(*dc, "swa_window_size", 2048);
    C.conv_kernel_size = get_i(*dc, "conv_kernel_size", 2);
    C.conv_group_size = get_i(*dc, "conv_group_size", 16);
    C.hc_count = get_i(*dc, "hc_count", 4);
    C.hc_lowrank = get_i(*dc, "hc_lowrank", 256);
    C.cond_rank = get_i(*dc, "mtp_t1_residual_rank", 256);
    C.cond_eps = get_f(*dc, "mtp_t1_residual_eps", 1e-6f);
    C.t1_slot = get_i(*dc, "mtp_t1_input_slot", 1);
    C.selector_rank = get_i(*dc, "selector_rank", 256);
    C.selector_top_k = get_i(*dc, "selector_top_k", 16);
    C.mask_token_id = get_i(*dc, "mask_token_id", 248280);
    C.clip_mlp_output = get_f(*dc, "clip_mlp_output", 1000.0f);

    // Validate required DMTP config semantics (strictly by geometry/architecture, NO model-name check!)
    if (get_s(*dc, "mask_mode") != "consecutive" ||
        get_s(*dc, "target_hidden_source") != "post_next_hc_mix" ||
        get_s(*dc, "hc_method") != "gated_residual_simple" ||
        get_s(*dc, "conv_type") != "dflash2" ||
        get_s(*dc, "mtp_t1_residual_type") != "frozen_t1_lowrank_rmsnorm" ||
        !get_b(*dc, "use_attn_output_gate", false) ||
        !get_b(*dc, "use_final_hc_mixer", false) ||
        !get_b(*dc, "mtp", false) ||
        !get_b(*dc, "mtp_t1_residual", false) ||
        get_b(*dc, "has_final_layernorm", true) ||
        get_b(*dc, "mtp_t1_residual_norm_zero_centered_gamma", true)) {
        err = "dmtp_poly: unsupported dflash_config flags for DMTP drafter";
        return false;
    }

    if (const JsonVal* tl = dc->get("target_layer_ids"); tl && tl->type == JsonVal::kArr) {
        for (const auto& v : tl->arr) C.tap_layers.push_back((int) v.i64);
    }
    if (const JsonVal* fl = dc->get("full_attention_layer_ids"); fl && fl->type == JsonVal::kArr) {
        for (const auto& v : fl->arr) C.full_attention_layers.push_back((int) v.i64);
    }
    if (const JsonVal* sr = dc->get("scored_query_slots"); sr && sr->type == JsonVal::kArr && !sr->arr.empty()) {
        C.scored_first = (int) sr->arr.front().i64;
        C.scored_last = (int) sr->arr.back().i64;
        for (size_t i = 0; i < sr->arr.size(); ++i) {
            if ((int) sr->arr[i].i64 != C.scored_first + (int) i) {
                err = "dmtp_poly: scored_query_slots must be contiguous";
                return false;
            }
        }
    }

    // Geometry checks (strictly architectural — works on any Qwen4 fine-tune/abliterated/Unbound/GSQ-RCO GGUF)
    if (C.block_size != 8 || C.num_layers < 1 || C.hidden_size <= 0 || C.hidden_size % 256 != 0 ||
        C.head_dim != 256 || C.num_kv_heads < 1 || C.num_heads % C.num_kv_heads != 0 ||
        (C.num_heads / C.num_kv_heads != 8 && C.num_heads / C.num_kv_heads != 16) ||
        C.rotary_dim < 2 || C.rotary_dim % 2 != 0 || C.rotary_dim > C.head_dim ||
        C.intermediate_size <= 0 || C.intermediate_size % 256 != 0 ||
        C.conv_kernel_size != 2 || C.conv_group_size <= 0 || C.hidden_size % C.conv_group_size != 0 ||
        C.hc_count < 1 || C.hc_count > dmtp_ops::kMaxHc ||
        C.hc_lowrank <= 0 || C.hc_lowrank % 256 != 0 ||
        C.cond_rank <= 0 || C.cond_rank % 256 != 0 ||
        C.selector_rank != 256 || C.selector_top_k != kTopK ||
        C.is_causal || C.t1_slot != 1 || C.scored_first != 1 || C.scored_last != C.block_size - 2 ||
        C.tap_layers.empty() || C.mask_token_id < 0 || C.mask_token_id + C.block_size > C.vocab_size) {
        err = "dmtp_poly: unsupported DMTP geometry in config.json";
        return false;
    }
    if (opts.target_n_embd > 0 && C.hidden_size != opts.target_n_embd) {
        err = "dmtp_poly: hidden_size mismatch (" + std::to_string(C.hidden_size) + " vs target " +
              std::to_string(opts.target_n_embd) + ")";
        return false;
    }
    if (opts.target_hc > 0 && C.hc_count != opts.target_hc) {
        err = "dmtp_poly: hc_count mismatch (" + std::to_string(C.hc_count) + " vs target " +
              std::to_string(opts.target_hc) + ")";
        return false;
    }
    if (opts.target_n_vocab > 0 && C.vocab_size != opts.target_n_vocab) {
        err = "dmtp_poly: vocab_size mismatch (" + std::to_string(C.vocab_size) + " vs target " +
              std::to_string(opts.target_n_vocab) + ")";
        return false;
    }
    if (opts.target_n_layer > 0) {
        for (int t : C.tap_layers) {
            if (t < 0 || t >= opts.target_n_layer) {
                err = "dmtp_poly: tap layer " + std::to_string(t) + " out of target range [0, " +
                      std::to_string(opts.target_n_layer) + ")";
                return false;
            }
        }
    }

    // 2. Open model.safetensors
    SafeTensorsFile st;
    if (!st.open(st_path, err)) return false;

    auto impl = std::make_unique<Impl>();
    impl->cfg = C;
    impl->device = device;
    impl->cb_q4 = opts.codebook_q4;
    impl->head_q4_opt = opts.head_q4;

    // Query device capabilities
    size_t free_b = 0, total_b = 0;
    (void) cudaMemGetInfo(&free_b, &total_b);
#if !defined(__HIPCC__)
    cudaDeviceGetAttribute(&impl->sm_major, cudaDevAttrComputeCapabilityMajor, device);
    cudaDeviceGetAttribute(&impl->sm_minor, cudaDevAttrComputeCapabilityMinor, device);
    cudaDeviceGetAttribute(&impl->sm_count, cudaDevAttrMultiProcessorCount, device);
    impl->tc_sm80 = (impl->sm_major >= 8);
    if (const char* p = std::getenv("STRATA_POLY_DMTP_PDL"); p && p[0] == '0') impl->pdl_on = false;
#else
    impl->tc_sm80 = false;
    impl->pdl_on = false;
#endif
    if (const char* g = std::getenv("STRATA_POLY_DMTP_GRAPHS"); g && g[0] == '0') impl->graphs_on = false;

    // Resolve weight format (STRATA_POLY_DMTP_WEIGHTS=auto|nvfp4|q8|bf16)
    DmtpWeightFormat wf = opts.weights;
    if (wf == DmtpWeightFormat::kAuto) {
        wf = parse_weight_format(std::getenv("STRATA_POLY_DMTP_WEIGHTS"), DmtpWeightFormat::kAuto);
    }
    impl->wf_req = wf;
    if (wf == DmtpWeightFormat::kAuto) {
#if !defined(__HIPCC__)
        if (impl->sm_major >= 12) {
            impl->wf_big = DmtpWeightFormat::kNVFP4;
            impl->wf_small = DmtpWeightFormat::kQ8;
        } else {
            impl->wf_big = DmtpWeightFormat::kQ8;
            impl->wf_small = DmtpWeightFormat::kQ8;
        }
#else
        impl->wf_big = DmtpWeightFormat::kQ8;
        impl->wf_small = DmtpWeightFormat::kQ8;
#endif
    } else if (wf == DmtpWeightFormat::kBF16) {
        impl->wf_big = DmtpWeightFormat::kBF16;
        impl->wf_small = DmtpWeightFormat::kBF16;
    } else if (wf == DmtpWeightFormat::kQ8) {
        impl->wf_big = DmtpWeightFormat::kQ8;
        impl->wf_small = DmtpWeightFormat::kQ8;
    } else {
#if !defined(__HIPCC__)
        if (impl->tc_sm80) {
            impl->wf_big = DmtpWeightFormat::kNVFP4;
            impl->wf_small = DmtpWeightFormat::kQ8;
        } else {
            impl->wf_big = DmtpWeightFormat::kQ8;
            impl->wf_small = DmtpWeightFormat::kQ8;
        }
#else
        impl->wf_big = DmtpWeightFormat::kQ8;
        impl->wf_small = DmtpWeightFormat::kQ8;
#endif
    }

    // Resolve #1810 layer-4 full-attention window & Q8 ring policy
    const int max_ctx = std::max(opts.max_context, C.sliding_window + 64);
    impl->full_window = resolve_full_window(opts.full_window, max_ctx, total_b);
    const int eff_l4_span = (impl->full_window > 0) ? std::min(max_ctx, impl->full_window) : max_ctx;
    impl->full_cap = std::max(C.sliding_window + 64, eff_l4_span + 64);
    int l4_q8_req = opts.l4_kv_q8;
    if (l4_q8_req < 0) {
        if (const char* env = std::getenv("STRATA_POLY_DMTP_L4_Q8"); env && *env) {
            if (env[0] == '0') l4_q8_req = 0;
            else if (env[0] == '1') l4_q8_req = 1;
        }
    }
    impl->l4_q8 = (l4_q8_req >= 0) ? (l4_q8_req != 0) : (impl->full_cap > 4096);
    impl->head_screen_opt = !impl->head_q4_opt && (opts.head_screen || draft_head_screen_enabled());
    if (const char* ht = std::getenv("STRATA_POLY_DMTP_HEAD_TIMING"); ht && ht[0] == '1') {
        impl->head_timing = true;
        impl->graphs_on = false;   // stream-level events measure exact LM head stage duration
    }

    // 3. Create streams & events
    if (cudaStreamCreateWithFlags(&impl->cs, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&impl->cs2, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&impl->early, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&impl->ev_early_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&impl->ev_hs[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&impl->ev_hs[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreate(&impl->ev_t0) != cudaSuccess ||
        cudaEventCreate(&impl->ev_t1) != cudaSuccess) {
        err = "dmtp_poly: failed to create CUDA streams/events";
        return false;
    }
    if (impl->head_timing) {
        if (cudaEventCreate(&impl->ev_head_a) != cudaSuccess || cudaEventCreate(&impl->ev_head_b) != cudaSuccess) {
            err = "dmtp_poly: failed to create head timing events";
            return false;
        }
    }

    // 4. Read & upload all weights from model.safetensors (single streaming pass + GPU quant)
    const int N = C.hidden_size, hc = C.hc_count, wide = hc * N, lr = C.hc_lowrank, cr = C.cond_rank;
    const int AQ = C.num_heads * C.head_dim, KV = C.num_kv_heads * C.head_dim, ff = C.intermediate_size;
    const int NT = (int) C.tap_layers.size();
    const int conv_rows = 4 * (N / C.conv_group_size);
    const int R = C.selector_rank;

    std::ifstream sf(st_path, std::ios::binary);
    if (!sf) { err = "dmtp_poly: failed to open " + st_path; return false; }

    // Reusable host/device BF16 staging buffer for load-time GPU quantization
    const size_t max_mat_elems = std::max<size_t>({
        (size_t) N * (size_t) N * (size_t) NT,
        (size_t) 2 * (size_t) AQ * (size_t) N,
        (size_t) 2 * (size_t) ff * (size_t) N,
        (size_t) wide * (size_t) std::max(lr, hc),
        (size_t) C.vocab_size * (size_t) R,
    });
    std::vector<uint16_t> host_buf;
    uint16_t* d_stage = nullptr;
    if (cudaMalloc(&d_stage, max_mat_elems * 2) != cudaSuccess) {
        err = "dmtp_poly: out of device memory for load staging";
        return false;
    }
    struct StageFree {
        uint16_t*& p;
        ~StageFree() { if (p) cudaFree(p); }
    } free_stage{d_stage};

    auto read_bf16 = [&](const std::string& name, std::initializer_list<int64_t> want,
                         std::vector<uint16_t>& dst) -> bool {
        const SafeTensorsFile::Entry* e = st.find(name);
        if (!e) { err = "dmtp_poly: missing tensor " + name; return false; }
        if (e->dtype != "BF16") { err = "dmtp_poly: tensor " + name + " is " + e->dtype + ", expected BF16"; return false; }
        if (!has_shape(*e, want)) { err = "dmtp_poly: wrong shape for tensor " + name; return false; }
        int64_t elems = 1;
        for (int64_t w : want) elems *= w;
        if (e->bytes != (uint64_t) elems * 2) { err = "dmtp_poly: wrong byte size for " + name; return false; }
        dst.resize((size_t) elems);
        sf.seekg((std::streamoff) e->offset);
        sf.read(reinterpret_cast<char*>(dst.data()), (std::streamsize) e->bytes);
        if (!sf) { err = "dmtp_poly: short read on " + name; return false; }
        return true;
    };

    auto upload_f32 = [&](const std::string& name, std::initializer_list<int64_t> want, float add) -> const float* {
        if (!read_bf16(name, want, host_buf)) return nullptr;
        const size_t n = host_buf.size();
        float* d = (float*) impl->dmalloc(n * sizeof(float), err, name.c_str());
        if (!d) return nullptr;
        if (cudaMemcpyAsync(d_stage, host_buf.data(), n * 2, cudaMemcpyHostToDevice, impl->cs) != cudaSuccess) {
            err = "dmtp_poly: H2D failed on " + name;
            return nullptr;
        }
        bf16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, impl->cs>>>(d_stage, d, n, add);
        cudaStreamSynchronize(impl->cs);
        return d;
    };

    auto upload_raw_bf16 = [&](const std::string& name, std::initializer_list<int64_t> want) -> const uint16_t* {
        if (!read_bf16(name, want, host_buf)) return nullptr;
        const size_t bytes = host_buf.size() * 2;
        uint16_t* d = (uint16_t*) impl->dmalloc(bytes, err, name.c_str());
        if (!d) return nullptr;
        if (cudaMemcpy(d, host_buf.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dmtp_poly: H2D failed on " + name;
            return nullptr;
        }
        return d;
    };

    auto upload_mat_from_host = [&](DmtpWeightFormat fmt, const uint16_t* src, int rows, int K,
                                    const char* what) -> MatSlot {
        MatSlot m;
        m.fmt = fmt;
        m.n_out = rows;
        m.n_in = K;
        const size_t elems = (size_t) rows * (size_t) K;
        if (fmt == DmtpWeightFormat::kBF16) {
            void* d = impl->dmalloc(elems * 2, err, what);
            if (!d || cudaMemcpy(d, src, elems * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (err.empty()) err = std::string("dmtp_poly: H2D failed on ") + what;
                return MatSlot{};
            }
            m.q = d;
            return m;
        }
        if (cudaMemcpyAsync(d_stage, src, elems * 2, cudaMemcpyHostToDevice, impl->cs) != cudaSuccess) {
            err = std::string("dmtp_poly: H2D staging failed on ") + what;
            return MatSlot{};
        }
        if (fmt == DmtpWeightFormat::kQ8) {
            const int64_t n_blocks = (int64_t) rows * (int64_t) (K / 32);
            int8_t* qs = (int8_t*) impl->dmalloc(elems, err, what);
            __half* dpl = (__half*) impl->dmalloc((size_t) n_blocks * sizeof(__half), err, what);
            if (!qs || !dpl) return MatSlot{};
            bf16_to_q8_tile256_kernel<<<(unsigned) ((n_blocks + 255) / 256), 256, 0, impl->cs>>>(
                d_stage, qs, dpl, K, n_blocks);
            if (cudaStreamSynchronize(impl->cs) != cudaSuccess) {
                err = std::string("dmtp_poly: Q8 quant failed on ") + what;
                return MatSlot{};
            }
            m.q = qs;
            m.d = dpl;
            return m;
        }
#if !defined(__HIPCC__)
        // kNVFP4
        const int64_t n_groups = (int64_t) rows * (int64_t) (K / 16);
        uint8_t* qs = (uint8_t*) impl->dmalloc(elems / 2, err, what);
        uint8_t* spl = (uint8_t*) impl->dmalloc((size_t) n_groups, err, what);
        if (!qs || !spl) return MatSlot{};
        bf16_to_nvfp4_tile256_kernel<<<(unsigned) ((n_groups + 255) / 256), 256, 0, impl->cs>>>(
            d_stage, qs, spl, K, n_groups);
        if (cudaStreamSynchronize(impl->cs) != cudaSuccess) {
            err = std::string("dmtp_poly: NVFP4 quant failed on ") + what;
            return MatSlot{};
        }
        m.q = qs;
        m.d = spl;
        return m;
#else
        err = "dmtp_poly: NVFP4 not supported on HIP";
        return MatSlot{};
#endif
    };

    auto upload_mat = [&](DmtpWeightFormat fmt, const std::string& name, int rows, int K) -> MatSlot {
        if (!read_bf16(name, {rows, K}, host_buf)) return MatSlot{};
        return upload_mat_from_host(fmt, host_buf.data(), rows, K, name.c_str());
    };

    auto upload_mixer = [&](const std::string& p, bool has_inject, MixerWeights& mw) -> bool {
        mw.norm = upload_f32(p + "hc_norm.weight", {wide}, 0.0f);   // raw (+1 in dmtp_ops::hc_norm_kernel)
        mw.down = upload_mat(impl->wf_small, p + "input_mix_weight_down.weight", lr, wide);
        mw.up = upload_mat(impl->wf_small, p + "input_mix_weight_up.weight", wide, lr);
        if (has_inject) mw.inject = upload_raw_bf16(p + "block_inject_weight.weight", {hc, wide});
        return mw.norm && mw.down.q && mw.up.q && (!has_inject || mw.inject);
    };

    impl->fc_w = upload_mat(impl->wf_small, "fc.weight", N, N * NT);
    impl->hidden_norm = upload_f32("hidden_norm.weight", {N}, 1.0f);   // zero-centered (+1 folded)
    if (!impl->fc_w.q || !impl->hidden_norm) return false;
    if (!upload_mixer("hc_mixer.", false, impl->final_mix)) return false;

    impl->cond_norm = upload_f32("mtp_prefix_conditioner.norm.weight", {N}, 0.0f);   // plain gamma (NO +1)
    impl->cond_down = upload_mat(impl->wf_small, "mtp_prefix_conditioner.down_proj.weight", cr, N);
    impl->cond_up = upload_mat(impl->wf_small, "mtp_prefix_conditioner.proj.weight", N, cr);
    if (!impl->cond_norm || !impl->cond_down.q || !impl->cond_up.q) return false;

    impl->sel_h = upload_mat(DmtpWeightFormat::kBF16, "candidate_selector.hidden_projection.weight", R, N);
    if (!impl->sel_h.q) return false;

    auto upload_codebook = [&](const std::string& name) -> const uint16_t* {
        if (!read_bf16(name, {C.vocab_size, R}, host_buf)) return nullptr;
        if (!impl->cb_q4) {
            const size_t bytes = host_buf.size() * 2;
            uint16_t* d = (uint16_t*) impl->dmalloc(bytes, err, name.c_str());
            if (!d || cudaMemcpy(d, host_buf.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (err.empty()) err = "dmtp_poly: H2D failed on " + name;
                return nullptr;
            }
            return d;
        }
        const int64_t n_blocks = C.vocab_size * (int64_t) (R / 32);
        uint8_t* d = (uint8_t*) impl->dmalloc((size_t) n_blocks * 18, err, name.c_str());
        if (!d) return nullptr;
        if (cudaMemcpyAsync(d_stage, host_buf.data(), host_buf.size() * 2, cudaMemcpyHostToDevice, impl->cs) !=
            cudaSuccess) {
            err = "dmtp_poly: H2D staging failed on " + name;
            return nullptr;
        }
        bf16_to_q4_rows_kernel<<<(unsigned) ((n_blocks + 255) / 256), 256, 0, impl->cs>>>(d_stage, d, n_blocks);
        if (cudaStreamSynchronize(impl->cs) != cudaSuccess) {
            err = "dmtp_poly: Q4 codebook quant failed on " + name;
            return nullptr;
        }
        return reinterpret_cast<const uint16_t*>(d);
    };
    impl->pred_cb = upload_codebook("candidate_selector.predecessor_codebook");
    impl->succ_cb = upload_codebook("candidate_selector.successor_codebook");
    if (!impl->pred_cb || !impl->succ_cb) return false;

    // 5 layers
    impl->layers.resize((size_t) C.num_layers);
    std::vector<uint16_t> q_tmp, g_tmp, qg_tmp;
    for (int l = 0; l < C.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        LayerWeights& L = impl->layers[(size_t) l];
        L.full = std::find(C.full_attention_layers.begin(), C.full_attention_layers.end(), l) !=
                 C.full_attention_layers.end();
        L.kv_q8 = L.full && impl->l4_q8;

        // Interleave q_proj and output_gate_proj head-by-head: [h_q(256), h_gate(256)]
        if (!read_bf16(p + "self_attn.q_proj.weight", {AQ, N}, q_tmp)) return false;
        if (!read_bf16(p + "self_attn.output_gate_proj.weight", {AQ, N}, g_tmp)) return false;
        qg_tmp.resize((size_t) 2 * (size_t) AQ * (size_t) N);
        for (int h = 0; h < C.num_heads; ++h) {
            for (int r = 0; r < C.head_dim; ++r) {
                std::memcpy(&qg_tmp[((size_t) (2 * h) * C.head_dim + r) * N],
                            &q_tmp[((size_t) h * C.head_dim + r) * N], (size_t) N * 2);
                std::memcpy(&qg_tmp[((size_t) (2 * h + 1) * C.head_dim + r) * N],
                            &g_tmp[((size_t) h * C.head_dim + r) * N], (size_t) N * 2);
            }
        }
        L.q_gate = upload_mat_from_host(impl->wf_big, qg_tmp.data(), 2 * AQ, N, (p + "q_gate").c_str());
        L.k_proj = upload_mat(impl->wf_big, p + "self_attn.k_proj.weight", KV, N);
        L.v_proj = upload_mat(impl->wf_big, p + "self_attn.v_proj.weight", KV, N);
        L.o_proj = upload_mat(impl->wf_big, p + "self_attn.o_proj.weight", N, AQ);
        L.gate_proj = upload_mat(impl->wf_big, p + "mlp.gate_proj.weight", ff, N);
        L.up_proj = upload_mat(impl->wf_big, p + "mlp.up_proj.weight", ff, N);
        L.down_proj = upload_mat(impl->wf_big, p + "mlp.down_proj.weight", N, ff);
        L.conv_a = upload_mat(impl->wf_small, p + "attention_conv.kernel_projection.weight", conv_rows, N);
        L.conv_f = upload_mat(impl->wf_small, p + "mlp_conv.kernel_projection.weight", conv_rows, N);
        if (!upload_mixer(p + "attn_hc.", true, L.mix_a)) return false;
        if (!upload_mixer(p + "mlp_hc.", true, L.mix_m)) return false;
        L.q_norm = upload_f32(p + "self_attn.q_norm.weight", {C.head_dim}, 0.0f);   // raw (+1 in kernel)
        L.k_norm = upload_f32(p + "self_attn.k_norm.weight", {C.head_dim}, 0.0f);   // raw (+1 in kernel)
        L.base_a = upload_f32(p + "attention_conv.base_kernel", {2, 2, N}, 0.0f);
        L.base_f = upload_f32(p + "mlp_conv.base_kernel", {2, 2, N}, 0.0f);
        if (!L.q_gate.q || !L.k_proj.q || !L.v_proj.q || !L.o_proj.q || !L.gate_proj.q || !L.up_proj.q ||
            !L.down_proj.q || !L.conv_a.q || !L.conv_f.q || !L.q_norm || !L.k_norm || !L.base_a || !L.base_f)
            return false;
    }

    // Release load-time staging before allocating rings & scratch
    host_buf.clear(); host_buf.shrink_to_fit();
    q_tmp.clear(); q_tmp.shrink_to_fit();
    g_tmp.clear(); g_tmp.shrink_to_fit();
    qg_tmp.clear(); qg_tmp.shrink_to_fit();
    cudaFree(d_stage);
    d_stage = nullptr;

    // 5. Allocate per-layer KV rings (layers 0..3: sliding window + 64; layer 4: full_cap, FP16 or Q8_0)
    impl->rings.resize((size_t) C.num_layers);
    for (int l = 0; l < C.num_layers; ++l) {
        RingBuf& rg = impl->rings[(size_t) l];
        const LayerWeights& L = impl->layers[(size_t) l];
        rg.cap = L.full ? (int64_t) impl->full_cap : (int64_t) (C.sliding_window + 64);
        rg.q8 = L.kv_q8;
        if (!rg.q8) {
            const size_t bytes = (size_t) rg.cap * (size_t) KV * sizeof(uint16_t);
            rg.k_f16 = (uint16_t*) impl->dmalloc(bytes, err, "kv ring k");
            rg.v_f16 = (uint16_t*) impl->dmalloc(bytes, err, "kv ring v");
            if (!rg.k_f16 || !rg.v_f16) return false;
            cudaMemset(rg.k_f16, 0, bytes);
            cudaMemset(rg.v_f16, 0, bytes);
        } else {
            const size_t cbytes = (size_t) rg.cap * (size_t) KV * sizeof(int8_t);
            const size_t sbytes = (size_t) rg.cap * (size_t) (KV / 32) * sizeof(uint16_t);
            rg.k_q8 = (int8_t*) impl->dmalloc(cbytes, err, "kv q8 ring k");
            rg.v_q8 = (int8_t*) impl->dmalloc(cbytes, err, "kv q8 ring v");
            rg.ks_q8 = (uint16_t*) impl->dmalloc(sbytes, err, "kv q8 ring ks");
            rg.vs_q8 = (uint16_t*) impl->dmalloc(sbytes, err, "kv q8 ring vs");
            if (!rg.k_q8 || !rg.v_q8 || !rg.ks_q8 || !rg.vs_q8) return false;
            cudaMemset(rg.k_q8, 0, cbytes);
            cudaMemset(rg.v_q8, 0, cbytes);
            cudaMemset(rg.ks_q8, 0, sbytes);
            cudaMemset(rg.vs_q8, 0, sbytes);
        }
    }

    // 6. Allocate scratch buffers
    const int B = C.block_size;
    const int Dn = C.scored_last - C.scored_first + 1;
    const int K_tap = NT * N;
    const int blk_q_max = std::max({wide, AQ, ff, N});

    auto alloc_f = [&](size_t count, const char* what) -> float* {
        return (float*) impl->dmalloc(count * sizeof(float), err, what);
    };
    impl->tap_landing = alloc_f((size_t) kMaxWindowRows * K_tap, "tap_landing");
    impl->ctx_f32_stage = alloc_f((size_t) kContextChunk * K_tap, "ctx_f32_stage");
    impl->ctx_out = alloc_f((size_t) kContextChunk * N, "ctx_out");
    impl->ctx_norm = alloc_f((size_t) kContextChunk * N, "ctx_norm");
    impl->ctx_kb = alloc_f((size_t) kContextChunk * KV, "ctx_kb");
    impl->ctx_vb = alloc_f((size_t) kContextChunk * KV, "ctx_vb");
    impl->ctx_xq = (int8_t*) impl->dmalloc((size_t) kContextChunk * K_tap, err, "ctx_xq");
    impl->ctx_xd = alloc_f((size_t) kContextChunk * (K_tap / 32), "ctx_xd");

    impl->early_ctx = alloc_f((size_t) kMaxWindowRows * N, "early_ctx");
    impl->early_norm = alloc_f((size_t) kMaxWindowRows * N, "early_norm");
    impl->early_kb = alloc_f((size_t) kMaxWindowRows * KV, "early_kb");
    impl->early_vb = alloc_f((size_t) kMaxWindowRows * KV, "early_vb");
    impl->early_xq = (int8_t*) impl->dmalloc((size_t) kMaxWindowRows * K_tap, err, "early_xq");
    impl->early_xd = alloc_f((size_t) kMaxWindowRows * (K_tap / 32), "early_xd");

    impl->emb = alloc_f((size_t) B * N, "emb");
    impl->mask_rows_dev = alloc_f((size_t) (B - 2) * N, "mask_rows");
    impl->hn = alloc_f((size_t) N, "hn");
    impl->cd = alloc_f((size_t) cr, "cd");
    impl->delta = alloc_f((size_t) N, "delta");
    impl->x = alloc_f((size_t) B * wide, "x");
    impl->xhat = alloc_f((size_t) B * wide, "xhat");
    impl->z = alloc_f((size_t) B * lr, "z");
    impl->gate = alloc_f((size_t) B * lr, "gate");
    impl->mixw = alloc_f((size_t) B * wide, "mixw");
    impl->mixed = alloc_f((size_t) B * N, "mixed");
    impl->inj = alloc_f((size_t) B * hc, "inj");
    impl->dyn = alloc_f((size_t) B * conv_rows, "dyn");
    impl->xc = alloc_f((size_t) B * N, "xc");
    impl->qfull = alloc_f((size_t) B * 2 * AQ, "qfull");
    impl->kb = alloc_f((size_t) B * KV, "kb");
    impl->vb = alloc_f((size_t) B * KV, "vb");
    impl->qo = alloc_f((size_t) B * AQ, "qo");
    impl->ga = alloc_f((size_t) B * AQ, "ga");
    impl->out = alloc_f((size_t) B * N, "out");
    impl->g_mlp = alloc_f((size_t) B * ff, "g_mlp");
    impl->u_mlp = alloc_f((size_t) B * ff, "u_mlp");
    impl->swi = alloc_f((size_t) B * ff, "swi");
    impl->hidden = alloc_f((size_t) Dn * N, "hidden");
    impl->att_scr_floats = std::max<size_t>(fdec_xor_ring_scratch_floats(C.num_heads, B, 64), 1024u);
    impl->att_scr = alloc_f(impl->att_scr_floats, "att_scr");
    impl->blk_xq = (int8_t*) impl->dmalloc((size_t) B * blk_q_max, err, "blk_xq");
    impl->blk_xd = alloc_f((size_t) B * (blk_q_max / 32), "blk_xd");

    impl->hsel = alloc_f((size_t) Dn * R, "hsel");
    impl->topval = alloc_f((size_t) Dn * kTopK, "topval");
    impl->toptok = (int32_t*) impl->dmalloc((size_t) Dn * kTopK * sizeof(int32_t), err, "toptok");
    impl->out_tok = (int32_t*) impl->dmalloc((size_t) Dn * sizeof(int32_t), err, "out_tok");
    impl->out_prob = alloc_f((size_t) Dn, "out_prob");
    impl->topscratch = alloc_f((size_t) Dn * kMaxTopBlocks * kTopK * 2, "topscratch");
    impl->d_meta = (int32_t*) impl->dmalloc(32 * sizeof(int32_t), err, "d_meta");
    impl->d_early_meta = (int32_t*) impl->dmalloc(16 * sizeof(int32_t), err, "d_early_meta");
    impl->d_tok = (int32_t*) impl->dmalloc((size_t) B * sizeof(int32_t), err, "d_tok");

    if (!impl->tap_landing || !impl->ctx_f32_stage || !impl->ctx_out || !impl->ctx_norm || !impl->ctx_kb ||
        !impl->ctx_vb || !impl->ctx_xq || !impl->ctx_xd || !impl->early_ctx || !impl->early_norm || !impl->early_kb ||
        !impl->early_vb || !impl->early_xq || !impl->early_xd || !impl->emb || !impl->mask_rows_dev || !impl->hn ||
        !impl->cd || !impl->delta || !impl->x || !impl->xhat || !impl->z || !impl->gate || !impl->mixw ||
        !impl->mixed || !impl->inj || !impl->dyn || !impl->xc || !impl->qfull || !impl->kb || !impl->vb ||
        !impl->qo || !impl->ga || !impl->out || !impl->g_mlp || !impl->u_mlp || !impl->swi || !impl->hidden ||
        !impl->att_scr || !impl->blk_xq || !impl->blk_xd || !impl->hsel || !impl->topval || !impl->toptok ||
        !impl->out_tok || !impl->out_prob || !impl->topscratch || !impl->d_meta || !impl->d_early_meta || !impl->d_tok) {
        return false;
    }
    cudaMemset(impl->tap_landing, 0, (size_t) kMaxWindowRows * K_tap * sizeof(float));

    // Mapped pinned host buffers
    auto map_buf = [&](size_t bytes, void** h, void** d) -> bool {
        if (!alloc_mapped(bytes, h, d)) {
            err = "dmtp_poly: cudaHostAllocMapped failed";
            return false;
        }
        impl->host_allocs.push_back(*h);
        return true;
    };
    if (!map_buf(32 * sizeof(int32_t), (void**) &impl->h_meta, (void**) &impl->m_meta) ||
        !map_buf(16 * sizeof(int32_t), (void**) &impl->h_early_meta, (void**) &impl->m_early_meta) ||
        !map_buf(16 * sizeof(int32_t), (void**) &impl->h_out_ids, (void**) &impl->m_out_ids) ||
        !map_buf(16 * sizeof(float), (void**) &impl->h_out_conf, (void**) &impl->m_out_conf) ||
        !map_buf((size_t) kMaxDrafts * kTopK * sizeof(int32_t), (void**) &impl->h_out_q_ids, (void**) &impl->m_out_q_ids) ||
        !map_buf((size_t) kMaxDrafts * kTopK * sizeof(float), (void**) &impl->h_out_q_p, (void**) &impl->m_out_q_p) ||
        !map_buf(sizeof(PolyTreeSpec), (void**) &impl->h_tree, (void**) &impl->m_tree) ||
        !map_buf((size_t) 2 * (size_t) N * sizeof(float), (void**) &impl->h_emb_pair, (void**) &impl->m_emb_pair)) {
        return false;
    }
    fill_linear_poly_tree(*impl->h_tree, B);

    // #2019: Warm up dynamic SMEM attributes on this device BEFORE any capture
    fdec_xor_warmup(device);

    impl->loaded = true;
    impl_ = impl.release();
    return true;
}

bool DmtpDrafter::bind_device_embed(const void* tok_embd_dev, uint32_t tok_type, int64_t n_vocab, std::string& err) {
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    if (!tok_embd_dev || n_vocab < impl_->cfg.vocab_size) {
        err = "dmtp_poly: invalid device embedding table";
        return false;
    }
    OnDevice dev_guard(impl_->device);
    impl_->drop_graphs();
    impl_->embed_kind = Impl::EmbedKind::kDeviceBuf;
    impl_->tok_embd_dev = tok_embd_dev;
    impl_->tok_embd_type = tok_type;
    impl_->tok_embd_vocab = n_vocab;
    return true;
}

bool DmtpDrafter::bind_host_embed(HostEmbedFn fn, std::string& err) {
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    if (!fn) { err = "dmtp_poly: empty host embed callback"; return false; }
    OnDevice dev_guard(impl_->device);
    impl_->drop_graphs();
    impl_->embed_kind = Impl::EmbedKind::kHostFn;
    impl_->host_embed_fn = std::move(fn);
    // Pre-cache the 6 consecutive mask token embeddings: MASK+1 .. MASK+6
    const int B = impl_->cfg.block_size, N = impl_->cfg.hidden_size;
    std::vector<float> host_masks((size_t) (B - 2) * (size_t) N);
    for (int j = 2; j < B; ++j) {
        impl_->host_embed_fn(impl_->cfg.mask_token_id + j - 1, host_masks.data() + (size_t) (j - 2) * N);
    }
    if (cudaMemcpy(impl_->mask_rows_dev, host_masks.data(), host_masks.size() * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dmtp_poly: failed to upload mask embeddings";
        return false;
    }
    return true;
}

bool DmtpDrafter::bind_head(const void* head_w_dev, uint32_t head_type, int64_t head_rows,
                            const std::vector<int32_t>& draft_vocab, std::string& err, float head_scale,
                            const void* shared_screen_table) {
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    if (!head_w_dev || head_rows <= 0) { err = "dmtp_poly: invalid head pointer"; return false; }
    OnDevice dev_guard(impl_->device);
    impl_->drop_graphs();

    const int N = impl_->cfg.hidden_size;
    const int Dn = impl_->cfg.scored_last - impl_->cfg.scored_first + 1;
    impl_->head_type = head_type;
    impl_->head_vocab = head_rows;
    impl_->head_scale = head_scale;
    impl_->q4_head = nullptr;
    impl_->head_sub = nullptr;
    impl_->screen_table = nullptr;
    impl_->screen_table_owned = false;
    impl_->screen_scratch = nullptr;
    impl_->dvocab = nullptr;

    const int64_t active_rows = !draft_vocab.empty() ? (int64_t) draft_vocab.size() : head_rows;
    impl_->n_dvocab = active_rows;
    if (!draft_vocab.empty()) {
        const size_t dv_bytes = draft_vocab.size() * sizeof(int32_t);
        impl_->dvocab = (int32_t*) impl_->dmalloc(dv_bytes, err, "dmtp dvocab");
        if (!impl_->dvocab || cudaMemcpy(impl_->dvocab, draft_vocab.data(), dv_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            if (err.empty()) err = "dmtp_poly: failed to upload draft_vocab";
            return false;
        }
    }

    bool used_screen = false;
    if (impl_->head_screen_opt && !impl_->head_q4_opt && draft_head_screen_supported(head_type, N)) {
        const size_t tbl_bytes = draft_head_screen_bytes(N, active_rows);
        const size_t scr_bytes = draft_head_screen_topk_scratch_bytes(active_rows, Dn);
        if (shared_screen_table != nullptr) {
            void* scr = impl_->dmalloc(scr_bytes, err, "dmtp screen_scratch");
            if (scr) {
                impl_->screen_table = shared_screen_table;
                impl_->screen_table_owned = false;
                impl_->screen_scratch = scr;
                impl_->head_w = head_w_dev;  // native target head untouched for exact rescoring
                used_screen = true;
                std::fprintf(stderr,
                             "dmtp_poly: 2-bit shortlist draft head active (shared table, rows=%lld/%lld, type=%u, "
                             "scratch=%.1f MiB, 0 MiB extra table)\n",
                             (long long) active_rows, (long long) head_rows, head_type,
                             double(scr_bytes) / 1048576.0);
            } else {
                err.clear();
                (void) cudaGetLastError();
            }
        } else {
            size_t free_b = 0, total_b = 0;
            const bool have_info = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
            const size_t need_b = tbl_bytes + scr_bytes + (256ULL << 20);
            if (have_info && free_b < need_b) {
                std::fprintf(stderr,
                             "dmtp_poly: 2-bit shortlist head needs %.1f MiB (+256 MiB margin), only %.1f MiB free; "
                             "falling back to native head\n",
                             double(tbl_bytes + scr_bytes) / 1048576.0, double(free_b) / 1048576.0);
            } else {
                void* tbl = impl_->dmalloc(tbl_bytes, err, "dmtp screen_table");
                void* scr = tbl ? impl_->dmalloc(scr_bytes, err, "dmtp screen_scratch") : nullptr;
                bool s_ok = (tbl != nullptr && scr != nullptr);
                if (s_ok) {
                    try {
                        draft_head_screen_pack(head_w_dev, head_type, N, head_rows, impl_->dvocab, active_rows, tbl,
                                               impl_->cs);
                        s_ok = (cudaStreamSynchronize(impl_->cs) == cudaSuccess);
                    } catch (const std::exception& ex) {
                        std::fprintf(stderr,
                                     "dmtp_poly: 2-bit shortlist pack failed (%s); falling back to native head\n",
                                     ex.what());
                        s_ok = false;
                    }
                }
                if (s_ok) {
                    impl_->screen_table = tbl;
                    impl_->screen_table_owned = true;
                    impl_->screen_scratch = scr;
                    impl_->head_w = head_w_dev;
                    used_screen = true;
                    std::fprintf(stderr,
                                 "dmtp_poly: 2-bit shortlist draft head active (rows=%lld/%lld, type=%u, table=%.1f MiB, "
                                 "scratch=%.1f MiB)\n",
                                 (long long) active_rows, (long long) head_rows, head_type,
                                 double(tbl_bytes) / 1048576.0, double(scr_bytes) / 1048576.0);
                } else {
                    err.clear();
                    (void) cudaGetLastError();
                }
            }
        }
    }

    if (used_screen) {
        // 2-bit shortlist path quantizes hidden -> xq_head (Q8_1) for screening and reads head_w directly for exact
        // FP32 rescoring; skips the large [Dn][n_dvocab] logits buffer entirely.
        const size_t q8_1_bytes = kernels::native_q8_1_bytes(N, Dn);
        impl_->xq_head = impl_->dmalloc(align256(q8_1_bytes + 4096), err, "dmtp xq_head");
        if (!impl_->xq_head) return false;
        impl_->head_bound = true;
        return true;
    }

    if (impl_->head_q4_opt && q4_draft_head_type_supported(head_type)) {
        const size_t q4_bytes = q4_draft_head_bytes(N, active_rows);
        impl_->q4_head = impl_->dmalloc(q4_bytes, err, "dmtp q4 head");
        impl_->q4_act = impl_->dmalloc(q4_draft_head_act_bytes(N, Dn), err, "dmtp q4 act");
        if (!impl_->q4_head || !impl_->q4_act) return false;
        q4_draft_head_pack(head_w_dev, head_type, N, head_rows, impl_->dvocab, active_rows, impl_->q4_head, impl_->cs);
        if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
            err = "dmtp_poly: q4 head pack failed";
            return false;
        }
        impl_->head_w = nullptr;
    } else if (!draft_vocab.empty()) {
        const size_t row_bytes = (head_type == 0u) ? ((size_t) N * 4u)
                               : (head_type == 1u || head_type == 30u) ? ((size_t) N * 2u)
                               : kernels::native_mmvq_weight_bytes((int) head_type, N, 1);
        impl_->head_sub = impl_->dmalloc((size_t) active_rows * row_bytes, err, "dmtp head sub");
        if (!impl_->head_sub) return false;
        gather_rows_kernel<<<(unsigned) active_rows, 256, 0, impl_->cs>>>(
            static_cast<const uint8_t*>(head_w_dev), (int64_t) row_bytes, impl_->dvocab, active_rows,
            static_cast<uint8_t*>(impl_->head_sub));
        if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
            err = "dmtp_poly: head row gather failed";
            return false;
        }
        impl_->head_w = impl_->head_sub;
    } else {
        impl_->head_w = head_w_dev;
    }

    // Allocate head scratch & logits buffer (unless fused_topk handles q4_head)
    const bool need_logits = !(impl_->q4_head && impl_->fused_topk && N <= 2048 && Dn <= 8);
    if (need_logits) {
        impl_->logits = (float*) impl_->dmalloc((size_t) Dn * (size_t) active_rows * sizeof(float), err, "dmtp logits");
        if (!impl_->logits) return false;
    }
    if (!impl_->q4_head && head_type != 0u && head_type != 30u) {
        const size_t q8_1_bytes = kernels::native_q8_1_bytes(N, Dn);
        const size_t q8_il_bytes = kernels::native_q8_1_il_bytes(N, Dn);
        impl_->xq_head = impl_->dmalloc(align256(q8_1_bytes + 4096), err, "dmtp xq_head");
        impl_->xil_head = impl_->dmalloc(align256(q8_il_bytes + 4096), err, "dmtp xil_head");
        if (!impl_->xq_head || !impl_->xil_head) return false;
    }

    impl_->head_bound = true;
    return true;
}

void DmtpDrafter::set_draft_sources(const int32_t* t1_tok_dev, const float* t1_prob_dev, const float* h_mtp_dev) {
    if (!impl_) return;
    if (impl_->t1_tok_src != t1_tok_dev || impl_->t1_prob_src != t1_prob_dev || impl_->h_mtp_src != h_mtp_dev) {
        OnDevice dev_guard(impl_->device);
        impl_->drop_graphs();
    }
    impl_->t1_tok_src = t1_tok_dev;
    impl_->t1_prob_src = t1_prob_dev;
    impl_->h_mtp_src = h_mtp_dev;
}

bool DmtpDrafter::prepare(std::string& err) {
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    OnDevice dev_guard(impl_->device);
    const auto t0 = Clock::now();
    if (impl_->graphs_on && impl_->head_bound && impl_->t1_tok_src && impl_->t1_prob_src && impl_->h_mtp_src) {
        if (!impl_->capture_draft_graph(err)) return false;
    } else {
        fdec_xor_warmup(impl_->device);
    }
    ms_capture += ms_since(t0);
    return true;
}

bool DmtpDrafter::warm_commit(std::string& err) {
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    OnDevice dev_guard(impl_->device);
    fdec_xor_warmup(impl_->device);
    // Warm up early-commit graphs for n = 1..kMaxWindowRows on an idle device (prevents LAZY deadlock)
    impl_->h_early_meta[0] = 0;
    for (int n = 1; n <= kMaxWindowRows; ++n) {
        if (impl_->graphs_on) {
            if (!impl_->capture_early_graph(n, err)) return false;
        }
    }
    // Execute one dummy 1-row commit at pos=0 to force module load on idle GPU, then reset.
    if (impl_->graphs_on && impl_->early_graphs[1]) {
        if (cudaGraphLaunch(impl_->early_graphs[1], impl_->early) != cudaSuccess ||
            cudaStreamSynchronize(impl_->early) != cudaSuccess) {
            err = "dmtp_poly: warm_commit launch failed";
            return false;
        }
    } else {
        try {
            impl_->record_context_f32(impl_->tap_landing, 1, nullptr, 0, true, false, impl_->early);
            if (cudaStreamSynchronize(impl_->early) != cudaSuccess) {
                err = "dmtp_poly: warm_commit sync failed";
                return false;
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    reset();
    return true;
}

void DmtpDrafter::reset() {
    if (!impl_ || !impl_->loaded) return;
    OnDevice dev_guard(impl_->device);
    if (impl_->early_inflight) {
        cudaStreamSynchronize(impl_->early);
        impl_->early_inflight = false;
    }
    cudaStreamSynchronize(impl_->cs);
}

bool DmtpDrafter::context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err, bool l4_only) {
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    if (n <= 0) return true;
    OnDevice dev_guard(impl_->device);
    const auto t0 = Clock::now();
    if (impl_->early_inflight) {
        cudaStreamWaitEvent(impl_->cs, impl_->ev_early_done, 0);
        impl_->early_inflight = false;
    }
    const int K_tap = (int) impl_->cfg.tap_layers.size() * impl_->cfg.hidden_size;
    try {
        PolyPdlScope pdl(impl_->pdl_on);
        for (int64_t off = 0; off < n; off += kContextChunk) {
            const int m = (int) std::min<int64_t>(kContextChunk, n - off);
            impl_->record_context_f32(taps_dev + (size_t) off * (size_t) K_tap, m, nullptr, pos0 + off,
                                      /*use_early=*/false, l4_only, impl_->cs);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dmtp_poly: context sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ms_ctx += ms_since(t0);
    return true;
}

bool DmtpDrafter::context_bf16(const uint16_t* taps_bf16_dev, int64_t n, int64_t pos0, std::string& err, bool l4_only) {
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    if (n <= 0) return true;
    OnDevice dev_guard(impl_->device);
    const auto t0 = Clock::now();
    if (impl_->early_inflight) {
        cudaStreamWaitEvent(impl_->cs, impl_->ev_early_done, 0);
        impl_->early_inflight = false;
    }
    const int K_tap = (int) impl_->cfg.tap_layers.size() * impl_->cfg.hidden_size;
    try {
        PolyPdlScope pdl(impl_->pdl_on);
        for (int64_t off = 0; off < n; off += kContextChunk) {
            const int m = (int) std::min<int64_t>(kContextChunk, n - off);
            const size_t elems = (size_t) m * (size_t) K_tap;
            bf16_to_f32_rows_kernel<<<(unsigned) ((elems + 255) / 256), 256, 0, impl_->cs>>>(
                taps_bf16_dev + (size_t) off * (size_t) K_tap, impl_->ctx_f32_stage, elems);
            check_kernel("bf16_to_f32_rows");
            impl_->record_context_f32(impl_->ctx_f32_stage, m, nullptr, pos0 + off,
                                      /*use_early=*/false, l4_only, impl_->cs);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dmtp_poly: context_bf16 sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ms_ctx += ms_since(t0);
    return true;
}

bool DmtpDrafter::commit_after(void* ev_after, const float* taps_dev, int n, int64_t pos0, std::string& err) {
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    if (n < 1 || n > kMaxWindowRows || taps_dev != impl_->tap_landing) return false;
    OnDevice dev_guard(impl_->device);
    if (impl_->early_inflight) {
        // Ensure previous early commit finished before overwriting mapped pos0
        cudaStreamSynchronize(impl_->early);
        impl_->early_inflight = false;
    }
    impl_->h_early_meta[0] = (int32_t) pos0;
    if (ev_after && cudaStreamWaitEvent(impl_->early, (cudaEvent_t) ev_after, 0) != cudaSuccess) {
        err = "dmtp_poly: early stream wait failed";
        return false;
    }
    if (impl_->graphs_on && impl_->early_graphs[n]) {
        if (cudaGraphLaunch(impl_->early_graphs[n], impl_->early) != cudaSuccess) {
            err = "dmtp_poly: early graph launch failed";
            return false;
        }
    } else {
        try {
            PolyPdlScope pdl(impl_->pdl_on);
            impl_->record_context_f32(taps_dev, n, nullptr, pos0, /*use_early=*/true, /*l4_only=*/false, impl_->early);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    if (cudaEventRecord(impl_->ev_early_done, impl_->early) != cudaSuccess) {
        err = "dmtp_poly: early event record failed";
        return false;
    }
    impl_->early_inflight = true;
    return true;
}

void DmtpDrafter::wait_early_commit(void* stream) {
    if (!impl_ || !impl_->early_inflight) return;
    cudaStreamWaitEvent((cudaStream_t) stream, impl_->ev_early_done, 0);
}

bool DmtpDrafter::early_commit_sync(std::string& err) {
    if (!impl_ || !impl_->early_inflight) return true;
    OnDevice dev_guard(impl_->device);
    if (cudaStreamSynchronize(impl_->early) != cudaSuccess) {
        err = "dmtp_poly: early_commit_sync failed";
        return false;
    }
    impl_->early_inflight = false;
    return true;
}

bool DmtpDrafter::draft_launch(int64_t pos, int32_t anchor, int32_t t1_host_tok, std::string& err, void* wait_ev) {
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    if (!impl_->head_bound || !impl_->t1_tok_src || !impl_->t1_prob_src || !impl_->h_mtp_src) {
        err = "dmtp_poly: head or MTP sources not bound";
        return false;
    }
    OnDevice dev_guard(impl_->device);
    impl_->launch_t0 = Clock::now();
    const int B = impl_->cfg.block_size, N = impl_->cfg.hidden_size;

    // Wait for any in-flight early context commit & MTP done event on GPU stream
    if (impl_->early_inflight) {
        cudaStreamWaitEvent(impl_->cs, impl_->ev_early_done, 0);
        impl_->early_inflight = false;
    }
    if (wait_ev) {
        cudaStreamWaitEvent(impl_->cs, (cudaEvent_t) wait_ev, 0);
    }

    // Stage metadata [pos0, anchor, MASK+1..MASK+6] + Leviathan draw metadata [8..12]
    impl_->h_meta[0] = (int32_t) pos;
    impl_->h_meta[1] = anchor;
    for (int j = 2; j < B; ++j) impl_->h_meta[j] = impl_->cfg.mask_token_id + j - 1;
    {
        auto& dctx = dflash2_draw_context();
        const float dt = dctx.temperature;
        int32_t dt_bits = 0;
        std::memcpy(&dt_bits, &dt, sizeof(dt_bits));
        impl_->h_meta[8] = dt_bits;
        impl_->h_meta[9] = (int32_t) (uint32_t) (dctx.seed & 0xffffffffull);
        impl_->h_meta[10] = (int32_t) (uint32_t) (dctx.seed >> 32);
        impl_->h_meta[11] = (int32_t) (uint32_t) (dctx.counter & 0xffffffffull);
        impl_->h_meta[12] = (int32_t) (uint32_t) (dctx.counter >> 32);
        impl_->last_draw_active = (dt > 0.0f);
        impl_->last_draw_pos = pos;
        impl_->last_draw_anchor = anchor;
        if (impl_->last_draw_active) dctx.valid = false;
    }

    // For host-mapped embeddings, stage [E(anchor), E(T1)] (2 rows = 16 KB -> ~2 us)
    if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
        impl_->host_embed_fn(anchor, impl_->h_emb_pair);
        impl_->host_embed_fn(t1_host_tok, impl_->h_emb_pair + N);
    }

    if (impl_->graphs_on) {
        if (!impl_->draft_graph && !impl_->capture_draft_graph(err)) return false;
        cudaEventRecord(impl_->ev_t0, impl_->cs);
        if (cudaGraphLaunch(impl_->draft_graph, impl_->cs) != cudaSuccess) {
            err = std::string("dmtp_poly: draft graph launch failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        cudaEventRecord(impl_->ev_t1, impl_->cs);
    } else {
        try {
            PolyPdlScope pdl(impl_->pdl_on);
            cudaEventRecord(impl_->ev_t0, impl_->cs);
            impl_->record_draft_round(impl_->cs);
            cudaEventRecord(impl_->ev_t1, impl_->cs);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    impl_->launched = true;
    return true;
}

bool DmtpDrafter::draft_finish(int32_t* ids_out, float* probs_out, int& n_out, std::string& err) {
    n_out = 0;
    if (!impl_ || !impl_->launched) {
        err = "dmtp_poly: draft_finish() without draft_launch()";
        return false;
    }
    impl_->launched = false;
    OnDevice dev_guard(impl_->device);
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dmtp_poly: draft sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    float gpu_ms = 0.0f;
    if (cudaEventElapsedTime(&gpu_ms, impl_->ev_t0, impl_->ev_t1) == cudaSuccess) ms_gpu += (double) gpu_ms;
    if (impl_->head_timing && impl_->ev_head_a && impl_->ev_head_b) {
        float hg = 0.0f;
        if (cudaEventElapsedTime(&hg, impl_->ev_head_a, impl_->ev_head_b) == cudaSuccess) ms_head += (double) hg;
    }
    ms_draft += ms_since(impl_->launch_t0);
    ++rounds;

    const int Dn = dflash_drafts();
    const int total = 1 + Dn;
    if (ids_out) std::memcpy(ids_out, impl_->h_out_ids, (size_t) total * sizeof(int32_t));
    if (probs_out) std::memcpy(probs_out, impl_->h_out_conf, (size_t) total * sizeof(float));
    if (impl_->last_draw_active) {
        auto& dctx = dflash2_draw_context();
        const int copy_d = std::min(Dn, kMaxDrafts - 1);
        const bool mtp_populated_slot0 =
            (dctx.n_drafts == 1 && dctx.pos == impl_->last_draw_pos && dctx.anchor == impl_->last_draw_anchor);
        if (!mtp_populated_slot0) {
            // Standalone DMTP call without MTP slot-0 q: emit exact one-hot delta(T1) for slot 0.
            std::memset(dctx.q_ids, 0, (size_t) kTopK * sizeof(int32_t));
            std::memset(dctx.q_p, 0, (size_t) kTopK * sizeof(float));
            dctx.q_ids[0] = impl_->h_out_ids[0];
            dctx.q_p[0] = 1.0f;
        }
        std::memcpy(dctx.q_ids + kTopK, impl_->h_out_q_ids, (size_t) copy_d * kTopK * sizeof(int32_t));
        std::memcpy(dctx.q_p + kTopK, impl_->h_out_q_p, (size_t) copy_d * kTopK * sizeof(float));
        dctx.pos = impl_->last_draw_pos;
        dctx.anchor = impl_->last_draw_anchor;
        dctx.n_drafts = 1 + copy_d;
        dctx.top_k = kTopK;
        dctx.valid = true;
        impl_->last_draw_active = false;
    }
    n_out = total;
    return true;
}

bool DmtpDrafter::draft(int64_t pos, int32_t anchor, int32_t t1_host_tok, int32_t* ids_out, float* probs_out,
                        int& n_out, std::string& err, void* wait_ev) {
    return draft_launch(pos, anchor, t1_host_tok, err, wait_ev) && draft_finish(ids_out, probs_out, n_out, err);
}

bool DmtpDrafter::draft_core(const float* emb_dev, const float* h_mtp_dev, int64_t pos,
                             float* hidden_out_dev, float* delta_out_dev, std::string& err) {
    if (!impl_ || !impl_->loaded) { err = "dmtp_poly: not loaded"; return false; }
    OnDevice dev_guard(impl_->device);
    const auto t0 = Clock::now();
    if (impl_->early_inflight) {
        cudaStreamWaitEvent(impl_->cs, impl_->ev_early_done, 0);
        impl_->early_inflight = false;
    }
    impl_->h_meta[0] = (int32_t) pos;
    try {
        PolyPdlScope pdl(impl_->pdl_on);
        copy_i32_kernel<<<1, 32, 0, impl_->cs>>>(impl_->d_meta, impl_->m_meta, 4);
        check_kernel("copy_meta_core");
        impl_->record_block_core(emb_dev, h_mtp_dev, impl_->d_meta, pos, /*run_head=*/false, impl_->cs);
        const int Dn = dflash_drafts(), N = impl_->cfg.hidden_size;
        if (hidden_out_dev) {
            cudaMemcpyAsync(hidden_out_dev, impl_->hidden, (size_t) Dn * (size_t) N * sizeof(float),
                            cudaMemcpyDeviceToDevice, impl_->cs);
        }
        if (delta_out_dev) {
            cudaMemcpyAsync(delta_out_dev, impl_->delta, (size_t) N * sizeof(float),
                            cudaMemcpyDeviceToDevice, impl_->cs);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dmtp_poly: draft_core sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

void DmtpDrafter::set_graphs_enabled(bool on) {
    if (!impl_) return;
    if (impl_->graphs_on != on) {
        OnDevice dev_guard(impl_->device);
        impl_->drop_graphs();
        impl_->graphs_on = on;
    }
}

void DmtpDrafter::set_tree_mode(bool on, float temp, float depth_decay, int max_width) {
    if (!impl_) return;
    max_width = std::max(1, std::min(max_width, 16));
    const bool changed = (impl_->tree_on != on) || (impl_->tree_temp != temp) ||
                         (impl_->tree_decay != depth_decay) || (impl_->tree_width != max_width);
    if (!changed) return;
    if (impl_->device >= 0) {
        OnDevice dev_guard(impl_->device);
        if (impl_->cs) cudaStreamSynchronize(impl_->cs);
        impl_->drop_graphs();
    }
    impl_->tree_on = on;
    impl_->tree_temp = temp;
    impl_->tree_decay = depth_decay;
    impl_->tree_width = max_width;
}

bool DmtpDrafter::tree_mode() const { return impl_ && impl_->tree_on && impl_->h_tree != nullptr; }

const PolyTreeSpec* DmtpDrafter::last_tree() const {
    return (impl_ && impl_->tree_on && impl_->h_tree) ? impl_->h_tree : nullptr;
}

bool DmtpDrafter::loaded() const { return impl_ && impl_->loaded; }
bool DmtpDrafter::bound() const { return impl_ && impl_->loaded && impl_->head_bound; }
bool DmtpDrafter::uses_host_embed() const { return impl_ && impl_->embed_kind == Impl::EmbedKind::kHostFn; }
const DmtpDrafter::Config& DmtpDrafter::config() const {
    static const Config empty{};
    return impl_ ? impl_->cfg : empty;
}
DmtpWeightFormat DmtpDrafter::weight_format() const {
    return impl_ ? impl_->wf_big : DmtpWeightFormat::kBF16;
}
const char* DmtpDrafter::weight_format_name() const {
    if (!impl_) return "none";
    if (impl_->wf_big == DmtpWeightFormat::kNVFP4) return "nvfp4+q8";
    if (impl_->wf_big == DmtpWeightFormat::kQ8) return "q8";
    return "bf16";
}
int DmtpDrafter::full_ring_window() const { return impl_ ? impl_->full_window : 0; }
int DmtpDrafter::full_ring_cap() const { return impl_ ? impl_->full_cap : 0; }
bool DmtpDrafter::l4_is_q8() const { return impl_ && impl_->l4_q8; }
bool DmtpDrafter::head_screen() const { return impl_ && impl_->screen_table != nullptr; }
int DmtpDrafter::device() const { return impl_ ? impl_->device : 0; }
uint64_t DmtpDrafter::vram_bytes() const { return impl_ ? impl_->vram_bytes : 0; }
float* DmtpDrafter::landing() const { return impl_ ? impl_->tap_landing : nullptr; }
void* DmtpDrafter::stream() const { return impl_ ? (void*) impl_->cs : nullptr; }

void DmtpDrafter::tap_copy_rows(const float* src, int64_t src_stride, float* out, int64_t out_stride,
                                int n_embd, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    tap_copy_rows_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(
        src, src_stride, out, out_stride, n_embd);
}

void DmtpDrafter::f32_to_bf16(const float* src, uint16_t* dst, size_t n, void* stream) {
    if (n == 0) return;
    f32_to_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(src, dst, n);
}

void DmtpDrafter::gather_embed_rows(const void* tok_embd_dev, uint32_t tok_type, int64_t n_vocab,
                                    const int32_t* tokens_dev, int rows, int n_embd, float* out, void* stream) {
    if (!tok_embd_dev || !tokens_dev || !out || rows <= 0 || n_embd <= 0) return;
    embed_gather_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(tok_embd_dev), tok_type, n_vocab, tokens_dev, n_embd, out);
}

}  // namespace strata::poly
