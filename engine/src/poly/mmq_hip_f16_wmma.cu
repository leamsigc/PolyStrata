// src/poly/mmq_hip_f16_wmma.cu - Poly-owned AMD RDNA3 / RDNA3.5 (gfx11) Wave32 F16 WMMA prefill kernels.
//
// On AMD gfx11 (Radeon 8060S / Strix Halo gfx1151, RX 7900), F16 WMMA and INT8 WMMA share the exact same
// peak throughput (~55-57 TFLOPS), so INT8's per-32-K INT32->F32 rescaling & asymmetric min-offset epilogue
// adds pure overhead. Dequantizing Q8_0 / Q4_K / Q5_K / Q6_K straight to F16 in registers via v_perm_b32
// into 1024.0h (0x6400) + RDNA3.5 half-decode/v_permlanex16 lets WMMA accumulate F32 continuously across K:
//   1. Dense Q8_0 / F16 / BF16 GEMM (256x128, register weights, grouped rasterization, coalesced LDS epilogue).
//   2. Fused GR Up + Sigmoid Gate + 4-Stream Mean (Q8_0, K=256, optional dual F32+F16 output).
//   3. Paired Routed MoE Gate+Up+SwiGLU -> F16 (Q4_K / Q5_K / Q8_0, 64 pairs x 128 tokens, 1 launch).
//   4. Routed MoE Down -> F16/F32 (Q5_K / Q6_K / Q4_K / Q8_0, 128 rows x 128 tokens, 1 launch) + F16 moe_sum.
// Opt-out via STRATA_POLY_HIP_F16_WMMA=0.
#include "mmq_hip_wmma.hpp"

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)

#include "strata/kernels/gfx_arch.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

#if defined(STRATA_WMMA_GFX11)
#define F16W_GFX11 1
#else
#define F16W_GFX11 0
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define F16W_DEV_GFX11 1
#else
#define F16W_DEV_GFX11 0
#endif

std::atomic<int> g_hip_f16_wmma_override{-1};

#if F16W_GFX11
int hip_f16_wmma_arch() {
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
        cached = strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName) ? 1 : 3;
        arch[dev].store(cached, std::memory_order_relaxed);
    }
    return cached;
}
#endif

constexpr float kHalfMax = 65504.0f;

// ---- Fast FP32 -> FP16 row conversion (optional index gather) ----

__global__ void __launch_bounds__(256)
f32_to_f16_vec4_kernel(const float* __restrict__ src, __half* __restrict__ dst,
                       const int32_t* __restrict__ ids, int rows, int K, int64_t ld, int dst_stride) {
    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows) return;
    const int64_t sr = ids ? static_cast<int64_t>(ids[r]) : static_cast<int64_t>(r);
    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(src + sr * ld);
    uint2* __restrict__ out4 = reinterpret_cast<uint2*>(dst + static_cast<size_t>(r) * static_cast<size_t>(dst_stride));
    const int k4 = K >> 2;
    for (int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
         i < k4; i += static_cast<int>(gridDim.x) * 256) {
        const float4 v = in4[i];
        const __half2 h0 = __floats2half2_rn(fminf(fmaxf(v.x, -kHalfMax), kHalfMax),
                                             fminf(fmaxf(v.y, -kHalfMax), kHalfMax));
        const __half2 h1 = __floats2half2_rn(fminf(fmaxf(v.z, -kHalfMax), kHalfMax),
                                             fminf(fmaxf(v.w, -kHalfMax), kHalfMax));
        out4[i] = make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
    }
}

__global__ void __launch_bounds__(256)
f32_to_f16_scalar_kernel(const float* __restrict__ src, __half* __restrict__ dst,
                         const int32_t* __restrict__ ids, int rows, int K, int64_t ld, int dst_stride) {
    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows) return;
    const int64_t sr = ids ? static_cast<int64_t>(ids[r]) : static_cast<int64_t>(r);
    const float* __restrict__ in = src + sr * ld;
    __half* __restrict__ out = dst + static_cast<size_t>(r) * static_cast<size_t>(dst_stride);
    for (int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
         i < K; i += static_cast<int>(gridDim.x) * 256) {
        out[i] = __float2half(fminf(fmaxf(in[i], -kHalfMax), kHalfMax));
    }
}

__global__ void __launch_bounds__(256)
swiglu_clamp_f16_vec4_kernel(const float4* __restrict__ gate, const float4* __restrict__ up,
                             uint2* __restrict__ out_f16, size_t n4, float limit) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (i >= n4) return;
    const float4 g = gate[i];
    const float4 u = up[i];
    auto fn = [&](float gv, float uv) -> float {
        float v = (gv / (1.0f + __expf(-gv))) * uv;
        if (limit > 0.0f) v = fminf(fmaxf(v, -limit), limit);
        return fminf(fmaxf(v, -kHalfMax), kHalfMax);
    };
    const __half2 h0 = __floats2half2_rn(fn(g.x, u.x), fn(g.y, u.y));
    const __half2 h1 = __floats2half2_rn(fn(g.z, u.z), fn(g.w, u.w));
    out_f16[i] = make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
}

__global__ void __launch_bounds__(256)
swiglu_clamp_f16_scalar_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                               __half* __restrict__ out_f16, size_t n, float limit) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (i >= n) return;
    const float g = gate[i];
    float v = (g / (1.0f + __expf(-g))) * up[i];
    if (limit > 0.0f) v = fminf(fmaxf(v, -limit), limit);
    out_f16[i] = __float2half(fminf(fmaxf(v, -kHalfMax), kHalfMax));
}

// ---- Vectorized FP16 MoE weighted sum ----

__global__ void __launch_bounds__(256)
moe_sum_f16_vec4_kernel(const uint2* __restrict__ dx_f16, const float* __restrict__ weights,
                        float4* __restrict__ out, int n_embd4, int n_used, int n_tok,
                        const float* __restrict__ sh_gate) {
    const int t = static_cast<int>(blockIdx.y);
    const int c4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (t >= n_tok || c4 >= n_embd4) return;
    const size_t base = static_cast<size_t>(t) * static_cast<size_t>(n_used) * static_cast<size_t>(n_embd4) +
                        static_cast<size_t>(c4);
    const float* w = weights + static_cast<size_t>(t) * static_cast<size_t>(n_used);
    const float sg_s = sh_gate ? (1.0f / (1.0f + __expf(-sh_gate[t]))) : 1.0f;
    if (n_used == 8) {
        uint2 v[8];
        float wt[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            wt[k] = w[k];
            v[k] = dx_f16[base + static_cast<size_t>(k) * static_cast<size_t>(n_embd4)];
        }
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float2 f0 = __half22float2(__builtin_bit_cast(__half2, v[k].x));
            const float2 f1 = __half22float2(__builtin_bit_cast(__half2, v[k].y));
            a0 = fmaf(wt[k], f0.x, a0);
            a1 = fmaf(wt[k], f0.y, a1);
            a2 = fmaf(wt[k], f1.x, a2);
            a3 = fmaf(wt[k], f1.y, a3);
        }
        const size_t out_idx = static_cast<size_t>(t) * static_cast<size_t>(n_embd4) + static_cast<size_t>(c4);
        const float4 cur = out[out_idx];
        out[out_idx] = make_float4(fmaf(cur.x, sg_s, a0), fmaf(cur.y, sg_s, a1),
                                   fmaf(cur.z, sg_s, a2), fmaf(cur.w, sg_s, a3));
        return;
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        const float wt = w[k];
        const uint2 vk = dx_f16[base + static_cast<size_t>(k) * static_cast<size_t>(n_embd4)];
        const float2 f0 = __half22float2(__builtin_bit_cast(__half2, vk.x));
        const float2 f1 = __half22float2(__builtin_bit_cast(__half2, vk.y));
        a0 = fmaf(wt, f0.x, a0);
        a1 = fmaf(wt, f0.y, a1);
        a2 = fmaf(wt, f1.x, a2);
        a3 = fmaf(wt, f1.y, a3);
    }
    const size_t out_idx = static_cast<size_t>(t) * static_cast<size_t>(n_embd4) + static_cast<size_t>(c4);
    const float4 cur = out[out_idx];
    out[out_idx] = make_float4(fmaf(cur.x, sg_s, a0), fmaf(cur.y, sg_s, a1),
                               fmaf(cur.z, sg_s, a2), fmaf(cur.w, sg_s, a3));
}

__global__ void __launch_bounds__(256)
moe_sum_f16_scalar_kernel(const __half* __restrict__ dx_f16, const float* __restrict__ weights,
                          float* __restrict__ out, int n_embd, int n_used, int n_tok,
                          const float* __restrict__ sh_gate) {
    const int t = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (t >= n_tok || c >= n_embd) return;
    const size_t base = static_cast<size_t>(t) * static_cast<size_t>(n_used) * static_cast<size_t>(n_embd) +
                        static_cast<size_t>(c);
    const float* w = weights + static_cast<size_t>(t) * static_cast<size_t>(n_used);
    const float sg_s = sh_gate ? (1.0f / (1.0f + __expf(-sh_gate[t]))) : 1.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        acc = fmaf(w[k], __half2float(dx_f16[base + static_cast<size_t>(k) * static_cast<size_t>(n_embd)]), acc);
    }
    const size_t out_idx = static_cast<size_t>(t) * static_cast<size_t>(n_embd) + static_cast<size_t>(c);
    out[out_idx] = fmaf(out[out_idx], sg_s, acc);
}

#if F16W_GFX11

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f  = __attribute__((__vector_size__(8 * sizeof(float)))) float;
using v8u  = __attribute__((__vector_size__(8 * sizeof(uint32_t)))) uint32_t;

#if F16W_DEV_GFX11
using GPtr = const __attribute__((address_space(1))) uint8_t*;
using GPtr16 = const __attribute__((address_space(1))) uint16_t*;
typedef uint4 u128a2 __attribute__((aligned(2)));
using GPtr128a2 = const __attribute__((address_space(1))) u128a2*;
using GPtr128 = const __attribute__((address_space(1))) uint4*;
__device__ __forceinline__ uint4 ld_g128a2(GPtr p) { return *reinterpret_cast<GPtr128a2>(p); }
#else
using GPtr = const uint8_t*;
using GPtr16 = const uint16_t*;
using GPtr128 = const uint4*;
__device__ __forceinline__ uint4 ld_g128a2(GPtr p) {
    uint4 v;
    __builtin_memcpy(&v, p, 16);
    return v;
}
#endif

__device__ __forceinline__ v8f wmma_f16(v16h a, v16h b, v8f c) {
#if F16W_DEV_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

using v16bf = __attribute__((__vector_size__(16 * sizeof(short)))) short;

__device__ __forceinline__ v8f wmma_bf16(v16bf a, v16bf b, v8f c) {
#if F16W_DEV_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ __attribute__((convergent)) void sync_lds() {
#if F16W_DEV_GFX11
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ uint32_t swap_halves(uint32_t v) {
#if F16W_DEV_GFX11
    uint32_t old;
    asm("" : "=v"(old));
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlanex16(static_cast<int>(old), static_cast<int>(v),
                                     0x76543210, 0xfedcba98, false, false));
#else
    __builtin_trap();
    return v;
#endif
}

#if F16W_DEV_GFX11
constexpr uint32_t kHalfMagic = 0x64646464u;
#endif

__device__ __forceinline__ void codes_to_halves(uint32_t codes, __half2 magic, __half2 scale2, __half2 bias2,
                                                __half2& lo, __half2& hi) {
#if F16W_DEV_GFX11
    const uint32_t p0 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004u);
    const uint32_t p1 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206u);
    lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
    hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
#else
    (void) codes; (void) magic; (void) scale2; (void) bias2;
    __builtin_trap();
    lo = __floats2half2_rn(0.0f, 0.0f);
    hi = __floats2half2_rn(0.0f, 0.0f);
#endif
}

__device__ __forceinline__ uint32_t gather_bit(uint32_t w, int s) {
    return (((w >> s) & 0x01010101u) * 0x01020408u) >> 24u;
}

__device__ __forceinline__ uint32_t spread_high_bits(uint32_t bits) {
    return (__umul24(bits, 0x00204081u) & 0x01010101u) << 4u;
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ void q6k_codes_half(GPtr sb, int b, int part, uint32_t (&codes)[4]) {
    const int n = b >> 2;
    const int q = b & 3;
    const uint4 qlv = ld_g128a2(sb + 64 * n + 32 * (q & 1) + 16 * part);
    const uint4 qhv = ld_g128a2(sb + 128 + 32 * n + 16 * part);
    const uint32_t ql[4] = {qlv.x, qlv.y, qlv.z, qlv.w};
    const uint32_t qh[4] = {qhv.x, qhv.y, qhv.z, qhv.w};
    const uint32_t lo_shift = 4u * static_cast<uint32_t>(q >> 1);
    const uint32_t hi_shift = 2u * static_cast<uint32_t>(q);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        codes[i] = ((ql[i] >> lo_shift) & 0x0F0F0F0Fu) |
                   (((qh[i] >> hi_shift) & 0x03030303u) << 4u);
    }
}

__device__ __forceinline__ float q6k_scale_at(GPtr sb, int g) {
    const auto sc = static_cast<int8_t>(sb[192 + g]);
    const uint16_t d = *reinterpret_cast<GPtr16>(sb + 208);
    return __half2float(__ushort_as_half(d)) * static_cast<float>(sc);
}

constexpr size_t kQ8_0BlockBytes = 34;
constexpr size_t kQ4KBlockBytes  = 144;
constexpr size_t kQ5KBlockBytes  = 176;
constexpr size_t kQ6KBlockBytes  = 210;

__device__ __forceinline__ int swz4(int row, int c) { return c ^ ((row >> 1) & 3); }
__device__ __forceinline__ int swz8(int row, int c) { return c ^ (row & 7); }

// Weight-byte-aware grouped rasterization to keep weights & activations hot in the 32 MiB MALL.
struct RasterTile {
    unsigned tok_tile;
    unsigned row_tile;
};

__device__ __forceinline__ unsigned raster_group_tokens(int batch, int m, int k, unsigned block_bytes) {
    const size_t wbytes = static_cast<size_t>(m) * static_cast<size_t>(k / 32) * static_cast<size_t>(block_bytes);
    if (wbytes <= (size_t(8) << 20)) return 256u;
    if (block_bytes == 64u && wbytes > (size_t(24) << 20)) return 4096u;
    return batch >= 4096 ? 1024u : 4096u;
}

template <int BN, int kRowGroup>
__device__ __forceinline__ RasterTile grouped_raster_tile(unsigned group_tokens) {
    const unsigned group_tiles = max(1u, group_tokens / static_cast<unsigned>(BN));
    const unsigned per_group = group_tiles * gridDim.y;
    const unsigned linear = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned group = linear / per_group;
    const unsigned first = group * group_tiles;
    const unsigned width = min(group_tiles, gridDim.x - first);
    const unsigned rem = linear - group * per_group;
    if constexpr (kRowGroup <= 1) {
        return {first + (rem % width), rem / width};
    } else {
        const unsigned rg = static_cast<unsigned>(kRowGroup);
        const unsigned strip_blocks = rg * width;
        const unsigned strip = rem / strip_blocks;
        const unsigned r0 = strip * rg;
        const unsigned r_cnt = min(rg, gridDim.y - r0);
        const unsigned in_strip = rem - strip * strip_blocks;
        return {first + (in_strip / r_cnt), r0 + (in_strip % r_cnt)};
    }
}

// =================================================================================================
// Kernel 1: Dense Q8_0 F16 WMMA GEMM (2D blocked, LDS-staged A & B, 0-byte scratch spill)
// Parameterized on <BM, BN, BK, WM, WN, kRowGroup>.
//   - Wide shapes (n_out >= 1024, rows >= 96): <256, 128, 1, 4, 2, ...> (24 KiB LDS) or <128, 128, 2, 2, 4, ...> (32 KiB)
//   - Narrow shapes (n_out <= 512, rows >= 96): <64, 128, 2, 2, 4, 1> (24 KiB LDS)
//   - Small batches (rows < 96): <128, 64, 2, 4, 2, 1> (24 KiB LDS)
// =================================================================================================
// W_KIND: 0 = Q8_0 (34 B / 32), 1 = F32 (128 B / 32), 2 = BF16 (64 B / 32)
template <int BM, int BN, int BK, int WM, int WN, int kRowGroup, int kMinBlocks = 1, int W_KIND = 0>
__launch_bounds__(256, kMinBlocks) __global__
void hip_f16_wmma_dense_q8_kernel(const uint8_t* __restrict__ w_bytes,
                                  const __half* __restrict__ x_f16,
                                  float* __restrict__ y,
                                  int m_i, int k_i, int batch, int ldy, int x_stride_h) {
    static_assert(WM * WN == 8, "256 threads = 8 waves");
    static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
    constexpr int kRowTiles = BM / 16;
    constexpr int kTokTiles = BN / 16;
    constexpr int kWaveRowTiles = kRowTiles / WM;
    constexpr int kWaveTokTiles = kTokTiles / WN;
    static_assert(kWaveRowTiles % 2 == 0, "epilogue pairs row tiles");

    constexpr int kAUnits = BM * BK;
    constexpr int kBUnits = BN * BK;
    constexpr int kAPer = (kAUnits + 255) / 256;
    constexpr int kBPer = (kBUnits + 255) / 256;

    constexpr int kOutStride = 36;  // 32 floats + 4 pad -> float4 aligned, bank-conflict free
    constexpr size_t kStageBytes = static_cast<size_t>(BK * (BM + BN) * 4) * sizeof(uint4);
    constexpr size_t kEpiBytes = static_cast<size_t>(8 * 16 * kOutStride) * sizeof(float);  // 18,432 B
    constexpr size_t kLdsBytes = kStageBytes > kEpiBytes ? kStageBytes : kEpiBytes;
    __shared__ __attribute__((aligned(16))) uint8_t lds[kLdsBytes];
    auto* s_a = reinterpret_cast<uint4(*)[BM][4]>(lds);
    auto* s_b = reinterpret_cast<uint4(*)[BN][4]>(lds + static_cast<size_t>(BK * BM * 4) * sizeof(uint4));

    constexpr unsigned kRastBlk = (W_KIND == 1) ? 128u : (W_KIND == 2) ? 64u : 34u;
    const unsigned gtok = raster_group_tokens(batch, m_i, k_i, kRastBlk);
    const RasterTile rt = grouped_raster_tile<BN, kRowGroup>(gtok);
    const int r_block = static_cast<int>(rt.row_tile) * BM;
    const int t_block = static_cast<int>(rt.tok_tile) * BN;
    if (t_block >= batch || r_block >= m_i) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id = lane_id >> 4;
    const int wave_row = wave_id / WN;
    const int wave_tok = wave_id % WN;

    const int num_kb = k_i >> 5;
    constexpr size_t kBlkBytes = (W_KIND == 1) ? size_t(128) : (W_KIND == 2) ? size_t(64) : kQ8_0BlockBytes;
    const size_t row_bytes = static_cast<size_t>(num_kb) * kBlkBytes;

    GPtr a_ptr[kAPer];
    bool a_live[kAPer];
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
        const int idx = p * 256 + tid;
        const int r = r_block + idx / BK;
        a_live[p] = (idx < kAUnits) && (r < m_i);
        a_ptr[p] = (GPtr)(w_bytes + static_cast<size_t>(a_live[p] ? r : m_i - 1) * row_bytes);
    }
    const __half* b_ptr[kBPer];
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
        const int idx = p * 256 + tid;
        const int t = t_block + idx / BK;
        b_ptr[p] = (idx < kBUnits && t < batch)
                       ? (x_f16 + static_cast<size_t>(t) * static_cast<size_t>(x_stride_h))
                       : nullptr;
    }

    uint16_t a_d[W_KIND == 0 ? kAPer : 1];
    uint4 a_c0[W_KIND == 0 ? kAPer : 1], a_c1[W_KIND == 0 ? kAPer : 1];
    uint4 a_f16[W_KIND != 0 ? kAPer : 1][W_KIND != 0 ? 4 : 1];
    uint4 b_data[kBPer][4];

    auto fetch_stage = [&](int kb0) {
#pragma unroll
        for (int p = 0; p < kAPer; ++p) {
            const int kb = kb0 + ((p * 256 + tid) % BK);
            const bool live = a_live[p] && (kb < num_kb);
            if constexpr (W_KIND == 0) {
                GPtr blk = a_ptr[p] + static_cast<size_t>(live ? kb : (num_kb - 1)) * kQ8_0BlockBytes;
                a_d[p] = live ? *reinterpret_cast<GPtr16>(blk) : 0u;
                a_c0[p] = ld_g128a2(blk + 2);
                a_c1[p] = ld_g128a2(blk + 18);
            } else if constexpr (W_KIND == 1) {
                if (live) {
                    const float4* src = reinterpret_cast<const float4*>(
                        w_bytes + static_cast<size_t>(r_block + (p * 256 + tid) / BK) * row_bytes +
                        static_cast<size_t>(kb) * 128u);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float4 f0 = __ldg(src + 2 * c + 0);
                        const float4 f1 = __ldg(src + 2 * c + 1);
                        __half2 h[4] = {
                            __float22half2_rn(make_float2(f0.x, f0.y)),
                            __float22half2_rn(make_float2(f0.z, f0.w)),
                            __float22half2_rn(make_float2(f1.x, f1.y)),
                            __float22half2_rn(make_float2(f1.z, f1.w)),
                        };
                        __builtin_memcpy(&a_f16[p][c], h, 16);
                    }
                } else {
#pragma unroll
                    for (int c = 0; c < 4; ++c) a_f16[p][c] = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                if (live) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        w_bytes + static_cast<size_t>(r_block + (p * 256 + tid) / BK) * row_bytes +
                        static_cast<size_t>(kb) * 64u);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const uint4 bf = __ldg(src + c);
                        const uint32_t ws[4] = {bf.x, bf.y, bf.z, bf.w};
                        __half2 h[4];
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float f0 = __uint_as_float(ws[q] << 16);
                            const float f1 = __uint_as_float(ws[q] & 0xFFFF0000u);
                            h[q] = __float22half2_rn(make_float2(f0, f1));
                        }
                        __builtin_memcpy(&a_f16[p][c], h, 16);
                    }
                } else {
#pragma unroll
                    for (int c = 0; c < 4; ++c) a_f16[p][c] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
#pragma unroll
        for (int p = 0; p < kBPer; ++p) {
            const int kb = kb0 + ((p * 256 + tid) % BK);
            if (b_ptr[p] != nullptr && kb < num_kb) {
                const uint4* src = reinterpret_cast<const uint4*>(b_ptr[p] + kb * 32);
#pragma unroll
                for (int c = 0; c < 4; ++c) b_data[p][c] = src[c];
            } else {
#pragma unroll
                for (int c = 0; c < 4; ++c) b_data[p][c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    const __half2 magic = __floats2half2_rn(-1152.0f, -1152.0f);
    const __half2 zero2 = __floats2half2_rn(0.0f, 0.0f);

    auto commit_stage = [&]() {
#pragma unroll
        for (int p = 0; p < kAPer; ++p) {
            const int idx = p * 256 + tid;
            if (idx >= kAUnits) break;
            const int row = idx / BK;
            const int kk = idx % BK;
            if constexpr (W_KIND == 0) {
                const uint32_t ws[8] = {
                    a_c0[p].x, a_c0[p].y, a_c0[p].z, a_c0[p].w,
                    a_c1[p].x, a_c1[p].y, a_c1[p].z, a_c1[p].w
                };
                const __half2 scale2 = __half2half2(__builtin_bit_cast(__half, a_d[p]));
                __half2 h[16];
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    codes_to_halves(ws[i] ^ 0x80808080u, magic, scale2, zero2, h[2 * i], h[2 * i + 1]);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint4 v;
                    __builtin_memcpy(&v, &h[4 * c], 16);
                    s_a[kk][row][swz4(row, c)] = v;
                }
            } else {
#pragma unroll
                for (int c = 0; c < 4; ++c) s_a[kk][row][swz4(row, c)] = a_f16[p][c];
            }
        }
#pragma unroll
        for (int p = 0; p < kBPer; ++p) {
            const int idx = p * 256 + tid;
            if (idx >= kBUnits) break;
            const int t = idx / BK;
            const int kk = idx % BK;
#pragma unroll
            for (int c = 0; c < 4; ++c) s_b[kk][t][swz4(t, c)] = b_data[p][c];
        }
    };

    v8f acc[kWaveRowTiles][kWaveTokTiles];
#pragma unroll
    for (int i = 0; i < kWaveRowTiles; ++i)
#pragma unroll
        for (int j = 0; j < kWaveTokTiles; ++j)
            acc[i][j] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetch_stage(0);
    for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
        commit_stage();
        sync_lds();
        if (kb0 + BK < num_kb) fetch_stage(kb0 + BK);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
#if F16W_DEV_GFX11
                __builtin_amdgcn_sched_barrier(0);
#endif
                v16h a_f[kWaveRowTiles];
#pragma unroll
                for (int i = 0; i < kWaveRowTiles; ++i) {
                    const int row = (wave_row * kWaveRowTiles + i) * 16 + sub_lane;
                    uint4 cv[2];
                    cv[0] = s_a[kk][row][swz4(row, kh * 2 + 0)];
                    cv[1] = s_a[kk][row][swz4(row, kh * 2 + 1)];
                    __builtin_memcpy(&a_f[i], &cv[0], 32);
                }
#pragma unroll
                for (int j = 0; j < kWaveTokTiles; ++j) {
                    const int tr = (wave_tok * kWaveTokTiles + j) * 16 + sub_lane;
                    uint4 bv[2];
                    bv[0] = s_b[kk][tr][swz4(tr, kh * 2 + 0)];
                    bv[1] = s_b[kk][tr][swz4(tr, kh * 2 + 1)];
                    v16h b_f;
                    __builtin_memcpy(&b_f, &bv[0], 32);
#pragma unroll
                    for (int i = 0; i < kWaveRowTiles; ++i) {
                        acc[i][j] = wmma_f16(a_f[i], b_f, acc[i][j]);
                    }
                }
            }
        }
        sync_lds();
    }

    // Per-wave LDS transpose epilogue (no block barrier needed between tiles — wave_barrier only!):
    // Each wave transposes 16 tokens x 32 output rows -> 2 lanes/token store 128-byte coalesced lines!
    float* tile_scratch = reinterpret_cast<float*>(lds) + wave_id * 16 * kOutStride;
#pragma unroll
    for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
        for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                tile_scratch[sub_lane * kOutStride + 2 * l + half_id] = acc[i][j][l];
                tile_scratch[sub_lane * kOutStride + 16 + 2 * l + half_id] = acc[i + 1][j][l];
            }
#if F16W_DEV_GFX11
            __builtin_amdgcn_wave_barrier();
#endif
            const int r0 = r_block + (wave_row * kWaveRowTiles + i) * 16;
            const int t0 = t_block + (wave_tok * kWaveTokTiles + j) * 16;
            const int tok_l = lane_id >> 1;
            const int row_l = (lane_id & 1) * 16;
            const int tok = t0 + tok_l;
            if (tok < batch) {
                if (r0 + 32 <= m_i && ((ldy & 3) == 0)) {
                    const float4* src = reinterpret_cast<const float4*>(tile_scratch + tok_l * kOutStride + row_l);
                    float4* dst = reinterpret_cast<float4*>(
                        y + static_cast<size_t>(tok) * static_cast<size_t>(ldy) + r0 + row_l);
#pragma unroll
                    for (int q = 0; q < 4; ++q) dst[q] = src[q];
                } else {
#pragma unroll
                    for (int q = 0; q < 16; ++q) {
                        const int gr = r0 + row_l + q;
                        if (gr < m_i)
                            y[static_cast<size_t>(tok) * static_cast<size_t>(ldy) + gr] =
                                tile_scratch[tok_l * kOutStride + row_l + q];
                    }
                }
            }
#if F16W_DEV_GFX11
            __builtin_amdgcn_wave_barrier();
#endif
        }
    }
}

// =================================================================================================
// Kernel 1A-RegW: Register-Resident Weight Dense Q8_0 F16 WMMA GEMM (<256, 128, 2, 8, 1, kRowGroup>)
//  - BM=256 (1 weight row/thread, ZERO s_a LDS!), BN=128 (8 tok tiles/wave), BK=2 (64 K/stage)
//  - 8-lane coalesced 128B full-GL0-line B loads + swz8 bank-conflict-free LDS (16,384 B exact -> 4 CTAs/WGP!)
//  - Ping-pong 2-slot weight fetch (no nxt_q buffer) + deferred per-kh Q8_0 decode -> <=192 VGPR, 0 spills!
//  - Supports first_row_tile offset for GDN Z-projection side-stream split.
// =================================================================================================
template <int kRowGroup, int kMinBlocks = 2>
__launch_bounds__(256, kMinBlocks) __global__
void hip_f16_wmma_dense_q8_regw_kernel(const uint8_t* __restrict__ w_bytes,
                                       const __half* __restrict__ x_f16,
                                       float* __restrict__ y,
                                       int m_i, int k_i, int batch, int ldy, int x_stride_h,
                                       int first_row_tile = 0) {
    constexpr int BM = 256;
    constexpr int BN = 128;
    constexpr int BK = 2;
    constexpr int kWR = 2;          // 32 rows/wave
    constexpr int kWT = 8;          // 128 tokens/wave
    constexpr size_t kLdsBytes = static_cast<size_t>(BN * 8) * sizeof(uint4);  // 16,384 B exact (also 8*16*32*4 epi!)
    __shared__ __attribute__((aligned(16))) uint8_t lds[kLdsBytes];
    auto* s_b = reinterpret_cast<uint4(*)[8]>(lds);

    const unsigned gtok = raster_group_tokens(batch, m_i, k_i, 34u);
    const RasterTile rt = grouped_raster_tile<BN, kRowGroup>(gtok);
    const int r_block = (first_row_tile + static_cast<int>(rt.row_tile)) * BM;
    const int t_block = static_cast<int>(rt.tok_tile) * BN;
    if (t_block >= batch || r_block >= m_i) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id = lane_id >> 4;
    const int num_kb = k_i >> 5;
    const size_t row_bytes = static_cast<size_t>(num_kb) * kQ8_0BlockBytes;

    const int my_row = r_block + tid;
    const bool row_live = (my_row < m_i);
    GPtr w_row = (GPtr)(w_bytes + static_cast<size_t>(row_live ? my_row : m_i - 1) * row_bytes);

    // 8 consecutive threads load 128 contiguous bytes (BK=2 K-blocks = 1 full GL0 line) of 1 token -> 4 tokens/wave!
    // Store single base pointer + remaining count (saves 6 VGPR vs b_ptr[4]!).
    const int b_tok0 = tid >> 3;  // 0..31
    const int b_c8 = tid & 7;     // 0..7
    const int b_t0 = t_block + b_tok0;
    const __half* b_base = x_f16 + static_cast<size_t>(b_t0 < batch ? b_t0 : 0) * static_cast<size_t>(x_stride_h) + b_c8 * 8;
    const size_t b_step32 = static_cast<size_t>(32) * static_cast<size_t>(x_stride_h);

    using v4u = unsigned int __attribute__((ext_vector_type(4)));
    uint16_t wd[2];
    uint4 wq[2][2];
    v4u b_reg[4];

    auto fetch_w = [&](int kb, int slot) {
        GPtr blk = w_row + static_cast<size_t>(kb) * kQ8_0BlockBytes;
        wd[slot] = row_live ? *reinterpret_cast<GPtr16>(blk) : 0u;
        wq[slot][0] = ld_g128a2(blk + 2);
        wq[slot][1] = ld_g128a2(blk + 18);
    };
    auto fetch_b = [&](int kb0) {
        const size_t koff = static_cast<size_t>(kb0) * 32u;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const bool live = (b_t0 + p * 32 < batch);
            b_reg[p] = live ? __builtin_bit_cast(v4u, *reinterpret_cast<const uint4*>(b_base + static_cast<size_t>(p) * b_step32 + koff))
                            : v4u{0u, 0u, 0u, 0u};
        }
    };

    const __half2 magic = __floats2half2_rn(-1152.0f, -1152.0f);
    const __half2 zero2 = __floats2half2_rn(0.0f, 0.0f);
    v8f acc[kWR][kWT];
#pragma unroll
    for (int i = 0; i < kWR; ++i)
#pragma unroll
        for (int j = 0; j < kWT; ++j)
            acc[i][j] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetch_b(0);
    fetch_w(0, 0);
    fetch_w(1, 1);

    for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int bt = p * 32 + b_tok0;
            s_b[bt][swz8(bt, b_c8)] = __builtin_bit_cast(uint4, b_reg[p]);
        }
        sync_lds();
        const bool has_next = (kb0 + BK < num_kb);
        if (has_next) fetch_b(kb0 + BK);

#pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            const __half2 sc = __half2half2(__builtin_bit_cast(__half, wd[kb]));
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
#if F16W_DEV_GFX11
                __builtin_amdgcn_sched_barrier(0);
#endif
                const uint4 q = wq[kb][kh];
                const uint32_t ws[4] = {q.x, q.y, q.z, q.w};
                __half2 h[8];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    codes_to_halves(ws[i] ^ 0x80808080u, magic, sc, zero2, h[2 * i], h[2 * i + 1]);
                v8u a0_u, a1_u;
                __builtin_memcpy(&a0_u, h, 32);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t own_v = a0_u[i];
                    const uint32_t peer_v = swap_halves(own_v);
                    a0_u[i] = half_id ? peer_v : own_v;
                    a1_u[i] = half_id ? own_v : peer_v;
                }
                const v16h a0 = __builtin_bit_cast(v16h, a0_u);
                const v16h a1 = __builtin_bit_cast(v16h, a1_u);
#pragma unroll
                for (int j = 0; j < kWT; ++j) {
                    const int bt = j * 16 + sub_lane;
                    uint4 bv[2] = {s_b[bt][swz8(bt, kb * 4 + kh * 2 + 0)],
                                   s_b[bt][swz8(bt, kb * 4 + kh * 2 + 1)]};
                    v16h bf;
                    __builtin_memcpy(&bf, bv, 32);
                    acc[0][j] = wmma_f16(a0, bf, acc[0][j]);
                    acc[1][j] = wmma_f16(a1, bf, acc[1][j]);
#if F16W_DEV_GFX11
                    if ((j & 1) == 1) __builtin_amdgcn_sched_barrier(0);
#endif
                }
            }
            // Ping-pong: immediately refill dead slot `kb` with next stage's weight block!
            if (has_next) fetch_w(kb0 + BK + kb, kb);
        }
        sync_lds();
    }

    // Per-wave 16,384 B XOR-swizzled LDS transpose epilogue (0 block barriers, float4-aligned bijection!)
    // Swizzle: col -> col ^ ((row & 7) << 2) preserves float4 groups while spreading 8 bank groups.
    float* tile_scratch = reinterpret_cast<float*>(lds) + wave_id * (16 * 32);
    const int swz_wr = (sub_lane & 7) << 2;
    const int r0 = r_block + wave_id * 32;
    const int tok_l = lane_id >> 1;      // 0..15
    const int half_r = lane_id & 1;      // 0 or 1 (0..15 or 16..31)
    const int swz_rd4 = tok_l & 7;
    const bool aligned = (r0 + 32 <= m_i) && ((ldy & 3) == 0);
#pragma unroll
    for (int j = 0; j < kWT; ++j) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int c0 = (2 * l + half_id) ^ swz_wr;
            const int c1 = (16 + 2 * l + half_id) ^ swz_wr;
            tile_scratch[sub_lane * 32 + c0] = acc[0][j][l];
            tile_scratch[sub_lane * 32 + c1] = acc[1][j][l];
        }
#if F16W_DEV_GFX11
        __builtin_amdgcn_wave_barrier();
#endif
        const int tok = t_block + j * 16 + tok_l;
        if (tok < batch) {
            if (aligned) {
                const float4* src4 = reinterpret_cast<const float4*>(tile_scratch + tok_l * 32);
                float4* dst4 = reinterpret_cast<float4*>(
                    y + static_cast<size_t>(tok) * static_cast<size_t>(ldy) + r0 + half_r * 16);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    dst4[q] = src4[(half_r * 4 + q) ^ swz_rd4];
                }
            } else {
                const int row_l = half_r * 16;
                const int swz_r = swz_rd4 << 2;
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    const int gr = r0 + row_l + q;
                    if (gr < m_i) {
                        y[static_cast<size_t>(tok) * static_cast<size_t>(ldy) + gr] =
                            tile_scratch[tok_l * 32 + ((row_l + q) ^ swz_r)];
                    }
                }
            }
        }
#if F16W_DEV_GFX11
        __builtin_amdgcn_wave_barrier();
#endif
    }
}

// =================================================================================================
// Kernel 1A-QSA-QKV: Fused Qwen4 QSA Q/Gate/K/V Q8_0 + RMSNorm + Neox RoPE + Direct FP16 KV Append
//  - Zero weight repacking: consumes raw (wq, wk, wv) pointers directly!
//  - BM = 256 == head_dim -> 1 row tile = 1 exact head (0..2*n_head-1: even=Q, odd=Gate; +n_kv: K; +n_kv: V)
//  - Skips writing even (Q) tiles to qg_out (halves qg_ DRAM writes!), eliminates head_norm_rope(Q,K) & kv_append!
// =================================================================================================
__launch_bounds__(256, 2) __global__
void hip_f16_wmma_attn_qkv_norm_rope_q8_kernel(
    const uint8_t* __restrict__ wq_bytes,
    const uint8_t* __restrict__ wk_bytes,
    const uint8_t* __restrict__ wv_bytes,
    const __half*  __restrict__ x_f16,
    const float*   __restrict__ q_norm,
    const float*   __restrict__ k_norm,
    float*         __restrict__ q_out,     // [batch, n_head * 256]
    float*         __restrict__ qg_out,    // [batch, 2 * n_head * 256] (writes odd/gate tiles ONLY!)
    __half*        __restrict__ k_cache,   // [..., n_kv * 256] starting at pos=0
    __half*        __restrict__ v_cache,   // [..., n_kv * 256] starting at pos=0
    int n_head, int n_kv, int k_i, int batch, int x_stride_h,
    int64_t pos, float theta_scale, float rms_eps) {

    constexpr int BM = 256;
    constexpr int BN = 128;
    constexpr int BK = 2;
    constexpr int kWR = 2;
    constexpr int kWT = 8;
    constexpr int kOutStride = 260;  // 16 * 260 * 4 = 16,640 B (3 CTAs/WGP!)
    constexpr size_t kStageBytes = static_cast<size_t>(BN * 8) * sizeof(uint4);         // 16,384 B
    constexpr size_t kEpiBytes   = static_cast<size_t>(16 * kOutStride) * sizeof(float); // 16,640 B
    __shared__ __attribute__((aligned(16))) uint8_t lds[kStageBytes > kEpiBytes ? kStageBytes : kEpiBytes];
    auto* s_b = reinterpret_cast<uint4(*)[8]>(lds);

    const int n_q_tiles = 2 * n_head;
    const int n_k_tiles = n_kv;
    const int total_tiles = n_q_tiles + 2 * n_k_tiles;
    const unsigned gtok = raster_group_tokens(batch, total_tiles * BM, k_i, 34u);
    const RasterTile tile = grouped_raster_tile<BN, 4>(gtok);
    const int tok_block = static_cast<int>(tile.tok_tile) * BN;
    const int rt        = static_cast<int>(tile.row_tile);
    if (tok_block >= batch || rt >= total_tiles) return;

    const int tid      = static_cast<int>(threadIdx.x);
    const int wave_id  = tid >> 5;
    const int lane_id  = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id  = lane_id >> 4;
    const int num_kb   = k_i >> 5;
    const size_t row_bytes = static_cast<size_t>(num_kb) * kQ8_0BlockBytes;

    // 0=Q(norm+rope->q_out), 1=Gate(->qg_out), 2=K(norm+rope->k_cache), 3=V(->v_cache)
    const uint8_t* w_base = nullptr;
    int local_row = tid;
    int kind = 0;
    int head_idx = 0;
    if (rt < n_q_tiles) {
        w_base    = wq_bytes;
        local_row = rt * BM + tid;
        kind      = (rt & 1);
        head_idx  = rt >> 1;
    } else if (rt < n_q_tiles + n_k_tiles) {
        w_base    = wk_bytes;
        head_idx  = rt - n_q_tiles;
        local_row = head_idx * BM + tid;
        kind      = 2;
    } else {
        w_base    = wv_bytes;
        head_idx  = rt - n_q_tiles - n_k_tiles;
        local_row = head_idx * BM + tid;
        kind      = 3;
    }
    GPtr w_row = (GPtr)(w_base + static_cast<size_t>(local_row) * row_bytes);

    const int b_tok0 = tid >> 3;
    const int b_c8 = tid & 7;
    const int b_t0 = tok_block + b_tok0;
    const __half* b_base = x_f16 + static_cast<size_t>(b_t0 < batch ? b_t0 : 0) * static_cast<size_t>(x_stride_h) + b_c8 * 8;
    const size_t b_step32 = static_cast<size_t>(32) * static_cast<size_t>(x_stride_h);

    using v4u = unsigned int __attribute__((ext_vector_type(4)));
    uint16_t wd[2];
    uint4 wq[2][2];
    v4u b_reg[4];

    auto fetch_w = [&](int kb, int slot) {
        GPtr blk = w_row + static_cast<size_t>(kb) * kQ8_0BlockBytes;
        wd[slot] = *reinterpret_cast<GPtr16>(blk);
        wq[slot][0] = ld_g128a2(blk + 2);
        wq[slot][1] = ld_g128a2(blk + 18);
    };
    auto fetch_b = [&](int kb0) {
        const size_t koff = static_cast<size_t>(kb0) * 32u;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const bool live = (b_t0 + p * 32 < batch);
            b_reg[p] = live ? __builtin_bit_cast(v4u, *reinterpret_cast<const uint4*>(b_base + static_cast<size_t>(p) * b_step32 + koff))
                            : v4u{0u, 0u, 0u, 0u};
        }
    };

    const __half2 magic = __floats2half2_rn(-1152.0f, -1152.0f);
    const __half2 zero2 = __floats2half2_rn(0.0f, 0.0f);
    v8f acc[kWR][kWT];
#pragma unroll
    for (int i = 0; i < kWR; ++i)
#pragma unroll
        for (int j = 0; j < kWT; ++j)
            acc[i][j] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetch_b(0);
    fetch_w(0, 0);
    fetch_w(1, 1);

    for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int bt = p * 32 + b_tok0;
            s_b[bt][swz8(bt, b_c8)] = __builtin_bit_cast(uint4, b_reg[p]);
        }
        sync_lds();
        const bool has_next = (kb0 + BK < num_kb);
        if (has_next) fetch_b(kb0 + BK);

#pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            const __half2 sc = __half2half2(__builtin_bit_cast(__half, wd[kb]));
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
#if F16W_DEV_GFX11
                __builtin_amdgcn_sched_barrier(0);
#endif
                const uint4 q = wq[kb][kh];
                const uint32_t ws[4] = {q.x, q.y, q.z, q.w};
                __half2 h[8];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    codes_to_halves(ws[i] ^ 0x80808080u, magic, sc, zero2, h[2 * i], h[2 * i + 1]);
                v8u a0_u, a1_u;
                __builtin_memcpy(&a0_u, h, 32);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t own_v = a0_u[i];
                    const uint32_t peer_v = swap_halves(own_v);
                    a0_u[i] = half_id ? peer_v : own_v;
                    a1_u[i] = half_id ? own_v : peer_v;
                }
                const v16h a0 = __builtin_bit_cast(v16h, a0_u);
                const v16h a1 = __builtin_bit_cast(v16h, a1_u);
#pragma unroll
                for (int j = 0; j < kWT; ++j) {
                    const int bt = j * 16 + sub_lane;
                    uint4 bv[2] = {s_b[bt][swz8(bt, kb * 4 + kh * 2 + 0)],
                                   s_b[bt][swz8(bt, kb * 4 + kh * 2 + 1)]};
                    v16h bf;
                    __builtin_memcpy(&bf, bv, 32);
                    acc[0][j] = wmma_f16(a0, bf, acc[0][j]);
                    acc[1][j] = wmma_f16(a1, bf, acc[1][j]);
#if F16W_DEV_GFX11
                    if ((j & 1) == 1) __builtin_amdgcn_sched_barrier(0);
#endif
                }
            }
            if (has_next) fetch_w(kb0 + BK + kb, kb);
        }
        sync_lds();
    }

    // ---- Fused Epilogue: 16 tokens x 256 dims at a time ----
    float* scratch = reinterpret_cast<float*>(lds);
    const int lt16   = tid >> 4;  // 0..15 (token within 16-tok tile)
    const int lane16 = tid & 15;  // 0..15 (16 dims strided by 16 per thread)

    // Precompute RoPE frequencies ONCE before the 8-tile j loop (norm weights live in L1/K-cache!).
    // Use exp2f(log2f(theta_scale) * idx) to avoid a powf() ABI call that spills acc[2][8] to scratch!
    const float* norm_ptr = (kind == 0) ? q_norm : ((kind == 2) ? k_norm : nullptr);
    const float log2_ts = (kind == 0 || kind == 2) ? log2f(theta_scale) : 0.f;
    const float inv_f0 = (kind == 0 || kind == 2) ? exp2f(log2_ts * static_cast<float>(lane16)) : 0.f;
    const float inv_f1 = (kind == 0 || kind == 2) ? exp2f(log2_ts * static_cast<float>(lane16 + 16)) : 0.f;

#pragma unroll
    for (int j = 0; j < kWT; ++j) {
        const int tok0 = tok_block + j * 16;
        if (tok0 >= batch) break;
        const int n_t = min(16, batch - tok0);

        sync_lds();
        float* dst_r = scratch + sub_lane * kOutStride + wave_id * 32;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                dst_r[r * 16 + 2 * l + half_id] = acc[r][j][l];
            }
        }
        sync_lds();

        if (kind == 0 || kind == 2) {
            if (lt16 < n_t) {
                float* row_s = scratch + lt16 * kOutStride;
                // Stream from LDS (0 extra v[16] VGPRs!) to keep peak VGPRs <= 192 with 0 spills.
                float ss = 0.f;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float vk = row_s[lane16 + 16 * k];
                    ss = fmaf(vk, vk, ss);
                }
                ss += __shfl_xor(ss, 8, 16);
                ss += __shfl_xor(ss, 4, 16);
                ss += __shfl_xor(ss, 2, 16);
                ss += __shfl_xor(ss, 1, 16);
                const float inv_rms = rsqrtf(ss * (1.0f / 256.0f) + rms_eps);
                const float p = static_cast<float>(pos + static_cast<int64_t>(tok0 + lt16));
                float s0, c0, s1, c1;
                sincosf(p * inv_f0, &s0, &c0);
                sincosf(p * inv_f1, &s1, &c1);
                auto scale_elem = [&](int k) -> float {
                    const int idx = lane16 + 16 * k;
                    const float val = row_s[idx] * inv_rms;
                    return norm_ptr ? (val * __ldg(norm_ptr + idx)) : val;
                };
                const float x0 = scale_elem(0), x2 = scale_elem(2);
                row_s[lane16 + 0]  = x0 * c0 - x2 * s0;
                row_s[lane16 + 32] = x0 * s0 + x2 * c0;
                const float x1 = scale_elem(1), x3 = scale_elem(3);
                row_s[lane16 + 16] = x1 * c1 - x3 * s1;
                row_s[lane16 + 48] = x1 * s1 + x3 * c1;
#pragma unroll
                for (int k = 4; k < 16; ++k) {
                    row_s[lane16 + 16 * k] = scale_elem(k);
                }
            }
            sync_lds();
        }

        if (kind == 0 || kind == 1) {
            const size_t row_stride = (kind == 0) ? static_cast<size_t>(n_head) * 256u
                                                  : static_cast<size_t>(2 * n_head) * 256u;
            const size_t col_off    = (kind == 0) ? static_cast<size_t>(head_idx) * 256u
                                                  : static_cast<size_t>(rt) * 256u;
            float* out_base = (kind == 0) ? q_out : qg_out;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx = p * 256 + tid;
                const int lt  = idx >> 6;  // 0..15
                const int c4  = idx & 63;  // 0..63 (x4 floats = 256)
                if (lt < n_t) {
                    const float4 fv = *reinterpret_cast<const float4*>(scratch + lt * kOutStride + c4 * 4);
                    *reinterpret_cast<float4*>(out_base + static_cast<size_t>(tok0 + lt) * row_stride +
                                               col_off + c4 * 4) = fv;
                }
            }
        } else {
            const size_t kv_stride = static_cast<size_t>(n_kv) * 256u;
            const size_t col_off   = static_cast<size_t>(head_idx) * 256u;
            __half* kv_base = (kind == 2) ? k_cache : v_cache;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = p * 256 + tid;
                const int lt  = idx >> 5;  // 0..15
                const int c8  = idx & 31;  // 0..31 (x8 halves = 256)
                if (lt < n_t) {
                    const float4 f0 = *reinterpret_cast<const float4*>(scratch + lt * kOutStride + c8 * 8);
                    const float4 f1 = *reinterpret_cast<const float4*>(scratch + lt * kOutStride + c8 * 8 + 4);
                    uint4 hv;
                    hv.x = __builtin_bit_cast(uint32_t, __floats2half2_rn(f0.x, f0.y));
                    hv.y = __builtin_bit_cast(uint32_t, __floats2half2_rn(f0.z, f0.w));
                    hv.z = __builtin_bit_cast(uint32_t, __floats2half2_rn(f1.x, f1.y));
                    hv.w = __builtin_bit_cast(uint32_t, __floats2half2_rn(f1.z, f1.w));
                    *reinterpret_cast<uint4*>(kv_base + static_cast<size_t>(pos + static_cast<int64_t>(tok0 + lt)) * kv_stride +
                                              col_off + c8 * 8) = hv;
                }
            }
        }
    }
}

// =================================================================================================
// Kernel 1A-BF16: Native BF16 WMMA Dense GEMM (zero FP16 downcast, 100% BF16 dynamic range!)
//  - Variant A (LDS-staged <64, 64/128, 2, 2, 4>): router [256,2048], idx_q [512,2048], idx_k [128,2048]
//    (16-24 KiB LDS -> 2-4 CTAs/WGP, 2x more CTAs than 128x128 hip_unsloth!)
//  - Variant B (Register-Weight <256, 128, 2, 8, 1>): PLE [8192,2048] / [2048,2048] (16 KiB LDS -> 4 CTAs/WGP!)
// =================================================================================================
template <int BM, int BN, int BK, int WM, int WN, int kRowGroup, int kMinBlocks>
__launch_bounds__(256, kMinBlocks) __global__
void hip_bf16_wmma_dense_lds_kernel(const uint16_t* __restrict__ w_bf16,
                                    const uint16_t* __restrict__ x_bf16,
                                    float* __restrict__ y,
                                    int m_i, int k_i, int batch, int ldy, float alpha) {
    static_assert(WM * WN == 8, "256 threads = 8 waves");
    constexpr int kWR = (BM / 16) / WM;
    constexpr int kWT = (BN / 16) / WN;
    constexpr int kAUnits = BM * BK;
    constexpr int kBUnits = BN * BK;
    constexpr int kAPer = (kAUnits + 255) / 256;
    constexpr int kBPer = (kBUnits + 255) / 256;
    constexpr int kOutStride = 36;
    constexpr size_t kStageBytes = static_cast<size_t>(BK * (BM + BN) * 4) * sizeof(uint4);
    constexpr size_t kEpiBytes = static_cast<size_t>(8 * 16 * kOutStride) * sizeof(float);
    __shared__ __attribute__((aligned(16))) uint8_t lds[kStageBytes > kEpiBytes ? kStageBytes : kEpiBytes];
    auto* s_a = reinterpret_cast<uint4(*)[BM][4]>(lds);
    auto* s_b = reinterpret_cast<uint4(*)[BN][4]>(lds + static_cast<size_t>(BK * BM * 4) * sizeof(uint4));

    const unsigned gtok = raster_group_tokens(batch, m_i, k_i, 64u);
    const RasterTile rt = grouped_raster_tile<BN, kRowGroup>(gtok);
    const int r_block = static_cast<int>(rt.row_tile) * BM;
    const int t_block = static_cast<int>(rt.tok_tile) * BN;
    if (t_block >= batch || r_block >= m_i) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id = lane_id >> 4;
    const int wave_row = wave_id / WN;
    const int wave_tok = wave_id % WN;
    const int num_kb = k_i >> 5;

    const uint16_t* a_ptr[kAPer];
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
        const int idx = p * 256 + tid;
        const int r = r_block + idx / BK;
        a_ptr[p] = (idx < kAUnits && r < m_i) ? (w_bf16 + static_cast<size_t>(r) * static_cast<size_t>(k_i)) : nullptr;
    }
    const uint16_t* b_ptr[kBPer];
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
        const int idx = p * 256 + tid;
        const int t = t_block + idx / BK;
        b_ptr[p] = (idx < kBUnits && t < batch) ? (x_bf16 + static_cast<size_t>(t) * static_cast<size_t>(k_i)) : nullptr;
    }

    uint4 a_data[kAPer][4];
    uint4 b_data[kBPer][4];
    auto fetch_stage = [&](int kb0) {
#pragma unroll
        for (int p = 0; p < kAPer; ++p) {
            const int idx = p * 256 + tid;
            const int kb = kb0 + (idx % BK);
            if (a_ptr[p] && kb < num_kb) {
                const uint4* src = reinterpret_cast<const uint4*>(a_ptr[p] + kb * 32);
#pragma unroll
                for (int c = 0; c < 4; ++c) a_data[p][c] = src[c];
            } else {
#pragma unroll
                for (int c = 0; c < 4; ++c) a_data[p][c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (int p = 0; p < kBPer; ++p) {
            const int idx = p * 256 + tid;
            const int kb = kb0 + (idx % BK);
            if (b_ptr[p] && kb < num_kb) {
                const uint4* src = reinterpret_cast<const uint4*>(b_ptr[p] + kb * 32);
#pragma unroll
                for (int c = 0; c < 4; ++c) b_data[p][c] = src[c];
            } else {
#pragma unroll
                for (int c = 0; c < 4; ++c) b_data[p][c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    v8f acc[kWR][kWT];
#pragma unroll
    for (int i = 0; i < kWR; ++i)
#pragma unroll
        for (int j = 0; j < kWT; ++j)
            acc[i][j] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetch_stage(0);
    for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
#pragma unroll
        for (int p = 0; p < kAPer; ++p) {
            const int idx = p * 256 + tid;
            if (idx >= kAUnits) break;
            const int row = idx / BK, kk = idx % BK;
#pragma unroll
            for (int c = 0; c < 4; ++c) s_a[kk][row][swz4(row, c)] = a_data[p][c];
        }
#pragma unroll
        for (int p = 0; p < kBPer; ++p) {
            const int idx = p * 256 + tid;
            if (idx >= kBUnits) break;
            const int t = idx / BK, kk = idx % BK;
#pragma unroll
            for (int c = 0; c < 4; ++c) s_b[kk][t][swz4(t, c)] = b_data[p][c];
        }
        sync_lds();
        if (kb0 + BK < num_kb) fetch_stage(kb0 + BK);
#if F16W_DEV_GFX11
        __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
#if F16W_DEV_GFX11
                __builtin_amdgcn_sched_barrier(0);
#endif
                v16bf af[kWR];
#pragma unroll
                for (int i = 0; i < kWR; ++i) {
                    const int r = (wave_row * kWR + i) * 16 + sub_lane;
                    uint4 cv[2] = {s_a[kk][r][swz4(r, kh * 2)], s_a[kk][r][swz4(r, kh * 2 + 1)]};
                    __builtin_memcpy(&af[i], cv, 32);
                }
#pragma unroll
                for (int j = 0; j < kWT; ++j) {
                    const int tr = (wave_tok * kWT + j) * 16 + sub_lane;
                    uint4 bv[2] = {s_b[kk][tr][swz4(tr, kh * 2)], s_b[kk][tr][swz4(tr, kh * 2 + 1)]};
                    v16bf bf;
                    __builtin_memcpy(&bf, bv, 32);
#pragma unroll
                    for (int i = 0; i < kWR; ++i) acc[i][j] = wmma_bf16(af[i], bf, acc[i][j]);
                }
            }
        }
        sync_lds();
    }

    float* tile_scratch = reinterpret_cast<float*>(lds) + wave_id * 16 * kOutStride;
#pragma unroll
    for (int i = 0; i < kWR; i += 2) {
#pragma unroll
        for (int j = 0; j < kWT; ++j) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                tile_scratch[sub_lane * kOutStride + 2 * l + half_id] = acc[i][j][l] * alpha;
                tile_scratch[sub_lane * kOutStride + 16 + 2 * l + half_id] = acc[i + 1][j][l] * alpha;
            }
#if F16W_DEV_GFX11
            __builtin_amdgcn_wave_barrier();
#endif
            const int r0 = r_block + (wave_row * kWR + i) * 16;
            const int tok_l = lane_id >> 1;
            const int row_l = (lane_id & 1) * 16;
            const int tok = t_block + (wave_tok * kWT + j) * 16 + tok_l;
            if (tok < batch) {
                if (r0 + 32 <= m_i && ((ldy & 3) == 0)) {
                    const float4* src = reinterpret_cast<const float4*>(tile_scratch + tok_l * kOutStride + row_l);
                    float4* dst = reinterpret_cast<float4*>(
                        y + static_cast<size_t>(tok) * static_cast<size_t>(ldy) + r0 + row_l);
#pragma unroll
                    for (int q = 0; q < 4; ++q) dst[q] = src[q];
                } else {
#pragma unroll
                    for (int q = 0; q < 16; ++q) {
                        const int gr = r0 + row_l + q;
                        if (gr < m_i)
                            y[static_cast<size_t>(tok) * static_cast<size_t>(ldy) + gr] =
                                tile_scratch[tok_l * kOutStride + row_l + q];
                    }
                }
            }
#if F16W_DEV_GFX11
            __builtin_amdgcn_wave_barrier();
#endif
        }
    }
}

template <int kRowGroup, int kMinBlocks = 2>
__launch_bounds__(256, kMinBlocks) __global__
void hip_bf16_wmma_dense_regw_kernel(const uint16_t* __restrict__ w_bf16,
                                     const uint16_t* __restrict__ x_bf16,
                                     float* __restrict__ y,
                                     int m_i, int k_i, int batch, int ldy, float alpha) {
    constexpr int BM = 256, BN = 128, BK = 2, kWR = 2, kWT = 8;
    constexpr size_t kLdsBytes = static_cast<size_t>(BN * 8) * sizeof(uint4);  // 16,384 B exact!
    __shared__ __attribute__((aligned(16))) uint8_t lds[kLdsBytes];
    auto* s_b = reinterpret_cast<uint4(*)[8]>(lds);

    const RasterTile rt = grouped_raster_tile<BN, kRowGroup>(raster_group_tokens(batch, m_i, k_i, 64u));
    const int r_block = static_cast<int>(rt.row_tile) * BM;
    const int t_block = static_cast<int>(rt.tok_tile) * BN;
    if (t_block >= batch || r_block >= m_i) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5, lane_id = tid & 31, sub_lane = lane_id & 15, half_id = lane_id >> 4;
    const int num_kb = k_i >> 5;
    const int my_row = r_block + tid;
    const bool row_live = (my_row < m_i);
    const uint16_t* w_row = w_bf16 + static_cast<size_t>(row_live ? my_row : m_i - 1) * static_cast<size_t>(k_i);

    const int b_tok0 = tid >> 3, b_c8 = tid & 7, b_t0 = t_block + b_tok0;
    const uint16_t* b_base = x_bf16 + static_cast<size_t>(b_t0 < batch ? b_t0 : 0) * static_cast<size_t>(k_i) + b_c8 * 8;
    const size_t b_step32 = static_cast<size_t>(32) * static_cast<size_t>(k_i);

    using v4u = unsigned int __attribute__((ext_vector_type(4)));
    uint4 w_blk[2][4];  // 2 kb x 32 bf16 (4 uint4)
    v4u b_reg[4];

    auto fetch_w = [&](int kb, int slot) {
        if (row_live) {
            const uint4* src = reinterpret_cast<const uint4*>(w_row + kb * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) w_blk[slot][c] = src[c];
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) w_blk[slot][c] = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto fetch_b = [&](int kb0) {
        const size_t koff = static_cast<size_t>(kb0) * 32u;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const bool live = (b_t0 + p * 32 < batch);
            b_reg[p] = live ? __builtin_bit_cast(v4u, *reinterpret_cast<const uint4*>(b_base + static_cast<size_t>(p) * b_step32 + koff))
                            : v4u{0u, 0u, 0u, 0u};
        }
    };

    v8f acc[kWR][kWT];
#pragma unroll
    for (int i = 0; i < kWR; ++i)
#pragma unroll
        for (int j = 0; j < kWT; ++j)
            acc[i][j] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetch_b(0);
    fetch_w(0, 0);
    fetch_w(1, 1);

    for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int bt = p * 32 + b_tok0;
            s_b[bt][swz8(bt, b_c8)] = __builtin_bit_cast(uint4, b_reg[p]);
        }
        sync_lds();
        const bool has_next = (kb0 + BK < num_kb);
        if (has_next) fetch_b(kb0 + BK);

#pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
#if F16W_DEV_GFX11
                __builtin_amdgcn_sched_barrier(0);
#endif
                uint4 q2[2] = {w_blk[kb][kh * 2], w_blk[kb][kh * 2 + 1]};
                v8u own_u, peer_u;
                __builtin_memcpy(&own_u, q2, 32);
#pragma unroll
                for (int i = 0; i < 8; ++i) peer_u[i] = swap_halves(own_u[i]);
                const v16bf a0 = __builtin_bit_cast(v16bf, half_id == 0 ? own_u : peer_u);
                const v16bf a1 = __builtin_bit_cast(v16bf, half_id == 1 ? own_u : peer_u);
#pragma unroll
                for (int j = 0; j < kWT; ++j) {
                    const int bt = j * 16 + sub_lane;
                    uint4 bv[2] = {s_b[bt][swz8(bt, kb * 4 + kh * 2 + 0)],
                                   s_b[bt][swz8(bt, kb * 4 + kh * 2 + 1)]};
                    v16bf bf;
                    __builtin_memcpy(&bf, bv, 32);
                    acc[0][j] = wmma_bf16(a0, bf, acc[0][j]);
                    acc[1][j] = wmma_bf16(a1, bf, acc[1][j]);
#if F16W_DEV_GFX11
                    if ((j & 1) == 1) __builtin_amdgcn_sched_barrier(0);
#endif
                }
            }
            if (has_next) fetch_w(kb0 + BK + kb, kb);
        }
        sync_lds();
    }

    float* tile_scratch = reinterpret_cast<float*>(lds) + wave_id * (16 * 32);
    const int swz_wr = (sub_lane & 7) << 2;
    const int r0 = r_block + wave_id * 32;
    const int tok_l = lane_id >> 1, half_r = lane_id & 1, swz_rd4 = tok_l & 7;
    const bool aligned = (r0 + 32 <= m_i) && ((ldy & 3) == 0);
#pragma unroll
    for (int j = 0; j < kWT; ++j) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            tile_scratch[sub_lane * 32 + ((2 * l + half_id) ^ swz_wr)] = acc[0][j][l] * alpha;
            tile_scratch[sub_lane * 32 + ((16 + 2 * l + half_id) ^ swz_wr)] = acc[1][j][l] * alpha;
        }
#if F16W_DEV_GFX11
        __builtin_amdgcn_wave_barrier();
#endif
        const int tok = t_block + j * 16 + tok_l;
        if (tok < batch) {
            if (aligned) {
                const float4* src4 = reinterpret_cast<const float4*>(tile_scratch + tok_l * 32);
                float4* dst4 = reinterpret_cast<float4*>(
                    y + static_cast<size_t>(tok) * static_cast<size_t>(ldy) + r0 + half_r * 16);
#pragma unroll
                for (int q = 0; q < 4; ++q) dst4[q] = src4[(half_r * 4 + q) ^ swz_rd4];
            } else {
                const int row_l = half_r * 16, swz_r = swz_rd4 << 2;
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    const int gr = r0 + row_l + q;
                    if (gr < m_i)
                        y[static_cast<size_t>(tok) * static_cast<size_t>(ldy) + gr] =
                            tile_scratch[tok_l * 32 + ((row_l + q) ^ swz_r)];
                }
            }
        }
#if F16W_DEV_GFX11
        __builtin_amdgcn_wave_barrier();
#endif
    }
}

// =================================================================================================
// Kernel 1B: Fused Single-Pass GR Down+Inject (Q8_0, n_out=260 = 256 lo + 4 inject, K=8192) + SiLU -> F16
// Parameterized on kBN = 32 (rows < 128) or kBN = 64 (rows >= 128: 2x fewer W loads & dequant ALU,
// uint4 16B coalesced B loads = 4 threads/token -> zero 16 KiB cache-set aliasing!).
// =================================================================================================
template <int kBN>
__launch_bounds__(256, 2) __global__
void hip_f16_wmma_hc_down_inject_q8_kernel(const uint8_t* __restrict__ w_bytes,
                                           const __half* __restrict__ x_f16,
                                           __half* __restrict__ out_lo_f16,
                                           float* __restrict__ out_inj,
                                           int k_i, int x_stride, int rows) {
    static_assert(kBN == 32 || kBN == 64);
    constexpr int kBM = 272;         // 256 lo + 4 inject + 12 zero pad (17 x 16)
    constexpr int kWM = (kBN == 64) ? 4 : 8;
    constexpr int kWN = (kBN == 64) ? 2 : 1;
    constexpr int kWR = 16 / kWM;    // 4 (for BN=64) or 2 (for BN=32)
    constexpr int kWT = (kBN / 16) / kWN; // 2
    constexpr int kOutStride = 36;   // 32 floats + 4 pad (8 * 16 * 36 * 4 = 18,432 B)
    constexpr size_t kStageBytes = static_cast<size_t>((kBM + kBN) * 4) * sizeof(uint4);  // 19,456 B or 21,504 B
    __shared__ __attribute__((aligned(16))) uint8_t lds[kStageBytes];
    auto* s_a = reinterpret_cast<uint4(*)[4]>(lds);
    auto* s_b = reinterpret_cast<uint4(*)[4]>(lds + static_cast<size_t>(kBM * 4) * sizeof(uint4));

    const int t_block = static_cast<int>(blockIdx.x) * kBN;
    if (t_block >= rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id = lane_id >> 4;
    const int wave_row = wave_id / kWN;
    const int wave_tok = wave_id % kWN;
    const int num_kb = k_i >> 5;
    const size_t row_bytes = static_cast<size_t>(num_kb) * kQ8_0BlockBytes;

    if (tid < 12 * 4) {
        s_a[260 + (tid >> 2)][tid & 3] = make_uint4(0u, 0u, 0u, 0u);
    }

    GPtr a0_ptr = (GPtr)(w_bytes + static_cast<size_t>(tid) * row_bytes);
    GPtr a1_ptr = (GPtr)(w_bytes + static_cast<size_t>(256 + (tid & 3)) * row_bytes);
    const bool a1_live = (tid < 4);

    // B load: kBN==64 -> 4 threads/token x uint4 (16 B); kBN==32 -> 8 threads/token x uint2 (8 B).
    const int b_tok = (kBN == 64) ? (tid >> 2) : (tid >> 3);
    const int b_chunk = (kBN == 64) ? (tid & 3) : (tid & 7);
    const __half* b_ptr = (t_block + b_tok < rows)
                              ? (x_f16 + static_cast<size_t>(t_block + b_tok) * static_cast<size_t>(x_stride) +
                                 b_chunk * (kBN == 64 ? 8 : 4))
                              : nullptr;

    uint16_t a_d0, a_d1;
    uint4 a_c00, a_c01, a_c10, a_c11;
    uint4 b_reg4;
    uint2 b_reg2;

    auto fetch_stage = [&](int kb) {
        GPtr blk0 = a0_ptr + static_cast<size_t>(kb) * kQ8_0BlockBytes;
        a_d0 = *reinterpret_cast<GPtr16>(blk0);
        a_c00 = ld_g128a2(blk0 + 2);
        a_c01 = ld_g128a2(blk0 + 18);
        if (a1_live) {
            GPtr blk1 = a1_ptr + static_cast<size_t>(kb) * kQ8_0BlockBytes;
            a_d1 = *reinterpret_cast<GPtr16>(blk1);
            a_c10 = ld_g128a2(blk1 + 2);
            a_c11 = ld_g128a2(blk1 + 18);
        }
        if constexpr (kBN == 64) {
            b_reg4 = b_ptr ? *reinterpret_cast<const uint4*>(b_ptr + kb * 32) : make_uint4(0u, 0u, 0u, 0u);
        } else {
            b_reg2 = b_ptr ? *reinterpret_cast<const uint2*>(b_ptr + kb * 32) : make_uint2(0u, 0u);
        }
    };

    const __half2 magic = __floats2half2_rn(-1152.0f, -1152.0f);
    const __half2 zero2 = __floats2half2_rn(0.0f, 0.0f);

    auto decode_row_to_sa = [&](int row, uint16_t d, uint4 c0, uint4 c1) {
        const uint32_t ws[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const __half2 scale2 = __half2half2(__builtin_bit_cast(__half, d));
        __half2 h[16];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            codes_to_halves(ws[i] ^ 0x80808080u, magic, scale2, zero2, h[2 * i], h[2 * i + 1]);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 v;
            __builtin_memcpy(&v, &h[4 * c], 16);
            s_a[row][swz4(row, c)] = v;
        }
    };

    auto commit_stage = [&]() {
        decode_row_to_sa(tid, a_d0, a_c00, a_c01);
        if (a1_live) decode_row_to_sa(256 + tid, a_d1, a_c10, a_c11);
        if constexpr (kBN == 64) {
            s_b[b_tok][swz4(b_tok, b_chunk)] = b_reg4;
        } else {
            uint2* dst_b = reinterpret_cast<uint2*>(&s_b[b_tok][swz4(b_tok, b_chunk >> 1)]) + (b_chunk & 1);
            *dst_b = b_reg2;
        }
    };

    v8f acc[kWR][kWT];
    v8f acc_inj[kWT];
#pragma unroll
    for (int i = 0; i < kWR; ++i)
#pragma unroll
        for (int j = 0; j < kWT; ++j) acc[i][j] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc_inj[0] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc_inj[1] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetch_stage(0);
    for (int kb = 0; kb < num_kb; ++kb) {
        commit_stage();
        sync_lds();
        if (kb + 1 < num_kb) fetch_stage(kb + 1);
#if F16W_DEV_GFX11
        __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
#if F16W_DEV_GFX11
            __builtin_amdgcn_sched_barrier(0);
#endif
            v16h a_f[kWR];
#pragma unroll
            for (int i = 0; i < kWR; ++i) {
                const int row = (wave_row * kWR + i) * 16 + sub_lane;
                uint4 cv[2] = {s_a[row][swz4(row, kh * 2 + 0)], s_a[row][swz4(row, kh * 2 + 1)]};
                __builtin_memcpy(&a_f[i], cv, 32);
            }
            v16h b_f[kWT];
#pragma unroll
            for (int j = 0; j < kWT; ++j) {
                const int tr = (wave_tok * kWT + j) * 16 + sub_lane;
                uint4 bv[2] = {s_b[tr][swz4(tr, kh * 2 + 0)], s_b[tr][swz4(tr, kh * 2 + 1)]};
                __builtin_memcpy(&b_f[j], bv, 32);
            }
#pragma unroll
            for (int j = 0; j < kWT; ++j)
#pragma unroll
                for (int i = 0; i < kWR; ++i)
                    acc[i][j] = wmma_f16(a_f[i], b_f[j], acc[i][j]);
            if (wave_row == 0) {
                const int row_inj = 256 + sub_lane;
                uint4 cv[2] = {s_a[row_inj][swz4(row_inj, kh * 2 + 0)], s_a[row_inj][swz4(row_inj, kh * 2 + 1)]};
                v16h a_inj;
                __builtin_memcpy(&a_inj, cv, 32);
                acc_inj[0] = wmma_f16(a_inj, b_f[0], acc_inj[0]);
                acc_inj[1] = wmma_f16(a_inj, b_f[1], acc_inj[1]);
            }
        }
        sync_lds();
    }

    float* tile_scratch = reinterpret_cast<float*>(lds) + wave_id * 16 * kOutStride;
#pragma unroll
    for (int i = 0; i < kWR; i += 2) {
#pragma unroll
        for (int j = 0; j < kWT; ++j) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                tile_scratch[sub_lane * kOutStride + 2 * l + half_id] = acc[i][j][l];
                tile_scratch[sub_lane * kOutStride + 16 + 2 * l + half_id] = acc[i + 1][j][l];
            }
#if F16W_DEV_GFX11
            __builtin_amdgcn_wave_barrier();
#endif
            const int r0 = (wave_row * kWR + i) * 16;
            const int tok_l = lane_id >> 1;
            const int row_l = (lane_id & 1) * 16;
            const int tok = t_block + (wave_tok * kWT + j) * 16 + tok_l;
            if (tok < rows) {
                const float* src = tile_scratch + tok_l * kOutStride + row_l;
                uint4 out_h[2];
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    __half2 hs[4];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float x0 = src[q * 8 + p * 2 + 0] * 0.25f;
                        const float x1 = src[q * 8 + p * 2 + 1] * 0.25f;
                        const float y0 = fminf(fmaxf(x0 * sigmoid_f(x0), -kHalfMax), kHalfMax);
                        const float y1 = fminf(fmaxf(x1 * sigmoid_f(x1), -kHalfMax), kHalfMax);
                        hs[p] = __floats2half2_rn(y0, y1);
                    }
                    __builtin_memcpy(&out_h[q], hs, 16);
                }
                uint4* dst = reinterpret_cast<uint4*>(
                    out_lo_f16 + static_cast<size_t>(tok) * 256u + r0 + row_l);
                dst[0] = out_h[0];
                dst[1] = out_h[1];
            }
#if F16W_DEV_GFX11
            __builtin_amdgcn_wave_barrier();
#endif
        }
    }

    if (wave_row == 0 && out_inj) {
#pragma unroll
        for (int j = 0; j < kWT; ++j) {
            const int tok = t_block + (wave_tok * kWT + j) * 16 + sub_lane;
            if (tok < rows) {
                out_inj[static_cast<size_t>(tok) * 4u + 0 + half_id] = acc_inj[j][0];
                out_inj[static_cast<size_t>(tok) * 4u + 2 + half_id] = acc_inj[j][1];
            }
        }
    }
}

// =================================================================================================
// Kernel 1C: 2D-Blocked Coalesced Fused GR Down+Inject (Q8_0, 256 lo + 4 inject, K % 64 == 0)
// Tile: BM=64 rows x BN=128 tokens x BK=2 (64 K-elems = 128 B = 1 full RDNA3 GL0 cache line/token!).
//   - 8 consecutive threads load 128 contiguous bytes of ONE token -> 4 tokens/wave -> ZERO 16 KiB
//     cache-set thrashing in 8-way GL0!
//   - 4 consecutive threads load 2 adjacent Q8_0 blocks (68 contiguous bytes) of ONE weight row,
//     2 threads/block half-decode -> 4x weight coalescing & 2x less dequant ALU!
//   - kRowGroup=5 launches all 5 M-tiles (4 lo + 1 inject) of each token tile together so they
//     share the 128-token slice of X in GL2/MALL (single DRAM read of X!).
//   - 24 KiB LDS (8 KiB s_a + 16 KiB s_b) + swz8 bank-conflict-free layout -> 2 blocks/CU (80 CTAs = 1 wave)!
// =================================================================================================
template <bool STAGGER>
__launch_bounds__(256, 2) __global__
void hip_f16_wmma_hc_down_inject_2d_kernel(const uint8_t* __restrict__ w_bytes,
                                           const __half* __restrict__ x_f16,
                                           __half* __restrict__ out_lo_f16,
                                           float* __restrict__ out_inj,
                                           int k_i, int x_stride, int rows) {
    constexpr int kBM = 64;
    constexpr int kBN = 128;
    constexpr int kBK = 2;
    constexpr int kWN = 4;
    constexpr int kWR = 2;          // 32 rows/wave
    constexpr int kWT = 2;          // 32 tokens/wave
    constexpr int kOutStride = 36;  // 32 floats + 4 pad (8 * 16 * 36 * 4 = 18,432 B <= 24,576 B)
    constexpr size_t kSaBytes = static_cast<size_t>(kBM * 8) * sizeof(uint4);   // 8,192 B
    constexpr size_t kSbBytes = static_cast<size_t>(kBN * 8) * sizeof(uint4);   // 16,384 B
    constexpr size_t kStageBytes = kSaBytes + kSbBytes;                          // 24,576 B

    __shared__ __attribute__((aligned(16))) uint8_t lds[kStageBytes];
    auto* s_a = reinterpret_cast<uint4(*)[8]>(lds);
    auto* s_b = reinterpret_cast<uint4(*)[8]>(lds + kSaBytes);

    const unsigned gtok = raster_group_tokens(rows, 260, k_i, 34u);
    const RasterTile rt = grouped_raster_tile<kBN, 5>(gtok);
    const int r_tile = static_cast<int>(rt.row_tile);
    const int r_block = r_tile * kBM;
    const int t_block = static_cast<int>(rt.tok_tile) * kBN;
    if (t_block >= rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id = lane_id >> 4;
    const int num_kb = k_i >> 5;
    const size_t row_bytes = static_cast<size_t>(num_kb) * kQ8_0BlockBytes;

    // Coalesced X (B) addressing: 8 consecutive threads load 128 contiguous bytes (BK=2 K-blocks) of 1 token.
    // 4 passes x 32 tokens = 128 tokens, touching only 4 tokens per wave (zero 16 KiB GL0 set thrashing!).
    const int b_tok0 = tid >> 3;  // 0..31
    const int b_c8 = tid & 7;     // 0..7 (8 halves = 16 B per thread)
    const __half* b_ptr[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int t = t_block + p * 32 + b_tok0;
        b_ptr[p] = (t < rows) ? (x_f16 + static_cast<size_t>(t) * static_cast<size_t>(x_stride) + b_c8 * 8) : nullptr;
    }

    // Stagger K start across token tiles when unpadded power-of-2 stride causes DRAM/MALL channel collision.
    const int kb_off = STAGGER ? (static_cast<int>(rt.tok_tile * 18u) % num_kb) & ~1 : 0;
    auto map_kb0 = [&](int step) -> int {
        if constexpr (STAGGER) {
            const int k = step + kb_off;
            return (k >= num_kb) ? (k - num_kb) : k;
        }
        return step;
    };

    using v4u = unsigned int __attribute__((ext_vector_type(4)));
    v4u b_reg[4];

    // Weight (A) addressing: 4 consecutive threads load 2 adjacent Q8_0 blocks (68 contiguous bytes) of 1 row.
    const int a_row = tid >> 2;         // 0..63
    const int a_kk = (tid >> 1) & 1;    // 0..1
    const int a_half = tid & 1;         // 0..1 (codes 0..15 or 16..31)
    const int a_c8_base = a_kk * 4 + a_half * 2;
    const __half2 magic = __floats2half2_rn(-1152.0f, -1152.0f);
    const __half2 zero2 = __floats2half2_rn(0.0f, 0.0f);

    if (r_tile == 4) {
        // Inject tile: only 4 rows (256..259); all 8 waves split the 8 token tiles (16 tokens/wave)!
        if (tid < 12 * 8) {
            s_a[4 + (tid >> 3)][tid & 7] = make_uint4(0u, 0u, 0u, 0u);
        }
        const bool a_live = (tid < 16);
        GPtr a_ptr = a_live ? (GPtr)(w_bytes + static_cast<size_t>(256 + a_row) * row_bytes) : nullptr;
        uint16_t a_d = 0u;
        uint4 a_c = make_uint4(0u, 0u, 0u, 0u);

        auto fetch_inj = [&](int step) {
            const int kb0 = map_kb0(step);
            if (a_live) {
                GPtr blk = a_ptr + static_cast<size_t>(kb0 + a_kk) * kQ8_0BlockBytes;
                a_d = *reinterpret_cast<GPtr16>(blk);
                a_c = ld_g128a2(blk + 2 + a_half * 16);
            }
            const size_t koff = static_cast<size_t>(kb0) * 32u;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                b_reg[p] = b_ptr[p] ? __builtin_bit_cast(v4u, *reinterpret_cast<const uint4*>(b_ptr[p] + koff))
                                    : v4u{0u, 0u, 0u, 0u};
            }
        };

        auto commit_inj = [&]() {
            if (a_live) {
                const uint32_t ws[4] = {a_c.x, a_c.y, a_c.z, a_c.w};
                const __half2 scale2 = __half2half2(__builtin_bit_cast(__half, a_d));
                __half2 h[8];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    codes_to_halves(ws[i] ^ 0x80808080u, magic, scale2, zero2, h[2 * i], h[2 * i + 1]);
                uint4 v0, v1;
                __builtin_memcpy(&v0, &h[0], 16);
                __builtin_memcpy(&v1, &h[4], 16);
                s_a[a_row][swz8(a_row, a_c8_base + 0)] = v0;
                s_a[a_row][swz8(a_row, a_c8_base + 1)] = v1;
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int bt = p * 32 + b_tok0;
                s_b[bt][swz8(bt, b_c8)] = __builtin_bit_cast(uint4, b_reg[p]);
            }
        };

        v8f acc_inj = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const int tr = wave_id * 16 + sub_lane;
        fetch_inj(0);
        for (int step = 0; step < num_kb; step += kBK) {
            commit_inj();
            sync_lds();
            if (step + kBK < num_kb) fetch_inj(step + kBK);
#if F16W_DEV_GFX11
            __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
            for (int kh4 = 0; kh4 < 4; ++kh4) {
                uint4 cv[2] = {s_a[sub_lane][swz8(sub_lane, kh4 * 2 + 0)],
                               s_a[sub_lane][swz8(sub_lane, kh4 * 2 + 1)]};
                uint4 bv[2] = {s_b[tr][swz8(tr, kh4 * 2 + 0)],
                               s_b[tr][swz8(tr, kh4 * 2 + 1)]};
                v16h a_f, b_f;
                __builtin_memcpy(&a_f, cv, 32);
                __builtin_memcpy(&b_f, bv, 32);
                acc_inj = wmma_f16(a_f, b_f, acc_inj);
            }
            sync_lds();
        }

        const int tok = t_block + wave_id * 16 + sub_lane;
        if (tok < rows) {
            out_inj[static_cast<size_t>(tok) * 4u + 0 + half_id] = acc_inj[0];
            out_inj[static_cast<size_t>(tok) * 4u + 2 + half_id] = acc_inj[1];
        }
        return;
    }

    // Main lo tile (r_tile = 0..3 -> 64 rows x 128 tokens)
    const int wave_row = wave_id / kWN;  // 0..1
    const int wave_tok = wave_id % kWN;  // 0..3
    GPtr a_ptr = (GPtr)(w_bytes + static_cast<size_t>(r_block + a_row) * row_bytes);
    uint16_t a_d;
    uint4 a_c;

    auto fetch_stage = [&](int step) {
        const int kb0 = map_kb0(step);
        GPtr blk = a_ptr + static_cast<size_t>(kb0 + a_kk) * kQ8_0BlockBytes;
        a_d = *reinterpret_cast<GPtr16>(blk);
        a_c = ld_g128a2(blk + 2 + a_half * 16);
        const size_t koff = static_cast<size_t>(kb0) * 32u;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            b_reg[p] = b_ptr[p] ? __builtin_bit_cast(v4u, *reinterpret_cast<const uint4*>(b_ptr[p] + koff))
                                : v4u{0u, 0u, 0u, 0u};
        }
    };

    auto commit_stage = [&]() {
        const uint32_t ws[4] = {a_c.x, a_c.y, a_c.z, a_c.w};
        const __half2 scale2 = __half2half2(__builtin_bit_cast(__half, a_d));
        __half2 h[8];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            codes_to_halves(ws[i] ^ 0x80808080u, magic, scale2, zero2, h[2 * i], h[2 * i + 1]);
        uint4 v0, v1;
        __builtin_memcpy(&v0, &h[0], 16);
        __builtin_memcpy(&v1, &h[4], 16);
        s_a[a_row][swz8(a_row, a_c8_base + 0)] = v0;
        s_a[a_row][swz8(a_row, a_c8_base + 1)] = v1;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int bt = p * 32 + b_tok0;
            s_b[bt][swz8(bt, b_c8)] = __builtin_bit_cast(uint4, b_reg[p]);
        }
    };

    v8f acc[kWR][kWT];
#pragma unroll
    for (int i = 0; i < kWR; ++i)
#pragma unroll
        for (int j = 0; j < kWT; ++j) acc[i][j] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetch_stage(0);
    for (int step = 0; step < num_kb; step += kBK) {
        commit_stage();
        sync_lds();
        if (step + kBK < num_kb) fetch_stage(step + kBK);
#if F16W_DEV_GFX11
        __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
        for (int kh4 = 0; kh4 < 4; ++kh4) {
#if F16W_DEV_GFX11
            __builtin_amdgcn_sched_barrier(0);
#endif
            v16h a_f[kWR];
#pragma unroll
            for (int i = 0; i < kWR; ++i) {
                const int row = (wave_row * kWR + i) * 16 + sub_lane;
                uint4 cv[2] = {s_a[row][swz8(row, kh4 * 2 + 0)], s_a[row][swz8(row, kh4 * 2 + 1)]};
                __builtin_memcpy(&a_f[i], cv, 32);
            }
            v16h b_f[kWT];
#pragma unroll
            for (int j = 0; j < kWT; ++j) {
                const int tr = (wave_tok * kWT + j) * 16 + sub_lane;
                uint4 bv[2] = {s_b[tr][swz8(tr, kh4 * 2 + 0)], s_b[tr][swz8(tr, kh4 * 2 + 1)]};
                __builtin_memcpy(&b_f[j], bv, 32);
            }
#pragma unroll
            for (int j = 0; j < kWT; ++j)
#pragma unroll
                for (int i = 0; i < kWR; ++i)
                    acc[i][j] = wmma_f16(a_f[i], b_f[j], acc[i][j]);
        }
        sync_lds();
    }

    // Coalesced per-wave LDS transpose epilogue -> 0.25f * x -> SiLU -> clamp -> F16 uint4 store.
    float* tile_scratch = reinterpret_cast<float*>(lds) + wave_id * 16 * kOutStride;
#pragma unroll
    for (int j = 0; j < kWT; ++j) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            tile_scratch[sub_lane * kOutStride + 2 * l + half_id] = acc[0][j][l];
            tile_scratch[sub_lane * kOutStride + 16 + 2 * l + half_id] = acc[1][j][l];
        }
#if F16W_DEV_GFX11
        __builtin_amdgcn_wave_barrier();
#endif
        const int r0 = r_block + wave_row * 32;
        const int tok_l = lane_id >> 1;
        const int row_l = (lane_id & 1) * 16;
        const int tok = t_block + (wave_tok * kWT + j) * 16 + tok_l;
        if (tok < rows) {
            const float* src = tile_scratch + tok_l * kOutStride + row_l;
            uint4 out_h[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                __half2 hs[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float x0 = src[q * 8 + p * 2 + 0] * 0.25f;
                    const float x1 = src[q * 8 + p * 2 + 1] * 0.25f;
                    const float y0 = fminf(fmaxf(x0 * sigmoid_f(x0), -kHalfMax), kHalfMax);
                    const float y1 = fminf(fmaxf(x1 * sigmoid_f(x1), -kHalfMax), kHalfMax);
                    hs[p] = __floats2half2_rn(y0, y1);
                }
                __builtin_memcpy(&out_h[q], hs, 16);
            }
            uint4* dst = reinterpret_cast<uint4*>(
                out_lo_f16 + static_cast<size_t>(tok) * 256u + r0 + row_l);
            dst[0] = out_h[0];
            dst[1] = out_h[1];
        }
#if F16W_DEV_GFX11
        __builtin_amdgcn_wave_barrier();
#endif
    }
}

// =================================================================================================
// Kernel 2: Fused GR Up + Sigmoid Gate + 4-Stream Mean (Q8_0, hc=4, hc_lr=256)
// Grid: (ceil(n_embd / 128), ceil(rows / 64)). 256 threads = 8 waves (16 dims/wave x 64 tokens).
// Loads all 64 x 256 F16 `lo` ONCE into 32 KiB LDS (zero re-reads across the 4 streams!),
// uses half-decode + swap_halves for Q8_0 W_up, writes coalesced FP32 out_mixed + optional FP16.
// =================================================================================================
template <bool GR_XN_F16>
__launch_bounds__(256, 2) __global__
void hip_f16_wmma_gr_up_gate_mean_q8_kernel(const uint8_t* __restrict__ w_up,
                                            int n_embd,
                                            const __half* __restrict__ lo_f16,
                                            const void* __restrict__ gr_xn,
                                            int xn_stride,
                                            float* __restrict__ out_mixed,
                                            __half* __restrict__ out_f16,
                                            int out_f16_stride,
                                            int rows) {
    constexpr int BM = 128;  // 8 waves x 16 dims
    constexpr int BN = 64;   // 4 token tiles of 16 (512 CTAs: 2x weight reuse vs BN=32, 0 extra barriers!)
    constexpr int kTokTiles = BN / 16;  // 4
    constexpr int kNumKb = 8;           // K = 256 = 8 Q8_0 blocks

    // s_lo: [8 K32 blocks][64 tokens][4 uint4] = 8 * 64 * 64 = 32,768 B (fits 2 blocks/WGP in 64 KiB!)
    __shared__ __attribute__((aligned(16))) uint4 s_lo[kNumKb][BN][4];

    const int d0 = static_cast<int>(blockIdx.x) * BM;
    const int row0 = static_cast<int>(blockIdx.y) * BN;
    const int ntok = min(BN, rows - row0);
    if (ntok <= 0) return;
    const int live_tok_tiles = (ntok + 15) >> 4;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id = lane_id >> 4;
    const int f_c = half_id ^ (sub_lane & 1);  // RDNA3.5 half-decode selector

    // Load entire [ntok, 256] F16 lo ONCE into s_lo: 64 * 8 = 512 K32 blocks -> 2 per thread.
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int u = p * 256 + tid;
        const int t = u >> 3;
        const int kb = u & 7;
        if (t < ntok) {
            const uint4* src = reinterpret_cast<const uint4*>(
                lo_f16 + static_cast<size_t>(row0 + t) * 256u + static_cast<size_t>(kb) * 32u);
#pragma unroll
            for (int c = 0; c < 4; ++c) s_lo[kb][t][swz4(t, c)] = src[c];
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) s_lo[kb][t][swz4(t, c)] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    sync_lds();

    const int d_local = wave_id * 16 + sub_lane;
    const int d_abs = d0 + d_local;
    const bool d_live = d_abs < n_embd;
    const size_t row_bytes = static_cast<size_t>(kNumKb) * kQ8_0BlockBytes;

    v8f out_acc[kTokTiles];
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j)
        out_acc[j] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const __half2 magic = __floats2half2_rn(-1152.0f, -1152.0f);
    const __half2 zero2 = __floats2half2_rn(0.0f, 0.0f);

    uint16_t wd[kNumKb];
    uint4 wc[kNumKb];
    auto stream_row_ptr = [&](int c) -> GPtr {
        const size_t w_idx = static_cast<size_t>(c) * static_cast<size_t>(n_embd) +
                             static_cast<size_t>(d_live ? d_abs : n_embd - 1);
        return (GPtr)(w_up + w_idx * row_bytes);
    };
    {
        GPtr wr0 = stream_row_ptr(0);
#pragma unroll
        for (int kb = 0; kb < kNumKb; ++kb) {
            GPtr blk = wr0 + static_cast<size_t>(kb) * kQ8_0BlockBytes;
            wd[kb] = d_live ? *reinterpret_cast<GPtr16>(blk) : 0u;
            wc[kb] = ld_g128a2(blk + 2 + 16 * f_c);
        }
    }

#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        GPtr wr_next = (c + 1 < 4) ? stream_row_ptr(c + 1) : nullptr;
        v8f gate_acc[kTokTiles];
#pragma unroll
        for (int j = 0; j < kTokTiles; ++j)
            gate_acc[j] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
        for (int kb = 0; kb < kNumKb; ++kb) {
            const uint16_t cur_d = wd[kb];
            const uint4 cur_c = wc[kb];
            if (wr_next) {
                GPtr blk = wr_next + static_cast<size_t>(kb) * kQ8_0BlockBytes;
                wd[kb] = d_live ? *reinterpret_cast<GPtr16>(blk) : 0u;
                wc[kb] = ld_g128a2(blk + 2 + 16 * f_c);
            }
            const uint32_t ws[4] = {cur_c.x, cur_c.y, cur_c.z, cur_c.w};
            const __half2 scale2 = __half2half2(__builtin_bit_cast(__half, cur_d));
            __half2 h[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                codes_to_halves(ws[i] ^ 0x80808080u, magic, scale2, zero2, h[2 * i], h[2 * i + 1]);
            }
            v8u own, peer;
            __builtin_memcpy(&own, &h[0], 32);
#pragma unroll
            for (int q = 0; q < 8; ++q) peer[q] = swap_halves(own[q]);
            const v16h a_lo = __builtin_bit_cast(v16h, own);
            const v16h a_hi = __builtin_bit_cast(v16h, peer);
#pragma unroll
            for (int j = 0; j < kTokTiles; ++j) {
                if (j >= live_tok_tiles) continue;
                const int tr = j * 16 + sub_lane;
                uint4 bv[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) bv[q] = s_lo[kb][tr][swz4(tr, q)];
                v16h b_lo, b_hi;
                __builtin_memcpy(&b_lo, &bv[0], 32);
                __builtin_memcpy(&b_hi, &bv[2], 32);
                gate_acc[j] = wmma_f16(a_lo, b_lo, gate_acc[j]);
                gate_acc[j] = wmma_f16(a_hi, b_hi, gate_acc[j]);
            }
        }

        const bool fast_vec16 = (d0 + wave_id * 16 + 16 <= n_embd) &&
                                ((reinterpret_cast<uintptr_t>(gr_xn) & 15u) == 0u) &&
                                ((xn_stride & 7) == 0) && ((n_embd & 7) == 0);
#pragma unroll
        for (int j = 0; j < kTokTiles; ++j) {
            const int tok = row0 + j * 16 + sub_lane;
            if (tok >= rows) continue;
            const size_t x_off = static_cast<size_t>(tok) * static_cast<size_t>(xn_stride) +
                                 static_cast<size_t>(c) * static_cast<size_t>(n_embd) +
                                 static_cast<size_t>(d0 + wave_id * 16);
            if constexpr (GR_XN_F16) {
                if (fast_vec16) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                        static_cast<const __half*>(gr_xn) + x_off + half_id * 8));
                    const uint32_t own[4] = {raw.x, raw.y, raw.z, raw.w};
                    uint32_t peer[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) peer[q] = swap_halves(own[q]);
                    const uint32_t lo_w[4] = {
                        half_id == 0 ? own[0] : peer[0], half_id == 0 ? own[1] : peer[1],
                        half_id == 0 ? own[2] : peer[2], half_id == 0 ? own[3] : peer[3]
                    };
                    const uint32_t hi_w[4] = {
                        half_id == 0 ? peer[0] : own[0], half_id == 0 ? peer[1] : own[1],
                        half_id == 0 ? peer[2] : own[2], half_id == 0 ? peer[3] : own[3]
                    };
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 f0 = __half22float2(__builtin_bit_cast(__half2, lo_w[q]));
                        const float2 f1 = __half22float2(__builtin_bit_cast(__half2, hi_w[q]));
                        const float x0 = (half_id == 0) ? f0.x : f0.y;
                        const float x1 = (half_id == 0) ? f1.x : f1.y;
                        out_acc[j][q]     = fmaf(x0, sigmoid_f(gate_acc[j][q]),     out_acc[j][q]);
                        out_acc[j][q + 4] = fmaf(x1, sigmoid_f(gate_acc[j][q + 4]), out_acc[j][q + 4]);
                    }
                    continue;
                }
            }
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int dl = 2 * l + half_id;
                if (d0 + wave_id * 16 + dl < n_embd) {
                    float xv;
                    if constexpr (GR_XN_F16) {
                        xv = __half2float(__ldg(static_cast<const __half*>(gr_xn) + x_off + dl));
                    } else {
                        xv = __ldg(static_cast<const float*>(gr_xn) + x_off + dl);
                    }
                    out_acc[j][l] = fmaf(xv, sigmoid_f(gate_acc[j][l]), out_acc[j][l]);
                }
            }
        }
    }

    // Reuse s_lo as coalesced epilogue transpose buffer (32 tokens x 2 passes -> keeps VGPRs at 172!)
    sync_lds();
    float* s_epi = reinterpret_cast<float*>(s_lo);
    constexpr int kEpiStr = BM + 4;  // 132 floats
    for (int half_t = 0; half_t < 2; ++half_t) {
        const int j0 = half_t * 2;
        const int tok_base = row0 + j0 * 16;
        if (tok_base >= rows) break;
        const int n_t = min(32, rows - tok_base);
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int lt = jj * 16 + sub_lane;
            if (lt < n_t) {
                float* dst_r = s_epi + lt * kEpiStr + wave_id * 16;
#pragma unroll
                for (int l = 0; l < 8; ++l) dst_r[2 * l + half_id] = out_acc[j0 + jj][l] * 0.25f;
            }
        }
        sync_lds();
        // 32 tokens x 128 floats = 4096 floats = 1024 float4 -> 4 per thread
        const bool aligned = ((n_embd & 3) == 0) && (d0 + BM <= n_embd);
        if (aligned) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx = p * 256 + tid;
                const int lt = idx >> 5;
                const int c4 = idx & 31;
                if (lt < n_t) {
                    const float4 v = *reinterpret_cast<const float4*>(s_epi + lt * kEpiStr + c4 * 4);
                    const size_t goff = static_cast<size_t>(tok_base + lt) * static_cast<size_t>(n_embd) +
                                        static_cast<size_t>(d0 + c4 * 4);
                    if (out_mixed) *reinterpret_cast<float4*>(out_mixed + goff) = v;
                    if (out_f16) {
                        const size_t hoff = static_cast<size_t>(tok_base + lt) * static_cast<size_t>(out_f16_stride) +
                                            static_cast<size_t>(d0 + c4 * 4);
                        const __half2 h0 = __floats2half2_rn(fminf(fmaxf(v.x, -kHalfMax), kHalfMax),
                                                             fminf(fmaxf(v.y, -kHalfMax), kHalfMax));
                        const __half2 h1 = __floats2half2_rn(fminf(fmaxf(v.z, -kHalfMax), kHalfMax),
                                                             fminf(fmaxf(v.w, -kHalfMax), kHalfMax));
                        *reinterpret_cast<uint2*>(out_f16 + hoff) =
                            make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
                    }
                }
            }
        } else {
            for (int idx = tid; idx < n_t * BM; idx += 256) {
                const int lt = idx / BM;
                const int col = idx % BM;
                if (d0 + col < n_embd) {
                    const float v = s_epi[lt * kEpiStr + col];
                    const size_t goff = static_cast<size_t>(tok_base + lt) * static_cast<size_t>(n_embd) +
                                        static_cast<size_t>(d0 + col);
                    if (out_mixed) out_mixed[goff] = v;
                    if (out_f16) {
                        const size_t hoff = static_cast<size_t>(tok_base + lt) * static_cast<size_t>(out_f16_stride) +
                                            static_cast<size_t>(d0 + col);
                        out_f16[hoff] = __float2half(fminf(fmaxf(v, -kHalfMax), kHalfMax));
                    }
                }
            }
        }
        if (half_t == 0) sync_lds();
    }
}

// =================================================================================================
// Kernel 3: Paired Routed MoE Gate + Up + SwiGLU (+ clamp) -> F16 (Q4_K=12, Q5_K=13, Q8_0=8)
// Grid: (ceil(n_ff / 64), n_tiles). 1 launch across ALL cached active experts!
// =================================================================================================
template <int T>
__launch_bounds__(256, 2) __global__
void hip_f16_wmma_moe_pair_kernel(const uint8_t* __restrict__ slot0,
                                  const int64_t* __restrict__ slot_at,
                                  size_t up_off,
                                  const __half* __restrict__ x_f16,
                                  const uint32_t* __restrict__ tiles,
                                  const int32_t* __restrict__ bounds,
                                  const int32_t* __restrict__ rows_in,
                                  __half* __restrict__ out_f16,
                                  int m_i, int k_i, int x_stride_h, float clamp_limit) {
    constexpr int BN = 128;
    constexpr int BK = 2;
    constexpr int kTokTiles = BN / 16;  // 8
    constexpr int kRows = 64;           // 8 waves x 8 gate/up pairs
    constexpr bool kQ8  = (T == 8);
    constexpr bool kQ5K = (T == 13);
    constexpr size_t kBlockBytes = kQ8 ? kQ8_0BlockBytes : (kQ5K ? kQ5KBlockBytes : kQ4KBlockBytes);
    // Exact 16,384 B LDS (swz8 s_act[128][8] uint4 == 128x64 half epilogue) -> 4 CTAs/WGP on gfx1151!
    constexpr size_t kLdsBytes = static_cast<size_t>(BN * 8) * sizeof(uint4);  // 16,384 B exact
    __shared__ __attribute__((aligned(16))) uint8_t lds[kLdsBytes];
    auto* s_act = reinterpret_cast<uint4(*)[8]>(lds);

    const uint32_t tile = tiles[blockIdx.y];
    const int g_idx = static_cast<int>(tile & 0xFFFFu);
    const int t_local = static_cast<int>(tile >> 16) * BN;
    const int bucket_begin = bounds[g_idx];
    const int bucket_rows = bounds[g_idx + 1] - bucket_begin;
    const int live_tok_tiles = min(kTokTiles, (bucket_rows - t_local + 15) >> 4);
    if (live_tok_tiles <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id = lane_id >> 4;
    const int r_block = static_cast<int>(blockIdx.x) * kRows;

    // Rows 0..7 = gate, rows 8..15 = matching up!
    const int row = r_block + wave_id * 8 + (sub_lane & 7);
    const bool row_live = row < m_i;
    const int f_c = half_id ^ (sub_lane & 1);
    const size_t row_bytes = kQ8 ? static_cast<size_t>(k_i >> 5) * kBlockBytes
                                 : static_cast<size_t>(k_i >> 8) * kBlockBytes;
    const uint8_t* exp_base = slot0 + slot_at[g_idx];
    const uint8_t* w_base = (sub_lane < 8) ? exp_base : (exp_base + up_off);
    GPtr w_row = (GPtr)(w_base + static_cast<size_t>(row_live ? row : m_i - 1) * row_bytes);

    constexpr int kActFetch = BN * BK * 4 / 256;  // 4
    const __half* a_src[kActFetch];
    const int a_t0 = tid >> 3;
    const int a_sub = tid & 7;
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
        const int t = a_t0 + i * 32;
        const int c_row = t_local + t;
        const int32_t src = (c_row < bucket_rows) ? rows_in[bucket_begin + c_row] : -1;
        a_src[i] = (src >= 0) ? (x_f16 + static_cast<size_t>(src) * static_cast<size_t>(x_stride_h) + a_sub * 8) : nullptr;
    }

    uint4 a_data[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) a_data[i] = make_uint4(0u, 0u, 0u, 0u);

    v8f acc[kTokTiles];
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j)
        acc[j] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if constexpr (kQ8) {
        const int num_kb = k_i >> 5;
        uint16_t wd[2][BK];
        uint4 wc[2][BK];
        auto fetch_q8 = [&]<int S>(int kb0) {
#pragma unroll
            for (int b = 0; b < BK; ++b) {
                GPtr blk = w_row + static_cast<size_t>(kb0 + b) * kQ8_0BlockBytes;
                wd[S][b] = row_live ? *reinterpret_cast<GPtr16>(blk) : 0u;
                wc[S][b] = ld_g128a2(blk + 2 + 16 * f_c);
            }
#pragma unroll
            for (int i = 0; i < kActFetch; ++i) {
                if (a_src[i]) a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + kb0 * 32);
            }
        };
        const __half2 magic = __floats2half2_rn(-1152.0f, -1152.0f);
        const __half2 zero2 = __floats2half2_rn(0.0f, 0.0f);
        auto step_q8 = [&]<int Cur>(int kb0) {
            constexpr int Nxt = Cur ^ 1;
#pragma unroll
            for (int i = 0; i < kActFetch; ++i) {
                const int bt = a_t0 + i * 32;
                s_act[bt][swz8(bt, a_sub)] = a_data[i];
            }
            sync_lds();
            if (kb0 + BK < num_kb) fetch_q8.template operator()<Nxt>(kb0 + BK);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int kb = 0; kb < BK; ++kb) {
                const uint32_t ws[4] = {wc[Cur][kb].x, wc[Cur][kb].y, wc[Cur][kb].z, wc[Cur][kb].w};
                const __half2 scale2 = __half2half2(__builtin_bit_cast(__half, wd[Cur][kb]));
                __half2 h[8];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    codes_to_halves(ws[i] ^ 0x80808080u, magic, scale2, zero2, h[2 * i], h[2 * i + 1]);
                v8u own, peer;
                __builtin_memcpy(&own, &h[0], 32);
#pragma unroll
                for (int q = 0; q < 8; ++q) peer[q] = swap_halves(own[q]);
                const v16h a_lo = __builtin_bit_cast(v16h, own);
                const v16h a_hi = __builtin_bit_cast(v16h, peer);
#pragma unroll
                for (int j = 0; j < kTokTiles; ++j) {
                    asm volatile("" ::: "memory");
                    if (j >= live_tok_tiles) continue;
                    const int bt = j * 16 + sub_lane;
                    uint4 b[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) b[q] = s_act[bt][swz8(bt, kb * 4 + q)];
                    v16h b_lo, b_hi;
                    __builtin_memcpy(&b_lo, &b[0], 32);
                    __builtin_memcpy(&b_hi, &b[2], 32);
                    acc[j] = wmma_f16(a_lo, b_lo, acc[j]);
                    acc[j] = wmma_f16(a_hi, b_hi, acc[j]);
                }
            }
            sync_lds();
        };
        fetch_q8.template operator()<0>(0);
        for (int kb0 = 0; kb0 < num_kb; kb0 += 2 * BK) {
            step_q8.template operator()<0>(kb0);
            if (kb0 + BK < num_kb) step_q8.template operator()<1>(kb0 + BK);
        }
    } else {
        // Q4_K (12) and Q5_K (13): 256-value superblock = 4 stages of G=0..3 (BK=2 K32 blocks/stage).
        const int num_sb = k_i >> 8;
        uint4 raw_header, raw_codes[4], raw_qh[2];
        uint4 header = make_uint4(0u, 0u, 0u, 0u), codes[4], qh[2];
        uint32_t own_scale = 0u, own_high = 0u;

        auto fetch_stage = [&]<int G>(int sb) {
            if constexpr (G == 0) {
                GPtr128 chunks = reinterpret_cast<GPtr128>(w_row + static_cast<size_t>(sb) * kBlockBytes);
                constexpr int kCodeChunk = kQ5K ? 3 : 1;
                raw_header = chunks[0];
                if constexpr (kQ5K) {
                    raw_qh[0] = chunks[1];
                    raw_qh[1] = chunks[2];
                }
#pragma unroll
                for (int g = 0; g < 4; ++g) raw_codes[g] = chunks[kCodeChunk + g * 2 + f_c];
            }
            const int kb0 = sb * 8 + G * 2;
#pragma unroll
            for (int i = 0; i < kActFetch; ++i) {
                if (a_src[i]) a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + kb0 * 32);
            }
        };

        auto commit_stage = [&]<int G>() {
            if constexpr (G == 0) {
                header = raw_header;
#pragma unroll
                for (int g = 0; g < 4; ++g) codes[g] = raw_codes[g];
                if constexpr (kQ5K) {
                    qh[0] = raw_qh[0];
                    qh[1] = raw_qh[1];
                }
            }
            const int sb32 = 2 * G + f_c;
            const uint32_t shift = 8u * (static_cast<uint32_t>(sb32) & 3u);
            const uint32_t scale_byte = header.y >> shift;
            const uint32_t min_byte = header.z >> shift;
            uint32_t sc, mn;
            if (sb32 < 4) {
                sc = scale_byte & 0x3Fu;
                mn = min_byte & 0x3Fu;
            } else {
                const uint32_t packed = header.w >> shift;
                sc = (packed & 0x0Fu) | ((scale_byte & 0xC0u) >> 2u);
                mn = ((packed >> 4u) & 0x0Fu) | ((min_byte & 0xC0u) >> 2u);
            }
            const __half2 dm = __builtin_bit_cast(__half2, header.x);
            const float scale = row_live ? __low2float(dm) * static_cast<float>(sc) : 0.0f;
            const float offset = row_live ? __high2float(dm) * static_cast<float>(mn) : 0.0f;
            own_scale = __builtin_bit_cast(uint32_t, __floats2half2_rn(scale, -offset));
            if constexpr (kQ5K) {
                const uint32_t q[8] = {qh[0].x, qh[0].y, qh[0].z, qh[0].w, qh[1].x, qh[1].y, qh[1].z, qh[1].w};
                uint32_t high = 0u;
#pragma unroll
                for (int i = 0; i < 8; ++i) high |= gather_bit(q[i], sb32) << (4 * i);
                own_high = high;
            }
#pragma unroll
            for (int i = 0; i < kActFetch; ++i) {
                const int bt = a_t0 + i * 32;
                s_act[bt][swz8(bt, a_sub)] = a_data[i];
            }
        };

        const __half2 magic = __floats2half2_rn(-1024.0f, -1024.0f);
        auto compute_stage = [&]<int G>() {
            const uint4 c = codes[G];
            const uint32_t words[4] = {c.x, c.y, c.z, c.w};
            const uint32_t peer_scale = swap_halves(own_scale);
            const uint32_t peer_high = kQ5K ? swap_halves(own_high) : 0u;
#pragma unroll
            for (int kb = 0; kb < BK; ++kb) {
                const __half2 sb2 = __builtin_bit_cast(__half2, f_c == kb ? own_scale : peer_scale);
                const __half2 scale2 = __low2half2(sb2);
                const __half2 bias2 = __high2half2(sb2);
                const uint32_t high = kQ5K ? ((f_c == kb ? own_high : peer_high) >> (16u * f_c)) : 0u;
                __half2 h[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t nib = (words[i] >> (4u * kb)) & 0x0F0F0F0Fu;
                    if constexpr (kQ5K) nib |= spread_high_bits((high >> (4 * i)) & 0xFu);
                    codes_to_halves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
                }
                v8u own, peer;
                __builtin_memcpy(&own, &h[0], 32);
#pragma unroll
                for (int i = 0; i < 8; ++i) peer[i] = swap_halves(own[i]);
                const v16h a_lo = __builtin_bit_cast(v16h, own);
                const v16h a_hi = __builtin_bit_cast(v16h, peer);
#pragma unroll
                for (int j = 0; j < kTokTiles; ++j) {
                    asm volatile("" ::: "memory");
                    if (j >= live_tok_tiles) continue;
                    const int bt = j * 16 + sub_lane;
                    uint4 b[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) b[q] = s_act[bt][swz8(bt, kb * 4 + q)];
                    v16h b_lo, b_hi;
                    __builtin_memcpy(&b_lo, &b[0], 32);
                    __builtin_memcpy(&b_hi, &b[2], 32);
                    acc[j] = wmma_f16(a_lo, b_lo, acc[j]);
                    acc[j] = wmma_f16(a_hi, b_hi, acc[j]);
                }
            }
        };

        auto run_stage = [&]<int G>(int sb) {
            commit_stage.template operator()<G>();
            sync_lds();
            if constexpr (G < 3) fetch_stage.template operator()<G + 1>(sb);
            else if (sb + 1 < num_sb) fetch_stage.template operator()<0>(sb + 1);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage.template operator()<G>();
            sync_lds();
        };

        fetch_stage.template operator()<0>(0);
        for (int sb = 0; sb < num_sb; ++sb) {
            run_stage.template operator()<0>(sb);
            run_stage.template operator()<1>(sb);
            run_stage.template operator()<2>(sb);
            run_stage.template operator()<3>(sb);
        }
    }

    // Register-resident SwiGLU (+ optional clamp) -> exact 16,384 B XOR-swizzled LDS -> coalesced 16B uint4 stores!
    // acc[j][0..3] = gate rows 0..7, acc[j][4..7] = matching up rows 8..15.
    __half* scratch = reinterpret_cast<__half*>(lds);
    const int swz_wr = (sub_lane & 7) << 3;
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
        if (j >= live_tok_tiles) continue;
        const int row_t = j * 16 + sub_lane;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            float g = acc[j][l];
            float u = acc[j][l + 4];
            if (clamp_limit > 0.0f) {
                g = fminf(g, clamp_limit);
                u = fmaxf(fminf(u, clamp_limit), -clamp_limit);
            }
            const float val = (g * sigmoid_f(g)) * u;
            const int col = (wave_id * 8 + 2 * l + half_id) ^ swz_wr;
            scratch[row_t * kRows + col] = __float2half(fminf(fmaxf(val, -kHalfMax), kHalfMax));
        }
    }
    sync_lds();
    const bool aligned = ((m_i & 7) == 0) && (r_block + kRows <= m_i);
    if (aligned) {
        const uint4* s_u4 = reinterpret_cast<const uint4*>(lds);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = p * 256 + tid;
            const int lt = idx >> 3;   // 0..127
            const int c8 = idx & 7;    // 0..7 (x8 halves = 64)
            const int t = t_local + lt;
            if (t < bucket_rows) {
                const size_t dst_row = static_cast<size_t>(bucket_begin + t);
                *reinterpret_cast<uint4*>(out_f16 + dst_row * static_cast<size_t>(m_i) + r_block + c8 * 8) =
                    s_u4[lt * 8 + (c8 ^ (lt & 7))];
            }
        }
    } else {
        for (int idx = tid; idx < BN * kRows; idx += 256) {
            const int lt = idx >> 6;
            const int col = idx & 63;
            const int t = t_local + lt;
            const int r = r_block + col;
            if (t < bucket_rows && r < m_i) {
                const size_t dst_row = static_cast<size_t>(bucket_begin + t);
                out_f16[dst_row * static_cast<size_t>(m_i) + r] = scratch[lt * kRows + (col ^ ((lt & 7) << 3))];
            }
        }
    }
}

// =================================================================================================
// Kernel 4: Routed MoE Down F16 WMMA (Q5_K=13, Q6_K=14, Q4_K=12, Q8_0=8)
// Grid: (ceil(n_embd / 128), n_tiles). Reads sequential F16 x_f16[bucket_begin + t],
// scatters F16 or F32 to out[rows_out[bucket_begin + t]]. Exact 16,384 B LDS -> 4 CTAs/WGP!
// =================================================================================================
template <int T, bool OUT_F16>
__launch_bounds__(256, 2) __global__
void hip_f16_wmma_moe_down_kernel(const uint8_t* __restrict__ slot0,
                                  const int64_t* __restrict__ slot_at,
                                  size_t down_off,
                                  const __half* __restrict__ x_f16,
                                  const uint32_t* __restrict__ tiles,
                                  const int32_t* __restrict__ bounds,
                                  const int32_t* __restrict__ rows_out,
                                  void* __restrict__ out,
                                  int m_i, int k_i) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 2;
    constexpr int kTokTiles = BN / 16;  // 8
    constexpr bool kQ8  = (T == 8);
    constexpr bool kQ4K = (T == 12);
    constexpr bool kQ5K = (T == 13);
    constexpr bool kQ6K = (T == 14);
    // Exact 16,384 B LDS (swz8 s_act[128][8] uint4 == 64x128 half / 32x128 float epilogue) -> 4 CTAs/WGP!
    constexpr size_t kLdsBytes = static_cast<size_t>(BN * 8) * sizeof(uint4);  // 16,384 B exact
    __shared__ __attribute__((aligned(16))) uint8_t lds[kLdsBytes];
    auto* s_act = reinterpret_cast<uint4(*)[8]>(lds);

    const uint32_t tile = tiles[blockIdx.y];
    const int g_idx = static_cast<int>(tile & 0xFFFFu);
    const int t_local = static_cast<int>(tile >> 16) * BN;
    const int bucket_begin = bounds[g_idx];
    const int bucket_rows = bounds[g_idx + 1] - bucket_begin;
    const int live_tok_tiles = min(kTokTiles, (bucket_rows - t_local + 15) >> 4);
    if (live_tok_tiles <= 0) return;

    const int num_kb = k_i >> 5;
    constexpr size_t kBB = kQ8 ? kQ8_0BlockBytes : (kQ4K ? kQ4KBlockBytes : (kQ5K ? kQ5KBlockBytes : kQ6KBlockBytes));
    const size_t row_bytes = kQ8 ? static_cast<size_t>(num_kb) * kBB : static_cast<size_t>(k_i >> 8) * kBB;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id = lane_id >> 4;
    const int r_block = static_cast<int>(blockIdx.x) * BM;
    const int f_c = half_id ^ (sub_lane & 1);
    const int row = r_block + wave_id * 16 + sub_lane;
    const bool row_live = row < m_i;

    const uint8_t* exp_down = slot0 + slot_at[g_idx] + down_off;
    GPtr w_row = (GPtr)(exp_down + static_cast<size_t>(row_live ? row : m_i - 1) * row_bytes);

    constexpr int kActFetch = BN * BK * 4 / 256;  // 4
    const __half* a_src[kActFetch];
    const int a_t0 = tid >> 3;
    const int a_sub = tid & 7;
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
        const int t = a_t0 + i * 32;
        const int c_row = t_local + t;
        a_src[i] = (c_row < bucket_rows)
                       ? (x_f16 + static_cast<size_t>(bucket_begin + c_row) * static_cast<size_t>(k_i) + a_sub * 8)
                       : nullptr;
    }

    uint4 a_data[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) a_data[i] = make_uint4(0u, 0u, 0u, 0u);

    // Double-buffered raw weight registers (compile-time stage index S -> 0 scratch spill!)
    uint4 w_codes[2][BK];
    uint32_t w_head[2][BK];
    uint4 qk_h[(kQ4K || kQ5K) ? 2 : 1];
    uint4 qk_qh[kQ5K ? 2 : 1];
    uint4 qk_c[(kQ4K || kQ5K) ? 2 : 1];

    auto fetch_stage = [&]<int S>(int kb0) {
        if constexpr (kQ5K) {
            const int sb32 = kb0 & 7;
            GPtr128 sb = reinterpret_cast<GPtr128>(w_row + static_cast<size_t>(kb0 >> 3) * kQ5KBlockBytes);
            qk_h[S]  = sb[0];
            qk_qh[S] = sb[1 + f_c];
            qk_c[S]  = sb[3 + (sb32 >> 1) * 2 + f_c];
        } else if constexpr (kQ4K) {
            const int sb32 = kb0 & 7;
            GPtr128 sb = reinterpret_cast<GPtr128>(w_row + static_cast<size_t>(kb0 >> 3) * kQ4KBlockBytes);
            qk_h[S] = sb[0];
            qk_c[S] = sb[1 + (sb32 >> 1) * 2 + f_c];
        } else if constexpr (kQ6K) {
#pragma unroll
            for (int b = 0; b < BK; ++b) {
                const int blk = kb0 + b;
                GPtr sb = w_row + static_cast<size_t>(blk >> 3) * kQ6KBlockBytes;
                uint32_t cds[4];
                q6k_codes_half(sb, blk & 7, f_c, cds);
                w_codes[S][b] = make_uint4(cds[0], cds[1], cds[2], cds[3]);
                const float sc = row_live ? q6k_scale_at(sb, 8 * ((blk & 7) >> 2) + 2 * (blk & 3) + f_c) : 0.0f;
                w_head[S][b] = __builtin_bit_cast(uint32_t, __floats2half2_rn(sc, 0.0f));
            }
        } else {
#pragma unroll
            for (int b = 0; b < BK; ++b) {
                GPtr blk = w_row + static_cast<size_t>(kb0 + b) * kQ8_0BlockBytes;
                w_head[S][b] = row_live ? *reinterpret_cast<GPtr16>(blk) : 0u;
                w_codes[S][b] = ld_g128a2(blk + 2 + 16 * f_c);
            }
        }
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            if (a_src[i]) a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + kb0 * 32);
        }
    };

    v8f acc[kTokTiles];
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j)
        acc[j] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    constexpr float kMagic = (kQ4K || kQ5K) ? -1024.0f : (kQ6K ? -1056.0f : -1152.0f);
    const __half2 magic = __floats2half2_rn(kMagic, kMagic);

    auto compute_stage = [&]<int S>(int kb0) {
#pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            uint32_t scale_bias;
            uint32_t q5k_high = 0u;
            uint4 c;
            if constexpr (kQ4K || kQ5K) {
                const int sb32 = (kb0 & 7) + kb;
                const uint4 h = qk_h[S];
                const uint32_t shift = 8u * (static_cast<uint32_t>(sb32) & 3u);
                const uint32_t scale_byte = h.y >> shift;
                const uint32_t min_byte = h.z >> shift;
                uint32_t sc, mn;
                if (sb32 < 4) {
                    sc = scale_byte & 0x3Fu;
                    mn = min_byte & 0x3Fu;
                } else {
                    const uint32_t packed = h.w >> shift;
                    sc = (packed & 0x0Fu) | ((scale_byte & 0xC0u) >> 2u);
                    mn = ((packed >> 4u) & 0x0Fu) | ((min_byte & 0xC0u) >> 2u);
                }
                const __half2 dm = __builtin_bit_cast(__half2, h.x);
                const float scale = row_live ? __low2float(dm) * static_cast<float>(sc) : 0.0f;
                const float offset = row_live ? __high2float(dm) * static_cast<float>(mn) : 0.0f;
                scale_bias = __builtin_bit_cast(uint32_t, __floats2half2_rn(scale, -offset));
                if constexpr (kQ5K) {
                    const uint4 qh = qk_qh[S];
                    const uint32_t qhw[4] = {qh.x, qh.y, qh.z, qh.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) q5k_high |= gather_bit(qhw[i], sb32) << (4 * i);
                }
                const uint4 raw = qk_c[S];
                const uint32_t ns = 4u * static_cast<uint32_t>(kb);
                c = make_uint4((raw.x >> ns) & 0x0F0F0F0Fu, (raw.y >> ns) & 0x0F0F0F0Fu,
                               (raw.z >> ns) & 0x0F0F0F0Fu, (raw.w >> ns) & 0x0F0F0F0Fu);
            } else {
                scale_bias = w_head[S][kb];
                c = w_codes[S][kb];
            }
            const __half2 sb2 = __builtin_bit_cast(__half2, scale_bias);
            const __half2 scale2 = __low2half2(sb2);
            const __half2 bias2 = (kQ4K || kQ5K) ? __high2half2(sb2) : __floats2half2_rn(0.0f, 0.0f);
            const uint32_t words[4] = {c.x, c.y, c.z, c.w};
            __half2 h[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t nib;
                if constexpr (kQ5K)      nib = words[i] | spread_high_bits((q5k_high >> (4 * i)) & 0xFu);
                else if constexpr (kQ4K) nib = words[i];
                else if constexpr (kQ6K) nib = words[i];
                else                     nib = words[i] ^ 0x80808080u;
                codes_to_halves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
            }
            v8u own, peer;
            __builtin_memcpy(&own, &h[0], 32);
#pragma unroll
            for (int i = 0; i < 8; ++i) peer[i] = swap_halves(own[i]);
            const v16h a_lo = __builtin_bit_cast(v16h, own);
            const v16h a_hi = __builtin_bit_cast(v16h, peer);
#pragma unroll
            for (int j = 0; j < kTokTiles; ++j) {
                asm volatile("" ::: "memory");
                if (j >= live_tok_tiles) continue;
                const int bt = j * 16 + sub_lane;
                uint4 b[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) b[q] = s_act[bt][swz8(bt, kb * 4 + q)];
                v16h b_lo, b_hi;
                __builtin_memcpy(&b_lo, &b[0], 32);
                __builtin_memcpy(&b_hi, &b[2], 32);
                acc[j] = wmma_f16(a_lo, b_lo, acc[j]);
                acc[j] = wmma_f16(a_hi, b_hi, acc[j]);
            }
        }
    };

    auto step_stage = [&]<int Cur>(int kb0) {
        constexpr int Nxt = Cur ^ 1;
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            const int bt = a_t0 + i * 32;
            s_act[bt][swz8(bt, a_sub)] = a_data[i];
        }
        sync_lds();
        if (kb0 + BK < num_kb) fetch_stage.template operator()<Nxt>(kb0 + BK);
        __builtin_amdgcn_sched_barrier(0);
        compute_stage.template operator()<Cur>(kb0);
        sync_lds();
    };

    fetch_stage.template operator()<0>(0);
    for (int kb0 = 0; kb0 < num_kb; kb0 += 2 * BK) {
        step_stage.template operator()<0>(kb0);
        if (kb0 + BK < num_kb) step_stage.template operator()<1>(kb0 + BK);
    }

    // Coalesced exact 16,384 B XOR-swizzled epilogue scatter to out[rows_out[bucket_begin + t] * m_i + r]
    if constexpr (OUT_F16) {
        __half* scratch = reinterpret_cast<__half*>(lds);
        const uint4* s_u4 = reinterpret_cast<const uint4*>(lds);
        __half* out_h = static_cast<__half*>(out);
        const int swz_wr = (sub_lane & 7) << 3;
        for (int half_b = 0; half_b < 2; ++half_b) {
            const int j0 = half_b * 4;
            if (j0 >= live_tok_tiles) break;
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const int j = j0 + jj;
                if (j >= live_tok_tiles) continue;
                __half* dst_r = scratch + (jj * 16 + sub_lane) * BM;
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int col = (wave_id * 16 + 2 * l + half_id) ^ swz_wr;
                    dst_r[col] = __float2half(fminf(fmaxf(acc[j][l], -kHalfMax), kHalfMax));
                }
            }
            sync_lds();
            // 64 tokens x 128 halves = 8192 halves = 1024 uint4 -> 4 uint4 per thread!
            const bool aligned = ((m_i & 7) == 0) && (r_block + BM <= m_i);
            if (aligned) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int idx = p * 256 + tid;
                    const int lt = idx >> 4;   // 0..63
                    const int c8 = idx & 15;   // 0..15 (x8 halves = 128)
                    const int c_row = t_local + half_b * 64 + lt;
                    if (c_row < bucket_rows) {
                        const int32_t dst_slot = rows_out[bucket_begin + c_row];
                        if (dst_slot >= 0) {
                            *reinterpret_cast<uint4*>(out_h + static_cast<size_t>(dst_slot) * static_cast<size_t>(m_i) +
                                                      r_block + c8 * 8) = s_u4[lt * 16 + (c8 ^ (lt & 7))];
                        }
                    }
                }
            } else {
                for (int idx = tid; idx < 64 * BM; idx += 256) {
                    const int lt = idx >> 7;
                    const int col = idx & 127;
                    const int c_row = t_local + half_b * 64 + lt;
                    if (c_row < bucket_rows && r_block + col < m_i) {
                        const int32_t dst_slot = rows_out[bucket_begin + c_row];
                        if (dst_slot >= 0)
                            out_h[static_cast<size_t>(dst_slot) * static_cast<size_t>(m_i) + r_block + col] =
                                scratch[lt * BM + (col ^ ((lt & 7) << 3))];
                    }
                }
            }
            if (half_b == 0) sync_lds();
        }
    } else {
        float* scratch = reinterpret_cast<float*>(lds);
        const float4* s_f4 = reinterpret_cast<const float4*>(lds);
        float* out_f = static_cast<float*>(out);
        const int swz_wr = (sub_lane & 7) << 2;
        for (int q_b = 0; q_b < 4; ++q_b) {
            const int j0 = q_b * 2;
            if (j0 >= live_tok_tiles) break;
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int j = j0 + jj;
                if (j >= live_tok_tiles) continue;
                float* dst_r = scratch + (jj * 16 + sub_lane) * BM;
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int col = (wave_id * 16 + 2 * l + half_id) ^ swz_wr;
                    dst_r[col] = acc[j][l];
                }
            }
            sync_lds();
            const bool aligned = ((m_i & 3) == 0) && (r_block + BM <= m_i);
            if (aligned) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int idx = p * 256 + tid;
                    const int lt = idx >> 5;   // 0..31
                    const int c4 = idx & 31;   // 0..31 (x4 floats = 128)
                    const int c_row = t_local + q_b * 32 + lt;
                    if (c_row < bucket_rows) {
                        const int32_t dst_slot = rows_out[bucket_begin + c_row];
                        if (dst_slot >= 0) {
                            *reinterpret_cast<float4*>(out_f + static_cast<size_t>(dst_slot) * static_cast<size_t>(m_i) +
                                                       r_block + c4 * 4) = s_f4[lt * 32 + (c4 ^ (lt & 7))];
                        }
                    }
                }
            } else {
                for (int idx = tid; idx < 32 * BM; idx += 256) {
                    const int lt = idx >> 7;
                    const int col = idx & 127;
                    const int c_row = t_local + q_b * 32 + lt;
                    if (c_row < bucket_rows && r_block + col < m_i) {
                        const int32_t dst_slot = rows_out[bucket_begin + c_row];
                        if (dst_slot >= 0)
                            out_f[static_cast<size_t>(dst_slot) * static_cast<size_t>(m_i) + r_block + col] =
                                scratch[lt * BM + (col ^ ((lt & 7) << 2))];
                    }
                }
            }
            if (q_b + 1 < 4) sync_lds();
        }
    }
}

#endif  // F16W_GFX11

}  // namespace

bool hip_f16_wmma_enabled() {
#if !F16W_GFX11
    return false;
#else
    const int ov = g_hip_f16_wmma_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0 && hip_f16_wmma_arch() == 1;
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_POLY_HIP_F16_WMMA");
        return !(v != nullptr && v[0] == '0');
    }();
    return env_on && hip_f16_wmma_arch() == 1;
#endif
}

void hip_f16_wmma_override(int mode) { g_hip_f16_wmma_override.store(mode, std::memory_order_relaxed); }

int hip_f16_wmma_mask() {
    static const int mask = [] {
        const char* v = std::getenv("STRATA_POLY_HIP_F16_MASK");
        // Default 7 (bits 0..2: Q8_0 dense, GR up/down, MoE). Bit 3 (8: F32/BF16 downcast to FP16) is opt-in
        // via STRATA_POLY_HIP_F16_MASK=15 so discrete RDNA3 GPUs do not silently truncate BF16/F32 dynamic range.
        return v ? std::atoi(v) : 7;
    }();
    return mask;
}

bool hip_f16_wmma_dense_takes(int ty, int n_out, int K) {
    if (!hip_f16_wmma_enabled()) return false;
    if (ty == 8 && (hip_f16_wmma_mask() & 1)) return n_out >= 64 && K >= 64 && K <= 4096 && (K & 63) == 0;
    if ((ty == 0 || ty == 30) && (hip_f16_wmma_mask() & 8)) return n_out >= 64 && K >= 64 && K <= 4096 && (K & 63) == 0;
    return false;
}

bool hip_f16_wmma_moe_pair_takes(int gu_type, int n_embd) {
    if (!hip_f16_wmma_enabled() || !(hip_f16_wmma_mask() & 4)) return false;
    if (gu_type == 8) return n_embd >= 64 && (n_embd & 63) == 0;
    if (gu_type == 12 || gu_type == 13) return n_embd >= 256 && (n_embd & 255) == 0;
    return false;
}

bool hip_f16_wmma_moe_down_takes(int d_type, int n_ff) {
    if (!hip_f16_wmma_enabled() || !(hip_f16_wmma_mask() & 4)) return false;
    if (d_type == 8) return n_ff >= 64 && (n_ff & 63) == 0;
    if (d_type == 12 || d_type == 13 || d_type == 14) return n_ff >= 256 && (n_ff & 255) == 0;
    return false;
}

void hip_f32_to_f16_rows(const float* x, void* dst_f16, int rows, int K, int64_t ld,
                         void* stream, const int32_t* ids, int dst_stride_h) {
    if (rows <= 0 || K <= 0) return;
    const int dstr = (dst_stride_h > 0) ? dst_stride_h : K;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const bool vec4 = ((K & 3) == 0) && ((ld & 3) == 0) && ((dstr & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(dst_f16) & 7u) == 0u);
    for (int r0 = 0; r0 < rows; r0 += 65535) {
        const int chunk = std::min(65535, rows - r0);
        const float* x_chunk = ids ? x : (x + static_cast<size_t>(r0) * static_cast<size_t>(ld));
        const int32_t* ids_chunk = ids ? (ids + r0) : nullptr;
        __half* dst_chunk = static_cast<__half*>(dst_f16) + static_cast<size_t>(r0) * static_cast<size_t>(dstr);
        if (vec4) {
            const unsigned bx = static_cast<unsigned>(std::max(1, ((K >> 2) + 255) >> 8));
            f32_to_f16_vec4_kernel<<<dim3(bx, static_cast<unsigned>(chunk)), 256, 0, s>>>(
                x_chunk, dst_chunk, ids_chunk, chunk, K, ld, dstr);
        } else {
            const unsigned bx = static_cast<unsigned>(std::max(1, (K + 255) >> 8));
            f32_to_f16_scalar_kernel<<<dim3(bx, static_cast<unsigned>(chunk)), 256, 0, s>>>(
                x_chunk, dst_chunk, ids_chunk, chunk, K, ld, dstr);
        }
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
            throw std::runtime_error(std::string("hip_f32_to_f16_rows: ") + cudaGetErrorString(e));
    }
}

void hip_swiglu_clamp_f16(const float* gate, const float* up, void* out_f16,
                          size_t n, float clamp_limit, void* stream) {
    if (n == 0) return;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const bool vec4 = ((n & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out_f16) & 7u) == 0u);
    if (vec4) {
        const size_t n4 = n >> 2;
        const unsigned blocks = static_cast<unsigned>((n4 + 255u) >> 8);
        swiglu_clamp_f16_vec4_kernel<<<blocks, 256, 0, s>>>(
            reinterpret_cast<const float4*>(gate), reinterpret_cast<const float4*>(up),
            reinterpret_cast<uint2*>(out_f16), n4, clamp_limit);
    } else {
        const unsigned blocks = static_cast<unsigned>((n + 255u) >> 8);
        swiglu_clamp_f16_scalar_kernel<<<blocks, 256, 0, s>>>(
            gate, up, static_cast<__half*>(out_f16), n, clamp_limit);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("hip_swiglu_clamp_f16: ") + cudaGetErrorString(e));
}

bool hip_f16_wmma_dense(int ty, const void* W, int n_out, int K, const void* x_f16,
                        int rows, float* Y, int64_t ldy, void* stream,
                        int x_stride_h, int first_row_tile, int row_tiles_limit) {
#if F16W_GFX11
    if (!hip_f16_wmma_dense_takes(ty, n_out, K) || !W || !x_f16 || !Y || rows <= 0) return false;
    const int xsh = x_stride_h > 0 ? x_stride_h : K;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (ty == 0 || ty == 30) {
        if (first_row_tile != 0 || row_tiles_limit != 0) return false;
        if ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u) return false;
        if (ty == 0) {
            if (rows < 96) {
                const dim3 grid(static_cast<unsigned>((rows + 63) >> 6),
                                static_cast<unsigned>((n_out + 127) >> 7));
                hip_f16_wmma_dense_q8_kernel<128, 64, 2, 4, 2, 1, 2, 1><<<grid, 256, 0, s>>>(
                    static_cast<const uint8_t*>(W), static_cast<const __half*>(x_f16), Y,
                    n_out, K, rows, static_cast<int>(ldy), xsh);
            } else {
                const dim3 grid(static_cast<unsigned>((rows + 127) >> 7),
                                static_cast<unsigned>((n_out + 63) >> 6));
                hip_f16_wmma_dense_q8_kernel<64, 128, 2, 2, 4, 4, 2, 1><<<grid, 256, 0, s>>>(
                    static_cast<const uint8_t*>(W), static_cast<const __half*>(x_f16), Y,
                    n_out, K, rows, static_cast<int>(ldy), xsh);
            }
        } else {
            if (rows < 96) {
                const dim3 grid(static_cast<unsigned>((rows + 63) >> 6),
                                static_cast<unsigned>((n_out + 127) >> 7));
                hip_f16_wmma_dense_q8_kernel<128, 64, 2, 4, 2, 1, 2, 2><<<grid, 256, 0, s>>>(
                    static_cast<const uint8_t*>(W), static_cast<const __half*>(x_f16), Y,
                    n_out, K, rows, static_cast<int>(ldy), xsh);
            } else {
                const dim3 grid(static_cast<unsigned>((rows + 127) >> 7),
                                static_cast<unsigned>((n_out + 63) >> 6));
                hip_f16_wmma_dense_q8_kernel<64, 128, 2, 2, 4, 4, 2, 2><<<grid, 256, 0, s>>>(
                    static_cast<const uint8_t*>(W), static_cast<const __half*>(x_f16), Y,
                    n_out, K, rows, static_cast<int>(ldy), xsh);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if (rows < 96) {
        if (first_row_tile != 0 || row_tiles_limit != 0) return false;
        const dim3 grid(static_cast<unsigned>((rows + 63) >> 6),
                        static_cast<unsigned>((n_out + 127) >> 7));
        hip_f16_wmma_dense_q8_kernel<128, 64, 2, 4, 2, 1, 2><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(W), static_cast<const __half*>(x_f16), Y,
            n_out, K, rows, static_cast<int>(ldy), xsh);
    } else if (n_out <= 64 && rows >= 512 && first_row_tile == 0 && row_tiles_limit == 0) {
        // Small-M (e.g. GDN beta_alpha [64, 2048]): BN=64 doubles CTAs from 16 -> 32 on 40 CUs!
        const dim3 grid(static_cast<unsigned>((rows + 63) >> 6), 1u);
        hip_f16_wmma_dense_q8_kernel<64, 64, 2, 2, 4, 1, 2><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(W), static_cast<const __half*>(x_f16), Y,
            n_out, K, rows, static_cast<int>(ldy), xsh);
    } else if (n_out <= 512 && first_row_tile == 0 && row_tiles_limit == 0) {
        const dim3 grid(static_cast<unsigned>((rows + 127) >> 7),
                        static_cast<unsigned>((n_out + 63) >> 6));
        if (K >= 4096) {
            hip_f16_wmma_dense_q8_kernel<64, 128, 2, 2, 4, 5, 2><<<grid, 256, 0, s>>>(
                static_cast<const uint8_t*>(W), static_cast<const __half*>(x_f16), Y,
                n_out, K, rows, static_cast<int>(ldy), xsh);
        } else {
            hip_f16_wmma_dense_q8_kernel<64, 128, 2, 2, 4, 4, 2><<<grid, 256, 0, s>>>(
                static_cast<const uint8_t*>(W), static_cast<const __half*>(x_f16), Y,
                n_out, K, rows, static_cast<int>(ldy), xsh);
        }
    } else if ((K & 63) == 0 && (xsh & 7) == 0 && ((reinterpret_cast<uintptr_t>(x_f16) & 15u) == 0u)) {
        // Wide Q8_0 shapes (wqkv_gate, wq, wo, sh_down): Register-Weight BK=2 + 8-lane coalesced 128B B load!
        const int total_rt = (n_out + 255) >> 8;
        const int rt = (row_tiles_limit > 0) ? std::min(row_tiles_limit, total_rt - first_row_tile)
                                             : (total_rt - first_row_tile);
        if (rt <= 0) return true;
        const dim3 grid(static_cast<unsigned>((rows + 127) >> 7), static_cast<unsigned>(rt));
        if (n_out >= 2048 && K >= 1024) {
            hip_f16_wmma_dense_q8_regw_kernel<4, 2><<<grid, 256, 0, s>>>(
                static_cast<const uint8_t*>(W), static_cast<const __half*>(x_f16), Y,
                n_out, K, rows, static_cast<int>(ldy), xsh, first_row_tile);
        } else {
            hip_f16_wmma_dense_q8_regw_kernel<2, 2><<<grid, 256, 0, s>>>(
                static_cast<const uint8_t*>(W), static_cast<const __half*>(x_f16), Y,
                n_out, K, rows, static_cast<int>(ldy), xsh, first_row_tile);
        }
    } else {
        if (first_row_tile != 0 || row_tiles_limit != 0) return false;
        const dim3 grid(static_cast<unsigned>((rows + 127) >> 7),
                        static_cast<unsigned>((n_out + 255) >> 8));
        if (n_out >= 2048) {
            hip_f16_wmma_dense_q8_kernel<256, 128, 1, 4, 2, 4, 1><<<grid, 256, 0, s>>>(
                static_cast<const uint8_t*>(W), static_cast<const __half*>(x_f16), Y,
                n_out, K, rows, static_cast<int>(ldy), xsh);
        } else {
            hip_f16_wmma_dense_q8_kernel<256, 128, 1, 4, 2, 2, 1><<<grid, 256, 0, s>>>(
                static_cast<const uint8_t*>(W), static_cast<const __half*>(x_f16), Y,
                n_out, K, rows, static_cast<int>(ldy), xsh);
        }
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void) ty; (void) W; (void) n_out; (void) K; (void) x_f16;
    (void) rows; (void) Y; (void) ldy; (void) stream; (void) x_stride_h;
    (void) first_row_tile; (void) row_tiles_limit;
    return false;
#endif
}

bool hip_f16_wmma_hc_down_inject(int ty, const void* W_di, int hc_lr, int hc, int K,
                                 const void* gr_xn_f16, void* out_lo_f16, float* out_inj,
                                 int rows, void* stream, int x_stride_h) {
#if F16W_GFX11
    if (!hip_f16_wmma_enabled() || !(hip_f16_wmma_mask() & 1)) return false;
    if (ty != 8 || hc_lr != 256 || hc != 4 || K <= 0 || (K & 31) != 0 || rows <= 0) return false;
    if (!W_di || !gr_xn_f16 || !out_lo_f16) return false;
    const int xsh = (x_stride_h > 0) ? x_stride_h : K;
    if (xsh < K || (xsh & 7) != 0) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (rows >= 128 && (K & 63) == 0) {
        const dim3 grid(static_cast<unsigned>((rows + 127) >> 7), out_inj ? 5u : 4u);
        if (xsh == K && (K & (K - 1)) == 0 && K >= 4096) {
            hip_f16_wmma_hc_down_inject_2d_kernel<true><<<grid, 256, 0, s>>>(
                static_cast<const uint8_t*>(W_di), static_cast<const __half*>(gr_xn_f16),
                static_cast<__half*>(out_lo_f16), out_inj, K, xsh, rows);
        } else {
            hip_f16_wmma_hc_down_inject_2d_kernel<false><<<grid, 256, 0, s>>>(
                static_cast<const uint8_t*>(W_di), static_cast<const __half*>(gr_xn_f16),
                static_cast<__half*>(out_lo_f16), out_inj, K, xsh, rows);
        }
    } else {
        const dim3 grid(static_cast<unsigned>((rows + 31) >> 5));
        hip_f16_wmma_hc_down_inject_q8_kernel<32><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(W_di), static_cast<const __half*>(gr_xn_f16),
            static_cast<__half*>(out_lo_f16), out_inj, K, xsh, rows);
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void) ty; (void) W_di; (void) hc_lr; (void) hc; (void) K;
    (void) gr_xn_f16; (void) out_lo_f16; (void) out_inj; (void) rows; (void) stream; (void) x_stride_h;
    return false;
#endif
}

bool hip_f16_wmma_gr_up_gate_mean(int ty, const void* W_up, int n_embd, int hc, int hc_lr,
                                  const void* lo_f16, const void* gr_xn, bool gr_xn_is_f16,
                                  float* out_mixed, void* out_f16, int rows, void* stream,
                                  int gr_xn_stride, int out_f16_stride) {
#if F16W_GFX11
    if (!hip_f16_wmma_enabled() || !(hip_f16_wmma_mask() & 2) || ty != 8 || hc != 4 || hc_lr != 256 || !W_up || !lo_f16 || !gr_xn ||
        (!out_mixed && !out_f16) || n_embd <= 0 || rows <= 0)
        return false;
    const int xstr = (gr_xn_stride > 0) ? gr_xn_stride : (hc * n_embd);
    const int hstr = (out_f16_stride > 0) ? out_f16_stride : n_embd;
    if (xstr < hc * n_embd || hstr < n_embd) return false;
    const dim3 grid(static_cast<unsigned>((n_embd + 127) >> 7),
                    static_cast<unsigned>((rows + 63) >> 6));
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (gr_xn_is_f16) {
        hip_f16_wmma_gr_up_gate_mean_q8_kernel<true><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(W_up), n_embd, static_cast<const __half*>(lo_f16), gr_xn, xstr,
            out_mixed, static_cast<__half*>(out_f16), hstr, rows);
    } else {
        hip_f16_wmma_gr_up_gate_mean_q8_kernel<false><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(W_up), n_embd, static_cast<const __half*>(lo_f16), gr_xn, xstr,
            out_mixed, static_cast<__half*>(out_f16), hstr, rows);
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void) ty; (void) W_up; (void) n_embd; (void) hc; (void) hc_lr; (void) lo_f16;
    (void) gr_xn; (void) gr_xn_is_f16; (void) out_mixed; (void) out_f16; (void) rows; (void) stream;
    (void) gr_xn_stride; (void) out_f16_stride;
    return false;
#endif
}

bool hip_f16_wmma_moe_pair(int gu_type, const void* slot0, const int64_t* slot_at, size_t up_off,
                           int n_ff, int n_embd, const void* x_f16,
                           const uint32_t* tiles, int n_tiles, const int32_t* bounds,
                           const int32_t* rows_in, void* out_f16, float clamp_limit, void* stream,
                           int x_stride_h) {
#if F16W_GFX11
    if (!hip_f16_wmma_moe_pair_takes(gu_type, n_embd) || !slot0 || !slot_at || !x_f16 || !tiles || n_tiles <= 0 ||
        !bounds || !rows_in || !out_f16 || n_ff <= 0)
        return false;
    const int xsh = (x_stride_h > 0) ? x_stride_h : n_embd;
    if (xsh < n_embd || (xsh & 7) != 0) return false;
    const dim3 grid(static_cast<unsigned>((n_ff + 63) >> 6), static_cast<unsigned>(n_tiles));
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const uint8_t* s0 = static_cast<const uint8_t*>(slot0);
    switch (gu_type) {
        case 8:
            hip_f16_wmma_moe_pair_kernel<8><<<grid, 256, 0, s>>>(
                s0, slot_at, up_off, static_cast<const __half*>(x_f16), tiles, bounds, rows_in,
                static_cast<__half*>(out_f16), n_ff, n_embd, xsh, clamp_limit);
            return cudaGetLastError() == cudaSuccess;
        case 12:
            hip_f16_wmma_moe_pair_kernel<12><<<grid, 256, 0, s>>>(
                s0, slot_at, up_off, static_cast<const __half*>(x_f16), tiles, bounds, rows_in,
                static_cast<__half*>(out_f16), n_ff, n_embd, xsh, clamp_limit);
            return cudaGetLastError() == cudaSuccess;
        case 13:
            hip_f16_wmma_moe_pair_kernel<13><<<grid, 256, 0, s>>>(
                s0, slot_at, up_off, static_cast<const __half*>(x_f16), tiles, bounds, rows_in,
                static_cast<__half*>(out_f16), n_ff, n_embd, xsh, clamp_limit);
            return cudaGetLastError() == cudaSuccess;
        default:
            return false;
    }
#else
    (void) gu_type; (void) slot0; (void) slot_at; (void) up_off; (void) n_ff; (void) n_embd;
    (void) x_f16; (void) tiles; (void) n_tiles; (void) bounds; (void) rows_in; (void) out_f16;
    (void) clamp_limit; (void) stream; (void) x_stride_h;
    return false;
#endif
}

bool hip_f16_wmma_moe_down(int d_type, const void* slot0, const int64_t* slot_at, size_t down_off,
                           int n_embd, int n_ff, const void* x_f16,
                           const uint32_t* tiles, int n_tiles, const int32_t* bounds,
                           const int32_t* rows_out, void* out, bool out_is_f16, void* stream) {
#if F16W_GFX11
    if (!hip_f16_wmma_moe_down_takes(d_type, n_ff) || !slot0 || !slot_at || !x_f16 || !tiles || n_tiles <= 0 ||
        !bounds || !rows_out || !out || n_embd <= 0)
        return false;
    const dim3 grid(static_cast<unsigned>((n_embd + 127) >> 7), static_cast<unsigned>(n_tiles));
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const uint8_t* s0 = static_cast<const uint8_t*>(slot0);
    auto dispatch = [&](auto tag_f16) -> bool {
        constexpr bool F16O = decltype(tag_f16)::value;
        switch (d_type) {
            case 8:
                hip_f16_wmma_moe_down_kernel<8, F16O><<<grid, 256, 0, s>>>(
                    s0, slot_at, down_off, static_cast<const __half*>(x_f16), tiles, bounds, rows_out, out, n_embd, n_ff);
                return cudaGetLastError() == cudaSuccess;
            case 12:
                hip_f16_wmma_moe_down_kernel<12, F16O><<<grid, 256, 0, s>>>(
                    s0, slot_at, down_off, static_cast<const __half*>(x_f16), tiles, bounds, rows_out, out, n_embd, n_ff);
                return cudaGetLastError() == cudaSuccess;
            case 13:
                hip_f16_wmma_moe_down_kernel<13, F16O><<<grid, 256, 0, s>>>(
                    s0, slot_at, down_off, static_cast<const __half*>(x_f16), tiles, bounds, rows_out, out, n_embd, n_ff);
                return cudaGetLastError() == cudaSuccess;
            case 14:
                hip_f16_wmma_moe_down_kernel<14, F16O><<<grid, 256, 0, s>>>(
                    s0, slot_at, down_off, static_cast<const __half*>(x_f16), tiles, bounds, rows_out, out, n_embd, n_ff);
                return cudaGetLastError() == cudaSuccess;
            default:
                return false;
        }
    };
    return out_is_f16 ? dispatch(std::true_type{}) : dispatch(std::false_type{});
#else
    (void) d_type; (void) slot0; (void) slot_at; (void) down_off; (void) n_embd; (void) n_ff;
    (void) x_f16; (void) tiles; (void) n_tiles; (void) bounds; (void) rows_out; (void) out;
    (void) out_is_f16; (void) stream;
    return false;
#endif
}

void hip_moe_sum_f16(const void* dx_f16, const float* weights, float* out,
                     int n_embd, int n_used, int n_tok, void* stream,
                     const float* sh_gate) {
    if (n_tok <= 0 || n_used <= 0 || n_embd <= 0) return;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const bool vec4 = ((n_embd & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(dx_f16) & 7u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    for (int t0 = 0; t0 < n_tok; t0 += 65535) {
        const int chunk = std::min(65535, n_tok - t0);
        const __half* dx_chunk = static_cast<const __half*>(dx_f16) +
                                 static_cast<size_t>(t0) * static_cast<size_t>(n_used) * static_cast<size_t>(n_embd);
        const float* w_chunk = weights + static_cast<size_t>(t0) * static_cast<size_t>(n_used);
        float* out_chunk = out + static_cast<size_t>(t0) * static_cast<size_t>(n_embd);
        const float* sg_chunk = sh_gate ? (sh_gate + t0) : nullptr;
        if (vec4) {
            const int n4 = n_embd >> 2;
            const unsigned bx = static_cast<unsigned>((n4 + 255) >> 8);
            moe_sum_f16_vec4_kernel<<<dim3(bx, static_cast<unsigned>(chunk)), 256, 0, s>>>(
                reinterpret_cast<const uint2*>(dx_chunk), w_chunk, reinterpret_cast<float4*>(out_chunk),
                n4, n_used, chunk, sg_chunk);
        } else {
            const unsigned bx = static_cast<unsigned>((n_embd + 255) >> 8);
            moe_sum_f16_scalar_kernel<<<dim3(bx, static_cast<unsigned>(chunk)), 256, 0, s>>>(
                dx_chunk, w_chunk, out_chunk, n_embd, n_used, chunk, sg_chunk);
        }
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
            throw std::runtime_error(std::string("hip_moe_sum_f16: ") + cudaGetErrorString(e));
    }
}

bool hip_f16_wmma_attn_qkv_norm_rope(const void* wq, const void* wk, const void* wv,
                                     const void* x_f16, const float* q_norm, const float* k_norm,
                                     float* q_out, float* qg_out, void* k_cache, void* v_cache,
                                     int n_head, int n_kv, int K, int rows,
                                     int64_t pos, float theta_scale, float rms_eps,
                                     void* stream, int x_stride_h) {
#if F16W_GFX11
    if (!hip_f16_wmma_enabled() || !(hip_f16_wmma_mask() & 1)) return false;
    if (!wq || !wk || !wv || !x_f16 || !q_out || !qg_out || !k_cache || !v_cache) return false;
    if (n_head <= 0 || n_kv <= 0 || K <= 0 || (K & 63) != 0 || rows <= 0 || pos < 0) return false;
    const int xsh = (x_stride_h > 0) ? x_stride_h : K;
    if (xsh < K || (xsh & 7) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(x_f16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_out) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(qg_out) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(k_cache) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(v_cache) & 15u) != 0u)) {
        return false;
    }
    const dim3 grid(static_cast<unsigned>((rows + 127) >> 7),
                    static_cast<unsigned>(2 * n_head + 2 * n_kv));
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    hip_f16_wmma_attn_qkv_norm_rope_q8_kernel<<<grid, 256, 0, s>>>(
        static_cast<const uint8_t*>(wq), static_cast<const uint8_t*>(wk), static_cast<const uint8_t*>(wv),
        static_cast<const __half*>(x_f16), q_norm, k_norm,
        q_out, qg_out, static_cast<__half*>(k_cache), static_cast<__half*>(v_cache),
        n_head, n_kv, K, rows, xsh, pos, theta_scale, rms_eps);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) wq; (void) wk; (void) wv; (void) x_f16; (void) q_norm; (void) k_norm;
    (void) q_out; (void) qg_out; (void) k_cache; (void) v_cache;
    (void) n_head; (void) n_kv; (void) K; (void) rows; (void) pos;
    (void) theta_scale; (void) rms_eps; (void) stream; (void) x_stride_h;
    return false;
#endif
}

bool hip_bf16_wmma_dense(const void* W_bf16, const void* X_bf16, float* Y,
                         int n_out, int rows, int K, int64_t ldy, float scale, void* stream) {
#if F16W_GFX11
    if (hip_f16_wmma_arch() != 1) return false;
    if (!W_bf16 || !X_bf16 || !Y || n_out <= 0 || rows <= 0 || K <= 0 || (K & 63) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(W_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(X_bf16) & 15u) != 0u)) {
        return false;
    }
    const auto* w = static_cast<const uint16_t*>(W_bf16);
    const auto* x = static_cast<const uint16_t*>(X_bf16);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (rows < 96) {
        const dim3 grid(static_cast<unsigned>((rows + 63) >> 6),
                        static_cast<unsigned>((n_out + 127) >> 7));
        hip_bf16_wmma_dense_lds_kernel<128, 64, 2, 4, 2, 1, 2><<<grid, 256, 0, s>>>(
            w, x, Y, n_out, K, rows, static_cast<int>(ldy), scale);
    } else if (n_out <= 128) {
        // idx_k [128, 2048]: 64x64 -> 64 CTAs on 40 CUs, 18 KiB LDS -> 3 CTAs/WGP!
        const dim3 grid(static_cast<unsigned>((rows + 63) >> 6),
                        static_cast<unsigned>((n_out + 63) >> 6));
        hip_bf16_wmma_dense_lds_kernel<64, 64, 2, 2, 4, 1, 2><<<grid, 256, 0, s>>>(
            w, x, Y, n_out, K, rows, static_cast<int>(ldy), scale);
    } else if (n_out <= 512) {
        // router [256, 2048] (64 CTAs) & idx_q [512, 2048] (128 CTAs), 24 KiB LDS -> 2 CTAs/WGP!
        const dim3 grid(static_cast<unsigned>((rows + 127) >> 7),
                        static_cast<unsigned>((n_out + 63) >> 6));
        hip_bf16_wmma_dense_lds_kernel<64, 128, 2, 2, 4, 4, 2><<<grid, 256, 0, s>>>(
            w, x, Y, n_out, K, rows, static_cast<int>(ldy), scale);
    } else {
        // Wide BF16 (PLE [8192,2048], [2048,2048]): RegW 256x128, 16 KiB LDS -> 4 CTAs/WGP!
        const dim3 grid(static_cast<unsigned>((rows + 127) >> 7),
                        static_cast<unsigned>((n_out + 255) >> 8));
        hip_bf16_wmma_dense_regw_kernel<4, 2><<<grid, 256, 0, s>>>(
            w, x, Y, n_out, K, rows, static_cast<int>(ldy), scale);
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void) W_bf16; (void) X_bf16; (void) Y; (void) n_out; (void) rows;
    (void) K; (void) ldy; (void) scale; (void) stream;
    return false;
#endif
}

// =================================================================================================
// Kernel 5: Wave32 Q8_0 Load-Ahead Decode GEMV (n=1..8, single or fused multi-matrix, 0 LDS, DPP!)
// =================================================================================================
namespace {

struct Q81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "q8_1 block");

struct HipQ8ManyDev {
    const uint8_t* w[6];
    float* y[6];
    int first[7];
    int count;
};

#if F16W_GFX11
__device__ __forceinline__ int q8_sdot4(int a, int b, int c) {
#if F16W_DEV_GFX11
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return __dp4a(a, b, c);
#endif
}

__device__ __forceinline__ float q8_dpp_xor(float v, int offset) {
#if F16W_DEV_GFX11
    int bits = __float_as_int(v);
    int res;
    if (offset == 1) res = __builtin_amdgcn_mov_dpp(bits, 0xB1, 0xF, 0xF, false);
    else if (offset == 2) res = __builtin_amdgcn_mov_dpp(bits, 0x4E, 0xF, 0xF, false);
    else if (offset == 4) res = __builtin_amdgcn_update_dpp(bits, bits, 0x164, 0xF, 0xF, false);
    else if (offset == 8) res = __builtin_amdgcn_update_dpp(bits, bits, 0x168, 0xF, 0xF, false);
    else res = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xFEDCBA98u, false, false);
    return __int_as_float(res);
#else
    return __shfl_xor_sync(0xffffffffu, v, offset);
#endif
}

__device__ __forceinline__ int q8_dot32(uint4 c0, uint4 c1, const int* xqs) {
    int s = q8_sdot4(static_cast<int>(c0.x), xqs[0], 0);
    s = q8_sdot4(static_cast<int>(c0.y), xqs[1], s);
    s = q8_sdot4(static_cast<int>(c0.z), xqs[2], s);
    s = q8_sdot4(static_cast<int>(c0.w), xqs[3], s);
    s = q8_sdot4(static_cast<int>(c1.x), xqs[4], s);
    s = q8_sdot4(static_cast<int>(c1.y), xqs[5], s);
    s = q8_sdot4(static_cast<int>(c1.z), xqs[6], s);
    s = q8_sdot4(static_cast<int>(c1.w), xqs[7], s);
    return s;
}

// 8 lanes/row (4 rows/wave, 16 rows/CTA) for nb == 8 (K == 256, e.g. Qwen4 HC gr_up).
template <int MAX_T>
__launch_bounds__(128) __global__
void hip_q8_mmvq_nb8_kernel(HipQ8ManyDev m, const Q81Block* __restrict__ xq, int rows) {
    const int tid = static_cast<int>(threadIdx.x);
    const int sub_row = tid >> 3;   // 0..15
    const int b = tid & 7;          // 0..7 (exact block index!)
    const int g_row = static_cast<int>(blockIdx.x) * 16 + sub_row;
    if (g_row >= m.first[m.count]) return;

    int mi = 0;
    while (g_row >= m.first[mi + 1]) ++mi;
    const int o = g_row - m.first[mi];
    const int n_out = m.first[mi + 1] - m.first[mi];
    GPtr blk = (GPtr)(m.w[mi] + (static_cast<size_t>(o) * 8u + static_cast<size_t>(b)) * kQ8_0BlockBytes);
    const float dw = __half2float(__builtin_bit_cast(__half, *reinterpret_cast<GPtr16>(blk)));
    const uint4 c0 = ld_g128a2(blk + 2);
    const uint4 c1 = ld_g128a2(blk + 18);

    float* yr = m.y[mi];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < rows) {
            const Q81Block* xb = xq + static_cast<size_t>(t) * 8u + b;
            const int s = q8_dot32(c0, c1, reinterpret_cast<const int*>(xb->qs));
            float acc = dw * __low2float(xb->ds) * static_cast<float>(s);
            acc += q8_dpp_xor(acc, 1);
            acc += q8_dpp_xor(acc, 2);
            acc += q8_dpp_xor(acc, 4);
            if (b == 0) yr[static_cast<size_t>(t) * static_cast<size_t>(n_out) + o] = acc;
        }
    }
}

// 16 lanes/row (2 rows/wave, 8 rows/CTA) for nb == 16 (K == 512, e.g. sh_down).
template <int MAX_T>
__launch_bounds__(128) __global__
void hip_q8_mmvq_nb16_kernel(HipQ8ManyDev m, const Q81Block* __restrict__ xq, int rows) {
    const int tid = static_cast<int>(threadIdx.x);
    const int sub_row = tid >> 4;   // 0..7
    const int b = tid & 15;         // 0..15 (exact block index!)
    const int g_row = static_cast<int>(blockIdx.x) * 8 + sub_row;
    if (g_row >= m.first[m.count]) return;

    int mi = 0;
    while (g_row >= m.first[mi + 1]) ++mi;
    const int o = g_row - m.first[mi];
    const int n_out = m.first[mi + 1] - m.first[mi];
    GPtr blk = (GPtr)(m.w[mi] + (static_cast<size_t>(o) * 16u + static_cast<size_t>(b)) * kQ8_0BlockBytes);
    const float dw = __half2float(__builtin_bit_cast(__half, *reinterpret_cast<GPtr16>(blk)));
    const uint4 c0 = ld_g128a2(blk + 2);
    const uint4 c1 = ld_g128a2(blk + 18);

    float* yr = m.y[mi];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < rows) {
            const Q81Block* xb = xq + static_cast<size_t>(t) * 16u + b;
            const int s = q8_dot32(c0, c1, reinterpret_cast<const int*>(xb->qs));
            float acc = dw * __low2float(xb->ds) * static_cast<float>(s);
            acc += q8_dpp_xor(acc, 1);
            acc += q8_dpp_xor(acc, 2);
            acc += q8_dpp_xor(acc, 4);
            acc += q8_dpp_xor(acc, 8);
            if (b == 0) yr[static_cast<size_t>(t) * static_cast<size_t>(n_out) + o] = acc;
        }
    }
}

// 32 lanes/row (4 waves/CTA = 4 rows/CTA) with 2-block full-128b load-ahead for nb % 32 == 0 (K=2048/4096/...).
template <int MAX_T>
__launch_bounds__(128) __global__
void hip_q8_mmvq_w32_kernel(HipQ8ManyDev m, const Q81Block* __restrict__ xq, int nb, int rows) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g_row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (g_row >= m.first[m.count]) return;

    int mi = 0;
    while (g_row >= m.first[mi + 1]) ++mi;
    const int o = g_row - m.first[mi];
    const int n_out = m.first[mi + 1] - m.first[mi];
    const size_t row_bytes = static_cast<size_t>(nb) * kQ8_0BlockBytes;
    GPtr row_ptr = (GPtr)(m.w[mi] + static_cast<size_t>(o) * row_bytes);

    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    int b0 = 0;
    for (; b0 + 64 <= nb; b0 += 64) {
        GPtr p0 = row_ptr + static_cast<size_t>(b0 + lane) * kQ8_0BlockBytes;
        GPtr p1 = row_ptr + static_cast<size_t>(b0 + 32 + lane) * kQ8_0BlockBytes;
        const float dw0 = __half2float(__builtin_bit_cast(__half, *reinterpret_cast<GPtr16>(p0)));
        const uint4 c0a = ld_g128a2(p0 + 2);
        const uint4 c0b = ld_g128a2(p0 + 18);
        const float dw1 = __half2float(__builtin_bit_cast(__half, *reinterpret_cast<GPtr16>(p1)));
        const uint4 c1a = ld_g128a2(p1 + 2);
        const uint4 c1b = ld_g128a2(p1 + 18);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const Q81Block* xb0 = xq + static_cast<size_t>(t) * static_cast<size_t>(nb) + b0 + lane;
                const Q81Block* xb1 = xb0 + 32;
                const int s0 = q8_dot32(c0a, c0b, reinterpret_cast<const int*>(xb0->qs));
                const int s1 = q8_dot32(c1a, c1b, reinterpret_cast<const int*>(xb1->qs));
                acc[t] = fmaf(dw0 * __low2float(xb0->ds), static_cast<float>(s0), acc[t]);
                acc[t] = fmaf(dw1 * __low2float(xb1->ds), static_cast<float>(s1), acc[t]);
            }
        }
    }
    for (; b0 < nb; b0 += 32) {
        GPtr p0 = row_ptr + static_cast<size_t>(b0 + lane) * kQ8_0BlockBytes;
        const float dw0 = __half2float(__builtin_bit_cast(__half, *reinterpret_cast<GPtr16>(p0)));
        const uint4 c0a = ld_g128a2(p0 + 2);
        const uint4 c0b = ld_g128a2(p0 + 18);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const Q81Block* xb0 = xq + static_cast<size_t>(t) * static_cast<size_t>(nb) + b0 + lane;
                const int s0 = q8_dot32(c0a, c0b, reinterpret_cast<const int*>(xb0->qs));
                acc[t] = fmaf(dw0 * __low2float(xb0->ds), static_cast<float>(s0), acc[t]);
            }
        }
    }

    float* yr = m.y[mi];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < rows) {
            float v = acc[t];
            v += q8_dpp_xor(v, 1);
            v += q8_dpp_xor(v, 2);
            v += q8_dpp_xor(v, 4);
            v += q8_dpp_xor(v, 8);
            v += q8_dpp_xor(v, 16);
            if (lane == 0) yr[static_cast<size_t>(t) * static_cast<size_t>(n_out) + o] = v;
        }
    }
}
#endif  // F16W_GFX11

}  // namespace

bool hip_q8_gemv_enabled() {
#if !F16W_GFX11
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_HIP_Q8_GEMV");
        return !(v != nullptr && v[0] == '0');
    }();
    return on && hip_f16_wmma_arch() == 1;
#endif
}

bool hip_q8_mmvq_many_ahead(const HipQ8Many& many, const void* x_q8_1,
                            int n_in, int rows, void* stream) {
#if F16W_GFX11
    if (!hip_q8_gemv_enabled() || !x_q8_1 || rows < 1 || rows > 16) return false;
    if (many.count < 1 || many.count > 6 || n_in < 256 || (n_in & 31) != 0) return false;
    const int nb = n_in >> 5;
    if (nb != 8 && nb != 16 && (nb & 31) != 0) return false;

    HipQ8ManyDev d{};
    d.count = many.count;
    d.first[0] = 0;
    for (int i = 0; i < many.count; ++i) {
        if (!many.w[i] || !many.y[i] || many.n_out[i] <= 0) return false;
        d.w[i] = static_cast<const uint8_t*>(many.w[i]);
        d.y[i] = many.y[i];
        d.first[i + 1] = d.first[i] + many.n_out[i];
    }
    const int total = d.first[d.count];
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const Q81Block* xq = static_cast<const Q81Block*>(x_q8_1);
    if (nb == 8) {
        const unsigned grid = static_cast<unsigned>((total + 15) >> 4);
        if (rows == 1) hip_q8_mmvq_nb8_kernel<1><<<grid, 128, 0, s>>>(d, xq, 1);
        else if (rows == 2) hip_q8_mmvq_nb8_kernel<2><<<grid, 128, 0, s>>>(d, xq, 2);
        else if (rows <= 4) hip_q8_mmvq_nb8_kernel<4><<<grid, 128, 0, s>>>(d, xq, rows);
        else if (rows <= 8) hip_q8_mmvq_nb8_kernel<8><<<grid, 128, 0, s>>>(d, xq, rows);
        else if (rows <= 12) hip_q8_mmvq_nb8_kernel<12><<<grid, 128, 0, s>>>(d, xq, rows);
        else hip_q8_mmvq_nb8_kernel<16><<<grid, 128, 0, s>>>(d, xq, rows);
    } else if (nb == 16) {
        const unsigned grid = static_cast<unsigned>((total + 7) >> 3);
        if (rows == 1) hip_q8_mmvq_nb16_kernel<1><<<grid, 128, 0, s>>>(d, xq, 1);
        else if (rows == 2) hip_q8_mmvq_nb16_kernel<2><<<grid, 128, 0, s>>>(d, xq, 2);
        else if (rows <= 4) hip_q8_mmvq_nb16_kernel<4><<<grid, 128, 0, s>>>(d, xq, rows);
        else if (rows <= 8) hip_q8_mmvq_nb16_kernel<8><<<grid, 128, 0, s>>>(d, xq, rows);
        else if (rows <= 12) hip_q8_mmvq_nb16_kernel<12><<<grid, 128, 0, s>>>(d, xq, rows);
        else hip_q8_mmvq_nb16_kernel<16><<<grid, 128, 0, s>>>(d, xq, rows);
    } else {
        const unsigned grid = static_cast<unsigned>((total + 3) >> 2);
        if (rows == 1) hip_q8_mmvq_w32_kernel<1><<<grid, 128, 0, s>>>(d, xq, nb, 1);
        else if (rows == 2) hip_q8_mmvq_w32_kernel<2><<<grid, 128, 0, s>>>(d, xq, nb, 2);
        else if (rows <= 4) hip_q8_mmvq_w32_kernel<4><<<grid, 128, 0, s>>>(d, xq, nb, rows);
        else if (rows <= 8) hip_q8_mmvq_w32_kernel<8><<<grid, 128, 0, s>>>(d, xq, nb, rows);
        else if (rows <= 12) hip_q8_mmvq_w32_kernel<12><<<grid, 128, 0, s>>>(d, xq, nb, rows);
        else hip_q8_mmvq_w32_kernel<16><<<grid, 128, 0, s>>>(d, xq, nb, rows);
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void) many; (void) x_q8_1; (void) n_in; (void) rows; (void) stream;
    return false;
#endif
}

bool hip_q8_mmvq_ahead(const void* W, const void* x_q8_1, float* Y,
                       int n_in, int n_out, int rows, void* stream) {
    HipQ8Many m{};
    m.w[0] = W;
    m.y[0] = Y;
    m.n_out[0] = n_out;
    m.count = 1;
    return hip_q8_mmvq_many_ahead(m, x_q8_1, n_in, rows, stream);
}

// =================================================================================================
// Kernel 6: Q6_K LM Head Wave32 GEMV (n=1..2) & INT8 WMMA (n=1..64) — 1 weight pass for up to 64 tokens
// =================================================================================================
namespace {

#if F16W_GFX11
constexpr int kHeadWmmaRows = 32;
constexpr int kQ6KHeadBlockBytes = 210;

__device__ __forceinline__ uint2 q6k_head_load8(const uint8_t* p) {
    uint2 v;
    __builtin_memcpy(&v, p, sizeof(v));  // 2-byte aligned -> single global_load_b64 on RDNA3/3.5
    return v;
}

// Exact signed bytewise (v - 32) for every byte in [0, 63] in 2 VALU ops with zero inter-byte carry:
// v + 0x60 in [0x60, 0x9F] (no carry), XOR 0x80 subtracts 128 mod 256 -> v - 32.
__device__ __forceinline__ int q6k_sub32(uint32_t v) {
    return static_cast<int>((v + 0x60606060u) ^ 0x80808080u);
}

template <int GROUPS>
__launch_bounds__(64 * GROUPS) __global__
void hip_q6k_head_wmma_kernel(const uint8_t* __restrict__ weights, const Q81Block* __restrict__ input,
                              float* __restrict__ output, int k, int rows, int input_stride, int tokens) {
#if F16W_DEV_GFX11
    constexpr int kHeadWmmaStride = 36;  // 32 ints (128 int8) + 4 pad to eliminate LDS bank conflicts
    using Int4 = __attribute__((ext_vector_type(4))) int;
    using Int8 = __attribute__((ext_vector_type(8))) int;
    __shared__ int lds_w[kHeadWmmaRows * kHeadWmmaStride];
    __shared__ float lds_s[kHeadWmmaRows * 8];

    const int t = static_cast<int>(threadIdx.x);
    const int wave = (t >> 5) & 1;
    const int group = t >> 6;
    const bool loader = t < 64;
    const int lane = t & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int row_base = static_cast<int>(blockIdx.x) * kHeadWmmaRows;
    const int halves = 2 * (k >> 8);
    const int lrow = t >> 1;
    const int part = t & 1;
    const uint8_t* wrow = weights + static_cast<size_t>(min(row_base + lrow, rows - 1)) *
                                        static_cast<size_t>(k >> 8) * kQ6KHeadBlockBytes;

    const int crow = wave * 16 + sub;
    const Q81Block* xrow = input + static_cast<size_t>(min(group * 16 + sub, tokens - 1)) * input_stride;
    float acc[8] = {};

    struct HalfRegs {
        uint2 ql[4], qh[4], sc8;
        __half dh;
    };
    auto load_half = [&](HalfRegs& r, int step) {
        const uint8_t* blk = wrow + static_cast<size_t>(step >> 1) * kQ6KHeadBlockBytes;
        const int h = step & 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r.ql[j] = q6k_head_load8(blk + h * 64 + part * 32 + 8 * j);
            r.qh[j] = q6k_head_load8(blk + 128 + h * 32 + 8 * j);
        }
        r.sc8 = q6k_head_load8(blk + 192 + h * 8);
        __builtin_memcpy(&r.dh, blk + 208, sizeof(r.dh));
    };
    auto run_half = [&](HalfRegs& r, int step) {
        if (loader) {
            int* dst = lds_w + lrow * kHeadWmmaStride;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t lw = (j & 1) ? r.ql[j >> 1].y : r.ql[j >> 1].x;
                const uint32_t hw = (j & 1) ? r.qh[j >> 1].y : r.qh[j >> 1].x;
                const uint32_t lo = lw & 0x0F0F0F0Fu;
                const uint32_t hi = (lw >> 4) & 0x0F0F0F0Fu;
                const uint32_t hb_lo = ((hw >> (2 * part)) & 0x03030303u) << 4;
                const uint32_t hb_hi = ((hw >> (2 * part + 4)) & 0x03030303u) << 4;
                dst[part * 8 + j] = q6k_sub32(lo | hb_lo);
                dst[(part + 2) * 8 + j] = q6k_sub32(hi | hb_hi);
            }
            const float d = __half2float(r.dh);
            const uint32_t s4 = part ? r.sc8.y : r.sc8.x;
#pragma unroll
            for (int g = 0; g < 4; ++g)
                lds_s[lrow * 8 + part * 4 + g] = d * static_cast<float>(static_cast<int8_t>(s4 >> (8 * g)));
        }
        __syncthreads();
        if (loader && step + 2 < halves) load_half(r, step + 2);
        const int kb0 = step * 4;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int* wsrc = lds_w + crow * kHeadWmmaStride + 4 * g;
            const Int4 w = {wsrc[0], wsrc[1], wsrc[2], wsrc[3]};
            const float ds = lds_s[crow * 8 + g];
            const int q0 = (g & 1) * 4;
            const Q81Block* x = xrow + kb0 + (g >> 1);
            const int* xqs = reinterpret_cast<const int*>(x->qs);
            const Int4 a = {xqs[q0], xqs[q0 + 1], xqs[q0 + 2], xqs[q0 + 3]};
            const float d8_own = __low2float(x->ds);
            const Int8 dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, w, Int8{}, false);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (group * 16 + 2 * i >= tokens) break;
                const float d8 = __shfl_sync(0xffffffffu, d8_own, 2 * i + half, 32);
                acc[i] = fmaf(static_cast<float>(dots[i]), d8 * ds, acc[i]);
            }
        }
        __syncthreads();
    };

#if F16W_DEV_GFX11
    __builtin_amdgcn_s_setprio(3);
#endif
    HalfRegs even, odd;
    if (loader) {
        load_half(even, 0);
        if (halves > 1) load_half(odd, 1);
    }
    for (int step = 0; step < halves; step += 2) {
        run_half(even, step);
        if (step + 1 < halves) run_half(odd, step + 1);
    }
#if F16W_DEV_GFX11
    __builtin_amdgcn_s_setprio(0);
#endif

    const int row = row_base + crow;
    if (row >= rows) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int token = group * 16 + 2 * i + half;
        if (token < tokens) output[static_cast<size_t>(token) * static_cast<size_t>(rows) + row] = acc[i];
    }
#else
    (void) weights; (void) input; (void) output; (void) k; (void) rows; (void) input_stride; (void) tokens;
    __builtin_trap();
#endif
}

// 0-LDS Wave32 Q6_K LM Head GEMV for K == 2048 and 1..2 tokens (each wave handles 4 head rows, reusing x in VGPRs).
template <int INPUTS>
__launch_bounds__(128) __global__
void hip_q6k_head_gemv_k2048_kernel(const uint8_t* __restrict__ weights, const Q81Block* __restrict__ input,
                                    float* __restrict__ output, int rows) {
    constexpr int kRowsPerWave = 4;
    constexpr int kBlocks = 8;        // 2048 / 256
    constexpr int kInputStride = 64;  // 2048 / 32
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int row_base = (static_cast<int>(blockIdx.x) * 4 + wave) * kRowsPerWave;
    if (row_base >= rows) return;

    const int step = lane >> 1;   // half super-block 0..15
    const int h = step & 1;       // 0 or 1
    const int upper = lane & 1;   // 0 -> quarters 0..1, 1 -> quarters 2..3

    int xi[INPUTS][4][4];
    float d8[INPUTS][4];
#pragma unroll
    for (int t = 0; t < INPUTS; ++t) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int g = 4 * upper + s;
            const Q81Block* x = input + static_cast<size_t>(t) * kInputStride + step * 4 + (g >> 1);
            const int* xqs = reinterpret_cast<const int*>(x->qs);
#pragma unroll
            for (int i = 0; i < 4; ++i) xi[t][s][i] = xqs[(g & 1) * 4 + i];
            d8[t][s] = __low2float(x->ds);
        }
    }

#if F16W_DEV_GFX11
    __builtin_amdgcn_s_setprio(3);
#endif
    for (int rr = 0; rr < kRowsPerWave; ++rr) {
        const int row = row_base + rr;
        if (row >= rows) break;
        const uint8_t* blk = weights + (static_cast<size_t>(row) * kBlocks + static_cast<size_t>(step >> 1)) *
                                           kQ6KHeadBlockBytes;
        uint2 ql0[4], ql1[4], qh[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ql0[j] = q6k_head_load8(blk + h * 64 + 8 * j);
            ql1[j] = q6k_head_load8(blk + h * 64 + 32 + 8 * j);
            qh[j] = q6k_head_load8(blk + 128 + h * 32 + 8 * j);
        }
        const uint2 sc8 = q6k_head_load8(blk + 192 + h * 8);
        __half dh;
        __builtin_memcpy(&dh, blk + 208, sizeof(dh));
        const float d = __half2float(dh);
        const uint32_t s4 = upper ? sc8.y : sc8.x;

        float acc[INPUTS];
#pragma unroll
        for (int t = 0; t < INPUTS; ++t) acc[t] = 0.0f;

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int g = 4 * upper + s;
            const int q = g >> 1;
            const int lh = g & 1;
            int w[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint2 lv = (q & 1) ? ql1[lh * 2 + (i >> 1)] : ql0[lh * 2 + (i >> 1)];
                const uint32_t lw = (i & 1) ? lv.y : lv.x;
                const uint2 hv = qh[lh * 2 + (i >> 1)];
                const uint32_t hw = (i & 1) ? hv.y : hv.x;
                const uint32_t nib = upper ? ((lw >> 4) & 0x0F0F0F0Fu) : (lw & 0x0F0F0F0Fu);
                const uint32_t hb = ((hw >> (2 * q)) & 0x03030303u) << 4;
                w[i] = q6k_sub32(nib | hb);
            }
            const float ds = d * static_cast<float>(static_cast<int8_t>(s4 >> (8 * s)));
#pragma unroll
            for (int t = 0; t < INPUTS; ++t) {
                int sum = q8_sdot4(w[0], xi[t][s][0], 0);
                sum = q8_sdot4(w[1], xi[t][s][1], sum);
                sum = q8_sdot4(w[2], xi[t][s][2], sum);
                sum = q8_sdot4(w[3], xi[t][s][3], sum);
                acc[t] = fmaf(static_cast<float>(sum), d8[t][s] * ds, acc[t]);
            }
        }

#pragma unroll
        for (int t = 0; t < INPUTS; ++t) {
            float v = acc[t];
            v += q8_dpp_xor(v, 1);
            v += q8_dpp_xor(v, 2);
            v += q8_dpp_xor(v, 4);
            v += q8_dpp_xor(v, 8);
            v += q8_dpp_xor(v, 16);
            if (lane == 0) output[static_cast<size_t>(t) * static_cast<size_t>(rows) + row] = v;
        }
    }
#if F16W_DEV_GFX11
    __builtin_amdgcn_s_setprio(0);
#endif
}
#endif

}  // namespace

bool hip_q6k_head_enabled() {
#if !F16W_GFX11
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_HIP_Q6K_HEAD");
        return !(v != nullptr && v[0] == '0');
    }();
    return on && hip_f16_wmma_arch() == 1;
#endif
}

bool hip_q6k_head_gemv(const void* W_q6k, const void* x_q8_1, float* Y,
                       int n_in, int n_out, int rows, void* stream) {
#if F16W_GFX11
    if (!hip_q6k_head_enabled() || !W_q6k || !x_q8_1 || !Y) return false;
    if (n_in != 2048 || n_out <= 0 || rows < 1 || rows > 2) return false;
    const unsigned grid = static_cast<unsigned>((n_out + 15) >> 4);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (rows == 1) {
        hip_q6k_head_gemv_k2048_kernel<1><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t*>(W_q6k), static_cast<const Q81Block*>(x_q8_1), Y, n_out);
    } else {
        hip_q6k_head_gemv_k2048_kernel<2><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t*>(W_q6k), static_cast<const Q81Block*>(x_q8_1), Y, n_out);
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void) W_q6k; (void) x_q8_1; (void) Y; (void) n_in; (void) n_out; (void) rows; (void) stream;
    return false;
#endif
}

bool hip_q6k_head_wmma(const void* W_q6k, const void* x_q8_1, float* Y,
                       int n_in, int n_out, int rows, void* stream) {
#if F16W_GFX11
    if (!hip_q6k_head_enabled() || !W_q6k || !x_q8_1 || !Y) return false;
    if (n_in < 256 || (n_in & 255) != 0 || n_out <= 0 || rows < 1 || rows > 64) return false;
    const unsigned grid = static_cast<unsigned>((n_out + kHeadWmmaRows - 1) / kHeadWmmaRows);
    const int input_stride = n_in >> 5;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (rows <= 16) {
        hip_q6k_head_wmma_kernel<1><<<grid, 64, 0, s>>>(
            static_cast<const uint8_t*>(W_q6k), static_cast<const Q81Block*>(x_q8_1), Y, n_in, n_out, input_stride, rows);
    } else if (rows <= 32) {
        hip_q6k_head_wmma_kernel<2><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t*>(W_q6k), static_cast<const Q81Block*>(x_q8_1), Y, n_in, n_out, input_stride, rows);
    } else {
        hip_q6k_head_wmma_kernel<4><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(W_q6k), static_cast<const Q81Block*>(x_q8_1), Y, n_in, n_out, input_stride, rows);
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void) W_q6k; (void) x_q8_1; (void) Y; (void) n_in; (void) n_out; (void) rows; (void) stream;
    return false;
#endif
}

bool hip_q6k_head_mul(const void* W_q6k, const void* x_q8_1, float* Y,
                      int n_in, int n_out, int rows, void* stream) {
    if (rows <= 2 && n_in == 2048) return hip_q6k_head_gemv(W_q6k, x_q8_1, Y, n_in, n_out, rows, stream);
    return hip_q6k_head_wmma(W_q6k, x_q8_1, Y, n_in, n_out, rows, stream);
}

}  // namespace strata::poly

#endif
