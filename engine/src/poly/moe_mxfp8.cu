// src/poly/moe_mxfp8.cu - Opt-in Blackwell sm_120a MXFP8 routed experts (STRATA_POLY_MXFP8_EXPERTS=1, default 0).
//
// Ported from Basalt 47300561 / 29c0cf68 with clean sm_120a PTX compile guards so sm_75;89 builds compile cleanly
// with zero errors and report device_supported() == false at runtime on non-Blackwell GPUs.
#include "moe_mxfp8.hpp"

#include "hc_fp8.hpp"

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
#include <mutex>
#include <stdexcept>
#include <string>

namespace strata::poly::moe_mxfp8 {

namespace {

std::atomic<int> g_override{-1};

struct Q80Block {
    uint16_t d_bits;
    int8_t qs[32];
};
static_assert(sizeof(Q80Block) == 34, "ggml Q8_0 block size");

struct BlockMxfp8 {
    uint8_t scales[4];
    uint8_t qs[128];
};
static_assert(sizeof(BlockMxfp8) == 132, "BlockMxfp8 size");

inline float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t f = 0;
    if (e == 0u) {
        if (m == 0u) {
            f = s;
        } else {
            // Subnormal FP16 -> normalized FP32
            float v = std::ldexp(static_cast<float>(m), -24);
            return (s != 0u) ? -v : v;
        }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline size_t scale_off(int64_t rows, int64_t cols) noexcept {
    return ((static_cast<size_t>(rows) * static_cast<size_t>(cols)) + 15u) & ~size_t(15);
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)

constexpr int kTileTokens = 64;
constexpr int kBlockTiles = 2;
constexpr int kBT = kBlockTiles * kTileTokens;   // 128 tokens per CTA
constexpr int kBR = 128;                         // 128 weight rows per CTA (64 gate + 64 up for SWIGLU)
constexpr int kBK = 128;                         // 128 K per stage (= 1 BlockMxfp8 = 4 x k32 MMA)
constexpr int kThreads = 256;                    // 8 warps: 2 (tokens) x 4 (weight rows)
constexpr int kNS = 2;                           // double-buffered cp.async stages
constexpr int kBRowStride = 144;                 // 16B-aligned staging per weight row (pad <= 12 + 132)
constexpr int kACodeBytes = kBT * kBK;           // 16384 B
constexpr int kAScaleBytes = kBT * 4;            // 512 B (1 uint32_t = 4 UE8M0 per row)
constexpr int kAStage = kACodeBytes + kAScaleBytes;
constexpr int kBStage = kBR * kBRowStride;       // 18432 B
constexpr int kPrefillSmemBytes = kNS * (kAStage + kBStage);   // 70656 B (< 99 KiB)

inline cudaStream_t cs(void* s) noexcept { return static_cast<cudaStream_t>(s); }

void ck(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("moe_mxfp8 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ int swa(int rr, int lb) { return rr * kBK + (lb ^ ((rr & 7) << 4)); }

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float gelu_tanh(float g) {
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16_ca(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define STRATA_HAS_SM120A_MXFP8 1
template <int KS>
__device__ __forceinline__ void mma_mxfp8(float* c, const unsigned* a, unsigned b0, unsigned b1,
                                          unsigned sfa, unsigned sfb) {
    constexpr unsigned short kBid = static_cast<unsigned short>(KS);
    constexpr unsigned short kTid = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                   "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
}
#else
#define STRATA_HAS_SM120A_MXFP8 0
#endif

// ---- 1. GPU Q8_0 -> MXFP8 converter --------------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
convert_q8_0_to_mxfp8_kernel(const uint8_t* __restrict__ src_q8, uint8_t* __restrict__ dst_mx,
                             int64_t total_groups) {
    // 1 warp processes 1 BlockMxfp8 = 4 Q8_0 blocks (128 weights): 4 threads per sub-block? No, 8 lanes per 32-elem sub-block!
    const int64_t g = static_cast<int64_t>(blockIdx.x) * 8 + static_cast<int64_t>(threadIdx.x >> 5);
    if (g >= total_groups) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int sub = lane >> 3;        // 0..3 (which of the 4 Q8_0 blocks)
    const int sub_lane = lane & 7;    // 0..7 (4 weights per lane -> 32 weights per sub-block)

    const uint8_t* qblk = src_q8 + (g * 4 + sub) * 34;
    const uint16_t d_raw = static_cast<uint16_t>(qblk[0]) | (static_cast<uint16_t>(qblk[1]) << 8);
    const float d = __half2float(*reinterpret_cast<const half*>(&d_raw));
    const int8_t* qs = reinterpret_cast<const int8_t*>(qblk + 2) + sub_lane * 4;
    const float v0 = d * static_cast<float>(qs[0]);
    const float v1 = d * static_cast<float>(qs[1]);
    const float v2 = d * static_cast<float>(qs[2]);
    const float v3 = d * static_cast<float>(qs[3]);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));

    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = static_cast<int>((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = static_cast<uint8_t>(e + 127);
        inv = (sb == 0u) ? __uint_as_float(0x7F000000u) : __uint_as_float(static_cast<uint32_t>(254 - sb) << 23);
    }

    const uint16_t p0 =
        static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v0 * inv, v1 * inv), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 =
        static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v2 * inv, v3 * inv), __NV_SATFINITE, __NV_E4M3));
    uint8_t* out = dst_mx + g * kBlockBytes;
    *reinterpret_cast<uint32_t*>(out + 4 + lane * 4) = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);

    const uint32_t s0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sb), 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sb), 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sb), 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sb), 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(out) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// ---- 2. Planning & Activation Quantizer ----------------------------------------------------------------------------

__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off) {
    __shared__ int32_t bs[1024];
    const int j = static_cast<int>(threadIdx.x);
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    bs[j] = (cnt + kBT - 1) / kBT;
    __syncthreads();
    for (int o = 1; o < static_cast<int>(blockDim.x); o <<= 1) {
        const int32_t v = j >= o ? bs[j - o] : 0;
        __syncthreads();
        bs[j] += v;
        __syncthreads();
    }
    if (j < n) blk_off[j + 1] = bs[j];
    if (j == 0) blk_off[0] = 0;
}

__global__ void __launch_bounds__(256)
quantize_mxfp8_f32_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                          uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    const int gpr = static_cast<int>(cols >> 7);
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x >> 5) + static_cast<int>(threadIdx.x >> 5);
    if (r >= rows || g >= gpr) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int col = (g << 7) + (lane << 2);

    const float4 v = *reinterpret_cast<const float4*>(x + r * ld + col);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));

    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = static_cast<int>((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = static_cast<uint8_t>(e + 127);
        inv = (sb == 0u) ? __uint_as_float(0x7F000000u) : __uint_as_float(static_cast<uint32_t>(254 - sb) << 23);
    }

    const uint16_t p0 =
        static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 =
        static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3));
    *reinterpret_cast<uint32_t*>(codes + r * cols + col) = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);

    const uint32_t s0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sb), 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sb), 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sb), 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sb), 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(scales + r * (cols >> 5) + (g << 2)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// ---- 3. Blackwell sm_120a Grouped MoE Prefill GEMM (128x128x128, 70,656 B SMEM, Basalt 47300561) -------------------

struct PrefillKernelArgs {
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off;
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const int32_t *bounds, *blk_off, *ids, *dst_ids;
    float* dst;
    int64_t ld_dst;
    int n, w_cols, half;
    bool gelu;
    float clamp_limit;
};

template <bool SWIGLU>
__device__ __forceinline__ int b_row(int rb, int sr, int half) {
    return SWIGLU ? (sr < 64 ? rb * 64 + sr : half + rb * 64 + (sr - 64)) : rb * kBR + sr;
}

template <bool SWIGLU>
__device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    return SWIGLU ? (r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8) : warp_n * 32 + r * 8;
}

#if STRATA_HAS_SM120A_MXFP8
template <bool GATHER, bool SWIGLU>
__device__ __forceinline__ void load_prefill_stage(int stage, int kt, uint8_t* smem, const int32_t* tok_s, int ntiles,
                                                   int brow0, int cnt, int first, const uint8_t* a_codes,
                                                   const uint8_t* a_scales, int w_cols, const uint8_t* w_src,
                                                   size_t row_bytes, int rb, int half) {
    uint8_t* as = smem + stage * kAStage;
    uint8_t* bs = smem + kNS * kAStage + stage * kBStage;
    const int n_rows = ntiles * kTileTokens;
    for (int i = static_cast<int>(threadIdx.x); i < n_rows * 8; i += kThreads) {
        const int r = i >> 3, q = i & 7;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async16_cg(as + swa(r, q << 4),
                      a_codes + static_cast<size_t>(src_row) * static_cast<size_t>(w_cols) +
                          static_cast<size_t>(kt) * kBK + (q << 4));
    }
    if (static_cast<int>(threadIdx.x) < n_rows) {
        const int r = static_cast<int>(threadIdx.x);
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async4(as + kACodeBytes + r * 4,
                  a_scales + static_cast<size_t>(src_row) * static_cast<size_t>(w_cols >> 5) +
                      static_cast<size_t>(kt) * 4);
    }
    for (int i = static_cast<int>(threadIdx.x); i < kBR * 9; i += kThreads) {
        const int row = i / 9, part = i - row * 9;
        const uint8_t* src =
            w_src + static_cast<size_t>(b_row<SWIGLU>(rb, row, half)) * row_bytes + static_cast<size_t>(kt) * kBlockBytes;
        const uint8_t* src_al =
            reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~static_cast<uintptr_t>(15));
        cp_async16_cg(bs + row * kBRowStride + part * 16, src_al + part * 16);
    }
}
#endif

template <bool GATHER, bool SWIGLU>
__global__ void __launch_bounds__(kThreads, 1)
prefill_mxfp8_kernel(const PrefillKernelArgs a) {
#if STRATA_HAS_SM120A_MXFP8
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBT];

    const int y = static_cast<int>(blockIdx.y);
    if (y >= a.blk_off[a.n]) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int j = lo;
    const int tp = y - a.blk_off[lo];
    const int rb = static_cast<int>(blockIdx.x);
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBT;
    if (first >= cnt) return;
    const int ntiles = min(kBlockTiles, (cnt - first + kTileTokens - 1) / kTileTokens);
    const int nkt = a.w_cols / kBK;
    const size_t rb_bytes = static_cast<size_t>(nkt) * kBlockBytes;
    const uint8_t* w_src =
        (a.blobs ? reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(a.blobs[j]))
                 : (a.base + static_cast<size_t>(j) * a.stride)) +
        a.w_off;
    const int brow0 = a.bounds[j] + first;

    if constexpr (GATHER) {
        if (static_cast<int>(threadIdx.x) < ntiles * kTileTokens)
            tok_s[threadIdx.x] =
                a.ids[brow0 + (first + static_cast<int>(threadIdx.x) < cnt ? static_cast<int>(threadIdx.x) : 0)];
        __syncthreads();
    }

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | group;

    unsigned b_base_mod16[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
        const uint8_t* base_row = w_src + static_cast<size_t>(b_row<SWIGLU>(rb, sr, a.half)) * rb_bytes;
        b_base_mod16[r] = static_cast<unsigned>(reinterpret_cast<uintptr_t>(base_row) & 15u);
    }

    float acc[4][4][4] = {};

    if (0 < nkt)
        load_prefill_stage<GATHER, SWIGLU>(0, 0, smem, tok_s, ntiles, brow0, cnt, first, a.a_codes, a.a_scales,
                                           a.w_cols, w_src, rb_bytes, rb, a.half);
    cp_commit();

    for (int kt = 0; kt < nkt; ++kt) {
        if (kt + 1 < nkt)
            load_prefill_stage<GATHER, SWIGLU>((kt + 1) & 1, kt + 1, smem, tok_s, ntiles, brow0, cnt, first, a.a_codes,
                                               a.a_scales, a.w_cols, w_src, rb_bytes, rb, a.half);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        if (live) {
            const int st = kt & 1;
            const uint8_t* as = smem + st * kAStage;
            const uint8_t* bs = smem + kNS * kAStage + st * kBStage;
            const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + kACodeBytes);

            unsigned sfa[4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) sfa[mt] = asc[warp_m * 64 + mt * 16 + sfa_row];

            unsigned sfb[4];
            const uint8_t* bp[4];
            const unsigned kt_pad = static_cast<unsigned>(kt * kBlockBytes);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                const int pad = static_cast<int>((b_base_mod16[r] + kt_pad) & 15u);
                const uint8_t* p = bs + sr * kBRowStride + pad;
                bp[r] = p + 4;
                const unsigned v = *reinterpret_cast<const uint32_t*>(p);
                sfb[r] = v & ~__vcmpeq4(v, 0xffffffffu);
            }

            auto step = [&]<int KS>() {
                unsigned af[4][4];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt)
                    ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                          smem_addr(as + swa(warp_m * 64 + mt * 16 + a_row, KS * 32 + a_col)));
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* q = bp[r] + KS * 32;
                    const unsigned b0 = *reinterpret_cast<const uint32_t*>(q + 4 * tig);
                    const unsigned b1 = *reinterpret_cast<const uint32_t*>(q + 16 + 4 * tig);
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) mma_mxfp8<KS>(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb[r]);
                }
            };
            step.template operator()<0>();
            step.template operator()<1>();
            step.template operator()<2>();
            step.template operator()<3>();
        }
        __syncthreads();
    }
    cp_wait<0>();

    if (!live) return;

    const int base_m = warp_m * 64 + group;
    if constexpr (SWIGLU) {
        const bool do_clamp = (a.clamp_limit > 0.0f && isfinite(a.clamp_limit));
        const float lim = a.clamp_limit;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row =
                    a.dst_ids ? static_cast<int64_t>(a.dst_ids[brow0 + lr]) : static_cast<int64_t>(brow0 + lr);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int col = rb * 64 + warp_n * 16 + r * 8 + 2 * tig;
                    float g0 = acc[mt][r][2 * h], g1 = acc[mt][r][2 * h + 1];
                    float u0 = acc[mt][r + 2][2 * h], u1 = acc[mt][r + 2][2 * h + 1];
                    float v0, v1;
                    if (a.gelu) {
                        v0 = __fmul_rn(gelu_tanh(g0), u0);
                        v1 = __fmul_rn(gelu_tanh(g1), u1);
                    } else {
                        if (do_clamp) {
                            g0 = fminf(fmaxf(g0, -lim), lim);
                            g1 = fminf(fmaxf(g1, -lim), lim);
                            u0 = fminf(fmaxf(u0, -lim), lim);
                            u1 = fminf(fmaxf(u1, -lim), lim);
                        }
                        v0 = __fmul_rn(__fmul_rn(g0, fast_sigmoid(g0)), u0);
                        v1 = __fmul_rn(__fmul_rn(g1, fast_sigmoid(g1)), u1);
                    }
                    *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row =
                    a.dst_ids ? static_cast<int64_t>(a.dst_ids[brow0 + lr]) : static_cast<int64_t>(brow0 + lr);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = acc[mt][r][2 * h], v1 = acc[mt][r][2 * h + 1];
                    *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    }
#else
    (void) a;
#endif
}

// ---- 4. Blackwell sm_120a Decode Tile Kernel (m = 1..16, 22,656 B static SMEM < 32 KiB, 0 register spill) ---------
// Automatic in-CTA expert deduplication (zero host sync, zero extra launch, CUDA Graph safe):
//   - grid.y = rr = n_tok * n_used; only the first occurrence (mod 16) of each expert executes, batching up to
//     16 routed pairs sharing that expert into 1..2 m16n8k32 mxf8f6f4 Tensor Core tiles (reading W once!).
//   - grid.x = w_rows / 64 (for SWIGLU=false: 64 down rows/CTA = 4 warps x 16 rows) or w_rows / 32 (for SWIGLU=true:
//     32 gate + 32 up rows/CTA = 4 warps x 8? Wait: 64 rows = 4 warps x 16 rows -> SWIGLU=true: 64 rows = 32 gate
//     + 32 up, warps 0..1 compute gate & up rows 0..15 / 16..31 OR 2 warps each -> better: 128 threads = 4 warps,
//     for SWIGLU=true grid.x = w_rows / 32, warp w owns rows w*8? No: m16 requires 16 rows! So 2 warps? Wait:
//     if 4 warps each own 16 gate + 16 up = 64 gate + 64 up = 128 rows: 128 * 144 * 2 stages = 36,864 B; OR
//     2 warps (64 threads) owning 16 gate + 16 up = 32 gate + 32 up = 64 rows: 64 * 144 * 2 = 18,432 B SMEM!!).
//   Look how clean 64 threads (2 warps) for SWIGLU=true (32 gate + 32 up rows = 18.4 KiB SMEM) and 128 threads
//   (4 warps) for SWIGLU=false (64 down rows = 18.4 KiB SMEM) is: BOTH stay <= 22.7 KiB static SMEM (< 32 KiB)
//   with high CTA occupancy (4 CTAs/SM on RTX 5060) and zero register spill!

struct DecodeKernelArgs {
    const void* const* table;
    const int32_t* ids;
    size_t w_off;
    size_t up_off;
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    float* dst;
    int64_t ld_dst;
    int rr, n_used, w_rows, w_cols;
    bool per_tok_act;
    bool gelu;
    float clamp_limit;
};

template <bool SWIGLU, int NT>
__global__ void __launch_bounds__(SWIGLU ? 64 : 128, 3)
decode_mxfp8_kernel(const DecodeKernelArgs a) {
#if STRATA_HAS_SM120A_MXFP8
    static_assert(NT == 1 || NT == 2);
    constexpr int kDecThreads = SWIGLU ? 64 : 128;
    constexpr int kWRowsCTA = 64;                      // 64 down rows (SWIGLU=false) OR 32 gate + 32 up (SWIGLU=true)
    constexpr int kWStageBytes = kWRowsCTA * kBRowStride;  // 9216 B
    constexpr int kXCodeStage = 16 * kBK;              // 2048 B
    constexpr int kXScaleStage = 16 * 4;               // 64 B

    __shared__ __align__(16) uint8_t smem_w[2 * kWStageBytes];   // 18432 B
    __shared__ __align__(16) uint8_t smem_xc[2 * kXCodeStage];   // 4096 B
    __shared__ uint32_t smem_xs[2 * 16];                         // 128 B
    __shared__ int32_t s_pairs[16];
    __shared__ int s_cnt;
    __shared__ const uint8_t* s_slot;

    const int tid = static_cast<int>(threadIdx.x);
    const int p0 = static_cast<int>(blockIdx.y);
    if (p0 >= a.rr) return;

    // Step 1: First-occurrence (mod 8*NT) expert deduplication across all rr pairs.
    constexpr int kCap = NT * 8;
    if (tid == 0) {
        const int32_t e = a.ids[p0];
        int rank = 0;
        for (int q = 0; q < p0; ++q) {
            if (a.ids[q] == e) ++rank;
        }
        if ((rank & (kCap - 1)) != 0) {
            s_cnt = 0;
        } else {
            int cnt = 0;
            for (int q = p0; q < a.rr && cnt < kCap; ++q) {
                if (a.ids[q] == e) s_pairs[cnt++] = q;
            }
            s_cnt = cnt;
            s_slot = (e >= 0) ? static_cast<const uint8_t*>(a.table[e]) : nullptr;
        }
    }
    __syncthreads();

    const int cnt = s_cnt;
    if (cnt == 0) return;

    const int rb = static_cast<int>(blockIdx.x);
    const int out_base = SWIGLU ? (rb * 32) : (rb * 64);
    const int out_span = SWIGLU ? 32 : 64;
    if (out_base >= a.w_rows) return;

    const uint8_t* slot = s_slot;
    if (slot == nullptr) {
        // Uncached / sentinel slot: zero output rows cleanly.
        for (int i = tid; i < cnt * out_span; i += kDecThreads) {
            const int lt = i / out_span;
            const int d = i - lt * out_span;
            if (out_base + d < a.w_rows) {
                a.dst[static_cast<size_t>(s_pairs[lt]) * static_cast<size_t>(a.ld_dst) + out_base + d] = 0.0f;
            }
        }
        return;
    }

    const int nkt = a.w_cols / kBK;
    const size_t rb_bytes = static_cast<size_t>(nkt) * kBlockBytes;
    const uint8_t* w_gate = slot + a.w_off;
    const uint8_t* w_up = SWIGLU ? (slot + a.up_off) : nullptr;

    auto w_row_ptr = [&](int sr) -> const uint8_t* {
        if constexpr (SWIGLU) {
            const bool is_up = (sr >= 32);
            const int lr = out_base + (is_up ? (sr - 32) : sr);
            const int clamped = min(lr, a.w_rows - 1);
            return (is_up ? w_up : w_gate) + static_cast<size_t>(clamped) * rb_bytes;
        } else {
            const int clamped = min(out_base + sr, a.w_rows - 1);
            return w_gate + static_cast<size_t>(clamped) * rb_bytes;
        }
    };

    auto issue_stage = [&](int stage, int kt) {
        uint8_t* sw = smem_w + stage * kWStageBytes;
        uint8_t* sxc = smem_xc + stage * kXCodeStage;
        uint32_t* sxs = smem_xs + stage * 16;

        // Load 64 weight rows x 9 x 16B = 576 cp.async.16 loads
        for (int i = tid; i < kWRowsCTA * 9; i += kDecThreads) {
            const int row = i / 9;
            const int part = i - row * 9;
            const uint8_t* src = w_row_ptr(row) + static_cast<size_t>(kt) * kBlockBytes;
            const uint8_t* src_al =
                reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~static_cast<uintptr_t>(15));
            cp_async16_cg(sw + row * kBRowStride + part * 16, src_al + part * 16);
        }
        // Load cnt activation rows (8 x 16B codes + 1 x 4B scales each)
        for (int i = tid; i < cnt * 8; i += kDecThreads) {
            const int lt = i >> 3;
            const int q = i & 7;
            const int p = s_pairs[lt];
            const int ar = a.per_tok_act ? (p / a.n_used) : p;
            cp_async16_ca(sxc + lt * kBK + (q << 4),
                          a.a_codes + static_cast<size_t>(ar) * static_cast<size_t>(a.w_cols) +
                              static_cast<size_t>(kt) * kBK + (q << 4));
        }
        if (tid < cnt) {
            const int p = s_pairs[tid];
            const int ar = a.per_tok_act ? (p / a.n_used) : p;
            cp_async4(sxs + tid,
                      a.a_scales + static_cast<size_t>(ar) * static_cast<size_t>(a.w_cols >> 5) +
                          static_cast<size_t>(kt) * 4);
        }
        cp_commit();
    };

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int ltid = lane & 3;
    const int sfa_local = ((lane & 1) << 3) | gid;  // 0..15 within warp's 16 weight rows

    // Precompute base mod 16 offsets for this warp's weight rows
    const int sr_lo = warp * 16 + gid;
    const int sr_hi = sr_lo + 8;
    const int sr_sf = warp * 16 + sfa_local;
    const unsigned mod_g_lo = static_cast<unsigned>(reinterpret_cast<uintptr_t>(w_row_ptr(sr_lo)) & 15u);
    const unsigned mod_g_hi = static_cast<unsigned>(reinterpret_cast<uintptr_t>(w_row_ptr(sr_hi)) & 15u);
    const unsigned mod_g_sf = static_cast<unsigned>(reinterpret_cast<uintptr_t>(w_row_ptr(sr_sf)) & 15u);

    unsigned mod_u_lo = 0u, mod_u_hi = 0u, mod_u_sf = 0u;
    if constexpr (SWIGLU) {
        mod_u_lo = static_cast<unsigned>(reinterpret_cast<uintptr_t>(w_row_ptr(32 + sr_lo)) & 15u);
        mod_u_hi = static_cast<unsigned>(reinterpret_cast<uintptr_t>(w_row_ptr(32 + sr_hi)) & 15u);
        mod_u_sf = static_cast<unsigned>(reinterpret_cast<uintptr_t>(w_row_ptr(32 + sr_sf)) & 15u);
    }

    float acc_g[NT][4] = {};
    float acc_u[SWIGLU ? NT : 1][4] = {};

    if (nkt > 0) issue_stage(0, 0);

    for (int kt = 0; kt < nkt; ++kt) {
        if (kt + 1 < nkt) issue_stage((kt + 1) & 1, kt + 1);
        if (kt + 1 < nkt) cp_wait<1>();
        else cp_wait<0>();
        __syncthreads();

        const int st = kt & 1;
        const uint8_t* sw = smem_w + st * kWStageBytes;
        const uint8_t* sxc = smem_xc + st * kXCodeStage;
        const uint32_t* sxs = smem_xs + st * 16;
        const unsigned kt_pad = static_cast<unsigned>(kt * kBlockBytes);

        const uint8_t* p_glo = sw + sr_lo * kBRowStride + ((mod_g_lo + kt_pad) & 15u) + 4;
        const uint8_t* p_ghi = sw + sr_hi * kBRowStride + ((mod_g_hi + kt_pad) & 15u) + 4;
        const unsigned raw_sfg = *reinterpret_cast<const uint32_t*>(sw + sr_sf * kBRowStride + ((mod_g_sf + kt_pad) & 15u));
        const unsigned sfg = raw_sfg & ~__vcmpeq4(raw_sfg, 0xffffffffu);

        const uint8_t* p_ulo = nullptr;
        const uint8_t* p_uhi = nullptr;
        unsigned sfu = 0u;
        if constexpr (SWIGLU) {
            p_ulo = sw + (32 + sr_lo) * kBRowStride + ((mod_u_lo + kt_pad) & 15u) + 4;
            p_uhi = sw + (32 + sr_hi) * kBRowStride + ((mod_u_hi + kt_pad) & 15u) + 4;
            const unsigned raw_sfu =
                *reinterpret_cast<const uint32_t*>(sw + (32 + sr_sf) * kBRowStride + ((mod_u_sf + kt_pad) & 15u));
            sfu = raw_sfu & ~__vcmpeq4(raw_sfu, 0xffffffffu);
        }

        unsigned sfb[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int lt = nt * 8 + gid;
            const unsigned v = (lt < cnt) ? sxs[lt] : 0u;
            sfb[nt] = v & ~__vcmpeq4(v, 0xffffffffu);
        }

        auto step = [&]<int KS>() {
            unsigned ag[4];
            ag[0] = *reinterpret_cast<const uint32_t*>(p_glo + KS * 32 + 4 * ltid);
            ag[1] = *reinterpret_cast<const uint32_t*>(p_ghi + KS * 32 + 4 * ltid);
            ag[2] = *reinterpret_cast<const uint32_t*>(p_glo + KS * 32 + 16 + 4 * ltid);
            ag[3] = *reinterpret_cast<const uint32_t*>(p_ghi + KS * 32 + 16 + 4 * ltid);

            unsigned au[4];
            if constexpr (SWIGLU) {
                au[0] = *reinterpret_cast<const uint32_t*>(p_ulo + KS * 32 + 4 * ltid);
                au[1] = *reinterpret_cast<const uint32_t*>(p_uhi + KS * 32 + 4 * ltid);
                au[2] = *reinterpret_cast<const uint32_t*>(p_ulo + KS * 32 + 16 + 4 * ltid);
                au[3] = *reinterpret_cast<const uint32_t*>(p_uhi + KS * 32 + 16 + 4 * ltid);
            }

#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int lt = nt * 8 + gid;
                unsigned b0 = 0u, b1 = 0u;
                if (lt < cnt) {
                    const uint8_t* xp = sxc + lt * kBK + KS * 32;
                    b0 = *reinterpret_cast<const uint32_t*>(xp + 4 * ltid);
                    b1 = *reinterpret_cast<const uint32_t*>(xp + 16 + 4 * ltid);
                }
                mma_mxfp8<KS>(acc_g[nt], ag, b0, b1, sfg, sfb[nt]);
                if constexpr (SWIGLU) {
                    mma_mxfp8<KS>(acc_u[nt], au, b0, b1, sfu, sfb[nt]);
                }
            }
        };
        step.template operator()<0>();
        step.template operator()<1>();
        step.template operator()<2>();
        step.template operator()<3>();

        __syncthreads();
    }

    // Epilogue: store FP32 outputs directly to dst[s_pairs[lt], out_row]
    const int d_lo = out_base + warp * 16 + gid;
    const int d_hi = d_lo + 8;
    const bool do_clamp = SWIGLU && (a.clamp_limit > 0.0f && isfinite(a.clamp_limit));
    const float lim = a.clamp_limit;

    auto act_fn = [&](float g, float u) -> float {
        if constexpr (!SWIGLU) {
            (void) u;
            return g;
        } else {
            if (a.gelu) return __fmul_rn(gelu_tanh(g), u);
            if (do_clamp) {
                g = fminf(fmaxf(g, -lim), lim);
                u = fminf(fmaxf(u, -lim), lim);
            }
            return __fmul_rn(__fmul_rn(g, fast_sigmoid(g)), u);
        }
    };

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int lt0 = nt * 8 + 2 * ltid;
        const int lt1 = lt0 + 1;
        if (lt0 < cnt) {
            float* out = a.dst + static_cast<size_t>(s_pairs[lt0]) * static_cast<size_t>(a.ld_dst);
            if (d_lo < a.w_rows) out[d_lo] = act_fn(acc_g[nt][0], acc_u[SWIGLU ? nt : 0][0]);
            if (d_hi < a.w_rows) out[d_hi] = act_fn(acc_g[nt][2], acc_u[SWIGLU ? nt : 0][2]);
        }
        if (lt1 < cnt) {
            float* out = a.dst + static_cast<size_t>(s_pairs[lt1]) * static_cast<size_t>(a.ld_dst);
            if (d_lo < a.w_rows) out[d_lo] = act_fn(acc_g[nt][1], acc_u[SWIGLU ? nt : 0][1]);
            if (d_hi < a.w_rows) out[d_hi] = act_fn(acc_g[nt][3], acc_u[SWIGLU ? nt : 0][3]);
        }
    }
#else
    (void) a;
#endif
}

std::mutex& init_mutex() {
    static std::mutex m;
    return m;
}

int query_sm120a_ready() {
    static std::atomic<int> state[64];  // 0 unknown, -1 unsupported, 1 ready
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    int v = state[dev].load(std::memory_order_acquire);
    if (v == 0) {
        std::lock_guard<std::mutex> lk(init_mutex());
        v = state[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            int major = 0;
            cudaFuncAttributes fa{};
            const bool hw_ok =
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                major >= 12 &&
                cudaFuncGetAttributes(&fa, prefill_mxfp8_kernel<true, true>) == cudaSuccess &&
                fa.ptxVersion >= 120;
            if (!hw_ok) {
                (void) cudaGetLastError();
                v = -1;
            } else {
                const bool smem_ok =
                    cudaFuncSetAttribute(prefill_mxfp8_kernel<true, true>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, kPrefillSmemBytes) == cudaSuccess &&
                    cudaFuncSetAttribute(prefill_mxfp8_kernel<false, true>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, kPrefillSmemBytes) == cudaSuccess &&
                    cudaFuncSetAttribute(prefill_mxfp8_kernel<true, false>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, kPrefillSmemBytes) == cudaSuccess &&
                    cudaFuncSetAttribute(prefill_mxfp8_kernel<false, false>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, kPrefillSmemBytes) == cudaSuccess;
                if (!smem_ok) {
                    (void) cudaGetLastError();
                    v = -1;
                } else {
                    v = 1;
                }
            }
            state[dev].store(v, std::memory_order_release);
        }
    }
    return v > 0 ? 1 : 0;
}

#endif  // !HIP

}  // namespace

// ---- Host Converter ------------------------------------------------------------------------------------------------

void convert_q8_0_host(const void* src_q8_0, void* dst_mxfp8, int64_t n_rows, int64_t n_cols) noexcept {
    const uint8_t* src = static_cast<const uint8_t*>(src_q8_0);
    uint8_t* dst = static_cast<uint8_t*>(dst_mxfp8);
    const int64_t total_groups = n_rows * (n_cols / kBlockElems);
    for (int64_t g = 0; g < total_groups; ++g) {
        uint8_t* out = dst + g * kBlockBytes;
        for (int sub = 0; sub < 4; ++sub) {
            const uint8_t* qblk = src + (g * 4 + sub) * 34;
            const uint16_t d_raw = static_cast<uint16_t>(qblk[0]) | (static_cast<uint16_t>(qblk[1]) << 8);
            const float d = fp16_bits_to_f32(d_raw);
            const int8_t* qs = reinterpret_cast<const int8_t*>(qblk + 2);

            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                vals[i] = d * static_cast<float>(qs[i]);
                const float a = std::fabs(vals[i]);
                if (a > amax) amax = a;
            }
            uint8_t sb = 0u;
            float inv = 0.0f;
            if (amax > 0.0f && std::isfinite(amax)) {
                const float ratio = amax * (1.0f / 448.0f);
                uint32_t bits = 0;
                std::memcpy(&bits, &ratio, sizeof(bits));
                int e = static_cast<int>((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                if (e < -127) e = -127;
                if (e > 127) e = 127;
                sb = static_cast<uint8_t>(e + 127);
                const uint32_t inv_bits = (sb == 0u) ? 0x7F000000u : (static_cast<uint32_t>(254 - sb) << 23);
                std::memcpy(&inv, &inv_bits, sizeof(inv));
            }
            out[sub] = sb;
            uint8_t* code_dst = out + 4 + sub * 32;
            for (int i = 0; i < 32; ++i) {
                code_dst[i] = hc_fp8::float_to_e4m3_rn(vals[i] * inv);
            }
        }
    }
}

// ---- Public Runtime API --------------------------------------------------------------------------------------------

bool enabled() noexcept {
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* v = std::getenv("STRATA_POLY_MXFP8_EXPERTS");
    return v != nullptr && (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y');
}

void set_override(int mode) noexcept { g_override.store(mode, std::memory_order_relaxed); }

bool device_supported() noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    return false;
#else
    return query_sm120a_ready() != 0;
#endif
}

void warm() noexcept {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    (void) query_sm120a_ready();
#endif
}

void convert_q8_0_gpu(const void* d_src_q8_0, void* d_dst_mxfp8, int64_t n_rows, int64_t n_cols, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    (void) d_src_q8_0; (void) d_dst_mxfp8; (void) n_rows; (void) n_cols; (void) stream;
    throw std::runtime_error("moe_mxfp8 is CUDA Blackwell sm_120a+ only");
#else
    if (n_rows <= 0 || n_cols <= 0) return;
    if ((n_cols % kBlockElems) != 0) throw std::runtime_error("moe_mxfp8 convert_q8_0_gpu: n_cols must be multiple of 128");
    const int64_t total_groups = n_rows * (n_cols / kBlockElems);
    const dim3 grid(static_cast<unsigned>((total_groups + 7) / 8));
    convert_q8_0_to_mxfp8_kernel<<<grid, 256, 0, cs(stream)>>>(
        static_cast<const uint8_t*>(d_src_q8_0), static_cast<uint8_t*>(d_dst_mxfp8), total_groups);
    ck("convert_q8_0_gpu");
#endif
}

void quantize_act_f32(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    (void) x; (void) rows; (void) cols; (void) ld; (void) act; (void) stream;
    throw std::runtime_error("moe_mxfp8 is CUDA Blackwell sm_120a+ only");
#else
    if (rows <= 0) return;
    if ((cols % kBlockElems) != 0) throw std::runtime_error("moe_mxfp8 quantize_act_f32: cols must be multiple of 128");
    const int gpr = static_cast<int>(cols >> 7);
    const int threads = (gpr <= 8) ? (gpr * 32) : 256;
    const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>((gpr + 7) / 8));
    uint8_t* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_f32_kernel<<<grid, threads, 0, cs(stream)>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols));
    ck("quantize_act_f32");
#endif
}

void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    (void) bounds; (void) n; (void) blk_off; (void) stream;
    throw std::runtime_error("moe_mxfp8 is CUDA Blackwell sm_120a+ only");
#else
    if (n <= 0 || n > kMaxExperts) throw std::runtime_error("moe_mxfp8 plan_blocks: bad n");
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    plan_blocks_kernel<<<1, p2, 0, cs(stream)>>>(bounds, n, blk_off);
    ck("plan_blocks");
#endif
}

bool run_prefill(const PrefillArgs& p, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    (void) p; (void) stream;
    return false;
#else
    if (p.blocks <= 0 || p.n <= 0) return true;
    if (!device_supported()) return false;
    if ((p.w_rows % kBR) != 0 || (p.w_cols % kBK) != 0 || p.n > kMaxExperts) return false;

    PrefillKernelArgs a{};
    a.base = p.base;
    a.blobs = p.blobs;
    a.stride = p.stride;
    a.w_off = p.w_off;
    a.a_codes = static_cast<const uint8_t*>(p.act);
    a.a_scales = a.a_codes + scale_off(p.act_rows, p.w_cols);
    a.bounds = p.bounds;
    a.blk_off = p.blk_off;
    a.ids = p.ids;
    a.dst_ids = p.dst_ids;
    a.dst = p.dst;
    a.ld_dst = p.ld_dst;
    a.n = p.n;
    a.w_cols = static_cast<int>(p.w_cols);
    a.half = static_cast<int>(p.w_rows / 2);
    a.gelu = p.gelu;
    a.clamp_limit = p.clamp_limit;

    const dim3 grid(static_cast<unsigned>(p.w_rows / kBR), static_cast<unsigned>(p.blocks));
    cudaStream_t s = cs(stream);
    if (p.ids && p.swiglu)       prefill_mxfp8_kernel<true, true><<<grid, kThreads, kPrefillSmemBytes, s>>>(a);
    else if (!p.ids && p.swiglu) prefill_mxfp8_kernel<false, true><<<grid, kThreads, kPrefillSmemBytes, s>>>(a);
    else if (p.ids && !p.swiglu) prefill_mxfp8_kernel<true, false><<<grid, kThreads, kPrefillSmemBytes, s>>>(a);
    else                         prefill_mxfp8_kernel<false, false><<<grid, kThreads, kPrefillSmemBytes, s>>>(a);
    ck("run_prefill");
    return true;
#endif
}

bool run_decode(const DecodeArgs& p, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    (void) p; (void) stream;
    return false;
#else
    const int rr = p.n_tok * p.n_used;
    if (rr <= 0) return true;
    if (!device_supported()) return false;
    if (p.n_tok < 1 || p.n_tok > 16 || p.n_used < 1 || (p.w_cols % kBK) != 0 || p.w_rows <= 0) return false;

    DecodeKernelArgs a{};
    a.table = p.table;
    a.ids = p.ids;
    a.w_off = p.w_off;
    a.up_off = p.up_off;
    a.a_codes = static_cast<const uint8_t*>(p.act);
    a.a_scales = a.a_codes + scale_off(p.act_rows, p.w_cols);
    a.dst = p.dst;
    a.ld_dst = p.ld_dst;
    a.rr = rr;
    a.n_used = p.n_used;
    a.w_rows = p.w_rows;
    a.w_cols = p.w_cols;
    a.per_tok_act = p.per_tok_act;
    a.gelu = p.gelu;
    a.clamp_limit = p.clamp_limit;

    const unsigned gx = static_cast<unsigned>(p.swiglu ? ((p.w_rows + 31) / 32) : ((p.w_rows + 63) / 64));
    const dim3 grid(gx, static_cast<unsigned>(rr));
    cudaStream_t s = cs(stream);
    if (p.swiglu) {
        if (p.n_tok <= 8) decode_mxfp8_kernel<true, 1><<<grid, 64, 0, s>>>(a);
        else              decode_mxfp8_kernel<true, 2><<<grid, 64, 0, s>>>(a);
    } else {
        if (p.n_tok <= 8) decode_mxfp8_kernel<false, 1><<<grid, 128, 0, s>>>(a);
        else              decode_mxfp8_kernel<false, 2><<<grid, 128, 0, s>>>(a);
    }
    ck("run_decode");
    return true;
#endif
}

}  // namespace strata::poly::moe_mxfp8
