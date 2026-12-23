// src/poly/mmq_hip_wmma.cu - Poly-owned compact-LDS (K_STAGE=128, <32 KiB -> 2 blocks/WGP) AMD gfx11/gfx12
// Wave32 INT8 WMMA grouped GEMM for Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14).
//
// Key wins over upstream K_STAGE=256 i8_mma.cuh on gfx1151 (64 KiB LDS/WGP):
//   1. Unlocks full NJ=8 (128x64) tiles for Q4_K and Q5_K (upstream overflowed 64 KiB by 640 B -> NJ=4/2).
//   2. XOR-swizzled LD=32 + K_STAGE=128 shrinks LDS below 32 KiB even at NJ=8 (27.5-30.5 KiB -> 2 blocks / 16 waves per WGP).
//   3. PER=1 weight staging halves VGPR prefetch pressure (1 sub-block/thread vs 2) and uses native 2-byte aligned
//      32-bit global loads (address_space(1)) with LDS-only barriers (lgkmcnt(0) + s_barrier).
//   4. Exact 0-ULP bit-for-bit accumulation order per 32-value block (or 16-value half-block for Q6_K).
#include "mmq_hip_wmma.hpp"

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)

#include "strata/kernels/gfx_arch.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace strata::poly {
namespace {

std::atomic<int> g_hip_i8_k128_override{-1};

int hip_i8_k128_arch() {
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

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define K128_WMMA 11
#elif defined(__gfx1200__) || defined(__gfx1201__)
#define K128_WMMA 12
#else
#define K128_WMMA 0
#endif

using GPtr = const __attribute__((address_space(1))) uint8_t*;
using GPtr16 = const __attribute__((address_space(1))) uint16_t*;
using GPtr32 = const __attribute__((address_space(1))) uint32_t*;
typedef uint32_t k128_u32a2 __attribute__((aligned(2)));
typedef uint4 k128_u128a2 __attribute__((aligned(2)));
using GPtr32a2 = const __attribute__((address_space(1))) k128_u32a2*;
using GPtr128 = const __attribute__((address_space(1))) uint4*;
using GPtr128a2 = const __attribute__((address_space(1))) k128_u128a2*;

#if K128_WMMA
__device__ __forceinline__ uint4 ld_g128(GPtr p) { return *reinterpret_cast<GPtr128>(p); }
__device__ __forceinline__ uint4 ld_g128a2(GPtr p) { return *reinterpret_cast<GPtr128a2>(p); }
__device__ __forceinline__ uint32_t ld_g32a2(GPtr p) { return *reinterpret_cast<GPtr32a2>(p); }
__device__ __forceinline__ uint32_t ld_g16(GPtr p) { return *reinterpret_cast<GPtr16>(p); }
__device__ __forceinline__ float bits_to_f16(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }

typedef int k128_v8 __attribute__((ext_vector_type(8)));
#if K128_WMMA == 12
typedef int k128_frag __attribute__((ext_vector_type(2)));
#else
typedef int k128_frag __attribute__((ext_vector_type(4)));
#endif

__device__ __forceinline__ k128_v8 k128_wmma(k128_frag a, k128_frag b, k128_v8 c) {
#if K128_WMMA == 12
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#endif
}

__device__ __forceinline__ k128_frag k128_frag16(const uint32_t* p, int hi) {
#if K128_WMMA == 12
    const uint2 v = *reinterpret_cast<const uint2*>(p + 2 * hi);
    return k128_frag{(int) v.x, (int) v.y};
#else
    (void) hi;
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    return k128_frag{(int) v.x, (int) v.y, (int) v.z, (int) v.w};
#endif
}

__device__ __forceinline__ void k128_lds_bar() {
#if K128_WMMA == 12
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));   // lgkmcnt(0) only: does NOT stall global loads in flight!
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#endif
}
__host__ __device__ constexpr int k128_xpos(int m) {
#if K128_WMMA == 11
    return (m & ~15) | ((m & 1) << 3) | ((m >> 1) & 7);
#else
    return m;
#endif
}

// XOR-swizzled 16-byte chunk offset inside a 128-byte (32-word = 8 x uint4) LDS row:
// 0 bytes of padding AND 0 bank conflicts for 16-byte ds_load_b128 / ds_store_b128!
__device__ __forceinline__ int k128_swz(int row, int col4) { return (row << 5) | ((col4 ^ (row & 7)) << 2); }
#endif

constexpr int kNT = 256;
constexpr int kWR = 64;

template <int T> constexpr bool kHasMin = (T == 12 || T == 13);
template <int T> constexpr bool kTwoSc = (T == 11 || T == 14);
template <int T> constexpr int kRawWords = (T == 8) ? 9 : (T == 11) ? 20 : (T == 12) ? 12 : (T == 13) ? 20 : 18;

template <int T, int NJ>
struct K128Smem {
    static constexpr int MT = 16 * NJ;
    static constexpr int W_WORDS = kWR * 32;         // 8,192 B
    static constexpr int X_WORDS = MT * 32;          // 16,384 B at NJ=8
    static constexpr int WS_PER_ROW = (kHasMin<T> || kTwoSc<T>) ? 8 : 4;
    static constexpr int WS_WORDS = kWR * WS_PER_ROW;
    static constexpr int XQ_STR = kHasMin<T> ? (2 * MT) : MT;
    static constexpr int XQ_WORDS = 4 * XQ_STR;
    static constexpr int o_w = 0;
    static constexpr int o_x = o_w + W_WORDS;
    static constexpr int o_ws = o_x + X_WORDS;
    static constexpr int o_xq = o_ws + WS_WORDS;
    static constexpr int o_id = o_xq + XQ_WORDS;
    static constexpr int total_words = o_id + MT;
    static constexpr size_t bytes = (size_t) total_words * 4u;
};

static_assert(K128Smem<8, 8>::bytes <= 32768u, "Q8_0 NJ=8 must fit in <= 32 KiB for 2 blocks/WGP");
static_assert(K128Smem<11, 8>::bytes <= 32768u, "Q3_K NJ=8 must fit in <= 32 KiB for 2 blocks/WGP");
static_assert(K128Smem<12, 8>::bytes <= 32768u, "Q4_K NJ=8 must fit in <= 32 KiB for 2 blocks/WGP");
static_assert(K128Smem<13, 8>::bytes <= 32768u, "Q5_K NJ=8 must fit in <= 32 KiB for 2 blocks/WGP");
static_assert(K128Smem<14, 8>::bytes <= 32768u, "Q6_K NJ=8 must fit in <= 32 KiB for 2 blocks/WGP");

#if K128_WMMA
// Load 1 sub-block (32 values) of stage `st` (each stage = 128 values, sub-block wp = 0..3).
// Vectorized 128-bit loads + cross-stage register caching for 256-value super-blocks (Q3_K/Q4_K/Q5_K).
template <int T, int ODD = 0>
__device__ __forceinline__ void k128_wload(GPtr row, int st, int wp, uint32_t (&r)[kRawWords<T>]) {
    if constexpr (T == 8) {
        GPtr b = row + (size_t) (4 * st + wp) * 34u;
        const uint4 v0 = ld_g128a2(b + 2);
        const uint4 v1 = ld_g128a2(b + 18);
        r[0] = v0.x; r[1] = v0.y; r[2] = v0.z; r[3] = v0.w;
        r[4] = v1.x; r[5] = v1.y; r[6] = v1.z; r[7] = v1.w;
        r[8] = ld_g16(b);
    } else if constexpr (T == 11) {
        const int sb = st >> 1;
        GPtr b = row + (size_t) sb * 110u;
        GPtr qs = b + 32 + 32 * ODD;
        const uint4 q0 = ld_g128a2(qs);
        const uint4 q1 = ld_g128a2(qs + 16);
        r[0] = q0.x; r[1] = q0.y; r[2] = q0.z; r[3] = q0.w;
        r[4] = q1.x; r[5] = q1.y; r[6] = q1.z; r[7] = q1.w;
        if constexpr (ODD == 0) {
            const uint4 h0 = ld_g128a2(b);
            const uint4 h1 = ld_g128a2(b + 16);
            r[8] = h0.x; r[9] = h0.y; r[10] = h0.z; r[11] = h0.w;
            r[12] = h1.x; r[13] = h1.y; r[14] = h1.z; r[15] = h1.w;
            r[16] = ld_g32a2(b + 96);
            r[17] = ld_g32a2(b + 100);
            r[18] = ld_g32a2(b + 104);
            r[19] = ld_g16(b + 108);
        }
    } else if constexpr (T == 12 || T == 13) {
        constexpr size_t kBB = (T == 12) ? 144u : 176u;
        constexpr size_t kQS = (T == 12) ? 16u : 48u;
        const int sb = st >> 1;
        const int ib = (ODD << 2) + wp;
        GPtr b = row + (size_t) sb * kBB;
        GPtr q = b + kQS + (size_t) (ib >> 1) * 32u;
        const uint4 q0 = ld_g128(q);
        const uint4 q1 = ld_g128(q + 16);
        r[0] = q0.x; r[1] = q0.y; r[2] = q0.z; r[3] = q0.w;
        r[4] = q1.x; r[5] = q1.y; r[6] = q1.z; r[7] = q1.w;
        if constexpr (ODD == 0) {
            const uint4 hdr = ld_g128(b);
            r[8] = hdr.x; r[9] = hdr.y; r[10] = hdr.z; r[11] = hdr.w;
            if constexpr (T == 13) {
                const uint4 h0 = ld_g128(b + 16);
                const uint4 h1 = ld_g128(b + 32);
                r[12] = h0.x; r[13] = h0.y; r[14] = h0.z; r[15] = h0.w;
                r[16] = h1.x; r[17] = h1.y; r[18] = h1.z; r[19] = h1.w;
            }
        }
    } else if constexpr (T == 14) {
        const int sb = st >> 1;
        const int ib = ((st & 1) << 2) + wp;
        const int h = ib >> 2;
        const int k4 = ib & 3;
        GPtr b = row + (size_t) sb * 210u;
        GPtr ql = b + 64 * h + 32 * (k4 & 1);
        GPtr qh = b + 128 + 32 * h;
        const uint4 l0 = ld_g128a2(ql);
        const uint4 l1 = ld_g128a2(ql + 16);
        const uint4 h0 = ld_g128a2(qh);
        const uint4 h1 = ld_g128a2(qh + 16);
        r[0] = l0.x; r[1] = l0.y; r[2] = l0.z; r[3] = l0.w;
        r[4] = l1.x; r[5] = l1.y; r[6] = l1.z; r[7] = l1.w;
        r[8] = h0.x; r[9] = h0.y; r[10] = h0.z; r[11] = h0.w;
        r[12] = h1.x; r[13] = h1.y; r[14] = h1.z; r[15] = h1.w;
        r[16] = ld_g16(b + 192 + 2 * ib);
        r[17] = ld_g16(b + 208);
    }
}

template <int T>
__device__ __forceinline__ void k128_wdecode(const uint32_t (&r)[kRawWords<T>], int st, int wp,
                                             uint32_t (&q)[8], float& s0, float& s1) {
    if constexpr (T == 8) {
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = r[k];
        s0 = bits_to_f16(r[8]);
        s1 = 0.0f;
    } else if constexpr (T == 11) {
        const int ib = ((st & 1) << 2) + wp;
        const int sh = 2 * (ib & 3);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t lo = (r[k] >> sh) & 0x03030303u;
            const uint32_t hi = ((r[8 + k] >> ib) & 0x01010101u) << 2;
            q[k] = (((lo | hi) | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
        }
        const int a = ib >> 1;
        const int c = 2 * (ib & 1);
        const uint32_t lw = ((a & 1) ? r[17] : r[16]) >> (4 * (a >> 1));
        const int u0 = (int) (((lw >> (8 * c)) & 15u) | (((r[18] >> (8 * c + 2 * a)) & 3u) << 4));
        const int u1 = (int) (((lw >> (8 * c + 8)) & 15u) | (((r[18] >> (8 * c + 8 + 2 * a)) & 3u) << 4));
        const float d = bits_to_f16(r[19]);
        s0 = d * (float) (u0 - 32);
        s1 = d * (float) (u1 - 32);
    } else if constexpr (T == 12 || T == 13) {
        const int ib = ((st & 1) << 2) + wp;
        auto sb_byte = [&](int j) -> uint32_t {
            const int jw = j >> 2;
            return ((jw == 0 ? r[9] : jw == 1 ? r[10] : r[11]) >> (8 * (j & 3))) & 255u;
        };
        uint32_t sc, m;
        if (ib < 4) {
            sc = sb_byte(ib) & 63u;
            m = sb_byte(ib + 4) & 63u;
        } else {
            sc = (sb_byte(ib + 4) & 15u) | ((sb_byte(ib - 4) >> 6) << 4);
            m = (sb_byte(ib + 4) >> 4) | ((sb_byte(ib) >> 6) << 4);
        }
        const uint32_t nsh = 4u * (uint32_t) (ib & 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t v = (r[k] >> nsh) & 0x0F0F0F0Fu;
            if constexpr (T == 13) v |= ((r[12 + k] >> ib) & 0x01010101u) << 4;
            q[k] = v;
        }
        s0 = bits_to_f16(r[8]) * (float) sc;
        s1 = -bits_to_f16(r[8] >> 16) * (float) m;
    } else if constexpr (T == 14) {
        const int ib = ((st & 1) << 2) + wp;
        const int k4 = ib & 3;
        const uint32_t lsh = 4u * (uint32_t) (k4 >> 1);
        const uint32_t hsh = 2u * (uint32_t) k4;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t lo = (r[k] >> lsh) & 0x0F0F0F0Fu;
            const uint32_t hi = ((r[8 + k] >> hsh) & 0x03030303u) << 4;
            q[k] = (((lo | hi) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
        const float d = bits_to_f16(r[17]);
        s0 = d * (float) (int) (int8_t) (r[16] & 255u);
        s1 = d * (float) (int) (int8_t) ((r[16] >> 8) & 255u);
    }
}
#endif

template <int T, int NJ>
__global__ void __launch_bounds__(kNT, 2)
hip_i8_k128_kernel(const uint8_t* __restrict__ W, size_t mat_bytes, size_t row_bytes, int n_out, int K,
                   const uint8_t* __restrict__ X, const float* __restrict__ XD, const float* __restrict__ XS,
                   const int32_t* __restrict__ bounds, int ch_per_e, const int32_t* __restrict__ ids,
                   const int32_t* __restrict__ from, const long long* __restrict__ at,
                   float* __restrict__ Y, long long ldy) {
#if K128_WMMA
    using SM = K128Smem<T, NJ>;
    constexpr int MT = SM::MT;
    constexpr int WS_PER_ROW = SM::WS_PER_ROW;
    constexpr int XQ_STR = SM::XQ_STR;
    constexpr bool HAS_MIN = kHasMin<T>;
    constexpr bool TWO = kTwoSc<T>;

    __shared__ __align__(16) uint32_t smem[SM::total_words];
    uint32_t* const s_w = smem + SM::o_w;
    uint32_t* const s_x = smem + SM::o_x;
    float* const s_ws = reinterpret_cast<float*>(smem + SM::o_ws);
    float* const s_xq = reinterpret_cast<float*>(smem + SM::o_xq);
    int* const s_id = reinterpret_cast<int*>(smem + SM::o_id);

    const int e = (int) blockIdx.y / ch_per_e;
    const int ch = (int) blockIdx.y - e * ch_per_e;
    const int c0 = bounds[e] + ch * MT;
    const int r1 = bounds[e + 1];
    if (c0 >= r1) return;
    const int ntok = min(MT, r1 - c0);
    const int n0 = (int) blockIdx.x * kWR;
    const int tid = threadIdx.x;

    const uint8_t* const mat = W + (at ? (size_t) at[e] : (size_t) e * mat_bytes);
    if (tid < MT) s_id[tid] = (tid < ntok) ? (ids ? ids[c0 + tid] : (c0 + tid)) : -1;

    const int wr = tid >> 2;
    const int wp = tid & 3;
    const bool w_in = (n0 + wr < n_out);
    GPtr const w_row_ptr = (GPtr) (mat + (size_t) (w_in ? (n0 + wr) : n0) * row_bytes);

    constexpr int NX = (MT * 8 + kNT - 1) / kNT;     // 16B chunks per thread per stage (4 at NJ=8, 2 at NJ=4, 1 at NJ<=2)
    constexpr int NSC = (MT * 4 + kNT - 1) / kNT;    // scale floats per thread per stage (2 at NJ=8, 1 at NJ<=4)
    const int x_col4 = tid & 7;                      // 0..7 (16-byte chunk inside 128-byte stage)
    const int x_t0 = tid >> 3;                       // 0..31

    int xrow[NX], srow[NSC];
#pragma unroll
    for (int n = 0; n < NX; ++n) {
        const int tok = 32 * n + x_t0;
        xrow[n] = (tok < ntok) ? (from ? from[c0 + tok] : (c0 + tok)) : 0;
    }
#pragma unroll
    for (int c = 0; c < NSC; ++c) {
        const int i = tid + c * kNT;
        const int tok = i >> 2;
        srow[c] = (i < MT * 4 && tok < ntok) ? (from ? from[c0 + tok] : (c0 + tok)) : 0;
    }

    uint32_t wraw[kRawWords<T>];
    uint4 xr[NX];
    float xdr[NSC];
    float xsr[HAS_MIN ? NSC : 1];
    const int nb_k = K >> 5;

    auto fetch = [&](int st, auto odd_tag) {
        constexpr int ODD = decltype(odd_tag)::value;
        const bool w_ok = w_in && (st * 128 + wp * 32 < K);
        k128_wload<T, ODD>(w_row_ptr, w_ok ? st : 0, w_ok ? wp : 0, wraw);
#pragma unroll
        for (int n = 0; n < NX; ++n) {
            const int tok = 32 * n + x_t0;
            const bool ok = (tok < ntok) && (st * 128 + x_col4 * 16 < K);
            const size_t xoff = ok ? ((size_t) xrow[n] * (size_t) K + (size_t) st * 128u + (size_t) x_col4 * 16u) : 0u;
            xr[n] = *reinterpret_cast<const uint4*>(X + xoff);
        }
#pragma unroll
        for (int c = 0; c < NSC; ++c) {
            const int i = tid + c * kNT;
            const int tok = i >> 2;
            const int kb = i & 3;
            const bool ok = (i < MT * 4) && (tok < ntok) && (st * 4 + kb < nb_k);
            const size_t soff = ok ? ((size_t) srow[c] * (size_t) nb_k + (size_t) st * 4u + (size_t) kb) : 0u;
            xdr[c] = XD[soff];
            if constexpr (HAS_MIN) xsr[c] = XS[soff];
        }
    };

    auto put = [&](int st) {
        uint32_t q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float s0 = 0.0f, s1 = 0.0f;
        if (w_in && (st * 128 + wp * 32 < K)) {
            k128_wdecode<T>(wraw, st, wp, q, s0, s1);
        }
        *reinterpret_cast<uint4*>(s_w + k128_swz(wr, 2 * wp + 0)) = make_uint4(q[0], q[1], q[2], q[3]);
        *reinterpret_cast<uint4*>(s_w + k128_swz(wr, 2 * wp + 1)) = make_uint4(q[4], q[5], q[6], q[7]);
        if constexpr (HAS_MIN || TWO) {
            *reinterpret_cast<float2*>(s_ws + wr * WS_PER_ROW + 2 * wp) = make_float2(s0, s1);
        } else {
            s_ws[wr * WS_PER_ROW + wp] = s0;
        }
#pragma unroll
        for (int n = 0; n < NX; ++n) {
            const int tok = 32 * n + x_t0;
            if (tok < MT) {
                const bool ok = (tok < ntok) && (st * 128 + x_col4 * 16 < K);
                *reinterpret_cast<uint4*>(s_x + k128_swz(tok, x_col4)) = ok ? xr[n] : make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (int c = 0; c < NSC; ++c) {
            const int i = tid + c * kNT;
            if (i < MT * 4) {
                const int tok = i >> 2;
                const int kb = i & 3;
                const bool ok = (tok < ntok) && (st * 4 + kb < nb_k);
                float* p = s_xq + kb * XQ_STR + k128_xpos(tok);
                p[0] = ok ? xdr[c] : 0.0f;
                if constexpr (HAS_MIN) p[MT] = ok ? xsr[c] : 0.0f;
            }
        }
    };

    // Wave tiling: 8 waves across 4 tiles of 16 weight rows x NJ tiles of 16 activation rows.
    constexpr int NW = kNT / 32;
    constexpr int WN = (NJ >= 4) ? 2 : 4;
    constexpr int TN = 4 / WN;
    constexpr int WM = (NJ < (NW / WN)) ? NJ : (NW / WN);
    constexpr int TM = NJ / WM;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wave = tid >> 5;
    const int wn = wave % WN;
    const int wm = wave / WN;

    float acc[TM][TN][8];
#pragma unroll
    for (int u = 0; u < TM; ++u)
#pragma unroll
        for (int t = 0; t < TN; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[u][t][i] = 0.0f;

    auto products = [&](auto full_tag) {
        constexpr bool FULL = decltype(full_tag)::value;
        if constexpr (TWO) {
            // Q3_K / Q6_K: 8 half-blocks of 16 values per 128-val stage.
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                k128_frag B[TN];
                float w[TN];
#pragma unroll
                for (int t = 0; t < TN; ++t) {
                    const int row = 16 * (wn * TN + t) + l16;
                    B[t] = k128_frag16(s_w + k128_swz(row, q), hi);
                    w[t] = s_ws[row * WS_PER_ROW + q];
                }
#pragma unroll
                for (int u = 0; u < TM; ++u) {
                    const int m0 = 16 * (wm + WM * u);
                    if (!FULL && m0 >= ntok) break;
                    const k128_frag A = k128_frag16(s_x + k128_swz(m0 + l16, q), hi);
                    const float4* xp = reinterpret_cast<const float4*>(s_xq + (q >> 1) * XQ_STR + m0 + 8 * hi);
                    const float4 xa = xp[0], xb = xp[1];
                    const float x[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                    for (int t = 0; t < TN; ++t) {
                        const k128_v8 c = k128_wmma(A, B[t], k128_v8{0, 0, 0, 0, 0, 0, 0, 0});
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[u][t][i] = fmaf((float) c[i], w[t] * x[i], acc[u][t][i]);
                    }
                }
            }
        } else {
            // Q8_0 / Q4_K / Q5_K: 4 blocks of 32 values per 128-val stage.
#pragma unroll 2
            for (int kb = 0; kb < 4; ++kb) {
                k128_frag B0[TN], B1[TN];
                float w[TN], mn[TN];
#pragma unroll
                for (int t = 0; t < TN; ++t) {
                    const int row = 16 * (wn * TN + t) + l16;
                    B0[t] = k128_frag16(s_w + k128_swz(row, 2 * kb + 0), hi);
                    B1[t] = k128_frag16(s_w + k128_swz(row, 2 * kb + 1), hi);
                    if constexpr (HAS_MIN) {
                        const float2 v = *reinterpret_cast<const float2*>(s_ws + row * WS_PER_ROW + 2 * kb);
                        w[t] = v.x;
                        mn[t] = v.y;
                    } else {
                        w[t] = s_ws[row * WS_PER_ROW + kb];
                        mn[t] = 0.0f;
                    }
                }
#pragma unroll
                for (int u = 0; u < TM; ++u) {
                    const int m0 = 16 * (wm + WM * u);
                    if (!FULL && m0 >= ntok) break;
                    const k128_frag A0 = k128_frag16(s_x + k128_swz(m0 + l16, 2 * kb + 0), hi);
                    const k128_frag A1 = k128_frag16(s_x + k128_swz(m0 + l16, 2 * kb + 1), hi);
                    const float4* xp = reinterpret_cast<const float4*>(s_xq + kb * XQ_STR + m0 + 8 * hi);
                    const float4 xa = xp[0], xb = xp[1];
                    const float x[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                    float sm[8];
                    if constexpr (HAS_MIN) {
                        const float4* sp = reinterpret_cast<const float4*>(s_xq + kb * XQ_STR + MT + m0 + 8 * hi);
                        const float4 sa4 = sp[0], sb4 = sp[1];
                        sm[0] = sa4.x; sm[1] = sa4.y; sm[2] = sa4.z; sm[3] = sa4.w;
                        sm[4] = sb4.x; sm[5] = sb4.y; sm[6] = sb4.z; sm[7] = sb4.w;
                    }
#pragma unroll
                    for (int t = 0; t < TN; ++t) {
                        k128_v8 c = k128_wmma(A0, B0[t], k128_v8{0, 0, 0, 0, 0, 0, 0, 0});
                        c = k128_wmma(A1, B1[t], c);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc[u][t][i] = fmaf((float) c[i], w[t] * x[i], acc[u][t][i]);
                            if constexpr (HAS_MIN) acc[u][t][i] = fmaf(mn[t], sm[i], acc[u][t][i]);
                        }
                    }
                }
            }
        }
    };

    const int stages = (K + 127) / 128;
    if constexpr (T == 11 || T == 12 || T == 13) {
        // Unroll pairs of 128-val stages (1 full 256-val super-block) so `ODD` is a compile-time constant
        // and LLVM keeps super-block header/scales/qh/hmask live in registers with zero branches.
        fetch(0, std::integral_constant<int, 0>{});
        for (int st = 0; st < stages; st += 2) {
            if (st > 0) k128_lds_bar();
            put(st);
            k128_lds_bar();
            fetch(st + 1, std::integral_constant<int, 1>{});
            if (wm < WM) {
                if (16 * (wm + WM * (TM - 1)) < ntok) products(std::true_type{});
                else products(std::false_type{});
            }
            k128_lds_bar();
            put(st + 1);
            k128_lds_bar();
            if (st + 2 < stages) fetch(st + 2, std::integral_constant<int, 0>{});
            if (wm < WM) {
                if (16 * (wm + WM * (TM - 1)) < ntok) products(std::true_type{});
                else products(std::false_type{});
            }
        }
    } else {
        fetch(0, std::integral_constant<int, 0>{});
        for (int st = 0; st < stages; ++st) {
            if (st > 0) k128_lds_bar();
            put(st);
            k128_lds_bar();
            if (st + 1 < stages) fetch(st + 1, std::integral_constant<int, 0>{});
            if (wm < WM) {
                if (16 * (wm + WM * (TM - 1)) < ntok) products(std::true_type{});
                else products(std::false_type{});
            }
        }
    }

    if (wm >= WM) return;
#pragma unroll
    for (int u = 0; u < TM; ++u) {
        const int m0 = 16 * (wm + WM * u);
        if (m0 >= ntok) break;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#if K128_WMMA == 12
            const int m = m0 + 8 * hi + i;
#else
            const int m = m0 + 2 * i + hi;
#endif
            const int id = s_id[m];
            if (id < 0) continue;
            float* const out = Y + (size_t) id * (size_t) ldy;
#pragma unroll
            for (int t = 0; t < TN; ++t) {
                const int n = n0 + 16 * (wn * TN + t) + l16;
                if (n < n_out) out[n] = acc[u][t][i];
            }
        }
    }
#else
    (void) W; (void) mat_bytes; (void) row_bytes; (void) n_out; (void) K; (void) X; (void) XD; (void) XS;
    (void) bounds; (void) ch_per_e; (void) ids; (void) from; (void) at; (void) Y; (void) ldy;
    __builtin_trap();
#endif
}

template <int T>
bool launch_k128_type(cudaStream_t s, const uint8_t* W, size_t mat_bytes, size_t row_bytes, int n_out, int K,
                      const uint8_t* X, const float* XD, const float* XS, const int32_t* bounds, int n_mats,
                      int max_rows, const int32_t* ids, const int32_t* from, const long long* at,
                      float* Y, long long ldy) {
    int nj = (max_rows <= 16) ? 1 : (max_rows <= 32) ? 2 : (max_rows <= 64) ? 4 : 8;
    const long long gx = (long long) ((n_out + kWR - 1) / kWR);
    if (n_mats == 1 && nj > 2) {
        while (nj > 2 && gx * ((max_rows + 16 * nj - 1) / (16 * nj)) < 20) nj >>= 1;
    }
    const long long ch = (max_rows + 16 * nj - 1) / (16 * nj);
    const long long gy = (long long) n_mats * ch;
    if (ch <= 0 || ch > 65535) return false;
    if (gy > 65535) {
        const int per = (int) (65535 / ch);
        for (int m0 = 0; m0 < n_mats; m0 += per) {
            const int cnt = (n_mats - m0 < per) ? (n_mats - m0) : per;
            if (!launch_k128_type<T>(s, at ? W : (W + (size_t) m0 * mat_bytes), mat_bytes, row_bytes, n_out, K,
                                     X, XD, XS, bounds + m0, cnt, max_rows, ids, from, at ? (at + m0) : nullptr,
                                     Y, ldy))
                return false;
        }
        return true;
    }
    const dim3 grid((unsigned) ((n_out + kWR - 1) / kWR), (unsigned) gy);
    if (nj == 1)
        hip_i8_k128_kernel<T, 1><<<grid, kNT, 0, s>>>(W, mat_bytes, row_bytes, n_out, K, X, XD, XS, bounds, (int) ch,
                                                      ids, from, at, Y, ldy);
    else if (nj == 2)
        hip_i8_k128_kernel<T, 2><<<grid, kNT, 0, s>>>(W, mat_bytes, row_bytes, n_out, K, X, XD, XS, bounds, (int) ch,
                                                      ids, from, at, Y, ldy);
    else if (nj == 4)
        hip_i8_k128_kernel<T, 4><<<grid, kNT, 0, s>>>(W, mat_bytes, row_bytes, n_out, K, X, XD, XS, bounds, (int) ch,
                                                      ids, from, at, Y, ldy);
    else
        hip_i8_k128_kernel<T, 8><<<grid, kNT, 0, s>>>(W, mat_bytes, row_bytes, n_out, K, X, XD, XS, bounds, (int) ch,
                                                      ids, from, at, Y, ldy);
    return cudaGetLastError() == cudaSuccess;
}

size_t k128_row_bytes(int ty, int K) {
    if (ty == 8) return (size_t) (K / 32) * 34u;
    if (ty == 11) return (size_t) (K / 256) * 110u;
    if (ty == 12) return (size_t) (K / 256) * 144u;
    if (ty == 13) return (size_t) (K / 256) * 176u;
    if (ty == 14) return (size_t) (K / 256) * 210u;
    return 0u;
}

// ---- Fused GR Up-Projection + Sigmoid(Gate) * gr_xn Mean (hc=4, hc_lr=256) ----
// Keeps ALL K=256 of gr_lo_ (64 rows x 256 B = 16 KiB) permanently resident in LDS while streaming
// the 4 hc streams of W_up [4 * n_embd, 256]. Total LDS <= 30.7 KiB -> 2 blocks/WGP!
template <int T>
struct GrUpSmem {
    static constexpr int MT = 64;                    // NJ = 4 (WN=2, TN=2, WM=4, TM=1)
    static constexpr int W_WORDS = kWR * 32;         // 8,192 B (1 stage of 128 vals)
    static constexpr int X_WORDS = 2 * MT * 32;      // 16,384 B (both stages: all K=256 vals!)
    static constexpr int WS_PER_ROW = (kHasMin<T> || kTwoSc<T>) ? 8 : 4;
    static constexpr int WS_WORDS = kWR * WS_PER_ROW;
    static constexpr int XQ_STR = kHasMin<T> ? (2 * MT) : MT;
    static constexpr int XQ_WORDS = 8 * XQ_STR;      // all 8 32-val blocks of K=256
    static constexpr int o_w = 0;
    static constexpr int o_x = o_w + W_WORDS;
    static constexpr int o_ws = o_x + X_WORDS;
    static constexpr int o_xq = o_ws + WS_WORDS;
    static constexpr int total_words = o_xq + XQ_WORDS;
    static constexpr size_t bytes = (size_t) total_words * 4u;
};

static_assert(GrUpSmem<8>::bytes <= 32768u, "GrUp Q8_0 must fit in <= 32 KiB");
static_assert(GrUpSmem<11>::bytes <= 32768u, "GrUp Q3_K must fit in <= 32 KiB");
static_assert(GrUpSmem<12>::bytes <= 32768u, "GrUp Q4_K must fit in <= 32 KiB");
static_assert(GrUpSmem<13>::bytes <= 32768u, "GrUp Q5_K must fit in <= 32 KiB");
static_assert(GrUpSmem<14>::bytes <= 32768u, "GrUp Q6_K must fit in <= 32 KiB");

template <int T>
__global__ void __launch_bounds__(kNT, 2)
hip_gr_up_gate_mean_k128_kernel(const uint8_t* __restrict__ W_up, size_t row_bytes, int n_embd,
                                const uint8_t* __restrict__ X, const float* __restrict__ XD,
                                const float* __restrict__ XS, const float* __restrict__ gr_xn,
                                float* __restrict__ out_mixed, int rows) {
#if K128_WMMA
    using SM = GrUpSmem<T>;
    constexpr int MT = SM::MT;
    constexpr int WS_PER_ROW = SM::WS_PER_ROW;
    constexpr int XQ_STR = SM::XQ_STR;
    constexpr bool HAS_MIN = kHasMin<T>;
    constexpr bool TWO = kTwoSc<T>;

    __shared__ __align__(16) uint32_t smem[SM::total_words];
    uint32_t* const s_w = smem + SM::o_w;
    uint32_t* const s_x = smem + SM::o_x;
    float* const s_ws = reinterpret_cast<float*>(smem + SM::o_ws);
    float* const s_xq = reinterpret_cast<float*>(smem + SM::o_xq);

    const int d0 = (int) blockIdx.x * kWR;
    const int row0 = (int) blockIdx.y * MT;
    if (row0 >= rows) return;
    const int ntok = min(MT, rows - row0);
    const int tid = threadIdx.x;

    // 1. Load ALL K=256 of gr_lo_ (64 rows) into LDS once (reused across all hc=4 streams!).
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = tid + p * kNT;
        const int tok = idx >> 4;        // 0..63
        const int c16 = idx & 15;        // 0..15 (16 x 16B = 256B)
        const int st = c16 >> 3;         // 0 or 1
        const int col4 = c16 & 7;        // 0..7
        const uint4 v = (tok < ntok)
                            ? *reinterpret_cast<const uint4*>(X + (size_t) (row0 + tok) * 256u + (size_t) c16 * 16u)
                            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(s_x + st * (MT * 32) + k128_swz(tok, col4)) = v;
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = tid + p * kNT;
        const int tok = idx >> 3;        // 0..63
        const int kb = idx & 7;          // 0..7
        const bool ok = (tok < ntok);
        const size_t soff = ok ? ((size_t) (row0 + tok) * 8u + (size_t) kb) : 0u;
        float* dst = s_xq + kb * XQ_STR + k128_xpos(tok);
        dst[0] = ok ? XD[soff] : 0.0f;
        if constexpr (HAS_MIN) dst[MT] = ok ? XS[soff] : 0.0f;
    }

    const int wr = tid >> 2;
    const int wp = tid & 3;
    const bool w_in = (d0 + wr < n_embd);
    const size_t col_row = (size_t) (w_in ? (d0 + wr) : d0);
    const size_t stream_bytes = (size_t) n_embd * row_bytes;
    uint32_t wraw[kRawWords<T>];

    auto fetch_w = [&](int c, auto odd_tag) {
        constexpr int ODD = decltype(odd_tag)::value;
        GPtr row_ptr = (GPtr) (W_up + (size_t) c * stream_bytes + col_row * row_bytes);
        k128_wload<T, ODD>(row_ptr, ODD, wp, wraw);
    };

    auto put_w = [&](int st) {
        uint32_t q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float s0 = 0.0f, s1 = 0.0f;
        if (w_in) k128_wdecode<T>(wraw, st, wp, q, s0, s1);
        *reinterpret_cast<uint4*>(s_w + k128_swz(wr, 2 * wp + 0)) = make_uint4(q[0], q[1], q[2], q[3]);
        *reinterpret_cast<uint4*>(s_w + k128_swz(wr, 2 * wp + 1)) = make_uint4(q[4], q[5], q[6], q[7]);
        if constexpr (HAS_MIN || TWO) {
            *reinterpret_cast<float2*>(s_ws + wr * WS_PER_ROW + 2 * wp) = make_float2(s0, s1);
        } else {
            s_ws[wr * WS_PER_ROW + wp] = s0;
        }
    };

    // Wave tiling: 8 waves -> WN=2 (TN=2), WM=4 (TM=1)
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wave = tid >> 5;
    const int wn = wave & 1;
    const int wm = wave >> 1;
    const int m0 = 16 * wm;
    const bool wave_active = (m0 < ntok);

    float out_acc[2][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) out_acc[t][i] = 0.0f;

    auto mul_stage = [&](int st, float (&gate_acc)[2][8]) {
        if (!wave_active) return;
        const uint32_t* const sx_st = s_x + st * (MT * 32);
        const float* const sxq_st = s_xq + (st * 4) * XQ_STR;
        if constexpr (TWO) {
#pragma unroll 2
            for (int q = 0; q < 8; ++q) {
                k128_frag B[2];
                float w[2];
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int row = 16 * (wn * 2 + t) + l16;
                    B[t] = k128_frag16(s_w + k128_swz(row, q), hi);
                    w[t] = s_ws[row * WS_PER_ROW + q];
                }
                const k128_frag A = k128_frag16(sx_st + k128_swz(m0 + l16, q), hi);
                const float4* xp = reinterpret_cast<const float4*>(sxq_st + (q >> 1) * XQ_STR + m0 + 8 * hi);
                const float4 xa = xp[0], xb = xp[1];
                const float x[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const k128_v8 c = k128_wmma(A, B[t], k128_v8{0, 0, 0, 0, 0, 0, 0, 0});
#pragma unroll
                    for (int i = 0; i < 8; ++i) gate_acc[t][i] = fmaf((float) c[i], w[t] * x[i], gate_acc[t][i]);
                }
            }
        } else {
#pragma unroll 2
            for (int kb = 0; kb < 4; ++kb) {
                k128_frag B0[2], B1[2];
                float w[2], mn[2];
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int row = 16 * (wn * 2 + t) + l16;
                    B0[t] = k128_frag16(s_w + k128_swz(row, 2 * kb + 0), hi);
                    B1[t] = k128_frag16(s_w + k128_swz(row, 2 * kb + 1), hi);
                    if constexpr (HAS_MIN) {
                        const float2 v = *reinterpret_cast<const float2*>(s_ws + row * WS_PER_ROW + 2 * kb);
                        w[t] = v.x;
                        mn[t] = v.y;
                    } else {
                        w[t] = s_ws[row * WS_PER_ROW + kb];
                        mn[t] = 0.0f;
                    }
                }
                const k128_frag A0 = k128_frag16(sx_st + k128_swz(m0 + l16, 2 * kb + 0), hi);
                const k128_frag A1 = k128_frag16(sx_st + k128_swz(m0 + l16, 2 * kb + 1), hi);
                const float4* xp = reinterpret_cast<const float4*>(sxq_st + kb * XQ_STR + m0 + 8 * hi);
                const float4 xa = xp[0], xb = xp[1];
                const float x[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float sm[8];
                if constexpr (HAS_MIN) {
                    const float4* sp = reinterpret_cast<const float4*>(sxq_st + kb * XQ_STR + MT + m0 + 8 * hi);
                    const float4 sa4 = sp[0], sb4 = sp[1];
                    sm[0] = sa4.x; sm[1] = sa4.y; sm[2] = sa4.z; sm[3] = sa4.w;
                    sm[4] = sb4.x; sm[5] = sb4.y; sm[6] = sb4.z; sm[7] = sb4.w;
                }
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    k128_v8 c = k128_wmma(A0, B0[t], k128_v8{0, 0, 0, 0, 0, 0, 0, 0});
                    c = k128_wmma(A1, B1[t], c);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        gate_acc[t][i] = fmaf((float) c[i], w[t] * x[i], gate_acc[t][i]);
                        if constexpr (HAS_MIN) gate_acc[t][i] = fmaf(mn[t], sm[i], gate_acc[t][i]);
                    }
                }
            }
        }
    };

    fetch_w(0, std::integral_constant<int, 0>{});
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        if (c > 0) k128_lds_bar();
        put_w(0);
        k128_lds_bar();
        fetch_w(c, std::integral_constant<int, 1>{});

        float gate_acc[2][8];
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) gate_acc[t][i] = 0.0f;

        mul_stage(0, gate_acc);
        k128_lds_bar();
        put_w(1);
        k128_lds_bar();
        if (c + 1 < 4) fetch_w(c + 1, std::integral_constant<int, 0>{});
        mul_stage(1, gate_acc);

        if (wave_active) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#if K128_WMMA == 12
                const int ml = m0 + 8 * hi + i;
#else
                const int ml = m0 + 2 * i + hi;
#endif
                if (ml >= ntok) continue;
                const float* xn_r = gr_xn + ((size_t) (row0 + ml) * 4u + (size_t) c) * (size_t) n_embd;
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int d = d0 + 16 * (wn * 2 + t) + l16;
                    if (d < n_embd) {
                        const float g = 1.0f / (1.0f + __expf(-gate_acc[t][i]));
                        out_acc[t][i] = fmaf(__ldg(xn_r + d), g, out_acc[t][i]);
                    }
                }
            }
        }
    }

    if (!wave_active) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#if K128_WMMA == 12
        const int ml = m0 + 8 * hi + i;
#else
        const int ml = m0 + 2 * i + hi;
#endif
        if (ml >= ntok) continue;
        float* dst = out_mixed + (size_t) (row0 + ml) * (size_t) n_embd;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int d = d0 + 16 * (wn * 2 + t) + l16;
            if (d < n_embd) dst[d] = out_acc[t][i] * 0.25f;
        }
    }
#else
    (void) W_up; (void) row_bytes; (void) n_embd; (void) X; (void) XD; (void) XS;
    (void) gr_xn; (void) out_mixed; (void) rows;
    __builtin_trap();
#endif
}

template <int T>
bool launch_gr_up_type(cudaStream_t s, const uint8_t* W_up, int n_embd,
                       const uint8_t* X, const float* XD, const float* XS,
                       const float* gr_xn, float* out_mixed, int rows) {
    const size_t row_bytes = k128_row_bytes(T, 256);
    const dim3 grid((unsigned) ((n_embd + kWR - 1) / kWR), (unsigned) ((rows + 63) / 64));
    hip_gr_up_gate_mean_k128_kernel<T><<<grid, kNT, 0, s>>>(W_up, row_bytes, n_embd, X, XD, XS, gr_xn, out_mixed, rows);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool hip_i8_k128_enabled() {
    const int ov = g_hip_i8_k128_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0 && (hip_i8_k128_arch() == 1 || hip_i8_k128_arch() == 2);
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_POLY_HIP_I8_K128");
        return !(v != nullptr && v[0] == '0');
    }();
    return env_on && (hip_i8_k128_arch() == 1 || hip_i8_k128_arch() == 2);
}

void hip_i8_k128_override(int mode) { g_hip_i8_k128_override.store(mode, std::memory_order_relaxed); }

bool hip_i8_k128_grouped(int ty, const void* W, size_t mat_bytes, int n_out, int K,
                         const void* xq, int64_t total_rows, const int32_t* bounds,
                         int n_mats, int max_rows, const int32_t* ids, float* Y, int64_t ldy,
                         void* stream, const int32_t* from, const int64_t* at) {
    if (!hip_i8_k128_enabled() || n_out <= 0 || n_mats <= 0 || max_rows <= 0 || total_rows <= 0) return false;
    if (ty == 8) {
        if (K <= 0 || (K & 31) != 0) return false;
    } else if (ty == 11 || ty == 12 || ty == 13 || ty == 14) {
        if (K <= 0 || (K & 255) != 0) return false;
        if ((ty == 12 || ty == 13) &&
            ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u || (at == nullptr && (mat_bytes & 15u) != 0u)))
            return false;
    } else {
        return false;
    }
    const size_t row_bytes = k128_row_bytes(ty, K);
    const uint8_t* X = static_cast<const uint8_t*>(xq);
    const float* XD = reinterpret_cast<const float*>(X + (size_t) total_rows * (size_t) K);
    const float* XS = XD + (size_t) total_rows * (size_t) (K >> 5);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    switch (ty) {
        case 8:
            return launch_k128_type<8>(s, static_cast<const uint8_t*>(W), mat_bytes, row_bytes, n_out, K,
                                       X, XD, XS, bounds, n_mats, max_rows, ids, from,
                                       reinterpret_cast<const long long*>(at), Y, (long long) ldy);
        case 11:
            return launch_k128_type<11>(s, static_cast<const uint8_t*>(W), mat_bytes, row_bytes, n_out, K,
                                        X, XD, XS, bounds, n_mats, max_rows, ids, from,
                                        reinterpret_cast<const long long*>(at), Y, (long long) ldy);
        case 12:
            return launch_k128_type<12>(s, static_cast<const uint8_t*>(W), mat_bytes, row_bytes, n_out, K,
                                        X, XD, XS, bounds, n_mats, max_rows, ids, from,
                                        reinterpret_cast<const long long*>(at), Y, (long long) ldy);
        case 13:
            return launch_k128_type<13>(s, static_cast<const uint8_t*>(W), mat_bytes, row_bytes, n_out, K,
                                        X, XD, XS, bounds, n_mats, max_rows, ids, from,
                                        reinterpret_cast<const long long*>(at), Y, (long long) ldy);
        case 14:
            return launch_k128_type<14>(s, static_cast<const uint8_t*>(W), mat_bytes, row_bytes, n_out, K,
                                        X, XD, XS, bounds, n_mats, max_rows, ids, from,
                                        reinterpret_cast<const long long*>(at), Y, (long long) ldy);
        default:
            return false;
    }
}

bool hip_gr_up_gate_mean_k128(int ty, const void* W_up, int n_embd, int hc, int hc_lr,
                              const void* lo_xq, const float* gr_xn, float* out_mixed,
                              int rows, void* stream) {
    if (!hip_i8_k128_enabled() || !W_up || !lo_xq || !gr_xn || !out_mixed) return false;
    if (hc != 4 || hc_lr != 256 || n_embd <= 0 || rows <= 0) return false;
    if ((ty == 12 || ty == 13) && (reinterpret_cast<uintptr_t>(W_up) & 15u) != 0u) return false;
    const uint8_t* X = static_cast<const uint8_t*>(lo_xq);
    const float* XD = reinterpret_cast<const float*>(X + (size_t) rows * 256u);
    const float* XS = XD + (size_t) rows * 8u;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    switch (ty) {
        case 8:  return launch_gr_up_type<8>(s, static_cast<const uint8_t*>(W_up), n_embd, X, XD, XS, gr_xn, out_mixed, rows);
        case 11: return launch_gr_up_type<11>(s, static_cast<const uint8_t*>(W_up), n_embd, X, XD, XS, gr_xn, out_mixed, rows);
        case 12: return launch_gr_up_type<12>(s, static_cast<const uint8_t*>(W_up), n_embd, X, XD, XS, gr_xn, out_mixed, rows);
        case 13: return launch_gr_up_type<13>(s, static_cast<const uint8_t*>(W_up), n_embd, X, XD, XS, gr_xn, out_mixed, rows);
        case 14: return launch_gr_up_type<14>(s, static_cast<const uint8_t*>(W_up), n_embd, X, XD, XS, gr_xn, out_mixed, rows);
        default: return false;
    }
}

}  // namespace strata::poly

#endif
