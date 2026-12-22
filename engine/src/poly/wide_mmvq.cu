// src/poly/wide_mmvq.cu - Zero-spill 8-block cp.async.ca Q8_0 MMA (Basalt 4a0b1317) + wide (ncols > 8) exact
// masked-MMA MMVQ kernels for Q8_0, Q6_K, Q5_K, and Q4_K (Basalt 48ccd3a5).
//
// Default ON on CUDA SM80+ (set STRATA_POLY_WIDE_MMA=0 to roll back to stock native_mmvq).
// Compiles cleanly on sm_75, sm_89, sm_120, and HIP (no-op on < sm_80 and HIP).
#include "wide_mmvq.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::poly::wide_mmvq {
namespace {

std::atomic<int> g_override{-1};

constexpr int kWideQK = 256;
constexpr int kWideQ8K = 32;

struct WideQ81Block {
    half2 ds;
    int8_t qs[32];
};
struct WideQ80Block {
    half d;
    int8_t qs[32];
};
struct WideQ4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct WideQ5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct WideQ6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};

static_assert(sizeof(WideQ81Block) == 36);
static_assert(sizeof(WideQ80Block) == 34);
static_assert(sizeof(WideQ4KBlock) == 144);
static_assert(sizeof(WideQ5KBlock) == 176);
static_assert(sizeof(WideQ6KBlock) == 210);

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

__device__ __forceinline__ int wide_load_int_b2(const void* ptr, int i32) {
    const auto* p = static_cast<const uint16_t*>(ptr);
    const uint32_t v = uint32_t(p[2 * i32]) | (uint32_t(p[2 * i32 + 1]) << 16);
    return int(v);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void wide_mma_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void qm_copy16(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src)
                 : "memory");
}

__device__ __forceinline__ void qm_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int N>
__device__ __forceinline__ void qm_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#endif

template <int NT_TOT>
constexpr std::size_t wide_part_smem_bytes() {
    return std::size_t(32) * std::size_t(128 * NT_TOT) * sizeof(float);
}

// Replays native_mmvq's exact warp_sum XOR butterfly (16, 8, 4, 2, 1) as lane 0 sees it.
template <int NT_TOT, int NTHREADS>
__device__ __forceinline__ void wide_reduce_epilogue(const float* s_part, float* y,
                                                     int row0, int c0, int nc, int n_out, std::size_t y_col_stride) {
    constexpr int SLOTS = 128 * NT_TOT;
    for (int slot = int(threadIdx.x); slot < SLOTS; slot += NTHREADS) {
        const int lane = slot & 31;
        const int f = (slot >> 5) & 3;
        const int tt = slot >> 7;
        const int row = (lane >> 2) + 8 * (f >> 1);
        const int lcol = 8 * tt + 2 * (lane & 3) + (f & 1);
        if (lcol < nc && row0 + row < n_out) {
            float r16[16], r8[8], r4[4];
#pragma unroll
            for (int L = 0; L < 16; ++L) r16[L] = s_part[L * SLOTS + slot] + s_part[(L + 16) * SLOTS + slot];
#pragma unroll
            for (int L = 0; L < 8; ++L) r8[L] = r16[L] + r16[L + 8];
#pragma unroll
            for (int L = 0; L < 4; ++L) r4[L] = r8[L] + r8[L + 4];
            const float r2a = r4[0] + r4[2], r2b = r4[1] + r4[3];
            y[std::size_t(c0 + lcol) * y_col_stride + row0 + row] = r2a + r2b;
        }
    }
}

struct Q80MmaA {
    int a0, a1, a2, a3;
    float da, db;
};

// ---- 1. Zero-spill 4-stage 8-block cp.async.ca Q8_0 MMA kernel for ncols <= 8 (Basalt 4a0b1317) --------------------
// Static SMEM = 17,408 B (< 32 KiB); 256 threads/CTA; 0 register spills; bitwise identical to single-col native_mmvq.

__global__ void __launch_bounds__(256, 2)
poly_q80_mma_8blk_kernel(const WideQ80Block* __restrict__ w, const WideQ81Block* x,
                         float* y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NS = 4;            // 3 stages in flight + 1 free slot -> 1 __syncthreads() per 8-block step
    constexpr int kInFlight = 3;
    constexpr int kRowBytes = 8 * int(sizeof(WideQ80Block));  // 272 B = 17 * 16 B (68 words: 0 bank conflicts)
    __shared__ union {
        float part[8 * 16 * 33];
        uint4 align_dummy;
        uint8_t w[NS][16][kRowBytes];
    } smem;

    const int tid = int(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = int(blockIdx.x) * 16, nb = n_in / kWideQ8K;
    const int nj0 = (nb + 31) / 32, nj1 = (nb + 23) / 32, nj2 = (nb + 15) / 32;
    const int total_steps = (nb + 7) / 8;
    auto step_k0 = [&](int s) -> int {
        if (s < nj0) return 32 * s;
        s -= nj0;
        if (s < nj1) return 8 + 32 * s;
        s -= nj1;
        if (s < nj2) return 16 + 32 * s;
        return 24 + 32 * (s - nj2);
    };

    const int r1 = tid >> 4, c1 = tid & 15;
    const uint8_t* p1 =
        reinterpret_cast<const uint8_t*>(w + std::size_t(min(row0 + r1, n_out - 1)) * nb) + c1 * 16;
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(w) & 15u) == 0u) && ((nb & 7) == 0);
    auto request = [&](int k0, int slot) {
        if (aligned16 && k0 + 8 <= nb) {
            const std::size_t boff = std::size_t(k0) * sizeof(WideQ80Block);
            qm_copy16(&smem.w[slot][r1][c1 * 16], p1 + boff);
            if (c1 == 0) qm_copy16(&smem.w[slot][r1][256], p1 + boff + 256);
        } else {
            const int rem = min(8, nb - k0);
            const int n16 = rem * int(sizeof(WideQ80Block) / 2);
            const uint16_t* src =
                reinterpret_cast<const uint16_t*>(p1 - c1 * 16 + std::size_t(k0) * sizeof(WideQ80Block));
            uint16_t* dst = reinterpret_cast<uint16_t*>(smem.w[slot][r1]);
            for (int i = c1; i < n16; i += 16) dst[i] = src[i];
        }
    };
    auto load_smem = [&](int slot) {
        const int off = wp * int(sizeof(WideQ80Block));
        const uint8_t* pa = smem.w[slot][g] + off;
        const uint8_t* pb = smem.w[slot][g + 8] + off;
        Q80MmaA r;
        r.a0 = wide_load_int_b2(reinterpret_cast<const int8_t*>(pa + 2), t);
        r.a2 = wide_load_int_b2(reinterpret_cast<const int8_t*>(pa + 2), 4 + t);
        r.a1 = wide_load_int_b2(reinterpret_cast<const int8_t*>(pb + 2), t);
        r.a3 = wide_load_int_b2(reinterpret_cast<const int8_t*>(pb + 2), 4 + t);
        r.da = __half2float(*reinterpret_cast<const half*>(pa));
        r.db = __half2float(*reinterpret_cast<const half*>(pb));
        return r;
    };

    for (int s = 0; s < kInFlight; ++s) {
        if (s < total_steps) request(step_k0(s), s);
        qm_commit();
    }
    pdl_trigger();
    pdl_wait();

    const int xoff_g = min(g, ncols - 1) * nb;
    const int xoff_c0 = min(2 * t, ncols - 1) * nb;
    const int xoff_c1 = min(2 * t + 1, ncols - 1) * nb;
    float v[4][4];
    const bool lo = t < 2;
    auto eval_block = [&](const Q80MmaA& A, int kbx, float (&acc)[4][4]) {
        const WideQ81Block& xgb = x[xoff_g + kbx];
        const uint32_t b0 = g < ncols ? uint32_t(reinterpret_cast<const int*>(xgb.qs)[t]) : 0u;
        const uint32_t b1 = g < ncols ? uint32_t(reinterpret_cast<const int*>(xgb.qs)[4 + t]) : 0u;
        const float dx0 = __low2float(x[xoff_c0 + kbx].ds);
        const float dx1 = __low2float(x[xoff_c1 + kbx].ds);
#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            const bool mine = (grp & 1) ? !lo : lo;
            const bool hi = grp >= 2;
            const uint32_t m0 = mine && !hi ? uint32_t(A.a0) : 0u;
            const uint32_t m1 = mine && !hi ? uint32_t(A.a1) : 0u;
            const uint32_t m2 = mine && hi ? uint32_t(A.a2) : 0u;
            const uint32_t m3 = mine && hi ? uint32_t(A.a3) : 0u;
            int si[4];
            wide_mma_s8(si, m0, m1, m2, m3, b0, b1);
            acc[grp][0] += A.da * dx0 * float(si[0]);
            acc[grp][1] += A.da * dx1 * float(si[1]);
            acc[grp][2] += A.db * dx0 * float(si[2]);
            acc[grp][3] += A.db * dx1 * float(si[3]);
        }
    };

    int st = 0;
#pragma unroll 1
    for (int yy = 0; yy < 4; ++yy) {
        float acc[4][4];
#pragma unroll
        for (int a = 0; a < 4; ++a)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[a][q] = 0.0f;
        for (int k0 = 8 * yy; k0 < nb; k0 += 32, ++st) {
            qm_wait<kInFlight - 1>();
            __syncthreads();
            if (st + kInFlight < total_steps) request(step_k0(st + kInFlight), (st + kInFlight) & 3);
            qm_commit();
            const int kbx = k0 + wp;
            if (kbx < nb) eval_block(load_smem(st & 3), kbx, acc);
        }
#pragma unroll
        for (int a = 0; a < 4; ++a)
#pragma unroll
            for (int q = 0; q < 4; ++q) v[a][q] = yy == 0 ? acc[a][q] : v[a][q] + acc[a][q];
    }
    qm_wait<0>();
    __syncthreads();
#pragma unroll
    for (int grp = 0; grp < 4; ++grp)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int row = g + 8 * (q >> 1), col = 2 * t + (q & 1);
            smem.part[(col * 16 + row) * 33 + 4 * wp + grp] = v[grp][q];
        }
    __syncthreads();
    if (tid < 16 * ncols) {
        const int row = tid % 16, col = tid / 16;
        const float* p = smem.part + (col * 16 + row) * 33;
        float r16[16], r8[8], r4[4];
#pragma unroll
        for (int L = 0; L < 16; ++L) r16[L] = p[L] + p[L + 16];
#pragma unroll
        for (int L = 0; L < 8; ++L) r8[L] = r16[L] + r16[L + 8];
#pragma unroll
        for (int L = 0; L < 4; ++L) r4[L] = r8[L] + r8[L + 4];
        const float r2a = r4[0] + r4[2], r2b = r4[1] + r4[3];
        if (row0 + row < n_out) y[std::size_t(col) * n_out + row0 + row] = r2a + r2b;
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

// ---- 2. Wide exact masked-MMA Q8_0 kernel for ncols > 8 (Basalt 48ccd3a5) ------------------------------------------

template <int NTILES>
__global__ void __launch_bounds__(256, NTILES <= 2 ? 2 : 1)
poly_q80_mma_wide_kernel(const WideQ80Block* __restrict__ w, const WideQ81Block* x,
                         float* y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int SLOTS = 128 * NTILES;
    extern __shared__ float s_part[];   // [32][SLOTS]
    const int wp = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31), g = lane >> 2, t = lane & 3;
    const int row0 = int(blockIdx.x) * 16;
    const int c0 = int(blockIdx.y) * (8 * NTILES);
    const int nc = min(8 * NTILES, ncols - c0);
    const int nb = n_in / kWideQ8K;
    const WideQ80Block* wa = w + std::size_t(min(row0 + g, n_out - 1)) * nb;
    const WideQ80Block* wb = w + std::size_t(min(row0 + g + 8, n_out - 1)) * nb;
    auto load_a = [&](int kbx) {
        Q80MmaA r;
        r.a0 = wide_load_int_b2(wa[kbx].qs, t);
        r.a2 = wide_load_int_b2(wa[kbx].qs, 4 + t);
        r.a1 = wide_load_int_b2(wb[kbx].qs, t);
        r.a3 = wide_load_int_b2(wb[kbx].qs, 4 + t);
        r.da = __half2float(wa[kbx].d);
        r.db = __half2float(wb[kbx].d);
        return r;
    };
    Q80MmaA pre[3];
#pragma unroll
    for (int j = 0; j < 3; ++j)
        if (wp + 32 * j < nb) pre[j] = load_a(wp + 32 * j);
    pdl_trigger();
    pdl_wait();

    const bool lo = t < 2;
    auto eval_block = [&](const Q80MmaA& A, int kbx, float (&acc)[NTILES][4][4]) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int cb = c0 + 8 * nt;
            if (cb >= ncols) continue;
            const int cg = cb + g;
            const WideQ81Block* xg = cg < ncols ? x + std::size_t(cg) * nb + kbx : nullptr;
            const uint32_t b0 = xg ? uint32_t(reinterpret_cast<const int*>(xg->qs)[t]) : 0u;
            const uint32_t b1 = xg ? uint32_t(reinterpret_cast<const int*>(xg->qs)[4 + t]) : 0u;
            const float dx0 = __low2float(x[std::size_t(min(cb + 2 * t, ncols - 1)) * nb + kbx].ds);
            const float dx1 = __low2float(x[std::size_t(min(cb + 2 * t + 1, ncols - 1)) * nb + kbx].ds);
#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                const bool mine = (grp & 1) ? !lo : lo;
                const bool hi = grp >= 2;
                const uint32_t m0 = mine && !hi ? uint32_t(A.a0) : 0u;
                const uint32_t m1 = mine && !hi ? uint32_t(A.a1) : 0u;
                const uint32_t m2 = mine && hi ? uint32_t(A.a2) : 0u;
                const uint32_t m3 = mine && hi ? uint32_t(A.a3) : 0u;
                int si[4];
                wide_mma_s8(si, m0, m1, m2, m3, b0, b1);
                acc[nt][grp][0] += A.da * dx0 * float(si[0]);
                acc[nt][grp][1] += A.da * dx1 * float(si[1]);
                acc[nt][grp][2] += A.db * dx0 * float(si[2]);
                acc[nt][grp][3] += A.db * dx1 * float(si[3]);
            }
        }
    };

#pragma unroll 1
    for (int yy = 0; yy < 4; ++yy) {
        float acc[NTILES][4][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
            for (int a = 0; a < 4; ++a)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[nt][a][q] = 0.0f;
        const int c = 8 * yy + wp;
        if (yy == 0) {
#pragma unroll
            for (int j = 0; j < 3; ++j)
                if (c + 32 * j < nb) eval_block(pre[j], c + 32 * j, acc);
            for (int kbx = c + 96; kbx < nb; kbx += 32) eval_block(load_a(kbx), kbx, acc);
        } else {
            for (int kbx = c; kbx < nb; kbx += 32) eval_block(load_a(kbx), kbx, acc);
        }
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            if (c0 + 8 * nt >= ncols) continue;
#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                const int L = 4 * wp + grp;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const int slot = (nt * 4 + f) * 32 + lane;
                    const int idx = L * SLOTS + slot;
                    s_part[idx] = yy == 0 ? acc[nt][grp][f] : s_part[idx] + acc[nt][grp][f];
                }
            }
        }
    }
    __syncthreads();
    wide_reduce_epilogue<NTILES, 256>(s_part, y, row0, c0, nc, n_out, std::size_t(n_out));
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

// ---- 3. Wide exact masked-MMA Q6_K kernel (16 rows x 16 cols/CTA, 4 warps, 32 KiB SMEM) ----------------------------

__global__ void __launch_bounds__(128, 2)
poly_q6k_mma_wide_kernel(const WideQ6KBlock* __restrict__ w, const WideQ81Block* x,
                         float* y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NTILES = 2;
    constexpr int SLOTS = 128 * NTILES;
    extern __shared__ float s_part[];   // [32][SLOTS]

    pdl_trigger();
    pdl_wait();

    const int wp = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31), g = lane >> 2, t = lane & 3;
    const int hs = wp;                  // 0..3
    const int half = hs >> 1;
    const int sub = hs & 1;
    const int bq8_0 = 4 * half + sub;
    const int ql_w0 = 8 * hs + t, ql_w1 = 8 * hs + 4 + t;
    const int qh_w0 = 8 * half + t, qh_w1 = 8 * half + 4 + t;
    const int vh_shift = 2 * sub;
    const int sc_base = 8 * half + 2 * sub;

    const int row0 = int(blockIdx.x) * 16;
    const int c0 = int(blockIdx.y) * (8 * NTILES);
    const int nc = min(8 * NTILES, ncols - c0);
    const int nb = n_in / kWideQK;
    const int x_stride = n_in / kWideQ8K;
    const WideQ6KBlock* wa = w + std::size_t(min(row0 + g, n_out - 1)) * nb;
    const WideQ6KBlock* wb = w + std::size_t(min(row0 + g + 8, n_out - 1)) * nb;

#pragma unroll 1
    for (int yy = 0; yy < 4; ++yy) {
        float acc[NTILES][8][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
            for (int q = 0; q < 8; ++q)
#pragma unroll
                for (int f = 0; f < 4; ++f) acc[nt][q][f] = 0.0f;

        for (int kbx = yy; kbx < nb; kbx += 4) {
            const WideQ6KBlock* ba = wa + kbx;
            const WideQ6KBlock* bb = wb + kbx;
            const int vl_a0 = wide_load_int_b2(ba->ql, ql_w0);
            const int vl_a1 = wide_load_int_b2(ba->ql, ql_w1);
            const int vh_a0 = wide_load_int_b2(ba->qh, qh_w0) >> vh_shift;
            const int vh_a1 = wide_load_int_b2(ba->qh, qh_w1) >> vh_shift;
            const int vl_b0 = wide_load_int_b2(bb->ql, ql_w0);
            const int vl_b1 = wide_load_int_b2(bb->ql, ql_w1);
            const int vh_b0 = wide_load_int_b2(bb->qh, qh_w0) >> vh_shift;
            const int vh_b1 = wide_load_int_b2(bb->qh, qh_w1) >> vh_shift;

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

            const int x_blk0 = kbx * 8 + bq8_0;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int cb = c0 + 8 * nt;
                if (cb >= ncols) continue;
                const int cg = cb + g;
                const WideQ81Block* xg0 = cg < ncols ? x + std::size_t(cg) * x_stride + x_blk0 : nullptr;
                const WideQ81Block* xg1 = xg0 ? xg0 + 2 : nullptr;
                const uint32_t b0_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[t]) : 0u;
                const uint32_t b1_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[4 + t]) : 0u;
                const uint32_t b0_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[t]) : 0u;
                const uint32_t b1_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[4 + t]) : 0u;

                const WideQ81Block* xc0 = x + std::size_t(min(cb + 2 * t, ncols - 1)) * x_stride + x_blk0;
                const WideQ81Block* xc1 = x + std::size_t(min(cb + 2 * t + 1, ncols - 1)) * x_stride + x_blk0;
                const float d8_0_c0 = __low2float(xc0[0].ds), d8_1_c0 = __low2float(xc0[2].ds);
                const float d8_0_c1 = __low2float(xc1[0].ds), d8_1_c1 = __low2float(xc1[2].ds);

#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const bool mine = (t == (q & 3));
                    const bool hi = (q >= 4);
                    int d0[4], d1[4];
                    wide_mma_s8(d0, mine && !hi ? a0_0 : 0u, mine && !hi ? a1_0 : 0u,
                                mine && hi ? a2_0 : 0u, mine && hi ? a3_0 : 0u, b0_0, b1_0);
                    wide_mma_s8(d1, mine && !hi ? a0_1 : 0u, mine && !hi ? a1_1 : 0u,
                                mine && hi ? a2_1 : 0u, mine && hi ? a3_1 : 0u, b0_1, b1_1);
                    const int sc0_a = hi ? sc0_a_hi : sc0_a_lo;
                    const int sc1_a = hi ? sc1_a_hi : sc1_a_lo;
                    const int sc0_b = hi ? sc0_b_hi : sc0_b_lo;
                    const int sc1_b = hi ? sc1_b_hi : sc1_b_lo;
                    float s0 = 0.0f; s0 += d8_0_c0 * (d0[0] * sc0_a); s0 += d8_1_c0 * (d1[0] * sc1_a);
                    acc[nt][q][0] += da * s0;
                    float s1 = 0.0f; s1 += d8_0_c1 * (d0[1] * sc0_a); s1 += d8_1_c1 * (d1[1] * sc1_a);
                    acc[nt][q][1] += da * s1;
                    float s2 = 0.0f; s2 += d8_0_c0 * (d0[2] * sc0_b); s2 += d8_1_c0 * (d1[2] * sc1_b);
                    acc[nt][q][2] += db * s2;
                    float s3 = 0.0f; s3 += d8_0_c1 * (d0[3] * sc0_b); s3 += d8_1_c1 * (d1[3] * sc1_b);
                    acc[nt][q][3] += db * s3;
                }
            }
        }

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            if (c0 + 8 * nt >= ncols) continue;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int L = 8 * hs + q;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const int slot = (nt * 4 + f) * 32 + lane;
                    const int idx = L * SLOTS + slot;
                    s_part[idx] = yy == 0 ? acc[nt][q][f] : s_part[idx] + acc[nt][q][f];
                }
            }
        }
    }
    __syncthreads();
    wide_reduce_epilogue<NTILES, 128>(s_part, y, row0, c0, nc, n_out, std::size_t(n_out));
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

// ---- 4. Wide exact masked-MMA Q5_K & Q4_K kernels (Basalt 48ccd3a5) ------------------------------------------------

__device__ __forceinline__ void decode_q45_scales(const uint8_t* __restrict__ scales_bytes, int j,
                                                  int& sc0, int& sc1, int& m0, int& m1) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales_bytes);
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    const uint16_t a0 = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    const uint16_t a1 = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    sc0 = int(a0 & 0xffu);
    sc1 = int((a0 >> 8) & 0xffu);
    m0 = int(a1 & 0xffu);
    m1 = int((a1 >> 8) & 0xffu);
}

template <bool IsQ5K, int NTILES>
__global__ void __launch_bounds__(256, NTILES <= 2 ? 2 : 1)
poly_q45k_mma_wide_kernel(const std::conditional_t<IsQ5K, WideQ5KBlock, WideQ4KBlock>* __restrict__ w,
                          const WideQ81Block* x, float* y,
                          int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using Block = std::conditional_t<IsQ5K, WideQ5KBlock, WideQ4KBlock>;
    constexpr int SLOTS = 128 * NTILES;
    extern __shared__ float s_part[];   // [32][SLOTS]

    pdl_trigger();
    pdl_wait();

    const int wp = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31), g = lane >> 2, t = lane & 3;
    const int h = wp >> 2;
    const int j = wp & 3;
    const int bq8_offset = 2 * j;
    const int qs_off = 16 * bq8_offset + 4 * t;

    const int row0 = int(blockIdx.x) * 16;
    const int c0 = int(blockIdx.y) * (8 * NTILES);
    const int nc = min(8 * NTILES, ncols - c0);
    const int nb = n_in / kWideQK;
    const int x_stride = n_in / kWideQ8K;
    const Block* wa = w + std::size_t(min(row0 + g, n_out - 1)) * nb;
    const Block* wb = w + std::size_t(min(row0 + g + 8, n_out - 1)) * nb;

#pragma unroll 1
    for (int yy = 0; yy < 4; ++yy) {
        float acc[NTILES][4][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
                for (int f = 0; f < 4; ++f) acc[nt][q][f] = 0.0f;

        for (int kbx = 2 * yy + h; kbx < nb; kbx += 8) {
            const Block* ba = wa + kbx;
            const Block* bb = wb + kbx;
            const int* qla = reinterpret_cast<const int*>(ba->qs + qs_off);
            const int* qlb = reinterpret_cast<const int*>(bb->qs + qs_off);
            const int vla0 = qla[0], vla1 = qla[4];
            const int vlb0 = qlb[0], vlb1 = qlb[4];

            uint32_t v00_a, v10_a, v01_a, v11_a;
            uint32_t v00_b, v10_b, v01_b, v11_b;
            if constexpr (IsQ5K) {
                const int* qha = reinterpret_cast<const int*>(ba->qh + 4 * t);
                const int* qhb = reinterpret_cast<const int*>(bb->qh + 4 * t);
                const int vha0 = qha[0] >> bq8_offset, vha1 = qha[4] >> bq8_offset;
                const int vhb0 = qhb[0] >> bq8_offset, vhb1 = qhb[4] >> bq8_offset;
                v00_a = uint32_t(vla0 & 0x0f0f0f0f) | ((uint32_t(vha0) << 4) & 0x10101010u);
                v10_a = uint32_t(vla1 & 0x0f0f0f0f) | ((uint32_t(vha1) << 4) & 0x10101010u);
                v01_a = uint32_t((vla0 >> 4) & 0x0f0f0f0f) | ((uint32_t(vha0 >> 1) << 4) & 0x10101010u);
                v11_a = uint32_t((vla1 >> 4) & 0x0f0f0f0f) | ((uint32_t(vha1 >> 1) << 4) & 0x10101010u);
                v00_b = uint32_t(vlb0 & 0x0f0f0f0f) | ((uint32_t(vhb0) << 4) & 0x10101010u);
                v10_b = uint32_t(vlb1 & 0x0f0f0f0f) | ((uint32_t(vhb1) << 4) & 0x10101010u);
                v01_b = uint32_t((vlb0 >> 4) & 0x0f0f0f0f) | ((uint32_t(vhb0 >> 1) << 4) & 0x10101010u);
                v11_b = uint32_t((vlb1 >> 4) & 0x0f0f0f0f) | ((uint32_t(vhb1 >> 1) << 4) & 0x10101010u);
            } else {
                v00_a = uint32_t(vla0 & 0x0f0f0f0f);
                v10_a = uint32_t(vla1 & 0x0f0f0f0f);
                v01_a = uint32_t((vla0 >> 4) & 0x0f0f0f0f);
                v11_a = uint32_t((vla1 >> 4) & 0x0f0f0f0f);
                v00_b = uint32_t(vlb0 & 0x0f0f0f0f);
                v10_b = uint32_t(vlb1 & 0x0f0f0f0f);
                v01_b = uint32_t((vlb0 >> 4) & 0x0f0f0f0f);
                v11_b = uint32_t((vlb1 >> 4) & 0x0f0f0f0f);
            }

            int sc0_a, sc1_a, m0_a, m1_a;
            int sc0_b, sc1_b, m0_b, m1_b;
            decode_q45_scales(ba->scales, j, sc0_a, sc1_a, m0_a, m1_a);
            decode_q45_scales(bb->scales, j, sc0_b, sc1_b, m0_b, m1_b);
            const float2 dmf_a = __half22float2(ba->dm);
            const float2 dmf_b = __half22float2(bb->dm);

            const int x_blk0 = kbx * 8 + bq8_offset;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int cb = c0 + 8 * nt;
                if (cb >= ncols) continue;
                const int cg = cb + g;
                const WideQ81Block* xg0 = cg < ncols ? x + std::size_t(cg) * x_stride + x_blk0 : nullptr;
                const WideQ81Block* xg1 = xg0 ? xg0 + 1 : nullptr;
                const uint32_t b0_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[t]) : 0u;
                const uint32_t b1_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[4 + t]) : 0u;
                const uint32_t b0_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[t]) : 0u;
                const uint32_t b1_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[4 + t]) : 0u;

                const int d2_0_my = STRATA_DP4A(0x01010101, int(b0_0), STRATA_DP4A(0x01010101, int(b1_0), 0));
                const int d2_1_my = STRATA_DP4A(0x01010101, int(b0_1), STRATA_DP4A(0x01010101, int(b1_1), 0));

                const WideQ81Block* xc0 = x + std::size_t(min(cb + 2 * t, ncols - 1)) * x_stride + x_blk0;
                const WideQ81Block* xc1 = x + std::size_t(min(cb + 2 * t + 1, ncols - 1)) * x_stride + x_blk0;
                const float d8_0_c0 = __low2float(xc0[0].ds), d8_1_c0 = __low2float(xc0[1].ds);
                const float d8_0_c1 = __low2float(xc1[0].ds), d8_1_c1 = __low2float(xc1[1].ds);

#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const bool mine = (t == q);
                    int d0[4], d1[4];
                    wide_mma_s8(d0, mine ? v00_a : 0u, mine ? v00_b : 0u,
                                mine ? v10_a : 0u, mine ? v10_b : 0u, b0_0, b1_0);
                    wide_mma_s8(d1, mine ? v01_a : 0u, mine ? v01_b : 0u,
                                mine ? v11_a : 0u, mine ? v11_b : 0u, b0_1, b1_1);
                    const int d2_0_c0 = __shfl_sync(0xffffffff, d2_0_my, 4 * (2 * t) + q);
                    const int d2_0_c1 = __shfl_sync(0xffffffff, d2_0_my, 4 * (2 * t + 1) + q);
                    const int d2_1_c0 = __shfl_sync(0xffffffff, d2_1_my, 4 * (2 * t) + q);
                    const int d2_1_c1 = __shfl_sync(0xffffffff, d2_1_my, 4 * (2 * t + 1) + q);

                    float sd0 = 0.0f, sm0 = 0.0f;
                    sd0 += d8_0_c0 * (d0[0] * sc0_a); sm0 += d8_0_c0 * (d2_0_c0 * m0_a);
                    sd0 += d8_1_c0 * (d1[0] * sc1_a); sm0 += d8_1_c0 * (d2_1_c0 * m1_a);
                    acc[nt][q][0] += dmf_a.x * sd0 - dmf_a.y * sm0;

                    float sd1 = 0.0f, sm1 = 0.0f;
                    sd1 += d8_0_c1 * (d0[1] * sc0_a); sm1 += d8_0_c1 * (d2_0_c1 * m0_a);
                    sd1 += d8_1_c1 * (d1[1] * sc1_a); sm1 += d8_1_c1 * (d2_1_c1 * m1_a);
                    acc[nt][q][1] += dmf_a.x * sd1 - dmf_a.y * sm1;

                    float sd2 = 0.0f, sm2 = 0.0f;
                    sd2 += d8_0_c0 * (d0[2] * sc0_b); sm2 += d8_0_c0 * (d2_0_c0 * m0_b);
                    sd2 += d8_1_c0 * (d1[2] * sc1_b); sm2 += d8_1_c0 * (d2_1_c0 * m1_b);
                    acc[nt][q][2] += dmf_b.x * sd2 - dmf_b.y * sm2;

                    float sd3 = 0.0f, sm3 = 0.0f;
                    sd3 += d8_0_c1 * (d0[3] * sc0_b); sm3 += d8_0_c1 * (d2_0_c1 * m0_b);
                    sd3 += d8_1_c1 * (d1[3] * sc1_b); sm3 += d8_1_c1 * (d2_1_c1 * m1_b);
                    acc[nt][q][3] += dmf_b.x * sd3 - dmf_b.y * sm3;
                }
            }
        }

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            if (c0 + 8 * nt >= ncols) continue;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int L = 4 * wp + q;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const int slot = (nt * 4 + f) * 32 + lane;
                    const int idx = L * SLOTS + slot;
                    s_part[idx] = yy == 0 ? acc[nt][q][f] : s_part[idx] + acc[nt][q][f];
                }
            }
        }
    }
    __syncthreads();
    wide_reduce_epilogue<NTILES, 256>(s_part, y, row0, c0, nc, n_out, std::size_t(n_out));
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

// ---- 5. Fast unmasked m16n8k32 INT8 TC kernels for Q5_K / Q4_K / Q6_K at ncols = 3..8 ------------------------------
// 128 threads (4 warps/CTA), 2 KiB static SMEM (zero Blackwell dynamic SMEM attrs, max occupancy), 4x fewer MMA ops
// than lane-replaying masked wide kernels, exact int32 sub-block dot products.

template <bool IsQ5K>
__global__ void __launch_bounds__(128, 4)
poly_q45k_mma_fast_kernel(const std::conditional_t<IsQ5K, WideQ5KBlock, WideQ4KBlock>* __restrict__ w,
                          const WideQ81Block* __restrict__ x, float* __restrict__ y,
                          int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using Block = std::conditional_t<IsQ5K, WideQ5KBlock, WideQ4KBlock>;
    constexpr int kBlkBytes = int(sizeof(Block));
    constexpr int kChunks = kBlkBytes / 16;          // 11 (Q5_K) or 9 (Q4_K)
    constexpr int kTotalChunks = 16 * kChunks;       // 176 or 144 16-byte chunks per K-block
    __shared__ alignas(16) uint8_t s_blk[2][16][kBlkBytes];
    __shared__ const uint8_t* s_row[16];
    __shared__ float smem[4][16][8];

    pdl_trigger();
    pdl_wait();

    const int tid = int(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int j = wp;
    const int bq8_offset = 2 * j;
    const int qs_off = 16 * bq8_offset + 4 * t;

    const int row0 = int(blockIdx.x) * 16;
    const int nb = n_in / kWideQK;
    const int x_stride = n_in / kWideQ8K;
    if (tid < 16) {
        s_row[tid] = reinterpret_cast<const uint8_t*>(w + std::size_t(min(row0 + tid, n_out - 1)) * nb);
    }
    __syncthreads();

    const bool aligned16 = (reinterpret_cast<std::uintptr_t>(w) & 15u) == 0u;
    auto stage_block = [&](int kbx, int st) {
        const std::size_t boff = std::size_t(kbx) * kBlkBytes;
        if (aligned16) {
#pragma unroll
            for (int i = tid; i < kTotalChunks; i += 128) {
                const int r = i / kChunks;
                const int c = i - r * kChunks;
                qm_copy16(&s_blk[st][r][c * 16], s_row[r] + boff + c * 16);
            }
            qm_commit();
        } else {
            constexpr int kU32 = kBlkBytes / 4;
            for (int i = tid; i < 16 * kU32; i += 128) {
                const int r = i / kU32;
                const int c = i - r * kU32;
                reinterpret_cast<uint32_t*>(s_blk[st][r])[c] =
                    reinterpret_cast<const uint32_t*>(s_row[r] + boff)[c];
            }
        }
    };

    const int c0_idx = min(2 * t, ncols - 1);
    const int c1_idx = min(2 * t + 1, ncols - 1);

    if (nb > 0) stage_block(0, 0);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const int cur = kbx & 1;
        const int nxt = cur ^ 1;
        if (aligned16) {
            if (kbx + 1 < nb) {
                stage_block(kbx + 1, nxt);
                qm_wait<1>();
            } else {
                qm_wait<0>();
            }
        }
        __syncthreads();

        const Block* ba = reinterpret_cast<const Block*>(s_blk[cur][g]);
        const Block* bb = reinterpret_cast<const Block*>(s_blk[cur][g + 8]);
        const int* qla = reinterpret_cast<const int*>(ba->qs + qs_off);
        const int* qlb = reinterpret_cast<const int*>(bb->qs + qs_off);
        const int vla0 = qla[0], vla1 = qla[4];
        const int vlb0 = qlb[0], vlb1 = qlb[4];

        uint32_t v00_a, v10_a, v01_a, v11_a;
        uint32_t v00_b, v10_b, v01_b, v11_b;
        if constexpr (IsQ5K) {
            const int* qha = reinterpret_cast<const int*>(ba->qh + 4 * t);
            const int* qhb = reinterpret_cast<const int*>(bb->qh + 4 * t);
            const int vha0 = qha[0] >> bq8_offset, vha1 = qha[4] >> bq8_offset;
            const int vhb0 = qhb[0] >> bq8_offset, vhb1 = qhb[4] >> bq8_offset;
            v00_a = uint32_t(vla0 & 0x0f0f0f0f) | ((uint32_t(vha0) << 4) & 0x10101010u);
            v10_a = uint32_t(vla1 & 0x0f0f0f0f) | ((uint32_t(vha1) << 4) & 0x10101010u);
            v01_a = uint32_t((vla0 >> 4) & 0x0f0f0f0f) | ((uint32_t(vha0 >> 1) << 4) & 0x10101010u);
            v11_a = uint32_t((vla1 >> 4) & 0x0f0f0f0f) | ((uint32_t(vha1 >> 1) << 4) & 0x10101010u);
            v00_b = uint32_t(vlb0 & 0x0f0f0f0f) | ((uint32_t(vhb0) << 4) & 0x10101010u);
            v10_b = uint32_t(vlb1 & 0x0f0f0f0f) | ((uint32_t(vhb1) << 4) & 0x10101010u);
            v01_b = uint32_t((vlb0 >> 4) & 0x0f0f0f0f) | ((uint32_t(vhb0 >> 1) << 4) & 0x10101010u);
            v11_b = uint32_t((vlb1 >> 4) & 0x0f0f0f0f) | ((uint32_t(vhb1 >> 1) << 4) & 0x10101010u);
        } else {
            v00_a = uint32_t(vla0 & 0x0f0f0f0f);
            v10_a = uint32_t(vla1 & 0x0f0f0f0f);
            v01_a = uint32_t((vla0 >> 4) & 0x0f0f0f0f);
            v11_a = uint32_t((vla1 >> 4) & 0x0f0f0f0f);
            v00_b = uint32_t(vlb0 & 0x0f0f0f0f);
            v10_b = uint32_t(vlb1 & 0x0f0f0f0f);
            v01_b = uint32_t((vlb0 >> 4) & 0x0f0f0f0f);
            v11_b = uint32_t((vlb1 >> 4) & 0x0f0f0f0f);
        }

        int sc0_a, sc1_a, m0_a, m1_a;
        int sc0_b, sc1_b, m0_b, m1_b;
        decode_q45_scales(ba->scales, j, sc0_a, sc1_a, m0_a, m1_a);
        decode_q45_scales(bb->scales, j, sc0_b, sc1_b, m0_b, m1_b);
        const float2 dmf_a = __half22float2(ba->dm);
        const float2 dmf_b = __half22float2(bb->dm);

        const int x_blk0 = kbx * 8 + bq8_offset;
        const WideQ81Block* xg0 = g < ncols ? x + std::size_t(g) * x_stride + x_blk0 : nullptr;
        const uint32_t b0_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0[0].qs)[t]) : 0u;
        const uint32_t b1_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0[0].qs)[4 + t]) : 0u;
        const uint32_t b0_1 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0[1].qs)[t]) : 0u;
        const uint32_t b1_1 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0[1].qs)[4 + t]) : 0u;

        int d0[4], d1[4];
        wide_mma_s8(d0, v00_a, v00_b, v10_a, v10_b, b0_0, b1_0);
        wide_mma_s8(d1, v01_a, v01_b, v11_a, v11_b, b0_1, b1_1);

        // Exact sum of quantized Q8_1 activations (matches native_mmvq's vec_dot_q4_K/q5_K_q8_1,
        // avoiding the ~1e-2 ds.y vs d8*sum(qs) mismatch).
        int d2_0_my = STRATA_DP4A(0x01010101, int(b0_0), STRATA_DP4A(0x01010101, int(b1_0), 0));
        int d2_1_my = STRATA_DP4A(0x01010101, int(b0_1), STRATA_DP4A(0x01010101, int(b1_1), 0));
        d2_0_my += __shfl_xor_sync(0xffffffffu, d2_0_my, 1);
        d2_0_my += __shfl_xor_sync(0xffffffffu, d2_0_my, 2);
        d2_1_my += __shfl_xor_sync(0xffffffffu, d2_1_my, 1);
        d2_1_my += __shfl_xor_sync(0xffffffffu, d2_1_my, 2);
        const int d2_0_c0 = __shfl_sync(0xffffffffu, d2_0_my, 4 * c0_idx);
        const int d2_0_c1 = __shfl_sync(0xffffffffu, d2_0_my, 4 * c1_idx);
        const int d2_1_c0 = __shfl_sync(0xffffffffu, d2_1_my, 4 * c0_idx);
        const int d2_1_c1 = __shfl_sync(0xffffffffu, d2_1_my, 4 * c1_idx);

        const WideQ81Block* xc0 = x + std::size_t(c0_idx) * x_stride + x_blk0;
        const WideQ81Block* xc1 = x + std::size_t(c1_idx) * x_stride + x_blk0;
        const float d8_0_c0 = __low2float(xc0[0].ds), d8_1_c0 = __low2float(xc0[1].ds);
        const float d8_0_c1 = __low2float(xc1[0].ds), d8_1_c1 = __low2float(xc1[1].ds);

        acc0 += dmf_a.x * (d8_0_c0 * float(d0[0] * sc0_a) + d8_1_c0 * float(d1[0] * sc1_a))
              - dmf_a.y * (d8_0_c0 * float(d2_0_c0 * m0_a) + d8_1_c0 * float(d2_1_c0 * m1_a));
        acc1 += dmf_a.x * (d8_0_c1 * float(d0[1] * sc0_a) + d8_1_c1 * float(d1[1] * sc1_a))
              - dmf_a.y * (d8_0_c1 * float(d2_0_c1 * m0_a) + d8_1_c1 * float(d2_1_c1 * m1_a));
        acc2 += dmf_b.x * (d8_0_c0 * float(d0[2] * sc0_b) + d8_1_c0 * float(d1[2] * sc1_b))
              - dmf_b.y * (d8_0_c0 * float(d2_0_c0 * m0_b) + d8_1_c0 * float(d2_1_c0 * m1_b));
        acc3 += dmf_b.x * (d8_0_c1 * float(d0[3] * sc0_b) + d8_1_c1 * float(d1[3] * sc1_b))
              - dmf_b.y * (d8_0_c1 * float(d2_0_c1 * m0_b) + d8_1_c1 * float(d2_1_c1 * m1_b));

        if (kbx + 1 < nb) {
            __syncthreads();
            if (!aligned16) stage_block(kbx + 1, nxt);
        }
    }

    smem[wp][g][2 * t] = acc0;
    smem[wp][g][2 * t + 1] = acc1;
    smem[wp][g + 8][2 * t] = acc2;
    smem[wp][g + 8][2 * t + 1] = acc3;
    __syncthreads();

    if (tid < 16 * ncols) {
        const int row = tid & 15;
        const int col = tid >> 4;
        if (row0 + row < n_out) {
            y[std::size_t(col) * n_out + row0 + row] =
                (smem[0][row][col] + smem[1][row][col]) + (smem[2][row][col] + smem[3][row][col]);
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

__global__ void __launch_bounds__(128, 4)
poly_q6k_mma_fast_kernel(const WideQ6KBlock* __restrict__ w, const WideQ81Block* __restrict__ x,
                         float* __restrict__ y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // 2-stage coalesced SMEM staging: 16 rows x 210 B (padded to 216 B, 8-byte aligned) x 2 = 6912 B.
    // Eliminates 1.68x redundant uncoalesced 2-byte global loads across the 4 warps.
    __shared__ alignas(16) uint8_t w_smem[2][16][216];
    __shared__ float smem[4][16][8];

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

    const int row0 = int(blockIdx.x) * 16;
    const int nb = n_in / kWideQK;
    const int x_stride = n_in / kWideQ8K;
    const int c0_idx = min(2 * t, ncols - 1);
    const int c1_idx = min(2 * t + 1, ncols - 1);

    const int r_ld = tid >> 3;
    const int l8 = tid & 7;
    const WideQ6KBlock* w_ld_base = w + std::size_t(min(row0 + r_ld, n_out - 1)) * nb;
    auto stage_block = [&](int kbx, int stage) {
        const uint16_t* src16 = reinterpret_cast<const uint16_t*>(w_ld_base + kbx);
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(w_smem[stage][r_ld]);
#pragma unroll
        for (int i = 0; i < 13; ++i) {
            dst16[i * 8 + l8] = src16[i * 8 + l8];
        }
        if (l8 == 0) dst16[104] = src16[104];
    };

    if (nb > 0) {
        stage_block(0, 0);
        __syncthreads();
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int kbx = 0; kbx < nb; ++kbx) {
        const int cur = kbx & 1;
        const int nxt = cur ^ 1;
        const WideQ6KBlock* ba = reinterpret_cast<const WideQ6KBlock*>(w_smem[cur][g]);
        const WideQ6KBlock* bb = reinterpret_cast<const WideQ6KBlock*>(w_smem[cur][g + 8]);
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

        if (kbx + 1 < nb) stage_block(kbx + 1, nxt);

        const int x_blk0 = kbx * 8 + bq8_0;
        const WideQ81Block* xg0 = g < ncols ? x + std::size_t(g) * x_stride + x_blk0 : nullptr;
        const WideQ81Block* xg1 = xg0 ? xg0 + 2 : nullptr;
        const uint32_t b0_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[t]) : 0u;
        const uint32_t b1_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[4 + t]) : 0u;
        const uint32_t b0_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[t]) : 0u;
        const uint32_t b1_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[4 + t]) : 0u;

        int d0_lo[4], d0_hi[4], d1_lo[4], d1_hi[4];
        wide_mma_s8(d0_lo, a0_0, a1_0, 0u, 0u, b0_0, b1_0);
        wide_mma_s8(d0_hi, 0u, 0u, a2_0, a3_0, b0_0, b1_0);
        wide_mma_s8(d1_lo, a0_1, a1_1, 0u, 0u, b0_1, b1_1);
        wide_mma_s8(d1_hi, 0u, 0u, a2_1, a3_1, b0_1, b1_1);

        const WideQ81Block* xc0 = x + std::size_t(c0_idx) * x_stride + x_blk0;
        const WideQ81Block* xc1 = x + std::size_t(c1_idx) * x_stride + x_blk0;
        const float d8_0_c0 = __low2float(xc0[0].ds), d8_1_c0 = __low2float(xc0[2].ds);
        const float d8_0_c1 = __low2float(xc1[0].ds), d8_1_c1 = __low2float(xc1[2].ds);

        acc0 += da * (d8_0_c0 * float(d0_lo[0] * sc0_a_lo + d0_hi[0] * sc0_a_hi) +
                      d8_1_c0 * float(d1_lo[0] * sc1_a_lo + d1_hi[0] * sc1_a_hi));
        acc1 += da * (d8_0_c1 * float(d0_lo[1] * sc0_a_lo + d0_hi[1] * sc0_a_hi) +
                      d8_1_c1 * float(d1_lo[1] * sc1_a_lo + d1_hi[1] * sc1_a_hi));
        acc2 += db * (d8_0_c0 * float(d0_lo[2] * sc0_b_lo + d0_hi[2] * sc0_b_hi) +
                      d8_1_c0 * float(d1_lo[2] * sc1_b_lo + d1_hi[2] * sc1_b_hi));
        acc3 += db * (d8_0_c1 * float(d0_lo[3] * sc0_b_lo + d0_hi[3] * sc0_b_hi) +
                      d8_1_c1 * float(d1_lo[3] * sc1_b_lo + d1_hi[3] * sc1_b_hi));

        if (kbx + 1 < nb) __syncthreads();
    }

    smem[wp][g][2 * t] = acc0;
    smem[wp][g][2 * t + 1] = acc1;
    smem[wp][g + 8][2 * t] = acc2;
    smem[wp][g + 8][2 * t + 1] = acc3;
    __syncthreads();

    if (tid < 16 * ncols) {
        const int row = tid & 15;
        const int col = tid >> 4;
        if (row0 + row < n_out) {
            y[std::size_t(col) * n_out + row0 + row] =
                (smem[0][row][col] + smem[1][row][col]) + (smem[2][row][col] + smem[3][row][col]);
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

struct DevCaps {
    int sms = 0;
    int cap = 0;  // -1 unsupported, 1 <=32 KiB SMEM (NTILES=1,2), 2 <=64 KiB dynamic SMEM (NTILES=1,2,4)
};

std::mutex& caps_mutex() {
    static std::mutex m;
    return m;
}

DevCaps query_caps() {
    static std::atomic<int> state[64];
    static std::atomic<int> sms_cache[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return {};
    }
    int v = state[dev].load(std::memory_order_acquire);
    if (v == 0) {
        std::lock_guard<std::mutex> lk(caps_mutex());
        v = state[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            int major = 0, sms = 0;
            cudaFuncAttributes fa[11]{};
            const bool ok =
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[0], poly_q80_mma_8blk_kernel) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[1], poly_q80_mma_wide_kernel<1>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[2], poly_q80_mma_wide_kernel<2>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[3], poly_q80_mma_wide_kernel<4>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[4], poly_q6k_mma_wide_kernel) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[5], poly_q45k_mma_wide_kernel<true, 1>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[6], poly_q45k_mma_wide_kernel<true, 2>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[7], poly_q45k_mma_wide_kernel<true, 4>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[8], poly_q45k_mma_wide_kernel<false, 1>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[9], poly_q45k_mma_wide_kernel<false, 2>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[10], poly_q45k_mma_wide_kernel<false, 4>) == cudaSuccess &&
                major >= 8 && sms > 0;
            bool ptx_ok = ok;
            for (int i = 0; ptx_ok && i < 11; ++i) ptx_ok = (fa[i].ptxVersion >= 80);
            if (!ptx_ok) {
                (void) cudaGetLastError();
                v = -1;
            } else {
                // Pre-configure dynamic SMEM attributes BEFORE CUDA Graph capture (Blackwell sm_120 SMEM rule).
                const int smem32 = int(wide_part_smem_bytes<2>());
                const int smem64 = int(wide_part_smem_bytes<4>());
                (void) cudaFuncSetAttribute(poly_q80_mma_wide_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem32);
                (void) cudaFuncSetAttribute(poly_q6k_mma_wide_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem32);
                (void) cudaFuncSetAttribute(poly_q45k_mma_wide_kernel<true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem32);
                (void) cudaFuncSetAttribute(poly_q45k_mma_wide_kernel<false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem32);
                (void) cudaGetLastError();
                const bool s64 =
                    cudaFuncSetAttribute(poly_q80_mma_wide_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem64) == cudaSuccess &&
                    cudaFuncSetAttribute(poly_q45k_mma_wide_kernel<true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem64) == cudaSuccess &&
                    cudaFuncSetAttribute(poly_q45k_mma_wide_kernel<false, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem64) == cudaSuccess;
                if (!s64) (void) cudaGetLastError();
                v = s64 ? 2 : 1;
            }
            sms_cache[dev].store(sms, std::memory_order_relaxed);
            state[dev].store(v, std::memory_order_release);
        }
    }
    return DevCaps{sms_cache[dev].load(std::memory_order_relaxed), v > 0 ? v : 0};
}

void check_launch(const char* what) {
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess)
        throw std::runtime_error(std::string("wide_mmvq ") + what + ": " + cudaGetErrorString(err));
}

template <bool IsQ5K>
bool launch_q45k(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                 const DevCaps& dc, cudaStream_t s) {
    using Block = std::conditional_t<IsQ5K, WideQ5KBlock, WideQ4KBlock>;
    const auto* w = static_cast<const Block*>(weights);
    const auto* x = static_cast<const WideQ81Block*>(x_q8_1);
    const unsigned gx = unsigned((n_out + 15) / 16);
    const unsigned gy32 = unsigned((ncols + 31) / 32);
    const unsigned gy16 = unsigned((ncols + 15) / 16);
    const unsigned gy8 = unsigned((ncols + 7) / 8);
    if (dc.cap >= 2 && ncols > 16 && gy32 <= 65535u && std::size_t(gx) * gy32 >= std::size_t(dc.sms)) {
        launch_pdl(poly_q45k_mma_wide_kernel<IsQ5K, 4>, dim3(gx, gy32), dim3(256), wide_part_smem_bytes<4>(), s,
                   w, x, y, n_in, n_out, ncols);
        check_launch(IsQ5K ? "q5k<4>" : "q4k<4>");
        return true;
    }
    if (gy16 <= 65535u && std::size_t(gx) * gy16 >= std::size_t(dc.sms)) {
        launch_pdl(poly_q45k_mma_wide_kernel<IsQ5K, 2>, dim3(gx, gy16), dim3(256), wide_part_smem_bytes<2>(), s,
                   w, x, y, n_in, n_out, ncols);
        check_launch(IsQ5K ? "q5k<2>" : "q4k<2>");
        return true;
    }
    if (gy8 <= 65535u) {
        launch_pdl(poly_q45k_mma_wide_kernel<IsQ5K, 1>, dim3(gx, gy8), dim3(256), wide_part_smem_bytes<1>(), s,
                   w, x, y, n_in, n_out, ncols);
        check_launch(IsQ5K ? "q5k<1>" : "q4k<1>");
        return true;
    }
    return false;
}

#endif  // !HIP

}  // namespace

bool enabled() noexcept {
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    return false;
#else
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_POLY_WIDE_MMA");
        return !(v != nullptr && v[0] == '0');
    }();
    return env_on;
#endif
}

void set_override(int mode) noexcept { g_override.store(mode, std::memory_order_relaxed); }

bool device_supported() noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    return false;
#else
    return query_caps().cap > 0;
#endif
}

void warm() noexcept {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    (void) query_caps();
#endif
}

bool run_q80_8blk(const void* weights, const void* x_q8_1, float* y,
                  int n_in, int n_out, int ncols, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    (void) weights; (void) x_q8_1; (void) y; (void) n_in; (void) n_out; (void) ncols; (void) stream;
    return false;
#else
    if (ncols < 1 || ncols > 8 || n_in <= 0 || n_out <= 0 || (n_in % kWideQ8K) != 0 ||
        !weights || !x_q8_1 || !y)
        return false;
    const DevCaps dc = query_caps();
    if (dc.cap <= 0) return false;
    const auto* w = static_cast<const WideQ80Block*>(weights);
    const auto* x = static_cast<const WideQ81Block*>(x_q8_1);
    const unsigned gx = unsigned((n_out + 15) / 16);
    launch_pdl(poly_q80_mma_8blk_kernel, dim3(gx), dim3(256), 0, static_cast<cudaStream_t>(stream),
               w, x, y, n_in, n_out, ncols);
    check_launch("q80_8blk");
    return true;
#endif
}

bool run(int ggml_type, const void* weights, const void* x_q8_1, float* y,
         int n_in, int n_out, int ncols, void* stream, bool allow_narrow_q80) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    (void) ggml_type; (void) weights; (void) x_q8_1; (void) y;
    (void) n_in; (void) n_out; (void) ncols; (void) stream; (void) allow_narrow_q80;
    return false;
#else
    if (n_out <= 0 || n_in <= 0 || ncols <= 0 || !weights || !x_q8_1 || !y) return false;
    if (ncols <= 8) {
        if (allow_narrow_q80 && ggml_type == 8 && ncols >= 4 && (n_in % kWideQ8K) == 0)
            return run_q80_8blk(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        static const bool fast_kq = [] {
            const char* v = std::getenv("STRATA_POLY_WIDE_MMA_FAST");
            return !(v != nullptr && v[0] == '0');
        }();
        if (fast_kq && ncols >= 3 && (n_in % kWideQK) == 0 &&
            (ggml_type == 12 || ggml_type == 13 || ggml_type == 14)) {
            const DevCaps dc = query_caps();
            if (dc.cap <= 0) return false;
            const auto s = static_cast<cudaStream_t>(stream);
            const unsigned gx = unsigned((n_out + 15) / 16);
            if (ggml_type == 13) {
                launch_pdl(poly_q45k_mma_fast_kernel<true>, dim3(gx), dim3(128), 0, s,
                           static_cast<const WideQ5KBlock*>(weights), static_cast<const WideQ81Block*>(x_q8_1), y,
                           n_in, n_out, ncols);
                check_launch("q5k_fast");
                return true;
            }
            if (ggml_type == 12) {
                launch_pdl(poly_q45k_mma_fast_kernel<false>, dim3(gx), dim3(128), 0, s,
                           static_cast<const WideQ4KBlock*>(weights), static_cast<const WideQ81Block*>(x_q8_1), y,
                           n_in, n_out, ncols);
                check_launch("q4k_fast");
                return true;
            }
            launch_pdl(poly_q6k_mma_fast_kernel, dim3(gx), dim3(128), 0, s,
                       static_cast<const WideQ6KBlock*>(weights), static_cast<const WideQ81Block*>(x_q8_1), y,
                       n_in, n_out, ncols);
            check_launch("q6k_fast");
            return true;
        }
        return false;
    }
    const DevCaps dc = query_caps();
    if (dc.cap <= 0) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    if (ggml_type == 8 && (n_in % kWideQ8K) == 0) {
        const auto* w = static_cast<const WideQ80Block*>(weights);
        const auto* x = static_cast<const WideQ81Block*>(x_q8_1);
        const unsigned gx = unsigned((n_out + 15) / 16);
        const unsigned gy32 = unsigned((ncols + 31) / 32);
        const unsigned gy16 = unsigned((ncols + 15) / 16);
        const unsigned gy8 = unsigned((ncols + 7) / 8);
        if (dc.cap >= 2 && ncols > 16 && gy32 <= 65535u && std::size_t(gx) * gy32 >= std::size_t(dc.sms)) {
            launch_pdl(poly_q80_mma_wide_kernel<4>, dim3(gx, gy32), dim3(256), wide_part_smem_bytes<4>(), s,
                       w, x, y, n_in, n_out, ncols);
            check_launch("q80_wide<4>");
            return true;
        }
        if (gy16 <= 65535u && std::size_t(gx) * gy16 >= std::size_t(dc.sms)) {
            launch_pdl(poly_q80_mma_wide_kernel<2>, dim3(gx, gy16), dim3(256), wide_part_smem_bytes<2>(), s,
                       w, x, y, n_in, n_out, ncols);
            check_launch("q80_wide<2>");
            return true;
        }
        if (gy8 <= 65535u) {
            launch_pdl(poly_q80_mma_wide_kernel<1>, dim3(gx, gy8), dim3(256), wide_part_smem_bytes<1>(), s,
                       w, x, y, n_in, n_out, ncols);
            check_launch("q80_wide<1>");
            return true;
        }
        return false;
    }
    if ((n_in % kWideQK) != 0) return false;
    if (ggml_type == 14) {
        const unsigned gx = unsigned((n_out + 15) / 16);
        const unsigned gy16 = unsigned((ncols + 15) / 16);
        if (gy16 > 65535u) return false;
        launch_pdl(poly_q6k_mma_wide_kernel, dim3(gx, gy16), dim3(128), wide_part_smem_bytes<2>(), s,
                   static_cast<const WideQ6KBlock*>(weights), static_cast<const WideQ81Block*>(x_q8_1), y,
                   n_in, n_out, ncols);
        check_launch("q6k_wide");
        return true;
    }
    if (ggml_type == 13) return launch_q45k<true>(weights, x_q8_1, y, n_in, n_out, ncols, dc, s);
    if (ggml_type == 12) return launch_q45k<false>(weights, x_q8_1, y, n_in, n_out, ncols, dc, s);
    return false;
#endif
}

}  // namespace strata::poly::wide_mmvq
