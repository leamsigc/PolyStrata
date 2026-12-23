// src/poly/prefill_q8_gemm.cu - W8A8 Q8_0 INT8 Tensor Core dense prefill GEMM (mma.sync.m16n8k32.s8)
// and zero-extra-VRAM Q8_0 <-> q8_planes repacking helpers for PolyStrata.
//
// Portions of the 128x128 adjacent-register INT8 MMA tile schedule, vectorized warp quantizer, and
// SM90+ TMA loader are adapted from Basalt (Apache-2.0).
#include "prefill_q8_gemm.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
#include <cuda.h>
#define STRATA_PREFILL_Q8_HAVE_TMA_HDR 1
#endif
#define STRATA_PREFILL_Q8_CUDA 1
#endif

// Local patch: __grid_constant__ needs compute_70+; drop it for Pascal (sm_6x) device passes.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define STRATA_GRID_CONST
#else
#define STRATA_GRID_CONST __grid_constant__
#endif

namespace strata::poly::prefill_q8 {

namespace {

std::atomic<int> g_q8_tc_override{-1};
std::atomic<int> g_q8_planes_override{-1};
std::atomic<int> g_tile_hint{0};

inline size_t scale_off(int64_t rows, int64_t cols) noexcept {
    return (static_cast<size_t>(rows) * static_cast<size_t>(cols) + 15u) & ~size_t(15u);
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) noexcept {
    if (rows <= 0 || cols <= 0) return 0;
    return scale_off(rows, cols) +
           static_cast<size_t>(cols >> 5) * static_cast<size_t>(act_scale_ld(rows)) * sizeof(float);
}

float* act_scales(void* act, int64_t rows, int64_t cols) noexcept {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(act) + scale_off(rows, cols));
}

size_t scale_plane_bytes(int64_t rows, int64_t cols) noexcept {
    if (rows <= 0 || cols <= 0) return 0;
    return static_cast<size_t>(cols >> 5) * static_cast<size_t>(scale_plane_ld(rows)) * sizeof(uint16_t);
}

bool q8_tc_enabled() noexcept {
    if (!q8_tc_device_supported()) return false;
    const int ov = g_q8_tc_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 0;
    static const bool env_on = []() {
        const char* v = std::getenv("STRATA_POLY_Q8_TC");
        // Default ON on CUDA SM80+ (validated on RTX 4090 D: KLD <= 6.0e-5, +2.35..+4.77% pp on UD-IQ2_XS);
        // STRATA_POLY_Q8_TC=0 produces 100% byte-identical fallback to existing i8m/BF16 path.
        return !(v && v[0] == '0');
    }();
    return env_on;
}

void q8_tc_override(int mode) noexcept { g_q8_tc_override.store(mode, std::memory_order_relaxed); }

bool q8_planes_enabled() noexcept {
    const int ov = g_q8_planes_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 0 && q8_tc_device_supported();
    if (!q8_tc_enabled() || !q8_tc_device_supported()) return false;
    static const bool env_on = []() {
        const char* v = std::getenv("STRATA_POLY_Q8_PLANES");
        // Default ON on CUDA SM80+ (0 MiB extra VRAM in-place Q8_0 -> q8_planes repack; =0 rolls back).
        return !(v && v[0] == '0');
    }();
    return env_on;
}

void q8_planes_override(int mode) noexcept { g_q8_planes_override.store(mode, std::memory_order_relaxed); }

void set_tile_hint(TileHint hint) noexcept { g_tile_hint.store(static_cast<int>(hint), std::memory_order_relaxed); }

TileHint tile_hint() noexcept { return static_cast<TileHint>(g_tile_hint.load(std::memory_order_relaxed)); }

#if !defined(STRATA_PREFILL_Q8_CUDA)

bool q8_tc_device_supported() noexcept { return false; }
void quantize_f32(const float*, int64_t, int64_t, int64_t, void*, void*) {}
void quantize_h16(const uint16_t*, bool, int64_t, int64_t, int64_t, void*, void*) {}
void from_q8_0(const void*, int64_t, int64_t, int64_t, int8_t*, uint16_t*, void*) {}
void transpose_scales(const uint16_t*, int64_t, int64_t, uint16_t*, void*) {}
void repack_q8_0_to_planes(const void*, int64_t, int64_t, void*, void*) {}
bool repack_q8_0_to_planes_inplace(void*, int64_t, int64_t, void*, size_t, void*) { return false; }
void unpack_planes_to_q8_0(const void*, int64_t, int64_t, void*, void*) {}
bool gemm_segmented(const Segment*, int, int64_t, const void*, int64_t, Epilogue, void*) { return false; }
bool gemm(const int8_t*, const uint16_t*, int64_t, int64_t, const void*, int64_t, float*, int64_t, Epilogue, void*,
          float) {
    return false;
}
bool gemm_q8_0_segmented(const Q80Segment*, int, int64_t, const void*, int64_t, Epilogue, void*) { return false; }
bool gemm_q8_0(const void*, int64_t, int64_t, const void*, int64_t, float*, int64_t, Epilogue, void*, float) {
    return false;
}
void warm_mmvq() noexcept {}
void mmvq_multi(const DecodeMat*, int, const void*, int, int, void*) {
    throw std::runtime_error("prefill_q8 mmvq_multi: CUDA required");
}
void mmvq(const void*, const void*, float*, int, int, int, void*, float) {
    throw std::runtime_error("prefill_q8 mmvq: CUDA required");
}
bool mmvq_swiglu_q8_1(const void*, float, const void*, float, const void*, void*, int, int, int, float, void*) {
    return false;
}

#else

namespace {

constexpr int BK = 128;
constexpr int ST = 2;

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("prefill_q8 ") + what + ": " + cudaGetErrorString(e));
}

struct DevCaps {
    int major = 0;
    int sm_count = 64;
    int max_smem_optin = 48 * 1024;
    bool ok = false;
};

bool get_dev_caps(int& dev_out, DevCaps& out) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    dev_out = dev;
    static std::atomic<int> inited[64];
    static DevCaps caps[64];
    if (inited[dev].load(std::memory_order_acquire) == 0) {
        DevCaps c{};
        int maj = 0, sms = 0, smem = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            c.major = maj;
            if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0)
                c.sm_count = sms;
            if (cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && smem > 0)
                c.max_smem_optin = smem;
            c.ok = (maj >= 8);
        }
        (void) cudaGetLastError();
        caps[dev] = c;
        inited[dev].store(1, std::memory_order_release);
    }
    out = caps[dev];
    return out.ok;
}

template <int BT, int BR, int RAW_MODE = 0>
constexpr int cp_smem_bytes() {
    if constexpr (RAW_MODE == 0) {
        return ST * BT * BK + ST * BR * BK + ST * 4 * BT * static_cast<int>(sizeof(float)) +
               ST * 4 * BR * static_cast<int>(sizeof(__half));
    } else if constexpr (RAW_MODE == 1) {
        // Double-buffered activations (act + asc) + single decoded wt/wsc + 256-col raw_q8 staging (272 B/row = 17 x 16B):
        // 128x128: 32768 + 4096 + 16384 + 1024 + 34816 = 89,088 B (87 KiB, fits <= 99 KiB on all SM80+)
        //  64x64 : 16384 + 2048 +  8192 +  512 + 17408 = 44,544 B (43.5 KiB, 2 CTAs/SM = 87 KiB <= 99 KiB)
        return ST * BT * BK + ST * 4 * BT * static_cast<int>(sizeof(float)) +
               BR * BK + 4 * BR * static_cast<int>(sizeof(__half)) + BR * 272;
    } else {
        // Edge fallback (K % 256 != 0 or non-16B-aligned Q8_0): 128-col raw_q8 staging (136 B/row)
        return ST * BT * BK + ST * 4 * BT * static_cast<int>(sizeof(float)) +
               BR * BK + 4 * BR * static_cast<int>(sizeof(__half)) + BR * 136;
    }
}

// ---- Device PTX helpers (SM80+ guarded so sm_75 compiles cleanly) ----

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ int sw(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }
__device__ __forceinline__ unsigned su(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}

__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3, unsigned a0, unsigned a1, unsigned a2,
                                       unsigned a3, unsigned b0, unsigned b1) {
    int z = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
}

__device__ __forceinline__ void cp16_zfill(void* dst, const void* src, bool valid) {
    const unsigned sa = su(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(src), "r"(valid ? 16 : 0)
                 : "memory");
}

__device__ __forceinline__ void cp16_cg_zfill(void* dst, const void* src, bool valid) {
    const unsigned sa = su(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(src), "r"(valid ? 16 : 0)
                 : "memory");
}

__device__ __forceinline__ void cp8_zfill(void* dst, const void* src, bool valid) {
    const unsigned sa = su(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(sa), "l"(src), "r"(valid ? 8 : 0)
                 : "memory");
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
#endif

// ---- Kernel parameter structs ----

struct CpSeg {
    const int8_t* w_codes;     // pre-unpacked [rows][K] (planes mode)
    const uint16_t* w_scale;   // transposed [K/32][w_sc_ld] (planes mode)
    const uint8_t* w_q80;      // raw 34-byte Q8_0 blocks (direct mode)
    float* dst;
    int64_t ld;
    float out_scale;
    int rows;
    int w_sc_ld;
    int tile0;
    int align_mode;            // 2 = 16B aligned & k_blocks % 8 == 0 (272 B/row = 17 x 16B); 1 = 8B aligned & k_blocks % 4 == 0; 0 = edge
};

struct CpArgs {
    CpSeg seg[kMaxSegments];
    const int8_t* act_codes;
    const float* a_scale;
    int nseg;
    int ntok;
    int k_cols;
    int tok_tiles;
    int total_tiles;
    int k_tiles;
    int k_blocks;
    int a_sc_ld;
    int epi;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void store_pair(float* dst_f, int64_t tk, int64_t ld, int r, int rows,
                                           float v0, float v1, int epi) {
    if (epi == static_cast<int>(Epilogue::StoreBF16)) {
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst_f) + tk * ld + r;
        if (r + 1 < rows && ((reinterpret_cast<uintptr_t>(dst16) & 3u) == 0u)) {
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(dst16) = b2;
        } else {
            dst16[0] = __bfloat16_as_ushort(__float2bfloat16_rn(v0));
            if (r + 1 < rows) dst16[1] = __bfloat16_as_ushort(__float2bfloat16_rn(v1));
        }
        return;
    }
    float* p = dst_f + tk * ld + r;
    const bool aligned2 = (r + 1 < rows) && ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u);
    if (epi == static_cast<int>(Epilogue::Add)) {
        if (aligned2) {
            float2* p2 = reinterpret_cast<float2*>(p);
            float2 cur = *p2;
            cur.x += v0;
            cur.y += v1;
            *p2 = cur;
        } else {
            p[0] += v0;
            if (r + 1 < rows) p[1] += v1;
        }
    } else {
        if (aligned2) {
            *reinterpret_cast<float2*>(p) = make_float2(v0, v1);
        } else {
            p[0] = v0;
            if (r + 1 < rows) p[1] = v1;
        }
    }
}
#endif

// Unified SM80+ cp.async INT8 Tensor Core GEMM kernel (0 stack spills across all instantiations):
//   - BT=128, BR=128: 16 warps (512 threads, 1 CTA/SM, 70/87 KiB SMEM)
//   - BT=64,  BR=64:   4 warps (128 threads, 2 CTAs/SM, 35/43.5 KiB SMEM)
//   - RAW_MODE == 0: pre-unpacked q8_planes + transposed FP16 scales via cp.async.ca 16B
//   - RAW_MODE == 1: fast direct Q8_0 (K % 256 == 0, 16B-aligned) via 256-col 16B cp.async.cg + SMEM unpack
//   - RAW_MODE == 2: general direct Q8_0 edge fallback (any K % 32 == 0, any alignment)
template <int BT, int BR, int RAW_MODE>
__global__ void __launch_bounds__((BT / 32) * (BR / 32) * 32, BT == 128 ? 1 : 2)
gemm_cpasync_kernel(const STRATA_GRID_CONST CpArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool IS_RAW = (RAW_MODE != 0);
    constexpr int WT = BT / 32;
    constexpr int WR = BR / 32;
    constexpr int NWARP = WT * WR;
    constexpr int NT = NWARP * 32;
    constexpr int WTOK = 32;
    constexpr int WROW = 32;
    constexpr int MT = 2;
    constexpr int MR = 4;
    constexpr int ACT_B = ST * BT * BK;
    constexpr int ASC_B = ST * 4 * BT * static_cast<int>(sizeof(float));

    extern __shared__ __align__(128) unsigned char raw[];
    unsigned char* act = raw;
    float* asc = reinterpret_cast<float*>(raw + ACT_B);
    unsigned char* wt = raw + ACT_B + ASC_B;
    __half* wsc = reinterpret_cast<__half*>(wt + (IS_RAW ? 1 : ST) * BR * BK);
    unsigned char* raw_q8 = IS_RAW ? reinterpret_cast<unsigned char*>(wsc + 4 * BR) : nullptr;

    // Swizzled CTA tile scheduling (groups of 8 row tiles for L2 reuse of activations).
    constexpr int G = 8;
    const int gsz = G * p.tok_tiles;
    const int grp = static_cast<int>(blockIdx.x) / gsz;
    const int rem = static_cast<int>(blockIdx.x) - grp * gsz;
    const int rg = (grp + 1) * G <= p.total_tiles ? G : (p.total_tiles - grp * G);
    const int rt = grp * G + rem % rg;
    const int tt = rem / rg;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i) {
        if (rt >= p.seg[i].tile0) si = i;
    }
    const CpSeg& seg = p.seg[si];
    const int row0 = (rt - seg.tile0) * BR;
    const int tok0 = tt * BT;
    const int full_kt = p.k_blocks >> 2;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wtk = warp / WR;
    const int wrw = warp % WR;

    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    // Adjacent weight registers (Basalt 2ba7a3e6): each ldsm4 loads two 8-row weight blocks so each block's
    // B fragment sits in two adjacent registers with zero MOV per MMA.
    const int b_row = (lane & 7) + ((am >> 1) << 3);
    const int b_col = (am & 1) * 16;
    const int g = lane >> 2;
    const int c2 = 2 * (lane & 3);
    const int t_off = wtk * WTOK + g;
    const int r_off = wrw * WROW + c2;

    auto issue_act = [&](int kt) {
        const int st = kt & 1;
        unsigned char* act_st = act + st * BT * BK;
        float* asc_st = asc + st * 4 * BT;
        constexpr int ACT_ITERS = (BT * 8) / NT;
#pragma unroll
        for (int i = 0; i < ACT_ITERS; ++i) {
            const int id = tid + i * NT;
            const int row = id >> 3;
            const int ch = id & 7;
            const int byte = ch << 4;
            const bool ok = (RAW_MODE == 1) ? (tok0 + row < p.ntok)
                                            : ((tok0 + row < p.ntok) && (kt * BK + byte < p.k_cols));
            const size_t off = ok ? (static_cast<size_t>(tok0 + row) * static_cast<size_t>(p.k_cols) +
                                     static_cast<size_t>(kt * BK + byte))
                                  : 0u;
            cp16_zfill(act_st + sw(row, byte), p.act_codes + off, ok);
        }
        if (tid < BT) {
            constexpr int PER_KS = BT / 4;
            const int ks = tid / PER_KS;
            const int off_a = (tid % PER_KS) * 4;
            const int kb = kt * 4 + ks;
            const bool ok = (RAW_MODE == 1) ? true : (kb < p.k_blocks);
            const size_t soff = ok ? (static_cast<size_t>(kb) * static_cast<size_t>(p.a_sc_ld) +
                                      static_cast<size_t>(tok0 + off_a))
                                   : 0u;
            cp16_zfill(asc_st + ks * BT + off_a, p.a_scale + soff, ok);
        }
    };

    auto issue_wt_planes = [&](int kt) {
        const int st = kt & 1;
        unsigned char* wt_st = wt + st * BR * BK;
        __half* wsc_st = wsc + st * 4 * BR;
        constexpr int WT_ITERS = (BR * 8) / NT;
#pragma unroll
        for (int i = 0; i < WT_ITERS; ++i) {
            const int id = tid + i * NT;
            const int row = id >> 3;
            const int ch = id & 7;
            const int byte = ch << 4;
            const bool ok = (row0 + row < seg.rows) && (kt * BK + byte < p.k_cols);
            const size_t off = ok ? (static_cast<size_t>(row0 + row) * static_cast<size_t>(p.k_cols) +
                                     static_cast<size_t>(kt * BK + byte))
                                  : 0u;
            cp16_zfill(wt_st + sw(row, byte), seg.w_codes + off, ok);
        }
        if (tid < BR / 2) {
            constexpr int PER_KS = BR / 8;
            const int ks = tid / PER_KS;
            const int off_w = (tid % PER_KS) * 8;
            const int kb = kt * 4 + ks;
            const bool ok = (RAW_MODE == 1) ? true : (kb < p.k_blocks);
            const size_t soff = ok ? (static_cast<size_t>(kb) * static_cast<size_t>(seg.w_sc_ld) +
                                      static_cast<size_t>(row0 + off_w))
                                   : 0u;
            cp16_zfill(wsc_st + ks * BR + off_w, seg.w_scale + soff, ok);
        }
    };

    // Stream raw 34-byte Q8_0 rows via coalesced cp.async.cg 16B (256 cols = 272 B/row = 17 x 16B) into SMEM raw_q8.
    auto issue_q80_raw256 = [&](int kt_even) {
        constexpr int TOTAL_CHUNKS = BR * 17;  // 2176 for BR=128 (4.25/thread), 1088 for BR=64 (8.5/thread)
        const size_t row_stride = static_cast<size_t>(p.k_blocks) * 34u;
        const size_t base_col = static_cast<size_t>(kt_even * 4) * 34u;
#pragma unroll
        for (int id = tid; id < TOTAL_CHUNKS; id += NT) {
            const int rr = id / 17;
            const int ch = id - rr * 17;
            const bool ok = (row0 + rr < seg.rows);
            const size_t off = ok ? (static_cast<size_t>(row0 + rr) * row_stride + base_col + ch * 16) : 0u;
            cp16_cg_zfill(raw_q8 + rr * 272 + ch * 16, seg.w_q80 + off, ok);
        }
    };

    // Stream raw 34-byte Q8_0 rows via cp.async.ca 8B (128 cols = 136 B/row = 17 x 8B) for k_blocks % 8 == 4.
    auto issue_q80_raw128 = [&](int kt) {
        constexpr int TOTAL_CHUNKS = BR * 17;
        const size_t row_stride = static_cast<size_t>(p.k_blocks) * 34u;
        const size_t base_col = static_cast<size_t>(kt * 4) * 34u;
        for (int id = tid; id < TOTAL_CHUNKS; id += NT) {
            const int rr = id / 17;
            const int ch = id - rr * 17;
            const bool ok = (row0 + rr < seg.rows);
            const size_t off = ok ? (static_cast<size_t>(row0 + rr) * row_stride + base_col + ch * 8) : 0u;
            cp8_zfill(raw_q8 + rr * 136 + ch * 8, seg.w_q80 + off, ok);
        }
    };

    // Unpack SMEM raw_q8 (BR x 4 blocks) into XOR-swizzled SMEM wt + wsc: 1 block/thread (128x128) or 2 (64x64).
    // Uses 4-word STS chunks to minimize peak register usage (0 stack spills in 128x128).
    auto unpack_q80_smem = [&](int row_bytes, int byte_off) {
        constexpr int TOTAL_BLKS = BR * 4;
#pragma unroll
        for (int blk = tid; blk < TOTAL_BLKS; blk += NT) {
            const int rr = blk >> 2;
            const int b = blk & 3;
            const unsigned char* bp = raw_q8 + rr * row_bytes + byte_off + b * 34;
            uint16_t dbits;
            if ((b & 1) == 0) {
                const uint32_t* up = reinterpret_cast<const uint32_t*>(bp);
                uint32_t u0 = up[0];
                dbits = static_cast<uint16_t>(u0 & 0xffffu);
                uint32_t u1 = up[1], u2 = up[2], u3 = up[3], u4 = up[4];
                *reinterpret_cast<uint4*>(wt + sw(rr, b * 32)) = make_uint4(
                    __funnelshift_r(u0, u1, 16), __funnelshift_r(u1, u2, 16),
                    __funnelshift_r(u2, u3, 16), __funnelshift_r(u3, u4, 16));
                uint32_t u5 = up[5], u6 = up[6], u7 = up[7], u8 = up[8];
                *reinterpret_cast<uint4*>(wt + sw(rr, b * 32 + 16)) = make_uint4(
                    __funnelshift_r(u4, u5, 16), __funnelshift_r(u5, u6, 16),
                    __funnelshift_r(u6, u7, 16), __funnelshift_r(u7, u8, 16));
            } else {
                dbits = *reinterpret_cast<const uint16_t*>(bp);
                const uint32_t* up = reinterpret_cast<const uint32_t*>(bp + 2);
                *reinterpret_cast<uint4*>(wt + sw(rr, b * 32)) = make_uint4(up[0], up[1], up[2], up[3]);
                *reinterpret_cast<uint4*>(wt + sw(rr, b * 32 + 16)) = make_uint4(up[4], up[5], up[6], up[7]);
            }
            wsc[b * BR + rr] = __ushort_as_half(dbits);
        }
    };

    // Byte-safe fallback for tail K-tiles (K % 128 != 0) or non-8B-aligned raw Q8_0 pointers.
    auto load_q80_edge_smem = [&](int kt, int nks) {
        const int kb0 = kt * 4;
        const int total_blks = BR * nks;
        for (int blk = tid; blk < total_blks; blk += NT) {
            const int rr = blk / nks;
            const int b = blk - rr * nks;
            const int r_glob = row0 + rr;
            if (r_glob < seg.rows) {
                const uint8_t* bp = seg.w_q80 + (static_cast<int64_t>(r_glob) * p.k_blocks + kb0 + b) * 34;
                wsc[b * BR + rr] = __ushort_as_half(static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8));
                unsigned char* dst0 = wt + sw(rr, b * 32);
                unsigned char* dst1 = wt + sw(rr, b * 32 + 16);
                for (int j = 0; j < 16; ++j) dst0[j] = bp[2 + j];
                for (int j = 0; j < 16; ++j) dst1[j] = bp[18 + j];
            } else {
                wsc[b * BR + rr] = __ushort_as_half(0);
                *reinterpret_cast<uint4*>(wt + sw(rr, b * 32)) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(wt + sw(rr, b * 32 + 16)) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float acc[MT][MR][4] = {};

    // Core MMA block for one 128-col (or tail nks-block) stage already resident in SMEM.
    // Streams a0..a3 per mt (saving 4 live registers -> 0 stack spills in 128x128).
    auto mma_stage = [&](int st, int nks, auto full4_tag) {
        constexpr bool FULL4 = decltype(full4_tag)::value;
        const unsigned char* as = act + st * BT * BK;
        const unsigned char* ws = IS_RAW ? wt : (wt + st * BR * BK);
        const float* a_sc = asc + st * 4 * BT;
        const __half* w_sc = IS_RAW ? wsc : (wsc + st * 4 * BR);
        auto mma_ks = [&](int ks) {
            unsigned b[MR][2];
#pragma unroll
            for (int m2 = 0; m2 < MR; m2 += 2)
                ldsm4(b[m2][0], b[m2][1], b[m2 + 1][0], b[m2 + 1][1],
                      su(ws + sw(wrw * WROW + m2 * 8 + b_row, ks * 32 + b_col)));

            float2 db[MR];
            const __half* wr = w_sc + ks * BR + r_off;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                db[mr] = __half22float2(*reinterpret_cast<const __half2*>(wr + mr * 8));
            }
            const float* ar = a_sc + ks * BT + t_off;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                unsigned a0, a1, a2, a3;
                ldsm4(a0, a1, a2, a3, su(as + sw(wtk * WTOK + mt * 16 + a_row, ks * 32 + a_col)));
                const float da0 = ar[mt * 16];
                const float da1 = ar[mt * 16 + 8];
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    int c0, c1, c2i, c3;
                    mma_s8(c0, c1, c2i, c3, a0, a1, a2, a3, b[mr][0], b[mr][1]);
                    acc[mt][mr][0] = fmaf(static_cast<float>(c0), da0 * db[mr].x, acc[mt][mr][0]);
                    acc[mt][mr][1] = fmaf(static_cast<float>(c1), da0 * db[mr].y, acc[mt][mr][1]);
                    acc[mt][mr][2] = fmaf(static_cast<float>(c2i), da1 * db[mr].x, acc[mt][mr][2]);
                    acc[mt][mr][3] = fmaf(static_cast<float>(c3), da1 * db[mr].y, acc[mt][mr][3]);
                }
            }
        };
        if constexpr (FULL4) {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) mma_ks(ks);
        } else {
            for (int ks = 0; ks < nks; ++ks) mma_ks(ks);
        }
    };

    if constexpr (RAW_MODE == 0) {
        if (p.k_tiles > 0) {
            issue_act(0);
            issue_wt_planes(0);
            cp_commit();
            cp_wait<0>();
            __syncthreads();
        }
        for (int kt = 0; kt < full_kt; ++kt) {
            const bool has_next = (kt + 1 < p.k_tiles);
            if (has_next) {
                issue_act(kt + 1);
                issue_wt_planes(kt + 1);
                cp_commit();
            }
            mma_stage(kt & 1, 4, std::true_type{});
            if (has_next) {
                cp_wait<0>();
                __syncthreads();
            }
        }
        if (full_kt < p.k_tiles) {
            mma_stage(full_kt & 1, p.k_blocks - full_kt * 4, std::false_type{});
        }
    } else if constexpr (RAW_MODE == 1) {
        // Dedicated fast path: K % 256 == 0 and 16B-aligned Q8_0 -> single tight loop, 16B cp.async.cg, 0 stack spills.
        if (full_kt > 0) {
            issue_act(0);
            issue_q80_raw256(0);
            cp_commit();
            cp_wait<0>();
            __syncthreads();
            unpack_q80_smem(272, 0);
            __syncthreads();
        }
        for (int kt = 0; kt < full_kt; ++kt) {
            const bool has_next = (kt + 1 < full_kt);
            if (has_next) {
                issue_act(kt + 1);
                if ((kt & 1) != 0) issue_q80_raw256(kt + 1);
                cp_commit();
            }
            mma_stage(kt & 1, 4, std::true_type{});
            if (has_next) {
                cp_wait<0>();
                __syncthreads();
                unpack_q80_smem(272, (kt & 1) == 0 ? 136 : 0);
                __syncthreads();
            }
        }
    } else {
        // General path: 8B-aligned (K % 128 == 0) or non-multiple edge shapes (K % 32 == 0).
        if (p.k_tiles > 0) {
            issue_act(0);
            const bool fast0 = (0 < full_kt) && (seg.align_mode == 1);
            if (fast0) issue_q80_raw128(0);
            cp_commit();
            cp_wait<0>();
            __syncthreads();
            if (fast0) unpack_q80_smem(136, 0);
            else load_q80_edge_smem(0, min(4, p.k_blocks));
            __syncthreads();
        }
        for (int kt = 0; kt < p.k_tiles; ++kt) {
            const bool has_next = (kt + 1 < p.k_tiles);
            if (has_next) {
                issue_act(kt + 1);
                if ((kt + 1 < full_kt) && (seg.align_mode == 1)) issue_q80_raw128(kt + 1);
                cp_commit();
            }
            if (kt < full_kt) mma_stage(kt & 1, 4, std::true_type{});
            else mma_stage(kt & 1, p.k_blocks - full_kt * 4, std::false_type{});
            if (has_next) {
                cp_wait<0>();
                __syncthreads();
                if ((kt + 1 < full_kt) && (seg.align_mode == 1)) {
                    unpack_q80_smem(136, 0);
                } else {
                    load_q80_edge_smem(kt + 1, min(4, p.k_blocks - (kt + 1) * 4));
                }
                __syncthreads();
            }
        }
    }

    const float sc = seg.out_scale;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + t_off + mt * 16 + h * 8;
            if (tk >= p.ntok) continue;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int r = row0 + r_off + mr * 8;
                if (r < seg.rows) {
                    const float v0 = (sc == 1.0f) ? acc[mt][mr][2 * h] : acc[mt][mr][2 * h] * sc;
                    const float v1 = (sc == 1.0f) ? acc[mt][mr][2 * h + 1] : acc[mt][mr][2 * h + 1] * sc;
                    store_pair(seg.dst, tk, seg.ld, r, seg.rows, v0, v1, p.epi);
                }
            }
        }
    }
#endif
}

// ---- Optional SM90+/SM120 TMA kernel for pre-unpacked q8_planes (guarded cleanly for CUDA 12.4 sm_75;89) ----

#if defined(STRATA_PREFILL_Q8_HAVE_TMA_HDR)
struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "TmaDesc size");

struct TmaSeg {
    const __half* w_scale;
    float* dst;
    int64_t ld;
    float out_scale;
    int rows;
    int w_sc_ld;
    int tile0;
};

struct TmaArgs {
    TmaDesc tm[1 + kMaxSegments];
    TmaSeg seg[kMaxSegments];
    const float* a_scale;
    int nseg, ntok, tok_tiles, total_tiles, k_tiles, k_blocks, a_sc_ld, epi;
};

template <int BT, int BR>
constexpr int tma_smem_bytes() {
    return ST * BT * BK + ST * BR * BK + ST * 4 * BT * static_cast<int>(sizeof(float)) +
           ST * 4 * BR * static_cast<int>(sizeof(__half)) + 3 * ST * 8;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void mb_init(unsigned long long* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned long long* b, unsigned phase) {
    asm volatile(
        "{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n@d bra e_%=;\nbra "
        "w_%=;\ne_%=:\n}\n" ::"r"(su(b)),
        "r"(phase), "r"(0x989680u)
        : "memory");
}
__device__ __forceinline__ void mb_expect(unsigned long long* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_mb_arrive(unsigned long long* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su(b)) : "memory");
}
__device__ __forceinline__ void cp16_tma(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(su(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const TmaDesc* m, int k, int r, unsigned long long* b) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::
            "r"(su(dst)),
        "l"(m), "r"(k), "r"(r), "r"(su(b))
        : "memory");
}
#endif

__global__ void __launch_bounds__(512, 1)
gemm_128x128_tma_kernel(const STRATA_GRID_CONST TmaArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int BT = 128, BR = 128, WR = 4, WTOK = 32, WROW = 32, MT = 2, MR = 4;
    constexpr int ACT_B = ST * BT * BK, W_B = ST * BR * BK;

    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char* act = raw;
    unsigned char* wt = raw + ACT_B;
    float* asc = reinterpret_cast<float*>(wt + W_B);
    __half* wsc = reinterpret_cast<__half*>(asc + ST * 4 * BT);
    unsigned long long* full = reinterpret_cast<unsigned long long*>(wsc + ST * 4 * BR);
    unsigned long long* full_sc = full + ST;

    if (threadIdx.x == 0) {
        for (int s = 0; s < ST; ++s) {
            mb_init(full + s, 1);
            mb_init(full_sc + s, 64);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    constexpr int G = 8;
    const int gsz = G * p.tok_tiles;
    const int grp = static_cast<int>(blockIdx.x) / gsz;
    const int rem = static_cast<int>(blockIdx.x) - grp * gsz;
    const int rg = (grp + 1) * G <= p.total_tiles ? G : (p.total_tiles - grp * G);
    const int rt = grp * G + rem % rg;
    const int tt = rem / rg;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i)
        if (rt >= p.seg[i].tile0) si = i;
    const TmaSeg& seg = p.seg[si];
    const int row0 = (rt - seg.tile0) * BR;
    const int tok0 = tt * BT;
    const int full_kt = p.k_blocks >> 2;

    const auto issue_stage = [&](int kt) {
        const int st = kt & 1;
        if (threadIdx.x == 0) {
            mb_expect(full + st, (BT + BR) * BK);
            tma2d(act + st * BT * BK, &p.tm[0], kt * BK, tok0, full + st);
            tma2d(wt + st * BR * BK, &p.tm[1 + si], kt * BK, row0, full + st);
        }
        if (threadIdx.x < 64) {
            const int tid = static_cast<int>(threadIdx.x);
            const int kb = kt * 4;
            float* ad = asc + st * 4 * BT;
            __half* wd = wsc + st * 4 * BR;
            const int ks_a0 = tid >> 5, off_a = (tid & 31) * 4;
            const int ks_w = tid >> 4, off_w = (tid & 15) * 8;
            if (kb + ks_a0 < p.k_blocks)
                cp16_tma(ad + ks_a0 * BT + off_a, p.a_scale + static_cast<int64_t>(kb + ks_a0) * p.a_sc_ld + tok0 + off_a);
            if (kb + ks_a0 + 2 < p.k_blocks)
                cp16_tma(ad + (ks_a0 + 2) * BT + off_a,
                         p.a_scale + static_cast<int64_t>(kb + ks_a0 + 2) * p.a_sc_ld + tok0 + off_a);
            if (kb + ks_w < p.k_blocks)
                cp16_tma(wd + ks_w * BR + off_w, seg.w_scale + static_cast<int64_t>(kb + ks_w) * seg.w_sc_ld + row0 + off_w);
            cp_mb_arrive(full_sc + st);
        }
    };

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const int wtk = warp / WR, wrw = warp % WR;
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((am >> 1) << 3);
    const int b_col = (am & 1) * 16;
    const int g = lane >> 2, c2 = 2 * (lane & 3);
    const int t_off = wtk * WTOK + g, r_off = wrw * WROW + c2;

    float acc[MT][MR][4] = {};
    if (p.k_tiles > 0) issue_stage(0);

    const auto run_kt = [&](int kt, auto nks_tag) {
        constexpr int NKS = decltype(nks_tag)::value;
        if (kt + 1 < p.k_tiles) issue_stage(kt + 1);
        const int st = kt & 1;
        const unsigned ph = static_cast<unsigned>((kt >> 1) & 1);
        mb_wait(full + st, ph);
        mb_wait(full_sc + st, ph);
        const unsigned char* as = act + st * BT * BK;
        const unsigned char* ws = wt + st * BR * BK;
        const float* a_sc = asc + st * 4 * BT;
        const __half* w_sc = wsc + st * 4 * BR;
        unsigned af[2][MT][4], bf[2][MR][2];
        auto ld = [&](int ks, unsigned (&a)[MT][4], unsigned (&b)[MR][2]) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], su(as + sw(wtk * WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int m2 = 0; m2 < MR; m2 += 2)
                ldsm4(b[m2][0], b[m2][1], b[m2 + 1][0], b[m2 + 1][1],
                      su(ws + sw(wrw * WROW + m2 * 8 + b_row, ks * 32 + b_col)));
        };
        ld(0, af[0], bf[0]);
#pragma unroll
        for (int ks = 0; ks < NKS; ++ks) {
            const int sl = ks & 1;
            if constexpr (NKS > 1) {
                if (ks + 1 < NKS) ld(ks + 1, af[sl ^ 1], bf[sl ^ 1]);
            }
            float2 db[MR];
            const __half* wr = w_sc + ks * BR + r_off;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) db[mr] = __half22float2(*reinterpret_cast<const __half2*>(wr + mr * 8));
            const float* ar = a_sc + ks * BT + t_off;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const float da0 = ar[mt * 16], da1 = ar[mt * 16 + 8];
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    int c0, c1, c2i, c3;
                    mma_s8(c0, c1, c2i, c3, af[sl][mt][0], af[sl][mt][1], af[sl][mt][2], af[sl][mt][3],
                           bf[sl][mr][0], bf[sl][mr][1]);
                    acc[mt][mr][0] = fmaf(static_cast<float>(c0), da0 * db[mr].x, acc[mt][mr][0]);
                    acc[mt][mr][1] = fmaf(static_cast<float>(c1), da0 * db[mr].y, acc[mt][mr][1]);
                    acc[mt][mr][2] = fmaf(static_cast<float>(c2i), da1 * db[mr].x, acc[mt][mr][2]);
                    acc[mt][mr][3] = fmaf(static_cast<float>(c3), da1 * db[mr].y, acc[mt][mr][3]);
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
    };

    for (int kt = 0; kt < full_kt; ++kt) run_kt(kt, std::integral_constant<int, 4>{});
    if (full_kt < p.k_tiles) {
        const int rem_blocks = p.k_blocks - full_kt * 4;
        if (rem_blocks == 1) run_kt(full_kt, std::integral_constant<int, 1>{});
        else if (rem_blocks == 2) run_kt(full_kt, std::integral_constant<int, 2>{});
        else run_kt(full_kt, std::integral_constant<int, 3>{});
    }

    const float sc = seg.out_scale;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + t_off + mt * 16 + h * 8;
            if (tk >= p.ntok) continue;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int r = row0 + r_off + mr * 8;
                if (r < seg.rows) {
                    const float v0 = (sc == 1.0f) ? acc[mt][mr][2 * h] : acc[mt][mr][2 * h] * sc;
                    const float v1 = (sc == 1.0f) ? acc[mt][mr][2 * h + 1] : acc[mt][mr][2 * h + 1] * sc;
                    store_pair(seg.dst, tk, seg.ld, r, seg.rows, v0, v1, p.epi);
                }
            }
        }
    }
#endif
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                              const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                              CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

EncodeFn tma_encode_fn() noexcept {
    static const EncodeFn f = []() -> EncodeFn {
        void* fp = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
        cudaDriverEntryPointQueryResult st{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &st) !=
                cudaSuccess ||
            !fp) {
            (void) cudaGetLastError();
            return nullptr;
        }
#else
        if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fp, cudaEnableDefault) != cudaSuccess || !fp) {
            (void) cudaGetLastError();
            return nullptr;
        }
#endif
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}

bool make_tmap(TmaDesc* out, const void* base, int64_t rows, int64_t cols, int box_rows) noexcept {
    const EncodeFn f = tma_encode_fn();
    if (!f || ((reinterpret_cast<uintptr_t>(base) & 15u) != 0u) || (cols & 15) != 0) return false;
    CUtensorMap m{};
    const cuuint64_t dim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
    const cuuint64_t str[1] = {static_cast<cuuint64_t>(cols)};
    const cuuint32_t box[2] = {static_cast<cuuint32_t>(BK), static_cast<cuuint32_t>(box_rows)};
    const cuuint32_t es[2] = {1u, 1u};
    const CUresult rc =
        f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, str, box, es,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rc != CUDA_SUCCESS) return false;
    std::memcpy(out, &m, sizeof(m));
    return true;
}
#endif  // STRATA_PREFILL_Q8_HAVE_TMA_HDR

// ---- Quantization & Q8_0 <-> q8_planes helper kernels ----

__device__ __forceinline__ int8_t quant_clamp(float v, float id) {
    if (isnan(v)) return 0;
    const float qf = fminf(fmaxf(rintf(v * id), -127.0f), 127.0f);
    return static_cast<int8_t>(__float2int_rn(qf));
}

__global__ void quantize_q8_planes_vec4_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                               int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = ((static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const float4 v = *reinterpret_cast<const float4*>(x + r * ld + (k << 5) + idx);
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const char4 q{quant_clamp(v.x, id), quant_clamp(v.y, id), quant_clamp(v.z, id), quant_clamp(v.w, id)};
    *reinterpret_cast<char4*>(codes + r * cols + (k << 5) + idx) = q;
    if ((lane & 7) == 0) scales[k * sc_ld + r] = d;
}

__global__ void quantize_q8_planes_scalar_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                                 int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const float v = x[r * ld + (k << 5) + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[r * cols + (k << 5) + lane] = quant_clamp(v, id);
    if (lane == 0) scales[k * sc_ld + r] = d;
}

__global__ void quantize_q8_planes_h4_kernel(const uint16_t* __restrict__ x, bool bf16, int64_t rows, int64_t cols,
                                             int64_t ld, int64_t sc_ld, int8_t* __restrict__ codes,
                                             float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = ((static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const uint2 u = *reinterpret_cast<const uint2*>(x + r * ld + (k << 5) + idx);
    const auto wide = [bf16](uint32_t h) {
        return bf16 ? __uint_as_float(h << 16) : __half2float(__ushort_as_half(static_cast<unsigned short>(h)));
    };
    const float v0 = wide(u.x & 0xffffu), v1 = wide(u.x >> 16), v2 = wide(u.y & 0xffffu), v3 = wide(u.y >> 16);
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const char4 q{quant_clamp(v0, id), quant_clamp(v1, id), quant_clamp(v2, id), quant_clamp(v3, id)};
    *reinterpret_cast<char4*>(codes + r * cols + (k << 5) + idx) = q;
    if ((lane & 7) == 0) scales[k * sc_ld + r] = d;
}

__global__ void quantize_q8_planes_h_kernel(const uint16_t* __restrict__ x, bool bf16, int64_t rows, int64_t cols,
                                            int64_t ld, int64_t sc_ld, int8_t* __restrict__ codes,
                                            float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const uint16_t u = x[r * ld + (k << 5) + lane];
    const float v = bf16 ? __uint_as_float(static_cast<uint32_t>(u) << 16) : __half2float(__ushort_as_half(u));
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[r * cols + (k << 5) + lane] = quant_clamp(v, id);
    if (lane == 0) scales[k * sc_ld + r] = d;
}

template <typename T>
__global__ void zero_scale_tail_kernel(int64_t rows, int64_t nb, int64_t sc_ld, T* __restrict__ scales_t) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pad = sc_ld - rows;
    if (i >= nb * pad) return;
    scales_t[(i / pad) * sc_ld + rows + i % pad] = static_cast<T>(0);
}

__global__ void from_q8_0_kernel(const uint8_t* __restrict__ blocks, int64_t row0, int64_t rows, int64_t nb,
                                 int64_t sc_ld, int8_t* __restrict__ codes, uint16_t* __restrict__ scales_t) {
    const int64_t b = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const uint8_t* bp = blocks + ((row0 + r) * nb + k) * 34;
    codes[(r * nb + k) * 32 + lane] = static_cast<int8_t>(bp[2 + lane]);
    if (lane == 0) scales_t[k * sc_ld + r] = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
}

__global__ void transpose_scales_kernel(const uint16_t* __restrict__ src, int64_t rows, int64_t nb, int64_t dst_ld,
                                        uint16_t* __restrict__ dst) {
    const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t kb = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (col >= dst_ld || kb >= nb) return;
    dst[kb * dst_ld + col] = col < rows ? src[col * nb + kb] : static_cast<uint16_t>(0);
}

// One warp per 32-value Q8_0 block: coalesced writes into [int8 codes [rows][K] | uint16 scales [rows][K/32]].
__global__ void repack_q8_0_to_planes_kernel(const uint8_t* __restrict__ src, int64_t rows, int64_t nb,
                                             uint8_t* __restrict__ dst) {
    const int64_t b = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const uint8_t* bp = src + b * 34;
    dst[(r * nb + k) * 32 + lane] = bp[2 + lane];
    if (lane == 0) {
        uint8_t* sc = dst + rows * nb * 32 + (r * nb + k) * 2;
        sc[0] = bp[0];
        sc[1] = bp[1];
    }
}

__global__ void unpack_planes_to_q8_0_kernel(const uint8_t* __restrict__ src, int64_t rows, int64_t nb,
                                             uint8_t* __restrict__ dst) {
    const int64_t b = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    uint8_t* bp = dst + b * 34;
    bp[2 + lane] = src[(r * nb + k) * 32 + lane];
    if (lane == 0) {
        const uint8_t* sc = src + rows * nb * 32 + (r * nb + k) * 2;
        bp[0] = sc[0];
        bp[1] = sc[1];
    }
}

template <typename Fn>
bool opt_in_smem_once(int dev, std::atomic<bool> (&done)[64], Fn kernel, int bytes) noexcept {
    if (done[dev].load(std::memory_order_acquire)) return true;
    // Always opt in above 32 KiB: Blackwell (sm_120) reserves 1 KiB SMEM/CTA plus static __shared__,
    // so 48,768 B dynamic SMEM (<= 48 KiB) still fails cudaErrorInvalidValue without opt-in!
    if (bytes > 32 * 1024) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaGetLastError();
    done[dev].store(true, std::memory_order_release);
    return true;
}

bool pick_use_128(int64_t ntok, int tiles_128, int sm_count, int max_smem_optin, int need_smem_128) noexcept {
    if (max_smem_optin < need_smem_128) return false;
    const TileHint hint = tile_hint();
    if (hint == TileHint::Tile64) return false;
    if (hint == TileHint::Tile128) return true;
    const int tok_128 = static_cast<int>((ntok + 127) / 128);
    // 128x128 runs 1 CTA/SM (512 threads, 2x activation reuse); engage when grid fills >= 4 waves on this GPU.
    return (ntok >= 256 && tiles_128 >= 16 && tok_128 * tiles_128 >= 4 * sm_count);
}

}  // namespace

bool q8_tc_device_supported() noexcept {
    int dev = 0;
    DevCaps caps{};
    return get_dev_caps(dev, caps);
}

void quantize_f32(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if ((cols & 31) != 0) throw std::invalid_argument("prefill_q8 quantize_f32: cols must be multiple of 32");
    const int64_t nb = cols >> 5;
    const int64_t nblocks = rows * nb;
    const int64_t sc_ld = act_scale_ld(rows);
    float* sc = act_scales(act, rows, cols);
    if (((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) && ((ld & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(act) & 3u) == 0u)) {
        const unsigned grid = static_cast<unsigned>(((nblocks + 3) / 4 + 7) / 8);
        quantize_q8_planes_vec4_kernel<<<grid, 256, 0, cs(stream)>>>(
            x, rows, cols, ld, sc_ld, static_cast<int8_t*>(act), sc);
    } else {
        const unsigned grid = static_cast<unsigned>((nblocks + 7) / 8);
        quantize_q8_planes_scalar_kernel<<<grid, 256, 0, cs(stream)>>>(
            x, rows, cols, ld, sc_ld, static_cast<int8_t*>(act), sc);
    }
    if (sc_ld > rows) {
        const int64_t n = nb * (sc_ld - rows);
        zero_scale_tail_kernel<float><<<static_cast<unsigned>((n + 255) / 256), 256, 0, cs(stream)>>>(
            rows, nb, sc_ld, sc);
    }
    ck("quantize_f32");
}

void quantize_h16(const uint16_t* x, bool bf16, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if ((cols & 31) != 0) throw std::invalid_argument("prefill_q8 quantize_h16: cols must be multiple of 32");
    const int64_t nb = cols >> 5;
    const int64_t nblocks = rows * nb;
    const int64_t sc_ld = act_scale_ld(rows);
    float* sc = act_scales(act, rows, cols);
    if (((reinterpret_cast<uintptr_t>(x) & 7u) == 0u) && ((ld & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(act) & 3u) == 0u)) {
        const unsigned grid = static_cast<unsigned>(((nblocks + 3) / 4 + 7) / 8);
        quantize_q8_planes_h4_kernel<<<grid, 256, 0, cs(stream)>>>(
            x, bf16, rows, cols, ld, sc_ld, static_cast<int8_t*>(act), sc);
    } else {
        const unsigned grid = static_cast<unsigned>((nblocks + 7) / 8);
        quantize_q8_planes_h_kernel<<<grid, 256, 0, cs(stream)>>>(
            x, bf16, rows, cols, ld, sc_ld, static_cast<int8_t*>(act), sc);
    }
    if (sc_ld > rows) {
        const int64_t n = nb * (sc_ld - rows);
        zero_scale_tail_kernel<float><<<static_cast<unsigned>((n + 255) / 256), 256, 0, cs(stream)>>>(
            rows, nb, sc_ld, sc);
    }
    ck("quantize_h16");
}

void from_q8_0(const void* blocks, int64_t row0, int64_t rows, int64_t cols,
               int8_t* codes, uint16_t* scales_t, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if ((cols & 31) != 0) throw std::invalid_argument("prefill_q8 from_q8_0: cols must be multiple of 32");
    const int64_t nb = cols >> 5;
    const int64_t sc_ld = scale_plane_ld(rows);
    const int64_t nblocks = rows * nb;
    from_q8_0_kernel<<<static_cast<unsigned>((nblocks + 7) / 8), 256, 0, cs(stream)>>>(
        static_cast<const uint8_t*>(blocks), row0, rows, nb, sc_ld, codes, scales_t);
    if (sc_ld > rows) {
        const int64_t n = nb * (sc_ld - rows);
        zero_scale_tail_kernel<uint16_t><<<static_cast<unsigned>((n + 255) / 256), 256, 0, cs(stream)>>>(
            rows, nb, sc_ld, scales_t);
    }
    ck("from_q8_0");
}

void transpose_scales(const uint16_t* row_major, int64_t rows, int64_t cols, uint16_t* col_major, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if ((cols & 31) != 0) throw std::invalid_argument("prefill_q8 transpose_scales: cols must be multiple of 32");
    const int64_t nb = cols >> 5;
    const int64_t dst_ld = scale_plane_ld(rows);
    const dim3 blk(32, 8);
    const dim3 grd(static_cast<unsigned>((dst_ld + 31) / 32), static_cast<unsigned>((nb + 7) / 8));
    transpose_scales_kernel<<<grd, blk, 0, cs(stream)>>>(row_major, rows, nb, dst_ld, col_major);
    ck("transpose_scales");
}

void repack_q8_0_to_planes(const void* blocks, int64_t rows, int64_t cols, void* planes, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if ((cols & 31) != 0) throw std::invalid_argument("prefill_q8 repack_q8_0_to_planes: cols must be multiple of 32");
    const int64_t nb = cols >> 5;
    const int64_t nblocks = rows * nb;
    repack_q8_0_to_planes_kernel<<<static_cast<unsigned>((nblocks + 7) / 8), 256, 0, cs(stream)>>>(
        static_cast<const uint8_t*>(blocks), rows, nb, static_cast<uint8_t*>(planes));
    ck("repack_q8_0_to_planes");
}

bool repack_q8_0_to_planes_inplace(void* buf, int64_t rows, int64_t cols,
                                   void* temp_buf, size_t temp_bytes, void* stream) {
    if (!buf || !temp_buf || rows <= 0 || cols <= 0 || (cols & 31) != 0) return false;
    const size_t bytes = q8_planes_bytes(rows, cols);
    if (temp_bytes < bytes) return false;
    repack_q8_0_to_planes(buf, rows, cols, temp_buf, stream);
    const cudaError_t e = cudaMemcpyAsync(buf, temp_buf, bytes, cudaMemcpyDeviceToDevice, cs(stream));
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

void unpack_planes_to_q8_0(const void* planes, int64_t rows, int64_t cols, void* blocks, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if ((cols & 31) != 0) throw std::invalid_argument("prefill_q8 unpack_planes_to_q8_0: cols must be multiple of 32");
    const int64_t nb = cols >> 5;
    const int64_t nblocks = rows * nb;
    unpack_planes_to_q8_0_kernel<<<static_cast<unsigned>((nblocks + 7) / 8), 256, 0, cs(stream)>>>(
        static_cast<const uint8_t*>(planes), rows, nb, static_cast<uint8_t*>(blocks));
    ck("unpack_planes_to_q8_0");
}

bool gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows,
                    Epilogue epi, void* stream) {
    if (rows <= 0 || nseg < 1) return true;
    if (!seg || !act || nseg > kMaxSegments || w_cols <= 0 || (w_cols & 31) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(act) & 15u) != 0u) return false;
    int dev = 0;
    DevCaps caps{};
    if (!get_dev_caps(dev, caps)) return false;

    int tiles_128 = 0;
    bool all_tma_ok = (caps.major >= 9 && (w_cols & 63) == 0);
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (!s.w || !s.w_scales_t || !s.dst || s.rows <= 0 || s.ld_dst < s.rows) return false;
        if ((reinterpret_cast<uintptr_t>(s.w) & 15u) != 0u) return false;
        if ((reinterpret_cast<uintptr_t>(s.w_scales_t) & 15u) != 0u) return false;
        tiles_128 += static_cast<int>((s.rows + 127) / 128);
    }

    const bool use_128 = pick_use_128(rows, tiles_128, caps.sm_count, caps.max_smem_optin, cp_smem_bytes<128, 128, 0>());

#if defined(STRATA_PREFILL_Q8_HAVE_TMA_HDR)
    if (use_128 && all_tma_ok && caps.max_smem_optin >= tma_smem_bytes<128, 128>()) {
        static std::atomic<bool> tma_done[64];
        TmaArgs tp{};
        bool tma_ok = make_tmap(&tp.tm[0], act, rows, w_cols, 128);
        int tiles = 0;
        for (int i = 0; tma_ok && i < nseg; ++i) {
            const Segment& s = seg[i];
            tma_ok = make_tmap(&tp.tm[1 + i], s.w, s.rows, w_cols, 128);
            tp.seg[i] = {reinterpret_cast<const __half*>(s.w_scales_t), s.dst, s.ld_dst, s.out_scale,
                         static_cast<int>(s.rows), static_cast<int>(scale_plane_ld(s.rows)), tiles};
            tiles += static_cast<int>((s.rows + 127) / 128);
        }
        if (tma_ok && opt_in_smem_once(dev, tma_done, gemm_128x128_tma_kernel, tma_smem_bytes<128, 128>())) {
            tp.a_scale = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act) + scale_off(rows, w_cols));
            tp.nseg = nseg;
            tp.ntok = static_cast<int>(rows);
            tp.tok_tiles = static_cast<int>((rows + 127) / 128);
            tp.total_tiles = tiles;
            tp.k_tiles = static_cast<int>((w_cols + BK - 1) / BK);
            tp.k_blocks = static_cast<int>(w_cols >> 5);
            tp.a_sc_ld = static_cast<int>(act_scale_ld(rows));
            tp.epi = static_cast<int>(epi);
            const unsigned grid = static_cast<unsigned>(tp.tok_tiles * tp.total_tiles);
            gemm_128x128_tma_kernel<<<grid, 512, tma_smem_bytes<128, 128>(), cs(stream)>>>(tp);
            ck("gemm_128x128_tma");
            return true;
        }
    }
#endif

    const int bt = use_128 ? 128 : 64;
    const int br = use_128 ? 128 : 64;
    CpArgs p{};
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        p.seg[i] = {s.w, s.w_scales_t, nullptr, s.dst, s.ld_dst, s.out_scale,
                    static_cast<int>(s.rows), static_cast<int>(scale_plane_ld(s.rows)), tiles, 0};
        tiles += static_cast<int>((s.rows + br - 1) / br);
    }
    p.act_codes = static_cast<const int8_t*>(act);
    p.a_scale = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act) + scale_off(rows, w_cols));
    p.nseg = nseg;
    p.ntok = static_cast<int>(rows);
    p.k_cols = static_cast<int>(w_cols);
    p.tok_tiles = static_cast<int>((rows + bt - 1) / bt);
    p.total_tiles = tiles;
    p.k_tiles = static_cast<int>((w_cols + BK - 1) / BK);
    p.k_blocks = static_cast<int>(w_cols >> 5);
    p.a_sc_ld = static_cast<int>(act_scale_ld(rows));
    p.epi = static_cast<int>(epi);
    const unsigned grid = static_cast<unsigned>(p.tok_tiles * p.total_tiles);

    if (use_128) {
        static std::atomic<bool> done128[64];
        if (!opt_in_smem_once(dev, done128, gemm_cpasync_kernel<128, 128, 0>, cp_smem_bytes<128, 128, 0>()))
            return false;
        gemm_cpasync_kernel<128, 128, 0><<<grid, 512, cp_smem_bytes<128, 128, 0>(), cs(stream)>>>(p);
    } else {
        static std::atomic<bool> done64[64];
        if (!opt_in_smem_once(dev, done64, gemm_cpasync_kernel<64, 64, 0>, cp_smem_bytes<64, 64, 0>()))
            return false;
        gemm_cpasync_kernel<64, 64, 0><<<grid, 128, cp_smem_bytes<64, 64, 0>(), cs(stream)>>>(p);
    }
    ck("gemm_segmented");
    return true;
}

bool gemm(const int8_t* w, const uint16_t* w_scales_t, int64_t w_rows, int64_t w_cols,
          const void* act, int64_t rows, float* dst, int64_t ld_dst,
          Epilogue epi, void* stream, float out_scale) {
    const Segment s{w, w_rows, w_scales_t, dst, ld_dst, out_scale};
    return gemm_segmented(&s, 1, w_cols, act, rows, epi, stream);
}

bool gemm_q8_0_segmented(const Q80Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows,
                         Epilogue epi, void* stream) {
    if (rows <= 0 || nseg < 1) return true;
    if (!seg || !act || nseg > kMaxSegments || w_cols <= 0 || (w_cols & 31) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(act) & 15u) != 0u) return false;
    int dev = 0;
    DevCaps caps{};
    if (!get_dev_caps(dev, caps)) return false;

    const int k_blocks = static_cast<int>(w_cols >> 5);
    int tiles_128 = 0;
    bool all_aligned16 = ((k_blocks & 7) == 0);
    for (int i = 0; i < nseg; ++i) {
        const Q80Segment& s = seg[i];
        if (!s.blocks || !s.dst || s.rows <= 0 || s.ld_dst < s.rows) return false;
        if ((reinterpret_cast<uintptr_t>(s.blocks) & 15u) != 0u) all_aligned16 = false;
        tiles_128 += static_cast<int>((s.rows + 127) / 128);
    }

    const bool use_128 = all_aligned16 &&
                         pick_use_128(rows, tiles_128, caps.sm_count, caps.max_smem_optin, cp_smem_bytes<128, 128, 1>());
    const int bt = use_128 ? 128 : 64;
    const int br = use_128 ? 128 : 64;

    CpArgs p{};
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Q80Segment& s = seg[i];
        const uintptr_t addr = reinterpret_cast<uintptr_t>(s.blocks);
        const int al = all_aligned16 ? 2 : ((((addr & 7u) == 0u) && ((k_blocks & 3) == 0)) ? 1 : 0);
        p.seg[i] = {nullptr, nullptr, static_cast<const uint8_t*>(s.blocks), s.dst, s.ld_dst, s.out_scale,
                    static_cast<int>(s.rows), 0, tiles, al};
        tiles += static_cast<int>((s.rows + br - 1) / br);
    }
    p.act_codes = static_cast<const int8_t*>(act);
    p.a_scale = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act) + scale_off(rows, w_cols));
    p.nseg = nseg;
    p.ntok = static_cast<int>(rows);
    p.k_cols = static_cast<int>(w_cols);
    p.tok_tiles = static_cast<int>((rows + bt - 1) / bt);
    p.total_tiles = tiles;
    p.k_tiles = static_cast<int>((w_cols + BK - 1) / BK);
    p.k_blocks = k_blocks;
    p.a_sc_ld = static_cast<int>(act_scale_ld(rows));
    p.epi = static_cast<int>(epi);
    const unsigned grid = static_cast<unsigned>(p.tok_tiles * p.total_tiles);

    if (all_aligned16) {
        if (use_128) {
            static std::atomic<bool> done128[64];
            if (!opt_in_smem_once(dev, done128, gemm_cpasync_kernel<128, 128, 1>, cp_smem_bytes<128, 128, 1>()))
                return false;
            gemm_cpasync_kernel<128, 128, 1><<<grid, 512, cp_smem_bytes<128, 128, 1>(), cs(stream)>>>(p);
        } else {
            static std::atomic<bool> done64[64];
            if (!opt_in_smem_once(dev, done64, gemm_cpasync_kernel<64, 64, 1>, cp_smem_bytes<64, 64, 1>()))
                return false;
            gemm_cpasync_kernel<64, 64, 1><<<grid, 128, cp_smem_bytes<64, 64, 1>(), cs(stream)>>>(p);
        }
    } else {
        static std::atomic<bool> done64e[64];
        if (!opt_in_smem_once(dev, done64e, gemm_cpasync_kernel<64, 64, 2>, cp_smem_bytes<64, 64, 2>()))
            return false;
        gemm_cpasync_kernel<64, 64, 2><<<grid, 128, cp_smem_bytes<64, 64, 2>(), cs(stream)>>>(p);
    }
    ck("gemm_q8_0_segmented");
    return true;
}

bool gemm_q8_0(const void* blocks, int64_t w_rows, int64_t w_cols, const void* act, int64_t rows,
               float* dst, int64_t ld_dst, Epilogue epi, void* stream, float out_scale) {
    const Q80Segment s{blocks, w_rows, dst, ld_dst, out_scale};
    return gemm_q8_0_segmented(&s, 1, w_cols, act, rows, epi, stream);
}

// ============================================================================
// Q8_0 Planes Decode Reader (multi-matrix fused MMVQ: 1..3 DP4A, 4..16 INT8 TC)
// Ported from Basalt #2015 `native_q8p_chain_*` for 0-regression decode on repacked tensors.
// ============================================================================

namespace {

struct Q81Block {
    __half2 ds;
    int8_t qs[32];
};

struct Q8PMats {
    const int8_t* codes[kMaxDecodeMats];
    const __half* scales[kMaxDecodeMats];
    float* y[kMaxDecodeMats];
    int n_out[kMaxDecodeMats];
    float out_scale[kMaxDecodeMats];
    int end[kMaxDecodeMats];   // cumulative CTA counts
    int n;
};

struct Q8PPick {
    int k;
    int bx;
};

__device__ __forceinline__ Q8PPick pick_q8p_mat(const Q8PMats& m, int bid) {
    int k = 0;
    while (k + 1 < m.n && bid >= m.end[k]) ++k;
    const int base = (k == 0) ? 0 : m.end[k - 1];
    return {k, bid - base};
}

__device__ __forceinline__ float float4_at(float4 v, int i) {
    return (i == 0) ? v.x : (i == 1) ? v.y : (i == 2) ? v.z : v.w;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void qc_mma_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ void qc_cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))),
                 "l"(src)
                 : "memory");
}
__device__ __forceinline__ void qc_cp8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))),
                 "l"(src)
                 : "memory");
}
__device__ __forceinline__ void qc_ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p))));
}
__device__ __forceinline__ void qc_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void qc_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
#endif

constexpr int kQcStride = 144;
template <int CT, int CG> constexpr int kQcStages = 8;
template <int CT, int CG, int RW> constexpr int kQcStageBytes = (8 * CT * CG + 16 * RW) * kQcStride + 16 * RW * 8;
template <int CT, int CG, int RW>
constexpr int kQcSmemBytes = kQcStages<CT, CG> * kQcStageBytes<CT, CG, RW> + 4 * (8 * CT * CG + 16 * RW) * 4;

// ncols = 1..3: 1 warp per output row, 4 lanes per 32-value block (int2 coalesced loads + DP4A),
// exact 4-chain accumulation order (c0 + c1) + (c2 + c3).
template <int NC>
__global__ void __launch_bounds__(128)
q8p_multi_gemv_kernel(Q8PMats m, const Q81Block* x, int n_in) {
    const Q8PPick pk = pick_q8p_mat(m, static_cast<int>(blockIdx.x));
    const int k = pk.k;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int gi = lane >> 2;
    const int q = lane & 3;
    const int n_out = m.n_out[k];
    const int row = pk.bx * 4 + static_cast<int>(threadIdx.x >> 5);
    const int nb = n_in >> 5;
    const bool valid = row < n_out;
    const int r = valid ? row : (n_out - 1);
    const int2* wc = reinterpret_cast<const int2*>(m.codes[k] + static_cast<size_t>(r) * n_in) + q;
    const __half* ws = m.scales[k] + static_cast<size_t>(r) * nb;
    const float osc = m.out_scale[k];

    strata::kernels::pdl_trigger();
    strata::kernels::pdl_wait();

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

#pragma unroll 2
    for (int kb0 = 0; kb0 < nb; kb0 += 8) {
        const int kbx = kb0 + gi;
        const int2 wq = __ldg(wc + 4 * kbx);
        const float dw = __half2float(__ldg(ws + kbx));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81Block* xb = x + static_cast<size_t>(c) * nb + kbx;
            const int* u = reinterpret_cast<const int*>(xb->qs) + 2 * q;
            int v = STRATA_DP4A(wq.x, u[0], STRATA_DP4A(wq.y, u[1], 0));
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            const float sc = __fmul_rn(dw, __low2float(xb->ds));
            const int v_hi = __shfl_down_sync(0xffffffffu, v, 16);
            const float sc_hi = __shfl_down_sync(0xffffffffu, sc, 16);
            acc[c] = fmaf(sc_hi, static_cast<float>(v_hi), fmaf(sc, static_cast<float>(v), acc[c]));
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float a1 = __shfl_down_sync(0xffffffffu, acc[c], 4);
        const float s01 = __fadd_rn(acc[c], a1);
        const float s23 = __shfl_down_sync(0xffffffffu, s01, 8);
        if (valid && lane == 0) {
            const float val = __fadd_rn(s01, s23);
            m.y[k][static_cast<size_t>(c) * n_out + row] = (osc == 1.0f) ? val : __fmul_rn(val, osc);
        }
    }
}

// ncols = 4..8 (CT=1) or 9..16 (CT=2): SM80+ INT8 Tensor Core m16n8k32 with 8-stage cp.async pipeline,
// exact 4-chain accumulation order bit-for-bit identical to q8p_multi_gemv_kernel.
template <int CT, int CG, int RW, int MT>
__global__ void __launch_bounds__(32 * CG * RW / MT)
q8p_multi_tc_kernel(Q8PMats m, const Q81Block* x, int n_in, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NS = kQcStages<CT, CG>;
    constexpr int ROWS = 16 * RW;
    constexpr int COLS = 8 * CT * CG;
    constexpr int SB = kQcStageBytes<CT, CG, RW>;
    constexpr int NT = 32 * CG * RW / MT;

    extern __shared__ __align__(128) uint8_t qc_smem[];
    const Q8PPick pk = pick_q8p_mat(m, static_cast<int>(blockIdx.y));
    const int k = pk.k;
    const int n_out = m.n_out[k];
    const float osc = m.out_scale[k];

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb = n_in >> 5, steps = nb >> 2;
    const int c0 = static_cast<int>(blockIdx.x) * COLS;
    const int nc = min(COLS, ncols - c0);
    const int row0 = pk.bx * ROWS;
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(x + static_cast<size_t>(c0) * nb);

    __shared__ const int8_t* s_wrow[ROWS];
    for (int i = tid; i < ROWS; i += NT) {
        s_wrow[i] = m.codes[k] + static_cast<size_t>(min(row0 + i, n_out - 1)) * n_in;
    }
    __syncthreads();

    constexpr int AP = (9 * COLS + NT - 1) / NT;
    constexpr int WPC = (8 * ROWS + NT - 1) / NT;
    int aoff[AP], adst[AP];
#pragma unroll
    for (int j = 0; j < AP; ++j) {
        const int i = tid + j * NT;
        const int c = i / 9;
        const int part = i - 9 * c;
        aoff[j] = (c < nc) ? (c * nb * 36 + part * 16) : -1;
        adst[j] = c * kQcStride + part * 16;
    }
    const __half* const ssrc = m.scales[k] + static_cast<size_t>(min(row0 + tid, n_out - 1)) * nb;

    const auto request = [&](int st, int slot, bool acts) {
        uint8_t* sm = qc_smem + slot * SB;
        if (acts) {
#pragma unroll
            for (int j = 0; j < AP; ++j) {
                if (aoff[j] >= 0) qc_cp16(sm + adst[j], xb + aoff[j] + 144 * st);
            }
        } else {
#pragma unroll
            for (int j = 0; j < WPC; ++j) {
                const int i = tid + j * NT;
                if ((8 * ROWS) % NT == 0 || i < 8 * ROWS) {
                    qc_cp16(sm + COLS * kQcStride + (i >> 3) * kQcStride + (i & 7) * 16,
                            s_wrow[i >> 3] + 128 * st + (i & 7) * 16);
                }
            }
            if (tid < ROWS) qc_cp8(sm + (COLS + ROWS) * kQcStride + tid * 8, ssrc + 4 * st);
        }
    };

    for (int j = 0; j < NS && j < steps; ++j) request(j, j, false);
    strata::kernels::pdl_trigger();
    strata::kernels::pdl_wait();
    for (int j = 0; j < NS; ++j) {
        if (j < steps) request(j, j, true);
        qc_commit();
    }

    const int rt = wp % (RW / MT), ch = wp / (RW / MT);
    float acc[4][MT][CT][4] = {};
    float* const dxf = reinterpret_cast<float*>(qc_smem + NS * SB);
    float* const dwf = dxf + 4 * COLS;

    for (int st = 0; st < steps; ++st) {
        const uint8_t* sm = qc_smem + (st % NS) * SB;
        qc_wait<NS - 1>();
        __syncthreads();
        const uint8_t* xs = sm;
        const uint8_t* wsm = sm + COLS * kQcStride;
        const __half* scs = reinterpret_cast<const __half*>(sm + (COLS + ROWS) * kQcStride);
        for (int i = tid; i < 4 * COLS; i += NT) {
            const int c = i >> 2, kb = i & 3;
            dxf[kb * COLS + c] = __low2float(*reinterpret_cast<const __half2*>(xs + c * kQcStride + kb * 36));
        }
        for (int i = tid; i < 4 * ROWS; i += NT) dwf[i] = __half2float(scs[i]);
        __syncthreads();

        float4 sga[MT], sgb[MT];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            sga[mi] = *reinterpret_cast<const float4*>(dwf + (16 * (MT * rt + mi) + g) * 4);
            sgb[mi] = *reinterpret_cast<const float4*>(dwf + (16 * (MT * rt + mi) + g + 8) * 4);
        }
        const uint8_t* wl = wsm + (16 * MT * rt + (lane & 7) + ((lane >> 3) & 1) * 8) * kQcStride + (lane >> 4) * 16;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            uint32_t a0[MT], a1[MT], a2[MT], a3[MT];
            float da[MT], db[MT];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                qc_ldsm4(a0[mi], a1[mi], a2[mi], a3[mi], wl + mi * 16 * kQcStride + kb * 32);
                da[mi] = float4_at(sga[mi], kb);
                db[mi] = float4_at(sgb[mi], kb);
            }
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const int cb = 8 * CT * ch + 8 * ct;
                const uint8_t* xg = xs + (cb + g) * kQcStride + kb * 36 + 4 + 4 * t;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xg);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xg + 16);
                const float2 dx = *reinterpret_cast<const float2*>(dxf + kb * COLS + cb + 2 * t);
                const float dx0 = dx.x, dx1 = dx.y;
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    int d[4];
                    qc_mma_s8(d, a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                    acc[kb][mi][ct][0] = fmaf(__fmul_rn(da[mi], dx0), static_cast<float>(d[0]), acc[kb][mi][ct][0]);
                    acc[kb][mi][ct][1] = fmaf(__fmul_rn(da[mi], dx1), static_cast<float>(d[1]), acc[kb][mi][ct][1]);
                    acc[kb][mi][ct][2] = fmaf(__fmul_rn(db[mi], dx0), static_cast<float>(d[2]), acc[kb][mi][ct][2]);
                    acc[kb][mi][ct][3] = fmaf(__fmul_rn(db[mi], dx1), static_cast<float>(d[3]), acc[kb][mi][ct][3]);
                }
            }
        }
        __syncthreads();
        if (st + NS < steps) {
            request(st + NS, st % NS, false);
            request(st + NS, st % NS, true);
        }
        qc_commit();
    }
    qc_wait<0>();

#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int row = row0 + 16 * (MT * rt + mi) + g + 8 * (q >> 1);
                const int col = 8 * CT * ch + 8 * ct + 2 * t + (q & 1);
                if (row < n_out && col < nc) {
                    const float v = __fadd_rn(__fadd_rn(acc[0][mi][ct][q], acc[1][mi][ct][q]),
                                              __fadd_rn(acc[2][mi][ct][q], acc[3][mi][ct][q]));
                    m.y[k][static_cast<size_t>(c0 + col) * n_out + row] = (osc == 1.0f) ? v : __fmul_rn(v, osc);
                }
            }
        }
    }
#else
    (void) m;
    (void) x;
    (void) n_in;
    (void) ncols;
#endif
}

std::atomic<bool> g_q8p_tc8_ready[64];
std::atomic<bool> g_q8p_tc16_ready[64];
std::atomic<bool> g_q8p_swi8_ready[64];
std::atomic<bool> g_q8p_swi16_ready[64];

constexpr int kSwiStages = 4;
template <int CT>
constexpr int kSwiStageBytes = (8 * CT + 64) * kQcStride + 64 * 8;
template <int CT>
constexpr int kSwiSmemBytes = kSwiStages * kSwiStageBytes<CT> + 4 * (8 * CT + 64) * 4;

// Fused Shared-Expert Gate+Up q8_planes INT8 Tensor Core GEMM + SwiGLU + clamp + Q8_1 quantization.
// 4 warps (128 threads): warps 0..1 compute 32 rows of gate, warps 2..3 compute 32 rows of up, sharing
// the same x_q8_1 activation tile in SMEM; epilogue writes Q8_1 blocks directly without g_/u_ HBM traffic.
template <int CT>
__global__ void __launch_bounds__(128)
q8p_swiglu_q8_1_tc_kernel(const int8_t* __restrict__ gate_codes, const __half* __restrict__ gate_scales, float gate_osc,
                          const int8_t* __restrict__ up_codes, const __half* __restrict__ up_scales, float up_osc,
                          const Q81Block* __restrict__ x, Q81Block* __restrict__ out_q8,
                          int n_in, int n_out, int ncols, float clamp_limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NS = kSwiStages;
    constexpr int COLS = 8 * CT;
    constexpr int SB = kSwiStageBytes<CT>;
    constexpr int NT = 128;

    extern __shared__ __align__(128) uint8_t sw_smem[];
    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mat_id = wp >> 1;  // 0 = gate, 1 = up
    const int rt = wp & 1;       // 0 = rows 0..15, 1 = rows 16..31
    const int nb = n_in >> 5, steps = nb >> 2;
    const int c0 = static_cast<int>(blockIdx.x) * COLS;
    const int nc = min(COLS, ncols - c0);
    const int row0 = static_cast<int>(blockIdx.y) * 32;
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(x + static_cast<size_t>(c0) * nb);

    __shared__ const int8_t* s_wrow[64];
    __shared__ const __half* s_srow[64];
    if (tid < 64) {
        const int is_up = tid >> 5;
        const int r = min(row0 + (tid & 31), n_out - 1);
        s_wrow[tid] = (is_up ? up_codes : gate_codes) + static_cast<size_t>(r) * n_in;
        s_srow[tid] = (is_up ? up_scales : gate_scales) + static_cast<size_t>(r) * nb;
    }
    __syncthreads();

    constexpr int AP = (9 * COLS + NT - 1) / NT;
    int aoff[AP], adst[AP];
#pragma unroll
    for (int j = 0; j < AP; ++j) {
        const int i = tid + j * NT;
        const int c = i / 9;
        const int part = i - 9 * c;
        aoff[j] = (c < nc) ? (c * nb * 36 + part * 16) : -1;
        adst[j] = c * kQcStride + part * 16;
    }

    const auto request = [&](int st, int slot, bool acts) {
        uint8_t* sm = sw_smem + slot * SB;
        if (acts) {
#pragma unroll
            for (int j = 0; j < AP; ++j) {
                if (aoff[j] >= 0) qc_cp16(sm + adst[j], xb + aoff[j] + 144 * st);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = tid + j * NT;  // 0..511 = 64 rows * 8 chunks of 16B
                qc_cp16(sm + COLS * kQcStride + (i >> 3) * kQcStride + (i & 7) * 16,
                        s_wrow[i >> 3] + 128 * st + (i & 7) * 16);
            }
            if (tid < 64) qc_cp8(sm + (COLS + 64) * kQcStride + tid * 8, s_srow[tid] + 4 * st);
        }
    };

    for (int j = 0; j < NS && j < steps; ++j) request(j, j, false);
    strata::kernels::pdl_trigger();
    strata::kernels::pdl_wait();
    for (int j = 0; j < NS; ++j) {
        if (j < steps) request(j, j, true);
        qc_commit();
    }

    float acc[4][CT][4] = {};
    float* const dxf = reinterpret_cast<float*>(sw_smem + NS * SB);
    float* const dwf = dxf + 4 * COLS;

    for (int st = 0; st < steps; ++st) {
        const uint8_t* sm = sw_smem + (st % NS) * SB;
        qc_wait<NS - 1>();
        __syncthreads();
        const uint8_t* xs = sm;
        const uint8_t* wsm = sm + COLS * kQcStride;
        const __half* scs = reinterpret_cast<const __half*>(sm + (COLS + 64) * kQcStride);
        for (int i = tid; i < 4 * COLS; i += NT) {
            const int c = i >> 2, kb = i & 3;
            dxf[kb * COLS + c] = __low2float(*reinterpret_cast<const __half2*>(xs + c * kQcStride + kb * 36));
        }
        for (int i = tid; i < 4 * 64; i += NT) dwf[i] = __half2float(scs[i]);
        __syncthreads();

        const int wrow_base = 32 * mat_id + 16 * rt;
        const float4 sga = *reinterpret_cast<const float4*>(dwf + (wrow_base + g) * 4);
        const float4 sgb = *reinterpret_cast<const float4*>(dwf + (wrow_base + g + 8) * 4);
        const uint8_t* wl = wsm + (wrow_base + (lane & 7) + ((lane >> 3) & 1) * 8) * kQcStride + (lane >> 4) * 16;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            uint32_t a0, a1, a2, a3;
            qc_ldsm4(a0, a1, a2, a3, wl + kb * 32);
            const float da = float4_at(sga, kb);
            const float db = float4_at(sgb, kb);
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const int cb = 8 * ct;
                const uint8_t* xg = xs + (cb + g) * kQcStride + kb * 36 + 4 + 4 * t;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xg);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xg + 16);
                const float2 dx = *reinterpret_cast<const float2*>(dxf + kb * COLS + cb + 2 * t);
                const float dx0 = dx.x, dx1 = dx.y;
                int d[4];
                qc_mma_s8(d, a0, a1, a2, a3, b0, b1);
                acc[kb][ct][0] = fmaf(__fmul_rn(da, dx0), static_cast<float>(d[0]), acc[kb][ct][0]);
                acc[kb][ct][1] = fmaf(__fmul_rn(da, dx1), static_cast<float>(d[1]), acc[kb][ct][1]);
                acc[kb][ct][2] = fmaf(__fmul_rn(db, dx0), static_cast<float>(d[2]), acc[kb][ct][2]);
                acc[kb][ct][3] = fmaf(__fmul_rn(db, dx1), static_cast<float>(d[3]), acc[kb][ct][3]);
            }
        }
        __syncthreads();
        if (st + NS < steps) {
            request(st + NS, st % NS, false);
            request(st + NS, st % NS, true);
        }
        qc_commit();
    }
    qc_wait<0>();
    __syncthreads();

    // Reuse sw_smem for epilogue SwiGLU + Q8_1 quantization (2 * COLS * 32 floats <= 4 KiB).
    float* const sg = reinterpret_cast<float*>(sw_smem);
    float* const su = sg + COLS * 32;
    float* const dst_buf = mat_id ? su : sg;
    const float osc = mat_id ? up_osc : gate_osc;
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int lrow = 16 * rt + g + 8 * (q >> 1);
            const int col = 8 * ct + 2 * t + (q & 1);
            if (col < nc) {
                const float v = __fadd_rn(__fadd_rn(acc[0][ct][q], acc[1][ct][q]),
                                          __fadd_rn(acc[2][ct][q], acc[3][ct][q]));
                dst_buf[col * 32 + lrow] = (osc == 1.0f) ? v : __fmul_rn(v, osc);
            }
        }
    }
    __syncthreads();

    const int n_blk_out = n_out >> 5;
    const int blk_idx = static_cast<int>(blockIdx.y);
    for (int col = wp; col < nc; col += 4) {
        const float gv = fminf(sg[col * 32 + lane], clamp_limit);
        const float uv = fminf(fmaxf(su[col * 32 + lane], -clamp_limit), clamp_limit);
        const float h = gv / (1.0f + expf(-gv)) * uv;
        float amax = fabsf(h);
        float sum = h;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
        const int8_t q = strata::kernels::q8_1_quant(h, d, amax);
        Q81Block* dst = out_q8 + static_cast<size_t>(c0 + col) * static_cast<size_t>(n_blk_out) + blk_idx;
        dst->qs[lane] = q;
        if (lane == 0) dst->ds = strata::kernels::q8_1_ds(d, sum);
    }
#else
    (void) gate_codes; (void) gate_scales; (void) gate_osc;
    (void) up_codes; (void) up_scales; (void) up_osc;
    (void) x; (void) out_q8; (void) n_in; (void) n_out; (void) ncols; (void) clamp_limit;
#endif
}

bool ensure_q8p_tc_smem(int dev, bool wide16) noexcept {
    if (dev < 0 || dev >= 64) return false;
    if (wide16) {
        return opt_in_smem_once(dev, g_q8p_tc16_ready, q8p_multi_tc_kernel<2, 1, 2, 1>, kQcSmemBytes<2, 1, 2>);
    }
    return opt_in_smem_once(dev, g_q8p_tc8_ready, q8p_multi_tc_kernel<1, 1, 2, 1>, kQcSmemBytes<1, 1, 2>);
}

bool ensure_q8p_swiglu_smem(int dev, bool wide16) noexcept {
    if (dev < 0 || dev >= 64) return false;
    if (wide16) {
        return opt_in_smem_once(dev, g_q8p_swi16_ready, q8p_swiglu_q8_1_tc_kernel<2>, kSwiSmemBytes<2>);
    }
    return opt_in_smem_once(dev, g_q8p_swi8_ready, q8p_swiglu_q8_1_tc_kernel<1>, kSwiSmemBytes<1>);
}

}  // namespace

void warm_mmvq() noexcept {
    int dev = 0;
    DevCaps caps{};
    if (!get_dev_caps(dev, caps)) return;
    (void) ensure_q8p_tc_smem(dev, false);
    (void) ensure_q8p_tc_smem(dev, true);
    (void) ensure_q8p_swiglu_smem(dev, false);
    (void) ensure_q8p_swiglu_smem(dev, true);
}

void mmvq_multi(const DecodeMat* mats, int n_mats, const void* x_q8_1, int n_in, int ncols, void* stream) {
    if (ncols <= 0 || n_mats <= 0) return;
    if (!mats || !x_q8_1 || n_mats > kMaxDecodeMats || n_in <= 0 || (n_in & 255) != 0) {
        throw std::invalid_argument("prefill_q8 mmvq_multi: invalid args or K not multiple of 256");
    }
    if ((reinterpret_cast<uintptr_t>(x_q8_1) & 15u) != 0u) {
        throw std::invalid_argument("prefill_q8 mmvq_multi: x_q8_1 must be 16-byte aligned");
    }

    int dev = 0;
    DevCaps caps{};
    const bool sm80 = get_dev_caps(dev, caps);
    const Q81Block* xb = static_cast<const Q81Block*>(x_q8_1);
    const int nb = n_in >> 5;

    // For ncols > 16 (or > 3 on pre-SM80), chunk seamlessly without allocating any scratch.
    const int max_chunk = sm80 ? 16 : 3;
    if (ncols > max_chunk) {
        DecodeMat sub[kMaxDecodeMats];
        for (int c0 = 0; c0 < ncols; c0 += max_chunk) {
            const int nc = std::min(max_chunk, ncols - c0);
            for (int i = 0; i < n_mats; ++i) {
                sub[i] = mats[i];
                sub[i].y = mats[i].y + static_cast<size_t>(c0) * static_cast<size_t>(mats[i].n_out);
            }
            mmvq_multi(sub, n_mats, xb + static_cast<size_t>(c0) * static_cast<size_t>(nb), n_in, nc, stream);
        }
        return;
    }

    const int rows_per_cta = (ncols <= 3) ? 4 : 32;
    Q8PMats pm{};
    pm.n = n_mats;
    int total_cta = 0;
    for (int i = 0; i < n_mats; ++i) {
        if (!mats[i].planes || !mats[i].y || mats[i].n_out <= 0) {
            throw std::invalid_argument("prefill_q8 mmvq_multi: null matrix pointer or n_out <= 0");
        }
        const int8_t* codes = static_cast<const int8_t*>(mats[i].planes);
        const __half* scales = reinterpret_cast<const __half*>(codes + static_cast<size_t>(mats[i].n_out) * n_in);
        pm.codes[i] = codes;
        pm.scales[i] = scales;
        pm.y[i] = mats[i].y;
        pm.n_out[i] = mats[i].n_out;
        pm.out_scale[i] = mats[i].scale;
        total_cta += (mats[i].n_out + rows_per_cta - 1) / rows_per_cta;
        pm.end[i] = total_cta;
    }
    for (int i = n_mats; i < kMaxDecodeMats; ++i) {
        pm.codes[i] = pm.codes[n_mats - 1];
        pm.scales[i] = pm.scales[n_mats - 1];
        pm.y[i] = pm.y[n_mats - 1];
        pm.n_out[i] = pm.n_out[n_mats - 1];
        pm.out_scale[i] = pm.out_scale[n_mats - 1];
        pm.end[i] = total_cta;
    }

    if (ncols <= 3) {
        switch (ncols) {
        case 1:
            strata::kernels::launch_pdl(q8p_multi_gemv_kernel<1>, dim3(static_cast<unsigned>(total_cta)), dim3(128), 0,
                                        cs(stream), pm, xb, n_in);
            break;
        case 2:
            strata::kernels::launch_pdl(q8p_multi_gemv_kernel<2>, dim3(static_cast<unsigned>(total_cta)), dim3(128), 0,
                                        cs(stream), pm, xb, n_in);
            break;
        default:
            strata::kernels::launch_pdl(q8p_multi_gemv_kernel<3>, dim3(static_cast<unsigned>(total_cta)), dim3(128), 0,
                                        cs(stream), pm, xb, n_in);
            break;
        }
    } else if (ncols <= 8) {
        if (!ensure_q8p_tc_smem(dev, false)) {
            // Fallback to DP4A chunks if SMEM opt-in failed
            DecodeMat sub[kMaxDecodeMats];
            for (int c0 = 0; c0 < ncols; c0 += 3) {
                const int nc = std::min(3, ncols - c0);
                for (int i = 0; i < n_mats; ++i) {
                    sub[i] = mats[i];
                    sub[i].y = mats[i].y + static_cast<size_t>(c0) * static_cast<size_t>(mats[i].n_out);
                }
                mmvq_multi(sub, n_mats, xb + static_cast<size_t>(c0) * static_cast<size_t>(nb), n_in, nc, stream);
            }
            return;
        }
        strata::kernels::launch_pdl(q8p_multi_tc_kernel<1, 1, 2, 1>, dim3(1u, static_cast<unsigned>(total_cta)),
                                    dim3(64), kQcSmemBytes<1, 1, 2>, cs(stream), pm, xb, n_in, ncols);
    } else {
        if (!ensure_q8p_tc_smem(dev, true)) {
            DecodeMat sub[kMaxDecodeMats];
            for (int c0 = 0; c0 < ncols; c0 += 8) {
                const int nc = std::min(8, ncols - c0);
                for (int i = 0; i < n_mats; ++i) {
                    sub[i] = mats[i];
                    sub[i].y = mats[i].y + static_cast<size_t>(c0) * static_cast<size_t>(mats[i].n_out);
                }
                mmvq_multi(sub, n_mats, xb + static_cast<size_t>(c0) * static_cast<size_t>(nb), n_in, nc, stream);
            }
            return;
        }
        strata::kernels::launch_pdl(q8p_multi_tc_kernel<2, 1, 2, 1>, dim3(1u, static_cast<unsigned>(total_cta)),
                                    dim3(64), kQcSmemBytes<2, 1, 2>, cs(stream), pm, xb, n_in, ncols);
    }
    ck("mmvq_multi");
}

void mmvq(const void* planes, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
          void* stream, float scale) {
    const DecodeMat m{planes, y, n_out, scale};
    mmvq_multi(&m, 1, x_q8_1, n_in, ncols, stream);
}

bool mmvq_swiglu_q8_1(const void* gate_planes, float gate_scale,
                      const void* up_planes, float up_scale,
                      const void* x_q8_1, void* out_q8_1,
                      int n_in, int n_out, int ncols, float clamp_limit, void* stream) {
    if (!gate_planes || !up_planes || !x_q8_1 || !out_q8_1) return false;
    if (ncols <= 0 || ncols > 16 || n_in <= 0 || (n_in & 255) != 0 || n_out <= 0 || (n_out & 31) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(x_q8_1) & 15u) != 0u) return false;
    int dev = 0;
    DevCaps caps{};
    if (!get_dev_caps(dev, caps)) return false;

    const int8_t* gc = static_cast<const int8_t*>(gate_planes);
    const __half* gs = reinterpret_cast<const __half*>(gc + scale_off(n_out, n_in));
    const int8_t* uc = static_cast<const int8_t*>(up_planes);
    const __half* us = reinterpret_cast<const __half*>(uc + scale_off(n_out, n_in));
    const Q81Block* xb = static_cast<const Q81Block*>(x_q8_1);
    Q81Block* ob = static_cast<Q81Block*>(out_q8_1);
    const unsigned grid_y = static_cast<unsigned>(n_out >> 5);

    if (ncols <= 8) {
        if (!ensure_q8p_swiglu_smem(dev, false)) return false;
        strata::kernels::launch_pdl(q8p_swiglu_q8_1_tc_kernel<1>, dim3(1u, grid_y), dim3(128), kSwiSmemBytes<1>,
                                    cs(stream), gc, gs, gate_scale, uc, us, up_scale, xb, ob, n_in, n_out, ncols,
                                    clamp_limit);
    } else {
        if (!ensure_q8p_swiglu_smem(dev, true)) return false;
        strata::kernels::launch_pdl(q8p_swiglu_q8_1_tc_kernel<2>, dim3(1u, grid_y), dim3(128), kSwiSmemBytes<2>,
                                    cs(stream), gc, gs, gate_scale, uc, us, up_scale, xb, ob, n_in, n_out, ncols,
                                    clamp_limit);
    }
    ck("mmvq_swiglu_q8_1");
    return true;
}

#endif  // STRATA_PREFILL_Q8_CUDA

}  // namespace strata::poly::prefill_q8
