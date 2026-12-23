// src/poly/dense_tc.cu - Tensor Core dense prefill GEMM dispatcher:
//  - W8A8 Q8_0 INT8 Tensor Core GEMM (STRATA_POLY_Q8_TC, prefill_q8_gemm.cu)
//  - 64x64 Thin Prefill Kernel (STRATA_POLY_THIN_PREFILL, Basalt 81c623d4)
//  - BF16 Tensor Core cuBLAS GEMM for large dense prefill projections (STRATA_POLY_DENSE_TC)
#include "dense_tc.hpp"
#include "prefill_q8_gemm.hpp"
#include "vram_physical.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/iq_kernels.hpp"
#if defined(STRATA_USE_HIP)
#include "strata/kernels/hip_unsloth_wmma.hpp"
#endif
#if defined(STRATA_POLY_HIP_F16_WMMA)
#include "mmq_hip_wmma.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_runtime.h>
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#include <cuda_bf16.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

// Local patch: __grid_constant__ needs compute_70+; drop it for Pascal (sm_6x) device passes.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define STRATA_GRID_CONST
#else
#define STRATA_GRID_CONST __grid_constant__
#endif

namespace strata::poly {
namespace {

constexpr int kTypeQ8_0_Id = 8;
constexpr int kTypeBF16_Id = 30;
constexpr int kTypeQ8Planes_Id = static_cast<int>(prefill_q8::kTypeQ8Planes);
constexpr size_t kVramHeadroomBytes = size_t(96) << 20;   // keep >= 96 MiB free on 8 GB cards
constexpr size_t kWTileTightBytes   = size_t(16) << 20;   // 16 MiB tile when free VRAM < 4 GiB
constexpr size_t kWTileWideBytes    = size_t(32) << 20;   // 32 MiB tile when free VRAM >= 4 GiB

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

std::atomic<int> g_thin_override{-1};

int type_block_vals(int t) noexcept {
    switch (t) {
        case 2:   // Q4_0
        case 6:   // Q5_0
        case 8:   // Q8_0
        case 20:  // IQ4_NL
        case 42:  // Q2_0
            return 32;
        case 11:  // Q3_K
        case 12:  // Q4_K
        case 13:  // Q5_K
        case 14:  // Q6_K
        case 23:  // IQ4_XS
            return 256;
        case kTypeBF16_Id:
            return 8;
        default:
            return 0;
    }
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float v) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
#else
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
    }
    const uint32_t bias = 0x00007fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
#endif
}

__global__ void __launch_bounds__(256)
f32_to_bf16_vec4_kernel(const float4* __restrict__ src, uint2* __restrict__ dst, size_t n4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = src[i];
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    dst[i] = out;
#else
    const uint32_t w0 = static_cast<uint32_t>(f32_to_bf16_rne(v.x)) |
                        (static_cast<uint32_t>(f32_to_bf16_rne(v.y)) << 16);
    const uint32_t w1 = static_cast<uint32_t>(f32_to_bf16_rne(v.z)) |
                        (static_cast<uint32_t>(f32_to_bf16_rne(v.w)) << 16);
    dst[i] = make_uint2(w0, w1);
#endif
}

__global__ void __launch_bounds__(256)
f32_to_bf16_scalar_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = f32_to_bf16_rne(src[i]);
}

// Fused f32->bf16 conversion + 1-row BF16 dot product (sh_gate_inp [1, K]) while x is hot in MALL.
// Grid: (rows), Block: 256. Each block converts 1 row of K floats (K4 = K/4 float4s) and reduces dot(x[row], w_bf16).
__global__ void __launch_bounds__(256)
f32_to_bf16_shgate_kernel(const float4* __restrict__ src,
                          uint2*        __restrict__ dst_bf16,
                          const uint2*  __restrict__ w_shgate_bf16,
                          float*        __restrict__ sg_out,
                          int rows, int K4) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(K4);
    float acc = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < K4; i += 256) {
        const float4 v = src[base + i];
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&b0);
        out.y = *reinterpret_cast<const uint32_t*>(&b1);
        dst_bf16[base + i] = out;
#else
        const uint32_t b0 = static_cast<uint32_t>(f32_to_bf16_rne(v.x)) |
                            (static_cast<uint32_t>(f32_to_bf16_rne(v.y)) << 16);
        const uint32_t b1 = static_cast<uint32_t>(f32_to_bf16_rne(v.z)) |
                            (static_cast<uint32_t>(f32_to_bf16_rne(v.w)) << 16);
        dst_bf16[base + i] = make_uint2(b0, b1);
#endif
        const uint2 w = w_shgate_bf16[i];
        const float w0 = __uint_as_float((w.x & 0xFFFFu) << 16);
        const float w1 = __uint_as_float(w.x & 0xFFFF0000u);
        const float w2 = __uint_as_float((w.y & 0xFFFFu) << 16);
        const float w3 = __uint_as_float(w.y & 0xFFFF0000u);
        acc = fmaf(v.x, w0, acc);
        acc = fmaf(v.y, w1, acc);
        acc = fmaf(v.z, w2, acc);
        acc = fmaf(v.w, w3, acc);
    }
    __shared__ float smem[8];
    const int tid = static_cast<int>(threadIdx.x);
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        acc += __shfl_xor(acc, off, warpSize);
    }
    const int lane = tid & (warpSize - 1);
    const int wave = tid / warpSize;
    const int nwaves = 256 / warpSize;
#else
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    constexpr int nwaves = 8;
#endif
    if (lane == 0) smem[wave] = acc;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int w = 0; w < nwaves; ++w) sum += smem[w];
        sg_out[row] = sum;
    }
}

void launch_f32_to_bf16(const float* src, uint16_t* dst, size_t count, void* stream) {
    if (count == 0) return;
    const bool aligned = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) &&
                         ((count & 3u) == 0u);
    if (aligned) {
        const size_t n4 = count >> 2;
        const unsigned blocks = static_cast<unsigned>((n4 + 255u) >> 8);
        f32_to_bf16_vec4_kernel<<<blocks, 256, 0, cs(stream)>>>(
            reinterpret_cast<const float4*>(src), reinterpret_cast<uint2*>(dst), n4);
    } else {
        const unsigned blocks = static_cast<unsigned>((count + 255u) >> 8);
        f32_to_bf16_scalar_kernel<<<blocks, 256, 0, cs(stream)>>>(src, dst, count);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("dense_tc f32_to_bf16: ") + cudaGetErrorString(e));
}

// ----------------------------------------------------------------------------
// 64x64 Thin Prefill Kernel (Basalt 81c623d4):
//   Y[T, N] = scale * (X[T, K] * W[N, K]^T) (+ beta * Y)
//   64x64 block tile, 32x32/warp (4 warps = 128 threads), 3-stage cp.async.cg,
//   ldmatrix.x4, mma.sync.aligned.m16n8k16 (FP32 accumulate), up to 3 matrices
//   sharing X in one launch. Works identically on SM80/86/89/90/120.
// ----------------------------------------------------------------------------
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
constexpr int TH_BM = 64;
constexpr int TH_BN = 64;
constexpr int TH_BK = 64;
constexpr int TH_ST = 3;
constexpr int TH_SMEM = TH_ST * (TH_BM + TH_BN) * TH_BK * 2;  // 49,152 B (48 KiB)

struct ThinSegs {
    const uint16_t* W[3];
    float* Y[3];
    float scale[3];
    int N[3];
    int tile0[4];
    int64_t ldy[3];
    int n;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ int th_at(int row, int ch) { return row * TH_BK + ((ch ^ (row & 7)) << 3); }

__device__ __forceinline__ void th_cp16(void* smem, const void* gmem, bool valid) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0)
                 : "memory");
}

__device__ __forceinline__ void th_ldsm4(uint32_t (&r)[4], const void* smem) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa));
}

template <bool F16>
__device__ __forceinline__ void th_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (F16) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}
#endif

template <bool F16>
__global__ void __launch_bounds__(128)
thin_kernel(const uint16_t* __restrict__ X, const STRATA_GRID_CONST ThinSegs sg, int T, int K, float beta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int seg = 0;
    while (seg + 1 < sg.n && static_cast<int>(blockIdx.x) >= sg.tile0[seg + 1]) ++seg;
    const uint16_t* __restrict__ W = sg.W[seg];
    float* __restrict__ Y = sg.Y[seg];
    const float sc = sg.scale[seg];
    const int N = sg.N[seg];
    const int64_t ldy = sg.ldy[seg];

    extern __shared__ __align__(16) uint16_t th_smem[];
    uint16_t* As = th_smem;
    uint16_t* Bs = th_smem + TH_ST * TH_BM * TH_BK;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t t0 = static_cast<int64_t>(blockIdx.y) * TH_BM;
    const int n0 = (static_cast<int>(blockIdx.x) - sg.tile0[seg]) * TH_BN;
    const int KT = K / TH_BK;

    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128;
            const int row = id >> 3;
            const int ch = id & 7;
            const bool ok = (t0 + row < T);
            th_cp16(As + st * TH_BM * TH_BK + th_at(row, ch),
                    X + (ok ? (t0 + row) * K : 0) + kt * TH_BK + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128;
            const int row = id >> 3;
            const int ch = id & 7;
            const bool ok = (n0 + row < N);
            th_cp16(Bs + st * TH_BN * TH_BK + th_at(row, ch),
                    W + (ok ? static_cast<int64_t>(n0 + row) * K : 0) + kt * TH_BK + ch * 8, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int wm = warp >> 1;
    const int wn = warp & 1;
    float acc[2][4][4] = {};

#pragma unroll
    for (int s = 0; s < TH_ST - 1; ++s) {
        if (s < KT) load(s, s);
        else asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(TH_ST - 2) : "memory");
        __syncthreads();
        if (kt + TH_ST - 1 < KT) load((kt + TH_ST - 1) % TH_ST, kt + TH_ST - 1);
        else asm volatile("cp.async.commit_group;\n" ::: "memory");

        const uint16_t* a_s = As + (kt % TH_ST) * TH_BM * TH_BK;
        const uint16_t* b_s = Bs + (kt % TH_ST) * TH_BN * TH_BK;
#pragma unroll
        for (int kk = 0; kk < TH_BK / 16; ++kk) {
            uint32_t a[2][4], b[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                th_ldsm4(a[mt], a_s + th_at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int nb = 0; nb < 2; ++nb)
                th_ldsm4(b[nb],
                         b_s + th_at(wn * 32 + nb * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    th_mma<F16>(acc[mt][nt], a[mt], b[nt >> 1][(nt & 1) * 2], b[nt >> 1][(nt & 1) * 2 + 1]);
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");

    const int g = lane >> 2;
    const int q = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
            if (t >= T) continue;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int n = n0 + wn * 32 + nt * 8 + 2 * q + e;
                    if (n >= N) continue;
                    const float val = (sc == 1.0f) ? acc[mt][nt][rh * 2 + e] : acc[mt][nt][rh * 2 + e] * sc;
                    float* y = Y + t * ldy + n;
                    *y = (beta != 0.0f) ? (*y + val) : val;
                }
            }
        }
    }
#endif
}

bool thin_device_sm80() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> sm_cache[64];
    int maj = sm_cache[dev].load(std::memory_order_relaxed);
    if (maj == 0) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && attr > 0) {
            maj = attr;
        } else {
            (void) cudaGetLastError();
            maj = -1;
        }
        sm_cache[dev].store(maj, std::memory_order_relaxed);
    }
    return maj >= 8;
}
#endif  // CUDA SM80+ thin_kernel

bool gemm_bf16_f32(void* blas, const uint16_t* w_bf16, const uint16_t* x_bf16, float* y_f32,
                   int m, int n, int k, int ldc, float alpha, void* stream) {
    const float beta = 0.0f;
#if defined(STRATA_POLY_HIP_F16_WMMA)
    static const bool use_bf16_wmma = [] {
        const char* v = std::getenv("STRATA_POLY_HIP_BF16_WMMA");
        return !(v && v[0] == '0');
    }();
    if (use_bf16_wmma &&
        hip_bf16_wmma_dense(w_bf16, x_bf16, y_f32, m, n, k, ldc, alpha, stream)) {
        return true;
    }
#endif
#if defined(STRATA_USE_HIP)
    static const bool use_wmma = [] {
        const char* v = std::getenv("STRATA_POLY_HIP_DENSE_WMMA");
        return !(v && v[0] == '0');
    }();
    if (use_wmma && alpha == 1.0f && ldc == m &&
        strata::kernels::hip_unsloth::hip_unsloth_wmma_gemm_bf16(
            x_bf16, k, w_bf16, k, y_f32, n, m, k, ldc, 0.0f, stream)) {
        return true;
    }
    const cublasStatus_t st = cublasGemmEx(
        static_cast<cublasHandle_t>(blas), CUBLAS_OP_T, CUBLAS_OP_N,
        m, n, k, &alpha,
        w_bf16, CUDA_R_16BF, k,
        x_bf16, CUDA_R_16BF, k,
        &beta,
        y_f32, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
#else
    (void) stream;
    const cublasStatus_t st = cublasGemmEx(
        static_cast<cublasHandle_t>(blas), CUBLAS_OP_T, CUBLAS_OP_N,
        m, n, k, &alpha,
        w_bf16, CUDA_R_16BF, k,
        x_bf16, CUDA_R_16BF, k,
        &beta,
        y_f32, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#endif
    return st == CUBLAS_STATUS_SUCCESS;
}

}  // namespace

DenseTc::DenseTc(bool keep_scratch) noexcept {
#if !defined(STRATA_USE_HIP)
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        major >= 8) {
        sm80_ = true;
        keep_ = keep_scratch;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= (size_t(16) << 30)) {
            w_cap_bytes_ = kWTileWideBytes;
        } else {
            (void) cudaGetLastError();
            w_cap_bytes_ = kWTileTightBytes;
        }
    } else {
        (void) cudaGetLastError();
    }
#else
    if (strata::kernels::hip_unsloth::hip_wmma_device_available()) {
        sm80_ = true;
        keep_ = keep_scratch;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= (size_t(16) << 30)) {
            w_cap_bytes_ = kWTileWideBytes;
        } else {
            (void) cudaGetLastError();
            w_cap_bytes_ = kWTileTightBytes;
        }
    } else {
        (void) keep_scratch;
        sm80_ = false;
    }
#endif
}

DenseTc::~DenseTc() {
    kept_ = false;
    release();
}

bool DenseTc::enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_DENSE_TC");
        return !(v && v[0] == '0');
    }();
    return on;
}

bool DenseTc::thin_enabled() noexcept {
    const int ov = g_thin_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 0;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_THIN_PREFILL");
        // Opt-in (=1 enables 64x64 thin prefill kernel for narrow BF16/FP16 projections; default 0 on SM89
        // because Ada cuBLAS BF16 edges out 64x64 on N=256 routers by ~0.3%).
        return v && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

void DenseTc::thin_override(int mode) noexcept { g_thin_override.store(mode, std::memory_order_relaxed); }

int DenseTc::min_rows() noexcept {
    static const int v = [] {
        const char* s = std::getenv("STRATA_POLY_DENSE_TC_MIN_N");
        if (!s || !*s) return 128;
        const int n = std::atoi(s);
        return n >= 16 ? n : 128;
    }();
    return v;
}

bool DenseTc::thin_gemm(bool f16, const uint16_t* x, const ThinSeg* segs, int nseg,
                        int t, int k, float beta, void* stream) {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!x || !segs || nseg < 1 || nseg > 3 || t <= 0 || k <= 0) return false;
    if ((k % TH_BK) != 0 || ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u)) return false;
    if (beta != 0.0f && beta != 1.0f) return false;
    if (!thin_device_sm80()) return false;

    ThinSegs sg{};
    sg.n = nseg;
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const ThinSeg& s = segs[i];
        if (!s.w || !s.y || s.n_out <= 0 || s.n_out > kThinMaxN) return false;
        if ((reinterpret_cast<uintptr_t>(s.w) & 15u) != 0u) return false;
        const int64_t ldy = s.ldy > 0 ? s.ldy : static_cast<int64_t>(s.n_out);
        if (ldy < s.n_out) return false;
        sg.W[i] = s.w;
        sg.Y[i] = s.y;
        sg.scale[i] = s.scale;
        sg.N[i] = s.n_out;
        sg.ldy[i] = ldy;
        sg.tile0[i] = tiles;
        tiles += (s.n_out + TH_BN - 1) / TH_BN;
    }
    sg.tile0[nseg] = tiles;

    const dim3 grid(static_cast<unsigned>(tiles), static_cast<unsigned>((t + TH_BM - 1) / TH_BM));
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (f16) {
        static std::atomic<bool> thin_f16_optin[64];
        if (!thin_f16_optin[dev].load(std::memory_order_acquire)) {
            if (cudaFuncSetAttribute(thin_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, TH_SMEM) !=
                cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            thin_f16_optin[dev].store(true, std::memory_order_release);
        }
        thin_kernel<true><<<grid, 128, TH_SMEM, cs(stream)>>>(x, sg, t, k, beta);
    } else {
        static std::atomic<bool> thin_bf16_optin[64];
        if (!thin_bf16_optin[dev].load(std::memory_order_acquire)) {
            if (cudaFuncSetAttribute(thin_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, TH_SMEM) !=
                cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            thin_bf16_optin[dev].store(true, std::memory_order_release);
        }
        thin_kernel<false><<<grid, 128, TH_SMEM, cs(stream)>>>(x, sg, t, k, beta);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("dense_tc thin_kernel: ") + cudaGetErrorString(e));
    return true;
#else
    (void) f16;
    (void) x;
    (void) segs;
    (void) nseg;
    (void) t;
    (void) k;
    (void) beta;
    (void) stream;
    return false;
#endif
}

bool DenseTc::supported(int ggml_type, int n_in, int n_out, int n) const noexcept {
    if (!sm80_ || !enabled()) return false;
    if ((ggml_type == kTypeQ8Planes_Id || ggml_type == kTypeQ8_0_Id) && prefill_q8::q8_tc_enabled()) {
        return n >= 32 && n_in >= 64 && n_out >= 32 && (n_in % 32) == 0;
    }
    if (ggml_type == kTypeBF16_Id) {
        return n >= 32 && n_in >= 256 && n_out >= 32 && (n_in % 8) == 0;
    }
    if (n < min_rows()) return false;
    // Keep Strata's INT8 Tensor Core kernel (i8m_kernel) for quantized types it already handles;
    // only accelerate quantized dense projections that would otherwise fall back to slower paths.
    if (strata::kernels::gemm_iq_i8_takes(ggml_type, n_in)) return false;
    if (n_in < 256 || n_out < 256) return false;
    const int bv = type_block_vals(ggml_type);
    if (bv <= 0 || (n_in % bv) != 0) return false;
    return strata::kernels::dequant_bf16_supported(ggml_type);
}

bool DenseTc::ensure_x(size_t bytes, void* stream) noexcept {
    if (bytes <= x_bytes_ && x_bf16_) return true;
    if (x_bf16_) {
        if (stream) cudaStreamSynchronize(cs(stream));
        cudaFree(x_bf16_);
        x_bf16_ = nullptr;
        x_bytes_ = 0;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
        strata::poly::sizing_free_bytes(free_b) < bytes + kVramHeadroomBytes) {   // --vram-physical: the card's own
        (void) cudaGetLastError();
        return false;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    x_bf16_ = static_cast<uint16_t*>(p);
    x_bytes_ = bytes;
    return true;
}

bool DenseTc::ensure_w(size_t bytes, void* stream) noexcept {
    if (bytes <= w_bytes_ && w_bf16_) return true;
    if (w_bf16_) {
        if (stream) cudaStreamSynchronize(cs(stream));
        cudaFree(w_bf16_);
        w_bf16_ = nullptr;
        w_bytes_ = 0;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
        strata::poly::sizing_free_bytes(free_b) < bytes + kVramHeadroomBytes) {   // --vram-physical: the card's own
        (void) cudaGetLastError();
        return false;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    w_bf16_ = static_cast<uint16_t*>(p);
    w_bytes_ = bytes;
    return true;
}

bool DenseTc::ensure_q8_act(size_t bytes, void* stream) noexcept {
    if (bytes <= q8_act_bytes_ && q8_act_) return true;
    if (q8_act_) {
        if (stream) cudaStreamSynchronize(cs(stream));
        cudaFree(q8_act_);
        q8_act_ = nullptr;
        q8_act_bytes_ = 0;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
        strata::poly::sizing_free_bytes(free_b) < bytes + kVramHeadroomBytes) {
        (void) cudaGetLastError();
        return false;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    q8_act_ = p;
    q8_act_bytes_ = bytes;
    return true;
}

bool DenseTc::ensure_q8_wscale(size_t bytes, void* stream) noexcept {
    if (bytes <= q8_wscale_bytes_ && q8_wscale_) return true;
    if (q8_wscale_) {
        if (stream) cudaStreamSynchronize(cs(stream));
        cudaFree(q8_wscale_);
        q8_wscale_ = nullptr;
        q8_wscale_bytes_ = 0;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
        strata::poly::sizing_free_bytes(free_b) < bytes + kVramHeadroomBytes) {
        (void) cudaGetLastError();
        return false;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    q8_wscale_ = static_cast<uint16_t*>(p);
    q8_wscale_bytes_ = bytes;
    return true;
}

void DenseTc::note(int ggml_type, int n_in, int n_out) noexcept {
    if (!keep_ || n_in <= 0 || n_out <= 0) return;
    if (ggml_type == kTypeQ8_0_Id || ggml_type == kTypeQ8Planes_Id) {
        if (!prefill_q8::q8_tc_enabled() || (n_in % 32) != 0) return;
        note_q8_in_ = std::max(note_q8_in_, n_in);
        note_q8_sc_ = std::max(note_q8_sc_, prefill_q8::scale_plane_bytes(n_out, n_in));
        return;
    }
    if (!supported(ggml_type, n_in, n_out, 1 << 20)) return;   // what the BF16 path takes of a large batch
    note_bf16_in_ = std::max(note_bf16_in_, n_in);
    if (ggml_type != kTypeBF16_Id)
        note_bf16_w_ = std::max(note_bf16_w_, (size_t) n_in * (size_t) n_out * sizeof(uint16_t));
}

void DenseTc::reserve(int max_rows) noexcept {
    if (!keep_ || max_rows <= 0 || kept_) return;
    bool ok = true;
    if (note_bf16_in_ > 0) ok &= ensure_x((size_t) max_rows * (size_t) note_bf16_in_ * sizeof(uint16_t), nullptr);
    if (note_bf16_w_ > 0) ok &= ensure_w(std::min(note_bf16_w_, w_cap_bytes_), nullptr);
    if (note_q8_in_ > 0) {
        ok &= ensure_q8_act(prefill_q8::act_bytes(max_rows, note_q8_in_), nullptr);
        // mul_q8_planes_multi()'s transposed scales: up to kMaxSegments planes, each 16-byte aligned
        ok &= ensure_q8_wscale((size_t) prefill_q8::kMaxSegments * ((note_q8_sc_ + 15u) & ~size_t(15u)), nullptr);
    }
    if (!ok) {   // allocated in each read then, as without keep_scratch
        release();
        std::fprintf(stderr, "strata-poly: DenseTc: not enough VRAM to keep its prompt scratch, allocated per read\n");
        return;
    }
    kept_ = x_bf16_ || w_bf16_ || q8_act_ || q8_wscale_;
    if (kept_)
        std::fprintf(stderr, "strata-poly: DenseTc: %.1f MiB of prompt scratch kept\n",
                     (double) (x_bytes_ + w_bytes_ + q8_act_bytes_ + q8_wscale_bytes_) / (1 << 20));
}

void DenseTc::release() noexcept {
    if (kept_) return;   // reserve()'s
    if (x_bf16_) {
        cudaFree(x_bf16_);
        x_bf16_ = nullptr;
        x_bytes_ = 0;
    }
    if (w_bf16_) {
        cudaFree(w_bf16_);
        w_bf16_ = nullptr;
        w_bytes_ = 0;
    }
    if (q8_act_) {
        cudaFree(q8_act_);
        q8_act_ = nullptr;
        q8_act_bytes_ = 0;
    }
    if (q8_wscale_) {
        cudaFree(q8_wscale_);
        q8_wscale_ = nullptr;
        q8_wscale_bytes_ = 0;
    }
}

bool DenseTc::mul_prepared(void* blas, int ggml_type, const void* w, float scale,
                           int n_in, int n_out, float* y, int n, void* stream) {
    if (!blas || !w || !y || !x_bf16_) return false;
    if (ggml_type == kTypeBF16_Id) {
        if (thin_enabled() && n_out <= kThinMaxN) {
            const ThinSeg s{static_cast<const uint16_t*>(w), y, n_out, n_out, scale};
            if (thin_gemm(false, x_bf16_, &s, 1, n, n_in, 0.0f, stream)) return true;
        }
        return gemm_bf16_f32(blas, static_cast<const uint16_t*>(w), x_bf16_, y, n_out, n, n_in, n_out, scale, stream);
    }

    const size_t full_w_bytes = static_cast<size_t>(n_out) * static_cast<size_t>(n_in) * sizeof(uint16_t);
    const size_t target_bytes = std::min(full_w_bytes, std::max(w_bytes_, w_cap_bytes_));
    int tile_rows = static_cast<int>(target_bytes / (static_cast<size_t>(n_in) * sizeof(uint16_t)));
    tile_rows = std::min(n_out, std::max(64, (tile_rows / 64) * 64));
    if (tile_rows <= 0) tile_rows = std::min(n_out, 64);
    size_t need_w = static_cast<size_t>(tile_rows) * static_cast<size_t>(n_in) * sizeof(uint16_t);
    if (!ensure_w(need_w, stream)) {
        if (tile_rows > 64) {
            tile_rows = std::min(n_out, 64);
            need_w = static_cast<size_t>(tile_rows) * static_cast<size_t>(n_in) * sizeof(uint16_t);
            if (!ensure_w(need_w, stream)) return false;
        } else {
            return false;
        }
    }

    for (int row0 = 0; row0 < n_out; row0 += tile_rows) {
        const int m = std::min(tile_rows, n_out - row0);
        strata::kernels::dequant_bf16(ggml_type, w, row0, m, n_in, w_bf16_, stream);
        if (thin_enabled() && m <= kThinMaxN) {
            const ThinSeg s{w_bf16_, y + row0, m, n_out, scale};
            if (thin_gemm(false, x_bf16_, &s, 1, n, n_in, 0.0f, stream)) continue;
        }
        if (!gemm_bf16_f32(blas, w_bf16_, x_bf16_, y + row0, m, n, n_in, n_out, scale, stream)) return false;
    }
    return true;
}

bool DenseTc::mul_q8_planes_multi(const void* const* ws, const float* scales, const int* n_outs, float* const* ys,
                                  int n_seg, int n_in, const float* x, int n, void* stream) {
    if (!sm80_ || !enabled() || !prefill_q8::q8_tc_enabled()) return false;
    if (!ws || !scales || !n_outs || !ys || !x || n_seg < 1 || n_seg > prefill_q8::kMaxSegments) return false;
    if (n < 32 || n_in < 64 || (n_in % 32) != 0) return false;

    size_t off[prefill_q8::kMaxSegments];
    size_t total_sc = 0;
    for (int i = 0; i < n_seg; ++i) {
        if (!ws[i] || !ys[i] || n_outs[i] < 32) return false;
        total_sc = (total_sc + 15u) & ~size_t(15u);
        off[i] = total_sc;
        total_sc += prefill_q8::scale_plane_bytes(n_outs[i], n_in);
    }
    const size_t need_act = prefill_q8::act_bytes(n, n_in);
    if (!ensure_q8_act(need_act, stream) || !ensure_q8_wscale(total_sc, stream)) return false;

    prefill_q8::quantize_f32(x, n, n_in, n_in, q8_act_, stream);
    prefill_q8::Segment segs[prefill_q8::kMaxSegments];
    uint8_t* sc_base = reinterpret_cast<uint8_t*>(q8_wscale_);
    for (int i = 0; i < n_seg; ++i) {
        uint16_t* sc_t = reinterpret_cast<uint16_t*>(sc_base + off[i]);
        prefill_q8::transpose_scales(prefill_q8::q8_planes_scales(ws[i], n_outs[i], n_in),
                                     n_outs[i], n_in, sc_t, stream);
        segs[i] = {static_cast<const int8_t*>(ws[i]), n_outs[i], sc_t, ys[i], n_outs[i], scales[i]};
    }
    return prefill_q8::gemm_segmented(segs, n_seg, n_in, q8_act_, n, prefill_q8::Epilogue::Store, stream);
}

bool DenseTc::mul(void* blas, int ggml_type, const void* w, int n_in, int n_out,
                  const float* x, float* y, int n, void* stream) {
    if (!supported(ggml_type, n_in, n_out, n) || !w || !x || !y) return false;
    if (ggml_type == kTypeQ8Planes_Id && prefill_q8::q8_tc_enabled()) {
        const float sc = 1.0f;
        return mul_q8_planes_multi(&w, &sc, &n_out, &y, 1, n_in, x, n, stream);
    }
    if (!blas) return false;
    if (ggml_type == kTypeQ8_0_Id && prefill_q8::q8_tc_enabled()) {
        const size_t need_act = prefill_q8::act_bytes(n, n_in);
        if (!ensure_q8_act(need_act, stream)) return false;
        prefill_q8::quantize_f32(x, n, n_in, n_in, q8_act_, stream);
        return prefill_q8::gemm_q8_0(w, n_out, n_in, q8_act_, n, y, n_out,
                                     prefill_q8::Epilogue::Store, stream, 1.0f);
    }
    const size_t need_x = static_cast<size_t>(n) * static_cast<size_t>(n_in) * sizeof(uint16_t);
    if (!ensure_x(need_x, stream)) return false;
    launch_f32_to_bf16(x, x_bf16_, static_cast<size_t>(n) * static_cast<size_t>(n_in), stream);
    return mul_prepared(blas, ggml_type, w, 1.0f, n_in, n_out, y, n, stream);
}

bool DenseTc::mul_bf16_with_shgate(void* blas, const void* w_router, int n_in, int n_out,
                                   const void* w_shgate_bf16, const float* x,
                                   float* y_router, float* y_shgate, int n, void* stream) {
    if (!supported(kTypeBF16_Id, n_in, n_out, n) || !blas || !w_router || !w_shgate_bf16 ||
        !x || !y_router || !y_shgate || n <= 0 || n_in <= 0 || (n_in & 3) != 0) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(w_shgate_bf16) & 7u) != 0u)) {
        return false;
    }
    const size_t need_x = static_cast<size_t>(n) * static_cast<size_t>(n_in) * sizeof(uint16_t);
    if (!ensure_x(need_x, stream) || ((reinterpret_cast<uintptr_t>(x_bf16_) & 7u) != 0u)) {
        return false;
    }
    f32_to_bf16_shgate_kernel<<<static_cast<unsigned>(n), 256, 0, cs(stream)>>>(
        reinterpret_cast<const float4*>(x),
        reinterpret_cast<uint2*>(x_bf16_),
        reinterpret_cast<const uint2*>(w_shgate_bf16),
        y_shgate, n, n_in >> 2);
    return mul_prepared(blas, kTypeBF16_Id, w_router, 1.0f, n_in, n_out, y_router, n, stream);
}

bool DenseTc::mul_pair(void* blas,
                       int type1, const void* w1, float scale1, int n_out1,
                       int type2, const void* w2, float scale2, int n_out2,
                       int n_in, const float* x, float* y1, float* y2, int n, void* stream) {
    if (!supported(type1, n_in, n_out1, n) || !supported(type2, n_in, n_out2, n)) return false;
    if (!w1 || !w2 || !x || !y1 || !y2) return false;

    // Fused W8A8 q8_planes pair: quantize X once, transpose tiny scales, run both matrices in 1 launch.
    if (type1 == kTypeQ8Planes_Id && type2 == kTypeQ8Planes_Id && prefill_q8::q8_tc_enabled()) {
        const void* ws[2] = {w1, w2};
        const float scs[2] = {scale1, scale2};
        const int outs[2] = {n_out1, n_out2};
        float* ys[2] = {y1, y2};
        return mul_q8_planes_multi(ws, scs, outs, ys, 2, n_in, x, n, stream);
    }

    if (!blas) return false;

    // Fused W8A8 Q8_0 pair: quantize X once, run both matrices in a single segmented INT8 TC GEMM launch.
    if (type1 == kTypeQ8_0_Id && type2 == kTypeQ8_0_Id && prefill_q8::q8_tc_enabled()) {
        const size_t need_act = prefill_q8::act_bytes(n, n_in);
        if (!ensure_q8_act(need_act, stream)) return false;
        prefill_q8::quantize_f32(x, n, n_in, n_in, q8_act_, stream);
        const prefill_q8::Q80Segment segs[2] = {
            {w1, n_out1, y1, n_out1, scale1},
            {w2, n_out2, y2, n_out2, scale2},
        };
        return prefill_q8::gemm_q8_0_segmented(segs, 2, n_in, q8_act_, n, prefill_q8::Epilogue::Store, stream);
    }

    // Mixed Q8_0 / q8_planes + non-Q8 pair: run each via its optimal path (fallback cleanly if scaled).
    if (type1 == kTypeQ8_0_Id || type2 == kTypeQ8_0_Id || type1 == kTypeQ8Planes_Id || type2 == kTypeQ8Planes_Id) {
        if (scale1 != 1.0f || scale2 != 1.0f) return false;
        if (!mul(blas, type1, w1, n_in, n_out1, x, y1, n, stream)) return false;
        return mul(blas, type2, w2, n_in, n_out2, x, y2, n, stream);
    }

    const size_t need_x = static_cast<size_t>(n) * static_cast<size_t>(n_in) * sizeof(uint16_t);
    if (!ensure_x(need_x, stream)) return false;
    launch_f32_to_bf16(x, x_bf16_, static_cast<size_t>(n) * static_cast<size_t>(n_in), stream);

    // Fused 64x64 Thin Prefill pair when both are narrow BF16 matrices: single launch!
    if (thin_enabled() && type1 == kTypeBF16_Id && type2 == kTypeBF16_Id &&
        n_out1 <= kThinMaxN && n_out2 <= kThinMaxN) {
        const ThinSeg segs[2] = {
            {static_cast<const uint16_t*>(w1), y1, n_out1, n_out1, scale1},
            {static_cast<const uint16_t*>(w2), y2, n_out2, n_out2, scale2},
        };
        if (thin_gemm(false, x_bf16_, segs, 2, n, n_in, 0.0f, stream)) return true;
    }

    if (!mul_prepared(blas, type1, w1, scale1, n_in, n_out1, y1, n, stream)) return false;
    return mul_prepared(blas, type2, w2, scale2, n_in, n_out2, y2, n, stream);
}

}  // namespace strata::poly
