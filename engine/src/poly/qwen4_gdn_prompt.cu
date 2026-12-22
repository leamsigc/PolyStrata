// src/poly/qwen4_gdn_prompt.cu - Opt-in (STRATA_POLY_GDN_PROMPT=1) NInfer-style fused chunk-16 GDN prompt
// recurrence for Qwen4 / Qwen3.5 (s_dim=128, k_heads=16, v_heads=32 or 48, conv_k=4, CUDA SM80+).
//
// Per chunk and key head, gdn_prepare_kernel fuses 4-tap conv1d+SiLU on q/k, L2 norm, BF16 MMA Gram matrices
// (K K^T and Q K^T), and forward-substitution (I + L)^-1 diag(beta). gdn_chunk_kernel then streams 4 stages
// through an mbarrier ring with a dedicated producer warp and zero block barriers per chunk, running BF16 MMA
// K*S and Q*S, TF32 MMA within-chunk solves, and movmatrix FP32 state updates directly on PolyStrata's
// state[head][v_col][key] layout.
//
// Adapted from Infernix / NInfer (Ian Ranson, Neroued, and contributors) and Basalt under the Apache-2.0 license.
#include "qwen4_kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }

void checked_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

std::atomic<int> g_gdn_prompt_override{-1};

bool gdn_prompt_is_on() {
    const int ov = g_gdn_prompt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* s = std::getenv("STRATA_POLY_GDN_PROMPT");
        return !(s && s[0] == '0');
    }();
    return env_on;
}

bool device_is_sm80(int& dev_out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    dev_out = dev;
    static std::atomic<int> sm_cache[64];
    int major = sm_cache[dev].load(std::memory_order_relaxed);
    if (major == 0) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        major = attr > 0 ? attr : -1;
        sm_cache[dev].store(major, std::memory_order_relaxed);
    }
    return major >= 8;
}

constexpr int S = 128;
constexpr int HK = 16;
constexpr int CK = 16;
constexpr int NTH = 256;
constexpr int ST = 4;
constexpr float kLog2E = 1.4426950408889634f;

template <int HV>
__host__ __device__ constexpr int conv_channels() {
    return 2 * HK * S + HV * S;
}

struct alignas(256) QkChunk {
    __nv_bfloat16 q[CK * S];
    __nv_bfloat16 k[CK * S];
};

struct alignas(256) Control {
    float solve[CK * CK];
    float mqk[CK * CK];
    float prefix[CK];
    float suffix[CK];
    uint32_t pad[32];
};
static_assert(sizeof(QkChunk) == 8192 && sizeof(Control) == 2304, "GDN packet sizes");

__host__ __device__ constexpr int vector_index(int row, int col) { return row * S + (col ^ (row * 8)); }
__host__ __device__ constexpr int square_index(int row, int col) { return row * CK + (col ^ (((row >> 1) & 3) * 4)); }
__host__ __device__ constexpr int fragment_index(int row, int col) {
    return (col / 8 * 32 + (row % 8) * 4 + (col % 8) / 2) * 4 + (col % 2) * 2 + row / 8;
}

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float sigm_fast(float x) { return 1.0f / (1.0f + __expf(-x)); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(out) : "r"(__float_as_uint(hi)), "r"(__float_as_uint(lo)));
    return out;
}
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_tf32(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void mbar_init(uint64_t* b, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, unsigned parity) {
#if __CUDA_ARCH__ >= 900
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "wait_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
                 "@!done bra wait_%=;\n"
                 "}" ::"r"(smem_addr(b)),
                 "r"(parity)
                 : "memory");
#else
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "wait_%=:\n"
                 "mbarrier.test_wait.parity.shared.b64 done, [%0], %1;\n"
                 "@!done bra wait_%=;\n"
                 "}" ::"r"(smem_addr(b)),
                 "r"(parity)
                 : "memory");
#endif
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cp_async(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ unsigned movmatrix_t(unsigned pair) {
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(v) : "r"(pair));
    return v;
}
__device__ __forceinline__ void transpose_fp32(float x, float y, float& lo, float& hi) {
    const unsigned a = __float_as_uint(x), b = __float_as_uint(y);
    const unsigned low = movmatrix_t(__byte_perm(a, b, 0x5410));
    const unsigned high = movmatrix_t(__byte_perm(a, b, 0x7632));
    lo = __uint_as_float(__byte_perm(low, high, 0x5410));
    hi = __uint_as_float(__byte_perm(low, high, 0x7632));
}
__device__ __forceinline__ void load_bf16_a(const __nv_bfloat16* p, int k, int lane, unsigned (&a)[4]) {
    ldsm_x4(a[0], a[1], a[2], a[3],
            smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 8)));
}
__device__ __forceinline__ void load_bf16_at(const __nv_bfloat16* p, int key, int lane, unsigned (&a)[4]) {
    ldsm_x4_t(a[0], a[1], a[2], a[3],
              smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8)));
}
__device__ __forceinline__ void matrix_x(float (&acc)[4], const float* m, const float (&x)[4], int lane) {
    float lo0, hi0, lo1, hi1;
    transpose_fp32(x[0], x[1], lo0, hi0);
    transpose_fp32(x[2], x[3], lo1, hi1);
    const uint4 a0 = *reinterpret_cast<const uint4*>(m + lane * 4);
    const uint4 a1 = *reinterpret_cast<const uint4*>(m + (32 + lane) * 4);
    mma_tf32(acc, a0.x, a0.y, a0.z, a0.w, __float_as_uint(lo0), __float_as_uint(hi0));
    mma_tf32(acc, a1.x, a1.y, a1.z, a1.w, __float_as_uint(lo1), __float_as_uint(hi1));
}
#endif

__device__ __forceinline__ float conv_silu_f32(float v0, float v1, float v2, float x, const float (&w)[4]) {
    const float s = __fmaf_rn(x, w[3], __fmaf_rn(v2, w[2], __fmaf_rn(v1, w[1], __fmul_rn(v0, w[0]))));
    return s / (1.0f + __expf(-s));
}

// ---- 1. Gates kernel (handles both merged beta_alpha_ [beta, alpha] and separate alpha_/beta_) ----

template <int HV>
__global__ void gdn_gates_prompt_kernel(const float* alpha_in, const float* beta_in, int ab_stride,
                                        const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                        float* gate_out, float* beta_out, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV) return;
    const int64_t t = i / HV;
    const int h = (int) (i - t * HV);
    const float a_val = alpha_in[t * ab_stride + h];
    const float b_val = beta_in[t * ab_stride + h];
    const float v = a_val + dt[h];
    gate_out[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta_out[i] = 1.0f / (1.0f + __expf(-b_val));
}

// ---- 2. Prepare kernel: fused 4-tap conv1d+SiLU on q/k + L2 norm + BF16 MMA Gram + forward-sub ----

template <int G>
struct PrepareShared {
    QkChunk qk;
    Control control[G];
    float gram[2][CK * CK];
    float prefix[G][CK];
    float beta[G][CK];
    float lower[G][CK * CK];
    float inv[G][CK * CK];
    float sumsq[NTH / 32][CK];
};

template <int HV>
__global__ void __launch_bounds__(NTH, 2)
gdn_prepare_kernel(const float* __restrict__ hist, const float* __restrict__ qkv, int qkv_stride,
                   const float* __restrict__ conv_w, const float* __restrict__ gate,
                   const float* __restrict__ beta, float eps, int T,
                   QkChunk* __restrict__ qk_out, Control* __restrict__ ctl_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int G = HV / HK;
    __shared__ PrepareShared<G> sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qh = blockIdx.x % HK, chunk = blockIdx.x / HK;
    const int start = chunk * CK, length = min(CK, T - start);

    const int col = tid & (S - 1), ch = (tid < S ? 0 : HK * S) + qh * S + col;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w};
    auto input = [&](int t) { return t >= 0 ? qkv[(int64_t) t * qkv_stride + ch] : hist[ch * 3 + t + 3]; };
    float x0 = input(start - 3), x1 = input(start - 2), x2 = input(start - 1), v[CK];
#pragma unroll
    for (int r = 0; r < CK; ++r) {
        const float x = r < length ? qkv[(int64_t) (start + r) * qkv_stride + ch] : 0.0f;
        v[r] = r < length ? conv_silu_f32(x0, x1, x2, x, w) : 0.0f;
        x0 = x1;
        x1 = x2;
        x2 = x;
    }

#pragma unroll
    for (int r = 0; r < CK; ++r) {
        float sq = v[r] * v[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) sm.sumsq[warp][r] = sq;
    }
    __syncthreads();
    {
        const int w0 = tid < S ? 0 : 4;
        __nv_bfloat16* dst = tid < S ? sm.qk.q : sm.qk.k;
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            const float inv =
                rsqrtf(sm.sumsq[w0][r] + sm.sumsq[w0 + 1][r] + sm.sumsq[w0 + 2][r] + sm.sumsq[w0 + 3][r] + eps);
            dst[vector_index(r, col)] = __float2bfloat16_rn(v[r] * inv);
        }
    }
    if (tid < 32) {
#pragma unroll
        for (int j = 0; j < G; ++j) sm.control[j].pad[tid] = 0;
    }
    if (tid < CK * G) {
        const int j = tid / CK, i = tid % CK, head = qh + j * HK;
        const int live = min(32, CK * G - 32 * warp);
        const unsigned mask = live == 32 ? 0xffffffffu : (1u << live) - 1u;
        const int64_t off = (int64_t) (start + i) * HV + head;
        float g = i < length ? gate[off] : 0.0f;
        sm.beta[j][i] = i < length ? beta[off] : 0.0f;
#pragma unroll
        for (int o = 1; o < CK; o <<= 1) {
            const float prev = __shfl_up_sync(mask, g, o, CK);
            if (i >= o) g += prev;
        }
        sm.prefix[j][i] = g;
        sm.control[j].prefix[i] = ex2_approx(g * kLog2E);
        const float last = __shfl_sync(mask, g, CK - 1, CK);
        sm.control[j].suffix[i] = ex2_approx((last - g) * kLog2E);
    }
    __syncthreads();

    if (tid < 64) {
        const __nv_bfloat16* a = tid < 32 ? sm.qk.k : sm.qk.q;
        float acc[2][4] = {};
#pragma unroll
        for (int off = 0; off < S; off += 16) {
            unsigned af[4];
            ldsm_x4(af[0], af[1], af[2], af[3],
                    smem_addr(a + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, off + (lane >> 4) * 8)));
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                unsigned b[2];
                ldsm_x2(b[0], b[1],
                        smem_addr(sm.qk.k + vector_index(n * 8 + (lane & 7), off + ((lane >> 3) & 1) * 8)));
                mma_bf16(acc[n], af[0], af[1], af[2], af[3], b[0], b[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = lane / 4 + (i / 2) * 8, c = n * 8 + (lane & 3) * 2 + (i & 1);
                sm.gram[warp][r * CK + c] = acc[n][i];
            }
    }
    __syncthreads();

    for (int e = tid; e < G * CK * CK; e += NTH) {
        const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
        const float decay = r >= c ? ex2_approx((sm.prefix[j][r] - sm.prefix[j][c]) * kLog2E) : 0.0f;
        const float kk = r >= c ? sm.gram[0][r * CK + c] * decay : 0.0f;
        sm.lower[j][r * CK + c] = r > c ? sm.beta[j][r] * kk : 0.0f;
        sm.control[j].mqk[fragment_index(r, c)] = r >= c ? sm.gram[1][r * CK + c] * decay : 0.0f;
    }
    __syncthreads();

    if (warp < G) {
        const int c = lane & 15;
        const float* lower = sm.lower[warp];
        float* solve = sm.inv[warp];
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            float v_val = r == c ? 1.0f : 0.0f;
#pragma unroll
            for (int j = 0; j < r; ++j) v_val = fmaf(-lower[r * CK + j], solve[square_index(j, c)], v_val);
            if (lane < 16) solve[square_index(r, c)] = v_val;
            __syncwarp();
        }
    }
    __syncthreads();

    for (int e = tid; e < G * CK * CK; e += NTH) {
        const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
        sm.control[j].solve[fragment_index(r, c)] = sm.inv[j][square_index(r, c)] * sm.beta[j][c];
    }
    __syncthreads();

    const int chunks = (T + CK - 1) / CK;
    constexpr int CW = (int) (sizeof(Control) / 16);
    for (int e = tid; e < G * CW; e += NTH) {
        const int j = e / CW;
        reinterpret_cast<uint4*>(ctl_out + (int64_t) (qh + j * HK) * chunks + chunk)[e % CW] =
            reinterpret_cast<const uint4*>(&sm.control[j])[e % CW];
    }
    uint4* qd = reinterpret_cast<uint4*>(qk_out + (int64_t) qh * chunks + chunk);
    const uint4* qs4 = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
    for (int i = tid; i < (int) (sizeof(QkChunk) / 16); i += NTH) qd[i] = qs4[i];
#endif
}

// ---- 3. Recurrence kernel: producer warp + 4-stage mbarrier ring + BF16/TF32 MMA on PolyStrata state layout ----

struct alignas(16) QkTile {
    __nv_bfloat16 q[CK * S];
    __nv_bfloat16 k[CK * S];
};
struct alignas(16) ControlTile {
    float solve[CK * CK];
    float mqk[CK * CK];
    float prefix[CK];
    float suffix[CK];
};
static_assert(sizeof(QkTile) == sizeof(QkChunk) && sizeof(ControlTile) == 2176, "tile sizes");

template <int DV>
struct alignas(16) Stage {
    QkTile qk;
    ControlTile control;
    float value[CK * DV];
};

template <int DV>
struct ChunkShared {
    Stage<DV> stage[ST];
    uint64_t full[ST];
    uint64_t empty[ST];
};

template <int DV>
__device__ __forceinline__ int value_index(int row, int col) {
    if constexpr (DV >= 32) return row * DV + (col ^ ((row & 3) * 8));
    else if constexpr (DV == 16) return row * DV + (col ^ (((row >> 1) & 1) * 8));
    else return row * DV + col;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int HV, int DV>
__device__ __forceinline__ void produce(ChunkShared<DV>& sm, const float* __restrict__ qkv, int qkv_stride,
                                        const QkChunk* __restrict__ qk, const Control* __restrict__ ctl,
                                        int head, int vstart, int chunks, int T, int lane) {
    constexpr int PER_ROW = (DV * (int) sizeof(float)) / 16;
    constexpr int EL = 16 / (int) sizeof(float);
    const QkChunk* qsrc = qk + (int64_t) (head % HK) * chunks;
    const Control* csrc = ctl + (int64_t) head * chunks;
    const float* vsrc = qkv + 2 * HK * S + head * S + vstart;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % ST;
        if (chunk >= ST) {
            const unsigned prev_p = ((chunk / ST) - 1) & 1;
            mbar_wait(&sm.empty[slot], prev_p);
            mbar_wait(&sm.full[slot], prev_p);   // already complete; satisfies per-thread arrive->wait order
        }
        Stage<DV>& st = sm.stage[slot];
        const uint4* qs = reinterpret_cast<const uint4*>(qsrc + chunk);
        uint4* qd = reinterpret_cast<uint4*>(&st.qk);
#pragma unroll
        for (int i = lane; i < (int) (sizeof(QkTile) / 16); i += 32) cp16(qd + i, qs + i, 16);
        const uint4* cs_p = reinterpret_cast<const uint4*>(csrc + chunk);
        uint4* cd = reinterpret_cast<uint4*>(&st.control);
#pragma unroll
        for (int i = lane; i < (int) (sizeof(ControlTile) / 16); i += 32) cp16(cd + i, cs_p + i, 16);
#pragma unroll
        for (int i = lane; i < CK * PER_ROW; i += 32) {
            const int row = i / PER_ROW, col = (i % PER_ROW) * EL, t = chunk * CK + row;
            cp16(st.value + value_index<DV>(row, col), vsrc + (int64_t) (t < T ? t : 0) * qkv_stride + col,
                 t < T ? 16 : 0);
        }
        mbar_arrive_cp_async(&sm.full[slot]);
    }
}

template <int HV, int DV>
__device__ __forceinline__ void consume(ChunkShared<DV>& sm, float* __restrict__ state, const float* __restrict__ hist,
                                        const float* __restrict__ conv_w, __nv_bfloat16* __restrict__ y,
                                        int head, int vstart, int chunks, int T, int warp, int lane) {
    constexpr int MT = S / 16;
    const int g = lane >> 2, t = lane & 3;
    const float scale = rsqrtf((float) S);
    const int col = warp * 8 + t * 2;
    const int v0 = vstart + col;
    const int v1 = v0 + 1;

    // PolyStrata state layout: state[((head * S + v_col) * S) + key].
    float* st_col0 = state + ((size_t) head * S + (size_t) v0) * S;
    float* st_col1 = state + ((size_t) head * S + (size_t) v1) * S;
    float st[MT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int key = m * 16 + g;
        st[m][0] = st_col0[key];
        st[m][1] = st_col1[key];
        st[m][2] = st_col0[key + 8];
        st[m][3] = st_col1[key + 8];
    }

    const int ch = 2 * HK * S + head * S + v0;
    float w0[4], w1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w0[i] = conv_w[ch * 4 + i];
        w1[i] = conv_w[(ch + 1) * 4 + i];
    }
    float2 last = g >= 5 ? make_float2(hist[ch * 3 + g - 5], hist[(ch + 1) * 3 + g - 5]) : make_float2(0.0f, 0.0f);

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % ST;
        float2 prev[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            prev[i] = make_float2(__shfl_sync(0xffffffffu, last.x, (5 + i) * 4 + t),
                                  __shfl_sync(0xffffffffu, last.y, (5 + i) * 4 + t));
        }
        mbar_wait(&sm.full[slot], (chunk / ST) & 1);
        if (lane == 0 && chunk >= ST) mbar_wait(&sm.empty[slot], ((chunk / ST) - 1) & 1);
        const Stage<DV>& sg = sm.stage[slot];
        const ControlTile& p = sg.control;

        float hist_acc[4] = {}, pred[4] = {};
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            unsigned ka[4], qa[4];
            load_bf16_a(sg.qk.k, m * 16, lane, ka);
            load_bf16_a(sg.qk.q, m * 16, lane, qa);
            const unsigned b0 = movmatrix_t(pack_bf16x2(st[m][0], st[m][1]));
            const unsigned b1 = movmatrix_t(pack_bf16x2(st[m][2], st[m][3]));
            mma_bf16(pred, ka[0], ka[1], ka[2], ka[3], b0, b1);
            mma_bf16(hist_acc, qa[0], qa[1], qa[2], qa[3], b0, b1);
        }

        float2 x[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = g - 3 + i;
            x[i] = row >= 0 ? *reinterpret_cast<const float2*>(sg.value + value_index<DV>(row, col))
                            : (row == -3 ? prev[0] : (row == -2 ? prev[1] : prev[2]));
            x[4 + i] = *reinterpret_cast<const float2*>(sg.value + value_index<DV>(g + 5 + i, col));
        }
        last = x[7];
        const bool live0 = chunk * CK + g < T;
        const bool live1 = chunk * CK + g + 8 < T;
        const float v00 = live0 ? conv_silu_f32(x[0].x, x[1].x, x[2].x, x[3].x, w0) : 0.0f;
        const float v01 = live0 ? conv_silu_f32(x[0].y, x[1].y, x[2].y, x[3].y, w1) : 0.0f;
        const float v10 = live1 ? conv_silu_f32(x[4].x, x[5].x, x[6].x, x[7].x, w0) : 0.0f;
        const float v11 = live1 ? conv_silu_f32(x[4].y, x[5].y, x[6].y, x[7].y, w1) : 0.0f;

        const float r[4] = {v00 - p.prefix[g] * pred[0], v01 - p.prefix[g] * pred[1],
                            v10 - p.prefix[g + 8] * pred[2], v11 - p.prefix[g + 8] * pred[3]};
        float d[4] = {};
        matrix_x(d, p.solve, r, lane);

        hist_acc[0] *= p.prefix[g];
        hist_acc[1] *= p.prefix[g];
        hist_acc[2] *= p.prefix[g + 8];
        hist_acc[3] *= p.prefix[g + 8];
        matrix_x(hist_acc, p.mqk, d, lane);

        {
            const int t0 = chunk * CK + g;
            __nv_bfloat16* o = y + ((int64_t) t0 * HV + head) * S + v0;
            if (t0 < T)
                *reinterpret_cast<__nv_bfloat162*>(o) = __floats2bfloat162_rn(hist_acc[0] * scale, hist_acc[1] * scale);
            if (t0 + 8 < T)
                *reinterpret_cast<__nv_bfloat162*>(o + (int64_t) 8 * HV * S) =
                    __floats2bfloat162_rn(hist_acc[2] * scale, hist_acc[3] * scale);
        }

        const unsigned db0 = movmatrix_t(pack_bf16x2(d[0] * p.suffix[g], d[1] * p.suffix[g]));
        const unsigned db1 = movmatrix_t(pack_bf16x2(d[2] * p.suffix[g + 8], d[3] * p.suffix[g + 8]));
        const float decay = p.prefix[CK - 1];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            st[m][0] *= decay;
            st[m][1] *= decay;
            st[m][2] *= decay;
            st[m][3] *= decay;
            unsigned af[4];
            load_bf16_at(sg.qk.k, m * 16, lane, af);
            mma_bf16(st[m], af[0], af[1], af[2], af[3], db0, db1);
        }
        __syncwarp();
        if (lane == 0 && chunk + ST < chunks) mbar_arrive(&sm.empty[slot]);
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int key = m * 16 + g;
        st_col0[key] = st[m][0];
        st_col1[key] = st[m][1];
        st_col0[key + 8] = st[m][2];
        st_col1[key + 8] = st[m][3];
    }
}
#endif

template <int HV, int DV>
__global__ void __launch_bounds__((DV / 8 + 1) * 32)
gdn_chunk_kernel(float* __restrict__ state, const float* __restrict__ hist,
                 const float* __restrict__ qkv, int qkv_stride,
                 const float* __restrict__ conv_w, const QkChunk* __restrict__ qk,
                 const Control* __restrict__ ctl, __nv_bfloat16* __restrict__ y, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NC = DV / 8;
    extern __shared__ __align__(16) unsigned char backing[];
    auto& sm = *reinterpret_cast<ChunkShared<DV>*>(backing);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.x / (S / DV), vstart = (blockIdx.x % (S / DV)) * DV;
    const int chunks = (T + CK - 1) / CK;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < ST; ++i) {
            mbar_init(&sm.full[i], 32);
            mbar_init(&sm.empty[i], NC);
        }
#if __CUDA_ARCH__ >= 900
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    }
    __syncthreads();
    if (warp == NC) produce<HV, DV>(sm, qkv, qkv_stride, qk, ctl, head, vstart, chunks, T, lane);
    else consume<HV, DV>(sm, state, hist, conv_w, y, head, vstart, chunks, T, warp, lane);
    __syncthreads();
#endif
}

// ---- 4. Conv history update + fused gated output RMSNorm (sigmoid for Qwen4, SiLU for Qwen3.5) ----

template <int HV>
__global__ void gdn_conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv,
                                     int qkv_stride, int64_t T) {
    constexpr int C = conv_channels<HV>();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? qkv[t * qkv_stride + c] : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3 + 0] = v[0];
    hist[c * 3 + 1] = v[1];
    hist[c * 3 + 2] = v[2];
}

constexpr int kNormWarps = 16;

template <int HV, bool SIGMOID_GATE>
__global__ void __launch_bounds__(kNormWarps * 32)
gdn_out_norm_kernel(const float* __restrict__ z, int z_stride, const float* __restrict__ gamma, float eps,
                    const __nv_bfloat16* __restrict__ y, float* __restrict__ out) {
    constexpr int kNormHeads = (HV + kNormWarps - 1) / kNormWarps;
    const int64_t t = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < kNormHeads; ++i) {
        const int head = warp + i * kNormWarps;
        if (head >= HV) break;
        const size_t y_base = (size_t) t * HV * S + (size_t) head * S;
        const size_t z_base = (size_t) t * z_stride + (size_t) head * S;
        float oc[4], w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            oc[k] = __bfloat162float(y[y_base + lane + 32 * k]);
            float sp = oc[k] * oc[k];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
            w[k] = sp;
        }
        const float ss = w[0] + w[1] + w[2] + w[3];
        const float inv = rsqrtf(ss / (float) S + eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = lane + 32 * k;
            const float zv = z[z_base + col];
            const float g = SIGMOID_GATE ? sigm_fast(zv) : (zv * sigm_fast(zv));
            out[y_base + col] = oc[k] * inv * gamma[col] * g;
        }
    }
}

struct StripeCost {
    int width, resident;
    double one_ns, full_ns;
};
constexpr StripeCost kStripes[] = {{8, 2, 463, 621}, {16, 2, 486, 812}, {32, 2, 530, 912}, {64, 1, 884, 884}};

int pick_stripe(int v_heads, int sms) {
    int best = 64;
    double lowest = 1e300;
    for (const StripeCost& c : kStripes) {
        const int64_t blocks = (int64_t) v_heads * (S / c.width);
        const int64_t capacity = (int64_t) sms * c.resident;
        const int64_t waves = blocks / capacity;
        const int64_t rest = blocks % capacity;
        double ns = (double) waves * c.full_ns;
        if (rest) {
            ns += c.one_ns;
            if (rest > sms) ns += (double) (rest - sms) / sms * (c.full_ns - c.one_ns);
        }
        if (ns < lowest) {
            lowest = ns;
            best = c.width;
        }
    }
    return best;
}

template <int HV, int DV>
bool launch_chunk_dv(float* state, const float* hist, const float* qkv, int qkv_stride, const float* conv_w,
                     const QkChunk* qk, const Control* ctl, __nv_bfloat16* y, int T, int dev, cudaStream_t s) {
    static std::atomic<int> attr[64];
    constexpr size_t bytes = sizeof(ChunkShared<DV>);
    int st = attr[dev].load(std::memory_order_acquire);
    if (st == 0) {
        if (bytes > 48 * 1024) {
            if (cudaFuncSetAttribute(gdn_chunk_kernel<HV, DV>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int) bytes) != cudaSuccess) {
                cudaGetLastError();
                attr[dev].store(-1, std::memory_order_release);
                return false;
            }
        }
        cudaFuncSetAttribute(gdn_chunk_kernel<HV, DV>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        attr[dev].store(1, std::memory_order_release);
        st = 1;
    }
    if (st < 0) return false;
    gdn_chunk_kernel<HV, DV><<<HV * (S / DV), (DV / 8 + 1) * 32, bytes, s>>>(
        state, hist, qkv, qkv_stride, conv_w, qk, ctl, y, T);
    return true;
}

size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

template <int HV>
bool run_gdn_prompt(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                    const float* alpha_in, const float* beta_in, int ab_stride,
                    const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                    float* state, const float* o_norm, float* out,
                    float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                    int rows, float eps, bool sigmoid_gate, int dev, cudaStream_t s) {
    const int chunks = (rows + CK - 1) / CK;
    const size_t qk_bytes = align256((size_t) HK * chunks * sizeof(QkChunk));
    const size_t ctl_bytes = align256((size_t) HV * chunks * sizeof(Control));
    const size_t y_bytes = (size_t) rows * HV * S * sizeof(__nv_bfloat16);
    if (qk_bytes + ctl_bytes + y_bytes > work_bytes) return false;

    uint8_t* wbase = static_cast<uint8_t*>(work);
    const size_t misalign = reinterpret_cast<uintptr_t>(wbase) & 255u;
    const size_t pad = misalign ? (256u - misalign) : 0u;
    if (pad + qk_bytes + ctl_bytes + y_bytes > work_bytes) return false;
    wbase += pad;

    QkChunk* qk = reinterpret_cast<QkChunk*>(wbase);
    Control* ctl = reinterpret_cast<Control*>(wbase + qk_bytes);
    __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(wbase + qk_bytes + ctl_bytes);

    static std::atomic<int> sms_cache[64];
    int sms = sms_cache[dev].load(std::memory_order_relaxed);
    if (sms == 0) {
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 32;
        sms_cache[dev].store(sms, std::memory_order_relaxed);
    }

    const int64_t total_gates = (int64_t) rows * HV;
    gdn_gates_prompt_kernel<HV><<<(unsigned) ((total_gates + 255) / 256), 256, 0, s>>>(
        alpha_in, beta_in, ab_stride, dt, ssm_a, gate_tmp, beta_tmp, rows);
    gdn_prepare_kernel<HV><<<(unsigned) (HK * chunks), NTH, 0, s>>>(
        hist, qkv_in, qkv_stride, conv_w, gate_tmp, beta_tmp, eps, rows, qk, ctl);

    bool ok = false;
    const int dv = pick_stripe(HV, sms);
    if (dv == 8) ok = launch_chunk_dv<HV, 8>(state, hist, qkv_in, qkv_stride, conv_w, qk, ctl, y, rows, dev, s);
    else if (dv == 16) ok = launch_chunk_dv<HV, 16>(state, hist, qkv_in, qkv_stride, conv_w, qk, ctl, y, rows, dev, s);
    else if (dv == 32) ok = launch_chunk_dv<HV, 32>(state, hist, qkv_in, qkv_stride, conv_w, qk, ctl, y, rows, dev, s);
    else ok = launch_chunk_dv<HV, 64>(state, hist, qkv_in, qkv_stride, conv_w, qk, ctl, y, rows, dev, s);
    if (!ok) {
        // Fallback to DV=16 (45.6 KB SMEM) if a larger stripe exceeded device SMEM opt-in.
        ok = launch_chunk_dv<HV, 16>(state, hist, qkv_in, qkv_stride, conv_w, qk, ctl, y, rows, dev, s);
        if (!ok) return false;
    }

    constexpr int C = conv_channels<HV>();
    gdn_conv_hist_kernel<HV><<<C / 128, 128, 0, s>>>(hist, qkv_in, qkv_stride, rows);

    if (sigmoid_gate) {
        gdn_out_norm_kernel<HV, true><<<(unsigned) rows, kNormWarps * 32, 0, s>>>(z_in, z_stride, o_norm, eps, y, out);
    } else {
        gdn_out_norm_kernel<HV, false><<<(unsigned) rows, kNormWarps * 32, 0, s>>>(z_in, z_stride, o_norm, eps, y, out);
    }
    checked_launch("q4_gdn_prompt_fused");
    return true;
}

}  // namespace

bool q4_gdn_prompt_enabled() { return gdn_prompt_is_on(); }

void q4_gdn_prompt_override(int mode) { g_gdn_prompt_override.store(mode, std::memory_order_relaxed); }

size_t q4_gdn_prompt_work_bytes(int rows, int v_heads) {
    if (rows <= 0) return 0;
    const int chunks = (rows + CK - 1) / CK;
    return 256u + align256((size_t) HK * chunks * sizeof(QkChunk)) +
           align256((size_t) v_heads * chunks * sizeof(Control)) +
           (size_t) rows * (size_t) v_heads * S * sizeof(__nv_bfloat16);
}

bool q4_gdn_prompt_fused(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                         const float* alpha_in, const float* beta_in, int ab_stride,
                         const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                         float* state, const float* o_norm, float* out,
                         float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                         int s_dim, int v_heads, int k_heads, int rows, float eps,
                         bool sigmoid_gate, void* stream) {
    if (!gdn_prompt_is_on() || rows <= 0) return false;
    int dev = 0;
    if (!device_is_sm80(dev)) return false;
    if (s_dim != S || k_heads != HK || (v_heads != 32 && v_heads != 48)) return false;
    if (!qkv_in || !z_in || !alpha_in || !beta_in || !conv_w || !hist || !dt || !ssm_a || !state || !o_norm ||
        !out || !gate_tmp || !beta_tmp || !work)
        return false;
    if ((reinterpret_cast<uintptr_t>(qkv_in) & 15u) != 0 || (qkv_stride & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(conv_w) & 15u) != 0) return false;
    if (work_bytes < q4_gdn_prompt_work_bytes(rows, v_heads)) return false;

    const cudaStream_t s = cs(stream);
    if (v_heads == 32) {
        return run_gdn_prompt<32>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                                  conv_w, hist, dt, ssm_a, state, o_norm, out, gate_tmp, beta_tmp,
                                  work, work_bytes, rows, eps, sigmoid_gate, dev, s);
    }
    return run_gdn_prompt<48>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                              conv_w, hist, dt, ssm_a, state, o_norm, out, gate_tmp, beta_tmp,
                              work, work_bytes, rows, eps, sigmoid_gate, dev, s);
}

}  // namespace strata::poly
