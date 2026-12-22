// src/poly/qwen4_gdn_hip.cu - AMD RDNA3 / RDNA3.5 / RDNA4 (gfx11 / gfx12) Wave32 WMMA chunk-16 GDN prompt
// recurrence for Qwen4 / Qwen3.5 (s_dim=128, k_heads=16, v_heads=32|48, conv_k=4).
//
// Plugs directly into Qwen4::gdn()'s q4_gdn_prompt_fused() hook, reusing dead qkv_ as scratch (0 extra VRAM),
// skipping both q4_split_2d launches, and updating PolyStrata's state[v_heads][v_col][key] + conv hist in place.
// Adapted from Strata's proven gfx1151 WMMA chunk-16 GDN kernels (prefill/kernels.cu) into engine/src/poly/
// with 0-byte diff to upstream Strata core. Opt-out via STRATA_POLY_GDN_PROMPT=0.
#include "qwen4_kernels.hpp"

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)

#include "strata/kernels/gfx_arch.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

void checked_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

std::atomic<int> g_gdn_hip_override{-1};

int gdn_hip_wmma_arch() {
    static int arch[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 3;
    }
    if (arch[dev] == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return 3;
        }
        if (strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName)) arch[dev] = 2;
        else if (strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName)) arch[dev] = 1;
        else arch[dev] = 3;
    }
    return arch[dev];
}

bool gdn_hip_prompt_on() {
    const int ov = g_gdn_hip_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_POLY_GDN_PROMPT");
        return !(v != nullptr && v[0] == '0');
    }();
    return env_on;
}

#if defined(__gfx1200__) || defined(__gfx1201__)
#define GDN_HIP_GFX12 1
#define GDN_HIP_GFX11 0
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define GDN_HIP_GFX12 0
#define GDN_HIP_GFX11 1
#else
#define GDN_HIP_GFX12 0
#define GDN_HIP_GFX11 0
#endif

constexpr int kS = 128;
constexpr int kHK = 16;
constexpr int kCK = 16;
constexpr int kKP = kS + 8;   // 136 halves (272 bytes): bank-conflict-free LDS reads
constexpr int kNW = 8;        // 8 waves/block in scan (each owns 16 value columns)
constexpr int kAhead = 3;

#if GDN_HIP_GFX11
constexpr int kGdnKL = 16;
#define GDN_KOFF(hi) 0
#define GDN_ROW(v, hi) (2 * (v) + (hi))
#else
constexpr int kGdnKL = 8;
#define GDN_KOFF(hi) ((hi) * 8)
#define GDN_ROW(v, hi) ((hi) * 8 + (v))
#endif

typedef _Float16 gw_hvec __attribute__((ext_vector_type(kGdnKL)));
typedef _Float16 gw_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 gw_h2 __attribute__((ext_vector_type(2)));
typedef float gw_f8 __attribute__((ext_vector_type(8)));
typedef float gw_f4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ gw_f8 gw_mma(gw_hvec a, gw_hvec b, gw_f8 c) {
#if GDN_HIP_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif GDN_HIP_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

struct GwSel {
    unsigned even, odd;
};
__device__ __forceinline__ GwSel gw_sel(int hi) {
    return hi ? GwSel{0x01000504u, 0x03020706u} : GwSel{0x05040100u, 0x07060302u};
}

__device__ __forceinline__ gw_hvec gw_acc_to_b(gw_f8 x, GwSel ps) {
#if GDN_HIP_GFX11
    unsigned wd[8];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const gw_h2 p = {(_Float16) x[2 * m], (_Float16) x[2 * m + 1]};
        const unsigned own = __builtin_bit_cast(unsigned, p);
        const unsigned other = __builtin_amdgcn_permlanex16(own, own, 0x76543210u, 0xfedcba98u, false, false);
        wd[2 * m] = __builtin_amdgcn_perm(other, own, ps.even);
        wd[2 * m + 1] = __builtin_amdgcn_perm(other, own, ps.odd);
    }
    return __builtin_bit_cast(gw_hvec, wd);
#elif GDN_HIP_GFX12
    (void) ps;
    gw_hvec r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = (_Float16) x[i];
    return r;
#else
    (void) x; (void) ps;
    __builtin_trap();
    return gw_hvec{};
#endif
}

__device__ __forceinline__ gw_hvec gw_ld(const _Float16* p) {
#if GDN_HIP_GFX11
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(gw_hvec, ab);
#else
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    return __builtin_bit_cast(gw_hvec, a);
#endif
}

__device__ __forceinline__ void gw_lds_wait() {
#if GDN_HIP_GFX11
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#elif GDN_HIP_GFX12
    __asm__ volatile("s_wait_dscnt 0" ::: "memory");
#endif
}

__device__ __forceinline__ void gw_lds_barrier() {
#if GDN_HIP_GFX11
    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#elif GDN_HIP_GFX12
    __asm__ volatile("s_wait_dscnt 0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float sigm_f(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float gdn_xor_lane(float v, int offset) {
#if GDN_HIP_GFX11
    int bits = __float_as_int(v);
    int res;
    if (offset == 1) res = __builtin_amdgcn_mov_dpp(bits, 0xB1, 0xF, 0xF, false);
    else if (offset == 2) res = __builtin_amdgcn_mov_dpp(bits, 0x4E, 0xF, 0xF, false);
    else if (offset == 4) res = __builtin_amdgcn_update_dpp(bits, bits, 0x164, 0xF, 0xF, false);
    else if (offset == 8) res = __builtin_amdgcn_update_dpp(bits, bits, 0x168, 0xF, 0xF, false);
    else if (offset == 16) res = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xFEDCBA98u, false, false);
    else res = __shfl_xor_sync(0xffffffffu, bits, offset);
    return __int_as_float(res);
#else
    return __shfl_xor_sync(0xffffffffu, v, offset);
#endif
}

constexpr int kConvTile = 64;  // 4 x kCK rows/CTA -> 4x fewer boundary & conv_w reads

__device__ __forceinline__ float conv_silu_f32(float v0, float v1, float v2, float x, const float (&w)[4]) {
    const float s = fmaf(x, w[3], fmaf(v2, w[2], fmaf(v1, w[1], v0 * w[0])));
    return s * sigm_f(s);
}

// ---- 1. Fused strided gates kernel: gate = softplus(alpha + dt) * ssm_a, beta = sigmoid(beta) ----
template <int HV>
__global__ void gdn_hip_gates_kernel(const float* __restrict__ alpha_in, const float* __restrict__ beta_in,
                                     int ab_stride, const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                     float* __restrict__ gate_out, float* __restrict__ beta_out, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV) return;
    const int64_t t = i / HV;
    const int h = (int) (i - t * HV);
    const float a_val = alpha_in[t * ab_stride + h];
    const float b_val = beta_in[t * ab_stride + h];
    const float v = a_val + dt[h];
    gate_out[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta_out[i] = sigm_f(b_val);
}

// ---- 2a. Fused 4-tap conv1d+SiLU + L2 norm on Q and K (64-row tiled register sliding window -> FP16 h_qk) ----
// Grid: (HK, ceil(T / 64)), Block: 256 (threads 0..127 -> Q, threads 128..255 -> K).
// Keeps Q unit-norm (no 1/sqrt(128) yet) for maximum FP16 precision; scan applies rsqrtf(128.0f) to output.
__global__ void __launch_bounds__(256)
gdn_hip_conv_qk_norm_kernel(const float* __restrict__ hist, const float* __restrict__ qkv, int qkv_stride,
                            const float* __restrict__ conv_w, _Float16* __restrict__ h_qk, float eps, int T) {
    __shared__ float sumsq[8][kCK];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int qh = blockIdx.x;
    const int start0 = (int) blockIdx.y * kConvTile;
    const int col = tid & (kS - 1);
    const int is_k = tid >= kS ? 1 : 0;
    const int ch = (is_k ? (kHK * kS) : 0) + qh * kS + col;

    const float4 wv = *reinterpret_cast<const float4*>(conv_w + (size_t) ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w};
    auto in_at = [&](int t) -> float {
        return (t >= 0) ? qkv[(size_t) t * qkv_stride + ch] : hist[(size_t) ch * 3 + (t + 3)];
    };

    const int w0 = is_k ? 4 : 0;
    const size_t qk_stride = (size_t) (2 * kHK) * kS;
    const size_t ch_off = (size_t) (is_k * kHK + qh) * kS + col;
    float x0 = in_at(start0 - 3), x1 = in_at(start0 - 2), x2 = in_at(start0 - 1);

    for (int sub = 0; sub < kConvTile; sub += kCK) {
        const int start = start0 + sub;
        if (start >= T) break;
        const int length = min(kCK, T - start);
        float val[kCK];
#pragma unroll
        for (int r = 0; r < kCK; ++r) {
            const float x = (r < length) ? qkv[(size_t) (start + r) * qkv_stride + ch] : 0.0f;
            val[r] = (r < length) ? conv_silu_f32(x0, x1, x2, x, w) : 0.0f;
            x0 = x1;
            x1 = x2;
            x2 = x;
        }
#pragma unroll
        for (int r = 0; r < kCK; ++r) {
            float sq = val[r] * val[r];
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) sq += gdn_xor_lane(sq, o);
            if (lane == 0) sumsq[warp][r] = sq;
        }
        gw_lds_barrier();
#pragma unroll
        for (int r = 0; r < kCK; ++r) {
            if (r < length) {
                const float ss = sumsq[w0][r] + sumsq[w0 + 1][r] + sumsq[w0 + 2][r] + sumsq[w0 + 3][r];
                const float inv = rsqrtf(ss + eps);
                h_qk[(size_t) (start + r) * qk_stride + ch_off] = (_Float16) (val[r] * inv);
            }
        }
        if (sub + kCK < kConvTile && start + kCK < T) gw_lds_barrier();
    }
}

// ---- 2b. Fused 4-tap conv1d+SiLU on V (64-row tiled float4 vectorized sliding window -> FP32 h_v) ----
// Grid: ((HV * S / 4) / 256, ceil(T / 64)), Block: 256.
template <int HV>
__global__ void __launch_bounds__(256)
gdn_hip_conv_v_kernel(const float* __restrict__ hist, const float* __restrict__ qkv, int qkv_stride,
                      const float* __restrict__ conv_w, float* __restrict__ h_v, int T) {
    const int v_col4 = (int) blockIdx.x * 256 + threadIdx.x;
    constexpr int kVDim = HV * kS;
    constexpr int kVDim4 = kVDim >> 2;
    if (v_col4 >= kVDim4) return;
    const int v_col = v_col4 << 2;
    const int ch = 2 * kHK * kS + v_col;
    const int start = (int) blockIdx.y * kConvTile;
    const int length = min(kConvTile, T - start);
    if (length <= 0) return;

    float w[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 wv = *reinterpret_cast<const float4*>(conv_w + (size_t) (ch + j) * 4);
        w[j][0] = wv.x; w[j][1] = wv.y; w[j][2] = wv.z; w[j][3] = wv.w;
    }
    auto in4_at = [&](int t) -> float4 {
        if (t >= 0) return *reinterpret_cast<const float4*>(qkv + (size_t) t * qkv_stride + ch);
        const int h_off = t + 3;
        return make_float4(hist[(size_t) (ch + 0) * 3 + h_off], hist[(size_t) (ch + 1) * 3 + h_off],
                           hist[(size_t) (ch + 2) * 3 + h_off], hist[(size_t) (ch + 3) * 3 + h_off]);
    };

    float4 x0 = in4_at(start - 3), x1 = in4_at(start - 2), x2 = in4_at(start - 1);
    const int qkv_s4 = qkv_stride >> 2;
    const float4* qkv4 = reinterpret_cast<const float4*>(qkv + (size_t) start * qkv_stride + ch);
    float4* hv4 = reinterpret_cast<float4*>(h_v + (size_t) start * kVDim + v_col);
    for (int r = 0; r < length; ++r) {
        const float4 x = qkv4[(size_t) r * qkv_s4];
        const float4 y = make_float4(
            conv_silu_f32(x0.x, x1.x, x2.x, x.x, w[0]),
            conv_silu_f32(x0.y, x1.y, x2.y, x.y, w[1]),
            conv_silu_f32(x0.z, x1.z, x2.z, x.z, w[2]),
            conv_silu_f32(x0.w, x1.w, x2.w, x.w, w[3]));
        hv4[(size_t) r * kVDim4] = y;
        x0 = x1;
        x1 = x2;
        x2 = x;
    }
}

// ---- 2c. Update 3-tap conv history from raw qkv_in ----
template <int HV>
__global__ void gdn_hip_conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int qkv_stride,
                                         int T) {
    constexpr int kConvDim = (2 * kHK + HV) * kS;
    const int c = (int) blockIdx.x * 128 + threadIdx.x;
    if (c >= kConvDim) return;
    float* h = hist + (size_t) c * 3;
    auto in_at = [&](int r) -> float {
        return (r >= 0) ? qkv[(size_t) r * qkv_stride + c] : h[3 + r];
    };
    const float a = in_at(T - 3), b = in_at(T - 2), d = in_at(T - 1);
    h[0] = a;
    h[1] = b;
    h[2] = d;
}

// ---- 3. WMMA Prep Kernel: Gram matrices (K K^T, Q K^T) + T = (I + A)^-1 and P (FP16) ----
// Grid: (HK, nch), Block: 32 * (HV / HK).
template <int HV>
__global__ void __launch_bounds__(32 * (HV / kHK))
gdn_hip_wmma_prep_kernel(const _Float16* __restrict__ h_qk, const float* __restrict__ gate,
                         const float* __restrict__ beta, _Float16* __restrict__ tp, int64_t T) {
#if GDN_HIP_GFX11 || GDN_HIP_GFX12
    constexpr int kVPK = HV / kHK;
    __shared__ float sa[kVPK][kCK * kCK];
    __shared__ float sg[kVPK][kCK];
    __shared__ float sb[kVPK][kCK];
    const int qh = (int) blockIdx.x;
    const int ch = (int) blockIdx.y;
    const int w = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int c = l & 15;
    const int hi = l >> 4;
    const int vh = qh + w * kHK;
    const int64_t t0 = (int64_t) ch * kCK;
    constexpr size_t kQKStride = (size_t) (2 * kHK) * kS;

    gw_f8 kk = {}, qk = {};
    {
        const bool ok = (t0 + c < T);
        const _Float16* row_ptr = h_qk + (ok ? (size_t) (t0 + c) : 0u) * kQKStride;
        const _Float16* qp = row_ptr + (size_t) qh * kS + GDN_KOFF(hi);
        const _Float16* kp = row_ptr + (size_t) (kHK + qh) * kS + GDN_KOFF(hi);
#pragma unroll
        for (int j = 0; j < kS / 16; ++j) {
            gw_hvec ka, qa;
            if (ok) {
                ka = gw_ld(kp + 16 * j);
                qa = gw_ld(qp + 16 * j);
            } else {
                ka = gw_hvec{};
                qa = gw_hvec{};
            }
            kk = gw_mma(ka, ka, kk);
            qk = gw_mma(qa, ka, qk);
        }
    }

    if (l < kCK) {
        const bool ok = (t0 + l < T);
        float g = ok ? gate[(t0 + l) * HV + vh] : 0.0f;
#pragma unroll
        for (int o = 1; o < kCK; o <<= 1) {
            const float u = __shfl_up(g, o, kCK);
            if (l >= o) g += u;
        }
        sg[w][l] = g;
        sb[w][l] = ok ? beta[(t0 + l) * HV + vh] : 0.0f;
    }
    gw_lds_wait();

    _Float16* out = tp + ((size_t) ch * HV + vh) * (2 * kCK * kCK);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int t = GDN_ROW(v, hi);
        sa[w][t * kCK + c] = (c < t) ? (sb[w][t] * __expf(sg[w][t] - sg[w][c]) * kk[v]) : 0.0f;
        out[kCK * kCK + t * kCK + c] =
            (_Float16) ((c <= t) ? (__expf(sg[w][t] - sg[w][c]) * qk[v]) : 0.0f);
    }
    gw_lds_wait();

    if (l < kCK) {
        float tc[kCK];
#pragma unroll
        for (int t = 0; t < kCK; ++t) {
            float v = (t == c) ? 1.0f : 0.0f;
#pragma unroll
            for (int k = 0; k < t; ++k) v = fmaf(-sa[w][t * kCK + k], tc[k], v);
            tc[t] = v;
            out[t * kCK + c] = (_Float16) v;
        }
    }
#else
    (void) h_qk; (void) gate; (void) beta; (void) tp; (void) T;
    __builtin_trap();
#endif
}

// ---- 4. WMMA Chunk-16 Scan Kernel: PolyStrata state[vh][col][k] + fused RMSNorm & gate -> FP32 out ----
// Grid: HV, Block: 256 (8 waves, each owning 16 value columns).
struct GwChunkHip {
    uint4 k0, q0;      // 8 FP16 values = 16 bytes
    gw_f4 v0, v1;      // 8 FP32 values = 32 bytes
    float g, b;
    unsigned tp;
};

template <int HV>
__device__ __forceinline__ void gw_load_hip(GwChunkHip& in, const _Float16* __restrict__ h_qk,
                                            const float* __restrict__ h_v, const float* __restrict__ gate,
                                            const float* __restrict__ beta, const unsigned* __restrict__ tp,
                                            int64_t t0, int64_t T, int vh, int qh) {
    constexpr size_t kQKStride = (size_t) (2 * kHK) * kS;
    constexpr size_t kVStride = (size_t) HV * kS;
    const int t = threadIdx.x >> 4;
    const int r = (threadIdx.x & 15) * 8;
    const int64_t tr = min<int64_t>(t0 + t, T - 1);
    const _Float16* qkp = h_qk + (size_t) tr * kQKStride;
    const float* vp = h_v + (size_t) tr * kVStride + (size_t) vh * kS + r;
    in.tp = tp[((size_t) (t0 / kCK) * HV + vh) * (kCK * kCK) + threadIdx.x];
    in.k0 = *reinterpret_cast<const uint4*>(qkp + (size_t) (kHK + qh) * kS + r);
    in.q0 = *reinterpret_cast<const uint4*>(qkp + (size_t) qh * kS + r);
    in.v0 = *reinterpret_cast<const gw_f4*>(vp);
    in.v1 = *reinterpret_cast<const gw_f4*>(vp + 4);
    if (threadIdx.x < kCK) {
        const int64_t tl = min<int64_t>(t0 + threadIdx.x, T - 1);
        in.g = gate[tl * HV + vh];
        in.b = beta[tl * HV + vh];
    }
}

template <int HV>
__device__ __forceinline__ unsigned gw_touch_hip(const _Float16* __restrict__ h_qk, const float* __restrict__ h_v,
                                                 const float* __restrict__ z, int z_stride, int64_t t0, int64_t T,
                                                 int vh, int qh) {
    constexpr size_t kQKStride = (size_t) (2 * kHK) * kS;
    constexpr size_t kVStride = (size_t) HV * kS;
    const int t = threadIdx.x >> 4;
    const int part = threadIdx.x & 15;
    const int kind = part >> 2;
    if (t0 + t >= T) return 0u;
    const size_t tr = (size_t) (t0 + t);
    if (kind == 0) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(h_qk + tr * kQKStride + (size_t) (kHK + qh) * kS);
        return (unsigned) p[32 * (part & 3)];
    }
    if (kind == 1) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(h_qk + tr * kQKStride + (size_t) qh * kS);
        return (unsigned) p[32 * (part & 3)];
    }
    if (kind == 2) {
        const float* p = h_v + tr * kVStride + (size_t) vh * kS;
        return __float_as_uint(p[32 * (part & 3)]);
    }
    const float* p = z + tr * (size_t) z_stride + (size_t) vh * kS;
    return __float_as_uint(p[32 * (part & 3)]);
}

template <int HV, bool SIGMOID_GATE>
__global__ void __launch_bounds__(kNW * 32)
gdn_hip_wmma_scan_kernel(float* __restrict__ state, const _Float16* __restrict__ h_qk,
                         const float* __restrict__ h_v, const float* __restrict__ gate,
                         const float* __restrict__ beta, const float* __restrict__ z, int z_stride,
                         const float* __restrict__ gamma, const unsigned* __restrict__ tp,
                         float eps, float* __restrict__ out, int64_t T) {
#if GDN_HIP_GFX11 || GDN_HIP_GFX12
    __shared__ __attribute__((aligned(16))) _Float16 sk[kCK * kKP];
    __shared__ __attribute__((aligned(16))) _Float16 sq[kCK * kKP];
    __shared__ __attribute__((aligned(16))) _Float16 skt[kS * kCK];
    __shared__ __attribute__((aligned(16))) _Float16 stp[2 * kCK * kCK];
    __shared__ __attribute__((aligned(16))) float sv[kCK * kS];
    __shared__ __attribute__((aligned(16))) float so[kCK * kS];
    __shared__ __attribute__((aligned(16))) float sn[kCK * kNW];
    __shared__ float sg[kCK], sb[kCK], sgam[kS];

    const _Float16* st_ = stp;
    const _Float16* sp_ = stp + kCK * kCK;
    const int vh = (int) blockIdx.x;
    const int qh = vh % kHK;
    const int w = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int c = l & 15;
    const int hi = l >> 4;
    const int col = 16 * w + c;
    const int st = threadIdx.x >> 4;
    const int sr = (threadIdx.x & 15) * 8;
    const GwSel ps = gw_sel(hi);

    // Load PolyStrata state[vh][col][k] into register tiles s[j][v] where k = 16*j + GDN_ROW(v, hi).
    gw_f8 s[kS / 16];
    const float* state_col = state + ((size_t) vh * kS + col) * kS;
#pragma unroll
    for (int j = 0; j < kS / 16; ++j) {
#pragma unroll
        for (int v = 0; v < 8; ++v) s[j][v] = state_col[16 * j + GDN_ROW(v, hi)];
    }

    if (threadIdx.x < kS) sgam[threadIdx.x] = gamma[threadIdx.x];
    const float out_scale = rsqrtf((float) kS);

    GwChunkHip cur;
    gw_load_hip<HV>(cur, h_qk, h_v, gate, beta, tp, 0, T, vh, qh);
    unsigned touched = 0;
    gw_f4 z0 = {}, z1 = {};
    constexpr size_t kOutStride = (size_t) HV * kS;

    auto store_rows = [&](int64_t c0) {
        if (c0 + st >= T) return;
        const float* o = &so[st * kS + sr];
        gw_f4 r0, r1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float zv = z0[i];
            const float g = SIGMOID_GATE ? sigm_f(zv) : (zv * sigm_f(zv));
            r0[i] = o[i] * g;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float zv = z1[i];
            const float g = SIGMOID_GATE ? sigm_f(zv) : (zv * sigm_f(zv));
            r1[i] = o[i + 4] * g;
        }
        float* dst = out + (size_t) (c0 + st) * kOutStride + (size_t) vh * kS + sr;
        *reinterpret_cast<gw_f4*>(dst) = r0;
        *reinterpret_cast<gw_f4*>(dst + 4) = r1;
    };

#if GDN_HIP_GFX11
    __builtin_amdgcn_s_setprio(3);
#endif
    for (int64_t t0 = 0; t0 < T; t0 += kCK) {
        {
            const gw_h8 kh = __builtin_bit_cast(gw_h8, cur.k0);
#pragma unroll
            for (int i = 0; i < 8; ++i) skt[(sr + i) * kCK + st] = kh[i];
            *reinterpret_cast<uint4*>(&sk[st * kKP + sr]) = cur.k0;
            *reinterpret_cast<uint4*>(&sq[st * kKP + sr]) = cur.q0;
            *reinterpret_cast<gw_f4*>(&sv[st * kS + sr]) = cur.v0;
            *reinterpret_cast<gw_f4*>(&sv[st * kS + sr + 4]) = cur.v1;
            reinterpret_cast<unsigned*>(stp)[threadIdx.x] = cur.tp;
            if (threadIdx.x < kCK) {
                const bool ok = (t0 + l < T);
                float g = ok ? cur.g : 0.0f;
#pragma unroll
                for (int o = 1; o < kCK; o <<= 1) {
                    const float u = __shfl_up(g, o, kCK);
                    if (l >= o) g += u;
                }
                sg[l] = g;
                sb[l] = ok ? cur.b : 0.0f;
            }
        }
        if (t0 + kCK < T) gw_load_hip<HV>(cur, h_qk, h_v, gate, beta, tp, t0 + kCK, T, vh, qh);
        const unsigned touch_now = gw_touch_hip<HV>(h_qk, h_v, z, z_stride, t0 + kAhead * kCK, T, vh, qh);
        gw_lds_barrier();
        if (t0 > 0) store_rows(t0 - kCK);
        __asm__ volatile("" ::"v"(touched));
        touched = touch_now;
        {
            const int64_t tz = min<int64_t>(t0 + st, T - 1);
            const float* zp = z + (size_t) tz * (size_t) z_stride + (size_t) vh * kS + sr;
            z0 = *reinterpret_cast<const gw_f4*>(zp);
            z1 = *reinterpret_cast<const gw_f4*>(zp + 4);
        }

        gw_f8 x = {}, qs = {};
#pragma unroll
        for (int j = 0; j < kS / 16; ++j) {
            const gw_hvec b = gw_acc_to_b(s[j], ps);
            x = gw_mma(gw_ld(sk + c * kKP + 16 * j + GDN_KOFF(hi)), b, x);
            qs = gw_mma(gw_ld(sq + c * kKP + 16 * j + GDN_KOFF(hi)), b, qs);
        }

        gw_f8 y;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = GDN_ROW(v, hi);
            y[v] = sb[t] * (sv[t * kS + col] - __expf(sg[t]) * x[v]);
        }
        const gw_f8 d = gw_mma(gw_ld(st_ + c * kCK + GDN_KOFF(hi)), gw_acc_to_b(y, ps), gw_f8{});

        gw_f8 o;
#pragma unroll
        for (int v = 0; v < 8; ++v) o[v] = __expf(sg[GDN_ROW(v, hi)]) * qs[v];
        o = gw_mma(gw_ld(sp_ + c * kCK + GDN_KOFF(hi)), gw_acc_to_b(d, ps), o);

#pragma unroll
        for (int v = 0; v < 8; ++v) {
            o[v] *= out_scale;
            float p = o[v] * o[v];
#pragma unroll
            for (int m = 1; m < 16; m <<= 1) p += gdn_xor_lane(p, m);
            if (c == 0) sn[GDN_ROW(v, hi) * kNW + w] = p;
        }

        const float gl = sg[kCK - 1];
        gw_f8 dd;
#pragma unroll
        for (int v = 0; v < 8; ++v) dd[v] = __expf(gl - sg[GDN_ROW(v, hi)]) * d[v];
        const gw_hvec db = gw_acc_to_b(dd, ps);
        const float eg = __expf(gl);
#pragma unroll
        for (int j = 0; j < kS / 16; ++j) {
            s[j] = gw_mma(gw_ld(skt + (16 * j + c) * kCK + GDN_KOFF(hi)), db, s[j] * eg);
        }

        gw_lds_barrier();
        const float g_col = sgam[col];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = GDN_ROW(v, hi);
            const gw_f4 n0 = *reinterpret_cast<const gw_f4*>(&sn[t * kNW]);
            const gw_f4 n1 = *reinterpret_cast<const gw_f4*>(&sn[t * kNW + 4]);
            const float ss = n0[0] + n0[1] + n0[2] + n0[3] + n1[0] + n1[1] + n1[2] + n1[3];
            so[t * kS + col] = o[v] * rsqrtf(ss * (1.0f / kS) + eps) * g_col;
        }
    }

    __asm__ volatile("" ::"v"(touched));
    gw_lds_barrier();
    store_rows((T - 1) / kCK * kCK);

    // Store updated state back in PolyStrata's state[vh][col][k] layout.
    __asm__ volatile("" : "+s"(state));
    float* state_dst = state + ((size_t) vh * kS + col) * kS;
#pragma unroll
    for (int j = 0; j < kS / 16; ++j) {
#pragma unroll
        for (int v = 0; v < 8; ++v) state_dst[16 * j + GDN_ROW(v, hi)] = s[j][v];
    }
#else
    (void) state; (void) h_qk; (void) h_v; (void) gate; (void) beta; (void) z; (void) z_stride;
    (void) gamma; (void) tp; (void) eps; (void) out; (void) T;
    __builtin_trap();
#endif
}

size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

template <int HV>
bool run_gdn_hip(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                 const float* alpha_in, const float* beta_in, int ab_stride,
                 const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                 float* state, const float* o_norm, float* out,
                 float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                 int rows, float eps, bool sigmoid_gate, cudaStream_t s) {
    const int nch = (rows + kCK - 1) / kCK;
    const size_t qk_bytes = align256((size_t) rows * (2 * kHK) * kS * sizeof(_Float16));
    const size_t v_bytes = align256((size_t) rows * HV * kS * sizeof(float));
    const size_t tp_bytes = align256((size_t) nch * HV * (2 * kCK * kCK) * sizeof(_Float16));
    uint8_t* base = static_cast<uint8_t*>(work);
    const size_t mis = reinterpret_cast<uintptr_t>(base) & 255u;
    const size_t pad = mis ? (256u - mis) : 0u;
    if (pad + qk_bytes + v_bytes + tp_bytes > work_bytes) return false;
    base += pad;

    _Float16* h_qk = reinterpret_cast<_Float16*>(base);
    float* h_v = reinterpret_cast<float*>(base + qk_bytes);
    _Float16* tp = reinterpret_cast<_Float16*>(base + qk_bytes + v_bytes);

    const int64_t total_gates = (int64_t) rows * HV;
    gdn_hip_gates_kernel<HV><<<(unsigned) ((total_gates + 255) / 256), 256, 0, s>>>(
        alpha_in, beta_in, ab_stride, dt, ssm_a, gate_tmp, beta_tmp, rows);

    const int nch_conv = (rows + kConvTile - 1) / kConvTile;
    gdn_hip_conv_qk_norm_kernel<<<dim3(kHK, (unsigned) nch_conv), 256, 0, s>>>(
        hist, qkv_in, qkv_stride, conv_w, h_qk, eps, rows);

    gdn_hip_conv_v_kernel<HV><<<dim3((unsigned) (((HV * kS) / 4 + 255) / 256), (unsigned) nch_conv), 256, 0, s>>>(
        hist, qkv_in, qkv_stride, conv_w, h_v, rows);

    gdn_hip_conv_hist_kernel<HV><<<(unsigned) (((2 * kHK + HV) * kS) / 128), 128, 0, s>>>(
        hist, qkv_in, qkv_stride, rows);

    gdn_hip_wmma_prep_kernel<HV><<<dim3(kHK, (unsigned) nch), 32 * (HV / kHK), 0, s>>>(
        h_qk, gate_tmp, beta_tmp, tp, rows);

    if (sigmoid_gate) {
        gdn_hip_wmma_scan_kernel<HV, true><<<(unsigned) HV, kNW * 32, 0, s>>>(
            state, h_qk, h_v, gate_tmp, beta_tmp, z_in, z_stride, o_norm,
            reinterpret_cast<const unsigned*>(tp), eps, out, rows);
    } else {
        gdn_hip_wmma_scan_kernel<HV, false><<<(unsigned) HV, kNW * 32, 0, s>>>(
            state, h_qk, h_v, gate_tmp, beta_tmp, z_in, z_stride, o_norm,
            reinterpret_cast<const unsigned*>(tp), eps, out, rows);
    }
    checked_launch("q4_gdn_prompt_hip");
    return true;
}

}  // namespace

bool q4_gdn_prompt_enabled() {
    return gdn_hip_prompt_on() && (gdn_hip_wmma_arch() == 1 || gdn_hip_wmma_arch() == 2);
}

void q4_gdn_prompt_override(int mode) { g_gdn_hip_override.store(mode, std::memory_order_relaxed); }

size_t q4_gdn_prompt_work_bytes(int rows, int v_heads) {
    if (rows <= 0) return 0;
    const int nch = (rows + kCK - 1) / kCK;
    return 256u + align256((size_t) rows * (2 * kHK) * kS * sizeof(_Float16)) +
           align256((size_t) rows * (size_t) v_heads * kS * sizeof(float)) +
           align256((size_t) nch * (size_t) v_heads * (2 * kCK * kCK) * sizeof(_Float16));
}

bool q4_gdn_prompt_fused(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                         const float* alpha_in, const float* beta_in, int ab_stride,
                         const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                         float* state, const float* o_norm, float* out,
                         float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                         int s_dim, int v_heads, int k_heads, int rows, float eps,
                         bool sigmoid_gate, void* stream) {
    if (!q4_gdn_prompt_enabled() || rows < 16) return false;
    if (s_dim != kS || k_heads != kHK || (v_heads != 32 && v_heads != 48)) return false;
    if (!qkv_in || !z_in || !alpha_in || !beta_in || !conv_w || !hist || !dt || !ssm_a || !state || !o_norm ||
        !out || !gate_tmp || !beta_tmp || !work)
        return false;
    if ((reinterpret_cast<uintptr_t>(qkv_in) & 15u) != 0 || (qkv_stride & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(z_in) & 15u) != 0 || (z_stride & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(conv_w) & 15u) != 0) return false;
    if (work_bytes < q4_gdn_prompt_work_bytes(rows, v_heads)) return false;

    const cudaStream_t s = cs(stream);
    if (v_heads == 32) {
        return run_gdn_hip<32>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                               conv_w, hist, dt, ssm_a, state, o_norm, out, gate_tmp, beta_tmp,
                               work, work_bytes, rows, eps, sigmoid_gate, s);
    }
    return run_gdn_hip<48>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                           conv_w, hist, dt, ssm_a, state, o_norm, out, gate_tmp, beta_tmp,
                           work, work_bytes, rows, eps, sigmoid_gate, s);
}

}  // namespace strata::poly

#endif
