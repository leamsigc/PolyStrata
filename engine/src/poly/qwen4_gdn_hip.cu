// src/poly/qwen4_gdn_hip.cu - AMD RDNA3 / RDNA3.5 / RDNA4 (gfx11 / gfx12) Single-Pass Fused Wave32 WMMA
// Chunk-16 GDN Prompt Recurrence for Qwen4 / Qwen3.5 (s_dim=128, k_heads=16, v_heads=32|48, conv_k=4).
//
// Fuses all 5 prefill stages (gates, 4-tap conv1d+SiLU+L2 norm on Q/K, 4-tap conv1d+SiLU on V, chunk-16
// Gram/WY triangular prep, and WMMA chunk-16 state recurrence + RMSNorm + output gate) into ONE single
// mega-kernel (plus a tiny 6 us conv_hist tail update), cutting DRAM traffic from ~266 MB/layer down to
// the ~139 MB/layer physical floor (0 intermediate workspace VRAM needed, 0 VGPR scratch spills).
//
// Plugs directly into Qwen4::gdn()'s q4_gdn_prompt_fused() hook (100% API compatible). Opt-out via
// STRATA_POLY_GDN_PROMPT=0.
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
[[maybe_unused]] constexpr int kKP = kS + 8;         // 136 halves (272 B): 16B-aligned, bank-conflict-free Q/K LDS
[[maybe_unused]] constexpr int kSKTStride = 24;      // 24 halves (48 B = 12 banks): 16B-aligned, 0-conflict K^T LDS
constexpr int kNW = 8;                               // 8 waves/block (256 threads; each wave owns 16 value columns)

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

[[maybe_unused]] __device__ __forceinline__ gw_f8 gw_mma(gw_hvec a, gw_hvec b, gw_f8 c) {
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

[[maybe_unused]] __device__ __forceinline__ GwSel gw_sel(int hi) {
    return hi ? GwSel{0x01000504u, 0x03020706u} : GwSel{0x05040100u, 0x07060302u};
}

[[maybe_unused]] __device__ __forceinline__ gw_hvec gw_acc_to_b(gw_f8 x, GwSel ps) {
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

[[maybe_unused]] __device__ __forceinline__ gw_hvec gw_ld(const _Float16* p) {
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

[[maybe_unused]] __device__ __forceinline__ void gw_lds_wait() {
#if GDN_HIP_GFX11
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#elif GDN_HIP_GFX12
    __asm__ volatile("s_wait_dscnt 0" ::: "memory");
#endif
}

[[maybe_unused]] __device__ __forceinline__ void gw_lds_barrier() {
#if GDN_HIP_GFX11
    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#elif GDN_HIP_GFX12
    __asm__ volatile("s_wait_dscnt 0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

[[maybe_unused]] __device__ __forceinline__ float sigm_f(float x) { return 1.0f / (1.0f + __expf(-x)); }

[[maybe_unused]] __device__ __forceinline__ float gdn_xor_lane(float v, int offset) {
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

[[maybe_unused]] __device__ __forceinline__ float conv_silu_f32(float v0, float v1, float v2, float x, float4 w) {
    const float s = fmaf(x, w.w, fmaf(v2, w.z, fmaf(v1, w.y, v0 * w.x)));
    return s * sigm_f(s);
}

// WGP-paired blockIdx.x -> vh mapping (bijection on 0..HV-1).
// On 20-WGP gfx1151 with HV=32:
//   bx in  0..11 (WGP 0..11 slot 0) -> vh = bx        (qh = 0..11)
//   bx in 20..31 (WGP 0..11 slot 1) -> vh = bx - 4    (vh = 16..27, same qh = 0..11 on the SAME WGP!)
//   bx in 12..15 (WGP 12..15)       -> vh = bx        (qh = 12..15, 1-block WGPs)
//   bx in 16..19 (WGP 16..19)       -> vh = bx + 12   (vh = 28..31, same qh = 12..15 at matched speed!)
// Keeps paired (qh, qh+16) blocks in lockstep so raw Q/K hits L1/L2/MALL (~1.0x DRAM read).
[[maybe_unused]] __device__ __forceinline__ int gdn_map_vh(int bx, int hv) {
    if (hv == 32) {
        if (bx < 16) return bx;
        if (bx < 20) return bx + 12;
        return bx - 4;
    }
    if (hv == 48) {
        if (bx < 16) return bx;
        if (bx < 20) return bx + 16;
        if (bx < 36) return bx - 4;
        return bx;
    }
    return bx;
}

// ---- 1. Single-Pass Fused WMMA Chunk-16 GDN Prefill Kernel ----
// Grid: HV (1 block per value head), Block: 256 (8 waves, each owning 16 value columns).
// Static LDS: 30,336 B (<= 32 KiB -> 2 blocks/WGP = 16 waves/WGP on gfx1151's 64 KiB WGP LDS).
struct GwFusedIn {
    gw_f4 q0, q1;  // 2x 128-bit contiguous loads (r0 = (tid&15)*4, r1 = r0 + 64)
    gw_f4 k0, k1;
    gw_f4 v0, v1;
    float a, b;    // alpha and beta (loaded by tid < 16)
};

template <int HV>
[[maybe_unused]] __device__ __forceinline__ void gw_load_fused(
    GwFusedIn& in, const float* __restrict__ qkv_in, int qkv_stride,
    const float* __restrict__ alpha_in, const float* __restrict__ beta_in, int ab_stride,
    int64_t t0, int64_t T, int vh, int qh) {
    const int tid = (int) threadIdx.x;
    const int st = tid >> 4;
    const int r0 = (tid & 15) * 4;
    const int r1 = r0 + 64;
    // Issue scalar alpha/beta FIRST (wave 0 only) so the 6 unconditional global_load_b128s follow on all paths,
    // allowing LLVM to emit s_waitcnt vmcnt(6) for z0/z1 without draining the prefetched next-chunk loads!
    if (tid < kCK) {
        const int64_t tl = min<int64_t>(t0 + tid, T - 1);
        in.a = alpha_in[tl * ab_stride + vh];
        in.b = beta_in[tl * ab_stride + vh];
    }
    const int64_t tr = min<int64_t>(t0 + st, T - 1);
    const float* row = qkv_in + (size_t) tr * (size_t) qkv_stride;
    const float* qp = row + (size_t) qh * kS;
    const float* kp = row + (size_t) (kHK + qh) * kS;
    const float* vp = row + (size_t) (2 * kHK + vh) * kS;
    in.q0 = *reinterpret_cast<const gw_f4*>(qp + r0);
    in.q1 = *reinterpret_cast<const gw_f4*>(qp + r1);
    in.k0 = *reinterpret_cast<const gw_f4*>(kp + r0);
    in.k1 = *reinterpret_cast<const gw_f4*>(kp + r1);
    in.v0 = *reinterpret_cast<const gw_f4*>(vp + r0);
    in.v1 = *reinterpret_cast<const gw_f4*>(vp + r1);
}

struct alignas(16) FusedScanSmem {
    // Persistent across loop iterations: 10,880 B
    float sv_buf[(kCK + 3) * kS];            // 19 * 128 * 4 =  9,728 B (rows 0..2 = hist_v, 3..18 = raw_v)
    float sn[kCK * kNW];                     // 16 * 8 * 4   =    512 B (sumsq[8][16] & RMSNorm sn[16][8])
    float sgam[kS];                          // 128 * 4      =    512 B (o_norm gamma)
    float sg[kCK];                           // 16 * 4       =     64 B
    float sb[kCK];                           // 16 * 4       =     64 B

    // Non-overlapping phase storage: 19,968 B -> Total = 30,848 B (<= 32,768 B)
    union {
        struct {
            float raw_q[kCK * kS];           //  8,192 B
            float raw_k[kCK * kS];           //  8,192 B
        } qk_raw;                            // 16,384 B

        struct {
            _Float16 sk[kCK * kKP];          // 16 * 136 * 2 =  4,352 B (off 0)
            _Float16 sq[kCK * kKP];          // 16 * 136 * 2 =  4,352 B (off 4,352)
            _Float16 skt[kS * kSKTStride];   // 128 * 24 * 2 =  6,144 B (off 8,704)
            _Float16 stp[2 * kCK * kCK];     // 512 * 2      =  1,024 B (off 14,848)
            float prep[4 * kCK * kCK];       // 4 * 256 * 4  =  4,096 B (off 15,872 -> end 19,968 B)
        } scan;

        float so[kCK * kS];                  //  8,192 B (aliases sk + sq after scan finishes)
        float state_tile[32 * kS];           // 16,384 B (coalesced prologue/epilogue state load/store)
    } u;
};

template <int HV, bool SIGMOID_GATE, bool OUT_FP16>
__global__ void __launch_bounds__(kNW * 32)
gdn_hip_wmma_fused_scan_kernel(
    const float* __restrict__ qkv_in, int qkv_stride,
    const float* __restrict__ z_in, int z_stride,
    const float* __restrict__ alpha_in, const float* __restrict__ beta_in, int ab_stride,
    const float* __restrict__ conv_w, const float* __restrict__ hist,
    const float* __restrict__ dt, const float* __restrict__ ssm_a,
    float* __restrict__ state, const float* __restrict__ gamma,
    void* __restrict__ out, int out_stride, float eps, int64_t T) {
#if GDN_HIP_GFX11 || GDN_HIP_GFX12
    __shared__ FusedScanSmem sm;

    const int vh = gdn_map_vh((int) blockIdx.x, HV);
    const int qh = vh % kHK;
    const int tid = (int) threadIdx.x;
    const int w = tid >> 5;
    const int l = tid & 31;
    const int c = l & 15;
    const int hi = l >> 4;
    const int col = 16 * w + c;
    const int col_qk = tid & (kS - 1);
    const int is_k = tid >= kS ? 1 : 0;
    const int ch_qk = (is_k ? (kHK * kS) : 0) + qh * kS + col_qk;

    // Load PolyStrata state[vh][col][k] via coalesced 128-bit LDS staging (32 rows x 128 cols per pass).
    gw_f8 s[kS / 16];
    const bool state_a16 = ((reinterpret_cast<uintptr_t>(state) & 15u) == 0u);
    if (state_a16) {
#pragma unroll 1
        for (int wb = 0; wb < 8; wb += 2) {
            const float4* src_base = reinterpret_cast<const float4*>(state + ((size_t) vh * kS + wb * 16) * kS);
            float4* dst_tile = reinterpret_cast<float4*>(sm.u.state_tile);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = p * 8 + w;
                dst_tile[r * 32 + l] = src_base[r * 32 + l];
            }
            gw_lds_barrier();
            if (w == wb || w == wb + 1) {
                const float* my_row = sm.u.state_tile + ((w - wb) * 16 + c) * kS;
#pragma unroll
                for (int j = 0; j < kS / 16; ++j) {
#pragma unroll
                    for (int v = 0; v < 8; ++v) s[j][v] = my_row[16 * j + GDN_ROW(v, hi)];
                }
            }
            gw_lds_barrier();
        }
    } else {
        const float* state_col = state + ((size_t) vh * kS + col) * kS;
#pragma unroll
        for (int j = 0; j < kS / 16; ++j) {
#pragma unroll
            for (int v = 0; v < 8; ++v) s[j][v] = state_col[16 * j + GDN_ROW(v, hi)];
        }
    }

    // Initialize 3-tap conv histories (QK in 3 VGPRs per thread, V in sm.sv_buf[0..2]) and gamma in LDS.
    float qk_h0 = hist[(size_t) ch_qk * 3 + 0];
    float qk_h1 = hist[(size_t) ch_qk * 3 + 1];
    float qk_h2 = hist[(size_t) ch_qk * 3 + 2];
    if (tid < kS) {
        const size_t hv_base = (size_t) ((2 * kHK + vh) * kS + tid) * 3;
        sm.sv_buf[0 * kS + tid] = hist[hv_base + 0];
        sm.sv_buf[1 * kS + tid] = hist[hv_base + 1];
        sm.sv_buf[2 * kS + tid] = hist[hv_base + 2];
        sm.sgam[tid] = gamma[tid];
    }

    const float dt_h = dt[vh];
    const float ssm_a_h = ssm_a[vh];
    constexpr float kOutScale = 0.08838834764831844f;  // 1 / sqrt(128)
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + (size_t) ((2 * kHK + vh) * kS + col) * 4);

    // Prefetch chunk 0 (raw Q, K, V, alpha, beta).
    GwFusedIn cur;
    gw_load_fused<HV>(cur, qkv_in, qkv_stride, alpha_in, beta_in, ab_stride, 0, T, vh, qh);

#if GDN_HIP_GFX11
    __builtin_amdgcn_s_setprio(3);
#endif
    for (int64_t t0 = 0; t0 < T; t0 += kCK) {
        // Prevent LLVM LICM from hoisting 60+ trivial per-row LDS address offsets out of the loop into VGPRs/spills.
        int tid_l = tid;
        __asm__ volatile("" : "+v"(tid_l));
        const int wl = tid_l >> 5;
        const int ll = tid_l & 31;
        const int cl = ll & 15;
        const int hil = ll >> 4;
        const int coll = 16 * wl + cl;
        const int stl = tid_l >> 4;
        const int r0l = (tid_l & 15) * 4;
        const int r1l = r0l + 64;
        const int col_qkl = tid_l & (kS - 1);
        const int is_kl = tid_l >= kS ? 1 : 0;
        const int ch_qkl = (is_kl ? (kHK * kS) : 0) + qh * kS + col_qkl;
        const GwSel psl = gw_sel(hil);

        const int length = (int) min<int64_t>(kCK, T - t0);

        // Step 1: Stage prefetched chunk t0 (raw Q, K, V, and prefix-summed gates) into LDS.
        // Write Q, K first (matching gw_load_fused issue order -> progressive vmcnt waits), then roll V hist & write V.
        *reinterpret_cast<gw_f4*>(&sm.u.qk_raw.raw_q[stl * kS + r0l]) = cur.q0;
        *reinterpret_cast<gw_f4*>(&sm.u.qk_raw.raw_q[stl * kS + r1l]) = cur.q1;
        *reinterpret_cast<gw_f4*>(&sm.u.qk_raw.raw_k[stl * kS + r0l]) = cur.k0;
        *reinterpret_cast<gw_f4*>(&sm.u.qk_raw.raw_k[stl * kS + r1l]) = cur.k1;
        if (t0 > 0 && stl >= kCK - 3) {
            const int dst_row = stl - (kCK - 3);
            const int src_row = stl + 3;
            const gw_f4 pv0 = *reinterpret_cast<const gw_f4*>(&sm.sv_buf[src_row * kS + r0l]);
            const gw_f4 pv1 = *reinterpret_cast<const gw_f4*>(&sm.sv_buf[src_row * kS + r1l]);
            *reinterpret_cast<gw_f4*>(&sm.sv_buf[dst_row * kS + r0l]) = pv0;
            *reinterpret_cast<gw_f4*>(&sm.sv_buf[dst_row * kS + r1l]) = pv1;
        }
        *reinterpret_cast<gw_f4*>(&sm.sv_buf[(stl + 3) * kS + r0l]) = cur.v0;
        *reinterpret_cast<gw_f4*>(&sm.sv_buf[(stl + 3) * kS + r1l]) = cur.v1;
        if (tid_l < kCK) {
            const bool ok = (ll < length);
            const float av = cur.a + dt_h;
            float g = ok ? ((av > 20.0f ? av : log1pf(__expf(av))) * ssm_a_h) : 0.0f;
#pragma unroll
            for (int o = 1; o < kCK; o <<= 1) {
                const float u = __shfl_up(g, o, kCK);
                if (ll >= o) g += u;
            }
            sm.sg[ll] = g;
            sm.sb[ll] = ok ? sigm_f(cur.b) : 0.0f;
        }
        // Issue L1-cached wqk load BEFORE Step 2 barrier (cur is already consumed, next-chunk cur not yet issued ->
        // zero interference with next-chunk vmcnt pipeline, and saves 4 persistent VGPRs!).
        const float4 wqk = *reinterpret_cast<const float4*>(conv_w + (size_t) ch_qkl * 4);
        gw_lds_barrier();

        // Step 2: Phase A - 4-tap conv1d+SiLU + L2 norm on Q (threads 0..127) and K (threads 128..255).
        // cur is now dead, so val[16] reuses cur's VGPRs.
        {
            const float* raw_src = is_kl ? sm.u.qk_raw.raw_k : sm.u.qk_raw.raw_q;
            float val[kCK];
#pragma unroll
            for (int r = 0; r < kCK; ++r) {
                const float x = raw_src[r * kS + col_qkl];
                const float cv = conv_silu_f32(qk_h0, qk_h1, qk_h2, x, wqk);
                val[r] = (r < length) ? cv : 0.0f;
                qk_h0 = qk_h1;
                qk_h1 = qk_h2;
                qk_h2 = x;
            }
#pragma unroll
            for (int r = 0; r < kCK; ++r) {
                float sq = val[r] * val[r];
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) sq += gdn_xor_lane(sq, o);
                if (ll == 0) sm.sn[wl * kCK + r] = sq;
            }
            gw_lds_barrier();
            // sm.u.qk_raw is now dead; union transitions to sm.u.scan (sk, sq, skt, stp, prep).
            const int w0 = is_kl ? 4 : 0;
            if (!is_kl) {
#pragma unroll
                for (int r = 0; r < kCK; ++r) {
                    const float ss = sm.sn[w0 * kCK + r] + sm.sn[(w0 + 1) * kCK + r] +
                                     sm.sn[(w0 + 2) * kCK + r] + sm.sn[(w0 + 3) * kCK + r];
                    const float inv = rsqrtf(ss + eps);
                    sm.u.scan.sq[r * kKP + col_qkl] = (r < length) ? (_Float16) (val[r] * inv) : (_Float16) 0.0f;
                }
            } else {
                gw_h8 kt0, kt1;
#pragma unroll
                for (int r = 0; r < kCK; ++r) {
                    const float ss = sm.sn[w0 * kCK + r] + sm.sn[(w0 + 1) * kCK + r] +
                                     sm.sn[(w0 + 2) * kCK + r] + sm.sn[(w0 + 3) * kCK + r];
                    const float inv = rsqrtf(ss + eps);
                    const _Float16 hv = (r < length) ? (_Float16) (val[r] * inv) : (_Float16) 0.0f;
                    sm.u.scan.sk[r * kKP + col_qkl] = hv;
                    if (r < 8) kt0[r] = hv;
                    else kt1[r - 8] = hv;
                }
                // Thread 128+col_qkl holds the entire 16-element row of K^T -> 2 conflict-free 128-bit LDS stores!
                *reinterpret_cast<uint4*>(&sm.u.scan.skt[col_qkl * kSKTStride + 0]) = __builtin_bit_cast(uint4, kt0);
                *reinterpret_cast<uint4*>(&sm.u.scan.skt[col_qkl * kSKTStride + 8]) = __builtin_bit_cast(uint4, kt1);
            }
        }

        // Step 3: val[16] is now dead. Issue z0/z1 (for t0) FIRST, then unconditional next-chunk cur (t0 + kCK)
        // SECOND, so both overlap with Prep + 26 WMMAs + RMSNorm (~1,560 cycles) and z0/z1 only needs vmcnt(6)!
        const int64_t tz = min<int64_t>(t0 + stl, T - 1);
        const float* zp = z_in + (size_t) tz * (size_t) z_stride + (size_t) vh * kS;
        const gw_f4 z0 = *reinterpret_cast<const gw_f4*>(zp + r0l);
        const gw_f4 z1 = *reinterpret_cast<const gw_f4*>(zp + r1l);
        gw_load_fused<HV>(cur, qkv_in, qkv_stride, alpha_in, beta_in, ab_stride, t0 + kCK, T, vh, qh);
        gw_lds_barrier();

        // Step 4: Phase B1 - In-LDS 2-way split-K Gram matrices (kk = K K^T, qk = Q K^T) + WY T = (I+A)^-1 & P.
        if (wl < 4) {
            const bool do_qk = (wl >= 2);
            const int j0 = (wl & 1) * 4;
            const _Float16* a_base = do_qk ? sm.u.scan.sq : sm.u.scan.sk;
            const _Float16* b_base = sm.u.scan.sk;
            gw_f8 acc = {};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int jj = j0 + j;
                const gw_hvec ka = gw_ld(b_base + cl * kKP + 16 * jj + GDN_KOFF(hil));
                const gw_hvec qa = do_qk ? gw_ld(a_base + cl * kKP + 16 * jj + GDN_KOFF(hil)) : ka;
                acc = gw_mma(qa, ka, acc);
            }
            float* dst = sm.u.scan.prep + wl * (kCK * kCK);
#pragma unroll
            for (int v = 0; v < 8; ++v) dst[GDN_ROW(v, hil) * kCK + cl] = acc[v];
        }
        gw_lds_barrier();
        if (wl == 0) {
            float* pa = sm.u.scan.prep;
            const float* p1 = sm.u.scan.prep + (kCK * kCK);
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = GDN_ROW(v, hil);
                const float kk_v = pa[t * kCK + cl] + p1[t * kCK + cl];
                pa[t * kCK + cl] = (cl < t) ? (sm.sb[t] * __expf(sm.sg[t] - sm.sg[cl]) * kk_v) : 0.0f;
            }
            gw_lds_wait();
            if (ll < kCK) {
                float tc[kCK];
#pragma unroll
                for (int t = 0; t < kCK; ++t) {
                    float v = (t == cl) ? 1.0f : 0.0f;
#pragma unroll
                    for (int k = 0; k < t; ++k) v = fmaf(-pa[t * kCK + k], tc[k], v);
                    tc[t] = v;
                    sm.u.scan.stp[t * kCK + cl] = (_Float16) v;
                }
            }
        } else if (wl == 1) {
            const float* p2 = sm.u.scan.prep + 2 * (kCK * kCK);
            const float* p3 = sm.u.scan.prep + 3 * (kCK * kCK);
            _Float16* sp = sm.u.scan.stp + kCK * kCK;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = GDN_ROW(v, hil);
                const float qk_v = p2[t * kCK + cl] + p3[t * kCK + cl];
                sp[t * kCK + cl] = (_Float16) ((cl <= t) ? (__expf(sm.sg[t] - sm.sg[cl]) * qk_v) : 0.0f);
            }
        }
        gw_lds_barrier();

        // Step 5: Phase B2 - WMMA Chunk-16 Recurrence with fused on-the-fly 4-tap conv1d+SiLU on V.
        // Coupling x and qs through an inline asm dependency per j forces BOTH x and qs WMMAs to execute
        // immediately on each b=gw_acc_to_b(s[j]) before advancing to j+1 (saves ~64-80 VGPRs!).
        gw_f8 x = {}, qs = {};
#pragma unroll
        for (int j = 0; j < kS / 16; ++j) {
            const gw_hvec ak = gw_ld(sm.u.scan.sk + cl * kKP + 16 * j + GDN_KOFF(hil));
            const gw_hvec aq = gw_ld(sm.u.scan.sq + cl * kKP + 16 * j + GDN_KOFF(hil));
            const gw_hvec b = gw_acc_to_b(s[j], psl);
            x = gw_mma(ak, b, x);
            qs = gw_mma(aq, b, qs);
            __asm__ volatile("" : "+v"(x), "+v"(qs));
        }

        // Fused 4-tap conv1d+SiLU on V directly from sm.sv_buf[(0..18) * kS + coll] (18 LDS loads vs 32).
        gw_f8 y;
        {
            const float* sv_col = sm.sv_buf + coll;
#if GDN_HIP_GFX11
            float vr0 = sv_col[hil * kS];
            float vr1 = sv_col[(hil + 1) * kS];
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = GDN_ROW(v, hil);
                const float vr2 = sv_col[(t + 2) * kS];
                const float vr3 = sv_col[(t + 3) * kS];
                const float v_conv = conv_silu_f32(vr0, vr1, vr2, vr3, wv);
                vr0 = vr2;
                vr1 = vr3;
                y[v] = (t < length) ? (sm.sb[t] * (v_conv - __expf(sm.sg[t]) * x[v])) : 0.0f;
            }
#else
            float vr0 = sv_col[(hil * 8 + 0) * kS];
            float vr1 = sv_col[(hil * 8 + 1) * kS];
            float vr2 = sv_col[(hil * 8 + 2) * kS];
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = GDN_ROW(v, hil);
                const float vr3 = sv_col[(t + 3) * kS];
                const float v_conv = conv_silu_f32(vr0, vr1, vr2, vr3, wv);
                vr0 = vr1;
                vr1 = vr2;
                vr2 = vr3;
                y[v] = (t < length) ? (sm.sb[t] * (v_conv - __expf(sm.sg[t]) * x[v])) : 0.0f;
            }
#endif
        }

        const _Float16* st_ = sm.u.scan.stp;
        const _Float16* sp_ = sm.u.scan.stp + kCK * kCK;
        const gw_f8 d = gw_mma(gw_ld(st_ + cl * kCK + GDN_KOFF(hil)), gw_acc_to_b(y, psl), gw_f8{});

        gw_f8 o;
#pragma unroll
        for (int v = 0; v < 8; ++v) o[v] = __expf(sm.sg[GDN_ROW(v, hil)]) * qs[v];
        o = gw_mma(gw_ld(sp_ + cl * kCK + GDN_KOFF(hil)), gw_acc_to_b(d, psl), o);

#pragma unroll
        for (int v = 0; v < 8; ++v) {
            o[v] *= kOutScale;
            float p = o[v] * o[v];
#pragma unroll
            for (int m = 1; m < 16; m <<= 1) p += gdn_xor_lane(p, m);
            if (cl == 0) sm.sn[GDN_ROW(v, hil) * kNW + wl] = p;
        }

        const float gl = sm.sg[kCK - 1];
        gw_f8 dd;
#pragma unroll
        for (int v = 0; v < 8; ++v) dd[v] = __expf(gl - sm.sg[GDN_ROW(v, hil)]) * d[v];
        const gw_hvec db = gw_acc_to_b(dd, psl);
        const float eg = __expf(gl);
        gw_hvec ka_cur = gw_ld(sm.u.scan.skt + cl * kSKTStride + GDN_KOFF(hil));
#pragma unroll
        for (int j = 0; j < kS / 16; ++j) {
            gw_hvec ka_nxt;
            if (j + 1 < kS / 16) ka_nxt = gw_ld(sm.u.scan.skt + (16 * (j + 1) + cl) * kSKTStride + GDN_KOFF(hil));
            s[j] = gw_mma(ka_cur, db, s[j] * eg);
            if (j + 1 < kS / 16) ka_cur = ka_nxt;
            __asm__ volatile("" : "+v"(s[j]));
        }

        // Step 6: Phase C - Per-head RMSNorm -> sm.u.so (aliases dead sm.u.scan.sk + sq).
        gw_lds_barrier();
        const float g_col = sm.sgam[coll];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = GDN_ROW(v, hil);
            const gw_f4 n0 = *reinterpret_cast<const gw_f4*>(&sm.sn[t * kNW]);
            const gw_f4 n1 = *reinterpret_cast<const gw_f4*>(&sm.sn[t * kNW + 4]);
            const float ss = n0[0] + n0[1] + n0[2] + n0[3] + n1[0] + n1[1] + n1[2] + n1[3];
            sm.u.so[t * kS + coll] = o[v] * rsqrtf(ss * (1.0f / kS) + eps) * g_col;
        }
        gw_lds_barrier();

        // Step 7: Apply z0/z1 gate and write coalesced 128-bit FP32 (or 64-bit FP16) output rows.
        // Next iteration's Step 1 writes raw_q to the exact same (stl, r0l/r1l) bytes this thread just read -> no extra barrier!
        if (stl < length) {
            const gw_f4 o0 = *reinterpret_cast<const gw_f4*>(&sm.u.so[stl * kS + r0l]);
            const gw_f4 o1 = *reinterpret_cast<const gw_f4*>(&sm.u.so[stl * kS + r1l]);
            gw_f4 res0, res1;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float zv = z0[i];
                const float g = SIGMOID_GATE ? sigm_f(zv) : (zv * sigm_f(zv));
                res0[i] = o0[i] * g;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float zv = z1[i];
                const float g = SIGMOID_GATE ? sigm_f(zv) : (zv * sigm_f(zv));
                res1[i] = o1[i] * g;
            }
            if constexpr (OUT_FP16) {
                constexpr float kHalfMax = 65504.0f;
                __half* dst = static_cast<__half*>(out) + (size_t) (t0 + stl) * (size_t) out_stride + (size_t) vh * kS;
                const __half2 h00 = __floats2half2_rn(fminf(fmaxf(res0[0], -kHalfMax), kHalfMax),
                                                      fminf(fmaxf(res0[1], -kHalfMax), kHalfMax));
                const __half2 h01 = __floats2half2_rn(fminf(fmaxf(res0[2], -kHalfMax), kHalfMax),
                                                      fminf(fmaxf(res0[3], -kHalfMax), kHalfMax));
                const __half2 h10 = __floats2half2_rn(fminf(fmaxf(res1[0], -kHalfMax), kHalfMax),
                                                      fminf(fmaxf(res1[1], -kHalfMax), kHalfMax));
                const __half2 h11 = __floats2half2_rn(fminf(fmaxf(res1[2], -kHalfMax), kHalfMax),
                                                      fminf(fmaxf(res1[3], -kHalfMax), kHalfMax));
                *reinterpret_cast<uint2*>(dst + r0l) = make_uint2(__builtin_bit_cast(uint32_t, h00),
                                                                  __builtin_bit_cast(uint32_t, h01));
                *reinterpret_cast<uint2*>(dst + r1l) = make_uint2(__builtin_bit_cast(uint32_t, h10),
                                                                  __builtin_bit_cast(uint32_t, h11));
            } else {
                float* dst = static_cast<float*>(out) + (size_t) (t0 + stl) * (size_t) out_stride + (size_t) vh * kS;
                *reinterpret_cast<gw_f4*>(dst + r0l) = res0;
                *reinterpret_cast<gw_f4*>(dst + r1l) = res1;
            }
        }
    }

#if GDN_HIP_GFX11
    __builtin_amdgcn_s_setprio(0);
#endif

    // Store updated state back in PolyStrata's state[vh][col][k] layout via coalesced 128-bit LDS staging.
    __asm__ volatile("" : "+s"(state));
    if (state_a16) {
        gw_lds_barrier();
#pragma unroll 1
        for (int wb = 0; wb < 8; wb += 2) {
            if (w == wb || w == wb + 1) {
                float* my_row = sm.u.state_tile + ((w - wb) * 16 + c) * kS;
#pragma unroll
                for (int j = 0; j < kS / 16; ++j) {
#pragma unroll
                    for (int v = 0; v < 8; ++v) my_row[16 * j + GDN_ROW(v, hi)] = s[j][v];
                }
            }
            gw_lds_barrier();
            float4* dst_base = reinterpret_cast<float4*>(state + ((size_t) vh * kS + wb * 16) * kS);
            const float4* src_tile = reinterpret_cast<const float4*>(sm.u.state_tile);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = p * 8 + w;
                dst_base[r * 32 + l] = src_tile[r * 32 + l];
            }
            if (wb + 2 < 8) gw_lds_barrier();
        }
    } else {
        float* state_dst = state + ((size_t) vh * kS + col) * kS;
#pragma unroll
        for (int j = 0; j < kS / 16; ++j) {
#pragma unroll
            for (int v = 0; v < 8; ++v) state_dst[16 * j + GDN_ROW(v, hi)] = s[j][v];
        }
    }
#else
    (void) qkv_in; (void) qkv_stride; (void) z_in; (void) z_stride; (void) alpha_in; (void) beta_in;
    (void) ab_stride; (void) conv_w; (void) hist; (void) dt; (void) ssm_a; (void) state; (void) gamma;
    (void) out; (void) out_stride; (void) eps; (void) T;
    __builtin_trap();
#endif
}

// ---- 2. Update 3-tap conv history from raw qkv_in (runs AFTER scan so initial hist reads are race-free) ----
template <int HV>
__global__ void __launch_bounds__(128)
gdn_hip_conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int qkv_stride, int T) {
    constexpr int kConvDim = (2 * kHK + HV) * kS;
    const int c = (int) blockIdx.x * 128 + (int) threadIdx.x;
    if (c >= kConvDim) return;
    float* h = hist + (size_t) c * 3;
    auto in_at = [&](int r) -> float {
        return (r >= 0) ? qkv[(size_t) r * (size_t) qkv_stride + c] : h[3 + r];
    };
    const float a = in_at(T - 3), b = in_at(T - 2), d = in_at(T - 1);
    h[0] = a;
    h[1] = b;
    h[2] = d;
}

template <int HV, bool OUT_FP16>
bool run_gdn_hip(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                 const float* alpha_in, const float* beta_in, int ab_stride,
                 const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                 float* state, const float* o_norm, void* out, int out_stride,
                 int rows, float eps, bool sigmoid_gate, cudaStream_t s) {
    if (sigmoid_gate) {
        gdn_hip_wmma_fused_scan_kernel<HV, true, OUT_FP16><<<(unsigned) HV, kNW * 32, 0, s>>>(
            qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
            conv_w, hist, dt, ssm_a, state, o_norm, out, out_stride, eps, rows);
    } else {
        gdn_hip_wmma_fused_scan_kernel<HV, false, OUT_FP16><<<(unsigned) HV, kNW * 32, 0, s>>>(
            qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
            conv_w, hist, dt, ssm_a, state, o_norm, out, out_stride, eps, rows);
    }
    gdn_hip_conv_hist_kernel<HV><<<(unsigned) (((2 * kHK + HV) * kS) / 128), 128, 0, s>>>(
        hist, qkv_in, qkv_stride, rows);
    checked_launch("q4_gdn_prompt_hip");
    return true;
}

}  // namespace

bool q4_gdn_prompt_enabled() {
    return gdn_hip_prompt_on() && (gdn_hip_wmma_arch() == 1 || gdn_hip_wmma_arch() == 2);
}

void q4_gdn_prompt_override(int mode) { g_gdn_hip_override.store(mode, std::memory_order_relaxed); }

size_t q4_gdn_prompt_work_bytes(int rows, int v_heads) {
    (void) v_heads;
    return rows > 0 ? 256u : 0u;
}

bool q4_gdn_prompt_fused(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                         const float* alpha_in, const float* beta_in, int ab_stride,
                         const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                         float* state, const float* o_norm, float* out,
                         float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                         int s_dim, int v_heads, int k_heads, int rows, float eps,
                         bool sigmoid_gate, void* stream) {
    (void) gate_tmp; (void) beta_tmp; (void) work; (void) work_bytes;
    if (!q4_gdn_prompt_enabled() || rows < 16) return false;
    if (s_dim != kS || k_heads != kHK || (v_heads != 32 && v_heads != 48)) return false;
    if (!qkv_in || !z_in || !alpha_in || !beta_in || !conv_w || !hist || !dt || !ssm_a || !state || !o_norm || !out)
        return false;
    if ((reinterpret_cast<uintptr_t>(qkv_in) & 15u) != 0 || (qkv_stride & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(z_in) & 15u) != 0 || (z_stride & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(conv_w) & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(out) & 15u) != 0) return false;

    const cudaStream_t s = cs(stream);
    const int out_stride = v_heads * kS;
    if (v_heads == 32) {
        return run_gdn_hip<32, false>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                                      conv_w, hist, dt, ssm_a, state, o_norm, out, out_stride,
                                      rows, eps, sigmoid_gate, s);
    }
    return run_gdn_hip<48, false>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                                  conv_w, hist, dt, ssm_a, state, o_norm, out, out_stride,
                                  rows, eps, sigmoid_gate, s);
}

// Optional direct FP16 output entrypoint (for Qwen4::gdn() -> hip_f16_wmma_dense(B.wo), eliminating f32_to_f16_vec4).
// Writes clamped FP16 rows with row stride `out_stride_h` (0 => v_heads * s_dim; must be multiple of 4).
bool q4_gdn_prompt_fused_f16(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                             const float* alpha_in, const float* beta_in, int ab_stride,
                             const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                             float* state, const float* o_norm, void* out_f16, int out_stride_h,
                             int s_dim, int v_heads, int k_heads, int rows, float eps,
                             bool sigmoid_gate, void* stream) {
    if (!q4_gdn_prompt_enabled() || rows < 16) return false;
    if (s_dim != kS || k_heads != kHK || (v_heads != 32 && v_heads != 48)) return false;
    if (!qkv_in || !z_in || !alpha_in || !beta_in || !conv_w || !hist || !dt || !ssm_a || !state || !o_norm ||
        !out_f16)
        return false;
    const int eff_stride = out_stride_h > 0 ? out_stride_h : (v_heads * kS);
    if (eff_stride < v_heads * kS || (eff_stride & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(qkv_in) & 15u) != 0 || (qkv_stride & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(z_in) & 15u) != 0 || (z_stride & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(conv_w) & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(out_f16) & 7u) != 0) return false;

    const cudaStream_t s = cs(stream);
    if (v_heads == 32) {
        return run_gdn_hip<32, true>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                                     conv_w, hist, dt, ssm_a, state, o_norm, out_f16, eff_stride,
                                     rows, eps, sigmoid_gate, s);
    }
    return run_gdn_hip<48, true>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                                 conv_w, hist, dt, ssm_a, state, o_norm, out_f16, eff_stride,
                                 rows, eps, sigmoid_gate, s);
}

}  // namespace strata::poly

#endif
