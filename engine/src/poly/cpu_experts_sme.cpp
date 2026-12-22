// src/poly/cpu_experts_sme.cpp - Parallel NEON dequant-to-FP16 + cached Accelerate BNNS FP16 SME2 MatMul
// for concurrent GPU + CPU MoE prefill on Apple Silicon.
#if defined(STRATA_HAS_METAL_SME)

#include "cpu_experts_sme.hpp"

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include "strata/quant/dequant.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"

#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace strata::poly {
namespace {

namespace Q = strata::quant;
using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// 16 x 4 uint16_t sign-flip table (128 bytes total, fits in 2 L1D cache lines).
// Bit j of nibble flips sign bit (0x8000) of FP16 lane j, matching kmask_iq2xs = {1,2,4,8,16,32,64,128}.
alignas(16) constexpr uint16_t kSignMask16_4[16][4] = {
    {0x0000, 0x0000, 0x0000, 0x0000}, {0x8000, 0x0000, 0x0000, 0x0000},
    {0x0000, 0x8000, 0x0000, 0x0000}, {0x8000, 0x8000, 0x0000, 0x0000},
    {0x0000, 0x0000, 0x8000, 0x0000}, {0x8000, 0x0000, 0x8000, 0x0000},
    {0x0000, 0x8000, 0x8000, 0x0000}, {0x8000, 0x8000, 0x8000, 0x0000},
    {0x0000, 0x0000, 0x0000, 0x8000}, {0x8000, 0x0000, 0x0000, 0x8000},
    {0x0000, 0x8000, 0x0000, 0x8000}, {0x8000, 0x8000, 0x0000, 0x8000},
    {0x0000, 0x0000, 0x8000, 0x8000}, {0x8000, 0x0000, 0x8000, 0x8000},
    {0x0000, 0x8000, 0x8000, 0x8000}, {0x8000, 0x8000, 0x8000, 0x8000},
};

// Exact match to strata::quant::ue4m3_formula() in src/quant/internal.hpp.
inline float ue4m3_formula(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    const float raw = exp == 0 ? std::ldexp((float) man, -9) : std::ldexp(1.0f + (float) man / 8.0f, exp - 7);
    return raw * 0.5f;
}

// 8 KB LUT (256 scale codes x 16 E2M1 nibbles -> exact FP16 lo/hi bytes) for 1-instruction vqtbl1q_u8 NVFP4 dequant.
struct Nvfp4F16Lut {
    alignas(16) uint8_t lo[256][16];
    alignas(16) uint8_t hi[256][16];
    Nvfp4F16Lut() {
        for (int s = 0; s < 256; ++s) {
            const float d = ue4m3_formula(static_cast<uint8_t>(s));
            for (int n = 0; n < 16; ++n) {
                const __fp16 h = static_cast<__fp16>(static_cast<float>(kvalues_mxfp4[n]) * d);
                uint16_t bits = 0;
                std::memcpy(&bits, &h, 2);
                lo[s][n] = static_cast<uint8_t>(bits & 0xFFu);
                hi[s][n] = static_cast<uint8_t>(bits >> 8);
            }
        }
    }
};
const Nvfp4F16Lut g_nvfp4_f16_lut;

inline uint16_t load_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline float f16_to_f32(uint16_t h) {
    return Q::fp16_to_fp32(h);
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

inline void store_s8x16_scaled_f16(int8x16_t q, float scale, __fp16* dst) {
    const int16x8_t q_lo = vmovl_s8(vget_low_s8(q));
    const int16x8_t q_hi = vmovl_s8(vget_high_s8(q));
    const float32x4_t f0 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q_lo))), scale);
    const float32x4_t f1 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q_lo))), scale);
    const float32x4_t f2 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q_hi))), scale);
    const float32x4_t f3 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q_hi))), scale);
    vst1q_f16(dst + 0, vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1)));
    vst1q_f16(dst + 8, vcombine_f16(vcvt_f16_f32(f2), vcvt_f16_f32(f3)));
}

inline void store_u8x16_fma_f16(uint8x16_t q, float scale, float neg_min, __fp16* dst) {
    const float32x4_t vm = vdupq_n_f32(neg_min);
    const uint16x8_t q_lo = vmovl_u8(vget_low_u8(q));
    const uint16x8_t q_hi = vmovl_u8(vget_high_u8(q));
    const float32x4_t f0 = vfmaq_n_f32(vm, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q_lo))), scale);
    const float32x4_t f1 = vfmaq_n_f32(vm, vcvtq_f32_u32(vmovl_u16(vget_high_u16(q_lo))), scale);
    const float32x4_t f2 = vfmaq_n_f32(vm, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q_hi))), scale);
    const float32x4_t f3 = vfmaq_n_f32(vm, vcvtq_f32_u32(vmovl_u16(vget_high_u16(q_hi))), scale);
    vst1q_f16(dst + 0, vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1)));
    vst1q_f16(dst + 8, vcombine_f16(vcvt_f16_f32(f2), vcvt_f16_f32(f3)));
}

inline void store_u8x8_signed_f16(uint8x8_t g8, float dl, uint8_t signs, __fp16* dst) {
    const uint16x8_t g16 = vmovl_u8(g8);
    const float32x4_t f0 = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16))), dl);
    const float32x4_t f1 = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16))), dl);
    const float16x8_t h = vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1));
    const uint16x8_t sm = vcombine_u16(vld1_u16(kSignMask16_4[signs & 0xF]), vld1_u16(kSignMask16_4[signs >> 4]));
    vst1q_f16(dst, vreinterpretq_f16_u16(veorq_u16(vreinterpretq_u16_f16(h), sm)));
}

inline void store_u8x16_pair(uint8_t* dst, uint8x16_t lo, uint8x16_t hi) {
    const uint8x16x2_t pair = {{lo, hi}};
    vst2q_u8(dst, pair);
}

// ---- Fast NEON row dequantizers (bit-identical to half(strata::quant::dequant_row(...))) ----

void dequant_row_q2_0_f16(const uint8_t* __restrict__ src, __fp16* __restrict__ dst, int cols) {
    const int nb = cols / QK2_0;
    const uint8x16_t mask3 = vdupq_n_u8(3);
    const float32x4_t coeffs = {-1.0f, 0.0f, 1.0f, 2.0f};
    const uint8_t* p = src;
    uint8_t* out_u8 = reinterpret_cast<uint8_t*>(dst);
    for (int i = 0; i < nb; ++i, p += sizeof(block_q2_0), out_u8 += QK2_0 * 2) {
        const float d = f16_to_f32(load_u16(p));
        const float16x4_t hv = vcvt_f16_f32(vmulq_n_f32(coeffs, d));
        const uint8x8_t hb = vreinterpret_u8_f16(hv);
        const uint8x8_t lo8 = vuzp1_u8(hb, hb);
        const uint8x8_t hi8 = vuzp2_u8(hb, hb);
        const uint8x16_t tbl_lo = vcombine_u8(lo8, lo8);
        const uint8x16_t tbl_hi = vcombine_u8(hi8, hi8);

        const uint8x16_t raw = vld1q_u8(p + 2);
        const uint8x16_t q0 = vandq_u8(raw, mask3);
        const uint8x16_t q1 = vandq_u8(vshrq_n_u8(raw, 2), mask3);
        const uint8x16_t q2 = vandq_u8(vshrq_n_u8(raw, 4), mask3);
        const uint8x16_t q3 = vshrq_n_u8(raw, 6);

        const uint16x8_t a0 = vreinterpretq_u16_u8(vzip1q_u8(q0, q1));
        const uint16x8_t a1 = vreinterpretq_u16_u8(vzip2q_u8(q0, q1));
        const uint16x8_t b0 = vreinterpretq_u16_u8(vzip1q_u8(q2, q3));
        const uint16x8_t b1 = vreinterpretq_u16_u8(vzip2q_u8(q2, q3));

        const uint8x16_t w0 = vreinterpretq_u8_u16(vzip1q_u16(a0, b0));
        const uint8x16_t w1 = vreinterpretq_u8_u16(vzip2q_u16(a0, b0));
        const uint8x16_t w2 = vreinterpretq_u8_u16(vzip1q_u16(a1, b1));
        const uint8x16_t w3 = vreinterpretq_u8_u16(vzip2q_u16(a1, b1));

        store_u8x16_pair(out_u8 +  0, vqtbl1q_u8(tbl_lo, w0), vqtbl1q_u8(tbl_hi, w0));
        store_u8x16_pair(out_u8 + 32, vqtbl1q_u8(tbl_lo, w1), vqtbl1q_u8(tbl_hi, w1));
        store_u8x16_pair(out_u8 + 64, vqtbl1q_u8(tbl_lo, w2), vqtbl1q_u8(tbl_hi, w2));
        store_u8x16_pair(out_u8 + 96, vqtbl1q_u8(tbl_lo, w3), vqtbl1q_u8(tbl_hi, w3));
    }
}

void dequant_row_nvfp4_f16(const uint8_t* __restrict__ src, __fp16* __restrict__ dst, int cols) {
    const int nb = cols / QK_NVFP4;
    const uint8x8_t mask0f = vdup_n_u8(0x0F);
    const uint8_t* p = src;
    uint8_t* out_u8 = reinterpret_cast<uint8_t*>(dst);
    for (int i = 0; i < nb; ++i, p += sizeof(block_nvfp4), out_u8 += QK_NVFP4 * 2) {
        const uint8_t* ds = p;
        const uint8_t* qs = p + 4;
        for (int s = 0; s < 4; ++s) {
            const uint8x8_t raw = vld1_u8(qs + s * 8);
            const uint8x16_t nibs = vcombine_u8(vand_u8(raw, mask0f), vshr_n_u8(raw, 4));
            const uint8x16_t tlo = vld1q_u8(g_nvfp4_f16_lut.lo[ds[s]]);
            const uint8x16_t thi = vld1q_u8(g_nvfp4_f16_lut.hi[ds[s]]);
            store_u8x16_pair(out_u8 + s * 32, vqtbl1q_u8(tlo, nibs), vqtbl1q_u8(thi, nibs));
        }
    }
}

void dequant_row_q8_0_f16(const uint8_t* __restrict__ src, __fp16* __restrict__ dst, int cols) {
    const int nb = cols / QK8_0;
    const uint8_t* p = src;
    __fp16* out = dst;
    for (int i = 0; i < nb; ++i, p += sizeof(block_q8_0), out += QK8_0) {
        const float d = f16_to_f32(load_u16(p));
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
        store_s8x16_scaled_f16(vld1q_s8(qs +  0), d, out +  0);
        store_s8x16_scaled_f16(vld1q_s8(qs + 16), d, out + 16);
    }
}

void dequant_row_q4_K_f16(const uint8_t* __restrict__ src, __fp16* __restrict__ dst, int cols) {
    const int nb = cols / QK_K;
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const uint8_t* p = src;
    __fp16* out = dst;
    for (int i = 0; i < nb; ++i, p += sizeof(block_q4_K)) {
        const float d = f16_to_f32(load_u16(p + 0));
        const float dmin = f16_to_f32(load_u16(p + 2));
        const uint8_t* scales = p + 4;
        const uint8_t* q = p + 16;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64, q += 32, is += 2) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            const float d1 = d * sc, nm1 = -(dmin * m);
            get_scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * sc, nm2 = -(dmin * m);
            const uint8x16_t q0 = vld1q_u8(q + 0);
            const uint8x16_t q1 = vld1q_u8(q + 16);
            store_u8x16_fma_f16(vandq_u8(q0, mask0f), d1, nm1, out +  0);
            store_u8x16_fma_f16(vandq_u8(q1, mask0f), d1, nm1, out + 16);
            store_u8x16_fma_f16(vshrq_n_u8(q0, 4),    d2, nm2, out + 32);
            store_u8x16_fma_f16(vshrq_n_u8(q1, 4),    d2, nm2, out + 48);
            out += 64;
        }
    }
}

void dequant_row_q5_K_f16(const uint8_t* __restrict__ src, __fp16* __restrict__ dst, int cols) {
    const int nb = cols / QK_K;
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const uint8x16_t v16 = vdupq_n_u8(16);
    const uint8_t* p = src;
    __fp16* out = dst;
    for (int i = 0; i < nb; ++i, p += sizeof(block_q5_K)) {
        const float d = f16_to_f32(load_u16(p + 0));
        const float dmin = f16_to_f32(load_u16(p + 2));
        const uint8_t* scales = p + 4;
        const uint8_t* qh = p + 16;
        const uint8_t* ql = p + 48;
        const uint8x16_t qh0 = vld1q_u8(qh + 0);
        const uint8x16_t qh1 = vld1q_u8(qh + 16);
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64, ql += 32, is += 2, u1 <<= 2, u2 <<= 2) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            const float d1 = d * sc, nm1 = -(dmin * m);
            get_scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * sc, nm2 = -(dmin * m);
            const uint8x16_t vu1 = vdupq_n_u8(u1);
            const uint8x16_t vu2 = vdupq_n_u8(u2);
            const uint8x16_t ql0 = vld1q_u8(ql + 0);
            const uint8x16_t ql1 = vld1q_u8(ql + 16);
            const uint8x16_t l0 = vaddq_u8(vandq_u8(ql0, mask0f), vandq_u8(vtstq_u8(qh0, vu1), v16));
            const uint8x16_t l1 = vaddq_u8(vandq_u8(ql1, mask0f), vandq_u8(vtstq_u8(qh1, vu1), v16));
            const uint8x16_t h0 = vaddq_u8(vshrq_n_u8(ql0, 4),    vandq_u8(vtstq_u8(qh0, vu2), v16));
            const uint8x16_t h1 = vaddq_u8(vshrq_n_u8(ql1, 4),    vandq_u8(vtstq_u8(qh1, vu2), v16));
            store_u8x16_fma_f16(l0, d1, nm1, out +  0);
            store_u8x16_fma_f16(l1, d1, nm1, out + 16);
            store_u8x16_fma_f16(h0, d2, nm2, out + 32);
            store_u8x16_fma_f16(h1, d2, nm2, out + 48);
            out += 64;
        }
    }
}

void dequant_row_q6_K_f16(const uint8_t* __restrict__ src, __fp16* __restrict__ dst, int cols) {
    const int nb = cols / QK_K;
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const uint8x16_t mask03 = vdupq_n_u8(0x03);
    const int8x16_t v32 = vdupq_n_s8(32);
    const uint8_t* p = src;
    __fp16* out = dst;
    for (int i = 0; i < nb; ++i, p += sizeof(block_q6_K)) {
        const uint8_t* ql = p + 0;
        const uint8_t* qh = p + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
        const float d = f16_to_f32(load_u16(p + 208));
        for (int n = 0; n < QK_K; n += 128, ql += 64, qh += 32, sc += 8, out += 128) {
            for (int is = 0; is < 2; ++is) {
                const int off = is * 16;
                const uint8x16_t ql0 = vld1q_u8(ql + off);
                const uint8x16_t ql1 = vld1q_u8(ql + 32 + off);
                const uint8x16_t qhv = vld1q_u8(qh + off);
                const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask0f), vshlq_n_u8(vandq_u8(qhv, mask03), 4))), v32);
                const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), mask03), 4))), v32);
                const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4),    vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), mask03), 4))), v32);
                const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4),    vshlq_n_u8(vshrq_n_u8(qhv, 6), 4))), v32);
                store_s8x16_scaled_f16(q1, d * sc[is + 0], out + off +  0);
                store_s8x16_scaled_f16(q2, d * sc[is + 2], out + off + 32);
                store_s8x16_scaled_f16(q3, d * sc[is + 4], out + off + 64);
                store_s8x16_scaled_f16(q4, d * sc[is + 6], out + off + 96);
            }
        }
    }
}

void dequant_row_iq2_xxs_f16(const uint8_t* __restrict__ src, __fp16* __restrict__ dst, int cols) {
    const int nb = cols / QK_K;
    const uint8_t* p = src;
    __fp16* out = dst;
    for (int i = 0; i < nb; ++i, p += sizeof(block_iq2_xxs)) {
        const float d = f16_to_f32(load_u16(p));
        const uint8_t* qs = p + 2;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32, qs += 8) {
            uint32_t aux32[2];
            std::memcpy(aux32, qs, 8);
            const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(aux32);
            const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = reinterpret_cast<const uint8_t*>(iq2xxs_grid + aux8[l]);
                const uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                store_u8x8_signed_f16(vld1_u8(grid), db, signs, out);
                out += 8;
            }
        }
    }
}

void dequant_row_iq2_xs_f16(const uint8_t* __restrict__ src, __fp16* __restrict__ dst, int cols) {
    const int nb = cols / QK_K;
    const uint8_t* p = src;
    __fp16* out = dst;
    for (int i = 0; i < nb; ++i, p += sizeof(block_iq2_xs)) {
        const float d = f16_to_f32(load_u16(p));
        const uint8_t* qs = p + 2;
        const uint8_t* scales = p + 66;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32, qs += 8) {
            const float db0 = d * (0.5f + (scales[ib32] & 0xF)) * 0.25f;
            const float db1 = d * (0.5f + (scales[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint16_t qv = load_u16(qs + 2 * l);
                const uint8_t* grid = reinterpret_cast<const uint8_t*>(iq2xs_grid + (qv & 511));
                const uint8_t signs = ksigns_iq2xs[qv >> 9];
                store_u8x8_signed_f16(vld1_u8(grid), l < 2 ? db0 : db1, signs, out);
                out += 8;
            }
        }
    }
}

void dequant_row_iq2_s_f16(const uint8_t* __restrict__ src, __fp16* __restrict__ dst, int cols) {
    const int nb = cols / QK_K;
    const uint8_t* p = src;
    __fp16* out = dst;
    for (int i = 0; i < nb; ++i, p += sizeof(block_iq2_s)) {
        const float d = f16_to_f32(load_u16(p));
        const uint8_t* qs = p + 2;
        const uint8_t* signs = qs + QK_K / 8;
        const uint8_t* qh = p + 66;
        const uint8_t* scales = p + 74;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32, qs += 4, signs += 4) {
            const float db0 = d * (0.5f + (scales[ib32] & 0xF)) * 0.25f;
            const float db1 = d * (0.5f + (scales[ib32] >> 4)) * 0.25f;
            const uint32_t h = qh[ib32];
            store_u8x8_signed_f16(vld1_u8(reinterpret_cast<const uint8_t*>(iq2s_grid + (qs[0] | ((h << 8) & 0x300u)))), db0, signs[0], out +  0);
            store_u8x8_signed_f16(vld1_u8(reinterpret_cast<const uint8_t*>(iq2s_grid + (qs[1] | ((h << 6) & 0x300u)))), db0, signs[1], out +  8);
            store_u8x8_signed_f16(vld1_u8(reinterpret_cast<const uint8_t*>(iq2s_grid + (qs[2] | ((h << 4) & 0x300u)))), db1, signs[2], out + 16);
            store_u8x8_signed_f16(vld1_u8(reinterpret_cast<const uint8_t*>(iq2s_grid + (qs[3] | ((h << 2) & 0x300u)))), db1, signs[3], out + 24);
            out += 32;
        }
    }
}

void dequant_row_iq3_xxs_f16(const uint8_t* __restrict__ src, __fp16* __restrict__ dst, int cols) {
    const int nb = cols / QK_K;
    const uint8_t* p = src;
    __fp16* out = dst;
    for (int i = 0; i < nb; ++i, p += sizeof(block_iq3_xxs)) {
        const float d = f16_to_f32(load_u16(p));
        const uint8_t* qs = p + 2;
        const uint8_t* scales_and_signs = qs + QK_K / 4;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32, qs += 8) {
            uint32_t aux32 = 0;
            std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(uint32_t));
            const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                const uint32_t g0 = iq3xxs_grid[qs[2 * l + 0]];
                const uint32_t g1 = iq3xxs_grid[qs[2 * l + 1]];
                const uint64_t g64 = static_cast<uint64_t>(g0) | (static_cast<uint64_t>(g1) << 32);
                store_u8x8_signed_f16(vreinterpret_u8_u64(vcreate_u64(g64)), db, signs, out);
                out += 8;
            }
        }
    }
}

void dequant_row_iq3_s_f16(const uint8_t* __restrict__ src, __fp16* __restrict__ dst, int cols) {
    const int nb = cols / QK_K;
    const uint8_t* p = src;
    __fp16* out = dst;
    for (int i = 0; i < nb; ++i, p += sizeof(block_iq3_s)) {
        const float d = f16_to_f32(load_u16(p));
        const uint8_t* qs = p + 2;
        const uint8_t* qh = p + 66;
        const uint8_t* signs = p + 74;
        const uint8_t* scales = p + 106;
        for (int ib64 = 0; ib64 < QK_K / 64; ++ib64, qh += 2) {
            const float db1 = d * (1 + 2 * (scales[ib64] & 0xF));
            const float db2 = d * (1 + 2 * (scales[ib64] >> 4));
            const uint32_t h0 = qh[0];
            for (int l = 0; l < 4; ++l) {
                const uint32_t g0 = iq3s_grid[qs[2 * l + 0] | ((h0 << (8 - 2 * l)) & 256u)];
                const uint32_t g1 = iq3s_grid[qs[2 * l + 1] | ((h0 << (7 - 2 * l)) & 256u)];
                const uint64_t g64 = static_cast<uint64_t>(g0) | (static_cast<uint64_t>(g1) << 32);
                store_u8x8_signed_f16(vreinterpret_u8_u64(vcreate_u64(g64)), db1, signs[l], out);
                out += 8;
            }
            qs += 8;
            signs += 4;
            const uint32_t h1 = qh[1];
            for (int l = 0; l < 4; ++l) {
                const uint32_t g0 = iq3s_grid[qs[2 * l + 0] | ((h1 << (8 - 2 * l)) & 256u)];
                const uint32_t g1 = iq3s_grid[qs[2 * l + 1] | ((h1 << (7 - 2 * l)) & 256u)];
                const uint64_t g64 = static_cast<uint64_t>(g0) | (static_cast<uint64_t>(g1) << 32);
                store_u8x8_signed_f16(vreinterpret_u8_u64(vcreate_u64(g64)), db2, signs[l], out);
                out += 8;
            }
            qs += 8;
            signs += 4;
        }
    }
}

void dequant_row_iq1_s_f16(const uint8_t* __restrict__ src, __fp16* __restrict__ dst, int cols) {
    const int nb = cols / QK_K;
    const uint8_t* p = src;
    __fp16* out = dst;
    for (int i = 0; i < nb; ++i, p += sizeof(block_iq1_s)) {
        const float d = f16_to_f32(load_u16(p));
        const uint8_t* qs = p + 2;
        const uint8_t* qh = p + 34;
        for (int ib = 0; ib < QK_K / 32; ++ib, qs += 4) {
            const uint16_t h = load_u16(qh + 2 * ib);
            const float dl = d * (2 * ((h >> 12) & 7) + 1);
            const float delta = (h & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
            const float32x4_t vdelta = vdupq_n_f32(delta);
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = qs[l] | (((h >> (3 * l)) & 7u) << 8);
                const int8x8_t g8 = vld1_s8(reinterpret_cast<const int8_t*>(iq1s_grid + idx));
                const int16x8_t g16 = vmovl_s8(g8);
                const float32x4_t f0 = vmulq_n_f32(vaddq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(g16))), vdelta), dl);
                const float32x4_t f1 = vmulq_n_f32(vaddq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(g16))), vdelta), dl);
                vst1q_f16(out, vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1)));
                out += 8;
            }
        }
    }
}

void dequant_row_iq4_nl_f16(const uint8_t* __restrict__ src, __fp16* __restrict__ dst, int cols) {
    const int nb = cols / QK4_NL;
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t ktab = vld1q_s8(kvalues_iq4nl);
    const uint8_t* p = src;
    __fp16* out = dst;
    for (int i = 0; i < nb; ++i, p += sizeof(block_iq4_nl), out += QK4_NL) {
        const float d = f16_to_f32(load_u16(p));
        const uint8x16_t raw = vld1q_u8(p + 2);
        store_s8x16_scaled_f16(vqtbl1q_s8(ktab, vandq_u8(raw, mask0f)), d, out +  0);
        store_s8x16_scaled_f16(vqtbl1q_s8(ktab, vshrq_n_u8(raw, 4)),    d, out + 16);
    }
}

void dequant_row_iq4_xs_f16(const uint8_t* __restrict__ src, __fp16* __restrict__ dst, int cols) {
    const int nb = cols / QK_K;
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t ktab = vld1q_s8(kvalues_iq4nl);
    const uint8_t* p = src;
    __fp16* out = dst;
    for (int i = 0; i < nb; ++i, p += sizeof(block_iq4_xs)) {
        const float d = f16_to_f32(load_u16(p + 0));
        const uint16_t scales_h = load_u16(p + 2);
        const uint8_t* scales_l = p + 4;
        const uint8_t* qs = p + 8;
        for (int ib = 0; ib < QK_K / 32; ++ib, qs += 16, out += 32) {
            const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * (ls - 32);
            const uint8x16_t raw = vld1q_u8(qs);
            store_s8x16_scaled_f16(vqtbl1q_s8(ktab, vandq_u8(raw, mask0f)), dl, out +  0);
            store_s8x16_scaled_f16(vqtbl1q_s8(ktab, vshrq_n_u8(raw, 4)),    dl, out + 16);
        }
    }
}

void f32_to_f16_row(const float* __restrict__ src, __fp16* __restrict__ dst, int cols) {
    int j = 0;
    for (; j + 8 <= cols; j += 8) {
        const float32x4_t f0 = vld1q_f32(src + j + 0);
        const float32x4_t f1 = vld1q_f32(src + j + 4);
        vst1q_f16(dst + j, vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1)));
    }
    for (; j < cols; ++j) dst[j] = static_cast<__fp16>(src[j]);
}

void f16_to_f32_row(const __fp16* __restrict__ src, float* __restrict__ dst, int cols) {
    int j = 0;
    for (; j + 8 <= cols; j += 8) {
        const float16x8_t h = vld1q_f16(src + j);
        vst1q_f32(dst + j + 0, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + j + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
    for (; j + 4 <= cols; j += 4) {
        vst1q_f32(dst + j, vcvt_f32_f16(vld1_f16(src + j)));
    }
    for (; j < cols; ++j) dst[j] = static_cast<float>(src[j]);
}

void bf16_to_f16_row(const uint8_t* __restrict__ src, __fp16* __restrict__ dst, int cols) {
    const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
    int j = 0;
    for (; j + 8 <= cols; j += 8) {
        const uint16x8_t b = vld1q_u16(s + j);
        const float32x4_t f0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(b)), 16));
        const float32x4_t f1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(b)), 16));
        vst1q_f16(dst + j, vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1)));
    }
    for (; j < cols; ++j) dst[j] = static_cast<__fp16>(Q::f32_from_bits(static_cast<uint32_t>(s[j]) << 16));
}

void dequant_chunk_f16(int quant_type, const void* src, size_t row_bytes, __fp16* dst, int r0, int r1, int cols) {
    const uint8_t* base = static_cast<const uint8_t*>(src);
    const Q::Type qt = static_cast<Q::Type>(quant_type);
    switch (qt) {
        case Q::Type::Q2_0:
            for (int r = r0; r < r1; ++r) dequant_row_q2_0_f16(base + (size_t) r * row_bytes, dst + (size_t) r * cols, cols);
            return;
        case Q::Type::NVFP4:
            for (int r = r0; r < r1; ++r) dequant_row_nvfp4_f16(base + (size_t) r * row_bytes, dst + (size_t) r * cols, cols);
            return;
        case Q::Type::Q8_0:
            for (int r = r0; r < r1; ++r) dequant_row_q8_0_f16(base + (size_t) r * row_bytes, dst + (size_t) r * cols, cols);
            return;
        case Q::Type::Q4_K:
            for (int r = r0; r < r1; ++r) dequant_row_q4_K_f16(base + (size_t) r * row_bytes, dst + (size_t) r * cols, cols);
            return;
        case Q::Type::Q5_K:
            for (int r = r0; r < r1; ++r) dequant_row_q5_K_f16(base + (size_t) r * row_bytes, dst + (size_t) r * cols, cols);
            return;
        case Q::Type::Q6_K:
            for (int r = r0; r < r1; ++r) dequant_row_q6_K_f16(base + (size_t) r * row_bytes, dst + (size_t) r * cols, cols);
            return;
        case Q::Type::IQ2_XXS:
            for (int r = r0; r < r1; ++r) dequant_row_iq2_xxs_f16(base + (size_t) r * row_bytes, dst + (size_t) r * cols, cols);
            return;
        case Q::Type::IQ2_XS:
            for (int r = r0; r < r1; ++r) dequant_row_iq2_xs_f16(base + (size_t) r * row_bytes, dst + (size_t) r * cols, cols);
            return;
        case Q::Type::IQ2_S:
            for (int r = r0; r < r1; ++r) dequant_row_iq2_s_f16(base + (size_t) r * row_bytes, dst + (size_t) r * cols, cols);
            return;
        case Q::Type::IQ3_XXS:
            for (int r = r0; r < r1; ++r) dequant_row_iq3_xxs_f16(base + (size_t) r * row_bytes, dst + (size_t) r * cols, cols);
            return;
        case Q::Type::IQ3_S:
            for (int r = r0; r < r1; ++r) dequant_row_iq3_s_f16(base + (size_t) r * row_bytes, dst + (size_t) r * cols, cols);
            return;
        case Q::Type::IQ1_S:
            for (int r = r0; r < r1; ++r) dequant_row_iq1_s_f16(base + (size_t) r * row_bytes, dst + (size_t) r * cols, cols);
            return;
        case Q::Type::IQ4_NL:
            for (int r = r0; r < r1; ++r) dequant_row_iq4_nl_f16(base + (size_t) r * row_bytes, dst + (size_t) r * cols, cols);
            return;
        case Q::Type::IQ4_XS:
            for (int r = r0; r < r1; ++r) dequant_row_iq4_xs_f16(base + (size_t) r * row_bytes, dst + (size_t) r * cols, cols);
            return;
        case Q::Type::F16:
            for (int r = r0; r < r1; ++r) std::memcpy(dst + (size_t) r * cols, base + (size_t) r * row_bytes, (size_t) cols * 2);
            return;
        case Q::Type::F32:
            for (int r = r0; r < r1; ++r) f32_to_f16_row(reinterpret_cast<const float*>(base + (size_t) r * row_bytes), dst + (size_t) r * cols, cols);
            return;
        case Q::Type::BF16:
            for (int r = r0; r < r1; ++r) bf16_to_f16_row(base + (size_t) r * row_bytes, dst + (size_t) r * cols, cols);
            return;
        default: {
            thread_local std::vector<float> tmp;
            if ((int) tmp.size() < cols) tmp.resize((size_t) cols);
            for (int r = r0; r < r1; ++r) {
                Q::dequant_row(qt, base + (size_t) r * row_bytes, tmp.data(), cols);
                f32_to_f16_row(tmp.data(), dst + (size_t) r * cols, cols);
            }
            return;
        }
    }
}

void dequant_chunk_f32(int quant_type, const void* src, size_t row_bytes, float* dst, int r0, int r1, int cols) {
    const uint8_t* base = static_cast<const uint8_t*>(src);
    const Q::Type qt = static_cast<Q::Type>(quant_type);
    if (qt == Q::Type::F32) {
        for (int r = r0; r < r1; ++r) std::memcpy(dst + (size_t) r * cols, base + (size_t) r * row_bytes, (size_t) cols * 4);
    } else if (qt == Q::Type::F16) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* s = base + (size_t) r * row_bytes;
            float* d = dst + (size_t) r * cols;
            for (int j = 0; j < cols; ++j) d[j] = f16_to_f32(load_u16(s + 2 * j));
        }
    } else if (qt == Q::Type::BF16) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* s = base + (size_t) r * row_bytes;
            float* d = dst + (size_t) r * cols;
            for (int j = 0; j < cols; ++j) d[j] = Q::f32_from_bits(static_cast<uint32_t>(load_u16(s + 2 * j)) << 16);
        }
    } else {
        for (int r = r0; r < r1; ++r) {
            Q::dequant_row(qt, base + (size_t) r * row_bytes, dst + (size_t) r * cols, cols);
        }
    }
}

void dequant_rows_f32(int quant_type, const void* src, size_t row_bytes, float* dst, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return;
    constexpr int kChunkRows = 64;
    if (rows <= kChunkRows) {
        dequant_chunk_f32(quant_type, src, row_bytes, dst, 0, rows, cols);
        return;
    }
    struct Ctx {
        int quant_type;
        const void* src;
        size_t row_bytes;
        float* dst;
        int rows;
        int cols;
    } ctx{quant_type, src, row_bytes, dst, rows, cols};
    const size_t n_chunks = (static_cast<size_t>(rows) + kChunkRows - 1) / kChunkRows;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply_f(n_chunks, q, &ctx, [](void* p, size_t chunk) {
        const auto* c = static_cast<const Ctx*>(p);
        const int r0 = static_cast<int>(chunk) * kChunkRows;
        const int r1 = std::min(c->rows, r0 + kChunkRows);
        dequant_chunk_f32(c->quant_type, c->src, c->row_bytes, c->dst, r0, r1, c->cols);
    });
}

constexpr int kMaxBucket = 512;

inline int pick_m_bucket(int m) noexcept {
    static constexpr int kBuckets[] = {16, 32, 48, 64, 96, 128, 192, 256, 384, 512};
    for (int b : kBuckets) {
        if (m <= b) return b;
    }
    return kMaxBucket;
}

template <class T>
struct AlignedBuf {
    T* ptr = nullptr;
    size_t cap = 0;
    ~AlignedBuf() { std::free(ptr); }
    AlignedBuf() = default;
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;

    T* ensure(size_t count) {
        if (count <= cap) return ptr;
        std::free(ptr);
        ptr = nullptr;
        cap = 0;
        const size_t bytes = std::max<size_t>(64, count * sizeof(T));
        void* p = nullptr;
        if (posix_memalign(&p, 64, bytes) != 0 || !p) throw std::bad_alloc();
        ptr = static_cast<T*>(p);
        cap = count;
        return ptr;
    }
};

struct MatMulKey {
    int m, n, k;
    bool operator==(const MatMulKey& o) const = default;
};

struct MatMulKeyHash {
    size_t operator()(const MatMulKey& k) const noexcept {
        size_t h = std::hash<int>{}(k.m);
        h ^= std::hash<int>{}(k.n) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.k) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

template <class InT, class OutT>
void apply_activation_rows(const InT* gu, OutT* a_out, int m_rows, int n_ff,
                           float gate_scale, float up_scale,
                           float limit, bool gelu, float situ_beta, float situ_lb) {
    const auto do_range = [&](int r0, int r1) {
        const auto to_out = [](float h) -> OutT {
            if constexpr (std::is_same_v<OutT, __fp16>) h = std::clamp(h, -65504.0f, 65504.0f);
            return static_cast<OutT>(h);
        };
        const size_t ff = static_cast<size_t>(n_ff);
        const size_t ff2 = 2 * ff;
        if (situ_beta > 0.0f) {
            const bool has_lb = situ_lb > 0.0f;
            for (int r = r0; r < r1; ++r) {
                const InT* gr = gu + static_cast<size_t>(r) * ff2;
                const InT* ur = gr + ff;
                OutT* ar = a_out + static_cast<size_t>(r) * ff;
                for (int c = 0; c < n_ff; ++c) {
                    const float gv = static_cast<float>(gr[c]) * gate_scale;
                    float u = static_cast<float>(ur[c]) * up_scale;
                    if (has_lb) u = situ_lb * std::tanh(u / situ_lb);
                    const float h = situ_beta * std::tanh(gv / situ_beta) * (1.0f / (1.0f + std::exp(-gv))) * u;
                    ar[c] = to_out(h);
                }
            }
        } else if (gelu) {
            for (int r = r0; r < r1; ++r) {
                const InT* gr = gu + static_cast<size_t>(r) * ff2;
                const InT* ur = gr + ff;
                OutT* ar = a_out + static_cast<size_t>(r) * ff;
                for (int c = 0; c < n_ff; ++c) {
                    const float g = static_cast<float>(gr[c]) * gate_scale;
                    const float u = static_cast<float>(ur[c]) * up_scale;
                    const float h = 0.5f * g * (1.0f + std::tanh(0.7978845608028654f * g * (1.0f + 0.044715f * g * g))) * u;
                    ar[c] = to_out(h);
                }
            }
        } else {
            for (int r = r0; r < r1; ++r) {
                const InT* gr = gu + static_cast<size_t>(r) * ff2;
                const InT* ur = gr + ff;
                OutT* ar = a_out + static_cast<size_t>(r) * ff;
                for (int c = 0; c < n_ff; ++c) {
                    float g = static_cast<float>(gr[c]) * gate_scale;
                    float u = static_cast<float>(ur[c]) * up_scale;
                    g = std::min(g, limit);
                    u = std::clamp(u, -limit, limit);
                    const float h = (g / (1.0f + std::exp(-g))) * u;
                    ar[c] = to_out(h);
                }
            }
        }
    };

    if (m_rows < 32) {
        do_range(0, m_rows);
        return;
    }
    constexpr int kActChunk = 8;
    struct ActCtx {
        const decltype(do_range)* fn;
        int m_rows;
    } ctx{&do_range, m_rows};
    const size_t n_chunks = (static_cast<size_t>(m_rows) + kActChunk - 1) / kActChunk;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply_f(n_chunks, q, &ctx, [](void* p, size_t chunk) {
        const auto* c = static_cast<const ActCtx*>(p);
        const int r0 = static_cast<int>(chunk) * kActChunk;
        const int r1 = std::min(c->m_rows, r0 + kActChunk);
        (*c->fn)(r0, r1);
    });
}

}  // namespace

bool sme_can_dequant(int quant_type) noexcept {
    const Q::Type qt = static_cast<Q::Type>(quant_type);
    return qt == Q::Type::F32 || qt == Q::Type::F16 || qt == Q::Type::BF16 || Q::can_dequant(qt);
}

void dequant_rows_f16(int quant_type, const void* src, size_t row_bytes, __fp16* dst, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return;
    constexpr int kChunkRows = 64;
    if (rows <= kChunkRows) {
        dequant_chunk_f16(quant_type, src, row_bytes, dst, 0, rows, cols);
        return;
    }
    struct Ctx {
        int quant_type;
        const void* src;
        size_t row_bytes;
        __fp16* dst;
        int rows;
        int cols;
    } ctx{quant_type, src, row_bytes, dst, rows, cols};
    const size_t n_chunks = (static_cast<size_t>(rows) + kChunkRows - 1) / kChunkRows;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply_f(n_chunks, q, &ctx, [](void* p, size_t chunk) {
        const auto* c = static_cast<const Ctx*>(p);
        const int r0 = static_cast<int>(chunk) * kChunkRows;
        const int r1 = std::min(c->rows, r0 + kChunkRows);
        dequant_chunk_f16(c->quant_type, c->src, c->row_bytes, c->dst, r0, r1, c->cols);
    });
}

struct SmePrefillRunner::Impl {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    std::unordered_map<MatMulKey, BNNSFilter, MatMulKeyHash> filters;

    // Reusable 64-byte aligned FP16/FP32 scratch buffers (sized lazily on demand)
    AlignedBuf<__fp16> x_f16;
    AlignedBuf<__fp16> w_f16;
    AlignedBuf<__fp16> a_f16;

    // FP32 output buffers (shared by BNNS F16xF16->F32 and cblas_sgemm FP32 fallback) + lazy FP32 input scratch
    AlignedBuf<float> x_f32;
    AlignedBuf<float> w_f32;
    AlignedBuf<float> gu_f32;
    AlignedBuf<float> a_f32;
    AlignedBuf<float> y_f32;

    ~Impl() {
        for (auto& [k, f] : filters) {
            if (f) BNNSFilterDestroy(f);
        }
        filters.clear();
    }

    BNNSFilter get_filter(int m, int n, int k) {
        const MatMulKey key{m, n, k};
        if (auto it = filters.find(key); it != filters.end()) return it->second;

        BNNSLayerParametersBroadcastMatMul params{};
        params.alpha = 1.0f;
        params.beta = 0.0f;
        params.transA = false;
        params.transB = true;
        params.quadratic = false;
        params.a_is_weights = false;
        params.b_is_weights = false;

        // BNNSDataLayoutRowMajorMatrix: size[0] = cols, size[1] = rows, stride[0] = 1, stride[1] = cols.
        params.iA_desc.layout = BNNSDataLayoutRowMajorMatrix;
        params.iA_desc.size[0] = static_cast<size_t>(k);
        params.iA_desc.size[1] = static_cast<size_t>(m);
        params.iA_desc.stride[0] = 1;
        params.iA_desc.stride[1] = static_cast<size_t>(k);
        params.iA_desc.data_type = BNNSDataTypeFloat16;

        params.iB_desc.layout = BNNSDataLayoutRowMajorMatrix;
        params.iB_desc.size[0] = static_cast<size_t>(k);
        params.iB_desc.size[1] = static_cast<size_t>(n);
        params.iB_desc.stride[0] = 1;
        params.iB_desc.stride[1] = static_cast<size_t>(k);
        params.iB_desc.data_type = BNNSDataTypeFloat16;

        params.o_desc.layout = BNNSDataLayoutRowMajorMatrix;
        params.o_desc.size[0] = static_cast<size_t>(n);
        params.o_desc.size[1] = static_cast<size_t>(m);
        params.o_desc.stride[0] = 1;
        params.o_desc.stride[1] = static_cast<size_t>(n);
        // F16 x F16 -> F32 output avoids FP16 overflow on unscaled NVFP4 matmuls (>65504 before gate/up/down scales).
        params.o_desc.data_type = BNNSDataTypeFloat32;

        BNNSFilterParameters fp{};
        fp.n_threads = 4;

        BNNSFilter f = BNNSFilterCreateLayerBroadcastMatMul(&params, &fp);
        filters.emplace(key, f);
        return f;
    }

    bool matmul_f16(const __fp16* a, const __fp16* b, float* c, int m, int n, int k) {
        BNNSFilter f = get_filter(m, n, k);
        if (!f) return false;
        return BNNSFilterApplyTwoInput(f, a, b, c) == 0;
    }
#pragma clang diagnostic pop

    void run_job_fp32(const SmeExpertJob& job, const float* xn_f32, const __fp16* xn_f16,
                      int n_embd, int n_ff,
                      float limit, bool gelu, float situ_beta, float situ_lb,
                      float* out_cpu, SmeTimings* timings) {
        const int m = job.m_rows;
        const size_t embd = static_cast<size_t>(n_embd);
        const size_t ff = static_cast<size_t>(n_ff);
        const size_t ff2 = 2 * ff;

        float* X = x_f32.ensure(static_cast<size_t>(m) * embd);
        float* W = w_f32.ensure(std::max(ff2 * embd, embd * ff));
        float* GU = gu_f32.ensure(static_cast<size_t>(m) * ff2);
        float* A = a_f32.ensure(static_cast<size_t>(m) * ff);
        float* Y = y_f32.ensure(static_cast<size_t>(m) * embd);

        Clock::time_point t0;
        if (timings) t0 = Clock::now();
        if (xn_f16) {
            for (int r = 0; r < m; ++r) {
                f16_to_f32_row(xn_f16 + static_cast<size_t>(job.tok_rows[r]) * embd,
                               X + static_cast<size_t>(r) * embd, n_embd);
            }
        } else {
            for (int r = 0; r < m; ++r) {
                std::memcpy(X + static_cast<size_t>(r) * embd,
                            xn_f32 + static_cast<size_t>(job.tok_rows[r]) * embd,
                            embd * sizeof(float));
            }
        }
        if (timings) { timings->gather_ms += ms_since(t0); t0 = Clock::now(); }

        dequant_rows_f32(job.gu_type, job.w_gate, job.gu_row_bytes, W, n_ff, n_embd);
        dequant_rows_f32(job.u_type, job.w_up, job.u_row_bytes, W + ff * embd, n_ff, n_embd);
        if (timings) { timings->dequant_ms += ms_since(t0); t0 = Clock::now(); }

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    m, 2 * n_ff, n_embd,
                    1.0f, X, n_embd, W, n_embd, 0.0f, GU, 2 * n_ff);
        if (timings) { timings->matmul_ms += ms_since(t0); t0 = Clock::now(); }

        apply_activation_rows(GU, A, m, n_ff, job.gate_scale, job.up_scale, limit, gelu, situ_beta, situ_lb);
        if (timings) { timings->act_ms += ms_since(t0); t0 = Clock::now(); }

        dequant_rows_f32(job.d_type, job.w_down, job.d_row_bytes, W, n_embd, n_ff);
        if (timings) { timings->dequant_ms += ms_since(t0); t0 = Clock::now(); }

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    m, n_embd, n_ff,
                    1.0f, A, n_ff, W, n_ff, 0.0f, Y, n_embd);
        if (timings) { timings->matmul_ms += ms_since(t0); t0 = Clock::now(); }

        for (int r = 0; r < m; ++r) {
            const float scale = job.tok_weights[r] * job.down_scale;
            float* dst_row = out_cpu + static_cast<size_t>(job.tok_rows[r]) * embd;
            const float* src_row = Y + static_cast<size_t>(r) * embd;
            int j = 0;
            for (; j + 8 <= n_embd; j += 8) {
                float32x4_t d0 = vld1q_f32(dst_row + j);
                float32x4_t d1 = vld1q_f32(dst_row + j + 4);
                d0 = vfmaq_n_f32(d0, vld1q_f32(src_row + j), scale);
                d1 = vfmaq_n_f32(d1, vld1q_f32(src_row + j + 4), scale);
                vst1q_f32(dst_row + j, d0);
                vst1q_f32(dst_row + j + 4, d1);
            }
            for (; j < n_embd; ++j) dst_row[j] += scale * src_row[j];
        }
        if (timings) timings->scatter_ms += ms_since(t0);
    }

    void run_job_fp16(const SmeExpertJob& job, const float* xn_f32, const __fp16* xn_f16,
                      int n_embd, int n_ff,
                      float limit, bool gelu, float situ_beta, float situ_lb,
                      float* out_cpu, SmeTimings* timings) {
        const int m_total = job.m_rows;
        const size_t embd = static_cast<size_t>(n_embd);
        const size_t ff = static_cast<size_t>(n_ff);
        const size_t ff2 = 2 * ff;

        // Pre-verify BNNS filters exist for every chunk bucket; if any fails, fall back cleanly to FP32 cblas_sgemm.
        const int n_chunks = (m_total + kMaxBucket - 1) / kMaxBucket;
        int max_chunk_bucket = 0;
        size_t total_a_rows = 0;
        for (int c = 0; c < n_chunks; ++c) {
            const int mc = std::min(kMaxBucket, m_total - c * kMaxBucket);
            const int mb = pick_m_bucket(mc);
            if (!get_filter(mb, 2 * n_ff, n_embd) || !get_filter(mb, n_embd, n_ff)) {
                run_job_fp32(job, xn_f32, xn_f16, n_embd, n_ff, limit, gelu, situ_beta, situ_lb, out_cpu, timings);
                return;
            }
            max_chunk_bucket = std::max(max_chunk_bucket, mb);
            total_a_rows += static_cast<size_t>(mb);
        }

        __fp16* X = x_f16.ensure(static_cast<size_t>(max_chunk_bucket) * embd);
        __fp16* W = w_f16.ensure(std::max(ff2 * embd, embd * ff));
        float* GU = gu_f32.ensure(static_cast<size_t>(max_chunk_bucket) * ff2);
        __fp16* A = a_f16.ensure(total_a_rows * ff);
        float* Y = y_f32.ensure(static_cast<size_t>(max_chunk_bucket) * embd);

        Clock::time_point t0;

        // 1. Dequant gate + up once into W_f16 [2*n_ff x n_embd]
        if (timings) t0 = Clock::now();
        dequant_rows_f16(job.gu_type, job.w_gate, job.gu_row_bytes, W, n_ff, n_embd);
        dequant_rows_f16(job.u_type, job.w_up, job.u_row_bytes, W + ff * embd, n_ff, n_embd);
        if (timings) timings->dequant_ms += ms_since(t0);

        // 2. For each chunk of up to 512 rows: gather X -> BNNS gate_up MatMul -> FP32 activation into A_f16
        size_t a_row_off = 0;
        for (int c = 0; c < n_chunks; ++c) {
            const int off = c * kMaxBucket;
            const int mc = std::min(kMaxBucket, m_total - off);
            const int mb = pick_m_bucket(mc);

            if (timings) t0 = Clock::now();
            if (xn_f16) {
                for (int r = 0; r < mc; ++r) {
                    std::memcpy(X + static_cast<size_t>(r) * embd,
                                xn_f16 + static_cast<size_t>(job.tok_rows[off + r]) * embd,
                                embd * sizeof(__fp16));
                }
            } else {
                for (int r = 0; r < mc; ++r) {
                    f32_to_f16_row(xn_f32 + static_cast<size_t>(job.tok_rows[off + r]) * embd,
                                   X + static_cast<size_t>(r) * embd, n_embd);
                }
            }
            if (mb > mc) {
                std::memset(X + static_cast<size_t>(mc) * embd, 0,
                            static_cast<size_t>(mb - mc) * embd * sizeof(__fp16));
            }
            if (timings) { timings->gather_ms += ms_since(t0); t0 = Clock::now(); }

            if (!matmul_f16(X, W, GU, mb, 2 * n_ff, n_embd)) {
                run_job_fp32(job, xn_f32, xn_f16, n_embd, n_ff, limit, gelu, situ_beta, situ_lb, out_cpu, timings);
                return;
            }
            if (timings) { timings->matmul_ms += ms_since(t0); t0 = Clock::now(); }

            __fp16* A_chunk = A + a_row_off * ff;
            apply_activation_rows(GU, A_chunk, mc, n_ff, job.gate_scale, job.up_scale, limit, gelu, situ_beta, situ_lb);
            if (mb > mc) {
                std::memset(A_chunk + static_cast<size_t>(mc) * ff, 0,
                            static_cast<size_t>(mb - mc) * ff * sizeof(__fp16));
            }
            if (timings) timings->act_ms += ms_since(t0);
            a_row_off += static_cast<size_t>(mb);
        }

        // 3. Dequant down once into W_f16 [n_embd x n_ff]
        if (timings) t0 = Clock::now();
        dequant_rows_f16(job.d_type, job.w_down, job.d_row_bytes, W, n_embd, n_ff);
        if (timings) timings->dequant_ms += ms_since(t0);

        // 4. For each chunk: BNNS down MatMul -> NEON weighted scatter-accumulate into out_cpu
        a_row_off = 0;
        for (int c = 0; c < n_chunks; ++c) {
            const int off = c * kMaxBucket;
            const int mc = std::min(kMaxBucket, m_total - off);
            const int mb = pick_m_bucket(mc);

            if (timings) t0 = Clock::now();
            const __fp16* A_chunk = A + a_row_off * ff;
            if (!matmul_f16(A_chunk, W, Y, mb, n_embd, n_ff)) {
                // Chunk-local FP32 fallback so earlier chunks already scattered into out_cpu are never duplicated.
                float* Af = a_f32.ensure(static_cast<size_t>(mc) * ff);
                float* Wf = w_f32.ensure(embd * ff);
                for (size_t k = 0; k < static_cast<size_t>(mc) * ff; ++k) Af[k] = static_cast<float>(A_chunk[k]);
                for (size_t k = 0; k < embd * ff; ++k) Wf[k] = static_cast<float>(W[k]);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            mc, n_embd, n_ff,
                            1.0f, Af, n_ff, Wf, n_ff, 0.0f, Y, n_embd);
            }
            if (timings) { timings->matmul_ms += ms_since(t0); t0 = Clock::now(); }

            for (int r = 0; r < mc; ++r) {
                const float scale = job.tok_weights[off + r] * job.down_scale;
                float* dst_row = out_cpu + static_cast<size_t>(job.tok_rows[off + r]) * embd;
                const float* src_row = Y + static_cast<size_t>(r) * embd;
                int j = 0;
                for (; j + 8 <= n_embd; j += 8) {
                    float32x4_t d0 = vld1q_f32(dst_row + j);
                    float32x4_t d1 = vld1q_f32(dst_row + j + 4);
                    d0 = vfmaq_n_f32(d0, vld1q_f32(src_row + j), scale);
                    d1 = vfmaq_n_f32(d1, vld1q_f32(src_row + j + 4), scale);
                    vst1q_f32(dst_row + j, d0);
                    vst1q_f32(dst_row + j + 4, d1);
                }
                for (; j < n_embd; ++j) dst_row[j] += scale * src_row[j];
            }
            if (timings) timings->scatter_ms += ms_since(t0);
            a_row_off += static_cast<size_t>(mb);
        }
    }
};

SmePrefillRunner::SmePrefillRunner() : impl_(std::make_unique<Impl>()) {}
SmePrefillRunner::~SmePrefillRunner() = default;

void SmePrefillRunner::run_experts(const SmeExpertJob* jobs, int n_jobs,
                                   const float* xn_host, int n_tokens,
                                   int n_embd, int n_ff,
                                   float limit, bool gelu, float situ_beta, float situ_lb,
                                   float* out_cpu,
                                   bool force_fp32,
                                   SmeTimings* timings) {
    (void) n_tokens;
    if (!jobs || n_jobs <= 0 || !xn_host || !out_cpu || n_embd <= 0 || n_ff <= 0) return;
    for (int i = 0; i < n_jobs; ++i) {
        const SmeExpertJob& job = jobs[i];
        if (job.m_rows <= 0) continue;
        if (force_fp32) {
            impl_->run_job_fp32(job, xn_host, nullptr, n_embd, n_ff, limit, gelu, situ_beta, situ_lb, out_cpu, timings);
        } else {
            impl_->run_job_fp16(job, xn_host, nullptr, n_embd, n_ff, limit, gelu, situ_beta, situ_lb, out_cpu, timings);
        }
    }
}

void SmePrefillRunner::run_experts_f16(const SmeExpertJob* jobs, int n_jobs,
                                       const __fp16* xn_host_f16, int n_tokens,
                                       int n_embd, int n_ff,
                                       float limit, bool gelu, float situ_beta, float situ_lb,
                                       float* out_cpu,
                                       bool force_fp32,
                                       SmeTimings* timings) {
    (void) n_tokens;
    if (!jobs || n_jobs <= 0 || !xn_host_f16 || !out_cpu || n_embd <= 0 || n_ff <= 0) return;
    for (int i = 0; i < n_jobs; ++i) {
        const SmeExpertJob& job = jobs[i];
        if (job.m_rows <= 0) continue;
        if (force_fp32) {
            impl_->run_job_fp32(job, nullptr, xn_host_f16, n_embd, n_ff, limit, gelu, situ_beta, situ_lb, out_cpu, timings);
        } else {
            impl_->run_job_fp16(job, nullptr, xn_host_f16, n_embd, n_ff, limit, gelu, situ_beta, situ_lb, out_cpu, timings);
        }
    }
}

}  // namespace strata::poly

#endif  // defined(STRATA_HAS_METAL_SME)
