// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/quant/arm/dot_neon.cpp - the Neon contract: ggml-cpu's dot products + ARM64 NEON dotprod vector-accumulated
// and L1-prefetched optimizations for Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, and IQ3_XXS (DGX Spark GB10 & Apple Silicon).
// Compiled with the flags of cmake/backends/quant.cmake (armv8.2-a+dotprod+fp16+i8mm, no SVE).
#include "tier_common.hpp"

#include "../generic.hpp"
#include "../registry.hpp"
#include "strata/quant/dot.hpp"

namespace strata::quant {
namespace neon {

#include "arm_helpers.inc"
#include "arm_tables.inc"
#include "arm_dots.inc"

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)

// Vector-accumulated NEON dotprod Q4_K x Q8_K: eliminates 7 inner-loop vaddvq_s32 stalls per superblock (bit-exact).
void dot_q4_K_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const block_q4_K* STRATA_RESTRICT x = (const block_q4_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    static constexpr uint32_t kmask1 = 0x3f3f3f3f;
    static constexpr uint32_t kmask2 = 0x0f0f0f0f;
    static constexpr uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];

    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    const int32x4_t mzero = vdupq_n_s32(0);
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x[i + 2], 0, 0);
            __builtin_prefetch(&y[i + 2], 0, 0);
        }
        const float d = y[i].d * h2f(x[i].d);
        const float dmin = y[i].d * h2f(x[i].dmin);

        const int16x8_t q8sums = vpaddq_s16(vld1q_s16(y[i].bsums), vld1q_s16(y[i].bsums + 8));
        std::memcpy(utmp, x[i].scales, 12);

        uint32x2_t mins8 = {0, 0};
        mins8 = vset_lane_u32(utmp[1] & kmask1, mins8, 0);
        mins8 = vset_lane_u32(((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4), mins8, 1);
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[0] &= kmask1;

        const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
        const int32x4_t prod = vaddq_s32(vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
                                         vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)));
        sumf -= dmin * vaddvq_s32(prod);

        const uint8_t* scales = (const uint8_t*) utmp;
        const uint8_t* STRATA_RESTRICT q4 = x[i].qs;
        const int8_t*  STRATA_RESTRICT q8 = y[i].qs;

        int32x4_t vsum1 = mzero;
        int32x4_t vsum2 = mzero;
        for (int j = 0; j < QK_K / 64; ++j) {
            const uint8x16x2_t q4bits = vld1q_u8_x2(q4);
            q4 += 32;
            const int8x16x4_t q8b = vld1q_s8_x4(q8);
            q8 += 64;

            const int8x16_t q4l0 = vreinterpretq_s8_u8(vandq_u8(q4bits.val[0], m4b));
            const int8x16_t q4l1 = vreinterpretq_s8_u8(vandq_u8(q4bits.val[1], m4b));
            const int8x16_t q4h0 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.val[0], 4));
            const int8x16_t q4h1 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.val[1], 4));

            const int32x4_t p1 = vdotq_s32(vdotq_s32(mzero, q4l0, q8b.val[0]), q4l1, q8b.val[1]);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(mzero, q4h0, q8b.val[2]), q4h1, q8b.val[3]);
            vsum1 = vmlaq_n_s32(vsum1, p1, (int32_t) scales[2 * j + 0]);
            vsum2 = vmlaq_n_s32(vsum2, p2, (int32_t) scales[2 * j + 1]);
        }
        sumf += d * (float) (vaddvq_s32(vsum1) + vaddvq_s32(vsum2));
    }
    *s = sumf;
}

// Vector-accumulated NEON dotprod Q5_K x Q8_K (bit-exact).
void dot_q5_K_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const block_q5_K* STRATA_RESTRICT x = (const block_q5_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    static constexpr uint32_t kmask1 = 0x3f3f3f3f;
    static constexpr uint32_t kmask2 = 0x0f0f0f0f;
    static constexpr uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];

    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    const uint8x16_t mone = vdupq_n_u8(1);
    const uint8x16_t mtwo = vdupq_n_u8(2);
    const int32x4_t mzero = vdupq_n_s32(0);
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x[i + 2], 0, 0);
            __builtin_prefetch(&y[i + 2], 0, 0);
        }
        const float d = y[i].d * h2f(x[i].d);
        const float dmin = y[i].d * h2f(x[i].dmin);

        const int16x8_t q8sums = vpaddq_s16(vld1q_s16(y[i].bsums), vld1q_s16(y[i].bsums + 8));
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8x8_t mins8 = vld1_u8((const uint8_t*) utmp + 8);
        const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(mins8));
        const int32x4_t prod = vaddq_s32(vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
                                         vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)));
        const int32_t sumi_mins = vaddvq_s32(prod);

        const uint8_t* scales = (const uint8_t*) utmp;
        const uint8_t* STRATA_RESTRICT q5 = x[i].qs;
        const int8_t*  STRATA_RESTRICT q8 = y[i].qs;
        uint8x16x2_t qhbits = vld1q_u8_x2(x[i].qh);

        int32x4_t vsum1 = mzero;
        int32x4_t vsum2 = mzero;
        for (int j = 0; j < QK_K / 64; ++j) {
            const uint8x16x2_t q5bits = vld1q_u8_x2(q5);
            q5 += 32;
            const int8x16x4_t q8b = vld1q_s8_x4(q8);
            q8 += 64;

            const uint8x16_t h0 = vshlq_n_u8(vandq_u8(mone, qhbits.val[0]), 4);
            const uint8x16_t h1 = vshlq_n_u8(vandq_u8(mone, qhbits.val[1]), 4);
            const uint8x16_t h2 = vshlq_n_u8(vandq_u8(mtwo, qhbits.val[0]), 3);
            const uint8x16_t h3 = vshlq_n_u8(vandq_u8(mtwo, qhbits.val[1]), 3);
            qhbits.val[0] = vshrq_n_u8(qhbits.val[0], 2);
            qhbits.val[1] = vshrq_n_u8(qhbits.val[1], 2);

            const int8x16_t q5_0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.val[0], m4b), h0));
            const int8x16_t q5_1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.val[1], m4b), h1));
            const int8x16_t q5_2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.val[0], 4), h2));
            const int8x16_t q5_3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.val[1], 4), h3));

            const int32x4_t p1 = vdotq_s32(vdotq_s32(mzero, q5_0, q8b.val[0]), q5_1, q8b.val[1]);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(mzero, q5_2, q8b.val[2]), q5_3, q8b.val[3]);
            vsum1 = vmlaq_n_s32(vsum1, p1, (int32_t) scales[2 * j + 0]);
            vsum2 = vmlaq_n_s32(vsum2, p2, (int32_t) scales[2 * j + 1]);
        }
        const int32_t sumi = vaddvq_s32(vaddq_s32(vsum1, vsum2));
        sumf += d * (float) sumi - dmin * (float) sumi_mins;
    }
    *s = sumf;
}

// Vector-accumulated NEON dotprod IQ4_XS x Q8_K (bit-exact).
void dot_iq4_xs_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const block_iq4_xs* STRATA_RESTRICT x = (const block_iq4_xs*) vx;
    const block_q8_K*   STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;

    const int8x16_t values = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    const int32x4_t mzero = vdupq_n_s32(0);
    float sumf = 0.0f;

    for (int ibl = 0; ibl < nb; ++ibl) {
        if (ibl + 2 < nb) {
            __builtin_prefetch(&x[ibl + 2], 0, 0);
            __builtin_prefetch(&y[ibl + 2], 0, 0);
        }
        const int8_t*  STRATA_RESTRICT q8 = y[ibl].qs;
        const uint8_t* STRATA_RESTRICT q4 = x[ibl].qs;
        uint16_t h = x[ibl].scales_h;

        int32x4_t vsum1 = mzero;
        int32x4_t vsum2 = mzero;
        for (int ib = 0; ib < QK_K / 64; ++ib) {
            const uint8x16x2_t q4bits = vld1q_u8_x2(q4);
            q4 += 32;
            const int8x16x4_t q8b = vld1q_s8_x4(q8);
            q8 += 64;

            const int8x16_t q4_0 = vqtbl1q_s8(values, vandq_u8(q4bits.val[0], m4b));
            const int8x16_t q4_1 = vqtbl1q_s8(values, vshrq_n_u8(q4bits.val[0], 4));
            const int8x16_t q4_2 = vqtbl1q_s8(values, vandq_u8(q4bits.val[1], m4b));
            const int8x16_t q4_3 = vqtbl1q_s8(values, vshrq_n_u8(q4bits.val[1], 4));

            const int32x4_t p1 = vdotq_s32(vdotq_s32(mzero, q4_0, q8b.val[0]), q4_1, q8b.val[1]);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(mzero, q4_2, q8b.val[2]), q4_3, q8b.val[3]);

            const int32_t ls1 = ((x[ibl].scales_l[ib] & 0xf) | ((h << 4) & 0x30)) - 32;
            const int32_t ls2 = ((x[ibl].scales_l[ib] >>  4) | ((h << 2) & 0x30)) - 32;
            h >>= 4;
            vsum1 = vmlaq_n_s32(vsum1, p1, ls1);
            vsum2 = vmlaq_n_s32(vsum2, p2, ls2);
        }
        sumf += h2f(x[ibl].d) * y[ibl].d * (float) (vaddvq_s32(vsum1) + vaddvq_s32(vsum2));
    }
    *s = sumf;
}

// Prefetched NEON dotprod Q8_0 x Q8_0 (bit-exact).
void dot_q8_0_q8_0_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK8_0 == 0);
    const int nb = n / QK8_0;
    const block_q8_0* STRATA_RESTRICT x = (const block_q8_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);
    const int32x4_t mzero = vdupq_n_s32(0);

    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        if (ib + 4 < nb) {
            __builtin_prefetch(&x[ib + 4], 0, 0);
            __builtin_prefetch(&y[ib + 4], 0, 0);
        }
        const block_q8_0* STRATA_RESTRICT x0 = &x[ib + 0];
        const block_q8_0* STRATA_RESTRICT x1 = &x[ib + 1];
        const block_q8_0* STRATA_RESTRICT y0 = &y[ib + 0];
        const block_q8_0* STRATA_RESTRICT y1 = &y[ib + 1];

        const int8x16_t x0_0 = vld1q_s8(x0->qs);
        const int8x16_t x0_1 = vld1q_s8(x0->qs + 16);
        const int8x16_t x1_0 = vld1q_s8(x1->qs);
        const int8x16_t x1_1 = vld1q_s8(x1->qs + 16);
        const int8x16_t y0_0 = vld1q_s8(y0->qs);
        const int8x16_t y0_1 = vld1q_s8(y0->qs + 16);
        const int8x16_t y1_0 = vld1q_s8(y1->qs);
        const int8x16_t y1_1 = vld1q_s8(y1->qs + 16);

        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(vaddq_s32(vdotq_s32(mzero, x0_0, y0_0), vdotq_s32(mzero, x0_1, y0_1))),
                            h2f(x0->d) * h2f(y0->d));
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(vaddq_s32(vdotq_s32(mzero, x1_0, y1_0), vdotq_s32(mzero, x1_1, y1_1))),
                            h2f(x1->d) * h2f(y1->d));
    }
    float sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1);
    for (; ib < nb; ++ib) {
        int sumi = 0;
        for (int j = 0; j < QK8_0; ++j) sumi += x[ib].qs[j] * y[ib].qs[j];
        sumf += sumi * (h2f(x[ib].d) * h2f(y[ib].d));
    }
    *s = sumf;
}

// Fused multi-row NEON dotprod IQ2_XS x Q8_K: unpacks iq2xs_grid + keven_signs_q2xs + scales ONCE per
// 256-weight block and accumulates R activation rows simultaneously (bit-exact vs dot_iq2_xs_q8_K).
template <int R>
void rows_iq2_xs_q8_K(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* const* vy) {
    assert(n % QK_K == 0);
    const block_iq2_xs* STRATA_RESTRICT x = (const block_iq2_xs*) vx;
    const block_q8_K* y[R];
    for (int r = 0; r < R; ++r) y[r] = (const block_q8_K*) vy[r];
    const int nb = n / QK_K;

    const uint64_t* signs64 = (const uint64_t*) keven_signs_q2xs;
    const uint8x8_t m0f = vdup_n_u8(0xf);
    const uint8x16_t m1 = vdupq_n_u8(1);
    const int32x4_t vzero = vdupq_n_s32(0);

    float sumf[R];
    for (int r = 0; r < R; ++r) sumf[r] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x[i + 2], 0, 0);
        }
        const float dw = h2f(x[i].d);
        const uint16_t* STRATA_RESTRICT q2 = x[i].qs;
        const uint8x8_t scales8 = vld1_u8(x[i].scales);
        const uint8x8_t scales_l = vand_u8(scales8, m0f);
        const uint8x8_t scales_h = vshr_n_u8(scales8, 4);
        uint8x16_t scales = vcombine_u8(vzip1_u8(scales_l, scales_h), vzip2_u8(scales_l, scales_h));
        scales = vaddq_u8(vshlq_n_u8(scales, 1), m1);
        const uint16x8_t scales1 = vmovl_u8(vget_low_u8(scales));
        const uint16x8_t scales2 = vmovl_u8(vget_high_u8(scales));
        int32x4x4_t scales32;
        scales32.val[0] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scales1)));
        scales32.val[1] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scales1)));
        scales32.val[2] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scales2)));
        scales32.val[3] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scales2)));

        int32x4_t sumi[R];
        for (int r = 0; r < R; ++r) sumi[r] = vzero;

        for (int ib64 = 0; ib64 < QK_K / 64; ++ib64) {
            // Unpack 64 signed int8 weights once per ib64 slice; pairwise sign mul keeps live q2s <= 2 regs.
            const int8x16_t q2u0 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (iq2xs_grid + (q2[0] & 511))),
                            vld1_s8((const int8_t*) (iq2xs_grid + (q2[1] & 511)))),
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + (q2[0] >> 9))),
                            vld1_s8((const int8_t*) (signs64 + (q2[1] >> 9)))));
            const int8x16_t q2u1 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (iq2xs_grid + (q2[2] & 511))),
                            vld1_s8((const int8_t*) (iq2xs_grid + (q2[3] & 511)))),
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + (q2[2] >> 9))),
                            vld1_s8((const int8_t*) (signs64 + (q2[3] >> 9)))));
            const int8x16_t q2u2 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (iq2xs_grid + (q2[4] & 511))),
                            vld1_s8((const int8_t*) (iq2xs_grid + (q2[5] & 511)))),
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + (q2[4] >> 9))),
                            vld1_s8((const int8_t*) (signs64 + (q2[5] >> 9)))));
            const int8x16_t q2u3 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (iq2xs_grid + (q2[6] & 511))),
                            vld1_s8((const int8_t*) (iq2xs_grid + (q2[7] & 511)))),
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + (q2[6] >> 9))),
                            vld1_s8((const int8_t*) (signs64 + (q2[7] >> 9)))));
            q2 += 8;

            const int32x4_t sc = scales32.val[ib64];
            const int q8_off = ib64 * 64;
            for (int r = 0; r < R; ++r) {
                const int8_t* STRATA_RESTRICT q8 = y[r][i].qs + q8_off;
                const int8x16_t q8_0 = vld1q_s8(q8 + 0);
                const int8x16_t q8_1 = vld1q_s8(q8 + 16);
                const int8x16_t q8_2 = vld1q_s8(q8 + 32);
                const int8x16_t q8_3 = vld1q_s8(q8 + 48);
                const int32x4_t p1 = vdotq_s32(vzero, q2u0, q8_0);
                const int32x4_t p2 = vdotq_s32(vzero, q2u1, q8_1);
                const int32x4_t p3 = vdotq_s32(vzero, q2u2, q8_2);
                const int32x4_t p4 = vdotq_s32(vzero, q2u3, q8_3);
                const int32x4_t p = vpaddq_s32(vpaddq_s32(p1, p2), vpaddq_s32(p3, p4));
                sumi[r] = vmlaq_s32(sumi[r], p, sc);
            }
        }
        for (int r = 0; r < R; ++r) {
            const float d = dw * y[r][i].d;
            sumf[r] += d * vaddvq_s32(sumi[r]);
        }
    }
    for (int r = 0; r < R; ++r) s[r] = 0.125f * sumf[r];
}

// Fused multi-row NEON dotprod IQ3_XXS x Q8_K (bit-exact vs dot_iq3_xxs_q8_K; used in UD-Q2_K_XL mixed packs).
template <int R>
void rows_iq3_xxs_q8_K(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* const* vy) {
    assert(n % QK_K == 0);
    const block_iq3_xxs* STRATA_RESTRICT x = (const block_iq3_xxs*) vx;
    const block_q8_K* y[R];
    for (int r = 0; r < R; ++r) y[r] = (const block_q8_K*) vy[r];
    const int nb = n / QK_K;

    const uint64_t* signs64 = (const uint64_t*) keven_signs_q2xs;
    const int32x4_t vzero = vdupq_n_s32(0);
    uint32_t aux32[2];

    float sumf[R];
    for (int r = 0; r < R; ++r) sumf[r] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x[i + 2], 0, 0);
        }
        const float dw = h2f(x[i].d);
        const uint8_t* STRATA_RESTRICT q3 = x[i].qs;
        const uint8_t* STRATA_RESTRICT gas = x[i].qs + QK_K / 4;

        float sumf1[R], sumf2[R];
        for (int r = 0; r < R; ++r) sumf1[r] = 0.0f, sumf2[r] = 0.0f;

        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            std::memcpy(aux32, gas, 2 * sizeof(uint32_t));
            gas += 2 * sizeof(uint32_t);
            const uint32x4_t aux32x4_0 = ggml_vld1q_u32(iq3xxs_grid[q3[ 0]], iq3xxs_grid[q3[ 1]], iq3xxs_grid[q3[ 2]], iq3xxs_grid[q3[ 3]]);
            const uint32x4_t aux32x4_1 = ggml_vld1q_u32(iq3xxs_grid[q3[ 4]], iq3xxs_grid[q3[ 5]], iq3xxs_grid[q3[ 6]], iq3xxs_grid[q3[ 7]]);
            const uint32x4_t aux32x4_2 = ggml_vld1q_u32(iq3xxs_grid[q3[ 8]], iq3xxs_grid[q3[ 9]], iq3xxs_grid[q3[10]], iq3xxs_grid[q3[11]]);
            const uint32x4_t aux32x4_3 = ggml_vld1q_u32(iq3xxs_grid[q3[12]], iq3xxs_grid[q3[13]], iq3xxs_grid[q3[14]], iq3xxs_grid[q3[15]]);
            q3 += 16;
            const int8x16_t q3s0 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + ((aux32[0] >>  0) & 127))),
                            vld1_s8((const int8_t*) (signs64 + ((aux32[0] >>  7) & 127)))),
                vreinterpretq_s8_u32(aux32x4_0));
            const int8x16_t q3s1 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + ((aux32[0] >> 14) & 127))),
                            vld1_s8((const int8_t*) (signs64 + ((aux32[0] >> 21) & 127)))),
                vreinterpretq_s8_u32(aux32x4_1));
            const int8x16_t q3s2 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + ((aux32[1] >>  0) & 127))),
                            vld1_s8((const int8_t*) (signs64 + ((aux32[1] >>  7) & 127)))),
                vreinterpretq_s8_u32(aux32x4_2));
            const int8x16_t q3s3 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + ((aux32[1] >> 14) & 127))),
                            vld1_s8((const int8_t*) (signs64 + ((aux32[1] >> 21) & 127)))),
                vreinterpretq_s8_u32(aux32x4_3));
            const float sc1 = 0.5f + (aux32[0] >> 28);
            const float sc2 = 0.5f + (aux32[1] >> 28);
            const int q8_off = ib32 * 32;
            for (int r = 0; r < R; ++r) {
                const int8_t* STRATA_RESTRICT q8 = y[r][i].qs + q8_off;
                const int32x4_t p1 = vdotq_s32(vdotq_s32(vzero, q3s0, vld1q_s8(q8 +  0)), q3s1, vld1q_s8(q8 + 16));
                const int32x4_t p2 = vdotq_s32(vdotq_s32(vzero, q3s2, vld1q_s8(q8 + 32)), q3s3, vld1q_s8(q8 + 48));
                sumf1[r] += vaddvq_s32(p1) * sc1;
                sumf2[r] += vaddvq_s32(p2) * sc2;
            }
        }
        for (int r = 0; r < R; ++r) {
            const float d = dw * y[r][i].d;
            sumf[r] += d * (sumf1[r] + sumf2[r]);
        }
    }
    for (int r = 0; r < R; ++r) s[r] = 0.5f * sumf[r];
}

// Fused multi-row NEON dotprod IQ2_XXS x Q8_K (bit-exact vs dot_iq2_xxs_q8_K).
template <int R>
void rows_iq2_xxs_q8_K(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* const* vy) {
    assert(n % QK_K == 0);
    const block_iq2_xxs* STRATA_RESTRICT x = (const block_iq2_xxs*) vx;
    const block_q8_K* y[R];
    for (int r = 0; r < R; ++r) y[r] = (const block_q8_K*) vy[r];
    const int nb = n / QK_K;

    const uint64_t* signs64 = (const uint64_t*) keven_signs_q2xs;
    const int32x4_t vzero = vdupq_n_s32(0);
    uint32_t aux32[4];
    const uint8_t* aux8 = (const uint8_t*) aux32;

    float sumf[R];
    for (int r = 0; r < R; ++r) sumf[r] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x[i + 2], 0, 0);
        }
        const float dw = h2f(x[i].d);
        const uint16_t* STRATA_RESTRICT q2 = x[i].qs;

        float sumf1[R], sumf2[R];
        for (int r = 0; r < R; ++r) sumf1[r] = 0.0f, sumf2[r] = 0.0f;

        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            std::memcpy(aux32, q2, 4 * sizeof(uint32_t));
            q2 += 8;
            const int8x16_t q2u0 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (iq2xxs_grid + aux8[ 0])),
                            vld1_s8((const int8_t*) (iq2xxs_grid + aux8[ 1]))),
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + ((aux32[1] >>  0) & 127))),
                            vld1_s8((const int8_t*) (signs64 + ((aux32[1] >>  7) & 127)))));
            const int8x16_t q2u1 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (iq2xxs_grid + aux8[ 2])),
                            vld1_s8((const int8_t*) (iq2xxs_grid + aux8[ 3]))),
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + ((aux32[1] >> 14) & 127))),
                            vld1_s8((const int8_t*) (signs64 + ((aux32[1] >> 21) & 127)))));
            const int8x16_t q2u2 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (iq2xxs_grid + aux8[ 8])),
                            vld1_s8((const int8_t*) (iq2xxs_grid + aux8[ 9]))),
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + ((aux32[3] >>  0) & 127))),
                            vld1_s8((const int8_t*) (signs64 + ((aux32[3] >>  7) & 127)))));
            const int8x16_t q2u3 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (iq2xxs_grid + aux8[10])),
                            vld1_s8((const int8_t*) (iq2xxs_grid + aux8[11]))),
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + ((aux32[3] >> 14) & 127))),
                            vld1_s8((const int8_t*) (signs64 + ((aux32[3] >> 21) & 127)))));
            const float sc1 = 0.5f + (aux32[1] >> 28);
            const float sc2 = 0.5f + (aux32[3] >> 28);
            const int q8_off = ib32 * 32;
            for (int r = 0; r < R; ++r) {
                const int8_t* STRATA_RESTRICT q8 = y[r][i].qs + q8_off;
                const int32x4_t p1 = vdotq_s32(vdotq_s32(vzero, q2u0, vld1q_s8(q8 +  0)), q2u1, vld1q_s8(q8 + 16));
                const int32x4_t p2 = vdotq_s32(vdotq_s32(vzero, q2u2, vld1q_s8(q8 + 32)), q2u3, vld1q_s8(q8 + 48));
                sumf1[r] += vaddvq_s32(p1) * sc1;
                sumf2[r] += vaddvq_s32(p2) * sc2;
            }
        }
        for (int r = 0; r < R; ++r) {
            const float d = dw * y[r][i].d;
            sumf[r] += d * (sumf1[r] + sumf2[r]);
        }
    }
    for (int r = 0; r < R; ++r) s[r] = 0.25f * sumf[r];
}

// Fused multi-row NEON dotprod IQ2_S x Q8_K (bit-exact vs dot_iq2_s_q8_K; used in UD-IQ2_XS & GSQ-RCO-IQ3_XXS).
// Vector int32 accumulation across all 16 sub-blocks is exact (max |sumi| <= 16 * 16 * 43 * 128 * 31 = 43.7M << INT32_MAX).
template <int R>
void rows_iq2_s_q8_K(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* const* vy) {
    assert(n % QK_K == 0);
    const block_iq2_s* STRATA_RESTRICT x = (const block_iq2_s*) vx;
    const block_q8_K* y[R];
    for (int r = 0; r < R; ++r) y[r] = (const block_q8_K*) vy[r];
    const int nb = n / QK_K;

    static const uint8_t k_mask1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03,
    };
    static const uint8_t k_mask2[16] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };
    const uint8x16_t mask1_0 = vld1q_u8(k_mask1);
    const uint8x16_t mask1_1 = vld1q_u8(k_mask1 + 16);
    const uint8x16_t mask2 = vld1q_u8(k_mask2);
    const uint8x16_t m1 = vdupq_n_u8(1);
    const int32x4_t vzero = vdupq_n_s32(0);

    float sumf[R];
    for (int r = 0; r < R; ++r) sumf[r] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x[i + 2], 0, 0);
        }
        const float dw = h2f(x[i].d);
        const uint8_t* STRATA_RESTRICT qs = x[i].qs;
        const uint8_t* STRATA_RESTRICT qh = x[i].qh;
        const uint8_t* STRATA_RESTRICT signs = x[i].qs + QK_K / 8;

        int32x4_t vsum[R];
        for (int r = 0; r < R; ++r) vsum[r] = vzero;

        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            uint32_t s32_0, s32_1;
            std::memcpy(&s32_0, signs, 4);
            std::memcpy(&s32_1, signs + 4, 4);
            signs += 8;

            const uint8x16_t sv0 = vreinterpretq_u8_u32(vdupq_n_u32(s32_0));
            const uint8x16_t vs0 = vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(sv0, mask1_0), mask2), mask2), m1);
            const uint8x16_t vs1 = vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(sv0, mask1_1), mask2), mask2), m1);
            const int8x16_t q2s0 = vmulq_s8(
                vreinterpretq_s8_u8(vs0),
                vcombine_s8(vld1_s8((const int8_t*) (iq2s_grid + (qs[0] | ((qh[ib32 + 0] << 8) & 0x300)))),
                            vld1_s8((const int8_t*) (iq2s_grid + (qs[1] | ((qh[ib32 + 0] << 6) & 0x300))))));
            const int8x16_t q2s1 = vmulq_s8(
                vreinterpretq_s8_u8(vs1),
                vcombine_s8(vld1_s8((const int8_t*) (iq2s_grid + (qs[2] | ((qh[ib32 + 0] << 4) & 0x300)))),
                            vld1_s8((const int8_t*) (iq2s_grid + (qs[3] | ((qh[ib32 + 0] << 2) & 0x300))))));

            const uint8x16_t sv1 = vreinterpretq_u8_u32(vdupq_n_u32(s32_1));
            const uint8x16_t vs2 = vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(sv1, mask1_0), mask2), mask2), m1);
            const uint8x16_t vs3 = vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(sv1, mask1_1), mask2), mask2), m1);
            const int8x16_t q2s2 = vmulq_s8(
                vreinterpretq_s8_u8(vs2),
                vcombine_s8(vld1_s8((const int8_t*) (iq2s_grid + (qs[4] | ((qh[ib32 + 1] << 8) & 0x300)))),
                            vld1_s8((const int8_t*) (iq2s_grid + (qs[5] | ((qh[ib32 + 1] << 6) & 0x300))))));
            const int8x16_t q2s3 = vmulq_s8(
                vreinterpretq_s8_u8(vs3),
                vcombine_s8(vld1_s8((const int8_t*) (iq2s_grid + (qs[6] | ((qh[ib32 + 1] << 4) & 0x300)))),
                            vld1_s8((const int8_t*) (iq2s_grid + (qs[7] | ((qh[ib32 + 1] << 2) & 0x300))))));
            qs += 8;

            const int32_t sc0 = 1 + 2 * (x[i].scales[ib32 + 0] & 0xf);
            const int32_t sc1 = 1 + 2 * (x[i].scales[ib32 + 0] >>  4);
            const int32_t sc2 = 1 + 2 * (x[i].scales[ib32 + 1] & 0xf);
            const int32_t sc3 = 1 + 2 * (x[i].scales[ib32 + 1] >>  4);
            const int q8_off = ib32 * 32;
            for (int r = 0; r < R; ++r) {
                const int8_t* STRATA_RESTRICT q8 = y[r][i].qs + q8_off;
                const int32x4_t p1 = vdotq_s32(vzero, q2s0, vld1q_s8(q8 +  0));
                const int32x4_t p2 = vdotq_s32(vzero, q2s1, vld1q_s8(q8 + 16));
                const int32x4_t p3 = vdotq_s32(vzero, q2s2, vld1q_s8(q8 + 32));
                const int32x4_t p4 = vdotq_s32(vzero, q2s3, vld1q_s8(q8 + 48));
                vsum[r] = vmlaq_n_s32(vsum[r], p1, sc0);
                vsum[r] = vmlaq_n_s32(vsum[r], p2, sc1);
                vsum[r] = vmlaq_n_s32(vsum[r], p3, sc2);
                vsum[r] = vmlaq_n_s32(vsum[r], p4, sc3);
            }
        }
        for (int r = 0; r < R; ++r) {
            const float d = dw * y[r][i].d;
            sumf[r] += d * vaddvq_s32(vsum[r]);
        }
    }
    for (int r = 0; r < R; ++r) s[r] = 0.125f * sumf[r];
}

// Fused multi-row NEON dotprod IQ3_S x Q8_K (bit-exact vs dot_iq3_s_q8_K; 55% of GSQ-RCO-IQ3_XXS routed experts).
// Vector int32 accumulation across all 8 sub-blocks is exact (max |sumi| <= 8 * 32 * 15 * 128 * 31 = 15.2M << INT32_MAX).
template <int R>
void rows_iq3_s_q8_K(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* const* vy) {
    assert(n % QK_K == 0);
    const block_iq3_s* STRATA_RESTRICT x = (const block_iq3_s*) vx;
    const block_q8_K* y[R];
    for (int r = 0; r < R; ++r) y[r] = (const block_q8_K*) vy[r];
    const int nb = n / QK_K;

    typedef union {
        uint16x8_t vec_index;
        uint16_t   index[8];
    } vec_index_t;

    static const uint8_t k_mask1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03,
    };
    static const uint8_t k_mask2[16] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };
    static const int16_t k_shift[8] = {8, 7, 6, 5, 4, 3, 2, 1};

    const uint8x16_t mask1_0 = vld1q_u8(k_mask1);
    const uint8x16_t mask1_1 = vld1q_u8(k_mask1 + 16);
    const uint8x16_t mask2 = vld1q_u8(k_mask2);
    const int16x8_t hshift = vld1q_s16(k_shift);
    const uint16x8_t m256 = vdupq_n_u16(256);
    const uint8x16_t m1 = vdupq_n_u8(1);
    const int32x4_t vzero = vdupq_n_s32(0);

    vec_index_t idx;
    uint32_t scales32[2];
    const uint8_t* scales8 = (const uint8_t*) scales32;

    float sumf[R];
    for (int r = 0; r < R; ++r) sumf[r] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x[i + 2], 0, 0);
        }
        const float dw = h2f(x[i].d);
        const uint8_t* STRATA_RESTRICT qs = x[i].qs;
        const uint8_t* STRATA_RESTRICT qh = x[i].qh;
        const uint8_t* STRATA_RESTRICT signs = x[i].signs;

        std::memcpy(scales32, x[i].scales, 4);
        scales32[1] = (((scales32[0] >> 4) & 0x0f0f0f0f) << 1) | 0x01010101;
        scales32[0] = ((scales32[0] & 0x0f0f0f0f) << 1) | 0x01010101;

        int32x4_t vsum[R];
        for (int r = 0; r < R; ++r) vsum[r] = vzero;

        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const uint8x16_t idx_l = vld1q_u8(qs);
            qs += 16;
            idx.vec_index = vorrq_u16(vmovl_u8(vget_low_u8(idx_l)),
                                      vandq_u16(vshlq_u16(vdupq_n_u16(qh[ib32 + 0]), hshift), m256));
            const uint32x4_t aux32x4_0 = ggml_vld1q_u32(iq3s_grid[idx.index[0]], iq3s_grid[idx.index[1]],
                                                        iq3s_grid[idx.index[2]], iq3s_grid[idx.index[3]]);
            const uint32x4_t aux32x4_1 = ggml_vld1q_u32(iq3s_grid[idx.index[4]], iq3s_grid[idx.index[5]],
                                                        iq3s_grid[idx.index[6]], iq3s_grid[idx.index[7]]);
            idx.vec_index = vorrq_u16(vmovl_u8(vget_high_u8(idx_l)),
                                      vandq_u16(vshlq_u16(vdupq_n_u16(qh[ib32 + 1]), hshift), m256));
            const uint32x4_t aux32x4_2 = ggml_vld1q_u32(iq3s_grid[idx.index[0]], iq3s_grid[idx.index[1]],
                                                        iq3s_grid[idx.index[2]], iq3s_grid[idx.index[3]]);
            const uint32x4_t aux32x4_3 = ggml_vld1q_u32(iq3s_grid[idx.index[4]], iq3s_grid[idx.index[5]],
                                                        iq3s_grid[idx.index[6]], iq3s_grid[idx.index[7]]);

            uint32_t s32_0, s32_1;
            std::memcpy(&s32_0, signs, 4);
            std::memcpy(&s32_1, signs + 4, 4);
            signs += 8;

            const uint8x16_t sv0 = vreinterpretq_u8_u32(vdupq_n_u32(s32_0));
            const uint8x16_t vs0 = vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(sv0, mask1_0), mask2), mask2), m1);
            const uint8x16_t vs1 = vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(sv0, mask1_1), mask2), mask2), m1);
            const int8x16_t q3s0 = vmulq_s8(vreinterpretq_s8_u8(vs0), vreinterpretq_s8_u32(aux32x4_0));
            const int8x16_t q3s1 = vmulq_s8(vreinterpretq_s8_u8(vs1), vreinterpretq_s8_u32(aux32x4_1));

            const uint8x16_t sv1 = vreinterpretq_u8_u32(vdupq_n_u32(s32_1));
            const uint8x16_t vs2 = vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(sv1, mask1_0), mask2), mask2), m1);
            const uint8x16_t vs3 = vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(sv1, mask1_1), mask2), mask2), m1);
            const int8x16_t q3s2 = vmulq_s8(vreinterpretq_s8_u8(vs2), vreinterpretq_s8_u32(aux32x4_2));
            const int8x16_t q3s3 = vmulq_s8(vreinterpretq_s8_u8(vs3), vreinterpretq_s8_u32(aux32x4_3));

            const int32_t sc1 = (int32_t) scales8[ib32 / 2 + 0];
            const int32_t sc2 = (int32_t) scales8[ib32 / 2 + 4];
            const int q8_off = ib32 * 32;
            for (int r = 0; r < R; ++r) {
                const int8_t* STRATA_RESTRICT q8 = y[r][i].qs + q8_off;
                const int32x4_t p1 = vdotq_s32(vdotq_s32(vzero, q3s0, vld1q_s8(q8 +  0)), q3s1, vld1q_s8(q8 + 16));
                const int32x4_t p2 = vdotq_s32(vdotq_s32(vzero, q3s2, vld1q_s8(q8 + 32)), q3s3, vld1q_s8(q8 + 48));
                vsum[r] = vmlaq_n_s32(vsum[r], p1, sc1);
                vsum[r] = vmlaq_n_s32(vsum[r], p2, sc2);
            }
        }
        for (int r = 0; r < R; ++r) {
            const float d = dw * y[r][i].d;
            sumf[r] += d * vaddvq_s32(vsum[r]);
        }
    }
    for (int r = 0; r < R; ++r) s[r] = sumf[r];
}

template <void (*Two)(int, float*, const void*, const void* const*),
          void (*Three)(int, float*, const void*, const void* const*),
          void (*Four)(int, float*, const void*, const void* const*),
          void (*One)(int, float*, const void*, const void*)>
void rows_by_four(int n, int rows, float* s, const void* w, const void* const* a) {
    for (; rows >= 4; rows -= 4, s += 4, a += 4) Four(n, s, w, a);
    switch (rows) {
    case 3: Three(n, s, w, a); break;
    case 2: Two(n, s, w, a); break;
    case 1: One(n, s, w, a[0]); break;
    default: break;
    }
}

#endif  // __ARM_NEON && __ARM_FEATURE_DOTPROD

}  // namespace neon

DotRowsFn neon_dot_rows(Type w) noexcept {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_NEON_DOT_ROWS");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (!enabled) return nullptr;
    using namespace neon;
    switch (w) {
    case Type::IQ2_XXS:
        return rows_by_four<rows_iq2_xxs_q8_K<2>, rows_iq2_xxs_q8_K<3>, rows_iq2_xxs_q8_K<4>, dot_iq2_xxs_q8_K>;
    case Type::IQ2_XS:
        return rows_by_four<rows_iq2_xs_q8_K<2>, rows_iq2_xs_q8_K<3>, rows_iq2_xs_q8_K<4>, dot_iq2_xs_q8_K>;
    case Type::IQ2_S:
        return rows_by_four<rows_iq2_s_q8_K<2>, rows_iq2_s_q8_K<3>, rows_iq2_s_q8_K<4>, dot_iq2_s_q8_K>;
    case Type::IQ3_XXS:
        return rows_by_four<rows_iq3_xxs_q8_K<2>, rows_iq3_xxs_q8_K<3>, rows_iq3_xxs_q8_K<4>, dot_iq3_xxs_q8_K>;
    case Type::IQ3_S:
        return rows_by_four<rows_iq3_s_q8_K<2>, rows_iq3_s_q8_K<3>, rows_iq3_s_q8_K<4>, dot_iq3_s_q8_K>;
    default:
        return nullptr;
    }
#else
    (void) w;
    return nullptr;
#endif
}

namespace {
#define ENTRY(T, ACT, NAME) {neon::dot_##NAME, Type::T, Type::ACT, Arith::Neon, Isa::Neon, "neon_" #NAME}
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#define ENTRY_OPT(T, ACT, NAME) {neon::dot_##NAME##_opt, Type::T, Type::ACT, Arith::Neon, Isa::Neon, "neon_" #NAME}
#else
#define ENTRY_OPT(T, ACT, NAME) ENTRY(T, ACT, NAME)
#endif
const DotKernel kTable[] = {
    ENTRY(Q2_0, Q8_0, q2_0_q8_0),     ENTRY(Q4_0, Q8_0, q4_0_q8_0),     ENTRY(Q4_1, Q8_1, q4_1_q8_1),     ENTRY(Q5_0, Q8_0, q5_0_q8_0),
    ENTRY(Q5_1, Q8_1, q5_1_q8_1),     ENTRY_OPT(Q8_0, Q8_0, q8_0_q8_0), ENTRY(IQ4_NL, Q8_0, iq4_nl_q8_0), ENTRY(MXFP4, Q8_0, mxfp4_q8_0),
    ENTRY(NVFP4, Q8_0, nvfp4_q8_0),   ENTRY(Q2_K, Q8_K, q2_K_q8_K),     ENTRY(Q3_K, Q8_K, q3_K_q8_K),     ENTRY_OPT(Q4_K, Q8_K, q4_K_q8_K),
    ENTRY_OPT(Q5_K, Q8_K, q5_K_q8_K), ENTRY(Q6_K, Q8_K, q6_K_q8_K),     ENTRY(IQ1_S, Q8_K, iq1_s_q8_K),   ENTRY(IQ1_M, Q8_K, iq1_m_q8_K),
    ENTRY(IQ2_XXS, Q8_K, iq2_xxs_q8_K), ENTRY(IQ2_XS, Q8_K, iq2_xs_q8_K), ENTRY(IQ2_S, Q8_K, iq2_s_q8_K),
    ENTRY(IQ3_XXS, Q8_K, iq3_xxs_q8_K), ENTRY(IQ3_S, Q8_K, iq3_s_q8_K), ENTRY_OPT(IQ4_XS, Q8_K, iq4_xs_q8_K),
};
#undef ENTRY_OPT
#undef ENTRY
}  // namespace

DotTable neon_dot_table() noexcept { return {kTable, (int) (sizeof kTable / sizeof kTable[0])}; }

}  // namespace strata::quant
