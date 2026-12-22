// src/poly/cpu_iq2xs_avx2.cpp - bit-exact IQ2_XS CPU expert dots for 2 to 4 activation rows.
#include "strata/quant/dot.hpp"

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include <cassert>
#include <cstring>
#include <immintrin.h>

namespace strata::poly::detail {
namespace {

inline float h2f(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

// The same order of floating-point additions as the quant layer's single-row AVX2 dot.
inline float hsum_float_8(__m256 x) {
    __m128 sum = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    return _mm_cvtss_f32(_mm_add_ss(sum, _mm_movehdup_ps(sum)));
}

// Select the two scales of a 32-value group, one for each half of the dot.
inline __m128i scale_shuffle(int group) {
    return _mm_add_epi8(_mm_set1_epi8(static_cast<char>(2 * group)), _mm_set_epi64x(0x0101010101010101LL, 0));
}

// dot_iq2_xs_q8_K for R activation rows at once, sharing grid, sign and scale unpacks across all R rows.
template <int R>
void rows_iq2_xs_q8_K(int n, float* __restrict s, const void* __restrict vx, const void* const* vy) {
    const auto* __restrict x = static_cast<const block_iq2_xs*>(vx);
    const block_q8_K* y[R];
    for (int r = 0; r < R; ++r) y[r] = static_cast<const block_q8_K*>(vy[r]);
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const __m256i one = _mm256_set1_epi8(1);
    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m128i m1 = _mm_set1_epi8(1);
    __m256 accumf[R];
    for (int r = 0; r < R; ++r) accumf[r] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float dw = h2f(x[i].d);
        const uint16_t* __restrict q2 = x[i].qs;
        uint64_t aux64;
        std::memcpy(&aux64, x[i].scales, 8);
        __m128i stmp = _mm_set1_epi64x(aux64);
        stmp = _mm_unpacklo_epi8(_mm_and_si128(stmp, m4), _mm_and_si128(_mm_srli_epi16(stmp, 4), m4));
        const __m128i scales = _mm_add_epi8(_mm_slli_epi16(stmp, 1), m1);
        __m256i sumi1[R], sumi2[R];
        for (int r = 0; r < R; ++r) sumi1[r] = sumi2[r] = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const uint16_t q0 = q2[0], q1 = q2[1], q2v = q2[2], q3 = q2[3];
            const uint16_t q4 = q2[4], q5 = q2[5], q6 = q2[6], q7 = q2[7];
            q2 += 8;
            const __m256i g_1 = _mm256_set_epi64x(iq2xs_grid[q3 & 511], iq2xs_grid[q2v & 511],
                                                 iq2xs_grid[q1 & 511], iq2xs_grid[q0 & 511]);
            const __m256i g_2 = _mm256_set_epi64x(iq2xs_grid[q7 & 511], iq2xs_grid[q6 & 511],
                                                 iq2xs_grid[q5 & 511], iq2xs_grid[q4 & 511]);
            // The shared sign table uses 0x00 and 0xff. PSIGNB needs +1 in the positive lanes.
            const __m256i s_1 = _mm256_or_si256(
                _mm256_set_epi64x(ksigns64[q3 >> 9], ksigns64[q2v >> 9], ksigns64[q1 >> 9], ksigns64[q0 >> 9]), one);
            const __m256i s_2 = _mm256_or_si256(
                _mm256_set_epi64x(ksigns64[q7 >> 9], ksigns64[q6 >> 9], ksigns64[q5 >> 9], ksigns64[q4 >> 9]), one);
            const __m256i sc1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle(ib32)));
            const __m256i sc2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, scale_shuffle(ib32 + 1)));
            for (int r = 0; r < R; ++r) {
                const int8_t* __restrict q8 = y[r][i].qs + ib32 * 32;
                const __m256i q8s_1 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) q8), s_1);
                const __m256i q8s_2 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 32)), s_2);
                sumi1[r] = _mm256_add_epi32(sumi1[r], _mm256_madd_epi16(_mm256_maddubs_epi16(g_1, q8s_1), sc1));
                sumi2[r] = _mm256_add_epi32(sumi2[r], _mm256_madd_epi16(_mm256_maddubs_epi16(g_2, q8s_2), sc2));
            }
        }
        for (int r = 0; r < R; ++r) {
            const float d = dw * y[r][i].d;
            accumf[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1[r], sumi2[r])),
                                        accumf[r]);
        }
    }
    for (int r = 0; r < R; ++r) s[r] = 0.125f * hsum_float_8(accumf[r]);
}

}  // namespace

void cpu_iq2xs_avx2_dot_rows(int n, int rows, float* s, const void* w, const void* const* a) {
    for (; rows >= 4; rows -= 4, s += 4, a += 4) rows_iq2_xs_q8_K<4>(n, s, w, a);
    switch (rows) {
        case 3: rows_iq2_xs_q8_K<3>(n, s, w, a); break;
        case 2: rows_iq2_xs_q8_K<2>(n, s, w, a); break;
        case 1: {
            static const quant::DotFn one = quant::dot_kernel(quant::Type::IQ2_XS, quant::Arith::Avx2)->fn;
            one(n, s, w, a[0]);
            break;
        }
        default: break;
    }
}

}  // namespace strata::poly::detail
