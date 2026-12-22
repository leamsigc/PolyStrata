// src/poly/q4k_quant.hpp - header-only Q4_K reference quantizer for poly load-time dense requantization.
//
// Derived from ggml's `quantize_row_q4_K_ref` / `make_qkx2_quants` (llama.cpp ggml/src/ggml-quants.c, MIT).
// Kept header-only inside engine/src/poly/ so every backend (CUDA/HIP/SYCL/Metal/CPU) builds cleanly with
// zero diff to upstream Strata core quant sources and no block_q4_K collision when included alongside ggml.
#pragma once

#include "strata/quant/fp16.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::poly {

namespace detail {

constexpr int kQ4kSuperBlock = 256;
constexpr int kQ4kScaleBytes = 12;

struct BlockQ4K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[kQ4kScaleBytes];
    uint8_t qs[kQ4kSuperBlock / 2];
};
static_assert(sizeof(BlockQ4K) == 144, "BlockQ4K: 144 bytes per 256 values");

/// ggml's nearest_int: round half to even through the 2^23 + 2^22 magic number (|v| <= 4194303).
static inline int q4k_nearest_int(float v) {
    const float val = v + 12582912.f;
    int i;
    std::memcpy(&i, &val, sizeof i);
    return (i & 0x007fffff) - 0x00400000;
}

static inline void get_scale_min_k4_ref(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t) ((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

static inline float make_qkx2_quants_ref(int n, int nmax, const float* x, const float* weights, uint8_t* L,
                                         float* the_min, uint8_t* Laux, float rmin, float rdelta, int nstep) {
    float min = x[0], max = x[0];
    float sum_w = weights[0], sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min > 0) min = 0;
    if (max == min) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -min;
        return 0.f;
    }
    float iscale = nmax / (max - min);
    float scale = 1.0f / iscale;
    float best_error = 0;
    for (int i = 0; i < n; ++i) {
        int l = std::max(0, std::min(nmax, q4k_nearest_int(iscale * (x[i] - min))));
        L[i] = (uint8_t) l;
        float diff = scale * l + min - x[i];
        best_error += weights[i] * diff * diff;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + nmax) / (max - min);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int l = std::max(0, std::min(nmax, q4k_nearest_int(iscale * (x[i] - min))));
            Laux[i] = (uint8_t) l;
            float w = weights[i];
            sum_l += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0) {
                this_min = 0;
                this_scale = sum_xl / sum_l2;
            }
            float cur_error = 0;
            for (int i = 0; i < n; ++i) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                cur_error += weights[i] * diff * diff;
            }
            if (cur_error < best_error) {
                for (int i = 0; i < n; ++i) L[i] = Laux[i];
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}

static inline void q4_K_ref(const float* x, void* y_raw, int64_t k) {
    assert(k % kQ4kSuperBlock == 0);
    const int64_t nb = k / kQ4kSuperBlock;
    uint8_t* dst = static_cast<uint8_t*>(y_raw);
    uint8_t L[kQ4kSuperBlock], Laux[32];
    float mins[kQ4kSuperBlock / 32], scales[kQ4kSuperBlock / 32], weights[32];
    for (int64_t i = 0; i < nb; ++i) {
        BlockQ4K blk{};
        float max_scale = 0, max_min = 0;
        for (int j = 0; j < kQ4kSuperBlock / 32; ++j) {
            float sum_x2 = 0;
            for (int l = 0; l < 32; ++l) sum_x2 += x[32 * j + l] * x[32 * j + l];
            float av_x = std::sqrt(sum_x2 / 32.0f);
            for (int l = 0; l < 32; ++l) weights[l] = av_x + std::fabs(x[32 * j + l]);
            scales[j] = make_qkx2_quants_ref(32, 15, x + 32 * j, weights, L + 32 * j, &mins[j], Laux, -1.f, 0.1f, 20);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        float inv_scale = max_scale > 0 ? 63.f / max_scale : 0.f;
        float inv_min = max_min > 0 ? 63.f / max_min : 0.f;
        for (int j = 0; j < kQ4kSuperBlock / 32; ++j) {
            uint8_t ls = (uint8_t) std::min(63, std::max(0, q4k_nearest_int(inv_scale * scales[j])));
            uint8_t lm = (uint8_t) std::min(63, std::max(0, q4k_nearest_int(inv_min * mins[j])));
            if (j < 4) {
                blk.scales[j] = ls;
                blk.scales[j + 4] = lm;
            } else {
                blk.scales[j + 4] = (uint8_t) ((ls & 0xF) | ((lm & 0xF) << 4));
                blk.scales[j - 4] |= (uint8_t) ((ls >> 4) << 6);
                blk.scales[j - 0] |= (uint8_t) ((lm >> 4) << 6);
            }
        }
        blk.d = strata::quant::fp32_to_fp16(max_scale / 63.f);
        blk.dmin = strata::quant::fp32_to_fp16(max_min / 63.f);
        uint8_t sc, m;
        for (int j = 0; j < kQ4kSuperBlock / 32; ++j) {
            get_scale_min_k4_ref(j, blk.scales, &sc, &m);
            const float d = strata::quant::fp16_to_fp32(blk.d) * sc;
            if (!d) {
                for (int ii = 0; ii < 32; ++ii) L[32 * j + ii] = 0;
                continue;
            }
            const float dm = strata::quant::fp16_to_fp32(blk.dmin) * m;
            for (int ii = 0; ii < 32; ++ii) {
                int l = std::max(0, std::min(15, q4k_nearest_int((x[32 * j + ii] + dm) / d)));
                L[32 * j + ii] = (uint8_t) l;
            }
        }
        uint8_t* q = blk.qs;
        for (int j = 0; j < kQ4kSuperBlock; j += 64) {
            for (int l = 0; l < 32; ++l) q[l] = (uint8_t) (L[j + l] | (L[j + l + 32] << 4));
            q += 32;
        }
        std::memcpy(dst + i * sizeof(BlockQ4K), &blk, sizeof(BlockQ4K));
        x += kQ4kSuperBlock;
    }
}

}  // namespace detail

/// Q4_K from floats, matching ggml's `quantize_row_q4_K_ref` byte-for-byte.
static inline void quantize_q4_K_ref(const float* x, void* y, int64_t n) { detail::q4_K_ref(x, y, n); }

}  // namespace strata::poly
