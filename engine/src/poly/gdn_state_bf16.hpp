// src/poly/gdn_state_bf16.hpp - Pure host helpers for opt-in BF16 Qwen4 GDN recurrent state (S.s).
// Rounding matches Metal rec_snap_pack_bf16 / q4_snap_pack_bf16 (RTNE, NaN canonicalized to 0x7FC0).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::poly {

inline uint16_t gdn_f32_bits_to_bf16_rtne(uint32_t u) noexcept {
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

inline uint16_t gdn_f32_to_bf16_rtne(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return gdn_f32_bits_to_bf16_rtne(u);
}

inline uint32_t gdn_bf16_to_f32_bits(uint16_t b) noexcept {
    return static_cast<uint32_t>(b) << 16u;
}

/// Expand `n` BF16 values at `buf[0 .. n*2)` into `n` FP32 values at `buf[0 .. n*4)` in-place.
/// Iterates backward so source and destination ranges may coincide safely.
inline void unpack_gdn_s_bf16_to_f32_inplace(uint8_t* buf, size_t n) noexcept {
    for (size_t i = n; i-- > 0;) {
        uint16_t b = 0;
        std::memcpy(&b, buf + i * sizeof(uint16_t), sizeof(uint16_t));
        const uint32_t u = gdn_bf16_to_f32_bits(b);
        std::memcpy(buf + i * sizeof(uint32_t), &u, sizeof(uint32_t));
    }
}

/// Pack `n` FP32 values at `src[0 .. n*4)` into `n` BF16 values at `dst[0 .. n*2)`.
/// Iterates forward; safe in-place when `dst <= src`.
inline void pack_gdn_s_f32_to_bf16(const uint8_t* src, uint8_t* dst, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, src + i * sizeof(uint32_t), sizeof(uint32_t));
        const uint16_t b = gdn_f32_bits_to_bf16_rtne(u);
        std::memcpy(dst + i * sizeof(uint16_t), &b, sizeof(uint16_t));
    }
}

}  // namespace strata::poly
