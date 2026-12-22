#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace strata::poly {

inline constexpr uint32_t kDsparkTypeQ8_0 = 8u;
inline constexpr size_t kQ8_0BlockElems = 32;
inline constexpr size_t kQ8_0BlockBytes = 34;

inline float dspark_fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    const uint32_t exp = (uint32_t(h) >> 10) & 0x1Fu;
    const uint32_t mant = uint32_t(h) & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t dspark_f32_to_bf16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        // NaN: quiet and preserve payload
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

inline std::vector<float> dequant_q8_0_to_f32(const uint8_t* src, size_t n_elements) {
    if (n_elements % kQ8_0BlockElems != 0)
        throw std::runtime_error("dspark Q8_0 dequant: element count not a multiple of 32");
    const size_t n_blocks = n_elements / kQ8_0BlockElems;
    std::vector<float> out(n_elements);
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = src + b * kQ8_0BlockBytes;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const float d = dspark_fp16_to_f32(dh);
        float* dst = out.data() + b * kQ8_0BlockElems;
        for (size_t j = 0; j < kQ8_0BlockElems; ++j) {
            dst[j] = d * static_cast<float>(static_cast<int8_t>(blk[2 + j]));
        }
    }
    return out;
}

inline std::vector<uint16_t> dequant_q8_0_to_bf16(const uint8_t* src, uint64_t n_in, uint64_t n_out,
                                                  uint64_t pad_out = 0) {
    if (n_in % kQ8_0BlockElems != 0)
        throw std::runtime_error("dspark Q8_0 -> BF16: n_in not a multiple of 32");
    const uint64_t out_rows = std::max(n_out, pad_out);
    const size_t row_blocks = static_cast<size_t>(n_in / kQ8_0BlockElems);
    const size_t row_bytes = row_blocks * kQ8_0BlockBytes;
    std::vector<uint16_t> out(static_cast<size_t>(out_rows * n_in), 0);
    for (uint64_t r = 0; r < n_out; ++r) {
        const uint8_t* row_src = src + static_cast<size_t>(r) * row_bytes;
        uint16_t* row_dst = out.data() + static_cast<size_t>(r * n_in);
        for (size_t b = 0; b < row_blocks; ++b) {
            const uint8_t* blk = row_src + b * kQ8_0BlockBytes;
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            const float d = dspark_fp16_to_f32(dh);
            uint16_t* dst = row_dst + b * kQ8_0BlockElems;
            for (size_t j = 0; j < kQ8_0BlockElems; ++j) {
                dst[j] = dspark_f32_to_bf16(d * static_cast<float>(static_cast<int8_t>(blk[2 + j])));
            }
        }
    }
    return out;
}

inline void split_joint_proj_q8_0_to_bf16(const uint8_t* src, uint64_t R, uint64_t E,
                                          std::vector<uint16_t>& sp,
                                          std::vector<uint16_t>& h,
                                          std::vector<uint16_t>& c) {
    const uint64_t in = 2 * R + 2 * E;
    const uint64_t rows = 3 * R;
    if (in % kQ8_0BlockElems != 0)
        throw std::runtime_error("dspark joint_proj Q8_0: row width not a multiple of 32");
    const size_t row_bytes = static_cast<size_t>(in / kQ8_0BlockElems) * kQ8_0BlockBytes;
    sp.resize(static_cast<size_t>(rows * 2 * R));
    h.resize(static_cast<size_t>(rows * E));
    c.resize(static_cast<size_t>(rows * E));
    std::vector<uint16_t> row_bf16(static_cast<size_t>(in));
    for (uint64_t o = 0; o < rows; ++o) {
        const uint8_t* row_src = src + static_cast<size_t>(o) * row_bytes;
        const size_t row_blocks = static_cast<size_t>(in / kQ8_0BlockElems);
        for (size_t b = 0; b < row_blocks; ++b) {
            const uint8_t* blk = row_src + b * kQ8_0BlockBytes;
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            const float d = dspark_fp16_to_f32(dh);
            uint16_t* dst = row_bf16.data() + b * kQ8_0BlockElems;
            for (size_t j = 0; j < kQ8_0BlockElems; ++j) {
                dst[j] = dspark_f32_to_bf16(d * static_cast<float>(static_cast<int8_t>(blk[2 + j])));
            }
        }
        std::memcpy(&sp[static_cast<size_t>(o * 2 * R)], row_bf16.data(), static_cast<size_t>(2 * R) * 2);
        std::memcpy(&h[static_cast<size_t>(o * E)], row_bf16.data() + 2 * R, static_cast<size_t>(E) * 2);
        std::memcpy(&c[static_cast<size_t>(o * E)], row_bf16.data() + 2 * R + E, static_cast<size_t>(E) * 2);
    }
}

inline std::vector<uint8_t> copy_q8_0_padded(const uint8_t* src, uint64_t n_in, uint64_t n_out, uint64_t pad_out) {
    if (n_in % kQ8_0BlockElems != 0)
        throw std::runtime_error("dspark Q8_0 pad: n_in not a multiple of 32");
    const uint64_t out_rows = std::max(n_out, pad_out);
    const size_t row_bytes = static_cast<size_t>(n_in / kQ8_0BlockElems) * kQ8_0BlockBytes;
    std::vector<uint8_t> out(static_cast<size_t>(out_rows) * row_bytes, 0);
    if (n_out > 0) std::memcpy(out.data(), src, static_cast<size_t>(n_out) * row_bytes);
    return out;
}

}  // namespace strata::poly
