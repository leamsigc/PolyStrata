// src/poly/checkpoint_dtype.hpp - host checkpoint state precision (F32 / BF16 / Q8_0) and parallel pack/unpack helpers.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::poly {

/// Host conversation checkpoint recurrent-state precision (opt-in via --checkpoint-dtype f32|bf16|q8_0).
/// kBF16 halves recurrent state RAM (7-bit mantissa, lossy for recurrent/GDN state); kQ8_0 quantizes
/// each 32-float block to symmetric INT8 with a BF16 scale (full FP32 dynamic range, ~3.76x smaller than F32).
/// Architecture extra_bytes() (int32 PLE rings, SWA KV rings, indexer tails) are always preserved verbatim.
enum class CheckpointDtype : uint8_t { kF32 = 0, kBF16 = 1, kQ8_0 = 2 };

inline const char* checkpoint_dtype_name(CheckpointDtype dt) noexcept {
    switch (dt) {
        case CheckpointDtype::kBF16: return "bf16";
        case CheckpointDtype::kQ8_0: return "q8_0";
        case CheckpointDtype::kF32: return "f32";
    }
    return "f32";
}

inline size_t checkpoint_state_data_bytes(size_t state_n, CheckpointDtype dt) noexcept {
    switch (dt) {
        case CheckpointDtype::kF32: return state_n * sizeof(float);
        case CheckpointDtype::kBF16: return state_n * sizeof(uint16_t);
        case CheckpointDtype::kQ8_0: return ((state_n + 31) / 32) * sizeof(uint16_t) + state_n;
    }
    return state_n * sizeof(float);
}

/// IEEE-754 FP32 bits -> BF16 with round-to-nearest ties-to-even and quiet-NaN preservation
/// (identical rounding semantics to bf16_of() in gguf_types.hpp; never turns sNaN into Inf).
inline uint16_t f32_bits_to_bf16(uint32_t u) noexcept {
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

inline uint32_t bf16_to_f32_bits(uint16_t b) noexcept { return static_cast<uint32_t>(b) << 16; }

/// Pack raw GPU checkpoint bytes ([state_n FP32 floats][extra verbatim bytes]) into BF16 layout
/// ([state_n BF16 uint16s][extra verbatim bytes]). Alignment-agnostic (memcpy-safe) and parallelizable
/// via `run_chunks(int n_chunks, Fn&& chunk_fn)`.
template<class RunChunks>
inline void pack_state_f32_to_bf16(const uint8_t* raw, uint8_t* dst, size_t state_n, size_t extra,
                                   RunChunks&& run_chunks) {
    constexpr size_t kChunkFloats = size_t(256) << 10;   // 256K floats = 1 MiB src -> 512 KiB dst per chunk
    if (state_n > 0) {
        const int pieces = static_cast<int>((state_n + kChunkFloats - 1) / kChunkFloats);
        run_chunks(pieces, [&](int i) {
            const size_t at = static_cast<size_t>(i) * kChunkFloats;
            const size_t n = std::min(kChunkFloats, state_n - at);
            const uint8_t* src_p = raw + at * sizeof(float);
            uint8_t* dst_p = dst + at * sizeof(uint16_t);
            for (size_t k = 0; k < n; ++k) {
                uint32_t u = 0;
                std::memcpy(&u, src_p + k * sizeof(uint32_t), sizeof(uint32_t));
                const uint16_t b = f32_bits_to_bf16(u);
                std::memcpy(dst_p + k * sizeof(uint16_t), &b, sizeof(uint16_t));
            }
        });
    }
    if (extra > 0) {
        constexpr size_t kPiece = size_t(1) << 20;
        const uint8_t* extra_src = raw + state_n * sizeof(float);
        uint8_t* extra_dst = dst + state_n * sizeof(uint16_t);
        const int pieces = static_cast<int>((extra + kPiece - 1) / kPiece);
        run_chunks(pieces, [&](int i) {
            const size_t at = static_cast<size_t>(i) * kPiece;
            std::memcpy(extra_dst + at, extra_src + at, std::min(kPiece, extra - at));
        });
    }
}

/// Unpack BF16 recurrent state ([state_n BF16 uint16s]) into raw FP32 floats ([state_n FP32 floats]).
/// Caller handles trailing `extra` bytes separately (e.g. via load_extra(src + state_n * 2, pos)).
template<class RunChunks>
inline void unpack_state_bf16_to_f32(const uint8_t* src, uint8_t* raw_dst, size_t state_n, RunChunks&& run_chunks) {
    constexpr size_t kChunkFloats = size_t(256) << 10;   // 256K floats = 512 KiB src -> 1 MiB dst per chunk
    if (state_n == 0) return;
    const int pieces = static_cast<int>((state_n + kChunkFloats - 1) / kChunkFloats);
    run_chunks(pieces, [&](int i) {
        const size_t at = static_cast<size_t>(i) * kChunkFloats;
        const size_t n = std::min(kChunkFloats, state_n - at);
        const uint8_t* src_p = src + at * sizeof(uint16_t);
        uint8_t* dst_p = raw_dst + at * sizeof(uint32_t);
        for (size_t k = 0; k < n; ++k) {
            uint16_t b = 0;
            std::memcpy(&b, src_p + k * sizeof(uint16_t), sizeof(uint16_t));
            const uint32_t u = bf16_to_f32_bits(b);
            std::memcpy(dst_p + k * sizeof(uint32_t), &u, sizeof(uint32_t));
        }
    });
}

/// Pack a single block of `m` (1 <= m <= 32) FP32 floats into [2B BF16 scale][m x int8_t].
/// Alignment-agnostic (memcpy-safe). Non-finite inputs (NaN/Inf) are sanitized to 0; all-zero blocks
/// store scale = 0 and zero codes. BF16 scale preserves full FP32 exponent range (~1e-38..3.4e38).
inline void pack_q8_0_bf16_block(const uint8_t* src_p, uint8_t* dst_p, size_t m) noexcept {
    float vals[32];
    float max_abs = 0.0f;
    for (size_t j = 0; j < m; ++j) {
        float v = 0.0f;
        std::memcpy(&v, src_p + j * sizeof(float), sizeof(float));
        if (std::isfinite(v)) {
            vals[j] = v;
            const float a = std::fabs(v);
            if (a > max_abs) max_abs = a;
        } else {
            vals[j] = 0.0f;
        }
    }
    if (max_abs == 0.0f) {
        const uint16_t zero = 0;
        std::memcpy(dst_p, &zero, sizeof(uint16_t));
        std::memset(dst_p + sizeof(uint16_t), 0, m);
        return;
    }
    const float raw_scale = max_abs / 127.0f;
    uint32_t raw_bits = 0;
    std::memcpy(&raw_bits, &raw_scale, sizeof(uint32_t));
    const uint16_t s_bf16 = f32_bits_to_bf16(raw_bits);
    const uint32_t s_bits = bf16_to_f32_bits(s_bf16);
    float scale = 0.0f;
    std::memcpy(&scale, &s_bits, sizeof(float));
    if (s_bf16 == 0 || scale <= 0.0f || !std::isfinite(scale)) {
        const uint16_t zero = 0;
        std::memcpy(dst_p, &zero, sizeof(uint16_t));
        std::memset(dst_p + sizeof(uint16_t), 0, m);
        return;
    }
    std::memcpy(dst_p, &s_bf16, sizeof(uint16_t));
    const bool use_mul = scale >= 1e-30f;
    const float inv_scale = use_mul ? (1.0f / scale) : 0.0f;
    for (size_t j = 0; j < m; ++j) {
        float scaled = use_mul ? (vals[j] * inv_scale) : (vals[j] / scale);
        if (scaled > 127.0f) scaled = 127.0f;
        else if (scaled < -127.0f) scaled = -127.0f;
        const int qi = static_cast<int>(scaled + (scaled >= 0.0f ? 0.5f : -0.5f));
        dst_p[sizeof(uint16_t) + j] = static_cast<uint8_t>(static_cast<int8_t>(qi));
    }
}

/// Unpack a single Q8_0 (BF16 scale) block of `m` (1 <= m <= 32) values back to FP32 floats.
inline void unpack_q8_0_bf16_block(const uint8_t* src_p, uint8_t* dst_p, size_t m) noexcept {
    uint16_t s_bf16 = 0;
    std::memcpy(&s_bf16, src_p, sizeof(uint16_t));
    const uint32_t s_bits = bf16_to_f32_bits(s_bf16);
    float scale = 0.0f;
    std::memcpy(&scale, &s_bits, sizeof(float));
    if (s_bf16 == 0 || !std::isfinite(scale)) {
        std::memset(dst_p, 0, m * sizeof(float));
        return;
    }
    const int8_t* q = reinterpret_cast<const int8_t*>(src_p + sizeof(uint16_t));
    for (size_t j = 0; j < m; ++j) {
        const float v = static_cast<float>(q[j]) * scale;
        std::memcpy(dst_p + j * sizeof(float), &v, sizeof(float));
    }
}

/// Pack `n` contiguous FP32 floats into Q8_0 (BF16 scale) format (`checkpoint_state_data_bytes(n, kQ8_0)` bytes).
inline void pack_q8_0_bf16_floats(const float* src, uint8_t* dst, size_t n) noexcept {
    constexpr size_t kBlk = 32;
    constexpr size_t kBlkBytes = sizeof(uint16_t) + kBlk;
    const uint8_t* src_b = reinterpret_cast<const uint8_t*>(src);
    const size_t n_blocks = (n + kBlk - 1) / kBlk;
    for (size_t b = 0; b < n_blocks; ++b) {
        const size_t at = b * kBlk;
        const size_t m = std::min(kBlk, n - at);
        pack_q8_0_bf16_block(src_b + at * sizeof(float), dst + b * kBlkBytes, m);
    }
}

/// Unpack Q8_0 (BF16 scale) bytes back into `n` contiguous FP32 floats.
inline void unpack_q8_0_bf16_floats(const uint8_t* src, float* dst, size_t n) noexcept {
    constexpr size_t kBlk = 32;
    constexpr size_t kBlkBytes = sizeof(uint16_t) + kBlk;
    uint8_t* dst_b = reinterpret_cast<uint8_t*>(dst);
    const size_t n_blocks = (n + kBlk - 1) / kBlk;
    for (size_t b = 0; b < n_blocks; ++b) {
        const size_t at = b * kBlk;
        const size_t m = std::min(kBlk, n - at);
        unpack_q8_0_bf16_block(src + b * kBlkBytes, dst_b + at * sizeof(float), m);
    }
}

/// Pack raw GPU checkpoint bytes ([state_n FP32 floats][extra verbatim bytes]) into Q8_0 (BF16 scale) layout
/// ([ceil(state_n/32) blocks of (2B BF16 scale + <=32 int8s)][extra verbatim bytes]).
template<class RunChunks>
inline void pack_state_f32_to_q8_0(const uint8_t* raw, uint8_t* dst, size_t state_n, size_t extra,
                                   RunChunks&& run_chunks) {
    constexpr size_t kBlk = 32;
    constexpr size_t kBlkBytes = sizeof(uint16_t) + kBlk;
    constexpr size_t kChunkBlocks = 8192;   // 256K floats = 1 MiB src -> ~272 KiB dst per chunk
    if (state_n > 0) {
        const size_t n_blocks = (state_n + kBlk - 1) / kBlk;
        const int pieces = static_cast<int>((n_blocks + kChunkBlocks - 1) / kChunkBlocks);
        run_chunks(pieces, [&](int i) {
            const size_t b0 = static_cast<size_t>(i) * kChunkBlocks;
            const size_t b1 = std::min(n_blocks, b0 + kChunkBlocks);
            for (size_t b = b0; b < b1; ++b) {
                const size_t at = b * kBlk;
                const size_t m = std::min(kBlk, state_n - at);
                pack_q8_0_bf16_block(raw + at * sizeof(float), dst + b * kBlkBytes, m);
            }
        });
    }
    if (extra > 0) {
        constexpr size_t kPiece = size_t(1) << 20;
        const uint8_t* extra_src = raw + state_n * sizeof(float);
        uint8_t* extra_dst = dst + checkpoint_state_data_bytes(state_n, CheckpointDtype::kQ8_0);
        const int pieces = static_cast<int>((extra + kPiece - 1) / kPiece);
        run_chunks(pieces, [&](int i) {
            const size_t at = static_cast<size_t>(i) * kPiece;
            std::memcpy(extra_dst + at, extra_src + at, std::min(kPiece, extra - at));
        });
    }
}

/// Unpack Q8_0 (BF16 scale) recurrent state into raw FP32 floats ([state_n FP32 floats]).
/// Caller handles trailing `extra` bytes separately (e.g. via load_extra(src + card_state_data_bytes(), pos)).
template<class RunChunks>
inline void unpack_state_q8_0_to_f32(const uint8_t* src, uint8_t* raw_dst, size_t state_n, RunChunks&& run_chunks) {
    constexpr size_t kBlk = 32;
    constexpr size_t kBlkBytes = sizeof(uint16_t) + kBlk;
    constexpr size_t kChunkBlocks = 8192;
    if (state_n == 0) return;
    const size_t n_blocks = (state_n + kBlk - 1) / kBlk;
    const int pieces = static_cast<int>((n_blocks + kChunkBlocks - 1) / kChunkBlocks);
    run_chunks(pieces, [&](int i) {
        const size_t b0 = static_cast<size_t>(i) * kChunkBlocks;
        const size_t b1 = std::min(n_blocks, b0 + kChunkBlocks);
        for (size_t b = b0; b < b1; ++b) {
            const size_t at = b * kBlk;
            const size_t m = std::min(kBlk, state_n - at);
            unpack_q8_0_bf16_block(src + b * kBlkBytes, raw_dst + at * sizeof(float), m);
        }
    });
}

}  // namespace strata::poly
