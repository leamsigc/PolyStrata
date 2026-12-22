// src/poly/hc_fp8.hpp - Opt-in row-scaled FP8 E4M3 Hyper-Connection (HC) rows and Tensor Core kernels
// for Qwen4 (--hc-fp8 / STRATA_POLY_HC_FP8=1, default OFF).
//
// Quantizes eligible HC matrices (F32, F16, BF16, Q8_0 -> E4M3 codes + per-row FP32 scale) at load time
// BEFORE fill_expert_cache() so freed VRAM automatically goes to GPU-resident routed experts (~320-345 MiB on
// BF16/F16 HC GGUFs; ~10-33 MiB on Q8_0 HC GGUFs while unlocking native sm_89/sm_120a FP8 Tensor Cores).
//
// Kernels:
//  - Prefill / wide GEMM: 64x128 FP8 TC tile (BM=64, BN=128, BK=64, 2 stages = 24 KiB SMEM, 2 CTAs/SM,
//    matching Basalt e33b9c73). Uses mma.sync.m16n8k32.row.col.f32.e4m3.e4m3.f32 on sm_89 and
//    kind::mxf8f6f4.block_scale (unit UE8M0 scale 0x7F, full-rate FP32 acc) on sm_120a.
//  - Decode / verify window (n = 1..16): fused norm+FP8 encode -> PDL weight-preloading down+SiLU(+Q8_1)
//    -> PDL weight-preloading up+sigmoid-gate+stream-mean(+Q8_1) chain (matching Basalt e55557b8).
//  - Clean fallback: if GPU < sm_89 or HIP/Metal/SYCL or opt-in flag is off, default path stays byte-identical.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::hc_fp8 {

/// PolyStrata-internal GGUF type sentinel for row-scaled FP8 E4M3 HC matrices.
/// Layout: uint8_t codes[n_out * n_in] at offset 0, followed at align16(n_out * n_in) by float scales[n_out].
constexpr uint32_t kTypeHcFp8 = 1003u;

/// Activation quantization group size along K (per-128-element FP32 scale for outlier immunity across HC streams).
constexpr int kActGroup = 128;

/// Maximum rows handled by the fused decode / verify-window HC chain (`n = 1..kMaxDecodeRows`).
constexpr int kMaxDecodeRows = 16;

/// Maximum split-K partitions used by the decode down-projection kernel.
constexpr int kMaxSplitK = 16;

/// Row stride in bytes for quantized E4M3 activations (padded up to a multiple of kActGroup = 128).
inline size_t act_row_stride(int64_t cols) noexcept {
    return (static_cast<size_t>(cols) + static_cast<size_t>(kActGroup - 1)) & ~static_cast<size_t>(kActGroup - 1);
}

/// Number of K-groups per row for activation scales.
inline int act_num_groups(int64_t cols) noexcept {
    return static_cast<int>(act_row_stride(cols) / static_cast<size_t>(kActGroup));
}

/// Total byte size of a packed row-scaled FP8 E4M3 weight matrix [n_out, n_in].
inline size_t packed_bytes(int64_t n_out, int64_t n_in) noexcept {
    const size_t code_bytes = static_cast<size_t>(n_out) * static_cast<size_t>(n_in);
    const size_t aligned = (code_bytes + 15u) & ~size_t(15);
    return aligned + static_cast<size_t>(n_out) * sizeof(float);
}

/// Pointer to the per-row FP32 scale array inside a packed kTypeHcFp8 buffer [n_out, n_in].
inline const float* weight_scales(const void* w, int64_t n_out, int64_t n_in) noexcept {
    const size_t code_bytes = static_cast<size_t>(n_out) * static_cast<size_t>(n_in);
    const size_t aligned = (code_bytes + 15u) & ~size_t(15);
    return reinterpret_cast<const float*>(static_cast<const uint8_t*>(w) + aligned);
}

inline float* weight_scales_mut(void* w, int64_t n_out, int64_t n_in) noexcept {
    const size_t code_bytes = static_cast<size_t>(n_out) * static_cast<size_t>(n_in);
    const size_t aligned = (code_bytes + 15u) & ~size_t(15);
    return reinterpret_cast<float*>(static_cast<uint8_t*>(w) + aligned);
}

/// Total byte size of quantized FP8 activation buffer for `rows` tokens of `cols` elements.
inline size_t act_bytes(int64_t rows, int64_t cols) noexcept {
    const size_t stride = act_row_stride(cols);
    const size_t ng = stride / static_cast<size_t>(kActGroup);
    return static_cast<size_t>(rows) * stride + static_cast<size_t>(rows) * ng * sizeof(float);
}

inline const float* act_scales(const void* act, int64_t rows, int64_t cols) noexcept {
    return reinterpret_cast<const float*>(static_cast<const uint8_t*>(act) +
                                          static_cast<size_t>(rows) * act_row_stride(cols));
}

inline float* act_scales_mut(void* act, int64_t rows, int64_t cols) noexcept {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(act) + static_cast<size_t>(rows) * act_row_stride(cols));
}

/// Eligible source GGUF types for --hc-fp8 conversion: F32 (0), F16 (1), Q8_0 (8), BF16 (30).
/// Excludes narrower k-quants (Q6_K/Q5_K/Q4_K) so --hc-fp8 never bloats VRAM on UD-IQ2_XS.
inline bool source_type_eligible(uint32_t gguf_type) noexcept {
    return gguf_type == 0u || gguf_type == 1u || gguf_type == 8u || gguf_type == 30u;
}

/// Exact IEEE/OCP E4M3 scalar conversions (host & reference).
uint8_t float_to_e4m3_rn(float x) noexcept;
float e4m3_to_float(uint8_t b) noexcept;

/// Quantizes `n_rows` FP32 rows of width `n_in` on CPU into packed row-scaled FP8 E4M3 format:
/// writes codes to `dst_codes[0 .. n_rows*n_in)` and per-row FP32 scales to `dst_scales[0 .. n_rows)`.
void quantize_rows_host(const float* src, int64_t n_rows, int64_t n_in, uint8_t* dst_codes, float* dst_scales) noexcept;

/// True when the active CUDA GPU supports native FP8 E4M3 Tensor Cores (Ada sm_89+ / Blackwell sm_120+).
/// Always false on < sm_89, HIP, Metal, and SYCL.
bool device_supported() noexcept;

/// True when STRATA_POLY_HC_FP8=1 is set in the environment (or overridden via set_override for tests).
bool env_enabled() noexcept;

/// Test override: -1 = read env, 0 = force OFF, 1 = force ON.
void set_override(int mode) noexcept;

/// Pre-initializes kernel attributes on the active device before CUDA Graph capture (no-op if unsupported).
void warm() noexcept;

/// Scratch bytes required for split-K partial sums in `down_silu_encode_pdl` for up to `max_rows` (<= 16).
inline size_t decode_part_bytes(int max_rows, int hc_lr, int hc) noexcept {
    const int n_out = hc_lr + hc;
    const int n_out_pad = (n_out + 31) & ~31;
    return static_cast<size_t>(kMaxSplitK) * static_cast<size_t>(max_rows) * static_cast<size_t>(n_out_pad) *
           sizeof(float);
}

/// Scratch bytes for atomic split-K completion counters (one unsigned per 32-row tile).
inline size_t decode_cnt_bytes(int hc_lr, int hc) noexcept {
    const int tiles = (hc_lr + hc + 31) / 32;
    return static_cast<size_t>(tiles > 0 ? tiles : 1) * sizeof(unsigned);
}

/// Quantizes FP32 rows [rows, cols] (`cols % 32 == 0`) into packed FP8 E4M3 codes + per-128 FP32 scales in `act_buf`.
void quantize_act_f32(const float* x, void* act_buf, int rows, int cols, void* stream);

/// General row-scaled FP8 E4M3 GEMM using pre-quantized activations in `act_buf`:
///   y[rows, n_out] = act[rows, n_in] * W_fp8[n_out, n_in]^T.
/// Automatically selects 64x128 FP8 TC (2 CTAs/SM) for wide/prefill and narrow TC tile for small `rows`.
void gemm_encoded(const void* w_fp8, const void* act_buf, float* y, int n_in, int n_out, int rows, void* stream);

/// Convenience wrapper: quantizes `x` into `act_buf` then computes `gemm_encoded`.
void gemm(const void* w_fp8, const float* x, void* act_buf, float* y, int n_in, int n_out, int rows, void* stream);

/// Fused Qwen4 HC residual-write (optional) + per-stream RMSNorm + E4M3 activation encoding:
///   When `block_out != nullptr && prev_inject != nullptr`:
///     r_io[t, c, d] += block_out[t, d] * 2 * sigmoid(prev_inject[t, c] / hc)
///   Always writes:
///     xn[t, c, d] = r_io[t, c, d] * rsqrt(mean(r_io[t, c]^2) + eps) * w_norm[c, d]
///     act_buf     = E4M3 + per-128 FP32 scale encoding of xn[0..rows-1, 0..hc*n_embd-1]
/// Safe for CUDA Graph capture and PDL.
void norm_encode(float* r_io, const float* block_out, const float* prev_inject, const float* w_norm,
                 float* xn, void* act_buf, int n_embd, int hc, int rows, float eps, void* stream);

/// Fused Qwen4 HC FP8 decode down(+inject) projection with PDL weight preload, deterministic split-K,
/// SiLU(y / hc), optional `out_inj` split, and optional direct Q8_1 quantization of `gr_lo` (for hybrid Q6_K up).
/// Requires `1 <= rows <= kMaxDecodeRows`, `(hc * n_embd) % 32 == 0`, `hc_lr % 32 == 0`.
bool down_silu_encode_pdl(const void* w_down_fp8, const void* act_buf, float* gr_lo, void* out_lo_q8,
                          float* out_inj, float* part_buf, unsigned* cnt_buf,
                          int n_in, int hc_lr, int hc, bool has_inject, int rows, void* stream);

/// Fused Qwen4 HC FP8 decode up projection with PDL weight preload, on-the-fly SMEM E4M3 quantization of `gr_lo`,
/// sigmoid(gate) * xn stream mean, and optional direct Q8_1 quantization into `out_xq` (0 atomics, 0 extra launch).
/// Requires `1 <= rows <= kMaxDecodeRows`, `n_embd % 32 == 0`, `hc_lr % 32 == 0`, `1 <= hc <= 8`.
bool up_gate_mean_pdl(const void* w_up_fp8, const float* gr_lo, const float* gr_xn,
                      float* out_mixed, void* out_xq, int n_embd, int hc, int hc_lr, int rows, void* stream);

}  // namespace strata::poly::hc_fp8
