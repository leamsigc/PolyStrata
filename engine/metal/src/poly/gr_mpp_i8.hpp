// metal/src/poly/gr_mpp_i8.hpp - Apple10 Metal 4 prefill Gated Residual acceleration (STRATA_METAL_PREFILL_A10_GR,
// STRATA_METAL_GR_PREFILL_I8, STRATA_METAL_GR_PREFILL_I8_V2):
//   1) Zero-extra-VRAM fused GR up-projection + sigmoid gate-mean via Metal 4 MPP (FP16 / INT8 V1 / INT8 V2)
//      reusing Qwen4's existing gr_lo_, gr_lo_inj_, gr_gate_, and mqx_ buffers.
//   2) 1-TG-per-row 4-stream register-resident RMSNorm (+optional residual write) -> FP16 mqx_ (and optional dual
//      Row-INT8 output via DenseI8PrequantSlot).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Independent env switch (STRATA_METAL_PREFILL_A10_GR, default ON when STRATA_METAL_PREFILL_A10=1 on Apple10).
/// Returns true only when metal_prefill_a10_enabled(), STRATA_METAL_PREFILL_A10_GR != 0, AND gr_mpp_i8 pipelines compile.
/// On non-Apple10 GPUs or when disabled: allocates 0 bytes and compiles 0 Metal 4 pipelines.
bool metal_prefill_a10_gr_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_PREFILL_A10_GR (-1 = env default, 0 = off, 1 = on).
void metal_prefill_a10_gr_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_GR_PREFILL_I8, default OFF):
/// Zero-barrier/zero-TGSM INT8 GR up+gate-mean (K=256) + dual-output gr_{write_}norm_half_4s_i8
/// skipping poly_half_to_i8_row via DenseI8XCache pre-quantization.
/// Returns true only when metal_prefill_a10_gr_enabled(), STRATA_METAL_GR_PREFILL_I8 == 1, AND GR INT8 pipelines compile.
bool metal_gr_prefill_i8_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_PREFILL_I8 (-1 = env default, 0 = off, 1 = on).
void metal_gr_prefill_i8_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_GR_PREFILL_I8_V2, default OFF):
/// 4-SG 64x64x256 TGSM-staged INT8 GR up+gate-mean V2 (hc_lr == 256) with 8-wide uint4 xn_h loads
/// and clamped fast::exp2 sigmoid.
/// Returns true only when metal_gr_prefill_i8_enabled(), STRATA_METAL_GR_PREFILL_I8_V2 == 1, AND V2 pipeline compiles.
bool metal_gr_prefill_i8_v2_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_PREFILL_I8_V2 (-1 = env default, 0 = off, 1 = on).
void metal_gr_prefill_i8_v2_set_override(int v) noexcept;

/// Compile all gr_mpp_i8 pipelines once when metal_prefill_a10_gr_enabled(). Zero-cost immediate return when disabled
/// or on non-Apple10. Allocates 0 persistent GPU bytes.
void warm_gr_mpp_i8_pipelines();

/// 1-TG-per-row 4-stream GR RMSNorm -> FP16 mq (+ optional FP32 xn or inv_out).
/// Returns false before dispatching if disabled or ineligible (caller falls back to legacy q4_gr_norm_half).
bool metal_gr_mpp_norm_half_4s(const float* r, const float* w_norm, float* xn, void* mq,
                               int n_embd, int hc, int rows, float eps, void* stream, float* inv = nullptr);

/// 1-TG-per-row 4-stream GR residual write + RMSNorm -> FP16 mq (+ optional FP32 xn or inv_out).
/// Reads block_out once per element across all 4 streams with 1 TG barrier per row.
/// Returns false before dispatching if disabled or ineligible (caller falls back to legacy q4_gr_write_norm_half).
bool metal_gr_mpp_write_norm_half_4s(float* r, const float* block_out, const float* prev_inject,
                                     const float* w_norm, float* xn, void* mq,
                                     int n_embd, int hc, int rows, float eps, void* stream, float* inv = nullptr);

/// Zero-extra-VRAM fused GR (split+)SiLU + Q8_0 / TileQ8_0_K8 dequant(w_up) + Metal 4 MPP up+gate-mean.
/// - has_split == true: reads FP32 lo_in[rows, hc_lr + hc], writes optional out_inj[rows, hc] and lo into lo_h_scratch.
/// - has_split == false: reads FP32 lo_in[rows, hc_lr], writes lo into lo_h_scratch (must not alias lo_in).
/// - w_up_q8: Q8_0 or TileQ8_0_K8 weights [4 * n_embd, hc_lr]; dequantized into w_up_h_scratch (reuses gr_gate_; requires 2*rows >= hc_lr).
/// - xn_h: FP16 normalized streams [rows, 4, n_embd] (reuses mqx_ left intact after lin(w.down_inject / w.down)).
/// Returns false before dispatching anything if disabled or any precondition fails.
bool metal_gr_mpp_up_gate_mean(bool has_split, const float* lo_in, void* lo_h_scratch, float* out_inj,
                               const void* w_up_q8, void* w_up_h_scratch, const void* xn_h,
                               float* out_mixed, int n_embd, int hc, int hc_lr, int rows, void* stream);

namespace metal_detail {

/// Embedded/read MSL source for gr_mpp_i8.metal (for compile-checks and parity tests).
const std::string& gr_mpp_i8_source();

/// Pure env/override check for STRATA_METAL_PREFILL_A10_GR (independent of PREFILL_A10 master / Apple10).
bool prefill_a10_gr_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_GR_PREFILL_I8 (independent of PREFILL_A10 / GR master).
bool gr_prefill_i8_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_GR_PREFILL_I8_V2 (independent of PREFILL_A10 / GR / GR_I8 master).
bool gr_prefill_i8_v2_flag_on() noexcept;

/// Direct raw launchers for unit parity tests & micro-benchmarks (bypass Apple10 policy gate).
void gr_mpp_norm_half_4s_raw(const float* r, const float* w_norm, float* xn, void* mq,
                             int n_embd, int rows, float eps, void* stream, float* inv = nullptr);
void gr_mpp_write_norm_half_4s_raw(float* r, const float* block_out, const float* prev_inject,
                                   const float* w_norm, float* xn, void* mq,
                                   int n_embd, int rows, float eps, void* stream, float* inv = nullptr);
void gr_mpp_norm_half_4s_i8_raw(const float* r, const float* w_norm, float* xn, void* mq,
                                void* x_i8, void* xs, int n_embd, int rows, float eps, void* stream,
                                float* inv = nullptr);
void gr_mpp_write_norm_half_4s_i8_raw(float* r, const float* block_out, const float* prev_inject,
                                      const float* w_norm, float* xn, void* mq, void* x_i8, void* xs,
                                      int n_embd, int rows, float eps, void* stream, float* inv = nullptr);
void gr_mpp_split_silu_h_raw(const float* lo_inj, void* lo_h, float* out_inj,
                             int hc_lr, int hc, int rows, void* stream);
void gr_mpp_silu_h_raw(const float* lo, void* lo_h,
                       int hc_lr, int hc, int rows, void* stream);
void gr_mpp_dequant_q8_0_to_half_raw(const void* w_q8, void* dst_h,
                                     int no, int ni, void* stream);
void gr_mpp_up_gate_mean_f16_raw(const void* lo_h, const void* w_up_h, const void* xn_h,
                                 float* out_mixed, int n_embd, int hc_lr, int rows, void* stream);
void gr_mpp_split_silu_i8_k256_raw(const float* lo_inj, void* lo_i8, void* lo_s, float* out_inj,
                                   int hc_lr, int hc, int rows, void* stream);
void gr_mpp_silu_i8_k256_raw(const float* lo, void* lo_i8, void* lo_s,
                             int hc_lr, int hc, int rows, void* stream);
void gr_mpp_dequant_q8_0_to_i8_k256_raw(const void* w_q8, void* dst_i8, void* dst_s,
                                        int no, int ni, void* stream, bool is_k8 = false);
void gr_mpp_up_gate_mean_i8_raw(const void* lo_i8, const void* lo_s, const void* w_up_i8, const void* w_up_s,
                                const void* xn_h, float* out_mixed, int n_embd, int hc_lr, int rows, void* stream);
void gr_mpp_up_gate_mean_i8_v2_raw(const void* lo_i8, const void* lo_s, const void* w_up_i8, const void* w_up_s,
                                   const void* xn_h, float* out_mixed, int n_embd, int hc_lr, int rows, void* stream);

}  // namespace metal_detail
}  // namespace strata::poly
