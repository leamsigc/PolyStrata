// src/poly/mmq_hip_wmma.hpp - Poly-owned compact-LDS (K_STAGE=128, <32 KiB -> 2 blocks/WGP) AMD gfx11/gfx12
// Wave32 INT8 WMMA grouped GEMM & fused Gated-Residual up+gate+mean for Q8_0 (8), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14).
// Unlocks NJ=8 (128x64 tiles) for Q3_K/Q4_K/Q5_K and doubles WGP occupancy (16 waves/WGP) across all 5 types.
// Opt-out via STRATA_POLY_HIP_I8_K128=0.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

bool hip_i8_k128_enabled();
void hip_i8_k128_override(int mode);

/// Returns true if launched, false to fall back to strata::kernels::gemm_iq_i8_grouped.
bool hip_i8_k128_grouped(int ty, const void* W, size_t mat_bytes, int n_out, int K,
                         const void* xq, int64_t total_rows, const int32_t* bounds,
                         int n_mats, int max_rows, const int32_t* ids, float* Y, int64_t ldy,
                         void* stream, const int32_t* from = nullptr, const int64_t* at = nullptr);

/// Fused Qwen4 prefill GR up-projection + sigmoid(gate) * gr_xn mean across hc=4 streams (hc_lr=256).
/// Eliminates the [rows x hc * n_embd] gr_gate_ DRAM write+read round-trip (40.96 GB saved at 8K prefill).
/// Returns true if launched, false to fall back to lin(w.up) + q4_gr_gate_mean_quant.
bool hip_gr_up_gate_mean_k128(int ty, const void* W_up, int n_embd, int hc, int hc_lr,
                              const void* lo_xq, const float* gr_xn, float* out_mixed,
                              int rows, void* stream);

// ---- RDNA3 / RDNA3.5 (gfx11) Wave32 F16 WMMA Prefill Kernels (STRATA_POLY_HIP_F16_WMMA) ----
// On gfx11 (Strix Halo gfx1151), F16 WMMA and INT8 WMMA have identical peak throughput (~55 TFLOPS),
// but F16 WMMA avoids INT8's per-32-K INT32->F32 rescaling & asymmetric offset epilogue and enables
// half-decode + v_permlanex16 + paired 8+8 Gate/Up register-resident SwiGLU.

bool hip_f16_wmma_enabled();
void hip_f16_wmma_override(int mode);
int hip_f16_wmma_mask();

bool hip_f16_wmma_dense_takes(int ty, int n_out, int K);
bool hip_f16_wmma_moe_pair_takes(int gu_type, int n_embd);
bool hip_f16_wmma_moe_down_takes(int d_type, int n_ff);

/// Convert [rows, K] FP32 rows (optionally gathered by ids[rows]) into contiguous FP16 rows.
void hip_f32_to_f16_rows(const float* x, void* dst_f16, int rows, int K, int64_t ld,
                         void* stream, const int32_t* ids = nullptr);

/// Single-matrix Dense F16 WMMA GEMM: Y[rows, ldy] = X_f16[rows, x_stride_h] @ W^T.
/// Supports Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), F16 (1), BF16 (30).
bool hip_f16_wmma_dense(int ty, const void* W, int n_out, int K, const void* x_f16,
                        int rows, float* Y, int64_t ldy, void* stream,
                        int x_stride_h = 0);

/// Fused Qwen4 prefill GR down+inject projection (Q8_0, n_out=260, hc_lr=256, hc=4) + SiLU(/hc) -> F16 lo + F32 inj.
/// Reads gr_xn_f16 ONCE from DRAM (1 CTA owns all 260 outputs x 32 tokens, W stays 100% in MALL).
bool hip_f16_wmma_hc_down_inject(int ty, const void* W_di, int hc_lr, int hc, int K,
                                 const void* gr_xn_f16, void* out_lo_f16, float* out_inj,
                                 int rows, void* stream);

/// Fused Qwen4 prefill GR up-projection (Q8_0, hc=4, hc_lr=256) using F16 WMMA.
/// Reads F16 lo [rows, 256] and FP32 (or F16 when gr_xn_is_f16) gr_xn [rows, 4, n_embd].
/// Writes FP32 out_mixed [rows, n_embd] and optionally FP16 out_f16 [rows, n_embd].
bool hip_f16_wmma_gr_up_gate_mean(int ty, const void* W_up, int n_embd, int hc, int hc_lr,
                                  const void* lo_f16, const void* gr_xn, bool gr_xn_is_f16,
                                  float* out_mixed, void* out_f16, int rows, void* stream);

/// Paired Routed MoE Gate + Up + SwiGLU (+ optional clamp) -> F16 [rc, n_ff] in 1 launch.
/// tiles[t] = (uint32_t)g | ((uint32_t)tile_j << 16), slot_at[g] = byte offset from slot0.
bool hip_f16_wmma_moe_pair(int gu_type, const void* slot0, const int64_t* slot_at, size_t up_off,
                           int n_ff, int n_embd, const void* x_f16,
                           const uint32_t* tiles, int n_tiles, const int32_t* bounds,
                           const int32_t* rows_in, void* out_f16, float clamp_limit, void* stream);

/// Routed MoE Down projection -> F16 or FP32 [rr, n_embd] scattered by rows_out in 1 launch.
bool hip_f16_wmma_moe_down(int d_type, const void* slot0, const int64_t* slot_at, size_t down_off,
                           int n_embd, int n_ff, const void* x_f16,
                           const uint32_t* tiles, int n_tiles, const int32_t* bounds,
                           const int32_t* rows_out, void* out, bool out_is_f16, void* stream);

/// Weighted MoE combine reading FP16 dx_f16 [n_tok, n_used, n_embd] -> FP32 out [n_tok, n_embd].
void hip_moe_sum_f16(const void* dx_f16, const float* weights, float* out,
                     int n_embd, int n_used, int n_tok, void* stream);

// ---- RDNA3 / RDNA3.5 (gfx11) Wave32 Q8_0 Load-Ahead Decode GEMV (STRATA_POLY_HIP_Q8_GEMV) ----
// Replaces native_small_mmvq* for Q8_0 dense projections at n=1..8 with 128-bit load-ahead + DPP XorLane.
bool hip_q8_gemv_enabled();

struct HipQ8Many {
    const void* w[6];
    float* y[6];
    int n_out[6];
    int count = 0;
};

bool hip_q8_mmvq_ahead(const void* W, const void* x_q8_1, float* Y,
                       int n_in, int n_out, int rows, void* stream);

bool hip_q8_mmvq_many_ahead(const HipQ8Many& many, const void* x_q8_1,
                            int n_in, int rows, void* stream);

// ---- RDNA3 / RDNA3.5 (gfx11) Q6_K LM Head GEMV (n=1..2) & INT8 WMMA (n=3..64) (STRATA_POLY_HIP_Q6K_HEAD) ----
bool hip_q6k_head_enabled();
bool hip_q6k_head_gemv(const void* W_q6k, const void* x_q8_1, float* Y,
                       int n_in, int n_out, int rows, void* stream);
bool hip_q6k_head_wmma(const void* W_q6k, const void* x_q8_1, float* Y,
                       int n_in, int n_out, int rows, void* stream);
bool hip_q6k_head_mul(const void* W_q6k, const void* x_q8_1, float* Y,
                      int n_in, int n_out, int rows, void* stream);

}  // namespace strata::poly
