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

/// Convert [rows, K] FP32 rows (optionally gathered by ids[rows]) into FP16 rows (stride dst_stride_h, default K).
void hip_f32_to_f16_rows(const float* x, void* dst_f16, int rows, int K, int64_t ld,
                         void* stream, const int32_t* ids = nullptr, int dst_stride_h = 0);

/// Fused SwiGLU + clamp -> FP16 [n] (e.g. Shared Expert gate*silu*up directly to F16 without FP32 round-trip).
void hip_swiglu_clamp_f16(const float* gate, const float* up, void* out_f16,
                          size_t n, float clamp_limit, void* stream);

/// Single-matrix Dense F16 WMMA GEMM: Y[rows, ldy] = X_f16[rows, x_stride_h] @ W^T.
/// Supports Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), F16 (1), BF16 (30).
/// Optional first_row_tile / row_tiles_limit allow splitting wide Q8_0 outputs (e.g. GDN QKV vs Z) across streams.
bool hip_f16_wmma_dense(int ty, const void* W, int n_out, int K, const void* x_f16,
                        int rows, float* Y, int64_t ldy, void* stream,
                        int x_stride_h = 0, int first_row_tile = 0, int row_tiles_limit = 0);

/// Fused Qwen4 prefill GR down+inject projection (Q8_0, n_out=260, hc_lr=256, hc=4) + SiLU(/hc) -> F16 lo + F32 inj.
/// Optional x_stride_h (>= K, e.g. K+32) avoids 16 KiB cache-set/DRAM-bank aliasing on K=8192 F16 inputs.
bool hip_f16_wmma_hc_down_inject(int ty, const void* W_di, int hc_lr, int hc, int K,
                                 const void* gr_xn_f16, void* out_lo_f16, float* out_inj,
                                 int rows, void* stream, int x_stride_h = 0);

/// Fused Qwen4 prefill GR up-projection (Q8_0, hc=4, hc_lr=256) using F16 WMMA.
/// Reads F16 lo [rows, 256] and FP32 (or F16 when gr_xn_is_f16) gr_xn [rows, 4, n_embd] (row stride gr_xn_stride).
/// Writes FP32 out_mixed [rows, n_embd] (optional if out_f16 set) and optionally FP16 out_f16 [rows, out_f16_stride].
bool hip_f16_wmma_gr_up_gate_mean(int ty, const void* W_up, int n_embd, int hc, int hc_lr,
                                  const void* lo_f16, const void* gr_xn, bool gr_xn_is_f16,
                                  float* out_mixed, void* out_f16, int rows, void* stream,
                                  int gr_xn_stride = 0, int out_f16_stride = 0);

/// Paired Routed MoE Gate + Up + SwiGLU (+ optional clamp) -> F16 [rc, n_ff] in 1 launch.
/// tiles[t] = (uint32_t)g | ((uint32_t)tile_j << 16), slot_at[g] = byte offset from slot0.
bool hip_f16_wmma_moe_pair(int gu_type, const void* slot0, const int64_t* slot_at, size_t up_off,
                           int n_ff, int n_embd, const void* x_f16,
                           const uint32_t* tiles, int n_tiles, const int32_t* bounds,
                           const int32_t* rows_in, void* out_f16, float clamp_limit, void* stream,
                           int x_stride_h = 0);

/// Routed MoE Down projection -> F16 or FP32 [rr, n_embd] scattered by rows_out in 1 launch.
bool hip_f16_wmma_moe_down(int d_type, const void* slot0, const int64_t* slot_at, size_t down_off,
                           int n_embd, int n_ff, const void* x_f16,
                           const uint32_t* tiles, int n_tiles, const int32_t* bounds,
                           const int32_t* rows_out, void* out, bool out_is_f16, void* stream);

/// Weighted MoE combine reading FP16 dx_f16 [n_tok, n_used, n_embd] -> FP32 out [n_tok, n_embd].
/// If sh_gate != nullptr, fuses out[t] = out[t] * sigmoid(sh_gate[t]) + sum_k w_k * dx_k.
void hip_moe_sum_f16(const void* dx_f16, const float* weights, float* out,
                     int n_embd, int n_used, int n_tok, void* stream,
                     const float* sh_gate = nullptr);

/// Fused Qwen4 QSA Q/Gate/K/V Q8_0 projection + per-head RMSNorm + Neox RoPE (head_dim=256, n_rot=64) + direct FP16 KV append.
/// Reads raw Q8_0 wq/wk/wv with zero repacking, writes Q -> q_out, Gate (odd tiles only) -> qg_out, K/V -> k_cache/v_cache at pos.
bool hip_f16_wmma_attn_qkv_norm_rope(const void* wq, const void* wk, const void* wv,
                                     const void* x_f16, const float* q_norm, const float* k_norm,
                                     float* q_out, float* qg_out, void* k_cache, void* v_cache,
                                     int n_head, int n_kv, int K, int rows,
                                     int64_t pos, float theta_scale, float rms_eps,
                                     void* stream, int x_stride_h = 0);

/// Native BF16 WMMA GEMM on gfx11 (no FP16 downcast!): Y[rows, ldy] = scale * (X_bf16[rows, K] @ W_bf16[n_out, K]^T).
/// Replaces hip_wmma_gemm_128x128_bk64<bf16> with compact-LDS 2-blk/WGP tiles (router, idx_q, idx_k, PLE).
bool hip_bf16_wmma_dense(const void* W_bf16, const void* X_bf16, float* Y,
                         int n_out, int rows, int K, int64_t ldy, float scale, void* stream);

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
