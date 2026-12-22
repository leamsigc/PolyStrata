// src/poly/qwen4_gr_fused.hpp - Opt-in fused Hyper-Connections (HC/GR) kernels for Qwen4.
//
// Gated by STRATA_POLY_GR_FUSED=1 (default OFF). Eliminates both standalone q4_gr_norm_kernel
// launches per layer by computing per-stream RMS norm sums of squares and unscaled partial dots
// inside the fused down kernel, then applying per-stream rsqrt, SiLU(/hc), up GEMV, optional
// deferred R residual write, sigmoid gate mean, and optional Q8_1 quantization inside the fused
// up kernel.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Returns true iff STRATA_POLY_GR_FUSED=1 is set in the environment (cached once).
bool q4_gr_fused_enabled() noexcept;

/// Workspace bytes required for `part` and `ssg` scratch buffers for up to `max_rows` (<= 8).
struct Q4GrFusedScratch {
    size_t part_floats = 0;
    size_t ssg_floats = 0;
};
Q4GrFusedScratch q4_gr_fused_scratch_size(int n_embd, int hc, int hc_lr, int max_rows = 8) noexcept;

/// Fully fused Gated Residual read (and optional preceding residual write):
///   When `apply` is true (`block_out != nullptr && prev_inject != nullptr`):
///     r_io[t, c, d] = fmaf(block_out[t, d], 2 * sigmoid(prev_inject[t, c] / hc), r_io[t, c, d])
///   Always computes:
///     rs[t, c] = rsqrt(mean_d(r_io[t, c, d]^2) + eps)
///     xn[t, c, d] = r_io[t, c, d] * w_norm[c, d] * rs[t, c]
///     down[t, r] = dot(W_down[r], xn[t])   (for r in [0, hc_lr), lo[t, r] = silu(down[t, r] / hc))
///     inject[t, c] = dot(W_inj[c], xn[t])  (when has_inject && out_inj != nullptr)
///     gate[t, c, d] = dot(W_up[c*n_embd + d], lo[t])
///     out_mixed[t, d] = (1/hc) * sum_c xn[t, c, d] * sigmoid(gate[t, c, d])
///     out_xq[t] = Q8_1(out_mixed[t])       (when out_xq != nullptr)
///
/// Supported weight GGML types: Q8_0 (8), Q6_K (14), BF16 (30), F16 (1).
/// Returns true if launched, false if the caller should fall back to the stock GR path.
/// Safe for CUDA graph capture and PDL (pdl_trigger / pdl_wait).
bool q4_gr_fused_read(int w_down_type, const void* w_down,
                      int w_inj_type, const void* w_inj,   ///< nullptr if merged in w_down or !has_inject
                      bool has_inject,
                      int w_up_type, const void* w_up,
                      float* r_io,
                      const float* block_out,
                      const float* prev_inject,
                      const float* w_norm,
                      float* out_mixed,
                      void* out_xq,
                      float* out_inj,
                      float* part_buf,
                      float* ssg_buf,
                      unsigned* q8_cnt,
                      int n_embd, int hc, int hc_lr, int rows, float eps,
                      void* stream);

}  // namespace strata::poly
