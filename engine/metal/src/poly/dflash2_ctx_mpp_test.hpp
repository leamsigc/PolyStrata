// metal/src/poly/dflash2_ctx_mpp_test.hpp - Internal test hooks for STRATA_METAL_DF2_CTX_MPP parity tests.
#pragma once

#include <string>

namespace strata::poly::metal_detail {

/// Opt-in Apple10 Metal 4 INT8 Context GEMM hooks (STRATA_METAL_DF2_CTX_MPP, default OFF).
/// Uses a separate Metal 4 library ("poly_dflash2_ctx_mpp") with matmul2d<32, 32, 32> and
/// zero-barrier simd_shuffle scale broadcast.
const std::string& df2_ctx_mpp_source();
bool df2_ctx_mpp_enabled() noexcept;
void df2_ctx_mpp_set_override(int v) noexcept;
int df2_ctx_mpp_pick_ksg(int n_in, const int* n_outs, int n_mats, int ncols) noexcept;
bool df2_ctx_mpp_gemm_q8(const void* const* w_q, const void* const* w_d,
                         const void* x_q, const void* x_d,
                         float* const* ys, const int* n_outs, int n_mats,
                         int n_in, int ncols, int k_sg_override, void* stream);

}  // namespace strata::poly::metal_detail
