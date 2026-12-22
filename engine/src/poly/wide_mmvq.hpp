// src/poly/wide_mmvq.hpp - Zero-spill 8-block cp.async.ca Q8_0 MMA (4a0b1317), fast unmasked K-quant MMA
// (ncols=3..8), and wide (ncols > 8) exact masked-MMA MMVQ kernels for Q8_0, Q6_K, Q5_K, and Q4_K (48ccd3a5).
// Default ON on CUDA SM80+ (set STRATA_POLY_WIDE_MMA=0 to roll back to stock native_mmvq).
//
// Works on CUDA SM80+ (Ada sm_89 and Blackwell sm_120+); cleanly no-ops on < sm_80, HIP, Metal, and SYCL.
// Calls cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...) during warm() BEFORE
// CUDA Graph capture (satisfies Blackwell sm_120 1 KiB reserved SMEM rule).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::wide_mmvq {

/// True unless STRATA_POLY_WIDE_MMA=0 is set in the environment on CUDA (or overridden via set_override for tests).
bool enabled() noexcept;

/// Test override: -1 = read env, 0 = force OFF, 1 = force ON.
void set_override(int mode) noexcept;

/// True when the active CUDA GPU is SM80+ and has wide masked-MMA kernels compiled for SM80+.
bool device_supported() noexcept;

/// Pre-initializes capability caches and dynamic SMEM attributes (> 32 KiB) on the active device BEFORE
/// CUDA Graph capture (safe to call repeatedly; no-op on unsupported devices/backends).
void warm() noexcept;

/// Zero-spill 4-stage 8-block cp.async.ca Q8_0 MMA kernel for `1 <= ncols <= 8` (Basalt 4a0b1317).
/// Returns true if launched, false to fall back to native_mmvq.
bool run_q80_8blk(const void* weights, const void* x_q8_1, float* y,
                  int n_in, int n_out, int ncols, void* stream);

/// Wide exact masked-MMA MMVQ for `ncols > 8` across Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14) (Basalt 48ccd3a5).
/// Also handles `4 <= ncols <= 8` for Q8_0 via `run_q80_8blk` when `allow_narrow_q80` is true.
/// Returns true if launched, false to fall back to chunked native_mmvq.
bool run(int ggml_type, const void* weights, const void* x_q8_1, float* y,
         int n_in, int n_out, int ncols, void* stream, bool allow_narrow_q80 = true);

}  // namespace strata::poly::wide_mmvq
