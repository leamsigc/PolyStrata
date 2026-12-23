// metal/src/poly/dense_a10.hpp - Apple10 Metal 4 Intra-TG + Single-Dispatch Cross-TG Split-K
// COOP_K4 matmul2d<16, TN, 32> Dense GEMM (Q8_0, Q6_K, Q4_K, Q5_K) with FP16 activation
// pass-through, multi-matrix single-dispatch fusion (count = 1..8), and fused SwiGLU->FP16.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Opt-in gate (STRATA_METAL_DENSE_A10, default 0). Returns true only when enabled AND running on
/// Apple10 with Metal optimize, COOP_K4 layout probe, and Metal 4 dense_a10 pipelines ready.
/// On non-Apple10 GPUs or when disabled: allocates 0 bytes and compiles 0 Metal 4 pipelines.
bool metal_dense_a10_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_DENSE_A10 (-1 = env default, 0 = off, 1 = on).
void metal_dense_a10_set_override(int v) noexcept;

/// Independent ablation gate (STRATA_METAL_SPLITK_A10, default ON when metal_dense_a10_enabled()).
/// Setting STRATA_METAL_SPLITK_A10=0 disables only single-dispatch Cross-TG Split-K in dense_a10
/// (falling back to sk=1) while keeping dense_a10 active.
bool metal_splitk_a10_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_SPLITK_A10 (-1 = env default, 0 = off, 1 = on).
void metal_splitk_a10_set_override(int v) noexcept;

/// Independent ablation gate (STRATA_METAL_A10_BATCH_R32, default ON when metal_dense_a10_enabled()).
/// Unlocks Apple10 batched decode fast paths (`rows_of_ && in_step_`) and widens dense/moe/router/gr
/// decode row cap from 16 to 32. Setting STRATA_METAL_A10_BATCH_R32=0 reverts to Checkpoint #4
/// (`rows <= 16` and single-sequence-only gates).
bool metal_a10_batch_r32_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_A10_BATCH_R32 (-1 = env default, 0 = off, 1 = on).
void metal_a10_batch_r32_set_override(int v) noexcept;

/// Independent ablation gate (STRATA_METAL_DENSE_A10_TM32, default OFF / opt-in =1 when metal_dense_a10_enabled()).
/// Enables register-level weight reuse (TM=32, grid.z=1) for 17 <= rows <= 32 across Q8_0, Q6_K, Q4_K, Q5_K.
/// Default OFF uses grid.z = m_tiles = 2 (measured +15.0 agg_dec on M5 Ultra 4x32K_shared, task-3776/task-3784).
bool metal_dense_a10_tm32_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_DENSE_A10_TM32 (-1 = env default, 0 = off, 1 = on).
void metal_dense_a10_tm32_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_DENSE_A10_TM32_LARGE, default OFF):
/// Enables register-level weight reuse (TM=32, grid.z=1) strictly for Q8_0 (type=8) {32, 4, 1}
/// with rows in [17, 32], total_no >= 8192, ni >= 1024, and ni % 128 == 0.
bool metal_dense_a10_tm32_large_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_DENSE_A10_TM32_LARGE (-1 = env default, 0 = off, 1 = on).
void metal_dense_a10_tm32_large_set_override(int v) noexcept;

/// Independent opt-in gate (STRATA_METAL_DENSE_A10_Q6K_V2, default 0 = off):
///   0 = off (v1 poly_dense_a10 path, bit-identical to previous releases)
///   1 = NW=4, K_SG=1, fast_math=true, 2-half-SB pipelined (nw4_pipe)
///   2 = NW=4, K_SG=1, fast_math=true, low-register 1-half-SB (nw4_lopipe, 18 fewer live 32-bit regs)
/// Planar Q6_K dispatches v2 for rows >= 1 (no >= 4096); Raw Q6_K dispatches v2 for rows >= 12 (no >= 4096).
/// Returns 0 on non-Apple10, when metal_dense_a10_enabled() is false, or if pipelines are not ready.
int metal_dense_a10_q6k_v2_mode() noexcept;

/// Test-only runtime override for STRATA_METAL_DENSE_A10_Q6K_V2 (-1 = env default, 0 = off, 1 = nw4_pipe, 2 = nw4_lopipe).
void metal_dense_a10_q6k_v2_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_DENSE_A10_TN32_HOIST, default 0): hoisted Q8_0 loader for TN == 32 (32_k4_d & tm32).
bool metal_dense_a10_tn32_hoist_enabled() noexcept;
void metal_dense_a10_tn32_hoist_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_DENSE_A10_FAST_MATH, default 0): compiles GEMM pipelines with fast_math=true
/// (utility pipelines f32_to_half, swiglu_to_half, repack_q6k_planar remain strictly fast_math=false).
bool metal_dense_a10_fast_math_enabled() noexcept;
void metal_dense_a10_fast_math_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_DENSE_A10_PAD_ARRIVE, default 0): 128B cacheline-padded Split-K tile_arrive stride (32 u32s).
bool metal_dense_a10_pad_arrive_enabled() noexcept;
void metal_dense_a10_pad_arrive_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_DENSE_A10_NO_SK2, default 0): disables SK=2 on narrow-N Q8_0 (B.wo 4096->2048, sh_gu 2048->1024):
///   0 = default (16_k8_s2), 1 = always 16_k8_d (sk=1), 2 (or "m17") = row-adaptive 16_k8_d only for rows >= 17 (sk=2 for rows <= 16).
int metal_dense_a10_no_sk2_mode() noexcept;
void metal_dense_a10_no_sk2_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_DENSE_A10_BF16, default 0): Apple10 dense_a10 matmul2d path for BF16 weights
/// (type=30, forced sk=1 / no TM32 so ParallelScope never contends on part_sk/tile_arrive, 0 extra weight VRAM).
bool metal_dense_a10_bf16_enabled() noexcept;
void metal_dense_a10_bf16_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_DENSE_A10_SIMT_K8, default 0): pure-SIMT TileQ8_0_K8
/// dense GEMM (zero TGSM for K_SG==1, zero simdgroup_load, sk=1, 0 atomics) for rows in [1, 8].
bool metal_dense_a10_simt_k8_enabled() noexcept;
void metal_dense_a10_simt_k8_set_override(int v) noexcept;

/// Standalone pure-SIMT TileQ8_0_K8 opt-in gate for non-Apple10 Apple9+ (M4+) GPUs.
/// Strictly default OFF (requires STRATA_METAL_DENSE_A10_SIMT_K8=1, gpu_gen >= 16, !metal_dense_a10_enabled(),
/// optimize, and ready SIMT+util pipelines). Allocates 0 bytes and compiles 0 pipelines when OFF.
bool metal_dense_simt_k8_standalone_enabled() noexcept;

/// Opt-in Apple10 small-N (rows 1..3) decode gate (STRATA_METAL_A10_SMALL_N, default 0):
///   0 = OFF (100% byte-identical to origin/main across all hardware)
///   1 = Apple10 Dense SIMT-K8 (strictly TileQ8_0_K8) + GDN fused B.wo at rows 1..3
///   2 = Mode 1 + lowers moe_a10 / router_a10 / try_a10_ss min rows from 4 to 2
///   3 = Mode 1 + lowers moe_a10 / router_a10 / try_a10_ss min rows from 4 to 1
/// Always returns 0 on non-Apple10 / gpu_gen < 17 or when gpu::metal::optimize() is false.
int metal_a10_small_n_mode() noexcept;
void metal_a10_small_n_set_override(int v) noexcept;

/// Active minimum row count for moe_a10, router_a10, and gr_a10 moe_combine_gr_write_ss:
/// 4 when mode <= 1, 2 when mode == 2, 1 when mode >= 3.
int metal_a10_small_n_moe_min_rows() noexcept;

/// True when pure-SIMT TileQ8_0_K8 is enabled for small rows (Apple9+ standalone rows 1..8, or
/// Apple10 STRATA_METAL_A10_SMALL_N >= 1 with dense_a10 + simt_k8 + util pipelines ready for rows 1..3).
bool metal_dense_simt_k8_small_n_enabled() noexcept;

bool metal_dense_simt_k8_fits(int type, const void* w, int ni, int no, int rows) noexcept;
bool metal_dense_simt_k8_many_fits(int type, const void* const* ws, int ni, const int* n_outs,
                                   int count, int rows) noexcept;
bool metal_dense_a10_bf16_k8_r16_enabled() noexcept;
void metal_dense_a10_bf16_k8_r16_set_override(int v) noexcept;
bool metal_dense_a10_bf16_k8_r32_enabled() noexcept;
void metal_dense_a10_bf16_k8_r32_set_override(int v) noexcept;
bool metal_dense_a10_bf16_fits(int type, int ni, int no, int rows) noexcept;
bool metal_dense_a10_bf16_many_fits(int type, int ni, const int* n_outs, int count, int rows) noexcept;

/// Active maximum decode rows for Apple10 dense/moe/router kernels: 32 when metal_a10_batch_r32_enabled(),
/// else 16.
int metal_a10_max_decode_rows() noexcept;

/// Opt-in Apple10 concurrent step() / step_multi() / step_windows() FFN parallel wave + fused epilogue gate
/// (STRATA_METAL_STEP_PARALLEL_WAVE, default 0). Strictly fail-closed on non-Apple10 / gpu_gen < 17 and
/// requires metal_dense_a10_enabled().
bool metal_step_parallel_wave_enabled() noexcept;
void metal_step_parallel_wave_set_override(int v) noexcept;

/// Opt-in Apple10 wide-M (M=9..16) burst_window verify lift (STRATA_METAL_WIDEM_VERIFY, default 0):
/// lifts RO burst layer graph cap 15->16, ensures wlogits_rows_ >= min(rows_, 16), and widens burst_window
/// LM head slice_cap to 16. Strictly fail-closed on non-Apple10 / gpu_gen < 17 (0 extra VRAM when OFF or Apple9).
bool metal_widem_verify_enabled() noexcept;
void metal_widem_verify_set_override(int v) noexcept;

/// Compile all dense_a10 Metal 4 pipelines and pre-allocate fixed scratch (~2.75 MiB) once on Apple10
/// when enabled. Zero-cost immediate return when disabled or on non-Apple10. Safe before ICB capture.
void warm_dense_a10_pipelines();

/// Eligibility check for single-matrix dense_a10 GEMM on (type, ni, no, rows).
bool metal_dense_a10_fits(int type, int ni, int no, int rows) noexcept;

/// Eligibility check for multi-matrix single-dispatch dense_a10 GEMM (count = 1..8, shared x_h).
bool metal_dense_a10_many_fits(int type, int ni, const int* n_outs, int count, int rows) noexcept;

/// Eligibility check for Private 16B-aligned per-row SoA Planar Q6_K GEMM (requires ni % 2048 == 0).
/// Supports rows = 1..metal_a10_max_decode_rows() (ksg_coop for <=16, tm32 for 17..32).
bool metal_dense_a10_planar_q6k_fits(int ni, int no, int rows) noexcept;

/// Eligibility check for DFlash2 draft LM head GEMM (allows rows >= 4 for raw Q6_K even when no >= 65536,
/// and rows >= 1 for Planar Q6_K). Keeps metal_dense_a10_fits() rows >= 9 unchanged for Target 248K LM head.
bool metal_dense_a10_head_fits(int type, int ni, int no, int rows, bool planar_q6k) noexcept;

/// Convert FP32 x[rows, ni] -> internal FP16 scratch (xh_main or xh_sh) and return device half*.
/// Returns nullptr if disabled, out of scratch bounds, or allocation fails.
void* metal_dense_a10_to_half(const float* x, int ni, int rows, void* stream, bool use_sh_slot = false);

/// Ensure DenseA10Scratch and return internal FP16 scratch (xh_main or xh_sh) without launching f32_to_half.
/// Supports up to rows <= 32 when size_t(rows) * size_t(ni) * 2 fits in the selected slot (xh_main: 512 KiB).
/// Returns nullptr if !metal_dense_a10_enabled(), out of scratch bounds, or allocation fails.
void* metal_dense_a10_xh_buf(int ni, int rows, bool use_sh_slot = false, void* stream = nullptr);

/// Fused SwiGLU(+optional clamp) of FP32 gate/up[rows, n_ff] -> internal xh_sh FP16 scratch.
/// Returns xh_sh device half* (non-aliasing with xh_main), or nullptr if ineligible/out of bounds.
void* metal_dense_a10_swiglu_to_half(const float* gate, const float* up, int n_ff, int rows,
                                     float clamp_limit, void* stream);

/// Single-matrix direct-dequant COOP_K4 GEMM over FP16 x_h[rows, ni] -> FP32 y[rows, no].
bool metal_dense_a10_mul_f16(int type, const void* w, const void* x_h, float* y,
                             int ni, int no, int rows, void* stream);

/// Multi-matrix single-dispatch direct-dequant COOP_K4 GEMM (count = 1..8) over shared FP16 x_h.
bool metal_dense_a10_mul_many_f16(int type, const void* const* ws, const void* x_h, float* const* ys,
                                  const int* n_outs, int count, int ni, int rows, void* stream);

/// Single-matrix COOP_K4 GEMM for Private 16B-aligned per-row SoA Planar Q6_K weights (0 extra bytes).
bool metal_dense_a10_mul_f16_planar_q6k(const void* w_planar, const void* x_h, float* y,
                                        int ni, int no, int rows, void* stream);

/// Single-matrix COOP_K4 GEMM for DFlash2 draft LM head (Planar Q6_K when planar_q6k == true, else raw).
bool metal_dense_a10_mul_f16_head(int type, const void* w, const void* x_h, float* y,
                                  int ni, int no, int rows, bool planar_q6k, void* stream);

/// Gather (optional row_idx) and repack raw Q6_K rows into 16B-aligned per-row SoA Planar Q6_K
/// (0 extra bytes; requires ni % 2048 == 0). Pure-Metal utility kernel safe on all Metal GPUs.
bool metal_dense_a10_repack_q6k_planar(const void* src_q6k, const int32_t* row_idx,
                                       void* dst_planar, int ni, int n_rows, void* stream);

namespace metal_detail {

/// Embedded/read MSL source for dense_a10.metal with POLY_DENSE_A10_MPP enabled (Metal 4 MPP + SIMT).
const std::string& dense_a10_source();

/// Embedded/read pure-MSL source for dense_a10.metal without Metal 4 MPP headers (SIMT & utility kernels).
const std::string& dense_a10_simt_source();

/// Bytes currently allocated in DenseA10Scratch (guaranteed 0 on non-Apple10 or when disabled).
size_t dense_a10_scratch_allocated_bytes() noexcept;

/// Bytes currently allocated in lightweight standalone DenseSimtXhScratch (guaranteed 0 when OFF).
size_t dense_simt_k8_scratch_allocated_bytes() noexcept;

/// Direct utility kernel launchers into caller-supplied device buffers (for unit parity tests).
void dense_a10_f32_to_half_raw(const float* src, void* dst_h, int total, void* stream);
void dense_a10_swiglu_to_half_raw(const float* gate, const float* up, void* dst_h, int total,
                                  float clamp_limit, void* stream);

/// Explicit kernel config launchers for Apple10 parity / micro-benchmark comparisons.
bool dense_a10_mul_f16_cfg(int type, const void* w, const void* x_h, float* y,
                           int ni, int no, int rows, int tn, int k_sg, int sk, void* stream);
bool dense_a10_mul_many_f16_cfg(int type, const void* const* ws, const void* x_h, float* const* ys,
                                const int* n_outs, int count, int ni, int rows,
                                int tn, int k_sg, int sk, void* stream);
bool dense_a10_mul_f16_planar_q6k_cfg(const void* w_planar, const void* x_h, float* y,
                                      int ni, int no, int rows, int k_sg, void* stream);
bool dense_a10_mul_f16_q6k_v2_cfg(const void* w, const void* x_h, float* y,
                                  int ni, int no, int rows, int mode, bool planar_q6k, void* stream);

/// Pure env/override check for STRATA_METAL_SPLITK_A10 (default true unless explicitly set to 0).
bool splitk_a10_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_DENSE_A10_TM32 (default false unless explicitly set to 1).
bool dense_a10_tm32_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_DENSE_A10_TM32_LARGE (default false unless explicitly set to 1).
bool dense_a10_tm32_large_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_DENSE_A10_Q6K_V2 (0 = off, 1 = nw4_pipe, 2 = nw4_lopipe).
int dense_a10_q6k_v2_flag_val() noexcept;

/// Pure env/override checks for Phase 1 Track B opt-in gates (for policy tests on all Macs).
bool dense_a10_tn32_hoist_flag_on() noexcept;
bool dense_a10_fast_math_flag_on() noexcept;
bool dense_a10_pad_arrive_flag_on() noexcept;
int dense_a10_no_sk2_flag_val() noexcept;
bool dense_a10_bf16_flag_on() noexcept;
bool dense_a10_bf16_k8_r16_flag_on() noexcept;
bool dense_a10_bf16_k8_r32_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_DENSE_A10_SIMT_K8 (for policy tests on all Macs).
bool dense_a10_simt_k8_flag_on() noexcept;

/// Pure env/override/string parsers for STRATA_METAL_A10_SMALL_N (for policy tests on all Macs).
int parse_a10_small_n_str(const char* raw) noexcept;
int a10_small_n_flag_val() noexcept;

/// Pure env/override checks for STRATA_METAL_STEP_PARALLEL_WAVE and STRATA_METAL_WIDEM_VERIFY (policy tests).
bool step_parallel_wave_flag_on() noexcept;
bool widem_verify_flag_on() noexcept;

/// Direct pure-SIMT TileQ8_0_K8 launcher for live parity & micro-benchmark sweeping on all Macs.
bool dense_a10_simt_k8_raw(const void* const* ws, const void* x_h, float* const* ys,
                           const int* n_outs, int count, int ni, int rows,
                           int nr_out, int k_sg, int r_cap, void* stream);

/// Active uint32 stride of DenseA10Scratch::tile_arrive (0 if unallocated, 1 if 4B, 32 if 128B padded).
uint32_t dense_a10_arrive_stride() noexcept;

/// Selected config label (e.g. "32_k4", "16_k8", "16_k4_s2") for (type, ni, total_no, optional rows).
const char* dense_a10_pick_label(int type, int ni, int total_no, int rows = 8) noexcept;

/// Returns true iff every Cross-TG Split-K arrival counter in DenseA10Scratch is 0 (call after sync).
bool dense_a10_tile_arrive_all_zero() noexcept;

}  // namespace metal_detail
}  // namespace strata::poly
