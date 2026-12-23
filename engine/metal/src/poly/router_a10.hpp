// metal/src/poly/router_a10.hpp - Apple10 Metal 4 COOP_K4 BF16/F32 Router + Shared-Expert Gate
// and 1-TG 256-thread Fused Top-K Softmax Routing + Descending-m MmvqIdsGroup Builder.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Opt-in gate: requires metal_dense_a10_enabled(), STRATA_METAL_ROUTER_A10 != 0
/// (default ON when dense_a10 is enabled; =0 disables only router_a10 with 0 JIT / 0 VRAM),
/// and router_a10 pipelines ready.
bool metal_router_a10_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_ROUTER_A10 (-1 = env default, 0 = off, 1 = on).
void metal_router_a10_set_override(int v) noexcept;

/// Independent gate for bitmap counting-sort route+group kernel (STRATA_METAL_ROUTER_A10_BITMAP_SORT,
/// default ON when metal_router_a10_enabled(); =0 falls back to v1 poly_a10_route_group_desc).
bool metal_router_a10_bitmap_sort_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_ROUTER_A10_BITMAP_SORT (-1 = env default, 0 = off, 1 = on).
void metal_router_a10_set_bitmap_sort_override(int v) noexcept;

/// Opt-in gate for 1-warp-per-row fused route+group v3 (STRATA_METAL_ROUTE_DESC_V3, default OFF / 0).
/// Bit-exact with v2; dispatches r16 (512 th, rows <= 16 && rows*used <= 128) or r32 (1024 th).
bool metal_router_a10_route_desc_v3_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_ROUTE_DESC_V3 (-1 = env default, 0 = off, 1 = on).
void metal_router_a10_route_desc_v3_set_override(int v) noexcept;

/// Opt-in gate for router_shgate_v2 (STRATA_METAL_ROUTER_A10_V2, default OFF / 0):
/// K_SG=8 zero-atomic sk=1 primary path (or 128B-padded sk=2 via STRATA_METAL_ROUTER_A10_SK),
/// dual-accumulator TM32 weight reuse + 2-TG parallel sh_gate for rows in [17, 32], fast_math=true.
bool metal_router_a10_v2_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_ROUTER_A10_V2 (-1 = env default, 0 = off, 1 = on).
void metal_router_a10_set_v2_override(int v) noexcept;

/// Opt-in gate for router_shgate_v3 (STRATA_METAL_ROUTER_A10_V3, default OFF / 0):
/// clean-room 0-atomic, 0-scratch coalesced SIMT router (1 expert/TG, 128 threads, full FP32 BF16/F32
/// accumulation, register-unrolled acc[R_MAX], parallel per-row sh_gate TGs, separate library poly_router_a10_v3).
bool metal_router_a10_v3_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_ROUTER_A10_V3 (-1 = env default, 0 = off, 1 = on).
void metal_router_a10_v3_set_override(int v) noexcept;

/// Effective STRATA_METAL_ROUTER_A10_SK setting in {0, 1, 2, 4} (0 = auto: 1 when V2=1, else v1 heuristic).
int metal_router_a10_sk_setting() noexcept;

/// Test-only runtime override for STRATA_METAL_ROUTER_A10_SK (-1 = env default, 0 = auto, 1, 2, 4).
void metal_router_a10_set_sk_override(int v) noexcept;

/// Compile router_a10 Metal 4 pipelines and pre-allocate fixed scratch once on Apple10 when enabled
/// (pre-warms v2 pipelines only when metal_router_a10_v2_enabled()). Zero-cost immediate return when
/// disabled or on non-Apple10. Safe before Metal ICB graph capture.
void warm_router_a10_pipelines();

/// Eligibility check for Apple10 COOP_K4 router (+ optional shared-expert gate).
/// Requires gate_type in {F32 (0), BF16 (30)}, rows in [metal_a10_small_n_moe_min_rows(), 32]
/// (min 4 by default, 2 under STRATA_METAL_A10_SMALL_N=2, 1 under =3; max <=16 if STRATA_METAL_A10_BATCH_R32=0),
/// n_expert in [1, 512], n_embd % 128 == 0.
bool metal_router_a10_fits(int gate_type, int n_embd, int n_expert, int rows) noexcept;

/// Select Split-K factor for router_a10.
/// Under STRATA_METAL_ROUTER_A10_V2=0 (default): honors STRATA_METAL_ROUTER_A10_SK in {1, 2, 4} when valid
/// for n_embd, else auto heuristic (4 if n_embd % 512 == 0, else 2 if % 256 == 0, else 1).
/// Under STRATA_METAL_ROUTER_A10_V2=1: defaults to 1 (K_SG=8 zero-atomic), or honors SK in {1, 2, 4}.
int metal_router_a10_select_sk(int n_embd) noexcept;

/// Apple10 COOP_K4 matmul2d<16, 16, 32> BF16/F32 router + optional FP32 shared-expert gate dot
/// (when w_sh_gate && sg_out) in 1 dispatch. Dispatches v1 (atomic Split-K, fast_math=false) by default,
/// or v2 (K_SG=8 zero-atomic sk=1 / 128B-padded sk={2,4}, TM32 weight reuse, fast_math=true) when
/// STRATA_METAL_ROUTER_A10_V2=1. x_h is FP16 [rows, n_embd]; xn (optional FP32 [rows, n_embd]) is used for sh_gate.
bool metal_router_a10_shgate(const void* w_gate, bool gate_is_bf16, const float* w_sh_gate,
                             const void* x_h, const float* xn, float* rl_out, float* sg_out,
                             int n_embd, int n_expert, int rows, void* stream);

/// Eligibility check for 1-TG 256-thread fused top-K softmax routing + descending-m MmvqIdsGroup builder.
/// Requires gate == 0 (softmax), norm == true, no bias/escale, experts in [1, 256],
/// used in [1, min(32, experts)], rows in [1, 32], rows * used <= 256.
bool metal_router_a10_route_group_fits(int experts, int used, int rows, int gate,
                                       bool norm, bool has_bias, bool has_escale) noexcept;

/// 1-TG 256-thread fused top-K softmax routing + descending-m MmvqIdsGroup builder.
/// Writes d_ids[rows, used], d_wts[rows, used], and exact 3080-byte MmvqIdsGroup into group_buf.
bool metal_router_a10_route_group_desc(const float* logits, int experts, int used, int rows,
                                       float in_scale, float w_scale,
                                       int32_t* d_ids, float* d_wts, void* group_buf, void* stream);

namespace metal_detail {

/// Embedded/read MSL source for router_a10.metal (for compile-checks and parity tests).
const std::string& router_a10_source();

/// Standalone clean-room MSL source for poly_router_a10_v3 (0-atomic SIMT router + parallel per-row sh_gate).
const std::string& router_a10_v3_source();

/// Bytes currently allocated in RouterA10Scratch (guaranteed 0 on non-Apple10 or when disabled).
size_t router_a10_scratch_allocated_bytes() noexcept;

/// Direct launcher for poly_a10_route_group_desc (runs on both M4 and Apple10 for unit parity tests).
bool router_a10_route_group_desc_raw(const float* logits, int experts, int used, int rows,
                                     float in_scale, float w_scale,
                                     int32_t* d_ids, float* d_wts, void* group_buf, void* stream);

/// Direct launcher for poly_a10_route_group_desc_v2 (bitmap counting-sort; runs on both M4 and Apple10).
bool router_a10_route_group_desc_v2_raw(const float* logits, int experts, int used, int rows,
                                        float in_scale, float w_scale,
                                        int32_t* d_ids, float* d_wts, void* group_buf, void* stream);

/// Direct launcher for poly_a10_route_group_desc_v3_{r16,r32} (1 warp/row, bit-exact with v2;
/// force_max_c: 0 = auto (16 if rows<=16 && rows*used<=128 else 32), 16 = force r16, 32 = force r32).
bool router_a10_route_group_desc_v3_raw(const float* logits, int experts, int used, int rows,
                                        float in_scale, float w_scale,
                                        int32_t* d_ids, float* d_wts, void* group_buf, void* stream,
                                        int force_max_c = 0);

/// Explicit Split-K launcher for poly_a10_router_shgate_{bf16,f32} (Apple10 parity & stress tests).
/// sk must be 1, 2, or 4 with (n_embd % (128 * sk)) == 0.
bool router_a10_shgate_sk_raw(const void* w_gate, bool gate_is_bf16, const float* w_sh_gate,
                              const void* x_h, const float* xn, float* rl_out, float* sg_out,
                              int n_embd, int n_expert, int rows, int sk, void* stream);

/// Explicit Split-K launcher for poly_a10_router_shgate_v2_* (Apple10 parity & stress tests).
/// sk=1 uses K_SG=8 (fallback K_SG=4 if n_embd % 256 != 0) with zero atomics; sk in {2, 4} uses K_SG=4
/// with 128B-padded tile_arrive. Dispatches with fast_math=true.
bool router_a10_shgate_v2_sk_raw(const void* w_gate, bool gate_is_bf16, const float* w_sh_gate,
                                 const void* x_h, const float* xn, float* rl_out, float* sg_out,
                                 int n_embd, int n_expert, int rows, int sk, void* stream);

/// Direct launcher for clean-room 0-atomic 0-scratch SIMT v3 (runs on both M4 and Apple10 for parity & --bench).
/// variant: 0 = K_SG=4/N=1 R_MAX=4 tiled (128 th, production default), 1 = K_SG=2/N=1 (64 th, r8/r16),
///          2 = K_SG=4/N=2 (128 th, 2 experts/TG, r8/r16), 3 = K_SG=4/N=1 R_MAX=8 tiled (128 th),
///          4 = K_SG=4/N=1 R_MAX=16 tiled (128 th).
/// Compiles into separate library "poly_router_a10_v3" with fast_math=true; never allocates RouterA10Scratch.
bool router_a10_shgate_v3_raw(const void* w_gate, bool gate_is_bf16, const float* w_sh_gate,
                              const void* x_h, const float* xn, float* rl_out, float* sg_out,
                              int n_embd, int n_expert, int rows, void* stream, int variant = 0);

/// Read tile_arrive[i * stride_u32] counters (i = 0..count-1) from RouterA10Scratch after stream_synchronize.
/// Use stride_u32 = 1 for v1 and stride_u32 = 32 (128 B cache-line stride) for v2 Split-K.
bool router_a10_read_tile_arrive(uint32_t* out, size_t count, size_t stride_u32 = 1) noexcept;

}  // namespace metal_detail
}  // namespace strata::poly
