// metal/src/poly/gdn_mpp_v2.hpp - Opt-in Apple10 Metal 4 fused zero-split_2d GDN prefill
// (poly_a10_gdn_wy_conv_norm_pack + 2-TG/core GQA-shared wy_prepare_v2 + fused-O_raw
// wy_state_scan_v2 / wy_state_scan_v3 + strided-z wy_out_norm_gate_v2 + race-free update_past).
//
// Controlled by STRATA_METAL_PREFILL_A10_GDN (default 1 when STRATA_METAL_PREFILL_A10=1 on Apple10;
// 0 falls back cleanly to standard GDN prefill).
// Allocates 0 bytes and compiles 0 pipelines on non-Apple10 or when disabled.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Test-only runtime override for STRATA_METAL_PREFILL_A10_GDN (-1 = env default, 0 = off, 1 = on).
void metal_prefill_a10_gdn_set_override(int mode) noexcept;

/// True iff STRATA_METAL_PREFILL_A10 is active on Apple10 (or forced in test) and STRATA_METAL_PREFILL_A10_GDN != 0.
/// Compiles 0 pipelines and allocates 0 bytes when disabled or on non-Apple10.
bool metal_prefill_a10_gdn_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GDN_V2_FP16_OUT (-1 = env default, 0 = off, 1 = on).
void metal_gdn_mpp_v2_fp16_out_set_override(int mode) noexcept;

/// True iff metal_prefill_a10_gdn_enabled() is true and STRATA_METAL_GDN_V2_FP16_OUT is enabled (default 0).
/// Compiles 0 pipelines and allocates 0 bytes when disabled or on non-Apple10.
bool metal_gdn_mpp_v2_fp16_out_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GDN_WY_V3 (-1 = env default, 0 = off, 1 = on).
void metal_gdn_wy_v3_set_override(int mode) noexcept;

/// True iff metal_prefill_a10_gdn_enabled() is true and STRATA_METAL_GDN_WY_V3 is enabled (default 0).
/// Compiles 0 pipelines and allocates 0 bytes when disabled or on non-Apple10.
bool metal_gdn_wy_v3_enabled() noexcept;

/// Compile all gdn_mpp_v2.metal pipelines once when metal_prefill_a10_gdn_enabled() is true.
/// Only compiles the optional _h16 and _v3 pipelines when their respective env/override flags are enabled.
/// Zero-cost immediate return (0 pipelines, 0 bytes) when disabled or on non-Apple10.
void warm_gdn_mpp_v2_pipelines();

/// Fused zero-split_2d GDN prefill for Qwen4 / Qwen3.5 (s_dim == 128, rows >= 16, v_heads % k_heads == 0).
/// Reads strided qkv_src / z_src / a_src / b_src directly, updates S.past and S.s (FP32 or BF16) in place, and writes gated out.
/// Reuses the shared GdnMppStore scratch (aliased o_raw on dead vh, eliminating s_chunks -> 0 extra persistent VRAM).
/// Returns true if executed; returns false cleanly on disabled/ineligible/scratch failure so caller falls back.
bool metal_gdn_mpp_v2_prefill(const float* qkv_src, int qkv_stride,
                              const float* z_src, int z_stride,
                              const float* a_src, const float* b_src, int ab_stride,
                              const float* conv_w, float* past,
                              const float* dt, const float* a_vec, float* state,
                              const float* o_norm, float* out,
                              int s_dim, int v_heads, int k_heads, int rows, float eps,
                              bool sigmoid_gate, void* stream, bool state_bf16 = false);

/// Opt-in direct-FP16 output variant (STRATA_METAL_GDN_V2_FP16_OUT, default 0).
/// Same as metal_gdn_mpp_v2_prefill() except Stage 3 clamps output to [-65504, 65504] and writes half4 directly
/// into out_h (size_t(rows) * v_heads * 128 * sizeof(uint16_t), 8-byte aligned).
/// Returns false cleanly when disabled, ineligible, misaligned, or if pipeline/scratch setup fails.
bool metal_gdn_mpp_v2_prefill_h16(const float* qkv_src, int qkv_stride,
                                  const float* z_src, int z_stride,
                                  const float* a_src, const float* b_src, int ab_stride,
                                  const float* conv_w, float* past,
                                  const float* dt, const float* a_vec, float* state,
                                  const float* o_norm, void* out_h,
                                  int s_dim, int v_heads, int k_heads, int rows, float eps,
                                  bool sigmoid_gate, void* stream, bool state_bf16 = false);

namespace metal_detail {

/// Shared GdnMppStore accessors (defined in recurrent.cpp) so v2 reuses the exact same scratch buffer.
void* gdn_mpp_store_ensure(size_t need);
size_t gdn_mpp_store_allocated_bytes() noexcept;

/// Embedded/read MSL source for gdn_mpp_v2.metal (for compile-checks and parity tests).
const std::string& gdn_mpp_v2_source();

/// Workspace byte size required by gdn_mpp_v2_prefill_raw() for (rows, v_heads, k_heads).
size_t gdn_mpp_v2_work_bytes(int rows, int v_heads, int k_heads) noexcept;

/// Direct raw launcher using caller-supplied device workspace (for live parity & bench on Apple9 and Apple10
/// without touching GdnMppStore or Apple10 policy gates).
bool gdn_mpp_v2_prefill_raw(const float* qkv_src, int qkv_stride,
                            const float* z_src, int z_stride,
                            const float* a_src, const float* b_src, int ab_stride,
                            const float* conv_w, float* past,
                            const float* dt, const float* a_vec, float* state,
                            const float* o_norm, float* out,
                            void* work, size_t work_bytes,
                            int s_dim, int v_heads, int k_heads, int rows, float eps,
                            bool sigmoid_gate, void* stream, bool state_bf16 = false);

/// Direct raw launcher writing clamped FP16 output to out_h (8-byte aligned, rows * v_heads * 128 * 2 bytes).
/// Bypasses Apple10 policy gates for parity & microbench on Apple9 and Apple10.
bool gdn_mpp_v2_prefill_h16_raw(const float* qkv_src, int qkv_stride,
                                const float* z_src, int z_stride,
                                const float* a_src, const float* b_src, int ab_stride,
                                const float* conv_w, float* past,
                                const float* dt, const float* a_vec, float* state,
                                const float* o_norm, void* out_h,
                                void* work, size_t work_bytes,
                                int s_dim, int v_heads, int k_heads, int rows, float eps,
                                bool sigmoid_gate, void* stream, bool state_bf16 = false);

}  // namespace metal_detail
}  // namespace strata::poly
