// metal/src/poly/moe_a10.hpp - Apple10 Metal 4 Routed MoE (Q4_K, Q5_K, Q6_K) using
// descending-m GPU group sort, direct FP16 input read (optional legacy gather rollback),
// unified Dual-SG COOP_K4 gate+up+SwiGLU->FP16 with 0-TGSM native half4 m==1 path, and
// wide K_SG=2 COOP_K4 down->FP32 (16/32/64 cols/TG) with m==1 path.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Opt-in gate (requires metal_dense_a10_enabled() AND moe_a10 pipelines ready).
/// On non-Apple10 GPUs or when disabled: allocates 0 bytes and compiles 0 Metal 4 pipelines.
bool metal_moe_a10_enabled() noexcept;

/// Compile all moe_a10 Metal 4 pipelines and pre-allocate fixed scratch (512 KiB mid_h by default;
/// +1.0 MiB x_grp_h lazily if STRATA_METAL_MOE_A10_NOGATHER=0) on Apple10 when enabled.
/// Zero-cost immediate return when disabled or on non-Apple10. Safe before ICB capture.
void warm_moe_a10_pipelines();

/// Eligibility check for moe_a10 routed MoE on (gu_type, d_type, n_embd, n_ff_exp, n_tok, n_used).
bool metal_moe_a10_fits(int gu_type, int d_type, int n_embd, int n_ff_exp, int n_tok, int n_used) noexcept;

/// 1-TG 256-thread GPU descending-m sorted MmvqIdsGroup builder (ascending expert_id tie-break).
/// Writes exact 3080-byte MmvqIdsGroup layout into group_buf (>= kMmvqIdsGroupBytes).
void metal_moe_a10_group_sort_desc(const int32_t* ids, int count, void* group_buf, void* stream);

/// Execute unified Dual-SG COOP_K4 (m>=2) + 0-TGSM native half4 (m==1) gate+up+SwiGLU -> internal mid_h.
/// Reads FP16 x_h[n_tok, n_embd] directly in a single dispatch by default (STRATA_METAL_MOE_A10_NOGATHER=1),
/// or falls back to gather_x_f16 -> internal x_grp_h -> gu when STRATA_METAL_MOE_A10_NOGATHER=0.
bool metal_moe_a10_gu(int gu_type, const void* const* table, uint64_t up_off, const void* group_buf,
                      const void* x_h, int n_embd, int n_ff_exp, int n_tok, int n_used, void* stream);

/// Execute unified K_SG=2 COOP_K4 (m>=2) + 0-TGSM native half4 (m==1) down projection reading internal
/// mid_h[count, n_ff_exp] -> FP32 d_out[count, n_embd] scattered by grp->member (width controlled by
/// STRATA_METAL_MOE_A10_DN_WIDE: 16 [default], 32, or 64 cols/TG).
/// When `planar_q6_n8` is true, requires d_type == 14 and 16-byte-aligned down_off (TileQ6K_N8 layout).
bool metal_moe_a10_down(int d_type, const void* const* table, uint64_t down_off, const void* group_buf,
                        float* d_out, int n_ff_exp, int n_embd, int n_tok, int n_used, void* stream,
                        bool planar_q6_n8 = false);

namespace metal_detail {

/// Embedded/read MSL source for moe_a10.metal (for compile-checks and parity tests).
const std::string& moe_a10_source();

/// Bytes currently allocated in MoeA10Scratch (guaranteed 0 on non-Apple10 or when disabled).
size_t moe_a10_scratch_allocated_bytes() noexcept;

/// Test-only runtime override for STRATA_METAL_MOE_A10_NOGATHER (-1 = env default [on], 0 = legacy gather, 1 = direct).
void metal_moe_a10_set_nogather_override(int v) noexcept;

/// Test-only runtime override for STRATA_METAL_MOE_A10_DN_WIDE (-1 = env default [16], 0/16 = 16, 32 = 32, 64 = 64).
void metal_moe_a10_set_dn_wide_override(int v) noexcept;

/// Current resolved direct-gather flag (default true when unset).
bool moe_a10_nogather_enabled() noexcept;

/// Current resolved down-projection width in output columns per threadgroup (16 [default], 32, or 64).
int moe_a10_dn_wide_cols() noexcept;

/// Direct utility kernel launchers into caller-supplied device buffers (for unit parity tests on M4 & Apple10).
void moe_a10_group_sort_desc_raw(const int32_t* ids, int count, void* group_buf, void* stream);
void moe_a10_gather_x_f16_raw(const void* x_h, const void* group_buf, void* x_grp_h,
                              int n_tok, int count, int n_embd, int n_used, void* stream);

/// Direct gu/down launchers into caller-supplied device buffers (for Apple10 parity & micro-benchmarks).
bool moe_a10_gu_raw(int gu_type, const void* const* table, uint64_t gate_off, uint64_t up_off,
                    const void* group_buf, const void* x_grp_h, void* mid_h,
                    int n_embd, int n_ff_exp, int count, int n_used, void* stream);
bool moe_a10_gu_direct_raw(int gu_type, const void* const* table, uint64_t gate_off, uint64_t up_off,
                           const void* group_buf, const void* x_h, void* mid_h,
                           int n_embd, int n_ff_exp, int n_tok, int count, int n_used, void* stream);
bool moe_a10_down_raw(int d_type, const void* const* table, uint64_t down_off,
                      const void* group_buf, const void* mid_h, float* d_out,
                      int n_ff_exp, int n_embd, int count, int n_used, void* stream,
                      bool planar_q6_n8 = false);
bool moe_a10_down_wide_raw(int d_type, const void* const* table, uint64_t down_off,
                           const void* group_buf, const void* mid_h, float* d_out,
                           int n_ff_exp, int n_embd, int count, int n_used, int wide_cols, void* stream,
                           bool planar_q6_n8 = false);

}  // namespace metal_detail
}  // namespace strata::poly
