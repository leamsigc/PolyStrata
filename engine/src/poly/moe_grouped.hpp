// src/poly/moe_grouped.hpp - Poly-owned 2-launch fused MoE grouped kernels (gate+up+SwiGLU+Q8_1 + Mode-8 LDS down).
//
// Opt-in via STRATA_POLY_MOE_FUSED=1 (default OFF).  Zero edits to upstream Strata core.
// Supports split-bank u32 LDS codebook staging + branchless SWAR sign negation for IQ2_XXS/XS/S, staged sign masks for
// IQ3_XXS/S, staged grid for IQ1_S/M, plus IQ4_XS, Q2_K..Q6_K, and Q8_0 at n >= 1 on CUDA and wave32 HIP, with 16-warp
// (NT=512) specialization for Qwen4 2048x512 on sm_89 and sm_120.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Required scratch size in bytes for `PolyMoeFusedArgs::grp_buf` to enable GPU expert dedup up to 512 slots
/// (64 tokens x 8 experts, e.g. concurrent C4/C8 + multi-step batch MTP).
inline constexpr size_t kPolyMoeGroupBytes = 6144;

struct PolyMoeFusedArgs {
    const void* const* table = nullptr;  ///< device table of expert blob pointers [n_expert]
    const int32_t* ids = nullptr;        ///< device routing expert IDs [n_tok * n_used]
    size_t up_off = 0;                   ///< byte offset of up matrix inside expert blob (L.gu_bytes)
    size_t down_off = 0;                 ///< byte offset of down matrix inside expert blob (L.gu2())
    const void* xq = nullptr;            ///< device Q8_1 input activations [n_tok, n_embd / 32]
    void* hq = nullptr;                  ///< device Q8_1 intermediate scratch [n_tok * n_used, n_ff / 32]
    float* out = nullptr;                ///< device FP32 down outputs [n_tok * n_used, n_embd]
    void* grp_buf = nullptr;             ///< optional >= kPolyMoeGroupBytes scratch for multi-token expert dedup (rr <= 512)
    size_t grp_bytes = 1024;             ///< capacity of grp_buf in bytes (must be >= kPolyMoeGroupBytes for dedup)
    const float* gate_scale = nullptr;   ///< optional per-expert gate scales [n_expert]
    const float* up_scale = nullptr;     ///< optional per-expert up scales [n_expert]
    float clamp_limit = 0.0f;            ///< SwiGLU clamp limit (+inf for unclamped)
    int n_tok = 0;                       ///< tokens n >= 1
    int n_used = 0;                      ///< routed experts per token
    int n_embd = 0;                      ///< hidden width (<= 4096)
    int n_ff = 0;                        ///< expert intermediate width (<= 4096, multiple of 32)
};

/// True when STRATA_POLY_MOE_FUSED=1 (default false).
bool poly_moe_fused_enabled() noexcept;

/// True when the fused 2-launch MoE path supports these quant formats and dimensions.
bool poly_moe_fused_supported(int gu_type, int d_type, int n_embd, int n_ff) noexcept;

/// Runs the fused 2-launch MoE path (or 3-launch with GPU dedup when n_tok > 1 && n_tok * n_used <= 64 && grp_buf).
/// Returns false without launching anything if preconditions are not met.
bool poly_moe_fused_run(int gu_type, int d_type, const PolyMoeFusedArgs& args, void* stream);

/// Test / benchmark override for 16-warp NT=512 dispatch: -1 = auto (sm_89/sm_120 at 2048x512), 0 = NT=256, 1 = NT=512.
void poly_moe_fused_set_nt512(int mode) noexcept;

/// Test override for GPU expert dedup grouping: -1 = auto (n_tok > 1 && rr <= 64), 0 = off, 1 = force on when rr <= 64.
void poly_moe_fused_set_force_group(int mode) noexcept;

}  // namespace strata::poly
