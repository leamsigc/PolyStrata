// metal/src/poly/moe_mpp.hpp - Apple10 Metal 4 MPP COOP_K4 runtime probe, direct-dequant GEMM (verify/batch &
// short-prompt), and zero-sync GPU-planned MoE dispatch hooks for strata-poly.
#pragma once

#include "quantized.hpp"
#include "online_tune.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cstddef>
#include <cstdint>

namespace strata::poly::metal_detail {

/// Runtime probe verifying Apple10 Metal 4 MPP single-simdgroup right-input cooperative tensor layout (COOP_K4)
/// across all instantiated TN in {16, 32, 64} with TM=16, TK=32. Honors COOP_K4=0/1 override; cached once.
bool coop_k4();

/// MoE MPP defaults on with optimized Apple10 autotuning and COOP_K4. Verify is opt-in.
bool moe_mpp_enabled();
bool moe_mpp_explicit();
bool mpp_verify_enabled();

/// Select dequantization only for eligible cached experts that cannot use the MPP path.
OnlineBanditPick pick_moe_dq(OnlineTwoWayBandit& tuner, int gu_type, int d_type, int experts, int embd, int ff);

/// 64-core prompt GEMM tiling (quantized.cpp mm_gemm_ex): STRATA_METAL_GEMM64=1 turns it on alone, =0 turns it off even
/// under STRATA_METAL_MOE_MPP=1 / STRATA_METAL_MPP_VERIFY=1 (which turned it on before it had its own switch); unset
/// keeps that old coupling. Same sums as the 128x64 tile (bit-identical outputs); only the tile shape changes.
bool gemm64_enabled();
/// Coalesced YE + poly_moe_combine (STRATA_METAL_MOE_MPP_COMBINE, default 1 when STRATA_METAL_MOE_MPP=1; =0 keeps
/// scattered dx_ + moe_sum for clean A/B).
bool moe_mpp_combine_enabled();

/// Whether ggml_type has a W8<F> direct-dequant COOP_K4 decoder in moe_mpp.metal.
bool mpp_k4_type_supported(int ggml_type) noexcept;

/// Direct-dequant COOP_K4 dense MPP over FP16 activations for Mmq::mul() (fixes short-prompt n < 128 and >64 MiB heads).
bool mpp_dense_mul_f16(const void* w, int type, int64_t nr, int64_t nc, const void* x_f16,
                       const int32_t* ids, int64_t total, float* y, int64_t ld, void* stream);

/// Pre-warm COOP_K4 probe and opt-in MoE MPP pipelines during Mmq::Mmq() when any Stage A flag is enabled.
/// Zero-cost immediate return when all Stage A flags are off/unset.
void warm_moe_mpp_pipelines();

/// Fused Metal 4 MPP threadgroup-staged subbatch launcher (poly_moe_gu_tg_exact + poly_moe_down_tg_ye_exact) for
/// Engine::moe_rows_agg() run_subbatch(). Works on both Apple9 (M4) and Apple10 (M5) without requiring coop_k4().
struct MoeMppTgSubbatchParams {
    const uint64_t* d_gu_ptrs = nullptr;       // [m_sub] device table of gate base pointers
    const uint64_t* d_dn_ptrs = nullptr;       // [m_sub] device table of down base pointers
    const uint8_t* const* h_gu_ptrs = nullptr; // [m_sub] host view of gate pointers (for Metal residency)
    const uint8_t* const* h_dn_ptrs = nullptr; // [m_sub] host view of down pointers (for Metal residency)
    size_t up_off = 0;                         // byte offset from gate base to up base (L.gu_bytes)
    size_t down_off = 0;                       // byte offset from dn_ptrs[j] to down base (0 or L.gu2())
    int gu_type = 0;
    int d_type = 0;
    int n_embd = 0;
    int n_ff = 0;
    int m_sub = 0;
    int sub_rows = 0;
    int n_tiles = 0;
    float clamp_limit = 0.0f;
    const void* x_f16 = nullptr;               // [sub_rows, n_embd] FP16 (mq_)
    void* hs_f16 = nullptr;                    // [sub_rows, n_ff] FP16 (mq2_)
    float* dx_f32 = nullptr;                   // [sub_rows, n_embd] FP32 (dx_)
    const int32_t* d_tiles = nullptr;          // [2 * n_tiles] int2(j | (r << 16), row0)
    const uint32_t* d_meta = nullptr;          // [1] uint32_t(n_tiles)
    void* stream = nullptr;
};
bool metal_moe_mpp_tg_subbatch_ready(int gu_type, int d_type, int n_embd, int n_ff) noexcept;
bool metal_moe_mpp_tg_subbatch(const MoeMppTgSubbatchParams& p);

/// Test-only runtime overrides (ignored unless called from parity tests; pass -1 to restore env default).
void set_mpp_overrides_for_test(int moe_mpp, int mpp_verify, int moe_min_rows = -1,
                                int gemm64 = -1, int moe_combine = -1, int agg_mpp_tg = -1);

}  // namespace strata::poly::metal_detail
