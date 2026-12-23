// metal/src/poly/moe_mpp_a10.hpp - Apple10 Metal 4 Prefill Routed MoE On-the-Fly MPP v2:
// 256-thread (SG=8) 8 x execution_simdgroup FP16 (mode=1,2; M_CAP=128),
// opt-in SLC-Tiled 0-Barrier Per-Row INT8 + 128x64 execution_simdgroups<4> NAX (mode=3;
// M_CAP=128, 0 extra VRAM via ye_h/xs_i8 weight chunk aliasing, auto-fallback to mode=2 on small chunks),
// and opt-in SLC-Hot Persistent M_CAP=64 INT8 + static-K NAX + coalesced TGSM epilogue (mode=4;
// M_CAP=64, 2-slot ping-pong e_chunk<=16, block_th=512, 0 extra VRAM <= mode=3, auto-fallback to mode=2 on small chunks),
// hoisted superblock weight decoders (Q4_K/Q5_K/Q6_K/Q8_0/TileQ6K_N8), FP16 YE, and vectorized FP16 combine.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Active Apple10 prefill MoE MPP v2 mode gated by STRATA_METAL_PREFILL_A10 and
/// STRATA_METAL_PREFILL_A10_MOE:
///   0 = disabled (byte-identical legacy metal_moe_mpp_run; 0 pipelines compiled, 0 bytes allocated)
///   1 = Zero-Gather 8 x execution_simdgroup FP16 (gu: 16 KiB tg x tg; down: 8 KiB dev x tg)
///   2 = Unpadded-Gather 8 x execution_simdgroup dev x tg FP16 (default; gu: 16 KiB sG+sU, M_CAP=128; down: 8 KiB)
///   3 = Opt-in SLC-Tiled 0-Barrier Per-Row INT8 + 128x64 execution_simdgroups<4> NAX (0 extra VRAM, net lower scratch)
///   4 = Opt-in SLC-Hot Persistent M_CAP=64 Per-Row INT8 + static-K 16/32/64x64 NAX + coalesced epilogue (<= mode=3 scratch)
int metal_moe_mpp_a10_mode() noexcept;

/// Convenience predicate: metal_moe_mpp_a10_mode() > 0.
bool metal_moe_mpp_a10_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_PREFILL_A10_MOE
/// (-1 = env/default, 0 = off, 1 = zero-gather tg x tg FP16, 2 = unpadded-gather dev x tg FP16,
///  3 = SLC-tiled 0-barrier per-row INT8 NAX, 4 = SLC-hot persistent M_CAP=64 per-row INT8 NAX).
void metal_moe_mpp_a10_set_override(int mode) noexcept;

/// Eligibility check for (gu_type, d_type, n_expert, n_embd, n_ff) under current gate state.
/// When `planar_q6_n8` is true, also requires d_type == 14 and the active mode's q6_K_n8 Down kernel ready.
bool metal_moe_mpp_a10_ready_for(int gu_type, int d_type, int n_expert, int n_embd, int n_ff,
                                 bool planar_q6_n8 = false) noexcept;

/// Pre-warm active moe_mpp_a10 pipelines during Engine::alloc(). Zero-cost immediate return
/// (0 pipelines compiled, 0 scratch bytes allocated) when disabled or on non-Apple10.
void warm_moe_mpp_a10_pipelines();

/// Release MoeMppA10Scratch device allocations (current + retired slabs) when stream is not capturing.
/// Safe to call in Engine::end_read() after synchronizing stream; subsequent prefill re-allocates lazily.
void metal_moe_mpp_a10_release_scratch(void* stream) noexcept;

/// Execute zero-sync Apple10 prefill routed MoE (Gate+Up+SwiGLU -> Down -> Combine into fo).
/// Matches metal_moe_mpp_run semantics: when add_to_out is true (default), adds weighted routed
/// expert output into existing fo (after moe_shared). Optional xn_h_pre bypasses FP32->FP16 conversion.
/// Returns false with zero side effects on fo if disabled, ineligible, or scratch allocation fails.
bool metal_moe_mpp_a10_run(const void* const* table, int gu_type, int d_type,
                           size_t up_off, size_t down_off, int n_expert, int n_used,
                           int n_embd, int n_ff, int n, float clamp_limit,
                           const float* xn, const int32_t* ids,
                           const float* d_wts, float* fo, void* stream,
                           const void* xn_h_pre = nullptr, bool add_to_out = true,
                           bool planar_q6_n8 = false);

namespace metal_detail {

/// Embedded/read MSL source for moe_mpp_a10.metal (for compile-checks and parity tests).
const std::string& moe_mpp_a10_source();

/// Total bytes currently allocated in MoeMppA10Scratch (strictly 0 when disabled or non-Apple10).
size_t moe_mpp_a10_scratch_allocated_bytes() noexcept;

/// Test-only override for mode=3/4 SLC-tiled minimum token count threshold (< 0 restores default 2560).
void set_moe_mpp_a10_i8_min_n_for_test(int min_n) noexcept;

/// Explicit mode launcher for parity tests and A/B benchmarks (mode in {1, 2, 3, 4}, bypasses Apple10 gate).
bool moe_mpp_a10_run_mode(int mode, const void* const* table, int gu_type, int d_type,
                          size_t up_off, size_t down_off, int n_expert, int n_used,
                          int n_embd, int n_ff, int n, float clamp_limit,
                          const float* xn, const int32_t* ids,
                          const float* d_wts, float* fo, void* stream,
                          const void* xn_h_pre = nullptr, bool add_to_out = true,
                          bool unchunked = false, bool planar_q6_n8 = false);

}  // namespace metal_detail
}  // namespace strata::poly
