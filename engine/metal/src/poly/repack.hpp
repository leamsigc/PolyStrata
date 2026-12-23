#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::kernels {
struct NativeMmvqMany;
struct MmvqSlots;
}

namespace strata::poly {

/// Returns true iff STRATA_METAL_PLANAR_Q8=1 is set in the environment (default 0, opt-in).
bool metal_planar_q8_enabled() noexcept;

/// Load-time mutual exclusion guard: disables Planar Q8_0 with a stderr warning whenever any
/// non-planar-aware path is active (--no-metal-optimize, --dense-requant, STRATA_METAL_MPP_VERIFY=1,
/// or STRATA_METAL_MOE_MPP=1).
bool metal_planar_q8_allowed(bool metal_optimize, bool has_dense_requant, bool warn = true) noexcept;

/// Returns true iff a Q8_0 dense matrix shape [n_in, n_out] is eligible for Planar Q8_0 repack
/// (32-element block aligned, fits within Mmq::mul's 64 MiB FP16 dequant buffer).
bool metal_planar_q8_shape_eligible(int64_t n_in, int64_t n_out) noexcept;

/// Fast atomic check: false whenever no Planar Q8_0 tensors are registered (0 overhead on default path).
bool metal_planar_q8_registry_active() noexcept;

/// Register / unregister a device-address range [dev_ptr, dev_ptr + bytes) holding Planar Q8_0 data.
void metal_planar_q8_register(const void* dev_ptr, size_t bytes, int64_t n_in, int64_t n_out);
void metal_planar_q8_unregister(const void* dev_ptr);
void metal_planar_q8_unregister_range(const void* base, size_t bytes);
void metal_planar_q8_clear_registry();
bool metal_planar_q8_is_registered(const void* dev_ptr) noexcept;

/// Hard abort invoked when any non-planar-aware dispatch entry receives a registered Planar Q8_0 tensor.
[[noreturn]] void metal_planar_q8_abort_unsupported(const char* entry_point, const void* ptr) noexcept;

inline void metal_planar_q8_guard(const char* entry_point, int ggml_type, const void* ptr) noexcept {
    if (__builtin_expect(ggml_type == 8 && ptr != nullptr && metal_planar_q8_registry_active(), 0)) {
        if (metal_planar_q8_is_registered(ptr)) metal_planar_q8_abort_unsupported(entry_point, ptr);
    }
}

/// Returns true iff STRATA_METAL_FAST_MATH=1 is set (default 0, opt-in).
/// Strictly allowlisted to pure linear GEMV kernels; never used for norms, activations, softmax, or GDN.
bool metal_fast_math_enabled() noexcept;

/// Zero-extra-VRAM streaming CPU repack from GGUF block_q8_0 [n_out, n_in/32] into Planar Q8_0 [qs | d].
/// `dst_planar` may be a host pointer obtained via `gpu::host_view(dev_ptr)` or a staging buffer.
void repack_q8_0_to_planar_cpu(const void* src_gguf, void* dst_planar, int64_t n_in, int64_t n_out);

/// Zero-extra-GPU-VRAM in-place repack of a unified-memory Metal Q8_0 buffer [n_out, n_in/32] -> Planar Q8_0.
/// Synchronizes `stream` before touching unified memory; allocates 0 bytes on the GPU.
void repack_q8_0_to_planar_inplace(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream);

/// Pure GPU out-of-place repack kernel: `src_dev` (GGUF Q8_0) -> `dst_dev` (Planar Q8_0).
void repack_q8_0_to_planar_gpu(const void* src_dev, void* dst_dev, int64_t n_in, int64_t n_out, void* stream);

/// 128-bit coalesced Planar Q8_0 GEMV for rows=1..8.
void planar_q8_mmvq(const void* w_planar, const void* x_q8_1, float* y, int ni, int no, int rows, void* stream,
                    bool fast_math = false);

/// 128-bit coalesced Planar Q8_0 multi-matrix GEMV (`native_mmvq_many[_rows]`) for rows=1..8.
void planar_q8_mmvq_many(const kernels::NativeMmvqMany& m, int ni, int rows, void* stream, bool fast_math = false);

/// 128-bit coalesced Planar Q8_0 -> FP16 dequantization for `Mmq::mul()` prefill GEMM.
void planar_q8_dq_to_f16(const void* w_planar, void* dst_f16, int64_t nr, int64_t nc, void* stream);

// ---- 16B-Aligned Planar TileQ8_0_K8 & TileQ6K_N8 Repack Library (0 Extra Bytes) ----

enum class PlanarPackFormat : uint8_t {
    None = 0,
    Q8_0_Legacy = 1,
    Q8_0_K8 = 2,
    Q6_K_N8 = 3,
};

/// Returns true iff STRATA_METAL_PLANAR_PACK=1 is set in the environment (default false, opt-in).
bool metal_planar_pack_enabled() noexcept;

/// Load-time mutual exclusion guard for STRATA_METAL_PLANAR_PACK=1.
bool metal_planar_pack_allowed(bool metal_optimize, bool all_cached, bool has_dense_requant,
                               bool warn = true) noexcept;

/// Alignment (16B) and shape (n_in >= 256, n_in % 256 == 0, n_out >= 1) eligibility checks.
bool metal_planar_q8_k8_eligible(const void* ptr, int64_t n_in, int64_t n_out) noexcept;
bool metal_planar_q6_n8_eligible(const void* ptr, int64_t n_in, int64_t n_out) noexcept;

/// Returns true iff Apple10 MPP matmul2d<16, 16, 32> COOP_K4 planar kernels are supported on this GPU.
bool metal_planar_pack_a10_available() noexcept;

/// Lazy probe verifying pure-MSL TileQ6K_N8 repack + GEMV pipelines compile in poly_repack_q8.
/// Fail-closed (returns false on compilation failure); 0 compile overhead when TileQ6K_N8 is off.
bool metal_planar_q6_n8_msl_ready() noexcept;

/// Extended thread-safe planar format registry (lock-free atomic fast path when empty).
bool metal_planar_pack_registry_active() noexcept;
void metal_planar_pack_register(const void* dev_ptr, size_t bytes, PlanarPackFormat fmt,
                                int64_t n_in, int64_t n_out);
/// Register a strided expert matrix range [dev_ptr, dev_ptr + (n_exp - 1) * stride_bytes + elem_bytes)
/// as a single registry entry so intervening gate/up matrices never false-match.
void metal_planar_pack_register_strided(const void* dev_ptr, size_t elem_bytes, size_t stride_bytes,
                                        int64_t n_exp, PlanarPackFormat fmt,
                                        int64_t n_in, int64_t n_out);
void metal_planar_pack_unregister_range(const void* base, size_t bytes);
void metal_planar_pack_clear_registry();
PlanarPackFormat metal_planar_pack_query(const void* dev_ptr) noexcept;
PlanarPackFormat metal_planar_pack_query_entry(const void* dev_ptr, int64_t* n_in_out = nullptr,
                                               int64_t* n_out_out = nullptr) noexcept;

// ---- Line 25: STRATA_METAL_PLANAR_Q8_K8 (0-VRAM In-Place TileQ8_0_K8 for GR & Dense) ----

enum PlanarQ8K8Mode : int {
    kPlanarQ8K8Off = 0,
    kPlanarQ8K8Hc = 1,
    kPlanarQ8K8Dense = 2,
    kPlanarQ8K8All = 3,
    kPlanarQ8K8DenseNarrow = 4,
};

/// Parse STRATA_METAL_PLANAR_Q8_K8: unset/"0"/"off"/"false"/"no"/invalid -> 0, "hc" -> 1, "dense" -> 2, "1"/"all" -> 3, "dense_narrow"/"narrow" -> 4.
int metal_planar_q8_k8_mode() noexcept;

/// Load-time mutual exclusion guard for TileQ8_0_K8 environment compatibility
/// (checks !metal_optimize, has_dense_requant, and STRATA_METAL_PLANAR_Q8=1, independent of STRATA_METAL_PLANAR_Q8_K8 mode).
bool metal_planar_q8_k8_env_allowed(bool metal_optimize, bool has_dense_requant, bool warn = true) noexcept;

/// Load-time mutual exclusion guard for STRATA_METAL_PLANAR_Q8_K8.
bool metal_planar_q8_k8_allowed(bool metal_optimize, bool has_dense_requant, bool warn = true) noexcept;

/// Hard abort invoked when any non-planar-aware dispatch entry receives a registered TileQ8_0_K8 tensor.
[[noreturn]] void metal_planar_q8_k8_abort_unsupported(const char* entry_point, const void* ptr) noexcept;

inline void metal_planar_q8_k8_guard(const char* entry_point, int ggml_type, const void* ptr) noexcept {
    if (__builtin_expect(ggml_type == 8 && ptr != nullptr && metal_planar_pack_registry_active(), 0)) {
        if (metal_planar_pack_query(ptr) == PlanarPackFormat::Q8_0_K8) {
            metal_planar_q8_k8_abort_unsupported(entry_point, ptr);
        }
    }
}

/// Coalesced Q8_1-input GEMV kernels for TileQ8_0_K8 (fast_math=false; chunks rows > 8 by 8).
void planar_q8_k8_mmvq(const void* w_k8, const void* x_q8_1, float* y, int ni, int no, int rows, void* stream);
void planar_q8_k8_mmvq_many(const kernels::NativeMmvqMany& m, int ni, int rows, void* stream);

// ---- Hardcore 2 Planar MVP Step P1: STRATA_METAL_PLANAR_Q6K (0-VRAM In-Place TileQ6K_N8) ----

enum PlanarQ6KMode : int {
    kPlanarQ6KOff = 0,
    kPlanarQ6KMoe = 1,
    kPlanarQ6KHead = 2,
    kPlanarQ6KAll = 3,
};

/// Parse STRATA_METAL_PLANAR_Q6K: unset/"0"/invalid -> 0, "moe" -> 1, "head" -> 2, "1"/"all" -> 3.
int metal_planar_q6k_mode() noexcept;

/// Opt-in gate (STRATA_METAL_PLANAR_Q6K_TM32_FT1, default false):
/// Dispatches full-tile overlap TM32 TileQ6K_N8 kernel for non-indexed planar Q6_K rows 17..32
/// when no >= 16, (no & 3) == 0, and y_f32 is 16B aligned.
bool metal_planar_q6k_tm32_ft1_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_PLANAR_Q6K_TM32_FT1 (-1 = env default, 0 = off, 1 = on).
void metal_planar_q6k_tm32_ft1_set_override(int v) noexcept;

/// Load-time gating & mutual exclusion for STRATA_METAL_PLANAR_Q6K.
/// Intentionally allows opt_.metal_balanced when big_ram_ok (metal_small_ram_cap() == SIZE_MAX);
/// shrink_cache() and D2H copies guard planar_q6_n8 layers directly.
int metal_planar_q6k_allowed(bool metal_optimize, bool all_cached, bool has_dense_requant,
                             bool is_split, bool big_ram_ok, bool moe_a10_ok, bool moe_mpp_a10_ok,
                             bool has_sme_runner, bool warn = true) noexcept;

/// Hard abort invoked when any non-planar-aware dispatch entry receives a registered TileQ6K_N8 tensor.
[[noreturn]] void metal_planar_q6_n8_abort_unsupported(const char* entry_point, const void* ptr) noexcept;

inline void metal_planar_q6_n8_guard(const char* entry_point, int ggml_type, const void* ptr) noexcept {
    if (__builtin_expect(ggml_type == 14 && ptr != nullptr && metal_planar_pack_registry_active(), 0)) {
        if (metal_planar_pack_query(ptr) == PlanarPackFormat::Q6_K_N8) {
            metal_planar_q6_n8_abort_unsupported(entry_point, ptr);
        }
    }
}

/// Hard abort if a device slot pointer table (e.g. d_slots_ + il * n_expert_) points to a registered
/// TileQ6K_N8 down matrix at `table[0] + offset`. No-op when registry is inactive or type != 14.
void metal_planar_q6_n8_guard_table(const char* entry_point, int ggml_type,
                                    const void* const* table_dev, uint64_t offset,
                                    int n_entries = 1, const int32_t* ids_dev = nullptr) noexcept;

/// Pre-allocate per-stream FP16 activation scratch for planar_q6_n8_gemm_f32[_indexed] before graph capture.
/// Returns false (no throw) if the stream is capturing or allocation fails. Never called when head repack is off.
bool metal_planar_q6_n8_ensure_f16_scratch(void* stream, size_t elems) noexcept;

/// Pure-MSL TileQ6K_N8 routed MoE down GEMV reading Q8_1 activations (M=1..3 / fallback for native_mmvq_ids).
void planar_q6_n8_ids_q8_1(const void* const* table, const int32_t* ids, uint64_t offset,
                           const void* x_q8_1, size_t x_stride, int x_every,
                           float* y, size_t y_stride, int count, int ni, int no,
                           void* stream, bool fast_math = false);

/// Pure-MSL TileQ6K_N8 GEMV reading Q8_1 activations (for native_mmvq / rows >= 1 fallback).
void planar_q6_n8_mmvq(const void* w_n8, const void* x_q8_1, float* y, int ni, int no, int rows,
                       void* stream, bool fast_math = false);

/// Pure-MSL TileQ6K_N8 multi-slot GEMV reading Q8_1 activations (count=1..8 independent slots in one dispatch).
void planar_q6_n8_mmvq_slots(const kernels::MmvqSlots& a, int count, int ni, int no,
                             void* stream, bool fast_math = false);

/// Convenience FP32-input wrappers (convert small 1..32 row activations to FP16, then dispatch
/// planar_q6_n8_gemm_f16[_indexed]). Reuses metal_dense_a10_to_half when available, else tiny stream ring.
void planar_q6_n8_gemm_f32(const void* w_n8, const float* x_f32, float* y_f32,
                           int ni, int no, int rows, void* stream, bool fast_math = false);
void planar_q6_n8_gemm_f32_indexed(const void* w_n8, const int32_t* row_ids, int n_sel, int no_full,
                                   const float* x_f32, float* y_f32,
                                   int ni, int rows, void* stream, bool fast_math = false);

/// CPU streaming repacks (0 extra bytes, bit-exact with GPU in-place repacks).
void repack_q8_0_to_k8_cpu(const void* src_gguf, void* dst_k8, int64_t n_in, int64_t n_out);
void repack_q8_0_to_k8_inplace_cpu(void* buf, int64_t n_in, int64_t n_out);
void repack_q6_k_to_n8_cpu(const void* src_gguf, void* dst_n8, int64_t n_in, int64_t n_out);
void repack_q6_k_to_n8_inplace_cpu(void* buf, int64_t n_in, int64_t n_out);

/// GPU in-place repacks (0 B extra VRAM; supports 2D and 3D strided expert tensors).
/// Requires 16B-aligned `dev_ptr` and (when n_exp > 1 or non-zero) 16B-aligned `exp_stride_bytes`.
/// For Q6_K_N8 with nb > 16 (n_in > 4096), synchronizes `stream` and falls back to CPU in-place repack.
void repack_q8_0_to_k8_inplace_gpu(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream,
                                   int64_t n_exp = 1, size_t exp_stride_bytes = 0);
void repack_q6_k_to_n8_inplace_gpu(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream,
                                   int64_t n_exp = 1, size_t exp_stride_bytes = 0);

/// 128-bit coalesced FP16 dequantization of TileQ8_0_K8 and TileQ6K_N8 [nr, nc] -> FP16 [nr, nc].
void planar_q8_k8_dq_to_f16(const void* w_k8, void* dst_f16, int64_t nr, int64_t nc, void* stream);
void planar_q6_n8_dq_to_f16(const void* w_n8, void* dst_f16, int64_t nr, int64_t nc, void* stream);

/// Planar FP16-input GEMV (M=1, all Macs) & Apple10 matmul2d<16, 16, 32> GEMM (M=2..16; M1-M4 fallback).
void planar_q8_k8_gemm_f16(const void* w_k8, const void* x_f16, float* y_f32,
                           int ni, int no, int rows, void* stream, bool fast_math = false);
void planar_q6_n8_gemm_f16(const void* w_n8, const void* x_f16, float* y_f32,
                           int ni, int no, int rows, void* stream, bool fast_math = false);
void planar_q6_n8_gemm_f16_indexed(const void* w_n8, const int32_t* row_ids, int n_sel, int no_full,
                                   const void* x_f16, float* y_f32,
                                   int ni, int rows, void* stream, bool fast_math = false);
void planar_q6_n8_moe_gemm_f16(const void* w_n8_3d, size_t exp_stride_bytes,
                               const int32_t* expert_ids, int n_active,
                               const void* x_f16, float* y_f32,
                               int ni, int no, int rows, void* stream,
                               bool fast_math = false, bool x_per_expert = true);

/// Apples-to-apples raw GGML baselines (identical tile, grid, Split-K, and SIMD structure).
void raw_ggml_q8_0_gemm_f16_ref(const void* w_ggml, const void* x_f16, float* y_f32,
                                int ni, int no, int rows, void* stream, bool fast_math = false);
void raw_ggml_q6_k_gemm_f16_ref(const void* w_ggml, const void* x_f16, float* y_f32,
                                int ni, int no, int rows, void* stream, bool fast_math = false);
void raw_ggml_q6_k_moe_gemm_f16_ref(const void* w_ggml_3d, size_t exp_stride_bytes,
                                    const int32_t* expert_ids, int n_active,
                                    const void* x_f16, float* y_f32,
                                    int ni, int no, int rows, void* stream,
                                    bool fast_math = false, bool x_per_expert = true);

namespace metal_detail {
/// Pure env/override check for STRATA_METAL_PLANAR_Q6K_TM32_FT1 (for policy tests on all Macs).
bool planar_q6k_tm32_ft1_flag_on() noexcept;

/// Compile-only verification of all 21 Apple10 MPP matmul2d planar pipelines (Safe + Fast).
/// Used by unit tests on macOS 26+ (including non-Apple10 M1-M4); never called on production paths.
bool verify_planar_pack_a10_pipelines_compile(std::string* err_out = nullptr);
}  // namespace metal_detail

}  // namespace strata::poly
