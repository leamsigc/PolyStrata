#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {
struct NativeMmvqMany;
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

}  // namespace strata::poly
