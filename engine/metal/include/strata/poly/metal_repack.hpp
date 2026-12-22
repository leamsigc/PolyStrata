#pragma once
// Host-facing Metal Planar Q8_0 load-time repack & registry helpers (Metal builds only).
#include <cstddef>
#include <cstdint>

namespace strata::poly {

bool metal_planar_q8_enabled() noexcept;
bool metal_planar_q8_allowed(bool metal_optimize, bool has_dense_requant, bool warn = true) noexcept;
bool metal_planar_q8_shape_eligible(int64_t n_in, int64_t n_out) noexcept;
bool metal_planar_q8_registry_active() noexcept;
void metal_planar_q8_register(const void* dev_ptr, size_t bytes, int64_t n_in, int64_t n_out);
void metal_planar_q8_unregister_range(const void* base, size_t bytes);
bool metal_planar_q8_is_registered(const void* dev_ptr) noexcept;
void repack_q8_0_to_planar_cpu(const void* src_gguf, void* dst_planar, int64_t n_in, int64_t n_out);

}  // namespace strata::poly
