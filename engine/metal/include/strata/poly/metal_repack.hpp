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
bool metal_fast_math_enabled() noexcept;

enum class PlanarPackFormat : uint8_t {
    None = 0,
    Q8_0_Legacy = 1,
    Q8_0_K8 = 2,
    Q6_K_N8 = 3,
};

enum PlanarQ6KMode : int {
    kPlanarQ6KOff = 0,
    kPlanarQ6KMoe = 1,
    kPlanarQ6KHead = 2,
    kPlanarQ6KAll = 3,
};

enum PlanarQ8K8Mode : int {
    kPlanarQ8K8Off = 0,
    kPlanarQ8K8Hc = 1,
    kPlanarQ8K8Dense = 2,
    kPlanarQ8K8All = 3,
    kPlanarQ8K8DenseNarrow = 4,
};

bool metal_planar_q8_k8_eligible(const void* ptr, int64_t n_in, int64_t n_out) noexcept;
int metal_planar_q8_k8_mode() noexcept;
bool metal_planar_q8_k8_allowed(bool metal_optimize, bool has_dense_requant, bool warn = true) noexcept;
[[noreturn]] void metal_planar_q8_k8_abort_unsupported(const char* entry_point, const void* ptr) noexcept;
void repack_q8_0_to_k8_inplace_gpu(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream,
                                   int64_t n_exp = 1, size_t exp_stride_bytes = 0);

bool metal_planar_q6_n8_eligible(const void* ptr, int64_t n_in, int64_t n_out) noexcept;
bool metal_planar_pack_a10_available() noexcept;
bool metal_planar_q6_n8_msl_ready() noexcept;
bool metal_planar_pack_registry_active() noexcept;
void metal_planar_pack_register(const void* dev_ptr, size_t bytes, PlanarPackFormat fmt,
                                int64_t n_in, int64_t n_out);
void metal_planar_pack_register_strided(const void* dev_ptr, size_t elem_bytes, size_t stride_bytes,
                                        int64_t n_exp, PlanarPackFormat fmt,
                                        int64_t n_in, int64_t n_out);
void metal_planar_pack_unregister_range(const void* base, size_t bytes);
PlanarPackFormat metal_planar_pack_query(const void* dev_ptr) noexcept;
PlanarPackFormat metal_planar_pack_query_entry(const void* dev_ptr, int64_t* n_in_out = nullptr,
                                               int64_t* n_out_out = nullptr) noexcept;
int metal_planar_q6k_mode() noexcept;
int metal_planar_q6k_allowed(bool metal_optimize, bool all_cached, bool has_dense_requant,
                             bool is_split, bool big_ram_ok, bool moe_a10_ok, bool moe_mpp_a10_ok,
                             bool has_sme_runner, bool warn = true) noexcept;
bool metal_planar_q6_n8_ensure_f16_scratch(void* stream, size_t elems) noexcept;
[[noreturn]] void metal_planar_q6_n8_abort_unsupported(const char* entry_point, const void* ptr) noexcept;
void repack_q6_k_to_n8_inplace_gpu(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream,
                                   int64_t n_exp = 1, size_t exp_stride_bytes = 0);
void planar_q6_n8_ids_q8_1(const void* const* table, const int32_t* ids, uint64_t offset,
                           const void* x_q8_1, size_t x_stride, int x_every,
                           float* y, size_t y_stride, int count, int ni, int no,
                           void* stream, bool fast_math = false);
void planar_q6_n8_gemm_f16(const void* w_n8, const void* x_f16, float* y_f32,
                           int ni, int no, int rows, void* stream, bool fast_math = false);
void planar_q6_n8_gemm_f32(const void* w_n8, const float* x_f32, float* y_f32,
                           int ni, int no, int rows, void* stream, bool fast_math = false);
void planar_q6_n8_gemm_f32_indexed(const void* w_n8, const int32_t* row_ids, int n_sel, int no_full,
                                   const float* x_f32, float* y_f32,
                                   int ni, int rows, void* stream, bool fast_math = false);

}  // namespace strata::poly
