// metal/src/poly/qsa_a10.hpp - Opt-in high-occupancy 0-TGSM 0-barrier Apple10 QSA Attend
// for single-stream decode (M=1..16) and multi-sequence batch decode (B<=32), plus
// opt-in Apple10 shared-prefix single-tile QSA scoring.
// All feature flags default OFF (0); allocates 0 GPU bytes and compiles 0 pipelines on
// non-Apple10 or when disabled.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#if __has_include("qwen4_kernels.hpp")
#include "qwen4_kernels.hpp"
#else
#include "../../../src/poly/qwen4_kernels.hpp"
#endif

namespace strata::poly {

/// Closed-form adaptive split count for qsa_a10 (ICB-static, 0 extra VRAM).
/// Returns 0 if geometry/buffer is ineligible; otherwise clamped to [1, 64].
int qsa_a10_pick_splits(int rows, int n_head, int n_kv, int dim,
                        int sel_cap, size_t part_floats, int gpu_cores) noexcept;

/// Adaptive split count for multi-sequence qsa_a10 with optional merge_v2 split boost.
int qsa_a10_pick_splits_seqs(int rows, int n_head, int n_kv, int dim,
                             int sel_cap, size_t part_floats, int gpu_cores,
                             bool merge_v2, int boost) noexcept;

/// Opt-in Apple10 multi-sequence QSA split boost value (STRATA_METAL_QSA_SEQS_SPLIT_BOOST, default 0).
/// Returns 0 unless metal_qsa_a10_fast_enabled() && metal_qsa_a10_merge_v2_enabled();
/// otherwise 0 (off), 1 (auto default target = 16), or an explicit target split count in [2, 64].
int metal_qsa_seqs_split_boost() noexcept;

/// Opt-in Apple10 2-segment Q8_0 KV Copy-on-Write multi-sequence QSA attend toggle
/// (STRATA_METAL_QSA_A10_COW, default OFF / 0; requires metal_qsa_a10_fast_enabled()).
bool metal_qsa_a10_cow_enabled() noexcept;
void metal_qsa_a10_cow_set_override(int v) noexcept;

/// Opt-in gated single-sequence QSA attend (supports out_f32, out_xh, q8_out, q8_out+out_f32, out_xh+out_f32).
/// Returns true iff launched; false to fall back safely to existing paths.
bool q4_qsa_a10_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                       const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                       const float* qg, void* out_xh, float* out_f32, void* q8_out,
                       float* part_buf, size_t part_floats,
                       int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream);

/// Opt-in gated single-sequence NVFP4-G16 QSA attend (supports out_f32, out_xh, q8_out, q8_out+out_f32, out_xh+out_f32).
/// Returns true iff launched; false to fall back safely to existing paths.
bool q4_qsa_a10_attend_nvfp4_try(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                 const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                 const float* qg, void* out_xh, float* out_f32, void* q8_out,
                                 float* part_buf, size_t part_floats,
                                 int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream);

namespace metal_detail {

/// Lazily compiles the 2 specialized _fexp kernels + 3 qsa_a10 merge kernels (0 B GPU alloc).
bool qsa_a10_fexp_ready() noexcept;

/// Lazily compiles the 2 NVFP4 split kernels + 3 qsa_a10 base merge kernels (0 B GPU alloc).
bool qsa_a10_nvfp4_ready() noexcept;

/// Lazily compiles the specialized NVFP4 _fexp kernel + 3 qsa_a10 base merge kernels (0 B GPU alloc).
bool qsa_a10_nvfp4_fexp_ready() noexcept;

/// Lazily compiles the 3 8-warp FP32 merge_v2 kernels (0 B GPU alloc).
bool qsa_a10_merge_v2_ready() noexcept;

/// Lazily compiles the 2 CoW multi-seq split kernels + 3 qsa_a10 merge kernels (0 B GPU alloc).
bool qsa_a10_cow_ready() noexcept;

/// Lazily compiles the _cow_fexp multi-seq split kernel + 3 qsa_a10 merge kernels (0 B GPU alloc).
bool qsa_a10_cow_fexp_ready() noexcept;

/// Parse STRATA_METAL_QSA_SEQS_SPLIT_BOOST value: unset/empty/0/off/false/no -> 0;
/// 1/on/true/yes -> 1; positive integer 2..64 -> that integer; any other invalid string -> 0.
int parse_qsa_seqs_split_boost_env(const char* raw) noexcept;

/// Lazily compiles the 6 shared-prefix QSA score MPP pipelines in "poly_qsa_a10_mpp" (0 B GPU alloc).
bool qsa_a10_shared_pfx_ready() noexcept;

/// Embedded/read MSL source for qsa_a10.metal (for compile-checks and parity tests).
const std::string& qsa_a10_source();

/// MPP-enabled MSL source ("poly_qsa_a10_mpp") for shared-prefix QSA score compile-checks.
const std::string& qsa_a10_mpp_source();

/// Direct raw launcher for shared-prefix QSA score (bypasses Apple10/env gates; enforces all shape/alignment guards).
bool qsa_a10_score_shared_pfx_raw(const float* idx_q, const QsaA10SharedPfxScoreDesc& desc,
                                  float* score, int score_stride, int max_blocks,
                                  int idx_heads, int idx_dim, int idx_block,
                                  bool f16_idx, void* stream, bool dev_k = false);

/// Direct raw launchers for unit parity on BOTH non-Apple10 and Apple10,
/// bypassing metal_qsa_a10_fast_enabled() while enforcing all shape/alignment/buffer guards.
bool qsa_a10_attend_raw(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                        const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                        const float* qg, void* out_xh, float* out_f32, void* q8_out,
                        float* part_buf, size_t part_floats,
                        int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                        bool fexp = false);

bool qsa_a10_attend_seqs_raw(const float* q, const Q4MetalKvSeqs& seqs,
                             const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                             const float* qg, void* out_xh, float* out_f32, void* q8_out,
                             float* part_buf, size_t part_floats,
                             int dim, int n_head, int n_kv, float scale, void* stream,
                             bool fexp = false, int force_merge_v2 = -1, int force_boost = -1);

/// Test-only launcher overriding n_splits (0 = auto) and merge_v2 (8-warp merge + high-splits).
/// Bypasses Apple10/env gates while enforcing all shape/alignment/buffer guards.
bool qsa_a10_attend_splits_for_test(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                                    const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                    const float* qg, void* out_xh, float* out_f32, void* q8_out,
                                    float* part_buf, size_t part_floats,
                                    int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                                    bool fexp = true, int force_splits = 0, bool merge_v2 = false);

/// Direct raw launcher for NVFP4-G16 unit parity on BOTH non-Apple10 and Apple10.
bool qsa_a10_attend_nvfp4_raw(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                              const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                              const float* qg, void* out_xh, float* out_f32, void* q8_out,
                              float* part_buf, size_t part_floats,
                              int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                              bool fexp = false);

/// Test-only NVFP4 launcher overriding n_splits (0 = auto) and merge_v2 (8-warp merge + high-splits).
bool qsa_a10_attend_nvfp4_splits_for_test(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                          const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                          const float* qg, void* out_xh, float* out_f32, void* q8_out,
                                          float* part_buf, size_t part_floats,
                                          int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                                          bool fexp = true, int force_splits = 0, bool merge_v2 = false);

}  // namespace metal_detail
}  // namespace strata::poly
