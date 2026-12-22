// metal/src/poly/moe_i8.hpp - Batched multi-expert INT8 MoE orchestration for --moe-agg on Apple10 Metal 4
// Neural Accelerators (0 extra large memory: strictly reuses dq_store <= 64 MiB).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::metal_detail {

enum class MoeI8Mode : int {
    Off = 0,
    Row = 1,       // per-row INT8 for both gu and down
    GuOnly = 2,    // per-row INT8 for gu only; down stays on existing FP16 path
    K256Down = 3,  // per-row INT8 for gu, per-256-block INT8 for down
};

/// Validate STRATA_METAL_MOE_I8, STRATA_METAL_MOE_I8_MIN_ROWS, and STRATA_METAL_MOE_I8_FORCE at startup.
/// Throws std::runtime_error on invalid values.
void moe_i8_validate_env();

/// Effective active mode (Off unless opt-in enabled, (is_apple10() || force), and Metal 4 matmul2d is ready).
MoeI8Mode metal_moe_i8_mode() noexcept;
bool metal_moe_i8_active() noexcept;

/// Effective Pass-2 row threshold (default 128; 0 disables Pass-2 splitting; env > 0 clamped to >= 64).
int metal_moe_i8_min_rows() noexcept;

/// Whether ggml_type has batched MoE INT8 dequant kernels (q8_0, q4_K, q5_K, q6_K, iq3_xxs, iq3_s, iq2_xxs, iq2_xs, iq2_s).
bool metal_moe_i8_type_supported(int ggml_type) noexcept;

/// Fast eligibility check for Engine::moe_rows_agg() Pass-2 partitioning.
bool metal_moe_i8_can_run(int gu_type, int down_type, int64_t gu_rows, int64_t n_embd, int64_t ff,
                          bool mixed) noexcept;

/// Pre-warm moe_i8 pipelines in Mmq::Mmq() when active; immediate no-op when Off.
void warm_moe_i8_pipelines();

/// Runtime test overrides (pass mode = -1 to restore env defaults; mode 0..3 maps to MoeI8Mode).
void set_moe_i8_override_for_test(int mode, bool force, int min_rows = -1);

struct MoeI8GuParams {
    const void* w_base = nullptr;            // base weight pointer (for d_at or uniform w_stride)
    const int64_t* d_at = nullptr;           // optional device [m_sub] byte offsets from w_base
    const uint64_t* d_ptrs = nullptr;        // optional device [m_sub] raw GPU weight addresses
    const uint8_t* const* h_ptrs = nullptr;  // optional host [m_sub] device pointers for Metal useResource
    size_t w_stride = 0;                     // uniform byte stride between experts (when d_at == null && d_ptrs == null)
    int type = 0;                            // ggml_type
    int64_t nr = 0;                          // output rows per expert (gu_rows)
    int64_t nc = 0;                          // input columns (n_embd)
    const void* src_x_f16 = nullptr;         // [n_tok, nc] FP16 input (agg_d_xq_)
    const int32_t* d_tok_ids = nullptr;      // [sub_rows] token indices into src_x_f16
    int n_tok = 0;                           // number of rows in src_x_f16
    const int32_t* d_bounds = nullptr;       // [m_sub + 1] device prefix sums
    const int* h_slice_len = nullptr;        // [m_sub] host expert row counts
    int m_sub = 0;                           // number of experts in subbatch
    int sub_rows = 0;                        // total rows in subbatch
    float* y = nullptr;                      // [sub_rows, ld] FP32 output (gu_)
    int64_t ld = 0;                          // output leading dimension in floats
    void* stream = nullptr;
};

struct MoeI8DownParams {
    const void* w_base = nullptr;            // base weight pointer (for d_at or uniform w_stride)
    const int64_t* d_at = nullptr;           // optional device [m_sub] byte offsets from w_base
    const uint64_t* d_ptrs = nullptr;        // optional device [m_sub] raw GPU weight addresses
    const uint8_t* const* h_ptrs = nullptr;  // optional host [m_sub] device pointers for Metal useResource
    size_t w_stride = 0;                     // uniform byte stride between experts
    int type = 0;                            // ggml_type
    int64_t nr = 0;                          // output rows per expert (n_embd)
    int64_t nc = 0;                          // input columns (ff)
    const float* gu_f32 = nullptr;           // if non-null: fused SwiGLU+clamp from [sub_rows, 2*nc] FP32
    float clamp_limit = 0.0f;                // SwiGLU clamp limit (>0 && finite clamps; <=0 or inf unclamped)
    const void* src_f16 = nullptr;           // else if gu_f32 == nullptr: convert [sub_rows, nc] FP16 (mq2_) -> i8
    const int32_t* d_bounds = nullptr;       // [m_sub + 1] device prefix sums
    const int* h_slice_len = nullptr;        // [m_sub] host expert row counts
    int m_sub = 0;                           // number of experts in subbatch
    int sub_rows = 0;                        // total rows in subbatch
    float* y = nullptr;                      // [sub_rows, ld] FP32 output (dx_)
    int64_t ld = 0;                          // output leading dimension in floats
    void* stream = nullptr;
};

/// Batched multi-expert INT8 gather + gu projection. Returns false (no GPU work queued) on fallback.
bool metal_moe_i8_gu(const MoeI8GuParams& p);

/// Batched multi-expert INT8 (fused SwiGLU or FP16->i8) + down projection. Returns false (no GPU work queued) on fallback.
bool metal_moe_i8_down(const MoeI8DownParams& p);

/// Direct unit-test launchers for poly_gather_i8_row and poly_swiglu_clamp_i8_{row,k256}.
void moe_i8_gather_row_for_test(const void* src_f16, const int32_t* d_tok_ids, int8_t* dst_i8, float* dst_s,
                                int cols, int sub_rows, int n_tok, void* stream);
void moe_i8_swiglu_clamp_for_test(const float* gu_f32, int8_t* dst_i8, float* dst_s,
                                  int ff, int sub_rows, float limit, bool k256, void* stream);

}  // namespace strata::poly::metal_detail
