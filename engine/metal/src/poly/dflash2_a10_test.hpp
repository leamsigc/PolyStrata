// metal/src/poly/dflash2_a10_test.hpp - Internal test & benchmark hooks for DFlash2 Turbo Suite on Metal.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly::metal_detail {

struct MetalHwTopo;

/// True when running on Apple10 GPU hardware (mirrors hw_topo().is_apple10).
bool df2_is_apple10() noexcept;

/// Inline Metal 4 MSL sources for the split-planar Q8_0 COOP_K4 DFlash2 GEMM libraries.
const std::string& df2_a10_source();
const std::string& df2_a10_v2_source();

/// Opt-in toggles & test overrides (-1 = env, 0 = force off, 1 = force on).
/// All feature flags default OFF (0); STRATA_METAL_DF2_SPLITK is a rollback switch inside DF2_A10 (default 1 when DF2_A10=1).
bool df2_a10_enabled() noexcept;
void df2_a10_set_override(int v) noexcept;

bool df2_splitk_enabled() noexcept;
void df2_splitk_set_override(int v) noexcept;

int df2_q8_v2_mode() noexcept;
int df2_q8_v2_flag_val() noexcept;
void df2_q8_v2_set_override(int v) noexcept;

bool df2_conv_vec_enabled() noexcept;
void df2_conv_vec_set_override(int v) noexcept;

bool df2_kv_fp16_enabled() noexcept;
void df2_kv_fp16_set_override(int v) noexcept;

/// Lazy Split-K scratch accounting and arrival counter verification.
size_t df2_a10_scratch_allocated_bytes() noexcept;
bool df2_a10_tile_arrive_all_zero() noexcept;

/// Pipeline compilation checks for Metal 4 libraries (returns false on non-Apple10 or compiler failure).
bool df2_a10_compile_all_pipelines() noexcept;
bool df2_a10_v2_compile_all_pipelines() noexcept;

/// Selected config labels for policy tests.
const char* df2_a10_pick_label(int n_in, int total_rows) noexcept;
const char* df2_a10_v2_pick_label(int mode, int n_in, int total_rows, int ncols) noexcept;

/// DFlash2 Apple10 split-planar Q8_0 COOP_K4 GEMM dispatchers (v1: ncols = 4..16; v2: ncols = 17..32).
bool df2_a10_gemm_q8(const void* const* w_q, const void* const* w_d, const void* x_h,
                     float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                     void* stream);
bool df2_a10_gemm_q8_cfg_sk(const void* const* w_q, const void* const* w_d, const void* x_h,
                            float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                            int tn, int k_sg, int sk, void* stream);
bool df2_a10_v2_gemm_q8(const void* const* w_q, const void* const* w_d, const void* x_h,
                        float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                        int mode, void* stream);
bool df2_a10_v2_gemm_q8_explicit(const void* const* w_q, const void* const* w_d, const void* x_h,
                                 float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                                 int kind, int tn, int k_sg, int sk, void* stream);

/// Raw kernel wrappers from dflash2.metal for direct parity tests (cross-chip: Apple9 & Apple10).
void df2_f32_to_half_raw(const float* src, void* dst_h, int64_t total, void* stream);
void df2_rms_quant_raw(const float* h, const float* gamma, float* xn_out, void* xq_out, float* xd_out,
                       void* xh_out, int N, float eps, int ncols, void* stream);
void df2_conv_quant_raw(const float* xin, const float* dyn_in, int dyn_stride, const float* base,
                        float* xc_out, void* xq_out, float* xd_out, void* xh_out,
                        int H, int group, int B, int blk_len, void* stream);
void df2_conv_rms_quant_raw(const float* xin, const float* dyn_in, int dyn_stride, const float* base,
                            float* h_rw, const float* gamma, float* xn_out, int H, int group, float eps,
                            void* xq_out, float* xd_out, void* xh_out, int B, int blk_len, bool use_vec,
                            void* stream);
void df2_swiglu_quant_raw(const float* gate, const float* up, float* out_f, void* xq_out, float* xd_out,
                          void* xh_out, int I, int B, void* stream);
void df2_attn_merge_raw(const float* part, const int32_t* s_dev, float* ao_out, void* xq_out, float* xd_out,
                        void* xh_out, int win, int n_heads, int n_kv, int q_tiles, int B, int n_slots,
                        void* stream);

/// Baseline planar Q8_0 quantization and GEMM launchers from dflash2.metal for parity & A/B checks.
void df2_baseline_quant_rows(const float* x, int n_in, void* xq, float* xd, int ncols, void* stream);
void df2_baseline_gemm_q8(const void* const* w_q, const void* const* w_d, const void* xq, const float* xd,
                          float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                          const char* kname, void* stream);

/// Pure selector for planar Q8_0 DFlash2 GEMM kernel and launch geometry (Apple9 M4 + Apple10 tiers).
const char* df2_gemm_q8_kernel_name(const MetalHwTopo& topo, uint64_t ram_bytes, int env, bool autotune,
                                    bool optimize, int ncols, int n_in, int total_rows, bool all_mult8,
                                    uint32_t* rows_per_tg_out = nullptr,
                                    uint32_t* threads_out = nullptr) noexcept;

}  // namespace strata::poly::metal_detail
