// src/poly/cpu_experts_sme.hpp - Apple Silicon SME2 (Accelerate BNNS FP16) concurrent MoE prefill runner.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#if defined(STRATA_HAS_METAL_SME)

namespace strata::poly {

/// Returns true if dequant_rows_f16() supports this GGUF quant type id (all 22 GGUF quant types + F32/F16/BF16).
bool sme_can_dequant(int quant_type) noexcept;

/// Parallel NEON dequantization of `rows` rows (each `row_bytes` bytes in `src`, `cols` weights per row) to FP16.
/// Matches half(strata::quant::dequant_row(...)) bit-for-bit across all supported quant types.
void dequant_rows_f16(int quant_type, const void* src, size_t row_bytes, __fp16* dst, int rows, int cols);

struct SmeExpertJob {
    int expert_id = 0;
    const void* w_gate = nullptr;
    const void* w_up = nullptr;
    const void* w_down = nullptr;
    int gu_type = 0;
    int u_type = 0;
    int d_type = 0;
    size_t gu_row_bytes = 0;
    size_t u_row_bytes = 0;
    size_t d_row_bytes = 0;
    const int32_t* tok_rows = nullptr;
    const float* tok_weights = nullptr;
    int m_rows = 0;
    float gate_scale = 1.0f;
    float up_scale = 1.0f;
    float down_scale = 1.0f;
};

/// Optional per-stage timing breakdown (populated only when passed non-null to run_experts()).
struct SmeTimings {
    double gather_ms = 0.0;
    double dequant_ms = 0.0;
    double matmul_ms = 0.0;
    double act_ms = 0.0;
    double scatter_ms = 0.0;
};

/// Runs routed MoE experts on Apple Silicon CPU using parallel NEON dequant-to-FP16 and cached Accelerate BNNS
/// FP16 SME2 BroadcastMatMul filters (with clean cblas_sgemm FP32 fallback).
class SmePrefillRunner {
public:
    SmePrefillRunner();
    ~SmePrefillRunner();
    SmePrefillRunner(const SmePrefillRunner&) = delete;
    SmePrefillRunner& operator=(const SmePrefillRunner&) = delete;

    /// Executes `n_jobs` experts and scatter-accumulates (+=) weighted outputs into `out_cpu[tok * n_embd + j]`.
    /// Caller must zero `out_cpu` before calling if starting a fresh sum.
    void run_experts(const SmeExpertJob* jobs, int n_jobs,
                     const float* xn_host, int n_tokens,
                     int n_embd, int n_ff,
                     float limit, bool gelu, float situ_beta, float situ_lb,
                     float* out_cpu,
                     bool force_fp32 = false,
                     SmeTimings* timings = nullptr);

    /// Same as run_experts(), reading pre-quantized FP16 activations `xn_host_f16[tok * n_embd]` directly
    /// (zero FP32->FP16 conversion on the FP16 BNNS path; NEON FP16->FP32 conversion on the FP32 fallback path).
    void run_experts_f16(const SmeExpertJob* jobs, int n_jobs,
                         const __fp16* xn_host_f16, int n_tokens,
                         int n_embd, int n_ff,
                         float limit, bool gelu, float situ_beta, float situ_lb,
                         float* out_cpu,
                         bool force_fp32 = false,
                         SmeTimings* timings = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::poly

#endif  // defined(STRATA_HAS_METAL_SME)
