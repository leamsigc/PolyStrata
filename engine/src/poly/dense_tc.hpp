// src/poly/dense_tc.hpp - Tensor Core dense prefill GEMM dispatcher:
//  1) W8A8 Q8_0 INT8 Tensor Core GEMM (STRATA_POLY_Q8_TC, prefill_q8_gemm.cu)
//  2) 64x64 Thin Prefill Kernel for narrow BF16/FP16 projections (STRATA_POLY_THIN_PREFILL, Basalt 81c623d4)
//  3) BF16 Tensor Core cuBLAS GEMM for large dense prefill projections (STRATA_POLY_DENSE_TC)
//
// Scratch buffers are allocated lazily with VRAM headroom checks and freed in end_read() so decode
// pays zero VRAM overhead.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// One weight matrix segment for DenseTc::thin_gemm() (up to 3 matrices sharing X in 1 launch).
struct ThinSeg {
    const uint16_t* w = nullptr;  ///< BF16 or FP16 weights [n_out, k] (16-byte aligned)
    float* y = nullptr;           ///< FP32 output [t, ldy]
    int n_out = 0;                ///< output rows (1 .. 256)
    int64_t ldy = 0;              ///< output row stride in floats (0 -> n_out)
    float scale = 1.0f;           ///< optional scalar multiplier applied in epilogue
};

class DenseTc {
public:
    /// `keep_scratch`: reserve() may allocate the prompt scratch once and keep it (Qwen4, STRATA_POLY_DENSE_TC_KEEP=1;
    /// see reserve()).  Otherwise it is allocated in each read and freed at its end, as before.
    explicit DenseTc(bool keep_scratch = false) noexcept;
    ~DenseTc();
    DenseTc(const DenseTc&) = delete;
    DenseTc& operator=(const DenseTc&) = delete;

    /// True when STRATA_POLY_DENSE_TC is enabled (default ON on SM80+, =0 rolls back).
    static bool enabled() noexcept;

    /// True when STRATA_POLY_THIN_PREFILL is enabled (opt-in default OFF; =1 enables 64x64 thin prefill kernel).
    static bool thin_enabled() noexcept;

    /// Test override for STRATA_POLY_THIN_PREFILL: -1 = read env, 0 = force OFF, 1 = force ON.
    static void thin_override(int mode) noexcept;

    /// Maximum output rows N routed through the 64x64 thin prefill kernel.
    static constexpr int kThinMaxN = 256;

    /// Minimum batch size `n` routed through DenseTc (STRATA_POLY_DENSE_TC_MIN_N, default 128).
    static int min_rows() noexcept;

    /// 64x64 Thin Prefill Kernel (Basalt 81c623d4): 3-stage cp.async.cg, ldmatrix.x4, m16n8k16, 32x32/warp.
    /// Computes Y_s = scale_s * (X * W_s^T) (+ beta * Y_s when beta == 1.0f) for 1..3 matrices sharing X.
    /// Returns false without launching if device is not CUDA SM80+ or operands do not fit.
    static bool thin_gemm(bool f16, const uint16_t* x, const ThinSeg* segs, int nseg,
                          int t, int k, float beta, void* stream);

    /// True when this device (SM80+ CUDA) and matrix geometry/type are eligible for DenseTc.
    bool supported(int ggml_type, int n_in, int n_out, int n) const noexcept;

    /// Computes y[n, n_out] = x[n, n_in] * W[n_out, n_in]^T (alpha = 1.0f; caller applies Dev::scale).
    /// Returns false without modifying `y` if unsupported or VRAM headroom is insufficient.
    bool mul(void* blas, int ggml_type, const void* w, int n_in, int n_out,
             const float* x, float* y, int n, void* stream);

    /// Computes BF16 router GEMM y_router = x * W_router^T while fusing the 1-row BF16 shared-expert
    /// gate dot product y_shgate[t] = dot(x[t], w_shgate_bf16) into the f32->bf16 activation conversion pass.
    /// Returns false without modifying outputs if unsupported or unaligned.
    bool mul_bf16_with_shgate(void* blas, const void* w_router, int n_in, int n_out,
                              const void* w_shgate_bf16, const float* x,
                              float* y_router, float* y_shgate, int n, void* stream);

    /// Computes y1 = s1 * (x * W1^T) and y2 = s2 * (x * W2^T), converting/quantizing `x` once.
    /// Returns false without modifying `y1`/`y2` if either matrix is ineligible or VRAM headroom is insufficient.
    bool mul_pair(void* blas,
                  int type1, const void* w1, float scale1, int n_out1,
                  int type2, const void* w2, float scale2, int n_out2,
                  int n_in, const float* x, float* y1, float* y2, int n, void* stream);

    /// Fused 1..3 q8_planes prefill GEMM sharing one quantized activation plane (e.g. Q/K/V or QKV_gate + beta_alpha).
    bool mul_q8_planes_multi(const void* const* ws, const float* scales, const int* n_outs, float* const* ys,
                             int n_seg, int n_in, const float* x, int n, void* stream);

    /// A dense matrix of the model (at upload): reserve() sizes the scratch from the ones DenseTc may take.
    void note(int ggml_type, int n_in, int n_out) noexcept;

    /// Allocates the scratch for prompt batches of up to `max_rows` rows of the noted matrices and keeps it: called
    /// at load, before the expert cache takes the card.  Allocated lazily in each read, the scratch must find VRAM
    /// past a headroom the expert cache does not leave, and a read that does not find it runs every dense matrix
    /// DenseTc would take on the slower kernels (Q8_0 planes on their decode kernel, ~9x slower at 1,024 rows).
    /// Nothing unless the constructor's keep_scratch; all or nothing.
    void reserve(int max_rows) noexcept;

    /// True when any prefill scratch buffer is allocated that release() would free (not reserve()'s).
    bool has_scratch() const noexcept {
        return !kept_ && (x_bf16_ != nullptr || w_bf16_ != nullptr || q8_act_ != nullptr || q8_wscale_ != nullptr);
    }

    /// Frees lazy prefill scratch buffers (called from Engine::end_read() so decode keeps 100% VRAM).
    void release() noexcept;

private:
    bool ensure_x(size_t bytes, void* stream) noexcept;
    bool ensure_w(size_t bytes, void* stream) noexcept;
    bool ensure_q8_act(size_t bytes, void* stream) noexcept;
    bool ensure_q8_wscale(size_t bytes, void* stream) noexcept;
    bool mul_prepared(void* blas, int ggml_type, const void* w, float scale,
                      int n_in, int n_out, float* y, int n, void* stream);

    bool sm80_ = false;
    bool keep_ = false;     // reserve() may keep the scratch (constructor)
    bool kept_ = false;     // it has: release() leaves it
    int note_bf16_in_ = 0;      // the widest matrix noted for the BF16 path (its activation rows)
    size_t note_bf16_w_ = 0;    // ... and the largest one's BF16 weights
    int note_q8_in_ = 0;        // the widest Q8_0 matrix noted (its activation rows)
    size_t note_q8_sc_ = 0;     // ... and its largest transposed scale plane
    size_t w_cap_bytes_ = size_t(16) << 20;
    uint16_t* x_bf16_ = nullptr;
    size_t x_bytes_ = 0;
    uint16_t* w_bf16_ = nullptr;
    size_t w_bytes_ = 0;
    void* q8_act_ = nullptr;
    size_t q8_act_bytes_ = 0;
    uint16_t* q8_wscale_ = nullptr;
    size_t q8_wscale_bytes_ = 0;
};

}  // namespace strata::poly
