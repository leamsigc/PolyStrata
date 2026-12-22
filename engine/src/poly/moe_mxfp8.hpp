// src/poly/moe_mxfp8.hpp - Opt-in Blackwell sm_120a MXFP8 routed experts (STRATA_POLY_MXFP8_EXPERTS=1, default 0).
//
// Format (kTypeMxfp8 = 1004, matching Basalt 47300561 / 29c0cf68):
//   block_mxfp8 = { uint8_t scales[4]; uint8_t qs[128]; }  (132 B per 128 weights, 4 UE8M0 scales + 128 E4M3 codes).
//   Strictly smaller than ggml Q8_0 (132 B vs 136 B per 128 weights -> 0 extra VRAM when replacing cached Q8_0 slots).
//
// Provides:
//  - Host and GPU Q8_0 -> MXFP8 converters.
//  - Blackwell sm_120a mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
//    grouped MoE prefill GEMM (128x128x128 2-stage cp.async, 70,656 B dynamic SMEM with pre-capture opt-in) and
//    decode tile kernel (m = 1..16, 22,656 B SMEM, zero register spill).
//  - Clean compile guard & runtime skip on < sm_120 (Ada sm_89 / Turing sm_75 / HIP / Metal / SYCL).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::moe_mxfp8 {

/// PolyStrata-internal GGUF type sentinel for MXFP8 block-scaled weights.
constexpr uint32_t kTypeMxfp8 = 1004u;

constexpr int kBlockElems = 128;      ///< elements per BlockMxfp8 (4 x 32-elem UE8M0 sub-blocks)
constexpr int kBlockBytes = 132;      ///< sizeof(BlockMxfp8): 4 UE8M0 + 128 E4M3
constexpr int kTailPad = 16;          ///< readable tail bytes for aligned 16-byte cp.async loads
constexpr int kPrefillTileM = 128;    ///< tokens per CTA in prefill grouped GEMM
constexpr int kMaxExperts = 1024;     ///< max experts in a single grouped launch

/// Row byte stride for MXFP8 weights (`cols` must be a multiple of 128).
inline size_t row_bytes(int64_t cols) noexcept {
    return static_cast<size_t>(cols / kBlockElems) * static_cast<size_t>(kBlockBytes);
}

/// Matrix byte size (exact payload, without trailing pad).
inline size_t matrix_bytes(int64_t rows, int64_t cols) noexcept {
    return static_cast<size_t>(rows) * row_bytes(cols);
}

/// Total allocated byte size for a standalone MXFP8 matrix buffer (includes 16-byte cp.async tail pad).
inline size_t alloc_matrix_bytes(int64_t rows, int64_t cols) noexcept {
    return matrix_bytes(rows, cols) + kTailPad;
}

/// Byte size of quantized MXFP8 activation buffer for `rows` tokens of `cols` elements (`cols % 128 == 0`).
inline size_t act_bytes(int64_t rows, int64_t cols) noexcept {
    const size_t code_off = ((static_cast<size_t>(rows) * static_cast<size_t>(cols)) + 15u) & ~size_t(15);
    return code_off + static_cast<size_t>(rows) * static_cast<size_t>(cols >> 5);
}

/// Upper bound on total CTA blocks along Y for `max_rows` distributed across `n_experts`.
inline int64_t max_prefill_blocks(int64_t max_rows, int n_experts) noexcept {
    return (max_rows + static_cast<int64_t>(n_experts) * (kPrefillTileM - 1)) / kPrefillTileM;
}

/// True when STRATA_POLY_MXFP8_EXPERTS=1 is set in the environment (or overridden via set_override).
bool enabled() noexcept;

/// Test override: -1 = read env, 0 = force OFF, 1 = force ON.
void set_override(int mode) noexcept;

/// True ONLY on CUDA Blackwell sm_120+ devices when compiled with sm_120a PTX support.
/// Always false on Ada sm_89, Turing sm_75, HIP, Metal, and SYCL.
bool device_supported() noexcept;

/// Pre-initializes dynamic SMEM attributes (> 32 KiB) on the active device BEFORE CUDA Graph capture.
void warm() noexcept;

/// Host converter: raw ggml Q8_0 [n_rows, n_cols] -> MXFP8 [n_rows, n_cols] (`n_cols % 128 == 0`).
void convert_q8_0_host(const void* src_q8_0, void* dst_mxfp8, int64_t n_rows, int64_t n_cols) noexcept;

/// GPU converter: raw ggml Q8_0 [n_rows, n_cols] -> MXFP8 [n_rows, n_cols] (`n_cols % 128 == 0`).
void convert_q8_0_gpu(const void* d_src_q8_0, void* d_dst_mxfp8, int64_t n_rows, int64_t n_cols, void* stream);

/// Quantizes FP32 activations [rows, cols] (`cols % 128 == 0`) to MXFP8 (E4M3 codes + UE8M0 per-32 scales).
void quantize_act_f32(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream);

/// Prefix-sums ceil((bounds[j+1] - bounds[j]) / 128) into `blk_off[0..n]` on GPU.
void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream);

/// Arguments for grouped MXFP8 prefill MoE GEMM (`m = 32..1024+` tokens across `n` experts).
struct PrefillArgs {
    const uint8_t* base = nullptr;              ///< contiguous experts base (when blobs == nullptr)
    const unsigned long long* blobs = nullptr;  ///< per-expert device pointers [n] (overrides base+j*stride)
    size_t stride = 0;                          ///< byte stride between experts (when blobs == nullptr)
    size_t w_off = 0;                           ///< byte offset inside each expert (0 for gate|up, down_off for down)
    int64_t w_rows = 0;                         ///< total weight rows (2*n_ff for swiglu=true, n_embd for down)
    int64_t w_cols = 0;                         ///< weight input width (multiple of 128)
    int n = 0;                                  ///< number of experts in group (<= kMaxExperts)
    const void* act = nullptr;                  ///< quantized MXFP8 activations
    int64_t act_rows = 0;                       ///< total rows in `act`
    const int32_t* bounds = nullptr;            ///< device [n + 1] start/end row per expert
    const int32_t* blk_off = nullptr;           ///< device [n + 1] output of plan_blocks()
    int64_t blocks = 0;                         ///< gridDim.y (>= blk_off[n], e.g. max_prefill_blocks)
    const int32_t* ids = nullptr;               ///< optional gather token index per sorted row (nullptr = identity)
    const int32_t* dst_ids = nullptr;           ///< optional scatter output row index (nullptr = identity)
    float* dst = nullptr;                       ///< FP32 output [*, ld_dst]
    int64_t ld_dst = 0;                         ///< output row stride in floats
    bool swiglu = false;                        ///< true: fused SwiGLU(gate, up) -> [*, w_rows/2]
    bool gelu = false;                          ///< true with swiglu: GEGLU tanh instead of SwiGLU
    float clamp_limit = 0.0f;                   ///< finite > 0: clamp SwiGLU gate/up to [-limit, +limit]
};

/// Launches Blackwell sm_120a MXFP8 grouped MoE prefill GEMM. Returns false if device unsupported.
bool run_prefill(const PrefillArgs& args, void* stream);

/// Arguments for Blackwell sm_120a MXFP8 decode tile (`m = 1..16` tokens per expert, indirect expert table).
/// Computes for each routed pair `p = 0 .. n_tok * n_used - 1` (token `t = p / n_used`, expert `e = ids[p]`):
///   - `swiglu == true`:  `dst[p, 0..n_ff-1] = SwiGLU(W_gate[e] * act[t], W_up[e] * act[t])`
///   - `swiglu == false`: `dst[p, 0..n_embd-1] = W_down[e] * act[p]`
/// Uses native `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` with 22 KiB SMEM (< 32 KiB)
/// and zero register spill. Safe for CUDA Graph capture.
struct DecodeArgs {
    const void* const* table = nullptr;  ///< device table of expert base pointers [n_expert] (nullptr slot -> zeros)
    const int32_t* ids = nullptr;        ///< device [n_tok * n_used] routed expert IDs
    size_t w_off = 0;                    ///< byte offset inside expert slot (0 for gate|up, down_off for down)
    size_t up_off = 0;                   ///< byte offset of up matrix inside expert slot (when swiglu=true)
    const void* act = nullptr;           ///< quantized MXFP8 activations ([n_tok, w_cols] if per_tok else [rr, w_cols])
    int64_t act_rows = 0;                ///< total rows in `act`
    float* dst = nullptr;                ///< FP32 output [n_tok * n_used, ld_dst]
    int64_t ld_dst = 0;                  ///< output row stride in floats
    int n_tok = 0;                       ///< number of tokens (1..16)
    int n_used = 0;                      ///< active experts per token (1..16)
    int w_rows = 0;                      ///< output rows per matrix (n_ff for swiglu=true, n_embd for down)
    int w_cols = 0;                      ///< input columns (multiple of 128)
    bool per_tok_act = true;             ///< true: pair p reads act[p / n_used]; false: pair p reads act[p]
    bool swiglu = false;                 ///< true: fused gate+up+SwiGLU; false: plain down GEMV/tile
    bool gelu = false;                   ///< true with swiglu: GEGLU tanh
    float clamp_limit = 0.0f;            ///< finite > 0: clamp SwiGLU gate/up to [-limit, +limit]
};

/// Launches Blackwell sm_120a MXFP8 decode tile kernel. Returns false if device unsupported.
bool run_decode(const DecodeArgs& args, void* stream);

}  // namespace strata::poly::moe_mxfp8
