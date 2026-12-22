// src/poly/prefill_q8_gemm.hpp - W8A8 Q8_0 INT8 Tensor Core dense prefill GEMM (mma.sync.m16n8k32.s8)
// and zero-extra-VRAM Q8_0 <-> q8_planes repacking helpers for PolyStrata.
//
// Supports:
//  - sm_80/86/89/90/120: 128x128 (16-warp, adjacent weight regs, 70 KiB SMEM) and 64x64 (4-warp, 2 CTA/SM,
//    35 KiB SMEM) using cp.async.ca + ldmatrix.x4 + mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.
//  - Optional guarded sm_90/120 TMA path for pre-unpacked q8_planes when built for SM90+ with CUDA 12+.
//  - Both direct on-the-fly raw Q8_0 consumption (0 extra persistent VRAM, 0 weight scratch) and pre-unpacked
//    q8_planes + transposed FP16 scale planes (#2015 in-place repacker API for W2-A wiring).
//  - Up to 3 fused output segments sharing one quantized activation plane (e.g. Q/K/V or Gate/Up).
//  - Clean rollback via STRATA_POLY_Q8_TC=0; compiles cleanly on sm_75, HIP, Metal, and SYCL.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::prefill_q8 {

constexpr int kMaxSegments = 3;
constexpr int kMaxDecodeMats = 5;

/// PolyStrata-internal GGUF type sentinel for GPU-only in-place repacked q8_planes tensors (#2015).
/// Layout: contiguous int8 codes [n_out][n_in], followed by row-major fp16 scales [n_out][n_in / 32]
/// (identical byte count to raw ggml Q8_0: 0 extra persistent VRAM).
constexpr uint32_t kTypeQ8Planes = 1002u;

/// Row stride (in elements) of coalesced activation scales [cols / 32][act_scale_ld(rows)].
inline int64_t act_scale_ld(int64_t rows) noexcept { return (rows + 127) & ~int64_t(127); }

/// Row stride (in elements) of coalesced weight scales [cols / 32][scale_plane_ld(rows)].
inline int64_t scale_plane_ld(int64_t rows) noexcept { return (rows + 127) & ~int64_t(127); }

/// Bytes of `rows` quantized activation rows of `cols` values (cols a multiple of 32):
/// int8 codes [rows][cols] (16-byte padded), followed by coalesced fp32 block scales [cols / 32][act_scale_ld(rows)].
size_t act_bytes(int64_t rows, int64_t cols) noexcept;

/// Pointer to the fp32 block scales [cols / 32][act_scale_ld(rows)] inside `act`.
float* act_scales(void* act, int64_t rows, int64_t cols) noexcept;

/// Exact byte size of a [rows x cols] Q8_0 matrix in q8_planes layout (identical to raw Q8_0: 0 extra persistent VRAM):
/// int8 codes [rows][cols], followed by row-major fp16 scales [rows][cols / 32].
inline size_t q8_planes_bytes(int64_t rows, int64_t cols) noexcept {
    return static_cast<size_t>(rows) * static_cast<size_t>(cols >> 5) * 34u;
}

/// Bytes of transposed fp16 weight block scales [cols / 32][scale_plane_ld(rows)].
size_t scale_plane_bytes(int64_t rows, int64_t cols) noexcept;

/// True when STRATA_POLY_Q8_TC is enabled (default ON on SM80+, =0 rolls back; or overridden via q8_tc_override).
bool q8_tc_enabled() noexcept;

/// Test override for STRATA_POLY_Q8_TC: -1 = read env, 0 = force OFF, 1 = force ON.
void q8_tc_override(int mode) noexcept;

/// True when STRATA_POLY_Q8_PLANES in-place repacking (#2015) is enabled (opt-in =1 on SM80+ when Q8_TC is enabled;
/// default 0 keeps raw Q8_0 path byte-identical).
bool q8_planes_enabled() noexcept;

/// Test override for STRATA_POLY_Q8_PLANES: -1 = read env, 0 = force OFF, 1 = force ON.
void q8_planes_override(int mode) noexcept;

/// Pointer to the row-major FP16 scales plane inside a packed q8_planes buffer [rows x cols].
inline const uint16_t* q8_planes_scales(const void* planes, int64_t rows, int64_t cols) noexcept {
    return reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(planes) +
                                             static_cast<size_t>(rows) * static_cast<size_t>(cols));
}

/// One matrix entry for fused multi-matrix q8_planes decode MMVQ (`mmvq_multi`, up to kMaxDecodeMats).
struct DecodeMat {
    const void* planes = nullptr;   ///< q8_planes buffer: int8 codes [n_out][n_in] + fp16 scales [n_out][n_in/32]
    float* y = nullptr;             ///< FP32 output [ncols][n_out]
    int n_out = 0;
    float scale = 1.0f;             ///< optional scalar output multiplier
};

/// Pre-warms dynamic shared memory attributes for q8_planes decode kernels on an idle device (CUDA Graph capture safe).
void warm_mmvq() noexcept;

/// Multi-matrix fused q8_planes decode MMVQ (1..kMaxDecodeMats independent matrices sharing `x_q8_1`).
/// `n_in` must be a multiple of 256; `ncols >= 1` (1..3 via warp DP4A, 4..16 via SM80+ INT8 TC, >16 chunked).
void mmvq_multi(const DecodeMat* mats, int n_mats, const void* x_q8_1, int n_in, int ncols, void* stream);

/// Convenience wrapper for a single q8_planes matrix decode MMVQ.
void mmvq(const void* planes, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
          void* stream, float scale = 1.0f);

/// Fused Gate+Up q8_planes INT8 Tensor Core GEMM + SwiGLU + clamp + Q8_1 quantization.
/// Eliminates g_/u_ HBM round-trips and the separate SwiGLU+Q8_1 kernel launch on shared-expert projections.
/// Returns true when dispatched; returns false on unsupported devices/shapes so caller falls back cleanly.
bool mmvq_swiglu_q8_1(const void* gate_planes, float gate_scale,
                      const void* up_planes, float up_scale,
                      const void* x_q8_1, void* out_q8_1,
                      int n_in, int n_out, int ncols, float clamp_limit, void* stream);

/// True when the active GPU is CUDA SM80+ and can run prefill_q8 INT8 Tensor Core GEMM.
bool q8_tc_device_supported() noexcept;

enum class TileHint { Auto = 0, Tile64 = 1, Tile128 = 2 };

/// Optional test override to force 64x64 or 128x128 tile selection (Auto = heuristic).
void set_tile_hint(TileHint hint) noexcept;
TileHint tile_hint() noexcept;

/// Output epilogue mode.
enum class Epilogue { Store = 0, Add = 1, StoreBF16 = 2 };

/// Quantizes FP32 activation rows (`ld` floats apart, `cols` a multiple of 32) into per-32 INT8 planes +
/// zero-padded coalesced FP32 scales [cols / 32][act_scale_ld(rows)].
void quantize_f32(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream);

/// Quantizes FP16 (`bf16 == false`) or BF16 (`bf16 == true`) activation rows into per-32 INT8 planes.
void quantize_h16(const uint16_t* x, bool bf16, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream);

/// Unpacks raw Q8_0 blocks [row0 .. row0 + rows) into contiguous int8 codes [rows][cols] and
/// transposed zero-padded FP16 scales [cols / 32][scale_plane_ld(rows)].
void from_q8_0(const void* blocks, int64_t row0, int64_t rows, int64_t cols,
               int8_t* codes, uint16_t* scales_t, void* stream);

/// Transposes row-major q8_planes FP16 scales [rows][cols / 32] into coalesced [cols / 32][scale_plane_ld(rows)]
/// with zero-padded tail rows.
void transpose_scales(const uint16_t* row_major, int64_t rows, int64_t cols, uint16_t* col_major, void* stream);

/// Out-of-place repack from raw ggml Q8_0 blocks [rows][cols/32] into q8_planes layout:
/// [int8 codes [rows][cols] | uint16 row-major scales [rows][cols/32]] (same byte size as Q8_0).
void repack_q8_0_to_planes(const void* blocks, int64_t rows, int64_t cols, void* planes, void* stream);

/// Zero-extra-persistent-VRAM in-place Q8_0 -> q8_planes repacker (#2015) using a caller-owned reusable scratch buffer.
/// Returns false if `temp_buf == nullptr` or `temp_bytes < q8_planes_bytes(rows, cols)`.
bool repack_q8_0_to_planes_inplace(void* buf, int64_t rows, int64_t cols,
                                   void* temp_buf, size_t temp_bytes, void* stream);

/// Inverse repack from q8_planes layout back to raw ggml Q8_0 blocks (for roundtrip verification).
void unpack_planes_to_q8_0(const void* planes, int64_t rows, int64_t cols, void* blocks, void* stream);

/// Pre-unpacked weight segment: int8 codes `w` [rows][w_cols] and coalesced transposed FP16 scales `w_scales_t`
/// [w_cols / 32][scale_plane_ld(rows)].
struct Segment {
    const int8_t* w = nullptr;
    int64_t rows = 0;
    const uint16_t* w_scales_t = nullptr;
    float* dst = nullptr;
    int64_t ld_dst = 0;
    float out_scale = 1.0f;
};

/// Direct raw Q8_0 weight segment (34-byte ggml block_q8_0 rows, 0 extra VRAM / 0 weight scratch).
struct Q80Segment {
    const void* blocks = nullptr;
    int64_t rows = 0;
    float* dst = nullptr;
    int64_t ld_dst = 0;
    float out_scale = 1.0f;
};

/// Runs 1..3 pre-unpacked q8_planes weight segments against one quantized activation plane in a single launch.
/// `w_cols` must be a multiple of 32; `rows` (ntok) >= 1; each segment's `rows >= 1`, `ld_dst >= rows`.
bool gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows,
                    Epilogue epi, void* stream);

/// Convenience wrapper for a single pre-unpacked q8_planes matrix.
bool gemm(const int8_t* w, const uint16_t* w_scales_t, int64_t w_rows, int64_t w_cols,
          const void* act, int64_t rows, float* dst, int64_t ld_dst,
          Epilogue epi, void* stream, float out_scale = 1.0f);

/// Runs 1..3 raw Q8_0 weight segments directly on INT8 Tensor Cores (unpacking Q8_0 blocks on the fly into SMEM
/// INT8 planes with 0 weight scratch and 0 DRAM repack overhead).
bool gemm_q8_0_segmented(const Q80Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows,
                         Epilogue epi, void* stream);

/// Convenience wrapper for a single raw Q8_0 matrix.
bool gemm_q8_0(const void* blocks, int64_t w_rows, int64_t w_cols, const void* act, int64_t rows,
               float* dst, int64_t ld_dst, Epilogue epi, void* stream, float out_scale = 1.0f);

}  // namespace strata::poly::prefill_q8

namespace strata::poly {

// Test & configuration helpers for QSA Prompt Block-Union Attention (implemented in qwen4_qsa_tc.cu).
bool q4_qsa_union_enabled() noexcept;
void q4_qsa_union_override(int mode) noexcept;
int q4_qsa_union_cap() noexcept;
void q4_qsa_union_set_cap(int cap) noexcept;

}  // namespace strata::poly
