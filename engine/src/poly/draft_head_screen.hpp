// src/poly/draft_head_screen.hpp - Universal Multi-Column m16n8k32 INT8 TC 2-Bit Shortlist + Exact Rescoring Draft Head.
//
// Packs ANY native target LM head (Q8_0, Q6_K, Q5_K, Q4_K, BF16, F16, F32) into 2-bit bit-plane codes + per-32 FP16
// scales (~151.6 MiB total for 248,320 x 2048: 121.3 MiB codes + 30.3 MiB scales).
// Scores up to 32 columns (4 groups x 8) in ONE pass over the 2-bit table using `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`
// on sm_80-sm_120 (with bit-exact DP4A fallback on sm_75 and AMD HIP), then rescores top kTopCand=128 candidates/col
// within kTopWide=12.0f EXACTLY against the native target `output.weight` buffer (zero quality loss, full 248K vocab).
//
// Exposes both multi-column top-K (`draft_head_screen_topk`, for DFlash2 & DMTP) and single-column argmax+prob
// (`draft_head_screen_top1`, ready for MTP & DMTP).
// Strictly opt-in via STRATA_POLY_DRAFT_SCREEN=1 (rollback STRATA_POLY_DRAFT_SCREEN=0 is 100% byte-identical).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::poly {

/// Maximum columns scored in one pass of `draft_head_screen_topk` (4 groups x 8 cols).
constexpr int kScreenTopCols = 32;
/// Candidates kept per 32-row tile per column during multi-column 2-bit screening.
constexpr int kScreenTopPer = 8;
/// Maximum candidates rescored exactly per column.
constexpr int kScreenTopCand = 128;
/// Logit window below column approximate max that triggers exact rescoring.
constexpr float kScreenTopWide = 12.0f;

/// Candidates kept per 32-row tile during single-column top-1 screening.
constexpr int kScreenTop1Per = 4;
/// Maximum candidates rescored exactly in single-column top-1 screening.
constexpr int kScreenTop1Cand = 64;
/// Logit window below approximate max in single-column top-1 screening.
constexpr float kScreenTop1Delta = 5.0f;

/// Returns true when `gguf_type` is supported for 2-bit packing & exact rescoring:
/// F32 (0), F16 (1), Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), BF16 (30).
inline bool draft_head_screen_type_supported(uint32_t gguf_type) noexcept {
    switch (gguf_type) {
    case 0u:   // F32
    case 1u:   // F16
    case 8u:   // Q8_0
    case 12u:  // Q4_K
    case 13u:  // Q5_K
    case 14u:  // Q6_K
    case 30u:  // BF16
        return true;
    default:
        return false;
    }
}

/// Supported hidden widths (`n_in` must be a multiple of 256, NB = n_in / 32 <= 96).
inline bool draft_head_screen_width_supported(int n_in) noexcept {
    return n_in == 512 || n_in == 1024 || n_in == 2048 || n_in == 3072;
}

/// Combined support check for type and width.
inline bool draft_head_screen_supported(uint32_t gguf_type, int n_in) noexcept {
    return draft_head_screen_type_supported(gguf_type) && draft_head_screen_width_supported(n_in);
}

/// Runtime env gate: STRATA_POLY_DRAFT_SCREEN=1 enables the 2-bit shortlist draft head (default OFF = 0 rollback).
inline bool draft_head_screen_enabled() noexcept {
    const char* e = std::getenv("STRATA_POLY_DRAFT_SCREEN");
    return e && e[0] == '1';
}

/// Device bytes required for the packed 2-bit codes + per-32 FP16 scales table.
inline size_t draft_head_screen_bytes(int n_in, int64_t n_rows) noexcept {
    if (n_in <= 0 || n_rows <= 0) return 0;
    const int64_t tiles = (n_rows + 31) / 32;
    const int nw4 = n_in / 64;
    return (size_t) tiles * (size_t) nw4 * 32u * (16u + 4u);
}

/// Scratch bytes required for `draft_head_screen_topk` with up to `max_cols` columns.
inline size_t draft_head_screen_topk_scratch_bytes(int64_t n_rows, int max_cols) noexcept {
    if (n_rows <= 0 || max_cols <= 0) return 0;
    const int64_t tiles = (n_rows + 31) / 32;
    return (size_t) tiles * (size_t) kScreenTopPer * (size_t) max_cols * 8u;  // sizeof(float2) == 8
}

/// Scratch bytes required for `draft_head_screen_top1`.
inline size_t draft_head_screen_top1_scratch_bytes(int64_t n_rows) noexcept {
    if (n_rows <= 0) return 0;
    const int64_t tiles = (n_rows + 31) / 32;
    return (size_t) tiles * (size_t) (kScreenTop1Per + 1) * 8u;  // cand + part float2
}

#if !defined(STRATA_GPU_METAL)

/// Packs `out_rows` rows from native device head `head_src` (`src_type`, `[src_rows, n_in]`) into the 2-bit screen
/// table `screen_dst` (sized by `draft_head_screen_bytes(n_in, out_rows)`).
/// When `vocab_dev != nullptr`, row `r` packs `head_src[vocab_dev[r]]`; otherwise row `r` packs `head_src[r]`.
void draft_head_screen_pack(const void* head_src, uint32_t src_type, int n_in, int64_t src_rows,
                            const int32_t* vocab_dev, int64_t out_rows, void* screen_dst, void* stream);

/// Multi-column 2-bit shortlist + exact rescoring top-K (for DFlash2 / DMTP).
///   - `screen`: packed 2-bit table from `draft_head_screen_pack` (`n_rows` rows of width `n_in`).
///   - `head_src` / `src_type`: original native target LM head (`output_.p`), untouched.
///   - `x_q8_1`: Q8_1 quantized inputs `[ncols][n_in/32]` (from `native_quantize_q8_1`) for 2-bit screening.
///   - `x_f32`: FP32 inputs `[ncols][n_in]` for exact FP32 rescoring against `head_src`.
///   - `ncols`: number of columns (`>= 1`; chunks in passes of up to 32 columns).
///   - `k`: number of top exact candidates per column (`1 <= k <= kScreenTopCand`).
///   - `head_scale`: optional scalar logit multiplier (normally 1.0f).
///   - `vocab_dev`: optional `[n_rows]` token ID map (nullptr for identity `0..n_rows-1`).
///   - `scratch`: device scratch sized by `draft_head_screen_topk_scratch_bytes(n_rows, ncols)`.
///   - `out_val`: device `[ncols][k]` exact top-K logits (descending).
///   - `out_tok`: device `[ncols][k]` remapped token IDs (`-1` if padded).
void draft_head_screen_topk(const void* screen, const void* head_src, uint32_t src_type, const void* x_q8_1,
                            const float* x_f32, int n_in, int64_t n_rows, int ncols, int k, float head_scale,
                            const int32_t* vocab_dev, void* scratch, float* out_val, int32_t* out_tok, void* stream);

/// Single-column 2-bit shortlist + exact rescoring top-1 + softmax probability (ready for MTP & DMTP).
/// Writes exact argmax token ID (remapped via `vocab_dev` if non-null) to `*out_id`, optional exact logit to
/// `*out_logit`, and optional softmax probability over all `n_rows` rows to `*out_prob`.
void draft_head_screen_top1(const void* screen, const void* head_src, uint32_t src_type, const void* x_q8_1,
                            const float* x_f32, int n_in, int64_t n_rows, float head_scale, const int32_t* vocab_dev,
                            void* scratch, int32_t* out_id, float* out_logit, float* out_prob, void* stream);

/// Samples one token from exact top-K (`1 <= k <= 16`) logits + token IDs using Philox4x32 (`"MTPQ"` tag).
/// When `draw_temp > 0.0f`, computes softmax(val / draw_temp), samples one token into `*out_id` / `*out_prob`,
/// and writes the exact 16-entry proposal distribution to `out_q_ids[0..15]` and `out_q_p[0..15]` (padded with -1 / 0).
/// When `draw_temp <= 0.0f`, writes greedy argmax into `*out_id` and its top-K softmax probability into `*out_prob`.
/// Output pointers may be mapped pinned host memory.
void draft_head_screen_sample_topk16(const float* top_val, const int32_t* top_tok, int k, float draw_temp,
                                     uint64_t seed, uint64_t counter, int32_t* out_id, float* out_prob,
                                     int32_t* out_q_ids, float* out_q_p, void* stream);

#else

inline void draft_head_screen_pack(const void*, uint32_t, int, int64_t, const int32_t*, int64_t, void*, void*) {}
inline void draft_head_screen_topk(const void*, const void*, uint32_t, const void*, const float*, int, int64_t, int,
                                   int, float, const int32_t*, void*, float*, int32_t*, void*) {}
inline void draft_head_screen_top1(const void*, const void*, uint32_t, const void*, const float*, int, int64_t, float,
                                   const int32_t*, void*, int32_t*, float*, float*, void*) {}

#endif  // !STRATA_GPU_METAL

}  // namespace strata::poly
