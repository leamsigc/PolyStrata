// src/poly/fattn.hpp - a prompt batch's attention with llama.cpp's flash-attention MMA kernel (fattn_mma.cuh, MIT;
// in a build without llama.cpp the same kernel cut down to these shapes, fattn_mma_d256.cuh) over a q8_0 or fp16
// cache: heads of 256 values, 8 or 16 heads a group (Qwen3.6 / Ornith 122B), on Ampere or later NVIDIA cards.
// The keys go in blocks: under q8_0 each block's K and V are dequantized to fp16 in the scratch, the kernel attends
// to them with the causal mask computed from the positions, and the blocks' results are merged by their softmax max
// and sum.  An fp16 cache is read where it lies, but for the last block (the batch's own rows), which is copied.
// On wherever it fits unless STRATA_FATTN=0 (Qwen35::attn).  fdec_q8() and fdec_f16() are the decode side (a few
// tokens), a kernel of this project's own: on from 4,096 positions unless STRATA_FDEC=0, from the first with =1.
//
// Every call enqueues on the given CUDA stream.  Pointers are device pointers.
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// This build has the kernel for heads of `dim` values, n_head / kv_heads heads a group, on the current card, and a
/// scratch of scratch_floats floats holds a block for batches of up to `rows` tokens: fattn_q8() and fattn_f16()
/// then take every such batch.
bool fattn_fits(int dim, int n_head, int kv_heads, int rows, size_t scratch_floats);

/// Causal attention of the n tokens from position pos to the cache rows 0 to pos + n - 1, as attend_batch()
/// (no window, no ring): q and out n_head * dim floats a token.  scratch (scratch_floats floats) holds a block's
/// results and its K and V; false, with nothing enqueued, when it cannot hold a block of n + 32 rows.
bool fattn_q8(const float* q, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n, float* out, int dim, int n_head, int kv_heads,
              float scale, float* scratch, size_t scratch_floats, void* stream);

/// fattn_q8() over an fp16 cache (keys and vals, kv_heads * dim halves a row).
bool fattn_f16(const float* q, const uint16_t* keys, const uint16_t* vals, int64_t pos, int n, float* out, int dim,
               int n_head, int kv_heads, float scale, float* scratch, size_t scratch_floats, void* stream);

/// fattn_q8() over a native unrotated NVFP4-G16 cache (k_nvfp4 and v_nvfp4, kv_heads * (dim/2 + dim/16) bytes a row).
/// Every finite E2M1 * UE4M3 product is mathematically exact in IEEE FP16, so each block dequantizes straight into
/// exact FP16 scratch rows and runs the SM80+ FP16 Tensor Core flash-attention kernel.
#if defined(STRATA_GPU_METAL)
inline bool fattn_nvfp4(const float*, const uint8_t*, const uint8_t*, int64_t, int, float*, int, int, int, float,
                        float*, size_t, void*) {
    return false;
}
#else
bool fattn_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4, int64_t pos, int n, float* out,
                 int dim, int n_head, int kv_heads, float scale, float* scratch, size_t scratch_floats, void* stream);
#endif

/// This build has the decode kernel for this shape on the current card (Ampere or later), and a scratch of
/// scratch_floats floats holds its splits for `rows` cache rows: fdec_q8() and fdec_f16() then take every call up to
/// that many.
bool fdec_fits(int dim, int n_head, int kv_heads, int rows, size_t scratch_floats);

/// attend() for n tokens (fewer than kStageRows) with no window, ring or `whole`, over a q8_0 cache: token t
/// attends the rows 0 to pos + t, with the position from `at` on the card when it is given, and the launch sized
/// for `room` rows then (a recorded launch).  The keys go in splits of 1,024 rows on the tensor cores, read once
/// for up to 4 tokens (group 8) or 2 (group 16), and the splits are merged; a token gets the same bits alone or
/// with others. scratch holds the splits' results; false, with nothing enqueued, where fdec_fits() is false.
/// With `whole` the call's tokens see each other: each attends up to the call's last row (as attend()'s whole), and
/// with ml_out (n_head floats a token pair) each token's (max, sum) of its softmax is written there for merging.
bool fdec_q8(const float* q, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n, const long long* at, int room, float* out,
             int dim, int n_head, int kv_heads, float scale, float* scratch, size_t scratch_floats, void* stream,
             bool whole = false, float* ml_out = nullptr, const uint16_t* tree_mask = nullptr);

/// fdec_q8() over an fp16 cache (keys and vals, kv_heads * dim halves a row), read where it lies.
bool fdec_f16(const float* q, const uint16_t* keys, const uint16_t* vals, int64_t pos, int n, const long long* at,
              int room, float* out, int dim, int n_head, int kv_heads, float scale, float* scratch,
              size_t scratch_floats, void* stream, bool whole = false, float* ml_out = nullptr,
              const uint16_t* tree_mask = nullptr);

/// Parameters for ring-buffered / sliding-window HD=256 GQA decode attention with on-device `pos_dev`
/// start-chunk derivation (Basalt 230c9405). Used by captured DMTP / DFlash2 draft graphs.
struct FdecRingParams {
    const int32_t* pos_dev = nullptr;   ///< device anchor pos0 (captured graphs); nullptr => host pos0
    int64_t pos0 = 0;                   ///< host anchor pos0 when pos_dev == nullptr
    int64_t window = 0;                 ///< > 0: sliding window length; <= 0: full history [min_pos, hi)
    int64_t min_pos = 0;                ///< lower bound on visible positions
    int64_t cap = 0;                    ///< ring capacity in cells (position p stored at slot p % cap)
    int max_chunks = 0;                 ///< chunk budget (0 => derive from window/cap)
    bool causal = false;                ///< false: bidirectional block; true: causal row t sees <= pos0 + t
    bool block = true;                  ///< when !causal && window > 0: all rows share anchor's lo = max(min_pos, pos0 - window + 1)
};

/// Opt-in XOR-swizzled HD=256 NTL=2 decode kernel switch (`STRATA_POLY_FDEC_XOR=1`, default ON on SM80+).
#if defined(STRATA_GPU_METAL)
inline bool fdec_xor_enabled() { return false; }
inline void fdec_xor_override(int) {}
inline void fdec_xor_warmup(int = -1) {}
inline size_t fdec_xor_ring_scratch_floats(int, int, int = 64) { return 0; }
inline bool fdec_xor_ring_f16(const float*, const uint16_t*, const uint16_t*, const FdecRingParams&, int, int, int,
                              int, float, float*, size_t, float*, const float*, void*) {
    return false;
}
inline bool fdec_xor_ring_q8(const float*, Kvq8, Kvq8, const FdecRingParams&, int, int, int, int, float, float*,
                             size_t, float*, const float*, void*) {
    return false;
}
inline bool fdec_nvfp4(const float*, const uint8_t*, const uint8_t*, int64_t, int, const long long*, int, float*, int,
                       int, int, float, float*, size_t, void*, bool = false, float* = nullptr,
                       const uint16_t* = nullptr) {
    return false;
}
#else
bool fdec_xor_enabled();
void fdec_xor_override(int mode);   // -1 = read env, 0 = force off, 1 = force on (tests)

/// Pre-capture dynamic SMEM opt-in warmup for all HD=256 NTL=2 XOR-swizzled decode kernels (Basalt #2019).
/// Must be called outside cudaStreamBeginCapture so 49,664 B dynamic SMEM never silently falls back to NTL=1.
void fdec_xor_warmup(int dev = -1);

/// Scratch floats required by fdec_xor_ring_f16 / fdec_xor_ring_q8 for `n_head` query heads and `n` rows.
size_t fdec_xor_ring_scratch_floats(int n_head, int n, int max_splits = 64);

/// XOR-swizzled HD=256 NTL=2 GQA decode over a ring-buffered FP16 KV cache with on-device `pos_dev`
/// sliding-window start-chunk derivation (`row_base_from`, Basalt 230c9405) and optional fused output gating
/// (`gate_q` interleaved `[n, n_head, 2, 256]`, reading gate at head offset `+256`).
bool fdec_xor_ring_f16(const float* q, const uint16_t* k_ring, const uint16_t* v_ring, const FdecRingParams& p, int n,
                       int dim, int n_head, int kv_heads, float scale, float* scratch, size_t scratch_floats,
                       float* out, const float* gate_q, void* stream);

/// Same as fdec_xor_ring_f16 over a ring-buffered PolyStrata Kvq8 cache (8 FP16 scales per 256-dim head).
bool fdec_xor_ring_q8(const float* q, Kvq8 k_ring, Kvq8 v_ring, const FdecRingParams& p, int n, int dim, int n_head,
                      int kv_heads, float scale, float* scratch, size_t scratch_floats, float* out,
                      const float* gate_q, void* stream);

/// Opt-in XOR-swizzled Tensor Core decode over native unrotated NVFP4-G16 caches (`STRATA_POLY_FDEC_XOR=1`).
bool fdec_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4, int64_t pos, int n,
                const long long* at, int room, float* out, int dim, int n_head, int kv_heads, float scale,
                float* scratch, size_t scratch_floats, void* stream, bool whole = false, float* ml_out = nullptr,
                const uint16_t* tree_mask = nullptr);
#endif

}  // namespace strata::poly
