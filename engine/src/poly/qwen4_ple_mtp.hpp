// src/poly/qwen4_ple_mtp.hpp - Metal zero-copy GPU PLE, GPU token_embd gather, GPU-chained MTP pick,
// and DFlash2 fused-accept launchers for Qwen4 / Engine.
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

#if defined(STRATA_GPU_METAL)

/// Maximum single MTLBuffer length reported by the active Metal device (0 on failure).
size_t metal_max_buffer_length() noexcept;

/// True when `ggml_type` is supported by q4_ple_gather_dequant and q4_embed_gather on Metal.
bool q4_metal_gather_type_supported(uint32_t ggml_type) noexcept;

/// GPU PLE hash + gather + dequantize:
///   ple_table_dev : zero-copy GPU pointer to per_layer_token_embd.weight
///   ple_type      : GGUF tensor type of ple_table_dev
///   row_bytes     : bytes per row in ple_table_dev
///   table_rows    : total rows in ple_table_dev
///   d_ctx         : [rows, ngram] int32 context token IDs (already image/eos-cut on host)
///   d_mult        : [ngram] uint64 multipliers
///   d_offsets     : [n_heads] uint64 head row offsets
///   d_vocab_sizes : [n_heads] uint64 head modulus sizes
///   out           : [rows, n_heads * head_dim] fp32 output (ple_emb_)
void q4_ple_gather_dequant(const void* ple_table_dev, uint32_t ple_type, size_t row_bytes, uint64_t table_rows,
                           const int32_t* d_ctx, const uint64_t* d_mult, const uint64_t* d_offsets,
                           const uint64_t* d_vocab_sizes, float* out,
                           int ngram, int per_gram, int n_heads, int head_dim, int rows, void* stream);

/// GPU token_embd gather + dequantize + optional scale + optional multi-stream broadcast:
///   tok_embd_dev : zero-copy GPU pointer to token_embd.weight
///   tok_type     : GGUF tensor type of tok_embd_dev
///   row_bytes    : bytes per row in tok_embd_dev
///   n_vocab      : vocabulary rows in tok_embd_dev
///   d_tokens     : [rows] int32 token IDs on device
///   out          : [rows, streams, n_embd] fp32 output
///   scale        : embedding scale (1.0f for Qwen4)
void q4_embed_gather(const void* tok_embd_dev, uint32_t tok_type, size_t row_bytes, uint64_t n_vocab,
                     const int32_t* d_tokens, float* out, int n_embd, int streams, int rows, float scale,
                     void* stream);

/// GPU-chained MTP pick (exact poly_likeliest parity: lowest-index tie-break, v > m - 20 softmax window):
///   logits       : [nv] fp32 draft logits
///   nv           : number of rows in logits
///   vocab_dev    : optional [nv] int32 curated draft vocab remap table (nullptr = identity)
///   tok_next_out : device int32* where picked token ID is written (e.g. d_mtp_tok_ + j + 1)
///   block_out    : device Likeliest* where {token, prob} is written (e.g. d_mtp_block_ + j)
void q4_mtp_pick(const float* logits, int nv, const int32_t* vocab_dev, int32_t* tok_next_out,
                 Likeliest* block_out, void* stream);

/// GPU greedy window acceptance + DFlash2 meta staging (STRATA_METAL_DF2_FUSE_NEXT=1):
///   d_picks      : [t] Likeliest picks from target window()
///   d_win_tok    : [t] int32 window tokens w[0..t-1]
///   d_meta_out   : [32] int32 DFlash2 d_meta buffer populated directly on GPU
///   d_acc_out    : optional [2] int32 {right, anchor} for diagnostics/testing (may be nullptr)
void q4_df2_eval_accept(const Likeliest* d_picks, const int32_t* d_win_tok, int32_t* d_meta_out,
                        int32_t* d_acc_out, int t, int64_t pos0, int32_t epoch, int32_t mask_tok,
                        void* stream);

#endif  // STRATA_GPU_METAL

}  // namespace strata::poly
