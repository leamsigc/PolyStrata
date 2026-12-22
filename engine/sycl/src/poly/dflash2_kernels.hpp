// engine/sycl/src/poly/dflash2_kernels.hpp - the kernels of Qwen4's DFlash2 drafter (src/poly/dflash2_poly.cu) on
// SYCL, as dflash2.cpp (the drafter's host code over poly_compat) launches them.
//
// Each entry is one CUDA launch of dflash2_poly.cu's kernel of the same name: the grid and the work-group size are the
// CUDA launch's (gx, gy blocks of bx threads), the stream a strata::gpu stream (nullptr: the default one).  A CUDA block
// is a work-group and a warp a sub-group of 32, so the kernels add in the CUDA kernels' order.  The tensor-core
// kernels attn_part_tc, kv_ring_bf16, gemm_tc and gemm_batch_tc run on Xe's dpas (attn_part_xmx, kv_ring_bf16,
// gemm_xmx: their own work-groups and order of sums, bf16 and int8 operands as on CUDA); gemm_bf16_tc, the gfx11 WMMA
// attention and select_tree (STRATA_POLY_TREE: dflash2_poly.hpp keeps the tree mode off on SYCL) have no entry.  The
// CUDA kernels' griddepcontrol calls (poly_pdl_wait / poly_pdl_trigger, programmatic dependent launch on sm_90)
// change no value and have no counterpart.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::df2k {

// a fused product's matrices (1 to 3), as the CUDA kernels take them; d: the fp16 scales' bits (Q8_0, Q4_0)
struct Seg {
    const void* q;
    const uint16_t* d;
    float* y;
    int n_out;
    int row0;
};
struct Segs {
    Seg s[3];
    int n;
    int total_rows;
};

// load-time conversion
void bf16_to_f32(unsigned gx, unsigned bx, void* st, const uint16_t* src, float* dst, size_t n, float add);
void add_const_f32(unsigned gx, unsigned bx, void* st, float* dst, size_t n, float add);
void bf16_to_q8_tile(unsigned gx, unsigned bx, void* st, const uint16_t* src, int8_t* qs, uint16_t* dpl, int n_in,
                     int64_t n_blocks);
void bf16_to_q4_tile(unsigned gx, unsigned bx, void* st, const uint16_t* src, uint8_t* qs, uint16_t* dpl, int n_in,
                     int64_t n_blocks);
void bf16_to_q4_rows(unsigned gx, unsigned bx, void* st, const uint16_t* src, uint8_t* dst, int64_t n_blocks);
void gather_rows(unsigned gx, unsigned bx, void* st, const uint8_t* src, int64_t row_bytes, const int32_t* idx,
                 int64_t n_rows, uint8_t* dst);

// embeddings, metadata, taps
void embed_gather(unsigned gx, unsigned gy, unsigned bx, void* st, const uint8_t* tok_embd, uint32_t tok_type,
                  int64_t n_vocab, const int32_t* tokens, int n_embd, float* out);
void host_embed_fill(unsigned gx, unsigned bx, void* st, const float* anchor_emb, const float* mask_emb, float* out,
                     int n_embd, int rows);
void copy_i32(unsigned gx, unsigned bx, void* st, int32_t* dst, const int32_t* src, int n);
void iota_pos(unsigned gx, unsigned bx, void* st, int32_t* pos, int32_t pos0, int rows);
void tap_hc_mean(unsigned gx, unsigned gy, unsigned bx, void* st, const float* R, float* out, int64_t out_stride,
                 int n, int hc);
void tap_copy_rows(unsigned gx, unsigned gy, unsigned bx, void* st, const float* src, int64_t src_stride, float* out,
                   int64_t out_stride, int n);

// quantization, norms, convolutions, rotations
void quant_rows(unsigned gx, unsigned gy, unsigned bx, void* st, const float* x, int K, int8_t* xq, float* xd);
void rms_quant(unsigned gx, unsigned bx, void* st, const float* h, const float* gamma, float* xn, int N, float eps,
               int8_t* xq, float* xd);
void conv_quant(unsigned gx, unsigned gy, unsigned bx, void* st, const float* x, const float* dyn, int dyn_stride,
                const float* base, int H, int group, float* xc, int8_t* xq, float* xd);
void conv_rms_quant(unsigned gx, unsigned bx, void* st, const float* x, const float* dyn, int dyn_stride,
                    const float* base, float* h, const float* gamma, float* xn, int H, int group, float eps,
                    int8_t* xq, float* xd);
void swiglu_quant(unsigned gx, unsigned gy, unsigned bx, void* st, const float* gate, const float* up, int I,
                  float* out, int8_t* xq, float* xd);
void rope_inv(unsigned gx, unsigned bx, void* st, double theta, double* inv);
void rope_table_inv(unsigned gx, unsigned bx, void* st, const int32_t* pos, int rows, const double* inv_tab,
                    float* table);
void norm_rope_qk(unsigned gx, unsigned gy, unsigned bx, void* st, const float* q, const float* k, const float* gq,
                  const float* gk, const float* table, float* qo, float* ko, int q_heads, int k_heads, float eps);
void kv_ring(unsigned gx, unsigned gy, unsigned bx, void* st, const float* kin, const float* vin, const float* gk,
             const int32_t* pos, const float* table, float* kring, float* vring, int slots, int heads, float eps,
             int64_t* tag, const int32_t* epoch_ptr);

// attention
void attn_part_f32(unsigned gx, unsigned gy, unsigned bx, void* st, const float* q, const float* kring,
                   const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal,
                   float* part, const int64_t* tag, const int32_t* epoch_ptr);
// attn_part_tc's grid (gx tiles x gy chunks) on Xe's dpas; kring / vring bf16 (kv_bf16) or float.  pair: 1 both query
// tiles of a KV head a work-group (q_tiles 2), 0 a tile a work-group, -1 STRATA_SYCL_DF2_ATTN_PAIR (default 1): the same bits
void attn_part_xmx(bool kv_bf16, unsigned gx, unsigned gy, void* st, const float* q, const void* kring,
                   const void* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos, int ring_slots,
                   int window, int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal, float* part,
                   const int64_t* tag, const int32_t* epoch_ptr, int pair = -1);
void kv_ring_bf16(unsigned gx, unsigned gy, unsigned bx, void* st, const float* kin, const float* vin, const float* gk,
                  const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int heads,
                  float eps, int64_t* tag, const int32_t* epoch_ptr);
// the device has bf16 dpas of 8 x 16 x 16 (the XMX attention's)
bool xmx_bf16(void* st);
void attn_merge(unsigned gx, unsigned bx, void* st, const float* part, const int32_t* anchor_pos, int window,
                int n_heads, int n_kv, int q_tiles, int n_blk, float* ao_out, int8_t* xq, float* xd);

// products: gemm8_rows<W, R, U> / gemm4_rows<W, R, U> (W warps a work-group, R rows a warp, U the unroll) and
// gemm_bf16_f32<W, R>, for the (W, R, U) the host code launches
void gemm8_rows(int W, int R, int U, unsigned gx, void* st, const Segs& segs, const int8_t* xq, const float* xd,
                int n_in, int ncols);
void gemm4_rows(int W, int R, int U, unsigned gx, void* st, const Segs& segs, const int8_t* xq, const float* xd,
                int n_in, int ncols);
void gemm_bf16_f32(int W, int R, unsigned gx, void* st, const Segs& segs, const float* x, int n_in, int ncols);
// gemm_tc (batch false: gx groups of 16 rows, up to 8 columns) and gemm_batch_tc (batch true: gy groups of 64 columns)
// on Xe's int8 dpas, work-groups of 64; Q8_0 or Q4_0 (q4) tiles, every segment's rows a multiple of 16
void gemm_xmx(bool q4, bool batch, unsigned gx, unsigned gy, void* st, const Segs& segs, const int8_t* xq,
              const float* xd, int n_in, int ncols);
// the device has int8 dpas of 8 x 16 x 32 (gemm_xmx's)
bool xmx_s8(void* st);

// the 16 best of each row and the selector's walk
void topk_part(unsigned gx, unsigned gy, unsigned bx, void* st, const float* logits, int n, float* cval,
               int32_t* cidx);
// topk_merge: the 16 best of n_blocks partial lists of 16 a row (topk_part's kTopBlocks, or up to 256 elsewhere)
void topk_merge(unsigned gx, unsigned bx, void* st, const float* cval, const int32_t* cidx, const int32_t* idx_map,
                int n_blocks, float* val, int32_t* tok);
// select: draw_meta (nullable) holds the draw temperature's bits, the seed and the counter (DFlash2DrawContext); with
// a temperature above 0 each row's pick is drawn from its 16 candidates and out_q_ids / out_q_p (nullable) get them
void select(bool q4, unsigned gx, unsigned bx, void* st, const float* hp, const float* unary, const int32_t* tok,
            const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows, int64_t vocab_size, float out_mult,
            float softcap, const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, const int32_t* draw_meta,
            int32_t* out_q_ids, float* out_q_p);

}  // namespace strata::poly::df2k
