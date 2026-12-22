// src/poly/qwen4_kernels.hpp - CUDA/HIP kernels for Qwen4 (general.architecture == "qwen4exp").
//
// Pure CUDA/HIP C++ (no CUDA-only inline PTX) so CUDA and wave32 HIP build the same sources.
// Every decode kernel reads positions from `at` on the device when given so layers stay CUDA Graph capturable.
#pragma once

#include "poly_tree.hpp"
#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

// ---- 1. Fused Gated Residual (Hyper-Connection, arbitrary n_embd, hc, hc_lr) ----

/// Per-stream RMSNorm over [rows, hc, n_embd] with weights w_norm [hc * n_embd].
/// When xq != nullptr (requires n_embd % 32 == 0), also quantizes xn to Q8_1 blocks in the same launch.
/// When i8m_xq != nullptr (and xq == nullptr, n_embd == 2048), also writes i8m_quantize4-format activations into i8m_xq.
void q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq,
                      int n_embd, int hc, int rows, float eps, void* stream
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
                      , void* i8m_xq = nullptr, void* xn_f16 = nullptr
#endif
);

#if defined(STRATA_GPU_SYCL) || defined(STRATA_GPU_METAL)
/// The byte offset of the halves Mmq::quantize() writes in its buffer for rows x cols.
size_t mmq_halves_at(int64_t rows, int64_t cols);
/// q4_gr_norm_quant() without Q8_1, xn also written as Mmq::quantize(xn, ...) of rows x (hc * n_embd) writes it into mq
/// (the same halves), for the prompt's product of xn.  With inv: xn's floats are not written, each row's 1 / rms goes to
/// inv[row * hc + stream] for q4_gr_gate_mean_r().
void q4_gr_norm_half(const float* r, const float* w_norm, float* xn, void* mq, int n_embd, int hc, int rows, float eps,
                     void* stream, float* inv = nullptr);
/// q4_gr_write_norm_quant() the same way.
void q4_gr_write_norm_half(float* r, const float* block_out, const float* prev_inject, const float* w_norm, float* xn,
                           void* mq, int n_embd, int hc, int rows, float eps, void* stream, float* inv = nullptr);
/// q4_gr_gate_mean_quant() with xn made again from r, the norm's inv and w_norm (r * inv * w_norm, gr_norm's products):
/// the same values as from the xn q4_gr_norm_half() would have written.  4 streams.
void q4_gr_gate_mean_r(const float* r, const float* inv, const float* w_norm, const float* gate, float* mixed,
                       void* mixed_xq, int n_embd, int hc, int rows, void* stream);
#endif

/// Residual scatter write in place on r [rows, hc * n_embd]:
///   r[t, c, d] += block_out[t, d] * (2.0f * sigmoid(inject[t, c] / hc)).
void q4_gr_write(float* r, const float* block_out, const float* inject,
                 int n_embd, int hc, int rows, void* stream);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
/// Doorbell immediate + deferred merge for Qwen4 Hyper-Connections: adds immediate misses into fo_ (same layer)
/// and scatters deferred previous-layer misses directly into r_ using prev_inj (that layer's saved hc_ffn weights),
/// bypassing current-layer shared gating (sg_) and current-layer gr_inj_ffn_.
void bell_add_q4_defer(const ExpertBell* bell, uint32_t* seq, const float* hy_imm, float* fo,
                       const float* hy_def0, const float* hy_def1, float* r, const float* prev_inj,
                       int n_embd, int hc, int rows, void* stream);
#endif

/// Fused residual write of the previous sub-layer + per-stream RMSNorm of the next sub-layer + optional Q8_1 or i8m quant.
/// Updates r in place, writes xn [rows, hc * n_embd], and (when xq != nullptr) Q8_1 blocks of xn into xq.
void q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject,
                            const float* w_norm, float* xn, void* xq,
                            int n_embd, int hc, int rows, float eps, void* stream
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
                            , void* i8m_xq = nullptr, void* xn_f16 = nullptr
#endif
);

/// Splits merged down+inject projection output [rows, hc_lr + hc] into:
///   lo[t, k]     = silu(in[t, k] / hc),   k in [0, hc_lr)
///   inject[t, c] = in[t, hc_lr + c],      c in [0, hc)
/// When lo_xq != nullptr (requires hc_lr % 32 == 0), also quantizes lo to Q8_1 blocks in the same launch.
/// lo_bf16 (optional): lo again in BF16, round to nearest even, for q4_gr_up_mean_tc.
void q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject,
                            int hc_lr, int hc, int rows, void* stream, uint16_t* lo_bf16 = nullptr);

/// In-place silu(lo / hc) over [rows, hc_lr], with optional fused Q8_1 quantization into lo_xq.
void q4_gr_silu_quant(float* lo, void* lo_xq, int hc_lr, int hc, int rows, void* stream, uint16_t* lo_bf16 = nullptr);

/// Gated stream mean over [rows, hc, n_embd]:
///   mixed[t, d] = (1 / hc) * sum_c xn[t, c, d] * sigmoid(gate[t, c, d]).
/// When mixed_xq != nullptr (requires n_embd % 32 == 0), also quantizes mixed to Q8_1 blocks in the same launch.
void q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq,
                           int n_embd, int hc, int rows, void* stream);
/// q4_gr_[write_]norm_quant (block_out set: the write first) that also writes each row's inverse RMS to rs[rows * hc]
/// for q4_gr_up_mean_tc; xn may be nullptr (not written).  xq optional; the same bits.
void q4_gr_norm_rs_quant(float* r, const float* block_out, const float* prev_inject, const float* w_norm,
                         float* rs, float* xn, void* xq, int n_embd, int hc, int rows, float eps, void* stream);
/// The up projection (whole, BF16: wup [hc * n_embd][k]) and the gated stream mean (q4_gr_gate_mean_quant, with xn
/// recomputed from r, rs and w_norm) in one kernel for a prompt batch (sm_80+ CUDA, hc 4): the gate is never written.
/// lo: silu's rows in BF16 (the lo_bf16 of the silu calls above).  False, nothing launched, where it does not apply.
bool q4_gr_up_mean_tc(const uint16_t* lo, const uint16_t* wup, const float* r, const float* rs, const float* w_norm,
                      float* mixed, void* mixed_xq, int n, int n_embd, int hc, int k, void* stream);

// ---- 2. PLE N-gram Engram (blk.1) ----

/// Fused PLE gating and pre-conv normalization over [rows, hc, n_embd]:
///   1) grouped RMSNorm on ple_k (w_norm_key) and hidden r (w_norm_query)
///   2) per-stream dot s = dot(k, q) / sqrt(n_embd), gate = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))
///   3) gated[t, c, d] = ple_v[t, d] * gate[t, c]
///   4) conv_in = grouped RMSNorm(gated, w_norm_conv)
void q4_ple_gate_norm(const float* ple_k, const float* ple_v, const float* hidden,
                      const float* w_norm_key, const float* w_norm_query, const float* w_norm_conv,
                      float* gated, float* conv_in, int n_embd, int hc, int rows, float eps, void* stream);

/// Dilated causal depthwise conv1d (kernel=conv_k, dilation=dil, hist=(conv_k-1)*dil) + SiLU + residual add:
///   hidden += gated + silu(conv1d(conv_in, hist, w_conv)),
/// and advances hist [D, hist_len] (oldest-first per channel). Supports window snapshots via snap / stride / snaps.
void q4_ple_conv_res(const float* conv_in, const float* gated, const float* w_conv,
                     float* hist, float* hidden, int channels, int conv_k, int dil, int rows,
                     void* stream, void* snap = nullptr, size_t stride = 0, unsigned snaps = 0,
                     int snap_fmt = 0, uint32_t* snap_ovf = nullptr);

/// Commit row mapping for read-only verify (linear 0..n_keep-1 when path==nullptr, or tree path idx[0..n_keep-1]).
using Q4CommitPath = PolyCommitPath;

/// Per-layer read-only GDN verify descriptor (zero writes to live past/state during verify).
struct Q4GdnRoLayer {
    float* past;      ///< [conv_dim * 3] live conv state
    float* state;     ///< [v_heads * s_dim * s_dim] live GDN state
    float* raw_qkv;   ///< [max_rows, conv_dim] pre-conv raw inputs stashed during RO verify
    float* qkv;       ///< [max_rows, conv_dim] post-conv/L2 QKV stashed during RO verify
    float* alpha;     ///< [max_rows, v_heads] decay stashed during RO verify
    float* beta;      ///< [max_rows, v_heads] share stashed during RO verify
};

/// Read-only PLE dilated causal conv1d + SiLU + residual add: never mutates `hist`; stashes `conv_in` into `ro_in`.
void q4_ple_conv_res_ro(const float* conv_in, const float* gated, const float* w_conv,
                        const float* hist, float* ro_in, float* hidden,
                        int channels, int conv_k, int dil, int rows, void* stream);

/// Commits `n_keep` accepted PLE rows (linear 0..n_keep-1 or `path->idx[0..n_keep-1]`) into `hist`.
void q4_ple_hist_commit(const float* ro_in, float* hist, int channels, int conv_k, int dil,
                        int n_keep, const Q4CommitPath* path, void* stream);

#if !defined(STRATA_GPU_SYCL)
/// Per-layer KV pointers for single-launch tree KV compaction in keep().
struct Q4KvCompactLayer {
    void* k_primary;  ///< keys (FP16) / k_codes (Q8_0/Q4_0) / k_nvfp4 (NVFP4)
    void* v_primary;  ///< vals (FP16) / v_codes (Q8_0/Q4_0) / v_nvfp4 (NVFP4)
    void* k_aux;      ///< k_scales (Q8_0/Q4_0)
    void* v_aux;      ///< v_scales (Q8_0/Q4_0)
    void* k_q4;       ///< k_q4 (Q4_0 only)
    void* v_q4;       ///< v_q4 (Q4_0 only)
};

/// Tree-aware read-only PLE dilated causal conv1d + SiLU + residual add (reads ancestor topology from `d_tree`).
void q4_ple_conv_res_ro_tree(const float* conv_in, const float* gated, const float* w_conv,
                             const float* hist, float* ro_in, float* hidden,
                             const PolyTreeSpec* d_tree, int channels, int conv_k, int dil, int rows, void* stream);

/// Builds dense ancestor sel_ids / sel_count for B<=8 tree verify (short/medium context pos + rows <= sel_cap).
void q4_tree_build_dense_sel(const PolyTreeSpec* d_tree, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                             int64_t pos, int rows, void* stream, const long long* at = nullptr);

/// Single-launch KV compaction across all attention layers for accepted tree branch `path.idx[0..n_keep-1]`.
/// kv_mode: 0=FP16, 1=Q8_0, 2=NVFP4, 3=Q4_0.
void q4_kv_compact_all_layers(const Q4KvCompactLayer* d_layers, int n_layers, int kv_mode,
                              int n_kv, int head_dim, size_t q8_rs, int64_t pos0, int n_keep,
                              Q4CommitPath path, void* stream);

/// In-place forward row compaction: dst[step] = src[path.idx[step]] for step = 1..n_keep-1 (safe since idx[step] >= step).
void q4_compact_rows_f32(float* buf, size_t row_floats, int n_keep, Q4CommitPath path, void* stream);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
/// Pre-capture dynamic SMEM opt-in for QSA v3 verify_attn kernels on Blackwell sm_120+.
void q4_qsa_v3_warmup(int dev);
#endif
#endif

/// Multi-sequence variant of q4_ple_conv_res for Engine::step().
void q4_ple_conv_res_seqs(const float* conv_in, const float* gated, const float* w_conv,
                          const SeqStates& seqs, float* hidden, int channels, int conv_k, int dil, void* stream);

// ---- 3. QSA Indexer & Sparse GQA Attention ----

/// Stores raw indexer keys [rows, idx_dim] into the 32-row ring idx_raw_ring [32, idx_dim], and for every position
/// completing a block of idx_block tokens computes:
///   pooled[b] = IMRoPE(RMSNorm(mean(raw[4b..4b+3]), w_k_norm, eps), first_member_pos).
/// When `at` is non-null, reads {pos, turn} from device `at` (CUDA Graph capturable).
/// When `block_axes` is non-null (image prompts), uses block_axes[t*3 + axis] for token t completing a block.
void q4_idx_store_pool(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, float* idx_pool,
                       int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                       int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                       const long long* at = nullptr, const int32_t* block_axes = nullptr);

/// Multi-sequence variant of q4_idx_store_pool for Engine::step() (up to 32 rows across sequences).
struct Q4IdxSeqs {
    static constexpr int kMax = 32;
    float* raw_ring[kMax] = {};
    float* pool[kMax] = {};
};
void q4_idx_store_pool_seqs(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqs& seqs,
                            const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                            int sections, int rows, float eps, void* stream);

/// Computes Metal `score_` workspace size in floats for Qwen4.
/// Metal dense attention uses online softmax (attend_split_floats() == 0) and never reads `score_`, so only
/// QSA/NVFP4 split-K partial buffers (<= 16 rows) and QSA score buffers require space: temporary `scratch_batch_`
/// (`is_batch_scratch == true`, freed at `end_read()`) sizes up to 512 rows capped at 64 MiB (floor 64 rows to
/// preserve 64-row MPP prefill tiles and avoid micro-chunk dispatch overhead), while permanently resident
/// `scratch_few_` (`is_batch_scratch == false`) sizes for decode/RO-burst windows (max(16, window) * max_blocks).
inline size_t q4_metal_score_floats(int max_context, int n_head, int head_dim, int window,
                                    int qsa_sel_cap, int min_idx_block, bool basinkv_on, bool nvfp4_kv,
                                    bool is_batch_scratch) {
    if (basinkv_on || max_context <= 0 || n_head <= 0 || head_dim <= 0) return 0;
    const size_t qsa_chunks = qsa_sel_cap > 0 ? size_t((qsa_sel_cap + 63) / 64) : 0;
    const size_t qsa_part_sf = qsa_chunks > 0 ? size_t(16) * size_t(n_head) * qsa_chunks * size_t(head_dim + 2) : 0;
    const size_t nvfp4_part_sf = nvfp4_kv ? size_t(16) * size_t(n_head) * size_t(32) * size_t(head_dim + 2) : 0;
    const int qsa_blk = min_idx_block > 0 ? min_idx_block : 4;
    const size_t max_blocks = size_t((int64_t(max_context) + int64_t(qsa_blk) - 1) / int64_t(qsa_blk));
    int min_rows = 16;
    if (is_batch_scratch) {
        constexpr size_t kBatchCapFloats = size_t(16) << 20;  // 64 MiB temporary prefill score cap
        const size_t fit = max_blocks > 0 ? (kBatchCapFloats / max_blocks) : size_t(512);
        const int fit_rows = fit < size_t(512) ? int(fit) : 512;
        min_rows = fit_rows > 64 ? fit_rows : 64;
    }
    const int score_rows = window > min_rows ? window : min_rows;
    const size_t qsa_score_min = qsa_sel_cap > 0 ? size_t(score_rows) * max_blocks : 0;
    const size_t best_part = qsa_part_sf > nvfp4_part_sf ? qsa_part_sf : nvfp4_part_sf;
    return qsa_score_min > best_part ? qsa_score_min : best_part;
}

/// Scores complete pooled blocks b in [0, max_blocks) for `rows` queries idx_q [rows, idx_heads, idx_dim]:
///   score[t, b] = (b < (p+1)/idx_block) ? (1/sqrt(idx_dim)) * sum_h relu(dot(idx_q[t, h], idx_pool[b])) : -inf.
void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                  int max_blocks, int idx_heads, int idx_dim, int idx_block,
                  int64_t pos, int rows, void* stream, const long long* at = nullptr);

/// Exact radix top-k selection of top_blocks complete blocks (ascending block index tie-breaking, emitted in
/// ascending order) + incomplete tail positions (p+1)%idx_block -> sel_ids [rows, sel_cap] and sel_count [rows].
/// When (p+1)/idx_block <= top_blocks, emits 0..p directly.
void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                 int top_blocks, int idx_block, int64_t pos, int rows, void* stream,
                 const long long* at = nullptr);

/// Sparse GQA attention over sel_ids [rows, sel_cap] (sel_count [rows] valid cells per token).
/// Supports FP16 caches (keys/vals) or Q8_0 caches (kq8/vq8 with codes != nullptr; also used by Q4_0 via Q8 unpack).
/// Uses split-K chunked decode + merge when rows <= 16 and part_buf fits, else single-pass batched online softmax.
/// `ring` > 0 indexes cache rows modulo `ring` (for resident ring caches when all selected cells lie in VRAM).
void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream);
/// A K/V cache's rows as up to four planes: K codes or values, K scales, V codes or values, V scales.  Plane i of row r
/// is rb[i] bytes at p[i] + r * rb[i]; a plane of 0 bytes is not there (FP16 and NVFP4 keep K and V in planes 0 and 2).
struct KvRows {
    const uint8_t* p[4] = {};
};
/// The bytes of each plane of a row of the rows gathered into (and of the VRAM ring), and q4: > 0 where pinned RAM
/// holds Q4_0 rows of q4 bytes (K in plane 0, V in plane 2) for a Q8_0 ring; a cell read from there is written as the
/// Q8_0 codes and scales dequant_q4_to_q8() makes of it.
struct KvRowSize {
    int rb[4] = {};
    int q4 = 0;
};
/// The cells sel_ids [rows, sel_cap] select (sel_count [rows] each) copied into row `cell` of `dst` (its pointers are
/// written to): from `dev`, a ring of `ring` rows, for cells >= ring_lo, else from `host` (device pointers to pinned
/// RAM).  A cell copies once per `epoch` (stamp [cells] holds the last epoch each cell was copied in).
void q4_qsa_gather(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, uint32_t* stamp,
                   uint32_t epoch, long long ring_lo, int ring, KvRows dev, KvRows host, KvRows dst, KvRowSize sz,
                   void* stream);
/// A layer's cache of the cells older than the ring that a token's attend read from pinned RAM: `rows` rows in `buf`
/// (rows as the gather's `dst`), cell_slot [cells] (the slot a cell was given) and slot_cell [rows] (the cell a slot
/// holds, -1 none) agree for a cell it holds.  clock and added are one counter each on the card.  rows 0: none.
struct QsaMissCache {
    KvRows buf;
    int32_t* cell_slot = nullptr;
    int32_t* slot_cell = nullptr;
    uint32_t* clock = nullptr;
    uint32_t* added = nullptr;
    int rows = 0;
};
/// As q4_qsa_gather(), into row t * sel_cap + j of `dst` for each selected cell, no stamps: `slots` [rows, sel_cap]
/// gets those rows, the ids an attend over `dst` reads (rows * sel_cap rows of dst).  With `mc`, a cell older than the
/// ring comes from that cache where it holds it, and the cells read from RAM are added to it (once a call: `stamp`
/// and `epoch`, as q4_qsa_gather()'s).
void q4_qsa_gather_slots(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, long long ring_lo,
                         int ring, KvRows dev, KvRows host, KvRows dst, int32_t* slots, KvRowSize sz, void* stream,
                         const QsaMissCache* mc = nullptr, uint32_t* stamp = nullptr, uint32_t epoch = 0);
/// For tests: false makes q4_qsa_attend() take the general batch kernel for eight query heads a KV head too, the
/// code the eight-head instance stands in for, so the two can be compared bit for bit (default true).
void q4_qsa_attend_g8(bool on);
void q4_qsa_score_tiled(bool on);   // the tiled prompt kernel (default) or the warp-per-block one, for tests

// ---- 4. MTP (blk.40) Input Fusion ----

/// Builds eh_proj input [rows * hc, 2 * n_embd] from token embeddings e [rows, n_embd] and trunk residual
/// h [rows, hc * n_embd]: row (t * hc + c) = [rms_norm(e[t], w_enorm) | rms_norm(h[t, c], w_hnorm[c])].
void q4_mtp_eh_concat(const float* e, const float* h, const float* w_enorm, const float* w_hnorm,
                      float* eh_in, int n_embd, int hc, int rows, float eps, void* stream);

/// Splits a row-major [rows, na + nb] matrix into contiguous [rows, na] (out_a) and [rows, nb] (out_b).
void q4_split_2d(const float* in, float* out_a, float* out_b, int na, int nb, int rows, void* stream);

// ---- 5. Fused GDN Decode (conv4+SiLU+L2+gates, register state update, strided sigmoid output+Q8_1) ----

/// Fused Qwen4 GDN decode path for merged qkv_gate [rows, conv_dim + d_inner] and beta_alpha [rows, 2 * v_heads]:
/// replaces 2x q4_split_2d + conv4_silu + gdn_norm + gdn_gates + gdn_state + gdn_out + Q8_1 quant (8 launches -> 3).
/// When out_xq != nullptr (requires d_inner % 32 == 0), writes Q8_1 blocks of `out` into out_xq for B.wo.
void q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                         float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                         const float* dt, const float* a, float* state, const float* o_norm,
                         float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                         float eps, void* stream, void* snap_past = nullptr, void* snap_state = nullptr,
                         size_t stride = 0, unsigned snaps = 0,
                         int snap_fmt = 0, uint32_t* snap_ovf = nullptr);

/// Read-only fused GDN verify: 0-ULP identical math to q4_gdn_decode_fused, but never mutates `past` or `state`
/// and writes zero snapshots; stashes raw_qkv, qkv, alpha, beta into per-layer RO buffers for single-launch commit.
void q4_gdn_decode_fused_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                            const float* past, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                            const float* dt, const float* a, const float* state, const float* o_norm,
                            float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                            float eps, void* stream);

/// Single-launch commit of all GDN layers' `past` and `state` after `n_keep` accepted rows
/// (linear 0..n_keep-1 when `path == nullptr`, or `path->idx[0..n_keep-1]` when `path != nullptr`).
void q4_gdn_commit_all_layers(const Q4GdnRoLayer* d_layers, int n_layers,
                              int s_dim, int v_heads, int k_heads, int n_keep,
                              const Q4CommitPath* path, void* stream);

#if !defined(STRATA_GPU_SYCL)
/// Tree-aware read-only fused GDN verify (B<=8 pre-order DFS tree in `d_tree`, 6 KiB static SMEM branch checkpoints).
void q4_gdn_decode_fused_ro_tree(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const float* past, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                                 const float* dt, const float* a, const float* state, const float* o_norm,
                                 float* out, void* out_xq, const PolyTreeSpec* d_tree,
                                 int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream);
#endif

#if !defined(STRATA_GPU_METAL)
/// Multi-sequence variant of q4_gdn_decode_fused for Engine::step() (replaces 2x q4_split_2d + conv4_silu_seqs +
/// gdn_step_seqs_sigmoid + B.wo Q8_1 quant: 8 launches -> 3 launches across all sequences in one pass).
void q4_gdn_decode_fused_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const SeqStates& seqs_conv, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                              const float* dt, const float* a, const SeqStates& seqs_gdn, const float* o_norm,
                              float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                              float eps, void* stream);
#endif

#if defined(STRATA_GPU_METAL)
/// Fused shared-expert scalar gate + in-place scale: for each row t in [0, rows), computes
/// s = sigmoid(dot(w_gate, xn[t])) and scales fo[t, :] *= s in one launch.
void q4_shexp_gate_mul(const float* w_gate, const float* xn, float* fo, int n_embd, int rows, void* stream);

/// Fused GR up-projection + sigmoid gate + hc-stream mean + optional Q8_1 quantization on Metal:
/// replaces lin(w_up, gr_lo, gr_gate, rows, q_up) + q4_gr_gate_mean_quant(gr_xn, gr_gate, out, out_xq, ...).
/// Supported for hc == 4, hc_lr == 256, rows in 1..8, n_embd % 32 == 0, w_type in {Q6_K (14), Q8_0 (8), Q4_K (12)}.
/// Returns true if launched, false to fall back to separate lin + q4_gr_gate_mean_quant.
bool q4_gr_up_gate_mean_quant(const void* w_up, int w_type, const void* lo_q8, const float* gr_xn,
                              float* out, void* out_xq, int n_embd, int hc, int hc_lr, int rows, void* stream);
#else
// ---- 6. CUDA/HIP Fused MoE & GR Acceleration Kernels ----

/// Fused SwiGLU clamp + Q8_1 quantization directly into q8 (separate gate [rows, n] and up [rows, n]; n % 32 == 0).
/// Bitwise identical to swiglu_clamp(gate, up, h, rows * n, limit) followed by native_quantize_q8_1(h, q8, rows * n, 1).
void q4_swiglu_clamp_q8_1(const float* gate, const float* up, void* q8, int n, int rows, float limit, void* stream);
#endif

/// Fused GR down(+inject) GEMV + split + SiLU(/hc) + optional Q8_1 quantization of lo (rows in 1..8).
/// CUDA/HIP supports Q8_0 (8), Q6_K (14, hc_dim % 256 == 0), and BF16 (30, hc_dim % 8 == 0).
/// Metal supports Q8_0 (8), Q4_K (12, hc_dim % 256 == 0), and Q6_K (14, hc_dim % 256 == 0), lock- and fence-free.
/// On CUDA/HIP, when lo_xq != nullptr, q8_cnt must point to >= (hc_lr / 32) zero-initialized uint32 counters.
/// On Metal, q8_cnt is unused (lo_xq is quantized via a follow-up fence-free launch when non-null).
/// Returns false (nothing launched) if the weight type or geometry is outside the fused fast path.
bool q4_gr_down_silu_quant(int w_type, const void* w, const void* xn_xq, const float* xn_f32,
                           float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                           int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream);

/// Fused GR up GEMV + sigmoid gate + stream mean + optional Q8_1 quantization of mixed (rows in 1..8).
/// Eliminates the [rows, hc * n_embd] gr_gate_ DRAM round-trip and separate gate_mean launch.
/// CUDA/HIP supports Q6_K (14, hc_lr % 256 == 0), Q8_0 (8, hc_lr % 32 == 0), and BF16 (30, hc_lr % 8 == 0);
/// when mixed_xq != nullptr on CUDA/HIP, q8_cnt must point to >= (n_embd / 32) zero-initialized uint32 counters.
/// Metal supports hc == 4, hc_lr == 256, n_embd % 32 == 0, w_type in {Q6_K (14), Q8_0 (8), Q4_K (12)},
/// preferring direct FP32 lo_f32 when non-null (eliminating lo Q8_1 quantization) and falling back to lo_xq;
/// q8_cnt is unused on Metal.
/// Returns false (nothing launched) if the weight type or geometry is outside the fused fast path.
bool q4_gr_up_gate_mean_quant(int w_type, const void* w_up, const void* lo_xq, const float* lo_f32,
                              const float* xn, float* mixed, void* mixed_xq, unsigned* q8_cnt,
                              int n_embd, int hc, int hc_lr, int rows, void* stream);

/// Fused attention output gate (att * sigmoid(qg + head_dim)) + Q8_1 quantization directly into q8 for B.wo.
/// Bitwise identical to mul_sigmoid(att, qg + head_dim, head_dim, rows * n_head, 2 * head_dim, false) followed by
/// native_quantize_q8_1(att, q8, n_head * head_dim, rows).
void q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8, int head_dim, int n_head, int rows, void* stream);

/// Optional fused MoE combine inputs absorbed into `q4_gr_fused_read` (Metal, rows == 1, apply == true):
/// computes `fo[i] = sh_fo[i] * sigmoid(sg[0]) + sum_{k=0..n_used-1} moe_w[k] * moe_d[k, i]` on the fly
/// inside `q4_gr_fused_down`, materializing `fo` into `block_out` for `q4_gr_fused_up` behind the existing barrier.
struct Q4GrMoeCombine {
    const float* sh_fo = nullptr;
    const float* sg = nullptr;
    const float* moe_d = nullptr;
    const float* moe_w = nullptr;
    int n_used = 0;
};

#if defined(STRATA_GPU_METAL)
/// Multi-sequence fused Qwen4 GDN decode path for Engine::step() (1..16 sequences, s_dim == 128):
/// replaces 2x q4_split_2d + per-sequence conv4_silu/gdn_step_sigmoid + separate Q8_1 quantization (3 launches total).
/// When out_xq != nullptr (requires v_heads * s_dim % 32 == 0), writes Q8_1 blocks of `out` into out_xq for B.wo.
void q4_gdn_decode_fused_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const SeqStates& conv, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                              const float* dt, const float* a_vec, const SeqStates& delta, const float* o_norm,
                              float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int total_rows,
                              float eps, void* stream, size_t stride = 0);

/// Fused shared-expert scalar gate + in-place scale: for each row t in [0, rows), computes
/// s = sigmoid(dot(w_gate, xn[t])) and scales fo[t, :] *= s in one launch.
void q4_shexp_gate_mul(const float* w_gate, const float* xn, float* fo, int n_embd, int rows, void* stream);

/// Legacy Metal overload taking quantized Q8_1 lo directly (forwards to the unified overload above).
bool q4_gr_up_gate_mean_quant(const void* w_up, int w_type, const void* lo_q8, const float* gr_xn,
                              float* out, void* out_xq, int n_embd, int hc, int hc_lr, int rows, void* stream);

/// Returns true iff STRATA_METAL_GR_FUSED=1 is set in the environment (cached once).
bool q4_metal_gr_fused_enabled() noexcept;

/// Returns true iff STRATA_METAL_PARALLEL_WAVES=1 is set (default 0, opt-in).
bool q4_metal_parallel_waves_enabled() noexcept;

/// Returns true iff STRATA_METAL_FUSED_EPILOGUE=1 is set (default 0, opt-in).
bool q4_metal_fused_epilogue_enabled() noexcept;

/// Metal decode optimization toggles (0 = off, 1 = force on, unset = autotune && m5_decode, i.e. auto-ON on apple10):
/// - STRATA_METAL_GR_V2: single-pass FP32 GR norm_stage_f + pipelined down_direct + 4-stream-parallel up_v2 (rows == 1).
/// - STRATA_METAL_QSA_TOPK_SMALL: register-cached parallel QSA top-K for score_stride <= 4096.
/// - STRATA_METAL_QSA_MERGE_GATE_Q8: fuse QSA split-attend merge + sigmoid gate + Q8_1 quantization.
bool q4_metal_gr_v2_enabled() noexcept;
bool q4_metal_qsa_topk_small_enabled() noexcept;
bool q4_metal_qsa_merge_gate_q8_enabled() noexcept;

/// Test overrides (-1 = env default, 0 = force off, 1 = force on).
void set_gr_v2_for_test(int mode) noexcept;
void set_qsa_topk_small_for_test(int mode) noexcept;
void set_qsa_merge_gate_q8_for_test(int mode) noexcept;

/// Workspace sizes (in floats) required for `part_buf` and `ssg_buf` in `q4_gr_fused_read`
/// for up to `max_rows` (<= 8; chunks of up to 4 reuse the same scratch).
struct Q4GrFusedScratch {
    size_t part_floats = 0;
    size_t ssg_floats = 0;
};
Q4GrFusedScratch q4_gr_fused_scratch_size(int n_embd, int hc, int hc_lr, int max_rows = 8) noexcept;

/// Opt-in fully fused 2-kernel Metal Gated Residual read (and optional preceding residual write):
/// eliminates standalone q4_gr_norm_quant / q4_gr_write_norm_quant launches and gr_xn_ / q8_ round-trips.
/// Supports rows in 1..8 (chunked in groups of up to 4), hc == 4, hc_lr == 256, n_embd > 0 && (n_embd % 32) == 0
/// (and (n_embd % 256) == 0 when w_down_type or separate w_inj_type is Q4_K or Q6_K),
/// and weight GGML types Q4_K (12), Q8_0 (8), Q6_K (14), BF16 (30), F16 (1).
/// Returns true if launched, false if the caller should fall back to the stock GR path.
bool q4_gr_fused_read(int w_down_type, const void* w_down,
                      int w_inj_type, const void* w_inj,
                      bool has_inject,
                      int w_up_type, const void* w_up,
                      float* r_io,
                      const float* block_out,
                      const float* prev_inject,
                      const float* w_norm,
                      float* out_mixed,
                      void* out_xq,
                      float* out_inj,
                      float* part_buf,
                      float* ssg_buf,
                      int n_embd, int hc, int hc_lr, int rows, float eps,
                      void* stream,
                      const Q4GrMoeCombine* moe_combine = nullptr);

/// Apple10 Metal 4 fused GR up-projection + sigmoid + hc-stream mean (prefill, rows >= 32, hc == 4, hc_lr == 256,
/// n_embd % 64 == 0): eliminates the [rows, 4 * n_embd] FP32 gr_gate_ DRAM round-trip.
/// Supports all quantized w_up formats (via layer_dq_cache FP16 dequant), F16 (type 1), and BF16 (type 30).
/// Returns true if launched, false to fall back to separate lin(w.up) + q4_gr_gate_mean_r.
bool q4_gr_up_mean_mpp_try(int w_type, const void* w_up, const float* gr_lo,
                           const float* r, const float* gr_inv, const float* w_norm,
                           float* out_mixed, int n_embd, int hc, int hc_lr, int rows, void* stream);

/// Fused Router logits [rows, n_expert] (F32 or BF16 weights) + Shared-Expert scalar gate [rows] (F32 weights)
/// in a single Metal dispatch (eliminating standalone q4_shexp_gate_mul).
void q4_router_plus_shgate(const void* w_gate, bool gate_is_bf16, const float* w_sh_gate,
                           const float* xn, float* rl_out, float* sg_out,
                           int n_embd, int n_expert, int rows, void* stream);

/// Fused QSA split-attend + merge + sigmoid gate + Q8_1 quantization (optional FP32 `out` when non-null).
/// Returns true if launched via either the Union-MPP split path or standard split path; false to fall back unfused.
bool q4_qsa_attend_gated_try(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                             const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                             float* out, const float* qg, void* q8, float* part_buf, size_t part_floats,
                             int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream);

/// Fused Metal 4 MPP conv4+SiLU + Q/K L2-norm + FP16 pack + chunked WY GDN prefill scan (dim == 128, rows >= 64).
/// Eliminates standalone conv4_silu_strided (and the FP32 qkv_ DRAM round-trip) when Metal 4 GDN MPP is active.
/// Returns true if launched, false to fall back to separate conv4_silu_strided + gdn_step_sigmoid_strided.
bool gdn_conv4_step_sigmoid_strided_try(
    const float* proj, int x_stride, float* conv_state, const float* conv_w,
    float* alpha, float* beta, int ab_stride, const float* dt, const float* a,
    float* state, const float* z, int z_stride, const float* norm,
    float* out, void* out_h, int dim, int heads, int keys, int rows, float eps, void* stream);

/// Fused QSA split-attend + merge + sigmoid gate + Q8_1 quantization over native NVFP4-G16 KV pools.
/// Returns true if launched via the split path; false to fall back unfused.
bool q4_qsa_attend_nvfp4_gated_try(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                   float* out, const float* qg, void* q8, float* part_buf, size_t part_floats,
                                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream);
#else
/// Test override for STRATA_POLY_GR_FAST (opt-in float4 MoE combine + fence-free GR + Q4_K/Q5_K GR):
/// -1 = read STRATA_POLY_GR_FAST env (default OFF), 0 = force OFF, 1 = force ON.
void q4_gr_fast_override(int mode);

/// CUDA sm_80+ Split-K INT8 Tensor Core (m16n8k32) Q8_0 GR down(+inject) + deterministic reduce + SiLU(/hc) +
/// inline Q8_1 quantization (rows in 1..16, eliminates separate q4_gr_quant_lo_pdl launch).
/// `splitk_scratch` must hold at least `8 * (hc_lr + hc) * rows` floats (e.g. `gr_gate_`, which is dead during down).
/// Returns false (nothing launched) if unsupported on this GPU/geometry.
bool q4_gr_down_q8_mma(const void* w, const void* xn_xq,
                       float* lo, void* lo_xq, float* inject, float* splitk_scratch, size_t scratch_floats,
                       int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream);

// ---- 7. Opt-in Looped Qwen4 Cross-Pass Bridge Kernels (v3 & Open-Channel v4 delta_rms_match) ----

/// Prepares HCWorkspaceEntry inputs for [rows, hc, n_embd]:
///   ns[t, c] = rms_norm(s_prev[t, c], w_norm_s[c], eps)
///   na[t, c] = rms_norm(anchor[t, c], w_norm_a[c], eps)
///   cat_in[t, 0..hc*n_embd-1] = ns[t], cat_in[t, hc*n_embd..2*hc*n_embd-1] = na[t]
///   stats[(t*hc+c)*2 + 0] = rms(anchor[t, c])
///   stats[(t*hc+c)*2 + 1] = s_hat_mul_ref_rms ? rms(anchor[t, c]) : rms(anchor[t, c]) / rms(ns[t, c])
void q4_loop_entry_prep(const float* anchor, const float* s_prev,
                        const float* w_norm_s, const float* w_norm_a,
                        float* cat_in, float* stats,
                        int n_embd, int hc, int rows, float eps, bool s_hat_mul_ref_rms, void* stream);

/// Combines HCWorkspaceEntry low-rank projection output `delta` [rows, hc * n_embd] with `anchor` and `ns` (first half
/// of `cat_in`):
///   s_hat = ns * stats[1]
///   delta_eff = delta_rms_match ? delta * (stats[0] / rms(delta)) : delta
///   out = anchor + gs_tanh * (s_hat - anchor) + gm_eff * delta_eff
void q4_loop_entry_combine(const float* anchor, const float* cat_in, const float* delta, const float* stats,
                           const float* gs_tanh, const float* gm_eff, float* out,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream);

/// Applies HCCrossPassMixer low-rank residual bridge in place on `x_io` [rows, hc * n_embd]:
///   delta_eff = delta_rms_match ? delta * (rms(x_io) / rms(delta)) : delta
///   x_io = one_plus_dk_eff * x_io + gamma_eff * delta_eff
void q4_loop_mixer_combine(float* x_io, const float* delta,
                           const float* one_plus_dk_eff, const float* gamma_eff,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream);

/// Applies optional inference-time LoopCD-Hidden extrapolation in place on `s_final` [rows, hc * n_embd]:
///   ext = s_final + omega * (s_final - s_ref)
///   s_final = rms_match(ext, s_final)   (per-stream [n_embd] when per_stream=true, else global [hc*n_embd])
void q4_loop_cd_hidden(float* s_final, const float* s_ref, float omega,
                       int n_embd, int hc, int rows, bool per_stream, float eps, void* stream);
#endif

/// Fused MoE combine + GR tail write + optional DFlash2 HC mean tap (CUDA/HIP and Metal):
///   1) fo_i = fo[t, i] * sigmoid(sg[t]) + sum_k (w[t,k] * down_scale[ids[t,k]]) * d[t,k,i]
///   2) r[t, c, i] = fmaf(fo_i, 2 * sigmoid(inject[t, c] / hc), r[t, c, i])  for c = 0..hc-1
///   3) if tap_out != nullptr: tap_out[t * tap_stride + i] = mean_c r[t, c, i]
/// Bit-for-bit identical to mul_sigmoid + expert_weights + moe_sum + q4_gr_write (+ tap_hc_mean).
void q4_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d,
                             const float* w, const float* down_scale, const int32_t* ids,
                             const float* inject, float* tap_out, int64_t tap_stride,
                             int n_embd, int n_used, int hc, int rows, void* stream);

#if !defined(STRATA_GPU_METAL)
// ---- The MTP draft head screened by a 2-bit copy of the output matrix (CUDA, HIP; qwen4.cu) ----

/// Bytes of the 2-bit copy of n_rows rows of 2,048 (640 a row).
size_t q4_head2_bytes(int64_t n_rows);
/// Bytes of the scratch q4_head2_pick() / q4_head2_pick_batch() takes for up to `max_rows` batched queries.
size_t q4_head2_scratch_bytes(int64_t n_rows, int max_rows = 1);
/// The copy of n_rows Q6_K rows of n_in (2,048) values: 2-bit levels, an FP16 scale a 32 values.
void q4_head2_pack(const void* head_q6k, int n_in, int64_t n_rows, void* copy, void* stream);
/// The guess for the head's input x (2,048 floats): every row scored from the copy, the ones within 5 of the best
/// (64 at most) from the Q6_K rows, the best of those into *out with its softmax probability, the other rows at
/// their copy's scores.  *out may be mapped host memory.
void q4_head2_pick(const void* copy, const void* head_q6k, const float* x, int64_t n_rows, void* scratch,
                   Likeliest* out, void* stream);
/// Batched variant: reads the 2-bit table ONCE across `n_batch` (1..8) input vectors x[n_batch, 2048].
void q4_head2_pick_batch(const void* copy, const void* head_q6k, const float* x, int64_t n_rows, int n_batch,
                         void* scratch, Likeliest* out, void* stream);
#endif

// ---- 8. Native Unrotated NVFP4-G16 KV Cache Kernels (--kv nvfp4, SM80+ CUDA & Metal; qwen4.cu / metal qwen4.cpp) ----

/// Quantize `rows` K and V vectors [rows, n_kv, head_dim] into native NVFP4-G16 KV pools starting at row `pos`
/// (or wrapped modulo `ring` when `ring > 0`). Per-head stride is head_dim/2 + head_dim/16 bytes (144 B at HD=256).
void q4_kv_store_nvfp4(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                       int n_kv, int head_dim, int64_t pos, int rows, void* stream, int ring = 0);

/// CUDA Graph / multi-batch variant of q4_kv_store_nvfp4 reading the starting row from device `*at`.
void q4_kv_store_nvfp4_at(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                          int n_kv, int head_dim, const long long* at, int rows, int ring, void* stream);

/// Sparse QSA GQA attention directly over native NVFP4-G16 K/V pools.
/// Uses split-K fused decode when rows <= 16 and part_buf fits, FP16 MMA/Tensor Core prompt attention
/// (exact E2M1 x UE4M3 -> FP16) when rows > 16 and dim == 256, and fused SIMT batch fallback otherwise.
void q4_qsa_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                         const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                         float* out, float* part_buf, size_t part_floats,
                         int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream);

/// For tests: false forces q4_qsa_attend_nvfp4() (and on Metal, q4_attend_nvfp4()) to take the fused SIMT batch
/// kernel instead of the FP16 MMA/Tensor Core prompt kernel so the two can be compared against each other and FP64
/// (default true).
void q4_qsa_attend_nvfp4_tc(bool on);

/// Dense causal (or `whole`) GQA attention directly over native NVFP4-G16 K/V pools.
/// Supports CUDA Graph capture (`at != nullptr` with `room`), ring wrap (`ring > 0`), and streaming piece merge
/// (`ml_out != nullptr`, writing natural-log {max, sum} pairs compatible with merge_attn_piece()).
void q4_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                     int64_t pos, int rows, float* out, float* part_buf, size_t part_floats,
                     int dim, int n_head, int n_kv, float scale, void* stream,
                     bool whole = false, const long long* at = nullptr, int room = 0,
                     int ring = 0, float* ml_out = nullptr);

#if !defined(STRATA_GPU_METAL)
// ---- 9. Opt-in Batched FP16 KV Append (STRATA_POLY_BATCH_KV_F16=1, ported from upstream 744b5d74b) ----

/// True when STRATA_POLY_BATCH_KV_F16=1 is set (default OFF).
bool q4_batch_kv_f16_enabled();

/// Batched 2D-grid FP16 K+V append for `rows` contiguous tokens in one launch.
/// Bitwise identical to `store_f16` / `store_f16_at` for both K and V (using `__float2half`).
/// - When `at != nullptr`, reads base position from device `*at` (CUDA Graph capturable); else uses `pos`.
/// - When `ring > 0`, VRAM destination row is `(base_pos + t) % ring`; caller ensures `rows <= ring`.
/// - When `h_keys != nullptr` and `h_vals != nullptr` (CUDA UVA pinned host pools), writes linear row `base_pos + t`
///   to host pools in the same launch.
void q4_kv_append_f16_steps(uint16_t* keys, uint16_t* vals, const float* k, const float* v,
                            int kv_stride, int64_t pos, int rows, int ring, void* stream,
                            const long long* at = nullptr,
                            uint16_t* h_keys = nullptr, uint16_t* h_vals = nullptr);

/// Multi-sequence FP16 K+V append table for Qwen4::attn_rows (--batch step).
struct Q4KvF16Seqs {
    static constexpr int kMax = 32;
    uint16_t* keys[kMax] = {};
    uint16_t* vals[kMax] = {};
};

/// Batched 2D-grid FP16 K+V append across `rows` (<= 32) multi-sequence rows in one launch.
/// Row `t` reads its destination row index from `at[2 * t]` (Engine::at_ layout `{pos, turn}`)
/// and writes K/V to `seqs.keys[t]` / `seqs.vals[t]` at row `at[2 * t]`.
void q4_kv_append_f16_seqs(const float* k, const float* v, const Q4KvF16Seqs& seqs,
                           const long long* at, int kv_stride, int rows, void* stream);

// ---- 10. MTP Leviathan Top-16 Logits Sampler & MEGA_GRAPH Verify->Draft Chaining ----

/// Scratch bytes required for `q4_mtp_logits_topk16_sample` (64 blocks * 16 pairs * 8 B = 8 KiB).
size_t q4_mtp_logits_topk16_scratch_bytes();

/// Exact GPU top-16 extraction + Philox4x32 ("MTPQ") softmax draw from full `logits[n_vocab]` (optionally remapped
/// through `idx_map[n_vocab]`). Writes sampled token & probability into `*out` and exact top-16 proposal into
/// `out_q_ids[16]` / `out_q_p[16]`. Output pointers may be mapped pinned host memory.
void q4_mtp_logits_topk16_sample(const float* logits, const int32_t* idx_map, int64_t n_vocab,
                                 float draw_temp, uint64_t seed, uint64_t counter,
                                 void* scratch, Likeliest* out, int32_t* out_q_ids, float* out_q_p,
                                 void* stream);

/// Candidate token IDs submitted to `Engine::window()` for GPU-side greedy verify->draft metadata update.
struct Q4MegaTokens {
    int32_t tok[8] = {};
};

/// 1-block GPU kernel run on the verify stream right after `likeliest_rows` computes `w_pick[0..t-1]`.
/// Computes greedy acceptance count `right`, next anchor token `w_pick[right].token`, and `next_s = pos0 + right + 1`,
/// writing DFlash2's 32-int `df2_d_meta` directly on GPU so `DFlash2Drafter::draft_launch_mega` runs with 0 host sync.
void q4_mega_accept_df2(const Likeliest* w_pick, Q4MegaTokens cand, int t, int64_t pos0,
                        int32_t epoch, int32_t mask_id, int block_size,
                        int32_t* df2_d_meta, void* stream);
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
// ---- 9. Opt-in CUDA SM80+ QSA v3 Warp-Specialized TC Attention & TC verify_attn (STRATA_QSA_V3=1; qwen4_qsa_tc.cu) ----

/// Returns true when STRATA_QSA_V3 is enabled (default OFF).
bool q4_qsa_v3_enabled();

/// Test override for STRATA_QSA_V3: -1 = read env, 0 = force off, 1 = on (verify_attn + prompt warp), 2 = attn_chunk_v2.
void q4_qsa_v3_override(int mode);

/// Opt-in v3 sparse QSA attention over FP16, Kvq8, or unrotated NVFP4-G16 pools with optional fused sigmoid gate
/// (`qg != nullptr`) and fused Q8_1 quantization (`q8_out != nullptr`). Returns true if launched, false to fall back.
bool q4_qsa_attend_v3(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                      const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                      const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                      float* out, float* part_buf, size_t part_floats,
                      int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                      const float* qg = nullptr, void* q8_out = nullptr, int kv_len_hint = 0);

/// Opt-in v3 warp-specialized TC dense causal prompt attention directly over unrotated NVFP4-G16 K/V pools
/// (replaces fattn_nvfp4's FP16 scratch materialization when STRATA_QSA_V3=1, with optional fused gate + Q8_1).
bool q4_fattn_nvfp4_v3(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4, int64_t pos, int n,
                       float* out, int dim, int n_head, int n_kv, float scale, void* stream,
                       const float* qg = nullptr, void* q8_out = nullptr);

// ---- 10. Opt-in CUDA SM80+ NInfer-Style Fused Chunk-16 GDN Prompt Recurrence (STRATA_POLY_GDN_PROMPT=1) ----

/// Returns true when STRATA_POLY_GDN_PROMPT is enabled (default OFF).
bool q4_gdn_prompt_enabled();

/// Test override for STRATA_POLY_GDN_PROMPT: -1 = read env, 0 = force off, 1 = force on.
void q4_gdn_prompt_override(int mode);

/// Scratch workspace bytes required by q4_gdn_prompt_fused() for `rows` tokens and `v_heads` value heads.
size_t q4_gdn_prompt_work_bytes(int rows, int v_heads);

/// Fused chunk-16 GDN prompt recurrence (4-tap conv1d+SiLU + L2 norm + BF16/TF32 MMA chunk recurrence +
/// conv hist update + gated output RMSNorm). Reads strided qkv/z/alpha/beta directly (skipping split_2d)
/// and updates PolyStrata's state[v_heads, s_dim, s_dim] in place. Returns true if launched, false to fall back.
bool q4_gdn_prompt_fused(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                         const float* alpha_in, const float* beta_in, int ab_stride,
                         const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                         float* state, const float* o_norm, float* out,
                         float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                         int s_dim, int v_heads, int k_heads, int rows, float eps,
                         bool sigmoid_gate, void* stream);

// ---- 11. Opt-in CUDA SM80+ QSA Select V2 (TC Scoring, Partitioned Prompt Top-K, Cluster/Reg Decode Top-K) ----

/// Returns true when STRATA_QSA_SELECT_V2 is enabled (default OFF).
bool q4_qsa_select_v2_enabled();

/// Test override for STRATA_QSA_SELECT_V2: -1 = read env, 0 = off, 1 = BF16 TC + cluster/reg,
/// 2 = 3xTF32 TC + cluster/reg, 3 = BF16 TC + force non-cluster reg/wide decode top-k.
void q4_qsa_select_v2_override(int mode);

/// Opt-in QSA block scorer: register-resident decode (rows <= 8) or BF16 / 3xTF32 TC prompt scorer (rows > 8).
/// Returns true if launched, false to fall back to stock q4_qsa_score.
bool q4_qsa_score_v2(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                     int max_blocks, int idx_heads, int idx_dim, int idx_block,
                     int64_t pos, int rows, void* stream, const long long* at = nullptr);

/// Opt-in QSA top-k selector: partitioned 4096-block prompt top-k (rows > 16), sm_90+ 8-CTA cluster decode top-k,
/// and sm_89 1024-thread per-warp histogram register/wide decode top-k. Returns true if launched, false to fall back.
bool q4_qsa_topk_v2(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                    int top_blocks, int idx_block, int64_t pos, int rows, void* stream,
                    const long long* at = nullptr);
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
// ---- 9. AMD RDNA3 / RDNA3.5 / RDNA4 (gfx11/gfx12) Wave32 WMMA QSA & GDN Prompt Kernels ----

/// True when gfx11/gfx12 WMMA QSA kernels are active (default ON on gfx11/gfx12, opt-out STRATA_QSA_HIP_WMMA=0).
bool q4_qsa_hip_wmma_enabled();
void q4_qsa_hip_wmma_override(int mode);

/// 3-way BF16 split WMMA QSA block scorer (idx_dim=128, idx_heads=4|8, rows>=16).
bool q4_qsa_score_hip(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                      int max_blocks, int idx_heads, int idx_dim, int idx_block,
                      int64_t pos, int rows, void* stream, const long long* at = nullptr);

/// FP16 WMMA sparse GQA prompt attention (dim=256, G=8, rows>16) over FP16 or Q8_0 (g32) KV caches.
bool q4_qsa_attend_hip(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                       const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                       float* out, int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream);

/// 4-query x 8-head packed FP16 WMMA sparse QSA attention (idx_block=32, dim=256, G=8, FP16 or Q8_0 KV)
/// with optional fused output gate (att *= sigmoid(qg_gate)).
bool q4_qsa_attend_packed_hip(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                              const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                              float* out, int dim, int n_head, int n_kv, int rows, float scale, int idx_block,
                              const float* qg_gate, void* stream);

/// 4-query x 8-head packed FP16 WMMA dense causal prompt attention (dim=256, G=8, FP16 or Q8_0 KV)
/// with optional fused output gate (att *= sigmoid(qg_gate)); replaces rocBLAS attend_batch on gfx11.
bool q4_dense_attend_hip(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                         int64_t pos, int rows, float* out, int dim, int n_head, int n_kv, float scale,
                         const float* qg_gate, void* stream);

/// True when gfx11/gfx12 WMMA chunk-16 GDN prompt recurrence is active (default ON, opt-out STRATA_POLY_GDN_PROMPT=0).
bool q4_gdn_prompt_enabled();
void q4_gdn_prompt_override(int mode);
size_t q4_gdn_prompt_work_bytes(int rows, int v_heads);

/// Fused chunk-16 WMMA GDN prompt recurrence on gfx11/gfx12 (reuses dead qkv_ as scratch, 0 extra VRAM).
bool q4_gdn_prompt_fused(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                         const float* alpha_in, const float* beta_in, int ab_stride,
                         const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                         float* state, const float* o_norm, float* out,
                         float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                         int s_dim, int v_heads, int k_heads, int rows, float eps,
                         bool sigmoid_gate, void* stream);
#endif

#if !defined(STRATA_GPU_METAL)
// ---- 12. Multi-Segment Single-Launch Concurrent Batch Windows (STRATA_POLY_MULTI_SEG_ATTN, Basalt 9dab096b/de2a5a0b) ----

enum QsaSegKvMode : int {
    kQsaSegFp16  = 0,
    kQsaSegQ8_0  = 1,
    kQsaSegNvfp4 = 2,
    kQsaSegQ4_0  = 3,
};

/// Per-sequence device descriptor for one attention layer's KV & QSA indexer pools.
/// Pre-allocated once at load (`Qwen4::on_loaded()`) so CUDA Graph capture requires zero per-step malloc/H2D.
struct alignas(16) QsaSegSlot {
    void*   k_primary   = nullptr;   ///< fp16: keys (uint16_t*); q8_0: k_codes (int8_t*); nvfp4: k_nvfp4; q4_0: k_q4
    void*   v_primary   = nullptr;   ///< fp16: vals (uint16_t*); q8_0: v_codes (int8_t*); nvfp4: v_nvfp4; q4_0: v_q4
    void*   k_aux       = nullptr;   ///< q8_0 / q4_0: k_scales (uint16_t*); else nullptr
    void*   v_aux       = nullptr;   ///< q8_0 / q4_0: v_scales (uint16_t*); else nullptr
    int8_t* k_q8_shadow = nullptr;   ///< q4_0 only: unpacked k_codes (int8_t*) kept coherent with k_q4
    int8_t* v_q8_shadow = nullptr;   ///< q4_0 only: unpacked v_codes (int8_t*) kept coherent with v_q4
    float*  idx_pool    = nullptr;   ///< QSA pooled indexer keys [max_blocks, idx_dim] (nullptr if !idx)
    float*  idx_raw_ring = nullptr;  ///< QSA raw key ring [kIdxRawRing, idx_dim] (nullptr if !idx)
};

static constexpr int kQsaSegMaxRows = 64;

/// By-value query-row -> sequence-slot mapping for multi-segment batch kernels (CUDA Graph safe).
struct QsaSegRowMap {
    uint8_t slot[kQsaSegMaxRows] = {};
};

/// Multi-sequence descriptor for fused GDN decode across concurrent batch slots (1 or 2 rows per seq + optional snap).
struct Q4GdnSegs {
    static constexpr int kMax = 32;
    int    n_segs = 0;
    int    first[kMax] = {};
    int    rows[kMax] = {};
    float* past[kMax] = {};
    float* state[kMax] = {};
    float* snap_past[kMax] = {};
    float* snap_state[kMax] = {};
};

/// Returns true when STRATA_POLY_MULTI_SEG_ATTN is active (default ON on CUDA SM80+, =0 rolls back to per-slot loop).
bool q4_multi_seg_attn_enabled();

/// Test override for STRATA_POLY_MULTI_SEG_ATTN: -1 = read env, 0 = force off, 1 = force on.
void q4_multi_seg_attn_override(int mode);

/// Pre-initializes dynamic SMEM attributes (> 32 KiB for Blackwell sm_120) BEFORE CUDA Graph capture.
void q4_seg_attn_warmup(int dev);

/// Single-launch multi-sequence QSA indexer raw ring write & block-mean pool across up to kQsaSegMaxRows rows.
void q4_idx_store_pool_seg(const float* idx_kraw, const float* w_k_norm, const QsaSegSlot* d_slots,
                           QsaSegRowMap row_map, const long long* at, int idx_dim, int idx_block, int n_rot,
                           float theta_scale, int sections, int rows, float eps, void* stream);

/// Single-launch multi-sequence K+V scatter store covering ALL 4 KV formats (fp16, q8_0, nvfp4, q4_0+q8_shadow)
/// across up to kQsaSegMaxRows rows, reading each row's destination position from `at[2 * r]`.
void q4_kv_store_seg(const float* k, const float* v, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                     const long long* at, int kv_mode, int n_kv, int head_dim, size_t q8_rs, int rows,
                     void* stream);

/// Single-launch multi-sequence QSA indexer block scoring across `rows` heterogeneous slots.
/// Rows with `(at[2*r] + 1) / idx_block <= top_blocks` skip scoring cleanly (dense short rows in mixed batches).
void q4_qsa_score_seg(const float* idx_q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                      const long long* at, float* score, int score_stride, int max_blocks,
                      int top_blocks, int idx_heads, int idx_dim, int idx_block, int rows, void* stream);

/// Single-launch multi-sequence QSA radix top-K selection across `rows` heterogeneous slots reading `at[2 * qi]`.
/// Short rows (`nv <= top_blocks`) emit `0..pos` directly; long rows emit exact ascending top-K blocks + tail.
void q4_qsa_topk_seg(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                     int top_blocks, int idx_block, const long long* at, int rows, void* stream);

/// Single-launch multi-segment concurrent batch attention over `QsaSegSlot` for ALL 4 KV formats
/// (fp16, q8_0, nvfp4, q4_0), supporting both dense causal (`sparse == false`) and sparse QSA (`sparse == true`),
/// with optional fused sigmoid gate (`qg != nullptr`) and fused Q8_1 quantization (`q8_out != nullptr`).
/// Returns true if launched, false to fall back to per-slot loop.
bool q4_seg_attend(const float* q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                   const long long* at, const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int kv_mode, bool sparse, int max_kv_cells, int dim, int n_head, int n_kv,
                   size_t q8_rs, int rows, float scale, void* stream,
                   const float* qg = nullptr, void* q8_out = nullptr);

/// Generic (arbitrary head_dim / pre-SM80 / HIP) single-launch multi-segment attention fallback.
bool q4_seg_attend_generic(const float* q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                           const long long* at, const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                           float* out, int kv_mode, bool sparse, int dim, int n_head, int n_kv,
                           size_t q8_rs, int rows, float scale, void* stream,
                           const float* qg = nullptr, void* q8_out = nullptr);

/// Fused multi-sequence GDN decode for concurrent batch steps (up to 32 sequences, 1 or 2 rows/seq + optional snap).
/// Replaces 2x q4_split_2d + conv4_silu_seqs + gdn_step_seqs_sigmoid + Q8_1 quant (7 launches -> 3 launches).
void q4_gdn_decode_fused_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const Q4GdnSegs& segs, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                              const float* dt, const float* a, const float* o_norm,
                              float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int total_rows,
                              float eps, void* stream);

/// Per-layer read-only stash descriptor for multi-slot batch speculative verify (Engine::step_batch).
struct Q4BatchGdnRoLayer {
    size_t past_off = 0;       ///< float offset of S.past from Engine::state_
    size_t state_off = 0;      ///< float offset of S.s from Engine::state_
    float* raw_qkv = nullptr;  ///< [max_rows, conv_dim]
    float* qkv = nullptr;      ///< [max_rows, conv_dim]
    float* alpha = nullptr;    ///< [max_rows, v_heads]
    float* beta = nullptr;     ///< [max_rows, v_heads]
};

/// Per-sequence commit metadata for single-launch multi-slot GDN & PLE commit (keep[sg] == 0 skips pad slots).
struct Q4BatchCommitSegs {
    static constexpr int kMax = 32;
    int n_segs = 0;
    int first[kMax] = {};
    int keep[kMax] = {};
    float* state_base[kMax] = {};
};

/// By-value row gather map for compacting committed batch verify tap rows into DFlash2Drafter::batch_taps().
struct Q4TapGatherMap {
    static constexpr int kMax = 64;
    int n_rows = 0;
    int src_row[kMax] = {};
};

/// Read-only multi-sequence fused GDN verify (never mutates per-slot past/state; stashes raw_qkv/qkv/alpha/beta).
void q4_gdn_decode_fused_seqs_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const Q4GdnSegs& segs, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha,
                                 float* ro_beta, const float* dt, const float* a, const float* o_norm,
                                 float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int total_rows,
                                 float eps, void* stream);

/// Single-launch commit of ALL GDN layers across ALL batch segments with exact per-segment keep[sg] (0 = no-op).
void q4_gdn_commit_segs_all_layers(const Q4BatchGdnRoLayer* d_layers, int n_layers, const Q4BatchCommitSegs& segs,
                                   int s_dim, int v_heads, int k_heads, void* stream);

/// Read-only multi-sequence PLE dilated causal conv + SiLU + residual add (never mutates per-slot ple_hist).
void q4_ple_conv_res_segs_ro(const float* conv_in, const float* gated, const float* w_conv, const SeqStates& seqs,
                             float* ro_in, float* hidden, int channels, int conv_k, int dil, void* stream);

/// Single-launch commit of PLE conv history across ALL batch segments with exact per-segment keep[sg] (0 = no-op).
void q4_ple_hist_commit_segs(const float* ro_in, size_t ple_hist_off, const Q4BatchCommitSegs& segs,
                             int channels, int conv_k, int dil, void* stream);

/// Compact committed batch verify tap rows from `step_taps` into contiguous `dst_taps` in one launch.
void q4_gather_batch_df2_taps(const float* step_taps, float* dst_taps, const Q4TapGatherMap& map,
                              int tap_floats, void* stream);
#else
struct Q4MetalKvSeqs {
    static constexpr int kMax = 32;
    int n_rows = 0;
    int is_q8 = 0;
    void* k_data[kMax] = {};
    void* k_scales[kMax] = {};
    void* v_data[kMax] = {};
    void* v_scales[kMax] = {};
};

/// Single-launch multi-sequence K+V scatter store on Metal (Q8_0 or FP16, up to 32 rows).
void q4_kv_store_seqs_metal(const float* k, const float* v, const Q4MetalKvSeqs& seqs, const long long* at,
                            int kv_elems, void* stream);

/// Single-launch multi-sequence vectorized GQA-4 split-K attention (head_dim == 256) + fused sigmoid gate & Q8_1 quant.
bool q4_attend_seqs_256_metal(const float* q, const Q4MetalKvSeqs& seqs, const long long* at, int max_room,
                              float* out, const float* qg, void* q8_out, int n_head, int n_kv, float scale,
                              void* stream);

/// Single-launch multi-sequence QSA block scoring (up to 32 rows across sequences; per-row pool[t] and at[2*t]).
void q4_qsa_score_seqs_metal(const float* idx_q, const float* const* pools, float* score, int score_stride,
                             int max_blocks, int idx_heads, int idx_dim, int idx_block, const long long* at,
                             int rows, void* stream);

/// Native FP16 idx_pool variants on Metal (clamps pooled keys to [-65504, 65504] before FP16 store; halves
/// idx_pool VRAM & scoring bandwidth and eliminates q4_qsa_pack_k staging in Metal 4 MPP prefill).
void q4_idx_store_pool_f16(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, uint16_t* idx_pool_f16,
                           int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                           int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                           const long long* at = nullptr, const int32_t* block_axes = nullptr);

struct Q4IdxSeqsF16 {
    static constexpr int kMax = 32;
    float* raw_ring[kMax] = {};
    uint16_t* pool[kMax] = {};
};
void q4_idx_store_pool_seqs_f16(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqsF16& seqs,
                                const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                                int sections, int rows, float eps, void* stream);

void q4_qsa_score_f16(const float* idx_q, const uint16_t* idx_pool_f16, float* score, int score_stride,
                      int max_blocks, int idx_heads, int idx_dim, int idx_block,
                      int64_t pos, int rows, void* stream, const long long* at = nullptr);

void q4_qsa_score_seqs_metal_f16(const float* idx_q, const uint16_t* const* pools, float* score, int score_stride,
                                 int max_blocks, int idx_heads, int idx_dim, int idx_block, const long long* at,
                                 int rows, void* stream);

/// Single-launch multi-sequence exact radix top-K selection (reads per-row position from at[2*t]).
void q4_qsa_topk_seqs_metal(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                            int top_blocks, int idx_block, const long long* at, int rows, void* stream);

/// Single-launch multi-sequence vectorized GQA-4 split-K sparse/mixed QSA attention (head_dim == 256)
/// + fused sigmoid output gate & optional Q8_1 quantization (up to 32 rows across sequences).
bool q4_attend_seqs_256_qsa_metal(const float* q, const Q4MetalKvSeqs& seqs, const int32_t* sel_ids, int sel_cap,
                                  const int32_t* sel_count, int max_sel, float* out, const float* qg, void* q8_out,
                                  int n_head, int n_kv, float scale, void* stream);

/// Multi-sequence read-only fused GDN verify (up to 16 sequences, total_rows <= gdn_ro_max_rows):
/// 0-ULP identical math to q4_gdn_decode_fused_seqs, never mutates past/state, stashes raw_qkv/qkv/alpha/beta.
void q4_gdn_decode_fused_seqs_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const SeqStates& conv, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha,
                                 float* ro_beta, const float* dt, const float* a, const SeqStates& delta,
                                 const float* o_norm, float* out, void* out_xq, int s_dim, int v_heads, int k_heads,
                                 int total_rows, float eps, void* stream);

/// Per-layer metadata for single-launch multi-sequence RO-GDN commit across all GDN layers and active sequences.
struct Q4GdnRoSeqLayer {
    uint64_t past_off = 0;   ///< float offset of S.past from sequence's state_ base
    uint64_t state_off = 0;  ///< float offset of S.s from sequence's state_ base
    float* raw_qkv = nullptr;
    float* qkv = nullptr;
    float* alpha = nullptr;
    float* beta = nullptr;
};

/// Single-launch commit of all GDN layers' past & state across `n_seqs` active sequences (1..16),
/// advancing sequence `si` by `keep[si]` accepted rows starting at stash row `first[si]`.
void q4_gdn_commit_seqs_all_layers(const Q4GdnRoSeqLayer* h_layers, int n_layers, float* const* seq_states,
                                   const int* first, const int* keep, int n_seqs,
                                   int s_dim, int v_heads, int k_heads, void* stream);
#endif

// ---- 10. Opt-in host-resident attention K/V with a VRAM block cache (--kv-block-cache N; qwen4_hostkv.cu, CUDA only) ----

/// One plane of a K/V row: the layer's VRAM array (the ring's rows first, then the cache's, then the bypass's) and the pinned
/// mirror (device-readable, one row per cell), `row_bytes` a row, a multiple of 16.  Q8_0 has four planes (K codes, V codes, K
/// scales, V scales), FP16 and NVFP4 two (K, V).
struct Q4HkPlane {
    uint8_t* dev = nullptr;
    const uint8_t* host = nullptr;
    int row_bytes = 0;        ///< a row of the VRAM array (the pinned mirror's too, unless `conv`)
    /// 0: the mirror's row is copied.  1 / 2: the mirror holds Q4_0 rows (`host_row_bytes`) and the VRAM array the Q8_0 codes / scales
    /// of the same rows, converted as dequant_q4_to_q8() does (codes = nibble - 8, scale copied): a Q4_0 cache's ring is Q8_0.
    int conv = 0;
    int host_row_bytes = 0;
};

/// One attention layer's cache: 32-way sets of 4-cell blocks, an entry being (age << 32) | (block + 1), 0 = empty.  The VRAM
/// arrays hold `ring` resident rows first, then the cache's slots * 4 rows, then the bypass slots' rows; the mirror holds every
/// row in pinned memory (device-readable).
struct Q4HkLayer {
    uint64_t* ent = nullptr;                                   ///< [slots]
    Q4HkPlane plane[4];
    int n_planes = 0;
};

/// A recorded Q4_0 step: the `rows` Q4_0 rows of K and V in `stage_k` / `stage_v` (row i is the cell *at + i, or pos + i) go to the pinned
/// Q4_0 mirror at their cell and, as Q8_0, into the ring at cell % ring.  `kvw` = n_kv * head_dim.
void q4_hk_q4_store(const block_q4_0* stage_k, const block_q4_0* stage_v, const long long* at, long long pos, int rows, int ring,
                    int kvw, int8_t* k_codes, uint16_t* k_scales, int8_t* v_codes, uint16_t* v_scales, uint8_t* h_k_q4,
                    uint8_t* h_v_q4, void* stream);

/// Scratch the layers share (one stream): `mark` has an int per block of the context (zero between calls); `miss_blk` and
/// `miss_slot` hold `miss_cap` ints; `counters` holds 16 ints, all zero before q4_hk_reset_counters(): see qwen4_hostkv.cu.
struct Q4HkScratch {
    int32_t* mark = nullptr;
    int32_t* miss_blk = nullptr;
    int32_t* miss_slot = nullptr;
    int32_t* counters = nullptr;
    int miss_cap = 0;
};

/// Rewrites `rows` rows of selected cell ids (sel_cap ints a row, sel_count[row] used) into rows of the layer's VRAM arrays:
/// a cell at or after ring_lo is in the ring (cell % ring); any other cell's 4-cell block comes from the cache, a miss being
/// copied from the mirror first.  The cache's clock and counters are on the card (see q4_hk_totals() for the run's totals).  A call that
/// needs more bypass slots than it has (or more distinct blocks than `miss_cap`) traps: a wrong K/V row is never attended to; the
/// caller keeps `rows` within what the cache and its bypass hold (rows * (sel_cap / 4 + 2) <= slots / 2 + bypass).
void q4_hk_translate(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, int32_t* out_ids,
                     long long ring_lo, const long long* at, int n_call, int slack, int ring, int slots, int bypass,
                     const Q4HkLayer& L, const Q4HkScratch& S, void* stream);
/// `ring_lo`: the oldest cell the ring holds.  With `at` (the device's position of the call's first token, for a recorded
/// graph) it is max(0, *at + n_call - ring + slack) instead.  The clock of the cache's ages is on the card (ticked a call).
/// The newest `rows` rows from the ring (where the store put them) to the pinned mirror, from position *at (or `pos`).
void q4_hk_mirror(const Q4HkLayer& L, const long long* at, long long pos, int rows, int ring, void* stream);
/// out = *at + off, on the card.
void q4_hk_at_add(const long long* at, int off, long long* out, void* stream);
/// Sets the scratch for the first call: empty counters, clock 1 (the run's totals stay).
void q4_hk_reset_counters(const Q4HkScratch& S, void* stream);
/// Blocks missed, bypass slots used and calls over the whole run (waits for the device).
void q4_hk_totals(const Q4HkScratch& S, unsigned long long* misses, unsigned long long* bypassed, unsigned long long* calls);
/// Empties a layer's cache (a sequence switch, a prompt-cache load, a truncation).
void q4_hk_clear(uint64_t* ent, int slots, void* stream);
bool q4_hk_supported();

}  // namespace strata::poly
