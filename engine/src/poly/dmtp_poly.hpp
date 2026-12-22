// src/poly/dmtp_poly.hpp - standalone DMTP (Native MTP + Hyper-Connected DFlash2 Cascade) drafter for strata-poly.
//
// Ported from Basalt v0.7.2 (PR #1700, 12932954; arXiv:2611.37561; Piggy12/Qwen4-35B-A3B-dmtp),
// with pre-capture fdec_xor_warmup() (#2019), pos_dev sliding-window start-chunk scan (230c9405),
// and long-context layer-4 mitigation (#1810: --dmtp-full-window / STRATA_POLY_DMTP_FULL_WINDOW + optional Q8_0 ring).
//
// Loads directly from HuggingFace safetensors directory (`config.json` + `model.safetensors`, ~684.5 MiB BF16) —
// ZERO `.basalt` pack conversion step — and validates strictly by architecture geometry (NO hardcoded model-name check,
// so community fine-tunes, abliterated, Unbound, and GSQ-RCO GGUFs all work).
#pragma once

#include "poly_tree.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::poly {

/// Load-time weight quantization format for DMTP projections (STRATA_POLY_DMTP_WEIGHTS=auto|nvfp4|q8|bf16).
enum class DmtpWeightFormat {
    kAuto = 0,   ///< sm_120+ => NVFP4 big + Q8 small; sm_80/86/89 & HIP => Q8; respects STRATA_POLY_DMTP_WEIGHTS
    kBF16 = 1,   ///< unrounded BF16 reference (exact parity oracle)
    kQ8 = 2,     ///< load-time GPU tiled Q8_0 (INT8 TC m16n8k32 on sm_80+, dp4a on HIP/sm_75)
    kNVFP4 = 3,  ///< load-time GPU NVFP4-G16 for big per-layer mats + Q8 for fc/conv/mix/cond (sm_80+/sm_120)
};

/// Basalt v0.7.2 DMTP cumulative confidence bin table & adaptive 0.65x threshold rule (draft_cum.hpp).
struct DmtpConfAdapt {
    static constexpr float kBase0 = 0.35f;
    static constexpr float kLo0 = 0.25f;
    static constexpr float kDmtpScale = 0.65f;

    float base = kBase0;
    float cur = kBase0;
    double obs = 0.0;
    double exp_acc = 0.0;

    /// Calibrated acceptance rate by probability bin (DFlash2/DMTP table).
    static float bin_acc(float p) noexcept {
        return p < 0.30f ? 0.12f : p < 0.50f ? 0.32f : p < 0.70f ? 0.50f : p < 0.80f ? 0.64f
             : p < 0.90f ? 0.75f : p < 0.95f ? 0.85f : p < 0.99f ? 0.93f : 0.99f;
    }

    float threshold() const noexcept { return kDmtpScale * cur; }

    /// Returns how many drafts in `probs[0..n-1]` stay under the DMTP 0.65x cumulative confidence cutoff.
    int keep_count(const float* probs, int n, int max_drafts) const noexcept {
        const int lim = std::min(n, max_drafts);
        const float th = threshold();
        float c = 1.0f;
        int k = 0;
        for (int i = 0; i < lim; ++i) {
            c *= bin_acc(probs[i]);
            if (c < th) break;
            ++k;
        }
        return k;
    }

    /// Update adaptive threshold after verifying `n_offered` proposals with `n_accepted` matches.
    void observe(const float* probs, int n_offered, int n_accepted) noexcept {
        if (n_offered <= 0) return;
        double c = 1.0, e = 0.0;
        for (int i = 0; i < n_offered; ++i) {
            c *= (double) bin_acc(probs[i]);
            e += c;
        }
        constexpr double kDecay = 0.97, kRlo = 0.9, kRhi = 1.1;
        obs = obs * kDecay + (double) n_accepted;
        exp_acc = exp_acc * kDecay + e;
        if (exp_acc < 0.5) return;
        const double t = std::clamp((obs / exp_acc - kRlo) / (kRhi - kRlo), 0.0, 1.0);
        cur = base + (float) t * (std::min(kLo0, base) - base);
    }

    void reset() noexcept {
        obs = 0.0;
        exp_acc = 0.0;
        cur = base;
    }
};

class DmtpDrafter {
public:
    static constexpr int kMaxBlock = 8;        ///< [anchor, T1, MASK+1 .. MASK+6]
    static constexpr int kMaxDrafts = 7;       ///< 1 MTP T1 + 6 DMTP block proposals
    static constexpr int kMaxWindowRows = 8;   ///< max verify window rows landed into device taps
    static constexpr int kTopK = 16;           ///< candidate selector top-k
    static constexpr int kContextChunk = 64;   ///< batch chunk size during prompt context ingestion

    struct LoadOptions {
        DmtpWeightFormat weights = DmtpWeightFormat::kAuto;
        int full_window = -1;      ///< -1: auto (#1810: uncapped <=64K on >=24GB, 16384 on <=12GB or >64K); 0: uncapped; >0: cap N
        int l4_kv_q8 = -1;         ///< -1: auto (Q8_0 ring on layer 4 when cap > 4096); 0: FP16; 1: Q8_0
        bool codebook_q4 = false;  ///< opt-in Q4_0 selector codebooks (~183 MiB VRAM saved)
        bool head_q4 = false;      ///< opt-in Q4_0 draft LM head copy
        bool head_screen = false;  ///< opt-in universal 2-bit shortlist + exact rescoring head (STRATA_POLY_DRAFT_SCREEN=1)
        int max_context = 8192;    ///< target model max_context (used to size layer-4 full ring)
        // Strict geometry validation (NO hardcoded model-name checks)
        int target_n_layer = 0;
        int target_n_embd = 0;
        int target_n_vocab = 0;
        int target_hc = 0;
    };

    struct Config {
        int hidden_size = 0;
        int num_layers = 0;
        int num_heads = 0;
        int num_kv_heads = 0;
        int head_dim = 256;
        int rotary_dim = 64;
        int intermediate_size = 0;
        int64_t vocab_size = 0;
        int block_size = 8;
        int sliding_window = 2048;
        bool is_causal = false;
        float rope_theta = 10000000.0f;
        float rms_norm_eps = 1e-6f;
        float clip_mlp_output = 1000.0f;
        int conv_kernel_size = 2;
        int conv_group_size = 16;
        int hc_count = 4;
        int hc_lowrank = 256;
        int cond_rank = 256;
        float cond_eps = 1e-6f;
        int t1_slot = 1;
        int scored_first = 1;
        int scored_last = 6;
        int selector_rank = 256;
        int selector_top_k = 16;
        int mask_token_id = 248280;
        std::vector<int> tap_layers;            ///< e.g. [0, 10, 20, 30, 39] (post_next_hc_mix)
        std::vector<int> full_attention_layers; ///< e.g. [4]
    };

    /// Host embedding lookup: token id -> out_host[hidden_size] fp32.
    using HostEmbedFn = std::function<void(int32_t token, float* out_host)>;

    DmtpDrafter();
    ~DmtpDrafter();
    DmtpDrafter(const DmtpDrafter&) = delete;
    DmtpDrafter& operator=(const DmtpDrafter&) = delete;

    /// Parse & resolve STRATA_POLY_DMTP_WEIGHTS and STRATA_POLY_DMTP_FULL_WINDOW env vars.
    static DmtpWeightFormat parse_weight_format(const char* s, DmtpWeightFormat fallback = DmtpWeightFormat::kAuto);
    static int resolve_full_window(int requested, int max_context, size_t gpu_total_bytes);

    /// Load directly from a directory containing `config.json` + `model.safetensors`, or a `.safetensors` path.
    bool load(const std::string& path, int device, std::string& err, const LoadOptions& opts);
    bool load(const std::string& path, int device, std::string& err) { return load(path, device, err, LoadOptions{}); }

    /// Bind target model's device-side `token_embd` buffer (GGUF type) for zero-host-sync graph gather.
    bool bind_device_embed(const void* tok_embd_dev, uint32_t tok_type, int64_t n_vocab, std::string& err);

    /// Bind host embedding lookup (pre-caches the 6 consecutive mask embeddings MASK+1..MASK+6 on GPU once;
    /// stages [E(anchor), E(T1)] via mapped pinned memory per round).
    bool bind_host_embed(HostEmbedFn fn, std::string& err);

    /// Bind target model's device-side `output.weight` (reuses in-place unless draft_vocab / head_q4 / head_screen requested).
    /// When `shared_screen_table != nullptr` and `head_screen` is active, borrows that externally owned 2-bit screen
    /// table instead of allocating a duplicate 151.6 MiB table (so Qwen4 MTP and DMTP share one table).
    bool bind_head(const void* head_w_dev, uint32_t head_type, int64_t head_rows,
                   const std::vector<int32_t>& draft_vocab, std::string& err, float head_scale = 1.0f,
                   const void* shared_screen_table = nullptr);

    /// Wire native MTP device outputs read directly inside the captured DMTP draft graph:
    /// `t1_tok_dev` (int32[1]), `t1_prob_dev` (float[1]), `h_mtp_dev` (float[n_embd]).
    void set_draft_sources(const int32_t* t1_tok_dev, const float* t1_prob_dev, const float* h_mtp_dev);

    /// Warm up dynamic SMEM attributes (#2019) and pre-capture the single DMTP draft CUDA Graph.
    bool prepare(std::string& err);

    /// Pre-warm early-commit CUDA Graphs on an idle device (prevents LAZY module load deadlocks).
    bool warm_commit(std::string& err);

    /// Reset KV rings (invalidates prior sequence).
    void reset();

    /// Ingest `n` FP32 context tap rows (`taps_dev`: [n][n_taps * N] on device) at positions `[pos0, pos0 + n)`.
    /// When `l4_only` is true, only full-attention layers update their KV rings (sliding layers skip old prompt rows).
    bool context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err, bool l4_only = false);

    /// Ingest `n` BF16 context tap rows (`taps_bf16_dev`: [n][n_taps * N] uint16 BF16 on device) at `[pos0, pos0 + n)`.
    bool context_bf16(const uint16_t* taps_bf16_dev, int64_t n, int64_t pos0, std::string& err, bool l4_only = false);

    /// Launch async early context commit for `n` (`1..kMaxWindowRows`) rows from `taps_dev` on the dedicated
    /// early-commit stream once `ev_after` (cudaEvent_t) fires (overlaps target LM head).
    bool commit_after(void* ev_after, const float* taps_dev, int n, int64_t pos0, std::string& err);

    /// Queue stream-ordered wait on `stream` (cudaStream_t) for any in-flight commit_after().
    void wait_early_commit(void* stream);

    /// Host-synchronize any in-flight commit_after().
    bool early_commit_sync(std::string& err);

    /// Run one DMTP draft round at anchor position `pos`:
    /// - Optionally waits on `wait_ev` (MTP done_event) on the drafter's stream before launching the single graph.
    /// - If `bind_host_embed` was used, `t1_host_tok` supplies the MTP T1 id for host E(T1) staging (ignored for device embed).
    /// - Writes `[T1, d1..d6]` into `ids_out` and `[t1_prob, c1..c6]` into `probs_out`, setting `n_out = 1 + n_dflash`.
    bool draft(int64_t pos, int32_t anchor, int32_t t1_host_tok, int32_t* ids_out, float* probs_out, int& n_out,
               std::string& err, void* wait_ev = nullptr);

    /// Split async DMTP draft API: launch single graph on internal stream (waiting on `wait_ev`), then sync & collect.
    bool draft_launch(int64_t pos, int32_t anchor, int32_t t1_host_tok, std::string& err, void* wait_ev = nullptr);
    bool draft_finish(int32_t* ids_out, float* probs_out, int& n_out, std::string& err);

    /// Unit-test / parity forward entry (matches Basalt dmtp_forward_test):
    /// Given device `emb_dev [block][N]` and `h_mtp_dev [N]` at `pos`, runs conditioner + 5 HC layers + final mixer
    /// (skips embed gather, LM head, and selector) and copies scored hidden `[6][N]` and `delta [N]` to device outputs.
    bool draft_core(const float* emb_dev, const float* h_mtp_dev, int64_t pos,
                    float* hidden_out_dev, float* delta_out_dev, std::string& err);

    void set_graphs_enabled(bool on);

#if !defined(STRATA_GPU_SYCL)
    /// Opt-in B<=8 Lattice-DDTree best-first speculative tree selector (STRATA_POLY_TREE=1; greedy T=0).
    void set_tree_mode(bool on, float temp = 1.0f, float depth_decay = 0.96f, int max_width = 4);
    bool tree_mode() const;
    const PolyTreeSpec* last_tree() const;
#else
    void set_tree_mode(bool, float = 1.0f, float = 0.96f, int = 4) {}
    bool tree_mode() const { return false; }
    const PolyTreeSpec* last_tree() const { return nullptr; }
#endif

    // ---- Inspection & diagnostics ----
    bool loaded() const;
    bool bound() const;
    bool uses_host_embed() const;
    const Config& config() const;
    DmtpWeightFormat weight_format() const;
    const char* weight_format_name() const;
    int full_ring_window() const;   ///< effective layer-4 visible window (0 = uncapped)
    int full_ring_cap() const;      ///< allocated layer-4 KV ring capacity in cells
    bool l4_is_q8() const;
    bool head_screen() const;
    int device() const;
    uint64_t vram_bytes() const;
    float* landing() const;         ///< fixed device buffer [kMaxWindowRows][n_taps * N] FP32
    void* stream() const;           ///< primary drafter cudaStream_t / hipStream_t

    int n_taps() const { return (int) config().tap_layers.size(); }
    const std::vector<int>& tap_layers() const { return config().tap_layers; }
    int block_size() const { return config().block_size; }
    int dflash_drafts() const { return config().scored_last - config().scored_first + 1; }
    int total_proposals() const { return 1 + dflash_drafts(); }

    /// Copy single-stream rows (`post_next_hc_mix`) into strided tap landing buffer.
    static void tap_copy_rows(const float* src, int64_t src_stride, float* out, int64_t out_stride,
                              int n_embd, int rows, void* stream);
    /// Convert FP32 rows to BF16 for compact long-prompt host tap ring staging.
    static void f32_to_bf16(const float* src, uint16_t* dst, size_t n, void* stream);
    /// Gather `rows` token embeddings from device `tok_embd_dev` (`tok_type`, `n_vocab`) for device `tokens_dev[rows]`.
    static void gather_embed_rows(const void* tok_embd_dev, uint32_t tok_type, int64_t n_vocab,
                                  const int32_t* tokens_dev, int rows, int n_embd, float* out, void* stream);

    double ms_draft = 0.0;
    double ms_gpu = 0.0;
    double ms_ctx = 0.0;
    double ms_capture = 0.0;
    double ms_head = 0.0;
    int64_t rounds = 0;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace strata::poly
