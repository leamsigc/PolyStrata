// src/poly/nanbeige.hpp - Nanbeige4.3 looped dense Transformer (llama.cpp architecture "nanbeige").
//
// Whole-stack looped dense Llama-style Transformer: n_phys physical blocks run n_loops times in order
// (n_layer = n_phys * n_loops logical layers).  Physical weights are uploaded once and shared across loops
// with zero weight duplication; each logical layer owns its own KV cache (FP16, Q8_0, Q4_0, or BasinKV).
// Between passes (after each multiple of n_phys before the final logical layer), an optional RMSNorm using
// output_norm.weight is applied unless nanbeige.skip_loop_final_norm is true.  Attention uses GQA with
// adjacent-pair RoPE (LLAMA_ROPE_TYPE_NORM) and no QK-Norm; q_dim = n_head * head_dim may differ from n_embd.
#pragma once

#include "basinkv.hpp"
#include "dflash2_poly.hpp"
#include "engine.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {

class Nanbeige final : public Engine {
public:
    ~Nanbeige() override;

    size_t card_row_bytes() const override;
    std::string row_format_tag() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;

    bool supports_cow_prefix() const override;
    uint64_t capture_cow_prefix(int64_t len) override;
    bool mount_cow_prefix(uint64_t id, int64_t len) override;
    bool has_cow_prefix(uint64_t id) const override;
    size_t cow_prefix_bytes(uint64_t id) const override;
    void release_cow_prefix(uint64_t id) override;
    std::vector<int32_t> take_lost_blocks() override;
    bool prepare_save_rows(int64_t end) override;

    /// Opt-in Pass-1 early-exit self-speculation probe counts (matches, total single-token decodes).
    std::pair<int64_t, int64_t> early_exit_probe_counts() const noexcept { return {probe_match_, probe_total_}; }
    int physical_layers() const noexcept { return n_phys_; }
    int logical_layers() const noexcept { return n_layer_; }
    std::pair<int, int> card_layer_range() const noexcept { return {lo_, hi_}; }
    const Nanbeige* next_stage() const noexcept { return dynamic_cast<const Nanbeige*>(next_.get()); }
    DFlash2Drafter* dflash2_drafter() noexcept { return df2_.get(); }
    const DFlash2Drafter* dflash2_drafter() const noexcept { return df2_.get(); }
#if defined(STRATA_GPU_SYCL)
    bool can_burst_window() const override { return false; }
#else
    bool can_burst_window() const override { return !basinkv_on() && !df2_ && Engine::can_burst_window(); }
#endif
    bool df2_needs_seed() const override;
    int draft_block_cap() const override { return df2_ ? std::min(opt_.window, df2_->block_size()) : opt_.window; }
    void set_prompt_end_hint(int64_t end_pos) override { prompt_end_hint_ = end_pos; }

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    void load_block_drafter() override;
    bool own_blocks() const override { return df2_ != nullptr; }
    void guess_block(int32_t token) override;
    size_t recurrent_floats() const override { return 0; }
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return 1; }
    void reset_call() override;
    void begin_step(const int32_t* tokens, int n) override;
    bool prepare_step_host_only(const int32_t* tokens, int n, const void** h_extra, void** d_extra,
                                int* extra_words) override;
    void read_begins(const int32_t* tokens, int n) override;
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int first, int rows, float* h) override;
    void finish_logits(float* logits, int rows) override;
    void on_eval_done(int64_t pos0, int n) override;
    void on_read_done(int64_t pos0, int n) override;
    void on_end_read() override;
    void on_keep(int64_t pos0, int n) override;
    void on_keep_replay(bool active) override;
    void on_eval_abort() override;
    void on_before_step(const int* seqs, int n) override;
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    int head_key(int il, int n) const override;
    bool batch_heads() const override { return true; }
    void load_extra(const uint8_t* src, int64_t pos) override;
    void on_burst_rollback() override;
    void save_layer(int, int64_t, uint8_t*) override {}
    void on_reset() override;
    void on_copy_seq(int from, int to) override;
    void on_keep_truncate(int64_t new_pos, int kept, int win) override;
    void reserve_cold(const int* seqs, const int* tokens, int n) override;
    bool can_record(int n) const override;
    void on_before_capture() override;
    void on_end_capture() override;
    void on_graph_launch() override;

private:
    /// Physical block weights uploaded at most once per physical layer [0, n_phys_).
    struct PhysWeights {
        Dev attn_norm, ffn_norm;
        Dev wqkv, wq, wk, wv, wo;
        Dev bqkv, bq, bk, bv, bo;
        Dev rope_freqs;
        Dev ffn_gate, ffn_up, ffn_down;
    };

    /// Logical layer [0, n_layer_): shares physical weights via Dev value copies, owns independent KV cache.
    struct Block {
        Dev wqkv, wq, wk, wv, wo;
        Dev bqkv, bq, bk, bv, bo;
        Dev rope_freqs;
        Dev ffn_gate, ffn_up, ffn_down;

        uint16_t* keys = nullptr;       ///< FP16 KV: max_context * n_kv * head_dim
        uint16_t* vals = nullptr;
        int8_t* k_codes = nullptr;      ///< Q8_0 (or unpacked Q4_0): n_kv * head_dim int8 per row
        uint16_t* k_scales = nullptr;   ///< one fp16 scale per 32 values
        int8_t* v_codes = nullptr;
        uint16_t* v_scales = nullptr;
        block_q4_0* k_q4 = nullptr;     ///< Q4_0 storage (18 bytes per 32 values)
        block_q4_0* v_q4 = nullptr;
        int basin_layer = -1;           ///< index into basinkvs_ when --basinkv is enabled
    };

    bool basinkv_on() const { return opt_.basinkv; }
    bool codes_read() const { return opt_.kv_format == KvFmt::kQ8_0 || opt_.kv_format == KvFmt::kQ4_0; }
    BasinKvPool* basinkv_of(int s) {
        return s >= 0 && (size_t) s < basinkvs_.size() ? basinkvs_[(size_t) s].get() : nullptr;
    }
    const BasinKvPool* basinkv_of(int s) const {
        return s >= 0 && (size_t) s < basinkvs_.size() ? basinkvs_[(size_t) s].get() : nullptr;
    }
    BasinKvPool* basinkv_cur() { return basinkv_of(bound_); }
    const BasinKvPool* basinkv_cur() const { return basinkv_of(bound_); }

    void project_qkv(const Block& B, int n, const float*& q_in, const float*& k_in, const float*& v_out,
                     const void* xq_in, bool xq_is_half);
    void store_kv(const Block& B, const float* k_in, const float* v_in, int64_t pos, int n, const long long* at);
    void attn(Block& B, int il, int64_t pos, int n, const void* xq_in, bool xq_is_half);
    void attn_basinkv(Block& B, int64_t pos, int n, const void* xq_in, bool xq_is_half);
    void attn_basinkv_exact(Block& B, int64_t pos, int n, const float* q, float* out);
    void attn_piece(const float* q, const uint16_t* kc, const uint16_t* vc, int64_t pos, int n, bool whole,
                    float* out, float* ml_out);
    void attn_rows(Block& B, int n, const void* xq_in, bool xq_is_half);
    void dense_ffn(const Block& B, int il, int n, const void* xq_in, bool xq_is_half);

    static constexpr int kDf2Ring = DFlash2Drafter::kRing;
    static constexpr int kDf2StageRows = 256;
    void record_df2_tap(int slot, int n);
    void flush_df2_pending();
    void flush_df2_ring();
    void upload_df2_ring(int64_t pos0, int64_t n);
    void ensure_df2_owner_for_pos(int64_t pos0);
    void invalidate_df2(bool reset_to_zero);

    std::vector<PhysWeights> phys_;
    std::vector<bool> phys_loaded_;
    Dev rope_freqs_;             ///< optional global rope_freqs.weight
    bool rope_freqs_loaded_ = false;
    Dev loop_norm_;              ///< fallback output_norm.weight on non-final --layer-split cards
    bool loop_norm_loaded_ = false;
    bool has_fused_qkv_ = false;

    std::vector<Block> blocks_;  ///< one per logical layer [0, n_layer_)
    int n_phys_ = 0;             ///< physical block count (nanbeige.block_count)
    int n_loops_ = 1;            ///< whole-stack loop count (nanbeige.num_loops)
    bool skip_loop_final_norm_ = false;
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_rot_ = 0;
    float theta_scale_ = 1.f;
    float attn_scale_ = 0.f;
    int n_attn_ = 0;             ///< number of logical layers owned by this card
    int chunk_ = 1;
    bool caches_shared_init_ = false;
    bool pending_ffn_add_ = false;   ///< deferred fo_ += into next layer_head()'s add+norm+q8

    // Device scratch
    float* qkv_ = nullptr;       ///< only allocated when fused attn_qkv.weight is present
    float *qraw_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr,
          *score_ = nullptr;
    size_t score_n_ = 0;
    float* awork_ = nullptr;
    float* q8w_ = nullptr;
    size_t work_halves_ = 0;
    float *part_out_ = nullptr, *part_ml_ = nullptr;

    // BasinKV state (opt-in --basinkv)
    std::shared_ptr<BasinKvBlockStore> basin_store_;
    std::vector<std::unique_ptr<BasinKvPool>> basinkvs_;
    uint16_t *basin_stage_k_ = nullptr, *basin_stage_v_ = nullptr;
    int basin_stage_rows_ = 0;

    // Opt-in Pass-1 early-exit self-speculation probe (STRATA_POLY_NANBEIGE_EARLY_EXIT_PROBE=1, default OFF)
    bool probe_on_ = false;
    bool probe_pending_ = false;
    Likeliest* d_probe_ = nullptr;   ///< [0]: pass-1 top-1, [1]: final top-1
    Likeliest* h_probe_ = nullptr;
    int64_t probe_match_ = 0;
    int64_t probe_total_ = 0;

    // Optional external DFlash2 speculative block drafter (--draft-model / --dflash2)
    std::unique_ptr<DFlash2Drafter> df2_;
    std::vector<int> df2_tap_slot_;
    float* h_df2_ring_ = nullptr;
    float* d_df2_ring_ = nullptr;     ///< Metal UMA device pointer aliasing h_df2_ring_ (0 extra RAM)
    float* d_df2_stage_ = nullptr;
    void* ev_df2_tap_ = nullptr;
    int64_t df2_pending_pos0_ = 0;
    int df2_pending_n_ = 0;
    bool df2_in_replay_ = false;
    bool df2_ring_dirty_ = false;
    int64_t prompt_end_hint_ = -1;
    int64_t df2_ring_start_ = -1;
    int64_t df2_ring_end_ = 0;
    int df2_owner_seq_ = -1;
    int64_t df2_synced_pos_ = -1;
    int64_t df2_warm_tokens_ = 0;
};

}  // namespace strata::poly
