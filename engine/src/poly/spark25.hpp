// src/poly/spark25.hpp - Spark 2.5 dense hybrid SWA/Full attention architecture (llama.cpp architecture "spark2_5").
//
// Pure dense transformer (no MoE, no QK-norm, no post-norm):
//   * Pre-attention RMSNorm -> fused attn_qkv (or split attn_q/attn_k/attn_v) -> pure NeoX RoPE (no QK-norm)
//     with dual RoPE parameters per layer type (Full: partial n_rot & rope.freq_base; SWA: rope.dimension_count_swa
//     & rope.freq_base_swa) -> GQA attention (SWA layers use a compact ring buffer; Full layers attend the full
//     context) -> per-head sigmoid output gate (attn_gate @ attn_inp, broadcast over head_dim) -> attn_output + residual.
//   * Pre-FFN RMSNorm -> GeGLU FFN (ffn_gate, ffn_up with tanh-GELU, ffn_down) + residual.
//   * Output RMSNorm -> output.weight (or tied token_embd.weight when output.weight is absent).
//
// Full attention layers persist rows via save_card_rows()/load_card_rows(); SWA layers persist their live sliding
// window [max(0, pos - keep_), pos) via extra_bytes()/save_layer()/save_extra_only()/load_extra() so Radix and disk
// prefix caches can snapshot and restore cleanly at any token boundary.
#pragma once

#include "engine.hpp"
#include "strata/poly/kernels.hpp"
#include "swa_ring_watermark.hpp"

namespace strata::poly {

class Spark25 final : public Engine {
public:
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    int64_t live_trim_floor() const override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    size_t recurrent_floats() const override { return 0; }
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return 1; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int first, int rows, float* h) override;
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    size_t extra_bytes() const override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void save_extra_only(uint8_t* dst) override;
    bool burst_needs_extra(int t) const override;
    void restore_extra_only(const uint8_t* src, int64_t pos) override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    void on_reset() override;
    void on_copy_seq(int from, int to) override;
    void on_seq_write(int seq, int64_t end_pos) override;
    void on_eval_abort() override;
    void on_before_capture() override;
    void on_end_capture() override;
    int head_key(int il, int n) const override;
    bool batch_heads() const override { return true; }

private:
    friend struct Spark25TestAccess;
    friend struct SaveExtraOnlyTestAccess;

    struct Block {
        bool swa = false;   ///< sliding-window layer: compact ring buffer + SWA RoPE parameters
        int n_rot = 0;      ///< rotary dimensions turned by NeoX RoPE (partial on Full, full on SWA)
        float theta = 1.f;  ///< freq_base^(-2 / n_rot) for this layer
        Dev wqkv;           ///< fused QKV matrix when present in the GGUF; wq/wk/wv alias its row slices
        Dev wq, wk, wv, wg, wo;
        Dev ffn_gate, ffn_up, ffn_down;
        uint16_t* keys = nullptr;   ///< FP16 KV cache: max_context rows (Full) or ring_ rows (SWA)
        uint16_t* vals = nullptr;
        // --kv q8_0: n_kv * head_dim int8 codes + n_kv * (head_dim / 32) fp16 scales per row.
        int8_t* k_codes = nullptr;
        uint16_t* k_scales = nullptr;
        int8_t* v_codes = nullptr;
        uint16_t* v_scales = nullptr;
    };

    bool q8() const { return opt_.kv_format == KvFmt::kQ8_0; }
    void attn(Block& B, int64_t pos, int n, const void* xq_in, bool xq_is_half);
    void attn_rows(Block& B, int n, const void* xq_in, bool xq_is_half);
    void store(const float* x, const Block& B, int64_t pos, int n, bool value);
    void save_ring(int il, int64_t pos, uint8_t* rings);
    template <class F>
    void window_runs(int64_t pos, F&& f) const;

    std::vector<Block> blocks_;
    std::vector<uint8_t> swa_;
    int n_full_ = 0;         ///< Full attention layers run by this card
    int n_swa_ = 0;          ///< SWA layers run by this card
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0;
    int n_rot_full_ = 0, n_rot_swa_ = 0;
    float theta_full_ = 1.f, theta_swa_ = 1.f;
    int window_ = 0;         ///< sliding window length (tokens attended including self)
    int ring_ = 0;           ///< SWA ring capacity: min(max_context, window_ + rows_)
    int keep_ = 0;           ///< SWA rows persisted in state snapshots: min(window_, ring_)
    SwaRingWatermark swa_wm_; ///< per-sequence earliest intact row in SWA rings
    bool pending_ffn_add_ = false;   ///< deferred fo_ += into the next layer_head()'s add+norm+q8
    int chunk_ = 1;          ///< attention score chunk rows

    // device scratch
    float *qraw_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *qkv_ = nullptr,
          *att_ = nullptr, *gate_ = nullptr, *score_ = nullptr;
    size_t score_n_ = 0;
    float* awork_ = nullptr;   ///< prompt batch attention workspace (attend_batch)
    float* q8w_ = nullptr;     ///< --kv q8_0 prompt batch dequant workspace (kwork | vwork)
    size_t work_halves_ = 0;
};

}  // namespace strata::poly
